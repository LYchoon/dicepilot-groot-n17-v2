"""Continuous geometry potential; the simulator's success rules remain authoritative."""
import numpy as np
from dicepilot.scene.faces import face_normals, quat_to_mat, yaw_of_die
from dicepilot.tasks import yaw_change

VERSION='geometry_stage_v2'

def smoothstep(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)

def gate(error,inner,outer):
    return float(1.-smoothstep((error-inner)/(outer-inner)))

def angle(a,b):
    return float(np.arccos(np.clip(np.dot(a,b),-1.,1.)))

def components(spec,task,pos,quat,quat0,grip):
    """Positions are env-local metres, quaternions wxyz, angles radians."""
    pos=np.asarray(pos,float)
    rotation=quat_to_mat(quat)
    normals=face_normals(spec.dice.numbering)
    up=np.array([0.,0.,1.])
    front=np.array([-1.,0.,0.])
    height=abs(pos[2]-spec.die_rest_z)
    yaw=abs(yaw_of_die(quat))
    if task.level==1:
        radians=np.deg2rad(yaw)
        extent=spec.dice.size/2*(abs(np.cos(radians))+abs(np.sin(radians)))
        outside=np.maximum(np.abs(pos[:2]-spec.zone.centre)+extent-spec.zone.inner/2,0.)
        top_angle=min(angle(rotation@np.asarray(n),up) for n in normals.values())
        orientation_error=top_angle
        orientation_gate=gate(top_angle,np.deg2rad(5),np.deg2rad(25))
    elif task.level==3:
        outside=np.maximum(np.abs(pos[:2]-spec.slot.centre)-spec.slot.centre_tol(spec.dice.size),0.)
        local_top=np.asarray(normals[task.goal_face],float)
        local_front=np.asarray(normals[task.goal_front],float)
        local_basis=np.column_stack([local_top,local_front,np.cross(local_top,local_front)])
        world_basis=np.column_stack([up,front,np.cross(up,front)])
        goal_rotation=world_basis@local_basis.T
        orientation_error=float(np.arccos(np.clip((np.trace(goal_rotation.T@rotation)-1)/2,-1.,1.)))
        top_angle=angle(rotation@local_top,up)
        front_angle=angle(rotation@local_front,front)
        orientation_gate=(gate(top_angle,np.deg2rad(5),np.deg2rad(25))
                          *gate(yaw,spec.slot.yaw_tol_deg,spec.slot.yaw_tol_deg+20)
                          *gate(front_angle,np.deg2rad(45),np.deg2rad(70)))
    else:
        # L2 accepts any xy inside the mat. No arbitrary flip-station destination.
        bounds=np.array([spec.mat.x_range,spec.mat.y_range])
        outside=np.maximum(bounds[:,0]-pos[:2],0)+np.maximum(pos[:2]-bounds[:,1],0)
        top_angle=angle(rotation@np.asarray(normals[task.goal_face],float),up)
        orientation_error=top_angle
        orientation_gate=gate(top_angle,np.deg2rad(5),np.deg2rad(25))
        if task.turn_deg is not None:
            turn_error=abs((yaw_change(quat0,quat)-task.turn_deg+180)%360-180)
            orientation_error=.5*(top_angle+np.deg2rad(turn_error))
            orientation_gate*=gate(turn_error,15.,35.)
    xy_error=float(np.linalg.norm(outside))
    position_error=float(np.hypot(xy_error,height))
    position_score=float(np.exp(-position_error/.065))
    orientation_score=1.-orientation_error/np.pi
    position_weight=.8 if task.level==1 else .5
    goal=position_weight*position_score+(1-position_weight)*orientation_score
    completion=gate(xy_error,0.,.025)*gate(height,.003,.03)*orientation_gate
    distance=float(np.linalg.norm(pos-np.asarray(grip,float)))
    near=float(np.exp(-distance/.055))
    retreat=float(smoothstep((distance-.02)/.04))
    stage=(1.-completion)*near+completion*(1.+retreat)
    phi=.7*goal+.3*stage
    return dict(phi=float(phi),position_error=position_error,orientation_error=orientation_error,
                goal=float(goal),completion=float(completion),near=near,retreat=retreat)

def transition(previous,current,success,ticks):
    # True success is terminal with V=0 and Phi=0. Time limits keep Phi and bootstrap.
    return (0. if success else current)-previous+5.*bool(success)-.00025*ticks
