"""Numerical direction and geometry checks, independent of rendering."""
import json
from types import SimpleNamespace
import numpy as np
from dicepilot.scene.spec import SceneSpec
from dicepilot.scene.faces import quat_for_top,quat_axis_angle,quat_mul,quat_to_mat,face_normals
from rewards import components,transition

spec=SceneSpec()
normals=face_normals(spec.dice.numbering)
up=np.array([0.,0.,1.]); front=np.array([-1.,0.,0.])
def goal_quat(top,forward):
    # Enumerate cube orientations using the existing yaw/top helper and verify axes.
    for yaw in (0,90,180,270):
        q=quat_for_top(top,yaw)
        if np.allclose(quat_to_mat(q)@normals[forward],front):return q
    raise AssertionError((top,forward))

def task(level,top=1,forward=2):
    return SimpleNamespace(level=level,goal_face=top,goal_front=forward,turn_deg=None)

def potential(t,p,q,d):
    return components(spec,t,p,q,q,np.asarray(p)+np.array([0.,0.,d]))

p=np.array([.2,0.,spec.die_rest_z])
q=quat_for_top(1)
t=task(2)
results={}
for yaw in np.linspace(-180,180,17):
    c=potential(t,p,quat_for_top(1,yaw),.06)
    assert c['orientation_error']<1e-7
results['L2_yaw_invariant']=True
for xy in ([.12,0.],[.23,.1]):
    assert potential(t,[*xy,spec.die_rest_z],q,.06)['position_error']==0
results['L2_no_arbitrary_xy_target']=True
for top in range(1,7):
    for forward in range(1,7):
        if forward in (top,7-top):continue
        c=potential(task(3,top,forward),[*spec.slot.centre,spec.die_rest_z],goal_quat(top,forward),.06)
        assert c['orientation_error']<1e-7 and c['completion']==1
results['L3_all_24_goal_rotations']=True
for initial in (-175.,0.,175.):
    q0=quat_for_top(1,initial)
    for turn in (-90.,90.):
        rotate_task=task(2)
        rotate_task.turn_deg=turn
        scores=[]
        for progress in (0.,.25,.5,.75,1.):
            current=quat_mul(quat_axis_angle(up,np.deg2rad(turn*progress)),q0)
            c=components(spec,rotate_task,p,current,q0,p+np.array([0.,0.,.02]))
            scores.append(c['phi'])
        assert np.min(np.diff(scores))>=-1e-7
        assert c['orientation_error']<1e-7 and c['completion']==1
results['CW_CCW_wrapped_yaw_fixed_start']=True
for distance in (0.,.01,.02,.04,.06,.1):
    for level in (2,3):
        t=task(level)
        base=quat_for_top(1) if level==2 else goal_quat(1,2)
        point=p if level==2 else np.array([*spec.slot.centre,spec.die_rest_z])
        values=[potential(t,point,quat_mul(quat_axis_angle([1,0,0],np.deg2rad(a)),base),distance)['phi']
                for a in (180,135,90,60,30,20,10,5,0)]
        assert np.min(np.diff(values))>=-1e-7,(level,distance,values)
    for level in (1,3):
        t=task(level)
        base=quat_for_top(1) if level==1 else goal_quat(1,2)
        centre=spec.zone.centre if level==1 else spec.slot.centre
        values=[potential(t,[centre[0]+dx,centre[1],spec.die_rest_z],base,distance)['phi'] for dx in (.15,.1,.06,.03,.01,0)]
        assert np.min(np.diff(values))>=-1e-7,(level,distance,values)
    values=[potential(task(3),[*spec.slot.centre,spec.die_rest_z+h],goal_quat(1,2),distance)['phi'] for h in (.1,.06,.03,.01,.003,0)]
    assert np.min(np.diff(values))>=-1e-7
results['pose_transport_placement_monotone']=True
bad=quat_for_top(6)
approach=[potential(task(2),p,bad,d)['phi'] for d in (.2,.1,.06,.04,.02)]
assert np.min(np.diff(approach))>0
for level in (1,2,3):
    centre=spec.zone.centre if level==1 else spec.slot.centre if level==3 else p[:2]
    point=[*centre,spec.die_rest_z]
    rotation=goal_quat(1,2) if level==3 else q
    retreat=[potential(task(level),point,rotation,d)['phi'] for d in (0.,.01,.02,.03,.04,.06,.1)]
    assert np.min(np.diff(retreat))>=-1e-7 and retreat[-1]>retreat[0]
results['approach_and_goal_retreat']=True
assert potential(task(3),[*spec.slot.centre,spec.die_rest_z],quat_for_top(6),.02)['completion']==0
assert transition(1.3,1.3,True,8)>0
assert transition(.5,.7,False,8)==.7-.5-.00025*8
results['terminal_positive_timeout_keeps_potential']=True
print(json.dumps(results,indent=2))
