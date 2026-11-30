"""PPO on the explicit joint policy p(z) N(y; flow_theta(obs,z), sigma^2 I)."""
import argparse
import fcntl
import io
import json
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from multiprocessing.connection import Client
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from transformers.feature_extraction_utils import BatchFeature
from gr00t.policy.gr00t_policy import Gr00tPolicy, MessageType, _rec_to_dtype

p = argparse.ArgumentParser()
p.add_argument('--chunks', type=int, default=2)
p.add_argument('--iterations', type=int, default=1)
p.add_argument('--sigma', type=float, default=.03)
p.add_argument('--seed', type=int, default=720001)
p.add_argument('--socket', default='/rl/remote-env.sock')
p.add_argument('--output', type=Path, required=True)
p.add_argument('--evaluate50', action='store_true')
p.add_argument('--reuse-baseline', action='store_true')
p.add_argument('--resume', type=Path)
p.add_argument('--eval-every', type=int, default=1)
args = p.parse_args()
assert args.sigma > 0 and args.chunks > 0 and args.iterations > 0
assert args.eval_every > 0
args.output.mkdir(parents=True, exist_ok=True)
run_lock = open(args.output/'run.lock','a')
fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
simulator_lock = open(Path(__file__).parent/'simulator.lock','a')
fcntl.flock(simulator_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
torch.manual_seed(args.seed)

def log(**fields):
    print(json.dumps(dict(time=time.time(), **fields)), flush=True)

policy = Gr00tPolicy('NEW_EMBODIMENT', '/rl/kit/model', device='cuda:0')
model = policy.model
weights = torch.load('/rl/bc15000/weights/candidate-15000.pt', weights_only=True, mmap=True)
assert not model.load_state_dict(weights, strict=False).unexpected_keys
del weights
model.eval().requires_grad_(False)
head = model.action_head.float().requires_grad_(True)
head.num_inference_timesteps = 4
assert not head.config.strict_action_padding_mask, 'This experiment requires the deployed padding setting'
opt = torch.optim.AdamW(head.parameters(), lr=1e-7, weight_decay=0., fused=True)
critic = critic_opt = None

def initialize_critic(width):
    network = torch.nn.Sequential(torch.nn.LayerNorm(width),torch.nn.Linear(width,256),torch.nn.Tanh(),torch.nn.Linear(256,1)).cuda()
    optimizer = torch.optim.AdamW(network.parameters(),lr=1e-4,weight_decay=0.)
    return network,optimizer

def copy_to(data, device, index=None):
    return BatchFeature(data={k:(v if index is None else v[index:index+1]).to(device) for k,v in data.items()})

@torch.no_grad()
def encode(obs):
    state, cams, instructions = obs
    states = {'single_arm':state[:,None,:5], 'gripper':state[:,None,5:]}
    items = []
    for i, task in enumerate(instructions):
        video = {k:np.asarray(Image.open(io.BytesIO(v[i])).convert('RGB'))[None] for k,v in cams.items()}
        row = {'video':video, 'language':{policy.language_key:[task]}, 'state':{k:v[i] for k,v in states.items()}}
        message = policy._to_vla_step_data(row)
        items.append(policy.processor([{'type':MessageType.EPISODE_STEP.value,'content':message}]))
    inputs = _rec_to_dtype(policy.collate_fn(items), dtype=torch.bfloat16)['inputs']
    vi, ai = model.prepare_input(inputs)
    features = model.backbone(vi)
    features = {k:features[k] for k in ('backbone_features','backbone_attention_mask','image_mask') if k in features}
    ai = {k:ai[k] for k in ('state','embodiment_id','action_mask') if k in ai}
    return features, ai, states

def mean_action(features, inputs, z):
    # Use the official implementation, bypassing only its no_grad decorator.
    with torch.autocast('cuda', dtype=torch.bfloat16):
        encoded = head._encode_features(copy_to(features,'cuda'), copy_to(inputs,'cuda'))
        with patch.object(torch, 'randn', return_value=z):
            out = type(head).get_action_with_features.__wrapped__(
                head, encoded.backbone_features, encoded.state_features,
                inputs['embodiment_id'].to('cuda'), copy_to(features,'cuda'), copy_to(inputs,'cuda'))
    return out['action_pred'].float()

def critic_input(features, inputs):
    f = features['backbone_features'].float()
    mask = features['backbone_attention_mask'].float().unsqueeze(-1)
    pooled = (f*mask).sum(1)/mask.sum(1).clamp_min(1)
    return torch.cat([pooled,inputs['state'].flatten(1).float()],dim=-1)

def logprob(y, mean):
    return torch.distributions.Normal(mean,args.sigma).log_prob(y).sum((-1,-2))

def connection_timeout(signum, frame):
    raise TimeoutError('connect')

previous_alarm = signal.signal(signal.SIGALRM,connection_timeout)
signal.alarm(240)
try:
    conn = Client(args.socket, family='AF_UNIX')
finally:
    signal.alarm(0)
    signal.signal(signal.SIGALRM,previous_alarm)
def rpc(method,arg):
    conn.send((method,arg))
    if not conn.poll(240): raise TimeoutError(method)
    return conn.recv()

@torch.no_grad()
def eval_action(obs, collect=False):
    features,inputs,states = encode(obs)
    batch = len(obs[0])
    z = torch.randn(size=(batch,head.config.action_horizon,head.action_dim),device='cuda',dtype=torch.bfloat16)
    full = torch.cat([mean_action(copy_to(features,'cuda',i),copy_to(inputs,'cuda',i),z[i:i+1]) for i in range(batch)])
    noise = torch.randn(size=(batch,8,6),device='cuda',dtype=torch.float32)
    full[:,:8,:6] += args.sigma*noise
    decoded = policy.processor.decode_action(full.cpu().numpy(),policy.embodiment_tag,states)
    commands = np.concatenate([decoded['single_arm'],decoded['gripper']],-1)[:,:8]
    commands[:,:,:5] = commands[:,:,:5].clip(-100,100)
    commands[:,:,5] = commands[:,:,5].clip(0,100)
    return commands,None

metadata = dict(reward_version='geometry_stage_v2',l2_position='distance to legal mat xy set and rest height',success_terminal_potential=0.,policy='latent_conditioned_gaussian',sigma=args.sigma,base_step=15000,
    base_revision='373d34e2723d928870157d07dc216a19a624b5bb',flow_steps=4,executed_actions=8,
    gamma=1.,gae_lambda_per_8_ticks=.95,critic_architecture='pooled_backbone_and_state_LayerNorm_Linear256_Tanh_Linear1',
    seed=args.seed,timeout_definition='done and not won in production-sim.py',
    logprob='sum over raw 8x6 Gaussian auxiliary action conditioned on fixed z; decode and clip in environment')
best = -1.
start_iteration = 0
resume_path = args.output/'last.pt'
if not resume_path.exists():
    resume_path = args.resume
resume_pending = False
if resume_path is not None:
    checkpoint = torch.load(resume_path,weights_only=True,map_location='cpu',mmap=True)
    for key in ('reward_version','policy','sigma','base_step','base_revision','flow_steps','executed_actions','gamma','gae_lambda_per_8_ticks','seed'):
        assert checkpoint[key] == metadata[key], f'Resume configuration differs for {key}'
    head.load_state_dict(checkpoint['head'])
    opt.load_state_dict(checkpoint['optimizer'])
    critic,critic_opt = initialize_critic(checkpoint['critic']['0.weight'].numel())
    critic.load_state_dict(checkpoint['critic'])
    critic_opt.load_state_dict(checkpoint['critic_optimizer'])
    start_iteration = checkpoint['iteration']
    best = checkpoint['best']
    resume_pending = checkpoint.get('pending_evaluation',False)
    if 'torch_rng' in checkpoint:
        torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
    if not (args.output/'best.pt').exists():
        shutil.copy2(resume_path.parent/'best.pt',args.output/'best.tmp')
        os.replace(args.output/'best.tmp',args.output/'best.pt')
    incumbent=torch.load(args.output/'best.pt',weights_only=True,map_location='cpu',mmap=True)
    for key in ('reward_version','policy','sigma','base_step','base_revision','flow_steps','executed_actions'):
        assert incumbent[key] == metadata[key], f'Best checkpoint configuration differs for {key}'
    best=max(best,incumbent['success_rate'])
    log(resumed_iteration=start_iteration,resume_path=str(resume_path),best=best,
        best_epoch=incumbent['epoch'],rng_restored='torch_rng' in checkpoint)
    del checkpoint,incumbent
if args.evaluate50:
    sys.path.insert(0,'/rl/bc15000/nft')
    from validation50 import evaluate
if args.evaluate50 and resume_path is None:
    if args.reuse_baseline:
        baseline=json.loads((args.output/'validation50-epoch-0.json').read_text())
        best=baseline['successes']/baseline['n']
    else:
        best = evaluate(eval_action,rpc,args.output,0)
    torch.save(dict(head=head.state_dict(),epoch=0,success_rate=best,**metadata),args.output/'best.tmp')
    os.replace(args.output/'best.tmp',args.output/'best.pt')

def save_last(completed, score=None, pending_evaluation=False):
    checkpoint=dict(head=head.state_dict(),critic=critic.state_dict(),optimizer=opt.state_dict(),critic_optimizer=critic_opt.state_dict(),
        iteration=completed,success_rate=score,best=best,pending_evaluation=pending_evaluation,
        torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),**metadata)
    torch.save(checkpoint,args.output/'last.tmp')
    os.replace(args.output/'last.tmp',args.output/'last.pt')

def validate(completed):
    global best
    score=evaluate(eval_action,rpc,args.output,completed)
    if score>best:
        best=score
        torch.save(dict(head=head.state_dict(),epoch=completed,success_rate=score,**metadata),args.output/'best.tmp')
        os.replace(args.output/'best.tmp',args.output/'best.pt')
    save_last(completed,score)
    log(validation_iteration=completed,latest=score,best=best)

if resume_pending:
    assert args.evaluate50, 'Resume requires finishing pending evaluation'
    validate(start_iteration)

log(policy='latent_conditioned_gaussian',reward_version=metadata['reward_version'],
    initialization='BC15000_fresh' if start_iteration==0 else 'resume',
    sigma_normalized=args.sigma,gamma=1.,gae_lambda_per_8_ticks=.95,
    trainable_head=sum(p.numel() for p in head.parameters()),backbone_trainable=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad))
for iteration in range(start_iteration,args.iterations):
    if (args.output/'STOP').exists():
        log(stopped_at_iteration=iteration)
        break
    started=time.monotonic()
    obs, labels = rpc('reset',('train',args.seed+iteration,(2*iteration)%8))
    log(starting_iteration=iteration+1,tasks=labels,task_offset=(2*iteration)%8)
    done = np.zeros(len(labels),bool)
    rows = []
    for chunk in range(args.chunks):
        features, inputs, states = encode(obs)
        ci = critic_input(features,inputs).detach()
        if critic is None:
            critic,critic_opt = initialize_critic(ci.shape[-1])
        with torch.no_grad():
            z = torch.randn((len(labels),head.config.action_horizon,head.action_dim),device='cuda',dtype=torch.bfloat16)
            full = torch.cat([mean_action(copy_to(features,'cuda',i),copy_to(inputs,'cuda',i),z[i:i+1]) for i in range(len(labels))])
            mean = full[:,:8,:6]
            y = mean + args.sigma*torch.randn_like(mean)
            old_lp = logprob(y,mean)
            value = critic(ci).squeeze(-1)
            sampled = full.clone()
            sampled[:,:8,:6] = y
            decoded = policy.processor.decode_action(sampled.cpu().numpy(),policy.embodiment_tag,states)
            commands = np.concatenate([decoded['single_arm'],decoded['gripper']],-1)[:,:8]
            commands[:,:,:5] = commands[:,:,:5].clip(-100,100)
            commands[:,:,5] = commands[:,:,5].clip(0,100)
        active = ~done
        obs,reward,done,won,elapsed = rpc('step',commands)
        nf,ni,_ = encode(obs)
        with torch.no_grad(): next_value = critic(critic_input(nf,ni)).squeeze(-1).cpu()
        next_value[torch.as_tensor(done & won)] = 0
        rows.append(dict(features=copy_to(features,'cpu'),inputs=copy_to(inputs,'cpu'),z=z.cpu(),y=y.cpu(),
                         old_lp=old_lp.cpu(),value=value.cpu(),ci=ci.cpu(),next_value=next_value,
                         reward=torch.as_tensor(reward,dtype=torch.float32),done=torch.as_tensor(done),
                         active=torch.as_tensor(active),elapsed=torch.as_tensor(elapsed)))
        log(iteration=iteration,chunk=chunk,reward=np.asarray(reward).tolist(),wins=won.tolist(),elapsed=elapsed.tolist())
        if done.all(): break
    gae = torch.zeros(len(labels))
    for row in reversed(rows):
        delta = row['reward']+row['next_value']-row['value']
        gae = delta + (.95**(row['elapsed']/8))*(~row['done'])*gae
        row['advantage'] = gae.clone()
        row['target'] = gae+row['value']
    samples = [(row,i) for row in rows for i in range(len(labels)) if row['active'][i]]
    advantage = torch.stack([row['advantage'][i] for row,i in samples])
    advantage = (advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(1e-6)
    probe = next(head.model.parameters())
    before = probe.detach().flatten()[:4096].clone()
    losses,ratios = [],[]
    # Two PPO passes on fixed z/y/log-prob. Microbatch one limits activation memory.
    for update in range(2):
        audit=[]
        opt.zero_grad(set_to_none=True)
        critic_opt.zero_grad(set_to_none=True)
        for j,(row,i) in enumerate(samples):
            f,ai = copy_to(row['features'],'cuda',i),copy_to(row['inputs'],'cuda',i)
            mean = mean_action(f,ai,row['z'][i:i+1].cuda())[:,:8,:6]
            lp = logprob(row['y'][i:i+1].cuda(),mean)
            ratio = (lp-row['old_lp'][i].cuda()).exp()
            if update==0:
                ratios.append(float(ratio.detach()))
                assert torch.allclose(ratio,torch.ones_like(ratio),atol=.005,rtol=.005), 'old policy ratio mismatch'
            adv = advantage[j].cuda()
            actor_loss = -torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            predicted = critic(row['ci'][i:i+1].cuda()).squeeze()
            value_loss = .5*(predicted-row['target'][i].cuda()).square()
            logratio = lp-row['old_lp'][i].cuda()
            audit.append((float(((ratio-1)-logratio).mean().detach()),float(((ratio-1).abs()>.2).float().mean()),float(value_loss.detach())))
            loss = (actor_loss+value_loss)/len(samples)
            assert torch.isfinite(loss)
            loss.backward()
            losses.append(float(loss.detach()))
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        assert float(norm)>0, 'No action-head gradient'
        torch.nn.utils.clip_grad_norm_(critic.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        critic_opt.step()
        averages=np.mean(audit,axis=0)
        log(iteration=iteration,update=update,gradient_norm=float(norm),approx_kl=float(averages[0]),
            clip_fraction=float(averages[1]),critic_value_loss=float(averages[2]),
            entropy=48*.5*np.log(2*np.pi*np.e*args.sigma**2),std=args.sigma)
    change = float((probe.detach().flatten()[:4096]-before).abs().max())
    assert change>0,'No denoising Transformer parameter change'
    due=args.evaluate50 and ((iteration+1)%args.eval_every==0 or iteration+1==args.iterations)
    save_last(iteration+1,pending_evaluation=due)
    log(completed_iteration=iteration+1,ratio_min=min(ratios),ratio_max=max(ratios),transformer_change=change,
        loss=sum(losses),samples=len(samples),seconds=time.monotonic()-started,max_gpu_gb=torch.cuda.max_memory_allocated()/1e9)
    del rows,samples
    if due:
        validate(iteration+1)
conn.close()
