"""N1.7-only inference adapter. No motors, teachers, or training optimizer."""
import hashlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_request(request, checkpoint_id):
    import math
    if request['checkpoint_id'] != checkpoint_id:
        raise ValueError('Checkpoint identity mismatch')
    if not request['episode_id'] or request['request_id'] is None:
        raise ValueError('Missing request identity')
    if len(request['state']) != 6 or not all(math.isfinite(x) for x in request['state']):
        raise ValueError('Expected six finite normalized LeRobot positions')
    if len(request['history']) != 4 or len(request['history_valid']) != 4:
        raise ValueError('Expected initial, t-16, t-8, current frames')
    t = request['frame_index']
    if not isinstance(t, int) or t < 0:
        raise ValueError('Invalid 30 Hz frame index')
    expected = [0, max(0, t-16), max(0, t-8), t]
    if [f['frame_index'] for f in request['history']] != expected:
        raise ValueError('History must come from continuous capture, not inference calls')
    if list(request['history_valid']) != [True, t >= 16, t >= 8, True]:
        raise ValueError('History padding must match training')
    return request


class N17Policy:
    def __init__(self, config):
        import torch
        from safetensors.torch import load_file
        self.config = config
        self.kind = config['kind']
        if self.kind not in ('bc', 'history_future'):
            raise ValueError('Only audited DicePilot N1.7 variants are supported')
        self.path = Path(config['checkpoint']).resolve(strict=True)
        if self.path.suffix!='.safetensors':
            raise ValueError('Export an immutable trainable-only snapshot with prepare_checkpoint.py first')
        # Hash and load the same open inode, including across atomic replacement.
        from safetensors.torch import load
        with self.path.open('rb') as stream:
            snapshot=stream.read()
        self.checkpoint_id=hashlib.sha256(snapshot).hexdigest()
        if self.checkpoint_id != config['checkpoint_sha256']: raise ValueError('Checkpoint SHA256 mismatch')
        state=load(snapshot); del snapshot
        source = Path(__file__).parent / 'reused'
        spec = importlib.util.spec_from_file_location('dicepilot_original_infer', source/'bc_infer.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        self.policy = module.load_policy('bc', config['base_dir'], config['weights_dir'])
        model = self.policy.model
        baseline = load_file(str(Path(config['weights_dir'])/'bc-15000.safetensors'))
        expected = set(baseline)
        del baseline
        if self.kind == 'history_future':
            sys.path.insert(0, str(source))
            from future_action_head import install
            from history_inputs import HistoryIdentity, make_item
            self.make_item = make_item
            install(model.action_head)
            model.history_identity = HistoryIdentity().to('cuda')
            expected |= {k for k in model.state_dict() if k.startswith(('history_identity.', 'action_head.future_tokens.', 'action_head.future_heads.'))}
        if set(state) != expected:
            raise ValueError(f'Unexpected checkpoint keys: missing={len(expected-set(state))}, extra={len(set(state)-expected)}')
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys:
            raise ValueError(result.unexpected_keys)
        del state
        model.eval().requires_grad_(False)
        model.action_head.num_inference_timesteps = 4
        self.policy.processor.eval()

    def infer(self, request):
        import numpy as np
        from PIL import Image
        import torch
        from gr00t.data.types import VLAStepData
        validate_request(request, self.checkpoint_id)
        started = time.monotonic_ns()
        q = np.asarray(request['state'], np.float32).reshape(1, 1, 6)
        def image(frame, cam):
            data = frame['images'][cam]
            return np.asarray(Image.open(io.BytesIO(data)).convert('RGB'))
        with torch.inference_mode():
            if self.kind == 'bc':
                frame = request['history'][-1]
                obs = {'video': {cam: image(frame, cam)[None,None] for cam in ('side','wrist')},
                       'state': {'single_arm': q[...,:5], 'gripper': q[...,5:]},
                       'language': {self.policy.language_key: [[request['prompt']]]}}
                decoded, _ = self.policy.get_action(obs)
            else:
                frames = torch.stack([torch.stack([torch.from_numpy(image(f,c).copy()).permute(2,0,1) for c in ('side','wrist')]) for f in request['history']])
                row = dict(images=frames, state=q[0,0], actions=np.zeros((16,6),np.float32), injected=np.zeros(16,bool), t=request['frame_index'], length=request['frame_index']+17, instruction=request['prompt'])
                processor = self.policy.processor; model = self.policy.model
                item, _, spec = self.make_item(processor,row)
                vi, ai = model.prepare_input(processor.collator([item])['inputs']); ai.pop('action', None)
                counts = model.history_identity.mask_inputs(vi,[spec],model.backbone.model.config.image_token_id)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    features = model.history_identity(model.backbone(vi),counts,[spec])
                    normalized = model.action_head.get_action(features,ai)['action_pred']
                states={'single_arm':q[...,:5], 'gripper':q[...,5:]}
                message=VLAStepData(images={},states={k:v[0] for k,v in states.items()},actions={},text=request['prompt'])
                decoded=processor.decode_action(normalized.float().cpu().numpy(),message.embodiment,states)
        # Preserve raw decoded suggestions for the recorder; controller owns limits.
        actions=np.concatenate([decoded['single_arm'],decoded['gripper']],axis=-1)[0,:16]
        if actions.shape != (16,6) or not np.isfinite(actions).all():
            raise ValueError('Native N1.7 decode did not produce finite 16x6 targets')
        return {**{k:request[k] for k in ('episode_id','request_id','checkpoint_id')},
                'actions': actions.tolist(), 'execution_steps':8, 'flow_steps':4,
                'inference_ns':time.monotonic_ns()-started, 'model_kind':self.kind}

    def close(self):
        import torch
        del self.policy
        torch.cuda.empty_cache()

    def switch_checkpoint(self, config):
        # Called only by the controller's idle/loading transition. Hardware
        # authorization must be renewed for a new checkpoint before policy start.
        self.close()
        self.__init__(config.get('policy',config))


def create_policy(config):
    return N17Policy(config.get('policy', config))


if __name__ == '__main__':
    import argparse
    import base64
    parser=argparse.ArgumentParser(description='Offline N1.7 inference probe; never opens motors')
    parser.add_argument('--config',required=True); parser.add_argument('--request',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    policy=create_policy(json.loads(Path(args.config).read_text()))
    request=json.loads(Path(args.request).read_text())
    for frame in request['history']:
        frame['images']={k:base64.b64decode(v,validate=True) for k,v in frame['images'].items()}
    import platform, statistics
    if args.repeats<1: raise ValueError('repeats must be positive')
    results=[policy.infer(request) for _ in range(args.repeats)]
    processor_dir=Path(policy.config['weights_dir'])/'processor'
    report=dict(kind='offline_inference_probe_not_motion_authorization',host=platform.node(),machine=platform.machine(),
                checkpoint_sha256=policy.checkpoint_id,model_kind=policy.kind,
                processor_sha256={str(p.relative_to(processor_dir)):sha256(p) for p in processor_dir.rglob('*') if p.is_file()},
                latency_seconds=[r['inference_ns']/1e9 for r in results],
                median_seconds=statistics.median(r['inference_ns']/1e9 for r in results),
                samples=results, motors_opened=False,physical_success_tested=False)
    Path(args.output).write_text(json.dumps(report,indent=2))
    policy.close()
