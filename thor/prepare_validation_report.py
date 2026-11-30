"""Create an on-site report template; checks stay false until explicitly observed."""
import argparse,json,platform
from pathlib import Path
from hardware_adapter import configuration_sha256
from policy_adapter import sha256

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--config',required=True);p.add_argument('--probe',required=True)
p.add_argument('--output',required=True)
a=p.parse_args()
config=json.loads(Path(a.config).read_text());probe=json.loads(Path(a.probe).read_text())
if probe.get('kind')!='offline_inference_probe_not_motion_authorization' or probe.get('machine')!='aarch64' or probe.get('host')!=platform.node():
    raise ValueError('Run this on the same Thor after its actual inference probe')
if probe['checkpoint_sha256']!=config['policy']['checkpoint_sha256'] or probe['model_kind']!=config['policy']['kind']:
    raise ValueError('Probe and chosen policy differ')
report=dict(kind='thor_real_preflight',configuration_sha256=configuration_sha256(config),
            checkpoint_sha256=probe['checkpoint_sha256'],inference_probe=str(Path(a.probe).resolve()),
            inference_probe_sha256=sha256(a.probe),operator='REPLACE_ON_SITE',
            notes='Fill checks only after observing them on this physical system. This template does not arm it.')
for role in ('follower','leader'):report[role+'_calibration_sha256']=config['hardware'][role]['calibration_sha256']
for key in ('thor_inference_passed','joint_mapping_checked','camera_identity_checked','leader_clutch_checked','stop_checked','retreat_checked'):
    report[key]=False
Path(a.output).write_text(json.dumps(report,indent=2))
print('Created non-authorizing report template:',a.output)
