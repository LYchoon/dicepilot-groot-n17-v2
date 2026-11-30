"""Build an initial-frame offline inference request from real saved images."""
import argparse,base64,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--side',required=True);p.add_argument('--wrist',required=True)
p.add_argument('--state',required=True,nargs=6,type=float);p.add_argument('--prompt',required=True)
p.add_argument('--checkpoint-sha256',required=True);p.add_argument('--output',required=True)
a=p.parse_args()
frame=dict(frame_index=0,images={cam:base64.b64encode(Path(getattr(a,cam)).read_bytes()).decode() for cam in ('side','wrist')},camera_timestamps_ns={'side':0,'wrist':0})
request=dict(episode_id='offline-initial-frame-probe',request_id=1,checkpoint_id=a.checkpoint_sha256,
             state=a.state,prompt=a.prompt,frame_index=0,history=[frame]*4,history_valid=[True,False,False,True])
Path(a.output).write_text(json.dumps(request))
