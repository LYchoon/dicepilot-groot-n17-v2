"""Continuous raw PNG frames + append-only control/events, off control thread."""
from pathlib import Path
import json, os, queue, shutil, threading, time

class Recorder:
    def __init__(self,root,metadata,min_free_bytes=2*1024**3,max_queue=120):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=False)
        (self.root/'frames').mkdir();(self.root/'episodes').mkdir()
        (self.root/'session.json').write_text(json.dumps(dict(schema='dicepilot-real-v1',clock='monotonic_ns',wall_time_ns=time.time_ns(),**metadata),indent=2))
        self.min_free_bytes=min_free_bytes;self.queue=queue.Queue(max_queue);self.error=None
        self.thread=threading.Thread(target=self._run,daemon=True,name='recorder');self.thread.start()
    def _put(self,kind,row):
        if self.error:raise RuntimeError('Recorder failed: '+self.error)
        try:self.queue.put_nowait((kind,row))
        except queue.Full:
            self.error='Recorder queue full; collection cannot continue losslessly'
            raise RuntimeError(self.error)
    def event(self,row):self._put('events',row)
    def sample(self,row):self._put('samples',row)
    def frame(self,row):self._put('frames',row)
    def _run(self):
        files={};last_flush=time.monotonic()
        try:
            while True:
                item=self.queue.get()
                if item is None:break
                kind,row=item
                if shutil.disk_usage(self.root).free<self.min_free_bytes:raise OSError('Disk reserve reached')
                if kind=='frames':
                    row=dict(row);images=row.pop('images');paths={}
                    for cam,data in images.items():
                        relative=f'frames/{row.get("episode_id") or "idle"}/{row["index"]:09d}_{cam}.png';p=self.root/relative;p.parent.mkdir(parents=True,exist_ok=True)
                        with p.open('xb') as f:f.write(data)
                        paths[cam]=relative
                    row['images']=paths
                if kind not in files:files[kind]=(self.root/f'{kind}.jsonl').open('a',encoding='utf-8')
                files[kind].write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                if kind=='events' and row.get('episode_id'):
                    episode_dir=self.root/'episodes'/row['episode_id'];episode_dir.mkdir(exist_ok=True)
                    with (episode_dir/'events.jsonl').open('a',encoding='utf-8') as f:
                        f.write(json.dumps(row,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())
                if kind=='events' or time.monotonic()-last_flush>1:
                    for f in files.values():f.flush();os.fsync(f.fileno())
                    last_flush=time.monotonic()
        except BaseException as e:self.error=str(e)
        finally:
            for f in files.values():f.flush();os.fsync(f.fileno());f.close()
    def close(self):
        if self.thread.is_alive():
            try:self.queue.put(None,timeout=2)
            except queue.Full:raise RuntimeError('Recorder could not drain; run check before reuse')
            self.thread.join(timeout=10)
        if self.thread.is_alive():raise RuntimeError('Recorder shutdown timed out; data inspection required')
        if self.error:raise RuntimeError(self.error)
        (self.root/'closed.json').write_text(json.dumps({'closed_wall_time_ns':time.time_ns()}))

def read_jsonl(path):
    rows=[];errors=[]
    if not Path(path).exists():return rows,errors
    for number,line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(),1):
        try:rows.append(json.loads(line))
        except ValueError:errors.append({'path':str(path),'line':number,'error':'partial_or_invalid_json'})
    return rows,errors
