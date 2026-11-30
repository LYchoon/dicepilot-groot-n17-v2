"""Export a stable trainable-only snapshot without modifying training files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def export(source, directory):
    import torch
    from safetensors.torch import save_file,load_file
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    # An open file descriptor remains on the same inode if training atomically
    # replaces last.pt. Do not hash one pathname then load a different inode.
    with open(source,'rb') as stream:
        before=os.fstat(stream.fileno()); digest=hashlib.file_digest(stream,'sha256').hexdigest()
        stream.seek(0)
        if str(source).endswith('.safetensors'):
            from safetensors.torch import load
            state=load(stream.read())
        else:
            checkpoint=torch.load(stream,map_location='cpu',weights_only=False)
            state=checkpoint['policy']
        after=os.fstat(stream.fileno())
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise RuntimeError('Source was modified in place; use an atomic training checkpoint')
    if not state or not all(isinstance(k,str) and torch.is_tensor(v) for k,v in state.items()):
        raise ValueError('Not a trainable policy state dictionary')
    target=directory/(digest+'.safetensors')
    if not target.exists():
        fd,name=tempfile.mkstemp(prefix='.export-',dir=directory);os.close(fd)
        try:
            save_file({k:v.detach().cpu().contiguous().clone() for k,v in state.items()},name)
            # Refuse to replace an existing frozen export.
            os.link(name,target)
        finally: Path(name).unlink(missing_ok=True)
    with target.open('rb') as stream: exported=hashlib.file_digest(stream,'sha256').hexdigest()
    result=dict(checkpoint=str(target.resolve()),checkpoint_sha256=exported,source_sha256=digest,
                tensors=len(state),trusted_local_source=str(source),format='trainable_only_safetensors')
    (directory/(digest+'.json')).write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('directory')
    a=p.parse_args();print(json.dumps(export(a.source,a.directory),indent=2))
