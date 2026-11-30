"""Evaluate the frozen imitation policy with the simulator's native completion flag."""
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import torch


def write_video(path, frames, label, success):
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x512", "-r", "15/4", "-i", "-", "-an", "-c:v", "libx264",
               "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for side, wrist, tick in frames:
                image = Image.new("RGB", (1280,512))
                for x, jpeg in [(0,side),(640,wrist)]:
                    frame = Image.open(io.BytesIO(jpeg)).convert("RGB")
                    assert frame.size == (640,480)
                    image.paste(frame,(x,0))
                text = f"GR00T N1.7 BC 10000   |   {label}   |   {'SUCCESS' if success else 'FAILURE'}   |   {tick/30:.1f} s"
                ImageDraw.Draw(image).text((12,488),text,fill="white")
                ImageDraw.Draw(image).text((650,488),"Wrist camera",fill="white")
                encoder.stdin.write(image.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")


def evaluate(action, rpc, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    results = []
    for split, seed in [("test",62890),('validation',18370),('seen',74980)]:
        for offset in (0,4):
            torch.manual_seed(seed+offset)
            obs, labels = rpc("reset",(split,seed+offset,offset))
            instructions = list(obs[2])
            done = np.zeros(len(labels),bool)
            ticks = np.zeros(len(labels),int)
            frames = [[(obs[1]["side"][i],obs[1]["wrist"][i],0)] for i in range(len(labels))]
            while not done.all():
                active = np.flatnonzero(~done)
                commands,_ = action(obs,False)
                obs, _, done, wins, elapsed = rpc("step",commands)
                ticks += elapsed
                for i in active:
                    frames[i].append((obs[1]["side"][i],obs[1]["wrist"][i],ticks[i]))
            for i,label in enumerate(labels):
                success = bool(wins[i])
                result = dict(split=split,seed=seed+offset,slot=i,task=label,instruction=instructions[i],
                              success=success,ticks=int(ticks[i]))
                path = folder / ("bc-success.mp4" if success else "bc-failure.mp4")
                if success and int(ticks[i]) > 30:
                    path = folder / "bc-active-success.mp4"
                if not path.exists():
                    write_video(path,frames[i],label,success)
                    result["video"] = path.name
                results.append(result)
            (folder/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2))
    val = [r["success"] for r in results if r["split"]=="validation"]
    return sum(val)/len(val)
