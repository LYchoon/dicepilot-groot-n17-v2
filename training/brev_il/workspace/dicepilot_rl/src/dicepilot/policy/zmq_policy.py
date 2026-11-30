"""ZMQ policy server / client: serves a LeRobot policy from the host venv (envs/policy, lerobot 0.6.2) to the
Isaac container (lerobot 0.4.3), for closed-loop evaluation of the DicePilot skill policies. Trimmed from
old/src/policy_eval/zmq_policy.py; wire protocol as in the Workshop gr00t client (REQ/REP, msgpack, numpy arrays as
.npy bytes). No Isaac imports.

Endpoints
  ping                          -> {"status": "ok"}
  info                          -> {"name", "path", "type", "n_action_steps", "input_features", "lerobot", "load_s"}
  reset   {"task": str}         -> {"ok": True}         (clears the policy's observation and action queues)
  condition {"task": str, "side": uint8[480, 640, 3] rendered side view at the hand-over, "coded": bool,
             "vector": float32[32] (optional: use these numbers as they are)}
          -> {"condition": float32[32], "ms": float}   (unified policies, --condition txt|vlm; cleared by reset; every
             get_action then carries it as observation.environment_state)
  get_action {"observation": {"observation.state": float32[6] (LeRobot units),
                              "observation.images.<cam>": uint8[H, W, 3], "task": str}}
          -> {"action": float32[6] (LeRobot units), "infer_ms": float, "new_chunk": bool}
     Call it at every control step: the policy keeps its own observation history (n_obs_steps) and action queue
     (n_action_steps), exactly as lerobot's select_action does on a robot.
  kill

Frame path. The training frames are not what the simulator renders: they were stored as AV1 video at 640 x 480
(recorder, crf 30), decoded, area-scaled to 320 x 240 and stored again as H.264 (skill datasets, crf 18). A policy
trained on them reacts to the missing compression: fed clean rendered frames, pp_full@20k stayed at the start pose
for a whole chunk in 15 of 15 samples, and moved in 15 of 15 once the frames had gone through H.264 (2026-11-13).
So the client sends the full-size rendered frames and the server brings them to the policy's input size through
the same codecs (--frame_path av1+h264, the default). `h264` skips the AV1 pass, `clean` only averages 2 x 2.
Frames that already have the policy's size are passed through untouched.

Server (host venv):
  source envs/policy_activate.sh && export ZMQ_POLICY_TOKEN=<random>
  CUDA_VISIBLE_DEVICES=0 python -m dicepilot.policy.zmq_policy --policy <run>/checkpoints/030000/pretrained_model \\
      --host 172.20.0.1 --port 5556
"""
from __future__ import annotations

import argparse
import io
import os
import time
from typing import Any, Callable

import msgpack
import numpy as np
import zmq


class MsgSerializer:
    @staticmethod
    def to_bytes(data: Any) -> bytes:
        return msgpack.packb(data, default=MsgSerializer.encode)

    @staticmethod
    def from_bytes(data: bytes) -> Any:
        return msgpack.unpackb(data, object_hook=MsgSerializer.decode)

    @staticmethod
    def decode(obj):
        if isinstance(obj, dict) and "__ndarray_class__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        return obj

    @staticmethod
    def encode(obj):
        if isinstance(obj, np.generic):
            obj = np.asarray(obj)
        if isinstance(obj, np.ndarray):
            buf = io.BytesIO()
            np.save(buf, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": buf.getvalue()}
        return obj


class PolicyServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 5556, token: str | None = None):
        self.token = token or None
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.REP)
        self.sock.bind(f"tcp://{host}:{port}")
        self.running = True
        self.endpoints: dict[str, tuple[Callable, bool]] = {}
        self.register("ping", lambda: {"status": "ok"}, False)
        self.register("kill", self._kill, False)

    def _kill(self):
        self.running = False
        return {"ok": True}

    def register(self, name: str, fn: Callable, requires_input: bool = True):
        self.endpoints[name] = (fn, requires_input)

    def run(self):
        print(f"[zmq_policy] listening on {self.sock.getsockopt_string(zmq.LAST_ENDPOINT)}", flush=True)
        while self.running:
            msg = self.sock.recv()
            try:
                req = MsgSerializer.from_bytes(msg)
                if self.token is not None and req.get("api_token") != self.token:
                    self.sock.send(MsgSerializer.to_bytes({"error": "unauthorized"}))
                    continue
                fn, needs = self.endpoints[req.get("endpoint", "get_action")]
                res = fn(**req.get("data", {})) if needs else fn()
                self.sock.send(MsgSerializer.to_bytes(res))
            except Exception as e:  # report to the client instead of dying
                import traceback
                traceback.print_exc()
                self.sock.send(MsgSerializer.to_bytes({"error": f"{type(e).__name__}: {e}"}))


class PolicyClient:
    def __init__(self, host: str = "localhost", port: int = 5556, timeout_ms: int = 120000, token: str | None = None):
        self.token = token or None
        self.ctx = zmq.Context()
        self.host, self.port, self.timeout_ms = host, port, timeout_ms
        self._init_socket()

    def _init_socket(self):
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(f"tcp://{self.host}:{self.port}")

    def ping(self) -> bool:
        try:
            self.call_endpoint("ping", requires_input=False)
            return True
        except zmq.error.ZMQError:
            self.sock.close()
            self._init_socket()
            return False

    def call_endpoint(self, endpoint: str, data: dict | None = None, requires_input: bool = True):
        req = {"endpoint": endpoint}
        if requires_input:
            req["data"] = data or {}
        if self.token:
            req["api_token"] = self.token
        self.sock.send(MsgSerializer.to_bytes(req))
        res = MsgSerializer.from_bytes(self.sock.recv())
        if isinstance(res, dict) and "error" in res:
            raise RuntimeError(f"policy server error: {res['error']}")
        return res


# ------------------------------------------------------------------------------------------------------------
# server-side LeRobot wrapper (imports lerobot lazily: only the host venv needs it)
# ------------------------------------------------------------------------------------------------------------
def _prepare_obs_fn():
    try:                                    # LeRobot >= 0.6
        from lerobot.policies.utils import prepare_observation_for_inference
    except ImportError:                     # LeRobot 0.4.x
        from lerobot.utils.control_utils import prepare_observation_for_inference
    return prepare_observation_for_inference


def _predict_action_fn():
    try:                                    # LeRobot >= 0.6
        from lerobot.common.control_utils import predict_action
    except ImportError:                     # LeRobot 0.4.x
        from lerobot.utils.control_utils import predict_action
    return predict_action


class FramePath:
    """full-size rendered frame (uint8 H x W x 3) -> policy-size frame, through the codecs of the training data.
    One frame at a time, each coded on its own (the stored videos use a key frame every 2 frames)."""
    MODES = ("av1+h264", "h264", "clean")

    def __init__(self, mode: str, size_hw: tuple[int, int], av1_crf: int = 30, h264_crf: int = 18):
        assert mode in self.MODES, mode
        self.hook = None       # masked frame path (round 2): full-size RGB after the AV1 pass -> policy-size RGB
        os.environ.setdefault("SVT_LOG", "1")          # libsvtav1 otherwise prints its banner for every frame
        self.mode, self.size = mode, tuple(size_hw)
        self.av1 = {"g": "2", "crf": str(av1_crf)}
        self.h264 = {"g": "2", "crf": str(h264_crf)}

    @staticmethod
    def _roundtrip(img, codec, opts, size_hw=None):
        """encode one RGB frame as yuv420p video and decode it again; with size_hw the decoded frame is area-scaled
        in YUV first and converted to RGB after, as `ffmpeg -vf scale=W:H:flags=area -pix_fmt rgb24` does."""
        import av
        buf = io.BytesIO()
        c = av.open(buf, mode="w", format="mp4")
        st = c.add_stream(codec, rate=30)
        st.width, st.height, st.pix_fmt, st.options = img.shape[1], img.shape[0], "yuv420p", opts
        for p in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            c.mux(p)
        for p in st.encode():
            c.mux(p)
        c.close()
        buf.seek(0)
        d = av.open(buf)
        fr = next(d.decode(video=0))
        if size_hw is not None and (fr.height, fr.width) != tuple(size_hw):
            fr = fr.reformat(width=size_hw[1], height=size_hw[0], format="yuv420p", interpolation="AREA")
        out = fr.to_ndarray(format="rgb24")
        d.close()
        return out

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if img.shape[:2] == self.size:
            return img
        h, w = self.size
        fy, fx = img.shape[0] // h, img.shape[1] // w
        assert img.shape[0] == fy * h and img.shape[1] == fx * w, f"frame {img.shape} is not a multiple of {self.size}"
        if self.hook is not None:
            assert self.mode == "av1+h264", "the masked frame path is defined for av1+h264 only"
            small = self.hook(self._roundtrip(np.ascontiguousarray(img), "libsvtav1", self.av1))
            assert small.shape[:2] == self.size, small.shape
            return self._roundtrip(np.ascontiguousarray(small), "libx264", self.h264)
        if self.mode == "av1+h264":
            small = self._roundtrip(np.ascontiguousarray(img), "libsvtav1", self.av1, size_hw=self.size)
        else:
            small = img.reshape(h, fy, w, fx, 3).astype(np.float32).mean((1, 3)).round().astype(np.uint8)
        if self.mode == "clean":
            return small
        return self._roundtrip(np.ascontiguousarray(small), "libx264", self.h264)


class LeRobotServedPolicy:
    def __init__(self, path: str, device: str = "cuda", n_action_steps: int | None = None, dtype: str | None = None,
                 image_keys: list[str] | None = None, image_shape=(3, 480, 640), frame_path: str = "av1+h264",
                 mask_port: int | None = None, conditioner=None):
        import torch
        import lerobot
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        t0 = time.time()
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path = path
        cfg.device = device
        if getattr(cfg, "compile_model", False):   # training speed-up only; a served policy does not need it
            cfg.compile_model = False
        if n_action_steps:
            cfg.n_action_steps = int(n_action_steps)
        pre_over = {"device_processor": {"device": device}}
        if image_keys:   # checkpoints without cameras in input_features (dm05_base) need them declared
            for k in image_keys:
                cfg.input_features.setdefault(k, PolicyFeature(type=FeatureType.VISUAL, shape=tuple(image_shape)))
            if hasattr(cfg, "image_keys"):
                cfg.image_keys = list(image_keys)
            if cfg.type == "dm05":
                pre_over["dm05_tokenizer_processor"] = {"image_keys": list(image_keys)}
        cls = get_policy_class(cfg.type)
        self.policy = cls.from_pretrained(path, config=cfg)
        if dtype:
            self.policy.to(getattr(torch, dtype))
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=path, preprocessor_overrides=pre_over)
        self.cfg, self.path, self.device = cfg, path, torch.device(device)
        self.load_s = time.time() - t0
        self.task = ""
        self.torch = torch
        self.lerobot_version = lerobot.__version__
        self._predict = _predict_action_fn()
        self.frame_paths = {k: FramePath(frame_path, tuple(v.shape[-2:])) for k, v in cfg.input_features.items()
                            if k.startswith("observation.images.")}
        self.frame_path = frame_path
        self.mask = None
        if mask_port:           # side view through dicepilot.perception.mask_server (non-target dice painted out)
            self.mask = PolicyClient("127.0.0.1", int(mask_port), token=os.environ.get("ZMQ_POLICY_TOKEN"))
            self.mask_ms = []
            self.frame_paths["observation.images.side"].hook = self._mask
        from concurrent.futures import ThreadPoolExecutor
        self._pool = ThreadPoolExecutor(max_workers=max(1, len(self.frame_paths)))
        self.conditioner, self.env_state = conditioner, None
        assert (conditioner is not None) == ("observation.environment_state" in cfg.input_features), \
            "--condition goes with a policy that takes observation.environment_state"
        self.policy.reset()

    def _frames(self, obs: dict) -> dict:
        """bring every camera frame to the policy's size through the training codecs (cameras in parallel)."""
        keys = [k for k in obs if k in self.frame_paths]
        outs = self._pool.map(lambda k: self.frame_paths[k](np.asarray(obs[k])), keys)
        return {**obs, **dict(zip(keys, outs))}

    def info(self):
        return {"name": self.path.rstrip("/").split("/")[-1], "path": self.path, "type": self.cfg.type,
                "n_action_steps": int(getattr(self.cfg, "n_action_steps", 1)), "load_s": round(self.load_s, 1),
                "lerobot": self.lerobot_version, "frame_path": self.frame_path, "mask": self.mask is not None,
                "condition": None if self.conditioner is None else self.conditioner.kind,
                "gpu_mem_gb": round(self.torch.cuda.max_memory_allocated() / 1e9, 2) if self.device.type == "cuda" else None,
                "input_features": {k: list(v.shape) for k, v in self.cfg.input_features.items()},
                "output_features": {k: list(v.shape) for k, v in self.cfg.output_features.items()}}

    def _mask(self, full):
        r = self.mask.call_endpoint("mask", {"image": full})
        self.mask_ms.append(float(r["ms"]))
        return np.asarray(r["image"])

    def reset(self, task: str = "", dice_px=None, target=None):
        self.task = task
        self.env_state = None
        self.policy.reset()
        if self.mask is not None:
            if dice_px is None or target is None:
                raise ValueError("this server masks the side view: reset needs dice_px and target")
            self.mask.call_endpoint("reset", {"dice_px": np.asarray(dice_px, np.float32), "target": int(target)})
        return {"ok": True}

    def condition(self, task: str = "", side=None, coded: bool = False, vector=None):
        t0 = time.perf_counter()
        check = None
        if vector is not None:
            v = np.asarray(vector, np.float32).reshape(-1)
        elif self.conditioner.kind == "vlm" and side is not None and not coded:
            v, check = self.conditioner.with_clean_check(task, side)
        else:
            v = self.conditioner(task, side, coded)
        assert v.shape == tuple(self.cfg.input_features["observation.environment_state"].shape), v.shape
        self.env_state = v
        return {"condition": v, "ms": (time.perf_counter() - t0) * 1000.0, "clean_check": check}

    def _with_condition(self, obs: dict) -> dict:
        if self.conditioner is None:
            return obs
        if self.env_state is None:
            raise RuntimeError("unified policy: call 'condition' after 'reset' and before 'get_action'")
        return {**obs, "observation.environment_state": self.env_state}

    def _queue_empty(self) -> bool:
        q = getattr(self.policy, "_queues", None)
        if isinstance(q, dict) and "action" in q:
            return len(q["action"]) == 0
        q = getattr(self.policy, "_action_queue", None)
        return q is None or len(q) == 0

    def get_action(self, observation: dict):
        torch = self.torch
        tf = time.perf_counter()
        obs = self._with_condition(self._frames({k: v for k, v in observation.items() if k != "task"}))
        frame_ms = (time.perf_counter() - tf) * 1000.0
        task = observation.get("task", self.task) or self.task
        new_chunk = self._queue_empty()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        act = self._predict(observation=obs, policy=self.policy, device=self.device, preprocessor=self.pre,
                            postprocessor=self.post, use_amp=bool(getattr(self.cfg, "use_amp", False)), task=task,
                            robot_type="so101_follower")
        ms = (time.perf_counter() - t0) * 1000.0
        a = act.detach().float().cpu().numpy().reshape(-1)
        out = a[:6].astype(np.float32)
        return {"action": out, "raw_policy_action": a.astype(np.float32), "infer_ms": ms, "frame_ms": frame_ms,
                "new_chunk": bool(new_chunk)}

    def get_action_chunk(self, observation: dict):
        """Whole chunk (n_action_steps x 6, LeRobot units) for one observation; the CLIENT keeps the queue, so images
        cross the wire once per chunk (Workshop GR00TRemotePolicy pattern)."""
        torch = self.torch
        obs = self._with_condition(self._frames({k: v for k, v in observation.items() if k != "task"}))
        task = observation.get("task", self.task) or self.task
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            batch = _prepare_obs_fn()(obs, self.device, task, "so101_follower")
            batch = self.pre(batch)
            chunk = self.policy.predict_action_chunk(batch)[:, : int(getattr(self.cfg, "n_action_steps", 1))]
            chunk = self.post(chunk)
        a = chunk[0].detach().float().cpu().numpy()                    # (T, D)
        ms = (time.perf_counter() - t0) * 1000.0
        out = a[:, :6]
        return {"actions": out.astype(np.float32), "raw_policy_actions": a.astype(np.float32), "infer_ms": ms}


def main():
    ap = argparse.ArgumentParser(description="Serve a LeRobot policy over ZMQ (dicepilot.policy.zmq_policy).")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_action_steps", type=int, default=None)
    ap.add_argument("--dtype", default=None, help="e.g. bfloat16")
    ap.add_argument("--image_keys", default="",
                    help="declare these cameras when the checkpoint has none (dm05_base); '' = keep the checkpoint's")
    ap.add_argument("--image_shape", default="3,480,640")
    ap.add_argument("--frame_path", default="av1+h264", choices=FramePath.MODES,
                    help="how full-size frames from the client are brought to the policy's input size (see the top)")
    ap.add_argument("--mask_port", type=int, default=None,
                    help="port of dicepilot.perception.mask_server on this host: the side view is masked after the AV1 pass")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address; for the rootless 'teleop' container use a host-local bridge address such as 172.20.0.1 "
                         "(never the public interface). Requests must carry $ZMQ_POLICY_TOKEN when it is set.")
    ap.add_argument("--condition", choices=["txt", "vlm"], default=None,
                    help="unified policy (dicepilot.policy.condition): how the 'condition' endpoint turns the command "
                         "(+ side view) into observation.environment_state")
    ap.add_argument("--condition_dir", default=None, help="pca_<kind>.npz from scripts/data/skill_conditions.py")
    ap.add_argument("--vlm_host", default="127.0.0.1")
    ap.add_argument("--vlm_port", type=int, default=None, help="scripts/eval/vlm_condition_server.py (condition vlm)")
    a = ap.parse_args()
    cond = None
    if a.condition:
        from dicepilot.policy.condition import Conditioner
        cond = Conditioner(a.condition, a.condition_dir, a.device, a.vlm_host, a.vlm_port,
                           token=os.environ.get("ZMQ_POLICY_TOKEN"))
    pol = LeRobotServedPolicy(a.policy, a.device, a.n_action_steps, a.dtype,
                              image_keys=[k for k in a.image_keys.split(",") if k] or None,
                              image_shape=tuple(int(v) for v in a.image_shape.split(",")), frame_path=a.frame_path,
                              mask_port=a.mask_port, conditioner=cond)
    print(f"[zmq_policy] loaded {a.policy} in {pol.load_s:.1f} s: {pol.info()}", flush=True)
    srv = PolicyServer(host=a.host, port=a.port, token=os.environ.get("ZMQ_POLICY_TOKEN"))
    srv.register("info", pol.info, False)
    srv.register("reset", pol.reset)
    srv.register("get_action", pol.get_action)
    srv.register("condition", pol.condition)
    srv.register("get_action_chunk", pol.get_action_chunk)
    srv.run()


if __name__ == "__main__":
    main()
