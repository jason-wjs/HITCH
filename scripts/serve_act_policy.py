#!/usr/bin/env python3
"""Lightweight HTTP GPU inference server for a trained LeRobot 0.6.x ACTPolicy checkpoint.

Runs inside the ``lerobot`` GPU environment (e.g. ``/data_sjy/yzh/miniconda/envs/lerobot/bin/python``)
and serves concurrent ``wbc.eval.policy_eval.HttpChunkPolicy`` CPU MuJoCo workers over HTTP.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def load_act_bundle(checkpoint_dir: Path, device: str = "cuda"):
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    ckpt = Path(checkpoint_dir).resolve()
    policy = ACTPolicy.from_pretrained(str(ckpt))
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(policy.config, pretrained_path=str(ckpt))
    return policy, preprocessor, postprocessor


def _checkpoint_digest(ckpt: Path) -> str:
    """Fast content digest of checkpoint config + weight file headers/sizes to detect in-place retrains."""
    h = hashlib.sha256()
    for p in sorted(ckpt.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ckpt))
        st = p.stat()
        h.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}\n".encode())
        with open(p, "rb") as f:
            h.update(f.read(65536))
    return h.hexdigest()[:16]


def run_server(checkpoint_dir: Path, host: str, port: int, device: str) -> None:
    ckpt_resolved = Path(checkpoint_dir).resolve()
    ckpt_digest = _checkpoint_digest(ckpt_resolved)
    policy, preprocessor, postprocessor = load_act_bundle(ckpt_resolved, device=device)
    lock = threading.Lock()
    img_key = next((k for k in policy.config.input_features if "image" in k), "observation.images.ego")
    state_key = next((k for k in policy.config.input_features if "state" in k), "observation.state")
    print(
        f"[serve_act_policy] loaded {checkpoint_dir} on {device} "
        f"(img_key={img_key}, state_key={state_key}, chunk_size={policy.config.chunk_size})",
        flush=True,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _json(self, code: int, body: dict) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json(
                    200,
                    {
                        "ok": True,
                        "model": "act",
                        "checkpoint": str(ckpt_resolved),
                        "checkpoint_digest": ckpt_digest,
                        "chunk_size": int(policy.config.chunk_size),
                    },
                )
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path == "/reset":
                # Stateless chunk prediction per worker: no shared queue mutation across concurrent workers
                self._json(200, {"ok": True})
                return
            if self.path != "/predict":
                self._json(404, {"error": "not found"})
                return

            img_bytes = base64.b64decode(req["rgb_jpeg_b64"])
            rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"), dtype=np.float32) / 255.0
            img_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()  # [1, 3, H, W]
            state_t = torch.tensor(req["state"], dtype=torch.float32).unsqueeze(0)  # [1, D]

            batch = {img_key: img_t, state_key: state_t}
            with lock, torch.inference_mode():
                proc_in = preprocessor(batch)
                # Ensure all tensors sit on target device
                proc_in = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in proc_in.items()}
                chunk = policy.predict_action_chunk(proc_in)  # [1, H, A]
                if chunk.ndim == 3:
                    chunk_2d = chunk.squeeze(0)  # [H, A]
                else:
                    chunk_2d = chunk
                # Postprocess (unnormalize) each frame cleanly
                unnorm_rows = []
                for i in range(chunk_2d.shape[0]):
                    out_i = postprocessor(chunk_2d[i : i + 1])
                    if isinstance(out_i, dict):
                        out_i = out_i["action"]
                    unnorm_rows.append(out_i.squeeze(0).detach().cpu().numpy())
                actions = np.stack(unnorm_rows, axis=0).astype(np.float32)

            self._json(200, {"actions": actions.tolist()})

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"[serve_act_policy] listening on http://{host}:{port}", flush=True)
    srv.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run_server(args.checkpoint, args.host, args.port, args.device)


if __name__ == "__main__":
    main()
