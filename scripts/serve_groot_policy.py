#!/usr/bin/env python3
"""Offline HTTP GPU inference server for a fine-tuned Isaac-GR00T (GR00T-N1.7-3B) checkpoint.

Exposes the exact same ``/health``, ``/reset``, and ``/predict`` HTTP contract as ``serve_act_policy.py``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def _checkpoint_digest(ckpt: Path) -> str:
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


def run_server(checkpoint_dir: Path, host: str, port: int, device: str, backbone_path: Path | None) -> None:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import gr00t_hitch_modality as mod
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import MessageType, VLAStepData
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7  # noqa: F401
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
    from transformers import AutoModel

    ckpt = Path(checkpoint_dir).resolve()
    ckpt_digest = _checkpoint_digest(ckpt)
    if backbone_path is None:
        bp_file = ckpt / "backbone_path.txt"
        backbone_path = (
            Path(bp_file.read_text().strip())
            if bp_file.is_file()
            else Path("/data_sjy/fjq/VLA_FT/models/Cosmos-Reason2-2B")
        )

    proc_dir = ckpt / "processor" if (ckpt / "processor").is_dir() else ckpt
    processor = Gr00tN1d7Processor.from_pretrained(
        str(proc_dir),
        local_files_only=True,
        transformers_loading_kwargs={"local_files_only": True, "trust_remote_code": False},
    )
    stats_file = ckpt / "statistics.json"
    if stats_file.is_file():
        processor.set_statistics(json.loads(stats_file.read_text()), override=True)
    processor.eval()

    model = AutoModel.from_pretrained(
        str(ckpt),
        model_name=str(backbone_path),
        load_bf16=True,
        transformers_loading_kwargs={"local_files_only": True, "trust_remote_code": False},
        local_files_only=True,
    )
    model.to(device=device, dtype=torch.bfloat16)
    model.eval()
    lock = threading.Lock()
    print(f"[serve_groot_policy] loaded {ckpt} on {device}", flush=True)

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
                        "model": "gr00t_n1d7",
                        "checkpoint": str(ckpt),
                        "checkpoint_digest": ckpt_digest,
                        "chunk_size": mod.HITCH_ACTION_HORIZON,
                    },
                )
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if self.path == "/reset":
                self._json(200, {"ok": True})
                return
            if self.path != "/predict":
                self._json(404, {"error": "not found"})
                return

            img_bytes = base64.b64decode(req["rgb_jpeg_b64"])
            rgb = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB"), dtype=np.uint8)
            state_vec = np.asarray(req["state"], dtype=np.float32).reshape(1, -1)
            instruction = str(req.get("instruction", ""))

            states_dict = {k: state_vec[:, s:e].copy() for k, s, e in mod.HITCH_STATE_SLICES}
            sample = VLAStepData(
                images={"ego": [rgb]},
                states=states_dict,
                actions={},
                text=instruction,
                embodiment=EmbodimentTag.NEW_EMBODIMENT,
            )
            def _to_device_bf16(obj):
                if isinstance(obj, torch.Tensor):
                    return obj.to(device=device, dtype=torch.bfloat16 if obj.is_floating_point() else obj.dtype)
                if isinstance(obj, dict):
                    for k in list(obj.keys()):
                        obj[k] = _to_device_bf16(obj[k])
                    return obj
                if hasattr(obj, "data") and isinstance(obj.data, dict):
                    for k in list(obj.data.keys()):
                        obj.data[k] = _to_device_bf16(obj.data[k])
                    return obj
                return obj

            with lock, torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                proc_item = processor([{"type": MessageType.EPISODE_STEP.value, "content": sample}])
                collated = _to_device_bf16(processor.collator([proc_item]))
                out = model.get_action(**collated)
                action_pred = out["action_pred"].detach().float().cpu().numpy()  # [1, H, D_pad]
                decoded = processor.decode_action(
                    action_pred,
                    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                    state={k: v[None, :, :] for k, v in states_dict.items()},
                )
            parts = [np.asarray(decoded[k], dtype=np.float32)[0] for k in mod.HITCH_ACTION_KEYS]
            actions = np.concatenate(parts, axis=-1).astype(np.float32)  # [H, 49]
            self._json(200, {"actions": actions.tolist()})

    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"[serve_groot_policy] listening on http://{host}:{port}", flush=True)
    srv.serve_forever()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--backbone-path", type=Path, default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    run_server(args.checkpoint, args.host, args.port, args.device, args.backbone_path)


if __name__ == "__main__":
    main()
