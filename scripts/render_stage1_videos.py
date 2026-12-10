#!/usr/bin/env python3
"""Render side-by-side (Ego ZED Mini + 3rd-person overview) H.264 MP4 videos from closed-loop eval rollouts."""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from wbc.data.recorder import _configure_ego_camera, _ego_camera_name


def render_side_by_side(
    sim_dir: Path,
    out_mp4: Path,
    *,
    label: str = "",
    fps: int = 20,
    width: int = 640,
    height: int = 360,
    camera_profile: str = "zed_mini",
) -> Path:
    sim_dir = Path(sim_dir)
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(sim_dir / "scene.xml"))
    data = mujoco.MjData(model)
    _configure_ego_camera(model, camera_profile)
    ego_cam = _ego_camera_name(model)

    npz_files = sorted(glob.glob(str(sim_dir / "physics_*.npz")))
    if not npz_files:
        raise FileNotFoundError(f"No physics_*.npz in {sim_dir}")
    qs = np.concatenate([np.load(f)["qpos"] for f in npz_files], axis=0)
    ts = np.concatenate([np.load(f)["time"] for f in npz_files], axis=0)

    rid = int(model.joint("floating_base_joint").qposadr[0])

    # Fixed elevated 3rd-person tracking camera aimed at robot pelvis
    cam3 = mujoco.MjvCamera()
    cam3.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam3.distance = 2.6
    cam3.azimuth = 145.0
    cam3.elevation = -24.0

    # Sample at target fps
    duration = float(ts[-1]) if len(ts) else 0.0
    n_out = max(1, int(round(duration * fps)) + 1)
    sample_times = np.linspace(float(ts[0]), duration, n_out)
    sample_idx = np.clip(np.searchsorted(ts, sample_times), 0, len(qs) - 1)

    bench_path = sim_dir / "benchmark_result.json"
    bench = json.loads(bench_path.read_text()) if bench_path.is_file() else {}
    succ = bool(bench.get("success", False))

    renderer = mujoco.Renderer(model, height=height, width=width)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width * 2}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for idx in sample_idx:
            data.qpos[:] = qs[idx]
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera=ego_cam)
            ego_rgb = renderer.render()

            pelvis = data.qpos[rid : rid + 3]
            cam3.lookat[:] = [float(pelvis[0]), float(pelvis[1]), 0.85]
            renderer.update_scene(data, camera=cam3)
            ext_rgb = renderer.render()

            frame = np.concatenate([ego_rgb, ext_rgb], axis=1)
            img = Image.fromarray(frame)
            draw = ImageDraw.Draw(img)
            banner = f"{label}  |  t={ts[idx]:.1f}s/{duration:.1f}s  |  native_success={succ}  [Left: Ego ZED Mini | Right: 3rd-Person]"
            draw.rectangle([0, 0, width * 2, 24], fill=(15, 18, 24))
            draw.text((8, 5), banner, fill=(240, 245, 250))
            proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
    finally:
        renderer.close()
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited {rc}: {err[-400:]}")
    return out_mp4


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--label", default="Student Rollout")
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()
    out = render_side_by_side(args.sim_dir, args.out, label=args.label, fps=args.fps)
    print(f"[render_stage1_videos] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
