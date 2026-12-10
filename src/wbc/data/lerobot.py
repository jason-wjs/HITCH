"""Track 1 Exporter: Standard LeRobot v2 dataset (Apache Parquet + H.264 MP4) with strict validation."""

from __future__ import annotations

import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from wbc.data.recorder import TARGET_FPS, extract_episode_stream

CHUNKS_SIZE = 1000


def _array_stats(arr: np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    return {
        "min": a.min(axis=0).tolist(),
        "max": a.max(axis=0).tolist(),
        "mean": a.mean(axis=0).tolist(),
        "std": a.std(axis=0).tolist(),
        "count": [int(a.shape[0])],
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _build_modality_config(action_space: str, *, state_dim: int, action_dim: int) -> dict:
    """Build Isaac-GR00T compatible ``meta/modality.json`` slicing ego proprioception and actions."""
    state_spec = {
        "imu_gravity": {"start": 0, "end": 3},
        "pelvis_z": {"start": 3, "end": 4},
        "imu_gyro": {"start": 4, "end": 7},
        "body_q": {"start": 7, "end": 36},
        "body_dq": {"start": 36, "end": 65},
        "hand_q": {"start": 65, "end": state_dim},
    }
    if action_space == "ref":
        action_spec = {
            "base_dxy": {"start": 0, "end": 2},
            "base_dyaw": {"start": 2, "end": 3},
            "base_z": {"start": 3, "end": 4},
            "base_rp": {"start": 4, "end": 6},
            "body_q": {"start": 6, "end": 35},
            "hand_cmd": {"start": 35, "end": action_dim},
        }
    elif action_space == "wbc":
        action_spec = {
            "pelvis_waist": {"start": 0, "end": 3},
            "base_vel": {"start": 3, "end": 6},
            "left_palm": {"start": 6, "end": 9},
            "right_palm": {"start": 9, "end": 12},
            "hand_primitive": {"start": 12, "end": action_dim},
        }
    else:
        action_spec = {
            "body_joint_target": {"start": 0, "end": 29},
            "hand_cmd": {"start": 29, "end": action_dim},
        }
    return {
        "state": state_spec,
        "action": action_spec,
        "video": {"ego": {"original_key": "observation.images.ego"}},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }


def _export_one_episode_worker(args: tuple) -> dict:
    ep_idx, item, task_idx, out_dir_str, fps, action_space, excise_dead_time, visual_dr = args
    out_dir = Path(out_dir_str)
    chunk_idx = ep_idx // CHUNKS_SIZE
    data_chunk = out_dir / "data" / f"chunk-{chunk_idx:03d}"
    video_chunk = out_dir / "videos" / f"chunk-{chunk_idx:03d}" / "observation.images.ego"
    data_chunk.mkdir(parents=True, exist_ok=True)
    video_chunk.mkdir(parents=True, exist_ok=True)

    video_path = video_chunk / f"episode_{ep_idx:06d}.mp4"
    stream = extract_episode_stream(
        Path(item["sim_dir"]),
        video_path,
        hand_name=item.get("hand"),
        camera_profile=item.get("camera") or "zed_mini",
        fps=fps,
        segment=item.get("segment"),
        excise_dead_time=excise_dead_time,
        visual_dr_seed=(1000 + ep_idx) if visual_dr else None,
    )
    return {
        "ep_idx": ep_idx,
        "item": item,
        "task_idx": task_idx,
        "stream": stream,
    }


def export_lerobot_dataset(
    episodes: list[dict],
    out_dir: Path,
    *,
    fps: int = TARGET_FPS,
    action_space: str = "both",
    excise_dead_time: bool = True,
    visual_dr: bool = False,
    workers: int = 1,
) -> dict:
    """Export validated episodes into a standard LeRobot v2.1 dataset directory.

    Each item in ``episodes`` is a dict with:
      - ``sim_dir``: Path to simulator directory
      - ``task``: instruction string
      - ``hand``: hand name (e.g. ``revo2``)
      - ``camera``: camera profile (e.g. ``zed_mini``)
      - ``profile``: optional embodiment profile name
      - ``actor_type``: e.g. ``llm_mcp`` | ``cap_visual``
      - ``source_episode``: identifier / path
      - ``segment``: optional ``(start_frame, end_frame)`` for verified sub-skill salvage
      - ``verdict``: optional verdict dict
    """
    out_dir = Path(out_dir)
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    task_to_idx: dict[str, int] = {}
    ep_rows: list[dict] = []
    ep_stats_rows: list[dict] = []
    global_idx = 0
    state_dim = ref_dim = joint_dim = wbc_dim = 0
    width = height = 0

    # Pre-assign deterministic task indices in episode order
    work_items = []
    for ep_idx, item in enumerate(episodes):
        task_text = str(item.get("task", "unspecified"))
        if task_text not in task_to_idx:
            task_to_idx[task_text] = len(task_to_idx)
        work_items.append(
            (ep_idx, item, task_to_idx[task_text], str(out_dir), fps, action_space, excise_dead_time, visual_dr)
        )

    if workers > 1 and len(work_items) > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), len(work_items))) as pool:
            extracted = list(pool.map(_export_one_episode_worker, work_items))
    else:
        extracted = [_export_one_episode_worker(w) for w in work_items]

    for res in extracted:
        ep_idx = res["ep_idx"]
        item = res["item"]
        task_idx = res["task_idx"]
        stream = res["stream"]
        task_text = str(item.get("task", "unspecified"))
        chunk_idx = ep_idx // CHUNKS_SIZE
        data_chunk = out_dir / "data" / f"chunk-{chunk_idx:03d}"
        data_chunk.mkdir(parents=True, exist_ok=True)
        n = stream["num_frames"]
        state_dim = int(stream["states"].shape[1])
        ref_dim = int(stream["actions_ref"].shape[1])
        joint_dim = int(stream["actions_joint"].shape[1])
        wbc_dim = int(stream["actions_wbc"].shape[1])
        width, height = int(stream["width"]), int(stream["height"])

        columns = {
            "episode_index": pa.array([ep_idx] * n, type=pa.int64()),
            "frame_index": pa.array(list(range(n)), type=pa.int64()),
            "index": pa.array(list(range(global_idx, global_idx + n)), type=pa.int64()),
            "task_index": pa.array([task_idx] * n, type=pa.int64()),
            "timestamp": pa.array(stream["timestamps"].tolist(), type=pa.float32()),
            "active_motion": pa.array(stream["active_motion"].tolist(), type=pa.bool_()),
            "observation.state": pa.array([row.tolist() for row in stream["states"]], type=pa.list_(pa.float32())),
        }
        if action_space in ("both", "ref"):
            columns["action.ref"] = pa.array(
                [row.tolist() for row in stream["actions_ref"]], type=pa.list_(pa.float32())
            )
        if action_space in ("both", "joint"):
            columns["action.joint"] = pa.array(
                [row.tolist() for row in stream["actions_joint"]], type=pa.list_(pa.float32())
            )
        if action_space in ("both", "wbc"):
            columns["action.wbc"] = pa.array(
                [row.tolist() for row in stream["actions_wbc"]], type=pa.list_(pa.float32())
            )
        if action_space == "ref":
            columns["action"] = columns["action.ref"]
        elif action_space == "wbc":
            columns["action"] = columns["action.wbc"]
        else:
            columns["action"] = columns["action.joint"]

        table = pa.table(columns)
        pq.write_table(table, data_chunk / f"episode_{ep_idx:06d}.parquet")
        ep_stats: dict = {
            "observation.images.ego": stream["image_stats"],
            "observation.state": _array_stats(stream["states"]),
            "timestamp": _array_stats(stream["timestamps"]),
            "frame_index": _array_stats(np.arange(n, dtype=np.float64)),
            "episode_index": _array_stats(np.full(n, ep_idx, dtype=np.float64)),
            "index": _array_stats(np.arange(global_idx, global_idx + n, dtype=np.float64)),
            "task_index": _array_stats(np.full(n, task_idx, dtype=np.float64)),
        }
        if action_space in ("both", "ref"):
            ep_stats["action.ref"] = _array_stats(stream["actions_ref"])
        if action_space in ("both", "joint"):
            ep_stats["action.joint"] = _array_stats(stream["actions_joint"])
        if action_space in ("both", "wbc"):
            ep_stats["action.wbc"] = _array_stats(stream["actions_wbc"])
        if action_space == "ref":
            ep_stats["action"] = ep_stats["action.ref"]
        elif action_space == "wbc":
            ep_stats["action"] = ep_stats["action.wbc"]
        else:
            ep_stats["action"] = ep_stats["action.joint"]
        ep_stats_rows.append({"episode_index": ep_idx, "stats": ep_stats})
        global_idx += n

        ep_rows.append(
            {
                "episode_index": ep_idx,
                "tasks": [task_text],
                "length": n,
                "profile": item.get("profile"),
                "hand": item.get("hand"),
                "camera": item.get("camera"),
                "actor_type": item.get("actor_type"),
                "source_episode": str(item.get("source_episode", "")),
                "segment_source": "sub_skill" if item.get("segment") else "full_episode",
                "dead_time_ratio": stream["dead_time_ratio"],
                "max_sync_error_ms": stream["max_sync_error_ms"],
            }
        )

    tasks_rows = [{"task_index": idx, "task": text} for text, idx in task_to_idx.items()]
    _write_jsonl(meta_dir / "tasks.jsonl", tasks_rows)
    _write_jsonl(meta_dir / "episodes.jsonl", ep_rows)
    _write_jsonl(meta_dir / "episodes_stats.jsonl", ep_stats_rows)

    canon_action_dim = ref_dim if action_space == "ref" else (wbc_dim if action_space == "wbc" else joint_dim)
    features = {
        "observation.images.ego": {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channel"],
            "video_info": {"video.fps": fps, "video.codec": "h264", "video.pix_fmt": "yuv420p"},
        },
        "observation.state": {"dtype": "float32", "shape": [state_dim]},
        "action": {"dtype": "float32", "shape": [canon_action_dim]},
        "active_motion": {"dtype": "bool", "shape": [1]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    if action_space in ("both", "ref"):
        features["action.ref"] = {"dtype": "float32", "shape": [ref_dim]}
    if action_space in ("both", "joint"):
        features["action.joint"] = {"dtype": "float32", "shape": [joint_dim]}
    if action_space in ("both", "wbc"):
        features["action.wbc"] = {"dtype": "float32", "shape": [wbc_dim]}

    info = {
        "codebase_version": "v2.1",
        "robot_type": "unitree_g1_hitch",
        "action_space": action_space,
        "total_episodes": len(ep_rows),
        "total_frames": global_idx,
        "total_tasks": len(tasks_rows),
        "total_videos": len(ep_rows),
        "total_chunks": ((len(ep_rows) - 1) // CHUNKS_SIZE + 1) if ep_rows else 0,
        "chunks_size": CHUNKS_SIZE,
        "fps": fps,
        "splits": {"train": f"0:{len(ep_rows)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    modality = _build_modality_config(action_space, state_dim=state_dim, action_dim=canon_action_dim)
    (meta_dir / "modality.json").write_text(json.dumps(modality, indent=2) + "\n")
    return info


def validate_lerobot_dataset(dataset_dir: Path) -> dict:
    """Validate LeRobot v2 dataset integrity, frame-count parity, dead-time ratio (<5%), and sync error (<=50 ms)."""
    dataset_dir = Path(dataset_dir)
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    episodes = [json.loads(line) for line in (dataset_dir / "meta" / "episodes.jsonl").read_text().splitlines() if line.strip()]
    stats_path = dataset_dir / "meta" / "episodes_stats.jsonl"
    errors = []
    if not stats_path.is_file():
        errors.append(f"missing required LeRobot v2.1 {stats_path}")
    else:
        stats_rows = [json.loads(line) for line in stats_path.read_text().splitlines() if line.strip()]
        if len(stats_rows) != len(episodes):
            errors.append(f"episodes_stats.jsonl rows {len(stats_rows)} != episodes {len(episodes)}")
    modality_path = dataset_dir / "meta" / "modality.json"
    if not modality_path.is_file():
        errors.append(f"missing {modality_path}")
    else:
        try:
            mod = json.loads(modality_path.read_text())
            for req in ("state", "action", "video"):
                if req not in mod:
                    errors.append(f"modality.json missing key {req}")
        except Exception as exc:
            errors.append(f"invalid modality.json: {exc}")
    expected_cols = ["observation.state", "action", "active_motion", "timestamp"]
    for extra_col in ("action.ref", "action.joint", "action.wbc"):
        if extra_col in info.get("features", {}):
            expected_cols.append(extra_col)
    max_dead_ratio = 0.0
    max_sync_ms = 0.0
    total_frames = 0
    chunks_size = int(info.get("chunks_size", CHUNKS_SIZE))

    for ep in episodes:
        idx = ep["episode_index"]
        chunk_idx = idx // chunks_size
        pq_path = dataset_dir / "data" / f"chunk-{chunk_idx:03d}" / f"episode_{idx:06d}.parquet"
        mp4_path = dataset_dir / "videos" / f"chunk-{chunk_idx:03d}" / "observation.images.ego" / f"episode_{idx:06d}.mp4"
        if not pq_path.is_file():
            errors.append(f"missing parquet {pq_path}")
            continue
        if not mp4_path.is_file():
            errors.append(f"missing video {mp4_path}")
            continue
        tbl = pq.read_table(pq_path)
        n_rows = tbl.num_rows
        total_frames += n_rows
        if n_rows != ep["length"]:
            errors.append(f"ep {idx}: parquet rows {n_rows} != metadata length {ep['length']}")
        for col in expected_cols:
            if col not in tbl.column_names:
                errors.append(f"ep {idx}: missing column {col}")
        # Verify MP4 frame count via ffprobe
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                str(mp4_path),
            ],
            text=True,
        ).strip()
        n_vid = int(probe)
        if n_vid != n_rows:
            errors.append(f"ep {idx}: video frames {n_vid} != parquet rows {n_rows}")
        dead = float(ep.get("dead_time_ratio", 0.0))
        sync = float(ep.get("max_sync_error_ms", 0.0))
        max_dead_ratio = max(max_dead_ratio, dead)
        max_sync_ms = max(max_sync_ms, sync)
        if dead >= 0.05:
            errors.append(f"ep {idx}: dead_time_ratio {dead:.3f} >= 0.05")
        if sync > 50.0:
            errors.append(f"ep {idx}: max_sync_error_ms {sync:.1f} > 50.0")

    if total_frames != info["total_frames"]:
        errors.append(f"total_frames mismatch: {total_frames} != {info['total_frames']}")
    return {
        "valid": len(errors) == 0,
        "episodes": len(episodes),
        "total_frames": total_frames,
        "max_dead_time_ratio": round(max_dead_ratio, 4),
        "max_sync_error_ms": round(max_sync_ms, 2),
        "errors": errors,
    }
