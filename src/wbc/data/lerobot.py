"""Track 1 Exporter: Standard LeRobot v2 dataset (Apache Parquet + H.264 MP4) with strict validation."""

from __future__ import annotations

import json
import subprocess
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


def export_lerobot_dataset(
    episodes: list[dict],
    out_dir: Path,
    *,
    fps: int = TARGET_FPS,
    action_space: str = "both",
    excise_dead_time: bool = True,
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
    state_dim = joint_dim = wbc_dim = 0
    width = height = 0

    for ep_idx, item in enumerate(episodes):
        chunk_idx = ep_idx // CHUNKS_SIZE
        data_chunk = out_dir / "data" / f"chunk-{chunk_idx:03d}"
        video_chunk = out_dir / "videos" / f"chunk-{chunk_idx:03d}" / "observation.images.ego"
        data_chunk.mkdir(parents=True, exist_ok=True)
        video_chunk.mkdir(parents=True, exist_ok=True)

        task_text = str(item.get("task", "unspecified"))
        if task_text not in task_to_idx:
            task_to_idx[task_text] = len(task_to_idx)
        task_idx = task_to_idx[task_text]

        video_path = video_chunk / f"episode_{ep_idx:06d}.mp4"
        stream = extract_episode_stream(
            Path(item["sim_dir"]),
            video_path,
            hand_name=item.get("hand"),
            camera_profile=item.get("camera") or "zed_mini",
            fps=fps,
            segment=item.get("segment"),
            excise_dead_time=excise_dead_time,
        )
        n = stream["num_frames"]
        state_dim = int(stream["states"].shape[1])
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
        if action_space in ("both", "joint"):
            columns["action.joint"] = pa.array(
                [row.tolist() for row in stream["actions_joint"]], type=pa.list_(pa.float32())
            )
        if action_space in ("both", "wbc"):
            columns["action.wbc"] = pa.array(
                [row.tolist() for row in stream["actions_wbc"]], type=pa.list_(pa.float32())
            )
        # Canonical default `action` alias points to WBC when wbc-only, else joint
        columns["action"] = columns["action.wbc"] if action_space == "wbc" else columns["action.joint"]

        table = pa.table(columns)
        pq.write_table(table, data_chunk / f"episode_{ep_idx:06d}.parquet")
        ep_stats: dict = {
            "observation.state": _array_stats(stream["states"]),
            "timestamp": _array_stats(stream["timestamps"]),
            "frame_index": _array_stats(np.arange(n, dtype=np.float64)),
            "episode_index": _array_stats(np.full(n, ep_idx, dtype=np.float64)),
            "index": _array_stats(np.arange(global_idx, global_idx + n, dtype=np.float64)),
            "task_index": _array_stats(np.full(n, task_idx, dtype=np.float64)),
        }
        if action_space in ("both", "joint"):
            ep_stats["action.joint"] = _array_stats(stream["actions_joint"])
        if action_space in ("both", "wbc"):
            ep_stats["action.wbc"] = _array_stats(stream["actions_wbc"])
        ep_stats["action"] = ep_stats["action.wbc"] if action_space == "wbc" else ep_stats["action.joint"]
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

    features = {
        "observation.images.ego": {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channel"],
            "video_info": {"video.fps": fps, "video.codec": "h264", "video.pix_fmt": "yuv420p"},
        },
        "observation.state": {"dtype": "float32", "shape": [state_dim]},
        "action": {"dtype": "float32", "shape": [wbc_dim if action_space == "wbc" else joint_dim]},
        "active_motion": {"dtype": "bool", "shape": [1]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    if action_space in ("both", "joint"):
        features["action.joint"] = {"dtype": "float32", "shape": [joint_dim]}
    if action_space in ("both", "wbc"):
        features["action.wbc"] = {"dtype": "float32", "shape": [wbc_dim]}

    info = {
        "codebase_version": "v2.1",
        "robot_type": "unitree_g1_hitch",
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
        for col in ("observation.state", "action.joint", "action.wbc", "active_motion", "timestamp"):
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
