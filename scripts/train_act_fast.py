#!/usr/bin/env python3
"""High-throughput in-RAM ACT trainer using official LeRobot 0.6.x ACTPolicy + pre/post processors.

Decodes all LeRobot v2.1 MP4 episodes once into host RAM (~14 GB for 74 eps at 360x640 uint8),
eliminating per-step pyav H.264 seek bottlenecks (>30x speedup on H100) while saving 100%
standard LeRobot checkpoints (loadable directly by ``serve_act_policy.py`` and ``ACTPolicy.from_pretrained``).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


def _decode_mp4_uint8(mp4_path: Path) -> np.ndarray:
    frames = []
    with av.open(str(mp4_path)) as container:
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    return np.stack(frames, axis=0)  # [T, H, W, 3] uint8


def load_lerobot_v21_to_ram(dataset_dir: Path, *, decode_workers: int = 16) -> dict:
    dataset_dir = Path(dataset_dir)
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    stats_raw = json.loads((dataset_dir / "meta" / "stats.json").read_text())
    episodes = [
        json.loads(line)
        for line in (dataset_dir / "meta" / "episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    chunks_size = int(info.get("chunks_size", 1000))

    mp4_paths: list[Path] = []
    pq_paths: list[Path] = []
    for ep in episodes:
        idx = int(ep["episode_index"])
        cidx = idx // chunks_size
        pq_paths.append(dataset_dir / "data" / f"chunk-{cidx:03d}" / f"episode_{idx:06d}.parquet")
        mp4_paths.append(
            dataset_dir / "videos" / f"chunk-{cidx:03d}" / "observation.images.ego" / f"episode_{idx:06d}.mp4"
        )

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, decode_workers)) as pool:
        ep_videos = list(pool.map(_decode_mp4_uint8, mp4_paths))

    ep_states: list[np.ndarray] = []
    ep_actions: list[np.ndarray] = []
    ep_offsets: list[tuple[int, int]] = []
    total = 0
    for vid, pqp in zip(ep_videos, pq_paths, strict=True):
        tbl = pq.read_table(pqp, columns=["observation.state", "action"])
        st = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
        ac = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
        n = min(len(vid), len(st), len(ac))
        ep_states.append(st[:n])
        ep_actions.append(ac[:n])
        ep_offsets.append((total, total + n))
        total += n

    images_all = np.concatenate([v[: (hi - lo)] for v, (lo, hi) in zip(ep_videos, ep_offsets, strict=True)], axis=0)
    states_all = np.concatenate(ep_states, axis=0)
    actions_all = np.concatenate(ep_actions, axis=0)

    # Map every global frame index -> (ep_end_exclusive) so chunk padding never crosses episode boundaries
    ep_end_for_idx = np.empty(total, dtype=np.int64)
    for lo, hi in ep_offsets:
        ep_end_for_idx[lo:hi] = hi

    stats_np = {}
    for k, v in stats_raw.items():
        if k in ("observation.images.ego", "observation.state", "action"):
            stats_np[k] = {sk: np.asarray(sv, dtype=np.float32) for sk, sv in v.items()}
    # Apply standard ImageNet mean/std for ResNet18 visual backbone (matches lerobot_train use_imagenet_stats=True)
    stats_np["observation.images.ego"]["mean"] = np.array([[[0.485]], [[0.456]], [[0.406]]], dtype=np.float32)
    stats_np["observation.images.ego"]["std"] = np.array([[[0.229]], [[0.224]], [[0.225]]], dtype=np.float32)

    dt = time.monotonic() - t0
    gb = images_all.nbytes / (1024**3)
    print(
        f"[train_act_fast] loaded {len(episodes)} eps ({total} frames, {gb:.2f} GB RAM) in {dt:.1f}s "
        f"img={images_all.shape[1:]} state={states_all.shape[1]} action={actions_all.shape[1]}",
        flush=True,
    )
    return {
        "images": images_all,
        "states": states_all,
        "actions": actions_all,
        "ep_end": ep_end_for_idx,
        "stats": stats_np,
        "info": info,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--chunk-size", type=int, default=40)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--kl-weight", type=float, default=10.0)
    p.add_argument("--save-freq", type=int, default=5000)
    p.add_argument("--log-freq", type=int, default=500)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    data = load_lerobot_v21_to_ram(args.dataset_dir)
    images = data["images"]
    states = data["states"]
    actions = data["actions"]
    ep_end = data["ep_end"]
    n_frames = len(states)
    h, w, c = images.shape[1:]
    state_dim = states.shape[1]
    action_dim = actions.shape[1]
    if action_dim != 49:
        raise ValueError(
            f"train_act_fast expects 49-D ego-centric ref actions (action_space='ref'), got action_dim={action_dim}"
        )

    cfg = ACTConfig(
        n_obs_steps=1,
        chunk_size=args.chunk_size,
        n_action_steps=args.chunk_size,
        kl_weight=args.kl_weight,
        optimizer_lr=args.lr,
        optimizer_lr_backbone=args.lr_backbone,
        optimizer_weight_decay=args.weight_decay,
        device=args.device,
        push_to_hub=False,
        input_features={
            "observation.images.ego": PolicyFeature(type=FeatureType.VISUAL, shape=(c, h, w)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_dim,)),
        },
        output_features={
            "action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,)),
        },
    )
    policy = ACTPolicy(cfg)
    policy.to(args.device)
    policy.train()
    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=data["stats"])

    # Separate backbone vs head learning rate (official ACT recipe)
    backbone_params = [p for n, p in policy.named_parameters() if "backbone" in n and p.requires_grad]
    other_params = [p for n, p in policy.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": args.lr},
            {"params": backbone_params, "lr": args.lr_backbone},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    chunk_offsets = np.arange(args.chunk_size, dtype=np.int64)[None, :]  # [1, H]

    t_start = time.monotonic()
    t_log = t_start
    running_loss = 0.0
    running_l1 = 0.0
    running_kld = 0.0
    log_n = 0

    def _save_ckpt(tag: str) -> Path:
        ckpt_dir = out_dir / "checkpoints" / tag / "pretrained_model"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(str(ckpt_dir))
        preprocessor.save_pretrained(str(ckpt_dir))
        postprocessor.save_pretrained(str(ckpt_dir))
        return ckpt_dir

    for step in range(1, args.steps + 1):
        idxs = rng.integers(0, n_frames, size=args.batch_size, dtype=np.int64)
        ends = ep_end[idxs]  # [B]
        raw_t = idxs[:, None] + chunk_offsets  # [B, H]
        is_pad = raw_t >= ends[:, None]  # [B, H]
        clamped_t = np.minimum(raw_t, ends[:, None] - 1)

        img_b = torch.from_numpy(images[idxs]).permute(0, 3, 1, 2).to(args.device, non_blocking=True).float().div_(255.0)
        st_b = torch.from_numpy(states[idxs]).to(args.device, non_blocking=True)
        act_b = torch.from_numpy(actions[clamped_t]).to(args.device, non_blocking=True)
        pad_b = torch.from_numpy(is_pad).to(args.device, non_blocking=True)

        batch = {
            "observation.images.ego": img_b,
            "observation.state": st_b,
            "action": act_b,
            "action_is_pad": pad_b,
        }
        proc_batch = preprocessor(batch)
        proc_batch = {k: (v.to(args.device) if isinstance(v, torch.Tensor) else v) for k, v in proc_batch.items()}

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, loss_dict = policy.forward(proc_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()
        scheduler.step()

        running_loss += float(loss.item())
        running_l1 += float(loss_dict.get("l1_loss", 0.0))
        running_kld += float(loss_dict.get("kld_loss", 0.0))
        log_n += 1

        if step % args.log_freq == 0 or step == 1:
            now = time.monotonic()
            sps = log_n / max(now - t_log, 1e-6)
            print(
                f"[step {step:6d}/{args.steps}] loss={running_loss/log_n:.4f} "
                f"l1={running_l1/log_n:.4f} kld={running_kld/log_n:.4f} "
                f"lr={scheduler.get_last_lr()[0]:.2e} {sps:.1f} step/s elapsed={now-t_start:.1f}s",
                flush=True,
            )
            running_loss = running_l1 = running_kld = 0.0
            log_n = 0
            t_log = now

        if args.save_freq > 0 and step % args.save_freq == 0:
            cdir = _save_ckpt(f"{step:06d}")
            print(f"[train_act_fast] saved {cdir}", flush=True)

    last_dir = _save_ckpt("last")
    summary = {
        "dataset_dir": str(args.dataset_dir),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "lr": args.lr,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "last_checkpoint": str(last_dir),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[train_act_fast] DONE in {summary['elapsed_s']}s -> {last_dir}", flush=True)


if __name__ == "__main__":
    main()
