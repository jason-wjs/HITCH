#!/usr/bin/env python3
"""Offline single-GPU Isaac-GR00T (GR00T-N1.7-3B) fine-tuning on HITCH LeRobot v2.1 datasets.

Loads all LeRobot v2.1 MP4 + Parquet episodes once into RAM and fine-tunes GR00T-N1.7-3B
using the official ``Gr00tN1d7`` model and ``Gr00tN1d7Processor`` with 100% local weights.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from transformers import AutoModel, Trainer, TrainingArguments, set_seed

SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import gr00t_hitch_modality as mod  # noqa: E402
from gr00t.data.embodiment_tags import EmbodimentTag  # noqa: E402
from gr00t.data.types import MessageType, VLAStepData  # noqa: E402
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7  # noqa: E402,F401
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor  # noqa: E402


def _decode_mp4_uint8(mp4_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Empty video: {mp4_path}")
    return np.stack(frames, axis=0)


def load_lerobot_v21_ram(dataset_dir: Path, decode_workers: int = 16) -> dict:
    dataset_dir = Path(dataset_dir)
    info = json.loads((dataset_dir / "meta" / "info.json").read_text())
    episodes = [
        json.loads(line)
        for line in (dataset_dir / "meta" / "episodes.jsonl").read_text().splitlines()
        if line.strip()
    ]
    tasks = [
        json.loads(line)
        for line in (dataset_dir / "meta" / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    default_task = str(tasks[0]["task"]) if tasks else "walk to the drawer and open it"
    chunks_size = int(info.get("chunks_size", 1000))

    mp4_paths: list[Path] = []
    pq_paths: list[Path] = []
    ep_texts: list[str] = []
    for ep in episodes:
        idx = int(ep["episode_index"])
        cidx = idx // chunks_size
        pq_paths.append(dataset_dir / "data" / f"chunk-{cidx:03d}" / f"episode_{idx:06d}.parquet")
        mp4_paths.append(
            dataset_dir / "videos" / f"chunk-{cidx:03d}" / "observation.images.ego" / f"episode_{idx:06d}.mp4"
        )
        ep_t = ep.get("tasks") or [default_task]
        ep_texts.append(str(ep_t[0]) if isinstance(ep_t, list) else str(ep_t))

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, decode_workers)) as pool:
        ep_videos = list(pool.map(_decode_mp4_uint8, mp4_paths))

    ep_states: list[np.ndarray] = []
    ep_actions: list[np.ndarray] = []
    ep_offsets: list[tuple[int, int]] = []
    frame_texts: list[str] = []
    total = 0
    for vid, pqp, txt in zip(ep_videos, pq_paths, ep_texts, strict=True):
        tbl = pq.read_table(pqp, columns=["observation.state", "action"])
        st = np.asarray(tbl["observation.state"].to_pylist(), dtype=np.float32)
        ac = np.asarray(tbl["action"].to_pylist(), dtype=np.float32)
        n = min(len(vid), len(st), len(ac))
        ep_states.append(st[:n])
        ep_actions.append(ac[:n])
        ep_offsets.append((total, total + n))
        frame_texts.extend([txt] * n)
        total += n

    images = np.concatenate([v[: (hi - lo)] for v, (lo, hi) in zip(ep_videos, ep_offsets, strict=True)], axis=0)
    states = np.concatenate(ep_states, axis=0)
    actions = np.concatenate(ep_actions, axis=0)
    ep_end = np.empty(total, dtype=np.int64)
    for lo, hi in ep_offsets:
        ep_end[lo:hi] = hi

    print(
        f"[train_groot_t2] loaded {len(episodes)} eps ({total} frames, {images.nbytes / 1e9:.2f} GB) "
        f"in {time.monotonic() - t0:.1f}s",
        flush=True,
    )
    return {"images": images, "states": states, "actions": actions, "ep_end": ep_end, "texts": frame_texts}


def compute_groot_statistics(states: np.ndarray, actions: np.ndarray) -> dict:
    out: dict = {}
    for modality, arr, slices in (
        ("state", states, mod.HITCH_STATE_SLICES),
        ("action", actions, mod.HITCH_ACTION_SLICES),
    ):
        x = np.asarray(arr, dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite values in {modality}")
        raw = {
            "mean": x.mean(axis=0),
            "std": x.std(axis=0),
            "min": x.min(axis=0),
            "max": x.max(axis=0),
            "q01": np.quantile(x, 0.01, axis=0),
            "q99": np.quantile(x, 0.99, axis=0),
        }
        out[modality] = {
            k: {stat_name: vals[s:e].tolist() for stat_name, vals in raw.items()}
            for k, s, e in slices
        }
    return {EmbodimentTag.NEW_EMBODIMENT.value: out}


class HitchRamDataset(Dataset):
    def __init__(self, ram: dict, processor: Gr00tN1d7Processor, horizon: int = mod.HITCH_ACTION_HORIZON):
        self.images = ram["images"]
        self.states = ram["states"]
        self.actions = ram["actions"]
        self.ep_end = ram["ep_end"]
        self.texts = ram["texts"]
        self.processor = processor
        self.horizon = int(horizon)

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, index: int) -> dict:
        end = int(self.ep_end[index])
        stop = min(index + self.horizon, end)
        img = self.images[index]
        st = self.states[index : index + 1]
        ac = self.actions[index:stop]
        sample = VLAStepData(
            images={"ego": [img]},
            states={k: st[:, s:e].copy() for k, s, e in mod.HITCH_STATE_SLICES},
            actions={k: ac[:, s:e].copy() for k, s, e in mod.HITCH_ACTION_SLICES},
            text=self.texts[index],
            embodiment=EmbodimentTag.NEW_EMBODIMENT,
        )
        return self.processor([{"type": MessageType.EPISODE_STEP.value, "content": sample}])


def build_processor(model_path: Path, backbone_path: Path, statistics: dict) -> Gr00tN1d7Processor:
    original = json.loads((model_path / "processor_config.json").read_text())["processor_kwargs"]
    overrides = dict(original)
    overrides.update(
        modality_configs={EmbodimentTag.NEW_EMBODIMENT.value: mod.HITCH_G1_MODALITY_CONFIG},
        statistics=statistics,
        embodiment_id_mapping=json.loads((model_path / "embodiment_id.json").read_text()),
        model_name=str(backbone_path),
        max_state_dim=132,
        max_action_dim=132,
        max_action_horizon=mod.HITCH_ACTION_HORIZON,
        strict_action_padding_mask=True,
        use_relative_action=False,
        use_albumentations=True,
        shortest_image_edge=256,
        crop_fraction=0.95,
        random_rotation_angle=0,
        color_jitter_params={"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.04},
        state_dropout_prob=0.1,
        use_percentiles=True,
        clip_outliers=True,
    )
    proc = Gr00tN1d7Processor(
        **overrides,
        transformers_loading_kwargs={"local_files_only": True, "trust_remote_code": False},
    )
    proc.set_statistics(statistics, override=True)
    proc.train()
    return proc


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-path", type=Path, default=Path("/data_sjy/fjq/VLA_FT/models/GR00T-N1.7-3B"))
    p.add_argument("--backbone-path", type=Path, default=Path("/data_sjy/fjq/VLA_FT/models/Cosmos-Reason2-2B"))
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--tune-llm", action="store_true")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--save-steps", type=int, default=1000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--smoke", action="store_true", help="Run 2-step smoke check and verify checkpoint load")
    args = p.parse_args()

    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ram = load_lerobot_v21_ram(args.dataset_dir)
    stats = compute_groot_statistics(ram["states"], ram["actions"])
    processor = build_processor(args.model_path, args.backbone_path, stats)
    dataset = HitchRamDataset(ram, processor)

    # Sanity-check first & episode-tail sample shapes before loading 3B model
    for idx in (0, int(ram["ep_end"][0]) - 1):
        sample = dataset[idx]
        assert tuple(sample["state"].shape) == (1, 132), sample["state"].shape
        assert tuple(sample["action"].shape) == (mod.HITCH_ACTION_HORIZON, 132), sample["action"].shape

    model = AutoModel.from_pretrained(
        str(args.model_path),
        model_name=str(args.backbone_path),
        tune_llm=bool(args.tune_llm),
        tune_visual=True,
        tune_projector=True,
        tune_diffusion_model=True,
        tune_vlln=True,
        state_dropout_prob=0.1,
        strict_action_padding_mask=True,
        backbone_trainable_params_fp32=True,
        load_bf16=True,
        transformers_loading_kwargs={"local_files_only": True, "trust_remote_code": False},
        local_files_only=True,
    )
    if getattr(model.action_head, "mask_token", None) is not None and torch.isnan(model.action_head.mask_token).any():
        with torch.no_grad():
            model.action_head.mask_token.copy_(0.02 * torch.randn_like(model.action_head.mask_token))
    processor.validate_strict_action_padding_mask(model.config)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[train_groot_t2] model loaded: {trainable:,} / {total:,} trainable params", flush=True)

    max_steps = 2 if args.smoke else args.steps
    save_steps = 2 if args.smoke else args.save_steps
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n")

    t_args = TrainingArguments(
        output_dir=str(out_dir),
        max_steps=max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        weight_decay=1e-5,
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        save_only_model=True,
        save_safetensors=True,
        eval_strategy="no",
        logging_strategy="steps",
        logging_steps=1 if args.smoke else 50,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=True,
        dataloader_drop_last=True,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=dataset,
        data_collator=processor.collator,
    )
    t0 = time.monotonic()
    trainer.train()
    elapsed = round(time.monotonic() - t0, 2)

    final_dir = out_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir), safe_serialization=True)
    processor.eval()
    processor.save_pretrained(str(final_dir / "processor"))
    (final_dir / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    (final_dir / "backbone_path.txt").write_text(str(args.backbone_path) + "\n")
    summary = {
        "dataset_dir": str(args.dataset_dir),
        "steps": max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch_size": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "tune_llm": bool(args.tune_llm),
        "trainable_params": trainable,
        "total_params": total,
        "elapsed_s": elapsed,
        "final_dir": str(final_dir),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[train_groot_t2] DONE in {elapsed}s -> {final_dir}", flush=True)


if __name__ == "__main__":
    main()
