#!/usr/bin/env python3
"""Export controlled Stage 1 ablation datasets (Exp-A / Exp-B / Exp-C) in LeRobot v2.1 format.

Reads completed Teacher expansion results (``jobs/*/result.json``) for a task, constructs matched-size
subsets:
  - ``exp_a``: full gated (``passed_vla=True``), mixing ``yaw=0°`` + turned-away yaw recovery (``±30..±60°``)
  - ``exp_b``: unfiltered (``native_success=True``), prioritizing/including episodes that FAILED ``V_vis / V_pace / V3``
    alongside normal successes up to matched count ``N`` to quantify Verifier gate value
  - ``exp_c``: full gated (``passed_vla=True``), ``yaw=0°`` ONLY, matched count ``N`` to quantify recovery value

Every dataset uses 49-D ego-centric whole-body reference actions (``action_space="ref"``) and 79-D
world-coordinate-free proprioception, plus ``meta/modality.json`` and ``meta/stats.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from wbc.data.lerobot import export_lerobot_dataset, validate_lerobot_dataset


def _load_results(exp_dirs: list[Path], task_id: str, *, max_train_episode: int = 79) -> list[dict]:
    """Load expansion results strictly within the training split and deduplicate by logical job identity."""
    by_key: dict[tuple, dict] = {}
    for d in exp_dirs:
        jobs_dir = d / "jobs"
        if not jobs_dir.is_dir():
            continue
        for rp in sorted(jobs_dir.glob("*/result.json")):
            r = json.loads(rp.read_text())
            if r.get("task") != task_id:
                continue
            ep = int(r.get("episode", -1))
            if ep < 0 or ep > max_train_episode:
                continue
            sim_dir = r.get("sim_dir") or ""
            if not sim_dir or not Path(sim_dir).is_dir():
                continue
            yaw = round(float(r.get("spawn_yaw_deg", 0.0)), 2)
            raw_id = str(r.get("id") or r.get("job_id") or "")
            script_tag = Path(str(r.get("script") or "")).stem if r.get("script") else ""
            # Resolve teacher identity independently of yaw bucket so gated & ungated runs never collide
            if r.get("mode"):
                teacher_mode = str(r["mode"])
            elif "ungated" in raw_id or "ungated" in script_tag or "ungated" in sim_dir:
                teacher_mode = "ungated"
            elif script_tag:
                teacher_mode = script_tag
            else:
                teacher_mode = "default"
            logical_key = (task_id, ep, yaw, teacher_mode)
            # Prefer passing reruns if duplicate logical job exists across merged directories
            prev = by_key.get(logical_key)
            if prev is None or (not prev.get("passed_vla") and r.get("passed_vla")):
                by_key[logical_key] = r
    return list(by_key.values())


def _to_export_item(r: dict, default_task_text: str) -> dict:
    sim_dir = Path(r["sim_dir"])
    scene_spec_p = sim_dir / "scene_spec.json"
    task_text = default_task_text
    if scene_spec_p.is_file():
        spec = json.loads(scene_spec_p.read_text())
        task_text = str(spec.get("task", {}).get("instruction") or default_task_text)
    return {
        "sim_dir": sim_dir,
        "task": task_text,
        "hand": r.get("hand") or "revo2",
        "camera": r.get("camera") or "zed_mini",
        "profile": r.get("profile") or "g1_revo2_zedmini",
        "actor_type": "robot_dev_teacher",
        "source_episode": f"{r.get('id', r.get('job_id', sim_dir.name))}_ep{r.get('episode', 0)}_yaw{r.get('spawn_yaw_deg', 0)}",
    }


def _aggregate_stats_json(dataset_dir: Path) -> None:
    """Write aggregate ``meta/stats.json`` from ``meta/episodes_stats.jsonl`` for Isaac-GR00T compatibility."""
    ep_stats_path = dataset_dir / "meta" / "episodes_stats.jsonl"
    rows = [json.loads(line)["stats"] for line in ep_stats_path.read_text().splitlines() if line.strip()]
    if not rows:
        return
    agg: dict[str, dict] = {}
    for key in rows[0]:
        if key.startswith("observation.images."):
            mins = np.stack([np.asarray(r[key]["min"], dtype=np.float64) for r in rows], axis=0)
            maxs = np.stack([np.asarray(r[key]["max"], dtype=np.float64) for r in rows], axis=0)
            means = np.stack([np.asarray(r[key]["mean"], dtype=np.float64) for r in rows], axis=0)
            stds = np.stack([np.asarray(r[key]["std"], dtype=np.float64) for r in rows], axis=0)
            counts = np.array([int(r[key]["count"][0]) for r in rows], dtype=np.float64)
            total = float(counts.sum())
            w = counts.reshape(-1, 1, 1, 1) / max(total, 1.0)
            mean = (means * w).sum(axis=0)
            var = ((stds**2 + (means - mean[None, ...]) ** 2) * w).sum(axis=0)
            agg[key] = {
                "min": mins.min(axis=0).tolist(),
                "max": maxs.max(axis=0).tolist(),
                "mean": mean.tolist(),
                "std": np.sqrt(np.maximum(var, 0.0)).tolist(),
                "count": [int(total)],
            }
            continue
        mins = np.stack([np.asarray(r[key]["min"], dtype=np.float64) for r in rows], axis=0)
        maxs = np.stack([np.asarray(r[key]["max"], dtype=np.float64) for r in rows], axis=0)
        means = np.stack([np.asarray(r[key]["mean"], dtype=np.float64) for r in rows], axis=0)
        stds = np.stack([np.asarray(r[key]["std"], dtype=np.float64) for r in rows], axis=0)
        counts = np.array([int(r[key]["count"][0]) for r in rows], dtype=np.float64)
        total = float(counts.sum())
        w = counts[:, None] / max(total, 1.0)
        mean = (means * w).sum(axis=0)
        var = ((stds**2 + (means - mean[None, :]) ** 2) * w).sum(axis=0)
        agg[key] = {
            "min": mins.min(axis=0).tolist(),
            "max": maxs.max(axis=0).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(np.maximum(var, 0.0)).tolist(),
            "count": [int(total)],
        }
    (dataset_dir / "meta" / "stats.json").write_text(json.dumps(agg, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--exp-dirs", type=Path, nargs="+", required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--target-n", type=int, default=80, help="Target matched episode count per ablation")
    p.add_argument("--yaw-ratio", type=float, default=0.35, help="Fraction of yaw-recovery episodes in Exp-A")
    p.add_argument("--only", choices=["all", "exp_a", "exp_b", "exp_c"], default="all")
    p.add_argument("--max-train-episode", type=int, default=79, help="Strict train/eval split boundary (eval >= 80)")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()

    rows = _load_results(args.exp_dirs, args.task, max_train_episode=args.max_train_episode)
    passed_yaw0 = [r for r in rows if r.get("passed_vla") and abs(float(r.get("spawn_yaw_deg", 0.0))) < 1e-3]
    passed_rec = [r for r in rows if r.get("passed_vla") and abs(float(r.get("spawn_yaw_deg", 0.0))) >= 1e-3]
    native_failed_gate = [
        r for r in rows if (r.get("v1_passed") or r.get("native_success")) and not r.get("passed_vla")
    ]
    fail_yaw0 = [r for r in native_failed_gate if abs(float(r.get("spawn_yaw_deg", 0.0))) < 1e-3]
    fail_rec = [r for r in native_failed_gate if abs(float(r.get("spawn_yaw_deg", 0.0))) >= 1e-3]

    print(
        f"[stage1_export] {args.task}: total={len(rows)} passed_yaw0={len(passed_yaw0)} "
        f"passed_rec={len(passed_rec)} native_failed_gate={len(native_failed_gate)} "
        f"(fail_yaw0={len(fail_yaw0)}, fail_rec={len(fail_rec)})",
        flush=True,
    )

    # Choose a matched count feasible for all requested ablations (including yaw=0-only Exp-C)
    n_feasible = min(args.target_n, len(passed_yaw0) + len(passed_rec))
    if args.only in ("all", "exp_c"):
        n_feasible = min(n_feasible, len(passed_yaw0))
    n_rec_target = min(len(passed_rec), int(round(n_feasible * args.yaw_ratio)))
    n_y0_for_a = min(len(passed_yaw0), n_feasible - n_rec_target)
    exp_a_rows = passed_yaw0[:n_y0_for_a] + passed_rec[:n_rec_target]
    n_matched = len(exp_a_rows)

    # Exp-B: unfiltered native_success matched BOTH in total count AND yaw0/recovery bucket split
    b_y0 = list(fail_yaw0[:n_y0_for_a])
    if len(b_y0) < n_y0_for_a:
        b_y0.extend(passed_yaw0[: n_y0_for_a - len(b_y0)])
    b_rec = list(fail_rec[:n_rec_target])
    if len(b_rec) < n_rec_target:
        b_rec.extend(passed_rec[: n_rec_target - len(b_rec)])
    exp_b_rows = b_y0 + b_rec

    # Exp-C: full gated yaw=0 ONLY, exact matched count n_matched
    exp_c_rows = passed_yaw0[:n_matched]

    subsets = {"exp_a": exp_a_rows, "exp_b": exp_b_rows, "exp_c": exp_c_rows}
    if args.only != "all":
        subsets = {args.only: subsets[args.only]}

    summary = {}
    for name, sub in subsets.items():
        if not sub:
            print(f"[stage1_export] skip {name}: 0 episodes", flush=True)
            continue
        out_dir = args.out_root / name
        items = [_to_export_item(r, args.task) for r in sub]
        # Exp-B is the ungated baseline: keep raw unexcised stalls so Verifier + dead-time excision value is measured
        use_excise = (name != "exp_b")
        info = export_lerobot_dataset(
            items, out_dir, fps=20, action_space="ref", excise_dead_time=use_excise, workers=args.workers
        )
        _aggregate_stats_json(out_dir)
        val = validate_lerobot_dataset(out_dir)
        non_dead_errors = [e for e in val["errors"] if "dead_time_ratio" not in e]
        if (use_excise and not val["valid"]) or (not use_excise and non_dead_errors):
            raise RuntimeError(f"Validation failed for {out_dir}: {val['errors']}")
        manifest = {
            "name": name,
            "task": args.task,
            "num_episodes": len(sub),
            "num_yaw0": sum(1 for r in sub if abs(float(r.get("spawn_yaw_deg", 0.0))) < 1e-3),
            "num_yaw_recovery": sum(1 for r in sub if abs(float(r.get("spawn_yaw_deg", 0.0))) >= 1e-3),
            "num_gate_failed_included": sum(1 for r in sub if not r.get("passed_vla")),
            "total_frames": info["total_frames"],
            "valid": val["valid"],
            "max_dead_time_ratio": val["max_dead_time_ratio"],
            "max_sync_error_ms": val["max_sync_error_ms"],
        }
        (out_dir / "ablation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        summary[name] = manifest
        print(f"[stage1_export] exported {name}: {json.dumps(manifest)}", flush=True)

    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
