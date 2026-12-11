#!/usr/bin/env python3
"""Causal-Aware Domain Randomization evaluation CLI.

Subcommands:
- ``retro-audit``: offline semantic & causal-prefix audit of a completed expansion directory (zero sim launch).
- ``build-manifest``: build deterministic stratified Causal-DR manifests (``smoke`` = 24 jobs, ``eval`` = 104 jobs).
- ``audit-baseline``: offline-audit a baseline expansion against a Causal-DR manifest's canonical grid edges.
- ``run``: execute a Causal-DR manifest, compute DR metrics (min_per_bin=1 & 2), diff baseline, and optionally export.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from wbc.data.fast_rua import export_fast_rua_dataset, validate_fast_rua_dataset
from wbc.data.lerobot import export_lerobot_dataset, validate_lerobot_dataset
from wbc.dev.causal_dr import (
    _is_audited,
    _is_pre_gate_passed,
    apply_local_spawn_offset,
    balance_mirror_episodes,
    check_landmark_visibility,
    compute_dr_metrics,
    in_fov_bin_key,
    out_of_fov_sector_key,
    sample_causal_dr_from_model,
)
from wbc.dev.engine import expand_teacher_batch
from wbc.eval.spec import from_scene_spec
from wbc.eval.verifier import (
    _resolve_geom_from_targets,
    _resolve_target_geom,
    evaluate_semantic_and_causal_prefix,
    resolve_target_geoms,
)
from wbc.paths import PROJECT
from wbc_link_server.scenes.success import physics_log

T1 = "IThorKitchenApproachTableAndLiftApple_scene13"
T2 = "IThorKitchenApproachDrawerAndOpen_scene13"
T3 = "IThorKitchenCloseDrawer_scene13"
T4 = "IThorKitchenOpenDrawer_scene13"
T6 = "IThorKitchenApproachDrawerAndClose_scene13"

TEACHER_FILES = {
    T1: "t1_lift_apple.py",
    T2: "t2_approach_open_drawer.py",
    T3: "t3_close_drawer.py",
    T4: "t4_open_drawer.py",
    T6: "t6_heldout_approach_close_drawer.py",
}

TASK_SHORT = {T1: "t1", T2: "t2", T3: "t3", T4: "t4", T6: "t6"}


def _resolve_bench_python(explicit: Path | None = None) -> str:
    candidates = []
    if explicit is not None:
        candidates.append(Path(explicit))
    if os.environ.get("WBC_BENCHMARK_PYTHON"):
        candidates.append(Path(os.environ["WBC_BENCHMARK_PYTHON"]))
    candidates.append(PROJECT / "data" / "locomanilab" / ".venv" / "bin" / "python")
    candidates.append(Path("/home/bai/projects/junsong/HITCH/data/locomanilab/.venv/bin/python"))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    raise FileNotFoundError(
        "could not locate executable LocoManiLab benchmark Python; pass --bench-python or set WBC_BENCHMARK_PYTHON"
    )


def _reset_task_snapshot(
    task_id: str,
    td: Path,
    *,
    seed: int,
    bench_python: str,
    episodes: list[int] | None = None,
) -> dict[int, np.ndarray]:
    env = dict(os.environ)
    env.setdefault("WBC_HAND", "revo2")
    env.setdefault("MUJOCO_GL", "disable")
    src_dir = str((PROJECT / "src").resolve())
    pp = env.get("PYTHONPATH", "")
    parts = [p for p in pp.split(os.pathsep) if p]
    if src_dir not in parts:
        parts.insert(0, src_dir)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    ep_list = sorted({0, *(int(e) for e in (episodes or []))})
    code = (
        "import numpy as np, pathlib, sys; "
        f"sys.path.insert(0, {src_dir!r}); "
        "from wbc_link_server.benchmarks.native import NativeTask; "
        f"td = pathlib.Path({str(td)!r}); "
        f"eps = {ep_list!r}; "
        f"nt = NativeTask({task_id!r}, td, seed={int(seed)}, episode=0); "
        "np.save(td / 'ep_00_qpos.npy', nt.data.qpos.copy()); "
        "[("
        "setattr(nt, 'episode', ep), "
        "nt.reset(), "
        "np.save(td / f'ep_{ep:02d}_qpos.npy', nt.data.qpos.copy())"
        ") for ep in eps if ep != 0]; "
        "nt.close()"
    )
    subprocess.run([bench_python, "-c", code], env=env, check=True, stdout=subprocess.DEVNULL)
    return {ep: np.load(td / f"ep_{ep:02d}_qpos.npy", allow_pickle=False) for ep in ep_list}


def _assign_measured_dr_bins(
    row: dict,
    spec: object,
    grid_edges_by_task: dict | None,
    *,
    sectors_by_task: dict | None = None,
) -> None:
    """Bin ``row`` consistently from measured ``initial_bearing_deg`` and ``(spawn_dx, spawn_dy)``."""
    dr_policy = dict(getattr(spec, "dr_policy", None) or {})
    policy_sweep = int(dr_policy.get("sweep_dir", 1))
    if "dr_bin" in row and "planned_dr_bin" not in row:
        row["planned_dr_bin"] = row.get("dr_bin")
    mode = row.get("dr_mode")
    bearing = row.get("initial_bearing_deg")
    if bearing is None:
        row["dr_bin"] = None
        if mode == "out_of_fov":
            row["mirror_abs_band"] = None
            row["arc_side"] = None
        return
    dx = float(row.get("spawn_dx", 0.0) or 0.0)
    dy = float(row.get("spawn_dy", 0.0) or 0.0)
    task = str(row.get("task", getattr(spec, "task_id", "")))
    if mode == "out_of_fov":
        if sectors_by_task is not None and task in sectors_by_task:
            sectors = sectors_by_task[task] or []
        else:
            sectors = dr_policy.get("out_of_fov_bearing_sectors") or []
        skey = out_of_fov_sector_key(float(bearing), sectors)
        if skey is not None:
            row["dr_bin"], row["mirror_abs_band"] = skey
            row["arc_side"] = "short" if (float(bearing) * policy_sweep > 0.0) else "long"
        else:
            row["dr_bin"] = None
            row["mirror_abs_band"] = None
            row["arc_side"] = None
    elif grid_edges_by_task and task in grid_edges_by_task:
        row["dr_bin"] = in_fov_bin_key(dx, dy, float(bearing), grid_edges_by_task[task])


def _validate_train_split_episodes(rows: list[dict], *, max_train_episode_exclusive: int = 80) -> None:
    bad: list[str] = []
    for r in rows:
        ep = r.get("episode")
        if isinstance(ep, bool) or not isinstance(ep, int) or not (0 <= ep < max_train_episode_exclusive):
            bad.append(f"{r.get('id', '?')}:episode={ep!r}")
    if bad:
        raise ValueError(
            f"Refusing to export episodes outside train split [0, {max_train_episode_exclusive}): {bad[:10]}"
        )


def _audit_expansion_rows(
    expansion_dir: Path,
    *,
    grid_edges_by_task: dict | None = None,
    sectors_by_task: dict | None = None,
) -> list[dict]:
    report_path = Path(expansion_dir) / "expansion_report.json"
    report = json.loads(report_path.read_text())
    audited: list[dict] = []

    for r in report.get("results") or []:
        row = dict(r)
        sim_dir = Path(row["sim_dir"]) if row.get("sim_dir") else None
        ep_dir = Path(row["episode_dir"]) if row.get("episode_dir") else None
        if sim_dir is None or not (sim_dir / "scene.xml").is_file():
            row["audit_error"] = "missing_sim_dir"
            row["v_semantic_passed"] = None
            row["v_causal_passed"] = None
            row["passed_vla_causal"] = False
            row["passed_vla"] = False
            audited.append(row)
            continue

        scene_spec = (
            json.loads((sim_dir / "scene_spec.json").read_text())
            if (sim_dir / "scene_spec.json").is_file()
            else {}
        )
        scene_targets = (
            json.loads((sim_dir / "scene_targets.json").read_text())
            if (sim_dir / "scene_targets.json").is_file()
            else {}
        )
        ep_meta = (
            json.loads((ep_dir / "episode.json").read_text())
            if ep_dir is not None and (ep_dir / "episode.json").is_file()
            else {}
        )
        bench = (
            json.loads((sim_dir / "benchmark_result.json").read_text())
            if (sim_dir / "benchmark_result.json").is_file()
            else {}
        )

        spec = from_scene_spec(scene_spec)
        model = mujoco.MjModel.from_xml_path(str(sim_dir / "scene.xml"))
        data = mujoco.MjData(model)
        qpos_log, _qvel_log, times, complete = physics_log(sim_dir)
        if not complete:
            row["audit_error"] = "incomplete_physics_log"
            row["v_semantic_passed"] = None
            row["v_causal_passed"] = None
            row["passed_vla_causal"] = False
            row["passed_vla"] = False
            audited.append(row)
            continue
        tname = spec.objects.get("target", "")
        tgid = _resolve_geom_from_targets(model, scene_targets, tname)
        if tgid is None:
            tgid = _resolve_target_geom(model, tname)
        tset = set(resolve_target_geoms(model, tgid, scene_targets, tname)) if tgid is not None else None
        cam_id = ep_meta.get("camera") or "zed_mini"

        v_sem, v_cau = evaluate_semantic_and_causal_prefix(
            model,
            data,
            qpos_log,
            times,
            tgid,
            tset,
            cam_id,
            spec,
            episode_dir=ep_dir,
            ep_meta=ep_meta,
            sim_dir=sim_dir,
        )

        verdict_disk = (
            json.loads((ep_dir / "verdict.json").read_text())
            if ep_dir is not None and (ep_dir / "verdict.json").is_file()
            else {}
        )
        dx = float(row.get("spawn_dx", ep_meta.get("spawn_dx", 0.0)) or 0.0)
        dy = float(row.get("spawn_dy", ep_meta.get("spawn_dy", 0.0)) or 0.0)
        yaw = float(row.get("spawn_yaw_deg", ep_meta.get("spawn_yaw_deg", 0.0)) or 0.0)
        row["spawn_dx"] = dx
        row["spawn_dy"] = dy
        row["spawn_yaw_deg"] = yaw
        row["exceeded_step_budget"] = bool(bench.get("exceeded_step_budget", False))
        row["v_semantic"] = v_sem
        row["v_causal_prefix"] = v_cau
        row["v_semantic_passed"] = bool(v_sem["passed"])
        row["v_causal_passed"] = bool(v_cau["passed"])
        row["started_out_of_fov"] = bool(v_cau["started_out_of_fov"])
        row["pre_lockon_ratio"] = v_cau.get("pre_lockon_ratio")
        row["observed_turn_dir"] = int(v_cau.get("observed_turn_dir") or 0)
        row["first_turn_deg"] = v_cau.get("first_turn_deg")
        row["request_alignment"] = v_cau.get("request_alignment")
        row["sweep_dir"] = int(spec.dr_policy.get("sweep_dir", 1))
        row["initial_bearing_deg"] = v_sem.get("initial_bearing_deg")
        row["initial_landmark_visible"] = bool(v_sem.get("initial_landmark_visible"))
        if "passed_vla_pre_causal" in verdict_disk and verdict_disk["passed_vla_pre_causal"] is not None:
            pre_causal: bool | None = bool(verdict_disk["passed_vla_pre_causal"])
        elif "passed_vla_pre_causal" in r and r["passed_vla_pre_causal"] is not None:
            pre_causal = bool(r["passed_vla_pre_causal"])
        elif (
            isinstance(verdict_disk.get("v_semantic"), dict)
            or isinstance(verdict_disk.get("v_causal_prefix"), dict)
            or isinstance(r.get("v_semantic_passed"), bool)
            or isinstance(r.get("v_causal_passed"), bool)
        ):
            pre_causal = None
        else:
            pre_causal = bool(r.get("passed_vla"))
        row["passed_vla_pre_causal"] = pre_causal
        if pre_causal is None:
            row["audit_error"] = "missing_pre_gate_verdict"
            row["passed_vla_causal"] = False
            row["passed_vla"] = False
        else:
            row["passed_vla_causal"] = bool(pre_causal and v_sem["passed"] and v_cau["passed"])
            row["passed_vla"] = row["passed_vla_causal"]
        reasons = list(row.get("failure_reasons") or [])
        for code in (*(v_sem.get("violations") or []), *(v_cau.get("violations") or [])):
            if code not in reasons:
                reasons.append(code)
        row["failure_reasons"] = reasons

        if not row.get("dr_mode"):
            if abs(dx) < 1e-6 and abs(dy) < 1e-6 and abs(yaw) < 1e-6:
                row["dr_mode"] = "nominal"
            elif row["started_out_of_fov"]:
                row["dr_mode"] = "out_of_fov"
            else:
                row["dr_mode"] = "in_fov"

        _assign_measured_dr_bins(row, spec, grid_edges_by_task, sectors_by_task=sectors_by_task)

        audited.append(row)
    return audited


def cmd_retro_audit(args: argparse.Namespace) -> None:
    audited = _audit_expansion_rows(args.expansion_dir)
    metrics = compute_dr_metrics(audited)
    audited_ok = [r for r in audited if _is_audited(r)]
    sem_fail_hist = Counter(
        code for r in audited_ok for code in ((r.get("v_semantic") or {}).get("violations") or [])
    )
    cau_fail_hist = Counter(
        code for r in audited_ok for code in ((r.get("v_causal_prefix") or {}).get("violations") or [])
    )
    passed_legacy = [r for r in audited_ok if _is_pre_gate_passed(r)]
    summary = {
        "expansion_dir": str(args.expansion_dir.resolve()),
        "total_episodes": len(audited),
        "missing_audit_count": metrics["missing_audit_count"],
        "legacy_passed_vla": metrics["total_passed_pre_gate"],
        "causal_passed_vla": metrics["total_passed_vla"],
        "v_semantic_failed_total": sum(1 for r in audited_ok if r["v_semantic_passed"] is False),
        "v_semantic_failed_on_passed_vla": sum(1 for r in passed_legacy if r["v_semantic_passed"] is False),
        "v_causal_failed_total": sum(1 for r in audited_ok if r["v_causal_passed"] is False),
        "v_causal_failed_on_passed_vla": sum(1 for r in passed_legacy if r["v_causal_passed"] is False),
        "started_out_of_fov_total": sum(1 for r in audited_ok if r.get("started_out_of_fov")),
        "CLR": metrics["CLR"],
        "SCR": metrics["SCR"],
        "raw_out_of_fov_oracle_sign_rate": metrics["raw_out_of_fov_oracle_sign_rate"],
        "sweep_dir_constancy": metrics["sweep_dir_constancy"],
        "semantic_violation_counts": dict(sem_fail_hist.most_common()),
        "causal_violation_counts": dict(cau_fail_hist.most_common()),
        "metrics": metrics,
        "episodes": audited,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k not in ("episodes", "metrics")},
            indent=2,
        )
    )


def cmd_build_manifest(args: argparse.Namespace) -> None:
    bench_python = _resolve_bench_python(args.bench_python)
    teachers_dir = PROJECT / "tasks" / "teachers"

    if args.preset == "smoke":
        plan = [
            (T2, list(range(0, 2)), list(range(2, 8)), list(range(8, 10)), 4, 0),
            (T3, list(range(0, 2)), list(range(2, 12)), [], 0, 0),
        ]
    else:
        plan = [
            (T1, list(range(0, 4)), list(range(4, 24)), [], 0, 3),
            (T2, list(range(0, 4)), list(range(4, 28)), list(range(28, 32)), 8, 3),
            (T3, list(range(0, 4)), list(range(4, 24)), [], 0, 3),
            (T6, list(range(0, 4)), list(range(4, 20)), list(range(20, 24)), 8, 3),
        ]

    jobs: list[dict] = []
    grid_edges_by_task: dict[str, dict] = {}
    sectors_by_task: dict[str, list[list[float]]] = {}
    valid_bins_by_task: dict[str, dict] = {}
    rejection_counts_by_task: dict[str, dict] = {}
    sweep_dir_by_task: dict[str, int] = {}

    for task_idx, (task_id, nom_eps, infov_eps, oof_eps, oof_count, v5_quota) in enumerate(plan):
        teacher_path = str((teachers_dir / TEACHER_FILES[task_id]).resolve())
        short = TASK_SHORT[task_id]
        all_eps = sorted(set(nom_eps + infov_eps + oof_eps))
        with tempfile.TemporaryDirectory(prefix=f"hitch-dr-{short}-") as td_str:
            td = Path(td_str)
            ep_qpos_map = _reset_task_snapshot(task_id, td, seed=args.seed, bench_python=bench_python, episodes=all_eps)
            scene_spec = json.loads((td / "scene_spec.json").read_text())
            scene_targets = json.loads((td / "scene_targets.json").read_text())
            spec = from_scene_spec(scene_spec)
            sweep_dir_by_task[task_id] = int(spec.dr_policy.get("sweep_dir", 1))
            model = mujoco.MjModel.from_xml_path(str(td / "scene.xml"))
            data = mujoco.MjData(model)
            base_qpos = ep_qpos_map[0].copy()
            tname = spec.objects.get("target", "")
            tgid = _resolve_geom_from_targets(model, scene_targets, tname) or _resolve_target_geom(model, tname)
            if tgid is None:
                raise RuntimeError(f"cannot resolve target geom for {task_id}")
            tset = set(resolve_target_geoms(model, tgid, scene_targets, tname))

            in_res = sample_causal_dr_from_model(
                model,
                base_qpos,
                tgid,
                tset,
                spec,
                camera_profile="zed_mini",
                mode="in_fov",
                count=len(infov_eps),
                seed=int(args.seed) + task_idx * 101,
                episodes=infov_eps,
                dx_bins=2,
                dy_bins=2,
                bearing_bins=3,
                episode_qpos_map=ep_qpos_map,
            )
            grid_edges_by_task[task_id] = in_res["grid_edges"]
            sectors_by_task[task_id] = [list(s) for s in (spec.dr_policy.get("out_of_fov_bearing_sectors") or [])]
            task_valid_bins: dict[str, list[str]] = {"in_fov": in_res["valid_bins"], "out_of_fov": []}
            task_rej: dict[str, dict] = {"in_fov": in_res["rejection_counts"]}

            task_jobs: list[dict] = []
            for ep in nom_eps:
                apply_local_spawn_offset(model, data, ep_qpos_map[ep])
                ep_nom_vis = check_landmark_visibility(
                    model,
                    data,
                    tgid,
                    tset,
                    "zed_mini",
                    mode=str(spec.dr_policy.get("approach_landmark", "target")),
                )
                ep_nom_bin = in_fov_bin_key(0.0, 0.0, float(ep_nom_vis["bearing_deg"]), in_res["grid_edges"])
                task_jobs.append(
                    {
                        "id": f"{short}_nom_ep{ep:02d}",
                        "task": task_id,
                        "teacher": teacher_path,
                        "seed": int(args.seed),
                        "episode": int(ep),
                        "spawn_dx": 0.0,
                        "spawn_dy": 0.0,
                        "spawn_yaw_deg": 0.0,
                        "initial_bearing_deg": ep_nom_vis["bearing_deg"],
                        "initial_dist_xy_m": ep_nom_vis["dist_xy_m"],
                        "dr_mode": "nominal",
                        "dr_bin": ep_nom_bin,
                        "sweep_dir": int(spec.dr_policy.get("sweep_dir", 1)),
                        "ignore_step_budget": False,
                        "is_recovery": False,
                        "run_robustness": False,
                    }
                )

            for i, s in enumerate(in_res["samples"]):
                task_jobs.append(
                    {
                        "id": f"{short}_infov_{i:02d}_ep{s['episode']:02d}",
                        "task": task_id,
                        "teacher": teacher_path,
                        "seed": int(args.seed),
                        "episode": int(s["episode"]),
                        "spawn_dx": s["spawn_dx"],
                        "spawn_dy": s["spawn_dy"],
                        "spawn_yaw_deg": s["spawn_yaw_deg"],
                        "initial_bearing_deg": s["initial_bearing_deg"],
                        "initial_dist_xy_m": s["initial_dist_xy_m"],
                        "dr_mode": "in_fov",
                        "dr_bin": s["dr_bin"],
                        "sweep_dir": int(spec.dr_policy.get("sweep_dir", 1)),
                        "ignore_step_budget": False,
                        "is_recovery": bool(abs(float(s["spawn_yaw_deg"])) >= 30.0),
                        "run_robustness": False,
                    }
                )

            if oof_count > 0:
                oof_res = sample_causal_dr_from_model(
                    model,
                    base_qpos,
                    tgid,
                    tset,
                    spec,
                    camera_profile="zed_mini",
                    mode="out_of_fov",
                    count=oof_count,
                    seed=int(args.seed) + task_idx * 101 + 50,
                    episodes=oof_eps,
                    episode_qpos_map=ep_qpos_map,
                )
                sectors_by_task[task_id] = oof_res["sectors"]
                task_valid_bins["out_of_fov"] = oof_res["valid_bins"]
                task_rej["out_of_fov"] = oof_res["rejection_counts"]
                for i, s in enumerate(oof_res["samples"]):
                    task_jobs.append(
                        {
                            "id": f"{short}_oof_{i:02d}_ep{s['episode']:02d}_{s['arc_side']}",
                            "task": task_id,
                            "teacher": teacher_path,
                            "seed": int(args.seed),
                            "episode": int(s["episode"]),
                            "spawn_dx": 0.0,
                            "spawn_dy": 0.0,
                            "spawn_yaw_deg": s["spawn_yaw_deg"],
                            "initial_bearing_deg": s["initial_bearing_deg"],
                            "initial_dist_xy_m": s["initial_dist_xy_m"],
                            "dr_mode": "out_of_fov",
                            "dr_bin": s["dr_bin"],
                            "sweep_dir": s["sweep_dir"],
                            "arc_side": s["arc_side"],
                            "mirror_abs_band": s["mirror_abs_band"],
                            "mirror_group": s["mirror_group"],
                            "ignore_step_budget": True,
                            "is_recovery": True,
                            "run_robustness": False,
                        }
                    )

            if v5_quota > 0 and task_jobs:
                # Spread V5 robustness checks deterministically across the task's jobs (1 nominal + 2 DR)
                idxs = sorted({0, len(nom_eps), min(len(task_jobs) - 1, len(nom_eps) + len(infov_eps) // 2)})
                for idx in idxs[:v5_quota]:
                    task_jobs[idx]["run_robustness"] = True

            valid_bins_by_task[task_id] = task_valid_bins
            rejection_counts_by_task[task_id] = task_rej
            jobs.extend(task_jobs)

    manifest = {
        "preset": args.preset,
        "seed": int(args.seed),
        "total_jobs": len(jobs),
        "v5_marked_jobs": sum(1 for j in jobs if j.get("run_robustness")),
        "grid_edges_by_task": grid_edges_by_task,
        "sectors_by_task": sectors_by_task,
        "valid_bins_by_task": valid_bins_by_task,
        "sweep_dir_by_task": sweep_dir_by_task,
        "rejection_counts_by_task": rejection_counts_by_task,
        "jobs": jobs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "preset": manifest["preset"],
                "total_jobs": manifest["total_jobs"],
                "v5_marked_jobs": manifest["v5_marked_jobs"],
                "tasks": {
                    t: {
                        "jobs": sum(1 for j in jobs if j["task"] == t),
                        "valid_in_fov_bins": len(valid_bins_by_task[t]["in_fov"]),
                        "valid_oof_bins": len(valid_bins_by_task[t]["out_of_fov"]),
                    }
                    for t in valid_bins_by_task
                },
            },
            indent=2,
        )
    )


def cmd_audit_baseline(args: argparse.Namespace) -> None:
    manifest = json.loads(args.grid_manifest.read_text())
    grid_edges = manifest.get("grid_edges_by_task") or {}
    sectors_by_task = manifest.get("sectors_by_task")
    valid_bins = manifest.get("valid_bins_by_task") or {}
    sweep_dirs = manifest.get("sweep_dir_by_task") or None
    audited = _audit_expansion_rows(
        args.baseline_dir,
        grid_edges_by_task=grid_edges,
        sectors_by_task=sectors_by_task,
    )
    metrics_min1 = compute_dr_metrics(audited, valid_bins_by_task=valid_bins, min_per_bin=1, sweep_dir_by_task=sweep_dirs)
    metrics_min2 = compute_dr_metrics(audited, valid_bins_by_task=valid_bins, min_per_bin=2, sweep_dir_by_task=sweep_dirs)
    out = {
        "baseline_dir": str(args.baseline_dir.resolve()),
        "grid_manifest": str(args.grid_manifest.resolve()),
        "metrics_min1": metrics_min1,
        "metrics_min2": metrics_min2,
        "episodes": audited,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"metrics_min1": metrics_min1, "metrics_min2": metrics_min2}, indent=2))


def _diff_metrics(cur: dict, base: dict) -> dict:
    keys = (
        "yield_rate",
        "strict_budget_yield_rate",
        "H_norm",
        "CLR",
        "SCR",
        "raw_out_of_fov_oracle_sign_rate",
        "sweep_dir_constancy",
        "avg_wall_s_passed",
        "v5_mean_robust_pass_rate",
    )
    diff: dict = {}
    for k in keys:
        c, b = cur.get(k), base.get(k)
        diff[k] = {
            "current": c,
            "baseline": b,
            "delta": round(float(c) - float(b), 4) if (c is not None and b is not None) else None,
        }
    for sub in ("in_fov", "out_of_fov"):
        c = (cur.get("CVC") or {}).get(sub)
        b = (base.get("CVC") or {}).get(sub)
        diff[f"CVC.{sub}"] = {
            "current": c,
            "baseline": b,
            "delta": round(float(c) - float(b), 4) if (c is not None and b is not None) else None,
        }
    return diff


def _to_lerobot_item(r: dict) -> dict:
    sim_dir = Path(r["sim_dir"])
    scene_spec_p = sim_dir / "scene_spec.json"
    task_text = str(r.get("task", "unspecified"))
    if scene_spec_p.is_file():
        sc = json.loads(scene_spec_p.read_text())
        task_text = str((sc.get("task") or {}).get("instruction") or task_text)
    return {
        "sim_dir": sim_dir,
        "task": task_text,
        "hand": r.get("hand") or "revo2",
        "camera": r.get("camera") or "zed_mini",
        "profile": r.get("profile") or "g1_revo2_zedmini",
        "actor_type": "robot_dev_teacher",
        "source_episode": str(r.get("id", sim_dir.name)),
    }


def cmd_run(args: argparse.Namespace) -> None:
    manifest = json.loads(args.manifest.read_text())
    jobs = manifest["jobs"] if isinstance(manifest, dict) else manifest
    if args.export_dir is not None:
        _validate_train_split_episodes(jobs, max_train_episode_exclusive=80)
    valid_bins = manifest.get("valid_bins_by_task") if isinstance(manifest, dict) else None
    grid_edges = manifest.get("grid_edges_by_task") if isinstance(manifest, dict) else None
    sectors_by_task = manifest.get("sectors_by_task") if isinstance(manifest, dict) else None
    sweep_dirs = manifest.get("sweep_dir_by_task") if isinstance(manifest, dict) else None

    exp_report = expand_teacher_batch(
        jobs,
        args.out,
        workers=args.workers,
        resume=args.resume,
        timeout_s=args.timeout_s,
    )
    spec_cache: dict[str, object] = {}
    results = []
    for raw_r in exp_report["results"]:
        r = dict(raw_r)
        task_id = str(r.get("task", ""))
        if task_id not in spec_cache:
            sd = Path(r["sim_dir"]) if r.get("sim_dir") else None
            sc = (
                json.loads((sd / "scene_spec.json").read_text())
                if sd is not None and (sd / "scene_spec.json").is_file()
                else {"kind": "locomanilab", "benchmark_task": task_id, "task": {"instruction": ""}}
            )
            spec_cache[task_id] = from_scene_spec(sc)
        _assign_measured_dr_bins(r, spec_cache[task_id], grid_edges, sectors_by_task=sectors_by_task)
        results.append(r)
    metrics_min1 = compute_dr_metrics(results, valid_bins_by_task=valid_bins, min_per_bin=1, sweep_dir_by_task=sweep_dirs)
    metrics_min2 = compute_dr_metrics(results, valid_bins_by_task=valid_bins, min_per_bin=2, sweep_dir_by_task=sweep_dirs)

    dr_report: dict = {
        "manifest": str(args.manifest.resolve()),
        "out_dir": str(args.out.resolve()),
        "metrics_min1": metrics_min1,
        "metrics_min2": metrics_min2,
        "grid_edges_by_task": grid_edges,
        "valid_bins_by_task": valid_bins,
        "results": results,
    }

    if args.compare is not None:
        base_json = json.loads(args.compare.read_text())
        base_m1 = base_json.get("metrics_min1") or base_json.get("metrics") or base_json
        diff = _diff_metrics(metrics_min1, base_m1)
        dr_report["baseline_diff"] = diff
        print("=== Baseline Diff (min_per_bin=1) ===")
        print(json.dumps(diff, indent=2))

    if args.export_dir is not None:
        _validate_train_split_episodes(results, max_train_episode_exclusive=80)
        export_dir = Path(args.export_dir).resolve()
        export_dir.mkdir(parents=True, exist_ok=True)
        balanced = balance_mirror_episodes(results)
        lerobot_dir = export_dir / "lerobot"
        rua_dir = export_dir / "fast_rua"
        lr_items = [_to_lerobot_item(r) for r in balanced if r.get("sim_dir") and Path(r["sim_dir"]).is_dir()]
        lr_summary = export_lerobot_dataset(lr_items, lerobot_dir, fps=20, action_space="both", excise_dead_time=True)
        lr_val = validate_lerobot_dataset(lerobot_dir)
        rua_entries = [
            {"episode_dir": Path(r["episode_dir"])}
            for r in balanced
            if r.get("episode_dir") and Path(r["episode_dir"]).is_dir()
        ]
        rua_summary = export_fast_rua_dataset(rua_entries, rua_dir)
        rua_val = validate_fast_rua_dataset(rua_dir)
        export_info = {
            "balanced_episode_count": len(balanced),
            "lerobot_summary": lr_summary,
            "lerobot_validation": lr_val,
            "fast_rua_summary": rua_summary,
            "fast_rua_validation": rua_val,
            "skipped_privileged": rua_summary.get("skipped_privileged", 0),
        }
        dr_report["export"] = export_info
        (export_dir / "export_report.json").write_text(json.dumps(export_info, indent=2) + "\n")

    (args.out / "dr_eval_report.json").write_text(json.dumps(dr_report, indent=2) + "\n")
    print(json.dumps({"metrics_min1": metrics_min1, "metrics_min2": metrics_min2}, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ret = sub.add_parser("retro-audit")
    p_ret.add_argument("--expansion-dir", type=Path, required=True)
    p_ret.add_argument("--out", type=Path, required=True)

    p_bm = sub.add_parser("build-manifest")
    p_bm.add_argument("--preset", choices=("smoke", "eval"), required=True)
    p_bm.add_argument("--out", type=Path, required=True)
    p_bm.add_argument("--seed", type=int, default=0)
    p_bm.add_argument("--bench-python", type=Path, default=None)

    p_ab = sub.add_parser("audit-baseline")
    p_ab.add_argument("--baseline-dir", type=Path, required=True)
    p_ab.add_argument("--grid-manifest", type=Path, required=True)
    p_ab.add_argument("--out", type=Path, required=True)

    p_run = sub.add_parser("run")
    p_run.add_argument("--manifest", type=Path, required=True)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--workers", type=int, default=8)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--timeout-s", type=float, default=240.0)
    p_run.add_argument("--compare", type=Path, default=None)
    p_run.add_argument("--export-dir", type=Path, default=None)

    args = p.parse_args()
    if args.cmd == "retro-audit":
        cmd_retro_audit(args)
    elif args.cmd == "build-manifest":
        cmd_build_manifest(args)
    elif args.cmd == "audit-baseline":
        cmd_audit_baseline(args)
    elif args.cmd == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
