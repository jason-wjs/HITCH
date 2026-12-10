#!/usr/bin/env python3
"""Parallel closed-loop unseen-seed evaluator for Stage 1 (ACT / GR00T checkpoints).

Evaluates a running ``HttpChunkPolicy`` server across 20 unseen seeds (``episode 80..99``:
10 at ``yaw=0°`` + 10 at ``yaw=±30°``) using concurrent ``policy_eval`` workers, verifies every
rollout with the layered V0-V4+V_vis+V_pace verifier, and writes a full-denominator report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def _build_eval_jobs(episodes_zero: list[int], episodes_yaw: list[int]) -> list[dict]:
    jobs = []
    for ep in episodes_zero:
        jobs.append({"job_id": f"ep{ep:02d}_yaw+0", "episode": ep, "spawn_yaw_deg": 0.0, "bucket": "yaw0"})
    for i, ep in enumerate(episodes_yaw):
        yaw = 30.0 if (i % 2 == 0) else -30.0
        sign = "+" if yaw >= 0 else ""
        jobs.append({"job_id": f"ep{ep:02d}_yaw{sign}{int(yaw)}", "episode": ep, "spawn_yaw_deg": yaw, "bucket": "yaw30"})
    return jobs


def _fetch_policy_identity(policy_url: str) -> dict:
    try:
        with urllib.request.urlopen(f"{policy_url.rstrip('/')}/health", timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def _run_one(
    job: dict,
    *,
    task: str,
    policy_url: str,
    out_dir: Path,
    bench_python: str,
    replan_steps: int,
    temporal_ensemble_k: float,
    max_seconds: float | None,
    reanchor_xy: bool,
    start_delay_s: float,
    run_fingerprint: str | None,
) -> dict:
    if start_delay_s > 0:
        time.sleep(start_delay_s)
    job_dir = out_dir / "jobs" / job["job_id"]
    res_path = job_dir / "result.json"
    if run_fingerprint is not None and res_path.is_file():
        cached = json.loads(res_path.read_text())
        if cached.get("run_fingerprint") == run_fingerprint:
            return cached

    job_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        bench_python,
        "-m",
        "wbc.eval.policy_eval",
        "--task",
        task,
        "--episode",
        str(job["episode"]),
        "--seed",
        "0",
        "--spawn-yaw-deg",
        str(job["spawn_yaw_deg"]),
        "--policy-url",
        policy_url,
        "--out-dir",
        str(job_dir),
        "--replan-steps",
        str(replan_steps),
        "--temporal-ensemble-k",
        str(temporal_ensemble_k),
        "--verify",
    ]
    if max_seconds is not None:
        cmd += ["--max-seconds", str(max_seconds)]
    if not reanchor_xy:
        cmd.append("--no-reanchor-xy")

    env = dict(os.environ)
    env.setdefault("MUJOCO_GL", "egl")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    repo_root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(repo_root / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    t0 = time.monotonic()
    last_err = ""
    timed_out = False
    for _attempt in range(2):
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            last_err = f"TimeoutExpired after {exc.timeout}s"
            time.sleep(2.0)
            continue
        if proc.returncode == 0 and (job_dir / "episode" / "episode.json").is_file():
            ep_meta = json.loads((job_dir / "episode" / "episode.json").read_text())
            verdict_path = job_dir / "episode" / "verdict.json"
            verdict = json.loads(verdict_path.read_text()) if verdict_path.is_file() else {}
            out = {
                **job,
                "run_fingerprint": run_fingerprint,
                "native_success": bool(ep_meta.get("native_success", False)),
                "genuine_success": bool(ep_meta.get("genuine_success", False)),
                "passed_vla": bool(verdict.get("passed_vla", False)),
                "fallen": bool(ep_meta.get("fallen", False)),
                "frames": int(ep_meta.get("frames", 0)),
                "failure_reasons": list(verdict.get("failure_reasons", [])),
                "sim_dir": str(ep_meta.get("sim_dir", "")),
                "wall_s": round(time.monotonic() - t0, 2),
            }
            res_path.write_text(json.dumps(out, indent=2) + "\n")
            return out
        last_err = (proc.stderr or proc.stdout)[-800:]
        time.sleep(2.0)

    out = {
        **job,
        "run_fingerprint": run_fingerprint,
        "native_success": False,
        "genuine_success": False,
        "passed_vla": False,
        "fallen": False,
        "frames": 0,
        "failure_reasons": ["timeout" if timed_out else "runner_error"],
        "error": last_err,
        "sim_dir": "",
        "wall_s": round(time.monotonic() - t0, 2),
    }
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--policy-url", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--bench-python", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replan-steps", type=int, default=4)
    p.add_argument("--temporal-ensemble-k", type=float, default=0.0)
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("--no-reanchor-xy", action="store_true")
    p.add_argument("--yaw0-episodes", default="80-89", help="Inclusive range e.g. 80-89")
    p.add_argument("--yaw30-episodes", default="90-99", help="Inclusive range e.g. 90-99")
    p.add_argument(
        "--allow-train-episodes",
        action="store_true",
        help="Explicitly allow evaluating on training episodes (< 80)",
    )
    args = p.parse_args()

    def _parse_range(spec: str) -> list[int]:
        if not spec:
            return []
        if "-" in spec:
            lo, hi = spec.split("-", 1)
            return list(range(int(lo), int(hi) + 1))
        return [int(x) for x in spec.split(",") if x.strip()]

    eps_y0 = _parse_range(args.yaw0_episodes)
    eps_y30 = _parse_range(args.yaw30_episodes)
    if not args.allow_train_episodes:
        bad = [ep for ep in (eps_y0 + eps_y30) if ep < 80]
        if bad:
            raise ValueError(f"Refusing to evaluate on training episodes {bad} (< 80); pass --allow-train-episodes to override")

    health = _fetch_policy_identity(args.policy_url)
    ckpt_digest = health.get("checkpoint_digest")
    if ckpt_digest:
        fp_payload = {
            "task": args.task,
            "checkpoint": health.get("checkpoint"),
            "checkpoint_digest": ckpt_digest,
            "model": health.get("model"),
            "replan_steps": args.replan_steps,
            "temporal_ensemble_k": args.temporal_ensemble_k,
            "max_seconds": args.max_seconds,
            "reanchor_xy": not args.no_reanchor_xy,
        }
        run_fingerprint: str | None = hashlib.sha256(
            json.dumps(fp_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
    else:
        # Disable cache reuse when immutable checkpoint identity cannot be verified
        run_fingerprint = None

    repo_root = Path(__file__).resolve().parents[1]
    bench_py = args.bench_python or str(repo_root / "data" / "locomanilab" / ".venv" / "bin" / "python")
    jobs = _build_eval_jobs(eps_y0, eps_y30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {}
        for i, job in enumerate(jobs):
            delay = (i * 2.5) if i < args.workers else 0.0
            f = pool.submit(
                _run_one,
                job,
                task=args.task,
                policy_url=args.policy_url,
                out_dir=args.out_dir,
                bench_python=bench_py,
                replan_steps=args.replan_steps,
                temporal_ensemble_k=args.temporal_ensemble_k,
                max_seconds=args.max_seconds,
                reanchor_xy=not args.no_reanchor_xy,
                start_delay_s=delay,
                run_fingerprint=run_fingerprint,
            )
            futs[f] = job["job_id"]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            print(
                f"[eval] {r['job_id']:14s} native={str(r['native_success']):5s} "
                f"vla={str(r['passed_vla']):5s} fallen={str(r['fallen']):5s} "
                f"frames={r['frames']:4d} wall={r['wall_s']:5.1f}s {r['failure_reasons']}",
                flush=True,
            )

    results.sort(key=lambda x: (x["bucket"], x["episode"]))

    def _agg(sub: list[dict]) -> dict:
        n = len(sub)
        return {
            "n": n,
            "native_success": sum(1 for r in sub if r["native_success"]),
            "native_rate": round(sum(1 for r in sub if r["native_success"]) / max(1, n), 4),
            "passed_vla": sum(1 for r in sub if r["passed_vla"]),
            "vla_rate": round(sum(1 for r in sub if r["passed_vla"]) / max(1, n), 4),
            "fallen": sum(1 for r in sub if r["fallen"]),
        }

    report = {
        "task": args.task,
        "policy_url": args.policy_url,
        "checkpoint": health.get("checkpoint"),
        "model": health.get("model"),
        "run_fingerprint": run_fingerprint,
        "replan_steps": args.replan_steps,
        "temporal_ensemble_k": args.temporal_ensemble_k,
        "reanchor_xy": not args.no_reanchor_xy,
        "overall": _agg(results),
        "yaw0": _agg([r for r in results if r["bucket"] == "yaw0"]),
        "yaw30": _agg([r for r in results if r["bucket"] == "yaw30"]),
        "results": results,
    }
    (args.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("overall", "yaw0", "yaw30")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
