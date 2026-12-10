"""Lightweight concurrent batch runner with fault isolation, --resume, denominator accounting, and dual-track export."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from wbc.data.fast_rua import export_fast_rua_dataset, validate_fast_rua_dataset
from wbc.data.lerobot import export_lerobot_dataset, validate_lerobot_dataset
from wbc.paths import PROJECT
from wbc.session import client


def _close_lingering_sessions(attempt_root: Path) -> None:
    """Ensure no simulator/session host survives a timed-out or killed worker."""
    sessions_dir = attempt_root / "sessions"
    if not sessions_dir.is_dir():
        return
    for ep_file in sessions_dir.glob("*/endpoint.json"):
        try:
            url = json.loads(ep_file.read_text()).get("session")
            if url:
                client.call(url, "close")
        except Exception:
            pass


def _next_attempt_dir(job_dir: Path) -> Path:
    existing = sorted(job_dir.glob("attempt_*"))
    idx = len(existing) + 1
    attempt_dir = (job_dir / f"attempt_{idx:02d}").resolve()
    attempt_dir.mkdir(parents=True, exist_ok=True)
    return attempt_dir


def _run_one_job(job: dict, batch_root: Path) -> dict:
    job_id = str(job["id"])
    job_dir = (batch_root / "jobs" / job_id).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    job_root = _next_attempt_dir(job_dir)
    actor = job.get("actor", "visual_cap")
    profile = job.get("profile", "g1_revo2_zedmini")
    seed = int(job.get("seed", 0))
    timeout_s = int(job.get("timeout_s", 420))

    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT / "src") + (f":{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")
    if job.get("benchmark_task"):
        env.setdefault("WBC_BENCHMARK_PYTHON", str(PROJECT / "data/locomanilab/.venv/bin/python"))

    if actor == "visual_cap":
        cmd = [
            sys.executable,
            "-m",
            "wbc.teachers.visual_cap",
            job.get("scene", "tabletop_pick"),
            "--profile",
            profile,
            "--seed",
            str(seed),
            "--root",
            str(job_root),
        ]
        if job.get("task_spec"):
            cmd += ["--task-spec", str(Path(job["task_spec"]).resolve())]
    else:
        cmd = [
            sys.executable,
            "-m",
            "wbc.coding.run",
            job["task"],
            "--profile",
            profile,
            "--seed",
            str(seed),
            "--root",
            str(job_root),
            "--provider",
            job["provider"],
            "--interface",
            job.get("interface", "mcp"),
            "--max-calls",
            str(job.get("max_calls", 45)),
            "--wall-seconds",
            str(job.get("wall_seconds", 300)),
        ]
        if job.get("effort"):
            cmd += ["--effort", job["effort"]]
        if job.get("service_tier"):
            cmd += ["--service-tier", job["service_tier"]]
        if job.get("model"):
            cmd += ["--model", job["model"]]
        if job.get("benchmark_task"):
            cmd += ["--benchmark-task", job["benchmark_task"]]
        if job.get("task_spec"):
            cmd += ["--task-spec", str(Path(job["task_spec"]).resolve())]

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=PROJECT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _stdout, stderr = proc.communicate(timeout=timeout_s)
        elapsed = round(time.monotonic() - t0, 2)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate(timeout=5)
        _close_lingering_sessions(job_root)
        return {
            "id": job_id,
            "attempt_dir": str(job_root),
            "status": "timeout",
            "elapsed_s": round(time.monotonic() - t0, 2),
            "passed_vla": False,
            "passed_rua_sft": False,
            "eligible_dpo_negative": False,
            "failure_reasons": ["batch:timeout"],
            "job": job,
        }

    # Locate the episode directory written by THIS attempt only (never stale earlier attempts)
    ep_root = job_root / "episodes"
    ep_dirs = sorted([d for d in ep_root.iterdir() if d.is_dir()]) if ep_root.is_dir() else []
    ep_dir = ep_dirs[-1] if ep_dirs else None
    verdict = {}
    ep_meta = {}
    sim_dir = None
    if ep_dir is not None:
        if (ep_dir / "episode.json").is_file():
            ep_meta = json.loads((ep_dir / "episode.json").read_text())
            sid = ep_meta.get("session_id")
            if sid:
                cand = job_root / "sessions" / sid / "runtime" / "sim"
                if cand.is_dir():
                    sim_dir = str(cand)
        if (ep_dir / "verdict.json").is_file():
            verdict = json.loads((ep_dir / "verdict.json").read_text())

    ok = proc.returncode == 0 and ep_dir is not None
    return {
        "id": job_id,
        "attempt_dir": str(job_root),
        "status": "ok" if ok else "error",
        "returncode": proc.returncode,
        "elapsed_s": elapsed,
        "episode_dir": str(ep_dir) if ep_dir else None,
        "sim_dir": sim_dir,
        "passed_vla": bool(ok and verdict.get("passed_vla", False)),
        "passed_rua_sft": bool(ok and verdict.get("passed_rua_sft", False)),
        "eligible_dpo_negative": bool(ok and verdict.get("eligible_dpo_negative", False)),
        "failure_reasons": verdict.get("failure_reasons", []) if ok else ["batch:worker_error"],
        "job": job,
        "stderr_tail": stderr[-400:] if proc.returncode != 0 else "",
    }


def run_batch(
    jobs: list[dict],
    batch_root: Path,
    *,
    workers: int = 2,
    resume: bool = True,
    export: bool = True,
) -> dict:
    """Execute ``jobs`` concurrently with fault isolation, optional ``--resume``, and dual-track export."""
    batch_root = Path(batch_root).resolve()
    batch_root.mkdir(parents=True, exist_ok=True)
    state_path = batch_root / "batch_state.json"
    completed: dict[str, dict] = {}
    if resume and state_path.is_file():
        completed = {r["id"]: r for r in json.loads(state_path.read_text()).get("results", []) if r.get("status") == "ok"}

    pending = [j for j in jobs if str(j["id"]) not in completed]
    results = dict(completed)

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = {ex.submit(_run_one_job, job, batch_root): str(job["id"]) for job in pending}
            for fut in as_completed(futs):
                res = fut.result()
                results[res["id"]] = res
                state_path.write_text(json.dumps({"results": list(results.values())}, indent=2) + "\n")

    ordered = [results[str(j["id"])] for j in jobs if str(j["id"]) in results]
    total = len(ordered)
    passed_vla = [r for r in ordered if r.get("passed_vla")]
    passed_rua = [r for r in ordered if r.get("passed_rua_sft")]
    reason_counts: dict[str, int] = {}
    for r in ordered:
        for reason in r.get("failure_reasons", []):
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    report: dict = {
        "total_attempted": total,
        "resumed_count": len(completed),
        "newly_run_count": len(pending),
        "passed_vla_count": len(passed_vla),
        "passed_rua_sft_count": len(passed_rua),
        "vla_pass_rate": round(len(passed_vla) / total, 3) if total else 0.0,
        "rua_sft_pass_rate": round(len(passed_rua) / total, 3) if total else 0.0,
        "failure_reason_counts": reason_counts,
        "results": ordered,
    }

    if export:
        lerobot_items = []
        rua_items = []
        for r in ordered:
            if r.get("status") != "ok":
                continue
            ep_dir = Path(r["episode_dir"]) if r.get("episode_dir") else None
            if ep_dir is None or not (ep_dir / "episode.json").is_file():
                continue
            ep_meta = json.loads((ep_dir / "episode.json").read_text())
            verdict = json.loads((ep_dir / "verdict.json").read_text()) if (ep_dir / "verdict.json").is_file() else None
            rua_items.append({"episode_dir": ep_dir, "verdict": verdict})
            if r.get("sim_dir") and r.get("passed_vla"):
                lerobot_items.append(
                    {
                        "sim_dir": Path(r["sim_dir"]),
                        "task": ep_meta.get("instruction") or ep_meta.get("task", ""),
                        "hand": ep_meta.get("hand"),
                        "camera": ep_meta.get("camera") or "zed_mini",
                        "profile": ep_meta.get("profile"),
                        "actor_type": ep_meta.get("actor_type"),
                        "source_episode": str(ep_dir),
                        "verdict": verdict,
                    }
                )
        if lerobot_items:
            export_lerobot_dataset(lerobot_items, batch_root / "exports" / "lerobot_v2")
            report["lerobot_validation"] = validate_lerobot_dataset(batch_root / "exports" / "lerobot_v2")
        if rua_items:
            export_fast_rua_dataset(rua_items, batch_root / "exports" / "fast_rua")
            report["fast_rua_validation"] = validate_fast_rua_dataset(batch_root / "exports" / "fast_rua")

    (batch_root / "batch_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path, help="JSON list of job dicts")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-export", action="store_true")
    args = p.parse_args()
    jobs = json.loads(args.manifest.read_text())
    report = run_batch(jobs, args.root, workers=args.workers, resume=not args.no_resume, export=not args.no_export)
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
