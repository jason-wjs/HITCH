"""Robot-Dev engine: automated Teacher synthesis/refinement loop & zero-LLM view-aware batch expansion.

CLI entrypoints:
- ``python -m wbc.dev.engine run-one --task TASK --teacher FILE --root DIR [--episode N] [--spawn-yaw-deg D]``
- ``python -m wbc.dev.engine synthesize --task TASK --out-teacher FILE --root DIR [--provider agy|codex]``
- ``python -m wbc.dev.engine expand --manifest FILE --out DIR [--workers 2] [--resume]``
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

from wbc.coding.antigravity import agy_args, find_agy
from wbc.coding.broker import RobotBroker
from wbc.core.jsonhttp import request as http_request
from wbc.dev.causal_dr import parse_strict_sweep_dir
from wbc.dev.oracle import SceneOracle
from wbc.dev.primitives import SemiPrivilegedEnv
from wbc.dev.storyboard import Storyboard, format_failure_diagnostic, storyboard_from_task_spec
from wbc.eval.spec import TaskSpec, from_scene_spec
from wbc.eval.verifier import verify
from wbc.paths import PROJECT
from wbc.robot.profiles import apply_profile_env, get_profile
from wbc.session import client


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


_DR_PASSTHROUGH_KEYS = ("dr_bin", "mirror_abs_band", "mirror_group", "arc_side", "dr_bucket")
CAUSAL_AUDIT_VERSION = 3


def _job_fingerprint(job: dict) -> str:
    teacher_path = Path(job["teacher"]).resolve()
    teacher_sha = hashlib.sha256(teacher_path.read_bytes()).hexdigest() if teacher_path.is_file() else "missing"
    job_sweep_dir = parse_strict_sweep_dir(job.get("sweep_dir"), label="job.sweep_dir")
    canonical = {
        "causal_audit_version": CAUSAL_AUDIT_VERSION,
        "task": str(job["task"]),
        "teacher": str(teacher_path),
        "teacher_sha256": teacher_sha,
        "profile": str(job.get("profile", "g1_revo2_zedmini")),
        "seed": int(job.get("seed", 0)),
        "episode": int(job.get("episode", 0)),
        "spawn_dx": float(job.get("spawn_dx", 0.0)),
        "spawn_dy": float(job.get("spawn_dy", 0.0)),
        "spawn_yaw_deg": float(job.get("spawn_yaw_deg", 0.0)),
        "dr_mode": job.get("dr_mode"),
        "sweep_dir": job_sweep_dir,
        "ignore_step_budget": bool(job.get("ignore_step_budget", False)),
        "max_calls": int(job.get("max_calls", 45)),
        "wall_seconds": float(job.get("wall_seconds", 160)),
        "run_robustness": bool(job.get("run_robustness", False)),
        "is_recovery": bool(job.get("is_recovery", False)),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def _ensure_benchmark_python(env: dict[str, str]) -> dict[str, str]:
    out = dict(env)
    if not out.get("WBC_BENCHMARK_PYTHON"):
        cand = PROJECT / "data" / "locomanilab" / ".venv" / "bin" / "python"
        if cand.is_file():
            out["WBC_BENCHMARK_PYTHON"] = str(cand)
    needed = [
        str((PROJECT / "src").resolve()),
        str((PROJECT / "third_party" / "motion_tracking" / "sim2real" / "src").resolve()),
    ]
    cur_pp = out.get("PYTHONPATH", "")
    parts = [p for p in cur_pp.split(os.pathsep) if p]
    for d in reversed(needed):
        if d not in parts:
            parts.insert(0, d)
    out["PYTHONPATH"] = os.pathsep.join(parts)
    # Keep ONNX/OpenBLAS single-threaded per worker so concurrent simulator rollouts have zero thread contention
    out.setdefault("OMP_NUM_THREADS", "1")
    out.setdefault("OPENBLAS_NUM_THREADS", "1")
    out.setdefault("MKL_NUM_THREADS", "1")
    return out


def load_teacher_fn(script_path: Path) -> Callable[[SemiPrivilegedEnv, TaskSpec], dict | None]:
    """Load ``run_teacher(env, spec)`` from a Python teacher script."""
    script_path = Path(script_path).resolve()
    spec = importlib.util.spec_from_file_location(f"wbc_teacher_{script_path.stem}", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load teacher module from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn = getattr(mod, "run_teacher", None)
    if not callable(fn):
        raise AttributeError(f"{script_path} must define callable run_teacher(env, spec)")
    return fn


def run_teacher_episode(
    task_id: str,
    teacher_path: Path,
    root: Path,
    *,
    profile_name: str = "g1_revo2_zedmini",
    seed: int = 0,
    episode_idx: int = 0,
    spawn_dx: float = 0.0,
    spawn_dy: float = 0.0,
    spawn_yaw_deg: float = 0.0,
    dr_mode: str | None = None,
    sweep_dir: int | None = None,
    ignore_step_budget: bool = False,
    job_meta: dict | None = None,
    max_calls: int = 45,
    wall_seconds: float = 180.0,
    run_robustness: bool = False,
    is_recovery: bool = False,
) -> dict:
    """Execute one semi-privileged Teacher episode on a live LocoManiLab simulator and verify it."""
    profile = get_profile(profile_name)
    os.environ.update(_ensure_benchmark_python(apply_profile_env(os.environ, profile)))

    root = Path(root).resolve()
    record_dir = root / "episodes" / datetime.now().strftime("teacher-%Y%m%d-%H%M%S-%f")
    workspace = record_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)

    q: dict[str, str] = {
        "task": task_id,
        "seed": str(seed),
        "episode": str(episode_idx),
        "camera": profile.camera,
        "paused": "1",
    }
    if spawn_dx != 0.0:
        q["spawn_dx"] = str(round(float(spawn_dx), 4))
    if spawn_dy != 0.0:
        q["spawn_dy"] = str(round(float(spawn_dy), 4))
    if spawn_yaw_deg != 0.0:
        q["spawn_yaw_deg"] = str(round(float(spawn_yaw_deg), 2))
    if ignore_step_budget:
        q["ignore_step_budget"] = "1"
    req_sweep_dir = parse_strict_sweep_dir(sweep_dir, label=f"job.sweep_dir({task_id})")
    target = "sim://locomanilab?" + urlencode(q)

    record: dict = {
        "task": task_id,
        "benchmark_task": task_id,
        "seed": seed,
        "episode_idx": episode_idx,
        "spawn_dx": float(spawn_dx),
        "spawn_dy": float(spawn_dy),
        "spawn_yaw_deg": float(spawn_yaw_deg),
        "dr_mode": dr_mode,
        "sweep_dir": req_sweep_dir,
        "ignore_step_budget": bool(ignore_step_budget),
        "is_recovery": bool(is_recovery or abs(spawn_yaw_deg) >= 30.0),
        "teacher_script": str(Path(teacher_path).resolve()),
        "profile": profile.name,
        "hand": profile.hand,
        "camera": profile.camera,
        "execution_mode": "robot_dev_teacher",
        "actor_type": "robot_dev_teacher",
        "turn_actor": "semi_privileged_teacher",
        "tool_surface": "privileged_teacher",
        "perception_mode": "privileged_teacher",
        "started": time.time(),
        "target": target,
    }
    if isinstance(job_meta, dict):
        for k in _DR_PASSTHROUGH_KEYS:
            if k in job_meta and job_meta[k] is not None:
                record[k] = job_meta[k]

    session = None
    sim_dir: Path | None = None
    broker: RobotBroker | None = None
    session_file = root / "active_session.json"
    started_mono = time.monotonic()

    def _on_sigterm(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM received")

    prev_sigterm = None
    if os.getpid():
        with suppress(ValueError, OSError):
            prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        teacher_fn = load_teacher_fn(teacher_path)
        connected = client.connect(target, root=root)
        session = connected["session"]
        record["session_id"] = connected["session_id"]
        _atomic_write_text(session_file, json.dumps({"session": session, "session_id": connected["session_id"]}) + "\n")
        sim_dir = root / "sessions" / connected["session_id"] / "runtime" / "sim"
        scene_spec = json.loads((sim_dir / "scene_spec.json").read_text()) if (sim_dir / "scene_spec.json").is_file() else {}
        task_spec = from_scene_spec(scene_spec)
        record["instruction"] = task_spec.instruction
        if (sim_dir / "native_manifest.json").is_file():
            record["benchmark"] = json.loads((sim_dir / "native_manifest.json").read_text())

        dr_pol = dict(task_spec.dr_policy or {})
        policy_sweep_dir = parse_strict_sweep_dir(
            dr_pol.get("sweep_dir", 1), allow_none=False, label=f"dr_policy.sweep_dir({task_id})"
        )
        assert policy_sweep_dir is not None
        req_sweep_dir = parse_strict_sweep_dir(sweep_dir, label=f"job.sweep_dir({task_id})")
        if req_sweep_dir is not None and req_sweep_dir != policy_sweep_dir:
            raise ValueError(
                f"job sweep_dir={req_sweep_dir} conflicts with task policy sweep_dir={policy_sweep_dir} for {task_id}"
            )
        eff_sweep_dir = policy_sweep_dir
        eff_landmark = str(dr_pol.get("approach_landmark", "target"))
        eff_allow_sweep = False if dr_mode == "in_fov" else bool(dr_pol.get("allow_out_of_fov_sweep", True))
        record["sweep_dir"] = eff_sweep_dir

        oracle = SceneOracle(sim_dir, hand_name=profile.hand, camera_profile=profile.camera)
        broker = RobotBroker(
            session,
            workspace,
            record_dir,
            max_calls=max_calls,
            public_workspace=str(workspace),
            frame_reader=oracle.current_stamp,
        )
        broker.deadline = started_mono + wall_seconds
        env = SemiPrivilegedEnv(
            broker,
            oracle,
            sweep_dir=eff_sweep_dir,
            approach_landmark=eff_landmark,
            allow_out_of_fov_sweep=eff_allow_sweep,
        )

        out = teacher_fn(env, task_spec)
        record["teacher_output"] = out if isinstance(out, dict) else {"result": str(out)}
        record["stage_trace"] = env.stage_trace
        if broker.finished is None:
            bench_now = oracle.check_benchmark_terminal() or {}
            env.finish(bool(bench_now.get("success", False)), f"teacher completed ({task_id})")
        record["stop"] = "teacher_done"
    except (Exception, KeyboardInterrupt) as exc:
        record["stop"] = "teacher_error"
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if prev_sigterm is not None:
            with suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, prev_sigterm)
        closed_ok = False
        if session:
            try:
                client.call(session, "close")
                closed_ok = True
            except Exception as exc:
                record["close_error"] = repr(exc)
        if closed_ok or not session:
            with suppress(OSError):
                session_file.unlink()
        if broker is not None:
            record["robot_calls"] = broker.calls
            record["self_report"] = broker.finished
        if sim_dir is not None and (sim_dir / "benchmark_result.json").is_file():
            record["check"] = json.loads((sim_dir / "benchmark_result.json").read_text())
        record["ended"] = time.time()
        record["wall_s"] = round(time.monotonic() - started_mono, 2)
        (record_dir / "episode.json").write_text(json.dumps(record, indent=2) + "\n")

        if sim_dir is not None and (sim_dir / "scene.xml").is_file():
            try:
                verdict = verify(
                    sim_dir,
                    episode_dir=record_dir,
                    hand_name=profile.hand,
                    camera_profile=profile.camera,
                    run_robustness=run_robustness,
                )
                (record_dir / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
                record["verdict_summary"] = {
                    "passed_vla": verdict["passed_vla"],
                    "passed_vla_pre_causal": verdict.get("passed_vla_pre_causal", verdict["passed_vla"]),
                    "passed_rua_sft": verdict["passed_rua_sft"],
                    "v1_passed": verdict["v1_goal"]["passed"],
                    "v2_passed": verdict["v2_process"]["passed"],
                    "v3_passed": verdict["v3_safety"]["passed"],
                    "v_vis_passed": verdict["v_vis"]["passed"],
                    "v_pace_passed": verdict["v_pace"]["passed"],
                    "v_semantic_passed": verdict["v_semantic"]["passed"],
                    "v_causal_passed": verdict["v_causal_prefix"]["passed"],
                    "started_out_of_fov": verdict["v_causal_prefix"].get("started_out_of_fov"),
                    "pre_lockon_ratio": verdict["v_causal_prefix"].get("pre_lockon_ratio"),
                    "observed_turn_dir": verdict["v_causal_prefix"].get("observed_turn_dir"),
                    "first_turn_deg": verdict["v_causal_prefix"].get("first_turn_deg"),
                    "request_alignment": verdict["v_causal_prefix"].get("request_alignment"),
                    "initial_bearing_deg": verdict["v_semantic"].get("initial_bearing_deg"),
                    "initial_landmark_visible": verdict["v_semantic"].get("initial_landmark_visible"),
                    "exceeded_step_budget": bool((record.get("check") or {}).get("exceeded_step_budget", False)),
                    "v5_pass_rate": verdict["v5_robustness"].get("robust_pass_rate"),
                    "failure_reasons": verdict["failure_reasons"],
                }
            except Exception as exc:
                record["verdict_error"] = repr(exc)
            (record_dir / "episode.json").write_text(json.dumps(record, indent=2) + "\n")

    record["episode_dir"] = str(record_dir)
    record["sim_dir"] = str(sim_dir) if sim_dir is not None else None
    return record


# ------------------------------------------------------------------ Automated Robot-Dev Synthesis Loop
PRIMITIVES_API_DOC = """Available SemiPrivilegedEnv API (`env`) and SceneOracle (`env.oracle`):
- `env.oracle.list_roles()` -> `{"objects": [...], "articulated": joint_name|None}`
- `env.oracle.query_object_geometry(role)` -> `center_obs, half_extents, dist_xy_m, bearing_deg, z_min, z_max`
- `env.oracle.query_articulated(role_or_joint=None)` -> `joint, type, qpos, range, open_fraction, handle_obs, dist_xy_m, bearing_deg`
- `env.oracle.query_visibility(role)` -> `visible (bool), visible_px, unoccluded_ratio, depth_m, yaw_err_deg`
- `env.oracle.query_contact(role, side=None)` -> min contact distance (m)
- `env.is_terminal()` -> True once native LocoManiLab marks task complete or budget reached
- `env.approach_and_look(role, stand_dist=0.40, lateral_offset=0.0, max_steps=8, height=None, torso_pitch_deg=None, keep_hand_side=None, is_articulated=False)`
- `env.grasp_aligned(role, hand="auto"|"left"|"right", preset="power"|"pinch"|"lateral", pre_offset_xy=0.025, pre_offset_z=0.095, grasp_x_offset=-0.005, grasp_z_offset=0.0, palm="angled"|"inward"|"down", stand_dist=0.40)`
  (Default `palm="angled"` automatically uses a steep counter-clearing top-down scoop for compact items like apples and a side-wrap for taller cylinders/boxes!)
- `env.lift_and_hold(hand, delta_z=0.34, hold_s=1.2, stand_height=0.75, retract_x=0.06)`
- `env.place_on_or_in(hand, dest_role, clearance_z=0.14, drop_z_offset=0.05, stand_dist=0.46, release_preset="open")`
  (Automatically turns/walks to observe `dest_role` first to satisfy pre-place `V_vis`, lowers, releases, and retreats!)
- `env.articulate_joint(role_or_joint=None, target_fraction=0.95, hand="auto"|"left"|"right", pull_steps=3, stand_dist=0.46)`
  (For opening slide drawers use `target_fraction=0.95` to clear 0.80 thresholds with margin; for closing slide drawers use `target_fraction=0.0` and `stand_dist=0.30` — the primitive automatically hooks for pulls and uses a single fast flat-palm push for closes.)
- `env.bimanual_carry(role, dest_xy_world=None, lift_delta_z=0.22, hold_s=1.2, stand_dist=0.54)`
- `env.turn_in_place(yaw_deg, keep_hand_side=None)` / `env.home_hands(open_fingers=False)` / `env.execute(request, stage_id=...)` / `env.finish(success, summary)`
  (ALWAYS pass `keep_hand_side=hand` to `turn_in_place` and `approach_and_look` whenever holding an object so the hand moves with the torso!)
- `retime_waypoints(start_xyz, waypoints, ref_speed_m_s=0.22)` from `wbc.dev.primitives`

Hard rules for `run_teacher(env, spec)`:
1. NEVER mutate MuJoCo qpos/qvel or teleport/weld objects; ONLY act through `env` primitives or `env.execute(...)`.
2. ALWAYS call `env.approach_and_look(...)` before grasping, articulating, or placing so the fixed head ZED Mini satisfies staged continuous `V_vis`.
   - IMPORTANT: Before grasping an object, call `env.approach_and_look(role, stand_dist=0.40)` with default `height=None, torso_pitch_deg=None, keep_hand_side=None`. Do NOT crouch or pass `keep_hand_side` before you actually hold an object!
   - `grasp_aligned(role, hand="right", preset="power", palm="angled", stand_dist=0.38)` is pre-calibrated (default `grasp_x_offset=-0.015, grasp_z_offset=0.0`); start with those defaults before tuning offsets.
3. Keep scripts SHORT and direct (avoid redundant walks or extra pauses) so `steps < max_steps`, `V_pace` (`active_dead_time_ratio <= 0.15`), and `V3` (`max_gyro_deg_s <= 150`) pass cleanly.
4. Check `env.is_terminal()` between stages and stop immediately once achieved.
5. Return a small dict summarizing key oracle outputs (e.g. `contact_dist_m`, `open_fraction`) for diagnostics.
6. For multi-object tasks, check `env.oracle.list_roles()` / `scene_targets` role names carefully and call `env.home_hands(open_fingers=True)` between objects if needed.
"""


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    for blk in blocks:
        if "def run_teacher" in blk:
            return blk.strip() + "\n"
    if "def run_teacher" in text:
        return text.strip() + "\n"
    raise ValueError("LLM response did not contain a valid `def run_teacher(env, spec):` implementation")


def _probe_task_targets(task_id: str, profile_name: str = "g1_revo2_zedmini") -> tuple[TaskSpec, dict]:
    """Quick 1-shot native reset to collect TaskSpec + private scene_targets.json for Robot-Dev authoring."""
    env = _ensure_benchmark_python(apply_profile_env(os.environ, get_profile(profile_name)))
    py = env["WBC_BENCHMARK_PYTHON"]
    with tempfile.TemporaryDirectory(prefix="hitch-probe-") as td:
        code = (
            "import json, pathlib, sys; "
            f"sys.path.insert(0, {str((PROJECT / 'src').resolve())!r}); "
            "from wbc_link_server.benchmarks.native import NativeTask; "
            f"nt = NativeTask({task_id!r}, pathlib.Path({td!r}), seed=0, episode=0); "
            "nt.close()"
        )
        subprocess.run([py, "-c", code], env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        scene_spec = json.loads((Path(td) / "scene_spec.json").read_text())
        targets = json.loads((Path(td) / "scene_targets.json").read_text())
    return from_scene_spec(scene_spec), targets


def _call_flagship_coder(prompt: str, *, provider: str = "antigravity", model: str = "gemini-4-neon", effort: str = "high") -> str:
    """Invoke a flagship Coding Agent (Neon High or Astra High) offline to synthesize/refine a Teacher script."""
    with tempfile.TemporaryDirectory(prefix="hitch-dev-coder-") as td:
        ws = Path(td)
        if provider == "antigravity":
            agent = find_agy()
            if not agent:
                raise RuntimeError("agy CLI not found in PATH")
            cmd = [str(agent), *agy_args(prompt, model, effort)]
            proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=240)
            texts = []
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                kind = ev.get("event") or ev.get("type")
                if kind == "result" and ev.get("result"):
                    res_val = ev["result"]
                    texts.append(res_val.get("text", "") if isinstance(res_val, dict) else str(res_val))
                elif kind == "assistant" and isinstance(ev.get("message"), dict):
                    for part in ev["message"].get("content") or []:
                        if isinstance(part, dict) and part.get("type") == "text":
                            texts.append(str(part.get("text", "")))
            combined = "\n".join(texts) or proc.stdout
            return _extract_python_code(combined)
        else:
            codex = shutil.which("codex")
            if not codex:
                raise RuntimeError("codex CLI not found in PATH")
            final_txt = ws / "final.txt"
            cmd = [
                str(codex),
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "--json",
                "-s",
                "read-only",
                "-m",
                model,
                "-C",
                str(ws),
                "-o",
                str(final_txt),
                "-c",
                f"model_reasoning_effort={json.dumps(effort)}",
                "-c",
                'approval_policy="never"',
                "-c",
                'web_search="disabled"',
                "--",
                prompt,
            ]
            proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=240)
            if final_txt.is_file() and final_txt.read_text().strip():
                return _extract_python_code(final_txt.read_text())
            texts = []
            for line in proc.stdout.splitlines():
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("type") == "item.completed":
                    item = ev.get("item") or {}
                    if item.get("type") == "agent_message" and item.get("text"):
                        texts.append(str(item["text"]))
            combined = "\n".join(texts) or proc.stdout
            if proc.returncode and not combined.strip():
                raise RuntimeError(f"codex exec failed (rc={proc.returncode}): {proc.stderr[-400:]}")
            return _extract_python_code(combined)


def synthesize_teacher(
    task_id: str,
    out_teacher: Path,
    root: Path,
    *,
    profile_name: str = "g1_revo2_zedmini",
    storyboard: Storyboard | None = None,
    provider: str = "antigravity",
    model: str = "gemini-4-neon",
    effort: str = "high",
    max_iters: int = 5,
    verify_episodes: tuple[int, ...] = (0, 1, 2),
) -> dict:
    """Cléo/SimScale-style offline Robot-Dev loop: draft -> test -> diagnose verdict -> refine -> freeze."""
    if not verify_episodes:
        raise ValueError("verify_episodes must be non-empty")
    out_teacher = Path(out_teacher).resolve()
    out_teacher.parent.mkdir(parents=True, exist_ok=True)
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    spec, targets = _probe_task_targets(task_id, profile_name=profile_name)
    sb = storyboard or storyboard_from_task_spec(spec, targets)
    (root / "storyboard.json").write_text(json.dumps(sb.to_json(), indent=2) + "\n")

    history: list[dict] = []
    prev_code = out_teacher.read_text() if out_teacher.is_file() else ""
    best_code = prev_code
    best_passed_count = -1
    last_diag = ""
    converged = False

    for it in range(1, max_iters + 1):
        prompt_parts = [
            f"Write a clean, concise Python Teacher script (<=120 lines) defining `def run_teacher(env, spec):` for LocoManiLab task `{task_id}` on Unitree G1 + BrainCo Revo2 + fixed head ZED Mini.",
            f"Instruction: {spec.instruction}",
            f"Scene targets metadata:\n{json.dumps(targets, indent=2)}",
            f"Storyboard:\n{json.dumps(sb.to_json(), indent=2)}",
            PRIMITIVES_API_DOC,
            "Return ONLY one ```python ... ``` code block containing the complete module.",
        ]
        if prev_code:
            prompt_parts.append(f"Previous script (iteration {it - 1}):\n```python\n{prev_code}\n```")
        if best_code and best_passed_count > 0 and best_code != prev_code:
            prompt_parts.append(
                f"Best script so far (passed {best_passed_count}/{len(verify_episodes)} verify episodes — preserve what works and make a DIFFERENT targeted fix for the failing episode!):\n```python\n{best_code}\n```"
            )
        if last_diag:
            prompt_parts.append(f"Previous evaluation failure diagnostic (fix ALL listed failure_reasons):\n{last_diag}")

        code = _call_flagship_coder("\n\n".join(prompt_parts), provider=provider, model=model, effort=effort)
        cand_path = root / f"iter_{it:02d}" / "candidate_teacher.py"
        _atomic_write_text(cand_path, code)
        prev_code = code

        iter_runs = []
        all_ok = True
        passed_count = 0
        diags = []
        for ep_idx in verify_episodes:
            res = run_teacher_episode(
                task_id,
                cand_path,
                root / f"iter_{it:02d}" / f"ep_{ep_idx:02d}",
                profile_name=profile_name,
                episode_idx=ep_idx,
            )
            vs = res.get("verdict_summary") or {}
            ok = bool(res.get("error") is None and vs.get("passed_vla"))
            if ok:
                passed_count += 1
            iter_runs.append(
                {
                    "episode_idx": ep_idx,
                    "passed_vla": ok,
                    "wall_s": res.get("wall_s"),
                    "failure_reasons": vs.get("failure_reasons", []),
                    "error": res.get("error"),
                    "episode_dir": res.get("episode_dir"),
                }
            )
            if not ok:
                all_ok = False
                v_path = Path(res["episode_dir"]) / "verdict.json"
                if v_path.is_file():
                    diags.append(format_failure_diagnostic(Path(res["episode_dir"]), json.loads(v_path.read_text())))
                else:
                    diags.append(f"episode_idx={ep_idx} crashed: {res.get('error')}")
                break  # fail-fast on first failing seed to save compute
        if passed_count >= best_passed_count:
            best_passed_count = passed_count
            best_code = code
        history.append({"iteration": it, "all_passed": all_ok, "passed_count": passed_count, "runs": iter_runs})
        last_diag = "\n---\n".join(diags)
        if all_ok:
            converged = True
            _atomic_write_text(out_teacher, code)
            break
    if not converged and best_code and best_passed_count > 0:
        _atomic_write_text(root / "best_unconverged_candidate.py", best_code)

    report = {
        "task_id": task_id,
        "teacher_script": str(out_teacher),
        "provider": provider,
        "model": model,
        "converged": converged,
        "iterations_used": len(history),
        "max_iters": max_iters,
        "verify_episodes": list(verify_episodes),
        "history": history,
    }
    (root / "synthesis_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


# ------------------------------------------------------------------ Zero-LLM View-Aware Concurrent Expander
def _close_active_session(job_dir: Path, *, unlink_on_error: bool = False) -> None:
    session_file = job_dir / "active_session.json"
    if not session_file.is_file():
        return
    closed = False
    try:
        info = json.loads(session_file.read_text())
        sess = info.get("session")
        if sess:
            http_request(sess.rstrip("/") + "/call", {"op": "close", "args": {}}, timeout=5.0)
            closed = True
    except Exception:
        pass
    if closed or unlink_on_error:
        with suppress(OSError):
            session_file.unlink()


def _run_expansion_job(job: dict, out_dir: Path, timeout_s: float) -> dict:
    job_id = str(job["id"])
    job_dir = out_dir / "jobs" / job_id
    result_path = job_dir / "result.json"
    job_sweep_dir = parse_strict_sweep_dir(job.get("sweep_dir"), label="job.sweep_dir")
    fp = _job_fingerprint(job)
    dr_passthrough = {k: job[k] for k in _DR_PASSTHROUGH_KEYS if k in job and job[k] is not None}
    if job.get("_resume") and result_path.is_file():
        try:
            existing = json.loads(result_path.read_text())
        except Exception:
            existing = {}
        if existing.get("status") == "ok" and existing.get("fingerprint") == fp:
            changed = False
            for k in _DR_PASSTHROUGH_KEYS:
                if k in dr_passthrough:
                    if existing.get(k) != dr_passthrough[k]:
                        existing[k] = dr_passthrough[k]
                        changed = True
                elif k in existing:
                    del existing[k]
                    changed = True
            if changed:
                _atomic_write_text(result_path, json.dumps(existing, indent=2) + "\n")
            existing["resumed"] = True
            return existing

    job_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "wbc.dev.engine",
        "run-one",
        "--task",
        str(job["task"]),
        "--teacher",
        str(job["teacher"]),
        "--root",
        str(job_dir),
        "--profile",
        str(job.get("profile", "g1_revo2_zedmini")),
        "--seed",
        str(job.get("seed", 0)),
        "--episode",
        str(job.get("episode", 0)),
        "--spawn-dx",
        str(job.get("spawn_dx", 0.0)),
        "--spawn-dy",
        str(job.get("spawn_dy", 0.0)),
        "--spawn-yaw-deg",
        str(job.get("spawn_yaw_deg", 0.0)),
        "--max-calls",
        str(job.get("max_calls", 45)),
        "--wall-seconds",
        str(job.get("wall_seconds", 160)),
    ]
    if job.get("dr_mode") is not None:
        cmd += ["--dr-mode", str(job["dr_mode"])]
    if job_sweep_dir is not None:
        cmd += ["--sweep-dir", str(job_sweep_dir)]
    if job.get("ignore_step_budget"):
        cmd.append("--ignore-step-budget")
    if dr_passthrough:
        cmd += ["--job-meta-json", json.dumps(dr_passthrough)]
    if job.get("run_robustness"):
        cmd.append("--run-robustness")
    if job.get("is_recovery"):
        cmd.append("--is-recovery")

    env = _ensure_benchmark_python(apply_profile_env(os.environ, get_profile(job.get("profile", "g1_revo2_zedmini"))))
    if job.get("_start_delay_s"):
        time.sleep(float(job["_start_delay_s"]))

    res: dict = {}
    for attempt in range(2):
        started = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
            _close_active_session(job_dir, unlink_on_error=True)
            res = {
                "id": job_id,
                "fingerprint": fp,
                "task": job["task"],
                "episode": job.get("episode", 0),
                "spawn_dx": float(job.get("spawn_dx", 0.0)),
                "spawn_dy": float(job.get("spawn_dy", 0.0)),
                "spawn_yaw_deg": float(job.get("spawn_yaw_deg", 0.0)),
                "dr_mode": job.get("dr_mode"),
                "sweep_dir": job_sweep_dir,
                "causal_audit_version": CAUSAL_AUDIT_VERSION,
                "ignore_step_budget": bool(job.get("ignore_step_budget", False)),
                **dr_passthrough,
                "status": "timeout",
                "passed_vla": False,
                "wall_s": round(time.monotonic() - started, 2),
                "failure_reasons": ["infra:timeout"],
            }
            _atomic_write_text(result_path, json.dumps(res, indent=2) + "\n")
            return res

        parsed = None
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    parsed = json.loads(line)
                    break
                except Exception:
                    pass

        if parsed is None:
            res = {
                "id": job_id,
                "fingerprint": fp,
                "task": job["task"],
                "episode": job.get("episode", 0),
                "spawn_dx": float(job.get("spawn_dx", 0.0)),
                "spawn_dy": float(job.get("spawn_dy", 0.0)),
                "spawn_yaw_deg": float(job.get("spawn_yaw_deg", 0.0)),
                "dr_mode": job.get("dr_mode"),
                "sweep_dir": job_sweep_dir,
                "causal_audit_version": CAUSAL_AUDIT_VERSION,
                "ignore_step_budget": bool(job.get("ignore_step_budget", False)),
                **dr_passthrough,
                "status": f"error_rc_{rc}",
                "passed_vla": False,
                "wall_s": round(time.monotonic() - started, 2),
                "stderr_tail": stderr[-600:],
                "failure_reasons": [f"infra:rc_{rc}"],
            }
            break

        err_txt = parsed.get("error")
        vs = parsed.get("verdict_summary")
        # Retry once on transient LocoManiLab XML temp-file startup race
        if attempt == 0 and err_txt and "simulator exited" in str(err_txt):
            time.sleep(2.5)
            continue

        if err_txt or not isinstance(vs, dict):
            res = {
                "id": job_id,
                "fingerprint": fp,
                "causal_audit_version": CAUSAL_AUDIT_VERSION,
                "task": job["task"],
                "episode": job.get("episode", 0),
                "spawn_dx": float(job.get("spawn_dx", 0.0)),
                "spawn_dy": float(job.get("spawn_dy", 0.0)),
                "spawn_yaw_deg": float(job.get("spawn_yaw_deg", 0.0)),
                "dr_mode": parsed.get("dr_mode", job.get("dr_mode")),
                "sweep_dir": parsed.get("sweep_dir", job_sweep_dir),
                "ignore_step_budget": bool(job.get("ignore_step_budget", False)),
                **dr_passthrough,
                "is_recovery": bool(parsed.get("is_recovery", False)),
                "status": "infra_error",
                "passed_vla": False,
                "wall_s": parsed.get("wall_s", round(time.monotonic() - started, 2)),
                "episode_dir": parsed.get("episode_dir"),
                "sim_dir": parsed.get("sim_dir"),
                "error": err_txt or parsed.get("verdict_error") or "missing_verdict",
                "failure_reasons": ["infra:startup_or_verdict_error"],
            }
        else:
            res = {
                "id": job_id,
                "fingerprint": fp,
                "causal_audit_version": CAUSAL_AUDIT_VERSION,
                "task": job["task"],
                "episode": job.get("episode", 0),
                "spawn_dx": float(job.get("spawn_dx", 0.0)),
                "spawn_dy": float(job.get("spawn_dy", 0.0)),
                "spawn_yaw_deg": float(job.get("spawn_yaw_deg", 0.0)),
                "dr_mode": parsed.get("dr_mode", job.get("dr_mode")),
                "sweep_dir": parsed.get("sweep_dir", job_sweep_dir),
                "ignore_step_budget": bool(job.get("ignore_step_budget", False)),
                **dr_passthrough,
                "is_recovery": bool(parsed.get("is_recovery", False)),
                "status": "ok",
                "passed_vla": bool(vs.get("passed_vla")),
                "passed_vla_pre_causal": bool(vs.get("passed_vla_pre_causal", vs.get("passed_vla"))),
                "passed_rua_sft": bool(vs.get("passed_rua_sft")),
                "v1_passed": bool(vs.get("v1_passed")),
                "v2_passed": bool(vs.get("v2_passed")),
                "v3_passed": bool(vs.get("v3_passed")),
                "v_vis_passed": bool(vs.get("v_vis_passed")),
                "v_pace_passed": bool(vs.get("v_pace_passed")),
                "v_semantic_passed": vs.get("v_semantic_passed"),
                "v_causal_passed": vs.get("v_causal_passed"),
                "started_out_of_fov": vs.get("started_out_of_fov"),
                "pre_lockon_ratio": vs.get("pre_lockon_ratio"),
                "observed_turn_dir": vs.get("observed_turn_dir"),
                "first_turn_deg": vs.get("first_turn_deg"),
                "request_alignment": vs.get("request_alignment"),
                "initial_bearing_deg": vs.get("initial_bearing_deg"),
                "initial_landmark_visible": vs.get("initial_landmark_visible"),
                "exceeded_step_budget": bool(vs.get("exceeded_step_budget", False)),
                "v5_pass_rate": vs.get("v5_pass_rate"),
                "failure_reasons": vs.get("failure_reasons", []),
                "wall_s": parsed.get("wall_s", round(time.monotonic() - started, 2)),
                "episode_dir": parsed.get("episode_dir"),
                "sim_dir": parsed.get("sim_dir"),
                "error": None,
            }
        break
    _atomic_write_text(result_path, json.dumps(res, indent=2) + "\n")
    return res


def expand_teacher_batch(
    jobs: list[dict],
    out_dir: Path,
    *,
    workers: int = 2,
    resume: bool = False,
    timeout_s: float = 210.0,
) -> dict:
    """Run zero-LLM view-aware concurrent expansion across jobs and aggregate full-denominator metrics."""
    ids = [str(j["id"]) for j in jobs]
    dups = sorted({jid for jid in ids if ids.count(jid) > 1})
    if dups:
        raise ValueError(f"duplicate expansion job ids: {dups}")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    w = max(1, int(workers))
    tagged = [
        {**j, "_resume": resume, "_start_delay_s": (idx * 2.0 if idx < w else 0.0)}
        for idx, j in enumerate(jobs)
    ]

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=w) as pool:
        futs = [pool.submit(_run_expansion_job, j, out_dir, timeout_s) for j in tagged]
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: str(r.get("id")))

    total = len(results)
    passed = [r for r in results if r.get("passed_vla")]
    v5_vals = [float(r["v5_pass_rate"]) for r in results if r.get("v5_pass_rate") is not None]
    fail_hist = Counter(code for r in results if not r.get("passed_vla") for code in (r.get("failure_reasons") or ["unknown"]))

    by_task: dict[str, dict] = {}
    for r in results:
        t = str(r["task"])
        bucket = by_task.setdefault(t, {"attempted": 0, "passed_vla": 0, "v1_passed": 0, "v_vis_passed": 0, "v_pace_passed": 0, "wall_s_passed": []})
        bucket["attempted"] += 1
        if r.get("passed_vla"):
            bucket["passed_vla"] += 1
            bucket["wall_s_passed"].append(float(r.get("wall_s", 0.0)))
        if r.get("v1_passed"):
            bucket["v1_passed"] += 1
        if r.get("v_vis_passed"):
            bucket["v_vis_passed"] += 1
        if r.get("v_pace_passed"):
            bucket["v_pace_passed"] += 1
    for _t, b in by_task.items():
        ws = b.pop("wall_s_passed")
        b["yield_rate"] = round(b["passed_vla"] / max(1, b["attempted"]), 3)
        b["avg_wall_s_passed"] = round(sum(ws) / len(ws), 2) if ws else None

    report = {
        "total_attempted": total,
        "total_passed_vla": len(passed),
        "overall_yield_rate": round(len(passed) / max(1, total), 3),
        "avg_wall_s_passed": round(sum(float(r.get("wall_s", 0.0)) for r in passed) / len(passed), 2) if passed else None,
        "v5_checked_count": len(v5_vals),
        "v5_mean_robust_pass_rate": round(sum(v5_vals) / len(v5_vals), 3) if v5_vals else None,
        "resumed_count": sum(1 for r in results if r.get("resumed")),
        "newly_run_count": sum(1 for r in results if not r.get("resumed")),
        "failure_clusters": dict(fail_hist.most_common()),
        "by_task": by_task,
        "results": results,
    }
    (out_dir / "expansion_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("run-one")
    p1.add_argument("--task", required=True)
    p1.add_argument("--teacher", type=Path, required=True)
    p1.add_argument("--root", type=Path, required=True)
    p1.add_argument("--profile", default="g1_revo2_zedmini")
    p1.add_argument("--seed", type=int, default=0)
    p1.add_argument("--episode", type=int, default=0)
    p1.add_argument("--spawn-dx", type=float, default=0.0)
    p1.add_argument("--spawn-dy", type=float, default=0.0)
    p1.add_argument("--spawn-yaw-deg", type=float, default=0.0)
    p1.add_argument("--dr-mode", default=None)
    p1.add_argument("--sweep-dir", type=int, default=None)
    p1.add_argument("--ignore-step-budget", action="store_true")
    p1.add_argument("--job-meta-json", default=None)
    p1.add_argument("--max-calls", type=int, default=45)
    p1.add_argument("--wall-seconds", type=float, default=180.0)
    p1.add_argument("--run-robustness", action="store_true")
    p1.add_argument("--is-recovery", action="store_true")

    p2 = sub.add_parser("synthesize")
    p2.add_argument("--task", required=True)
    p2.add_argument("--out-teacher", type=Path, required=True)
    p2.add_argument("--root", type=Path, required=True)
    p2.add_argument("--profile", default="g1_revo2_zedmini")
    p2.add_argument("--provider", choices=("antigravity", "codex"), default="antigravity")
    p2.add_argument("--model", default="gemini-4-neon")
    p2.add_argument("--effort", default="high")
    p2.add_argument("--max-iters", type=int, default=5)

    p3 = sub.add_parser("expand")
    p3.add_argument("--manifest", type=Path, required=True)
    p3.add_argument("--out", type=Path, required=True)
    p3.add_argument("--workers", type=int, default=2)
    p3.add_argument("--resume", action="store_true")
    p3.add_argument("--timeout-s", type=float, default=210.0)

    args = p.parse_args()
    if args.cmd == "run-one":
        job_meta = json.loads(args.job_meta_json) if args.job_meta_json else None
        rec = run_teacher_episode(
            args.task,
            args.teacher,
            args.root,
            profile_name=args.profile,
            seed=args.seed,
            episode_idx=args.episode,
            spawn_dx=args.spawn_dx,
            spawn_dy=args.spawn_dy,
            spawn_yaw_deg=args.spawn_yaw_deg,
            dr_mode=args.dr_mode,
            sweep_dir=args.sweep_dir,
            ignore_step_budget=args.ignore_step_budget,
            job_meta=job_meta,
            max_calls=args.max_calls,
            wall_seconds=args.wall_seconds,
            run_robustness=args.run_robustness,
            is_recovery=args.is_recovery,
        )
        print(json.dumps(rec), flush=True)
    elif args.cmd == "synthesize":
        rep = synthesize_teacher(
            args.task,
            args.out_teacher,
            args.root,
            profile_name=args.profile,
            provider=args.provider,
            model=args.model,
            effort=args.effort,
            max_iters=args.max_iters,
        )
        print(json.dumps(rep, indent=2), flush=True)
    elif args.cmd == "expand":
        manifest = json.loads(args.manifest.read_text())
        jobs = manifest["jobs"] if isinstance(manifest, dict) else manifest
        rep = expand_teacher_batch(jobs, args.out, workers=args.workers, resume=args.resume, timeout_s=args.timeout_s)
        print(json.dumps({k: v for k, v in rep.items() if k != "results"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
