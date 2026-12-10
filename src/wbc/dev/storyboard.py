"""Zero-teleop Storyboard extractor & structured failure diagnostics for Robot-Dev Teachers.

Mirrors SimScale's Storyboard concept without human teleoperation: extracts ordered stages
(including non-contact active observation stages) from either a pure-visual LLM seed episode
or a declarative TaskSpec + ``scene_targets.json``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from wbc.eval.spec import TaskSpec


@dataclass(frozen=True)
class StoryboardStage:
    stage_id: str
    kind: str  # observe | approach | grasp | lift | articulate | observe_dest | place | turn
    target_role: str = ""
    notes: str = ""


@dataclass(frozen=True)
class Storyboard:
    task_id: str
    source: str  # visual_llm_seed | task_spec
    instruction: str
    stages: list[StoryboardStage] = field(default_factory=list)
    seed_episode_id: str | None = None

    def to_json(self) -> dict:
        return {
            "task_id": self.task_id,
            "source": self.source,
            "instruction": self.instruction,
            "seed_episode_id": self.seed_episode_id,
            "stages": [asdict(s) for s in self.stages],
        }


def extract_storyboard_from_episode(ep_dir: Path) -> Storyboard:
    """Distill a pure-visual LLM seed episode into a stage Storyboard (explicitly keeping observe stages)."""
    ep_dir = Path(ep_dir)
    ep_meta = json.loads((ep_dir / "episode.json").read_text())
    rlog = ep_dir / "robot.jsonl"
    raw = [json.loads(line) for line in rlog.read_text().splitlines() if line.strip()] if rlog.is_file() else []

    stages: list[StoryboardStage] = []
    seen_grasp = False
    for ev in raw:
        if ev.get("event") != "request":
            continue
        payload = ev.get("payload") or {}
        op = payload.get("op")
        args = payload.get("args") or {}
        if op in ("observe", "perceive", "perceive_region"):
            kind = "observe_dest" if seen_grasp else "observe"
            if not stages or stages[-1].kind != kind:
                stages.append(StoryboardStage(stage_id=f"{kind}_{len(stages)}", kind=kind, notes=f"from {op}"))
        elif op == "execute":
            req = args.get("request") or {}
            if "walk" in req:
                w = req["walk"]
                kind = "turn" if (w.get("target") == [0, 0] or w.get("target") == [0.0, 0.0]) else "approach"
                stages.append(StoryboardStage(stage_id=f"{kind}_{len(stages)}", kind=kind, notes=f"walk={w}"))
            hands = req.get("hands") or {}
            for side, hcmd in hands.items():
                if not isinstance(hcmd, dict):
                    continue
                grip = hcmd.get("grip")
                if grip in ("closed", "power", "pinch", "lateral"):
                    seen_grasp = True
                    stages.append(StoryboardStage(stage_id=f"grasp_{side}_{len(stages)}", kind="grasp", notes=f"{side}:{grip}"))
                elif grip == "open" and seen_grasp:
                    stages.append(StoryboardStage(stage_id=f"place_{side}_{len(stages)}", kind="place", notes=f"{side}:open"))
                elif hcmd.get("waypoints"):
                    kind = "lift" if seen_grasp else "approach"
                    stages.append(StoryboardStage(stage_id=f"{kind}_{side}_{len(stages)}", kind=kind))

    return Storyboard(
        task_id=str(ep_meta.get("benchmark_task") or ep_meta.get("task") or ep_dir.name),
        source="visual_llm_seed",
        instruction=str(ep_meta.get("instruction") or ""),
        stages=stages,
        seed_episode_id=ep_dir.name,
    )


def storyboard_from_task_spec(spec: TaskSpec, targets: dict | None = None) -> Storyboard:
    """Build a canonical active-observation Storyboard directly from ``TaskSpec`` + ``scene_targets.json``."""
    targets = targets or {}
    objs = targets.get("objects") or {}
    art = targets.get("articulated")
    stages: list[StoryboardStage] = []
    if isinstance(art, dict) and (spec.goal.get("is_articulated") or not objs):
        role = str(spec.objects.get("target") or art.get("category") or "drawer").lower()
        is_close = (
            "close" in spec.task_id.lower()
            or "close" in spec.instruction.lower()
            or "shut" in spec.instruction.lower()
            or spec.goal.get("action") == "close"
        )
        stage_id = "articulate_close" if is_close else "articulate_open"
        verb = f"push {art.get('type', 'slide')} joint closed smoothly" if is_close else f"pull {art.get('type', 'slide')} joint open smoothly"
        stages = [
            StoryboardStage("approach_look_handle", "approach", role, "walk to articulated handle and verify ZED visibility"),
            StoryboardStage(stage_id, "articulate", role, verb),
        ]
    else:
        dest = str(spec.objects.get("destination_hint") or "")
        # Detect multi-object tasks (e.g. can + boxed_food -> basket)
        manip_roles = [r for r in objs if r not in (dest, "receptacle", "basket", "trash_can")]
        if not manip_roles:
            t_role = str(spec.objects.get("target") or "")
            if t_role:
                manip_roles = [t_role]
        for idx, role in enumerate(manip_roles):
            stages.append(StoryboardStage(f"approach_look_{role}", "approach", role, f"face and observe {role}"))
            stages.append(StoryboardStage(f"grasp_{role}", "grasp", role, f"aligned grasp on {role}"))
            if dest:
                stages.append(StoryboardStage(f"lift_{role}", "lift", role, f"clear table with {role}"))
                stages.append(StoryboardStage(f"observe_dest_{idx}", "observe_dest", dest, f"turn/align ZED onto {dest}"))
                stages.append(StoryboardStage(f"place_{role}_in_{dest}", "place", dest, f"place {role} cleanly into {dest}"))
            else:
                stages.append(StoryboardStage(f"lift_hold_{role}", "lift", role, f"lift {role} to target height and hold"))
    return Storyboard(
        task_id=spec.task_id,
        source="task_spec",
        instruction=spec.instruction,
        stages=stages,
    )


def format_failure_diagnostic(ep_dir: Path, verdict: dict) -> str:
    """Produce a compact, rich diagnostic summary for the Robot-Dev Coding Agent refinement loop."""
    ep_dir = Path(ep_dir)
    imgs = sorted((ep_dir / "workspace" / "images").glob("*_rgb.png")) if (ep_dir / "workspace" / "images").is_dir() else []
    last_img = str(imgs[-1]) if imgs else "none"
    v1 = verdict.get("v1_goal") or {}
    v2 = verdict.get("v2_process") or {}
    v3 = verdict.get("v3_safety") or {}
    v_vis = verdict.get("v_vis") or {}
    v_pace = verdict.get("v_pace") or {}
    nb = v1.get("native_benchmark") or {}
    vis_stages = {
        k: {
            "passed": sv.get("passed"),
            "ratio": sv.get("visible_frame_ratio"),
            "last_k": sv.get("last_k_visible"),
            "max_px": sv.get("max_visible_px"),
        }
        for k, sv in (v_vis.get("stages") or {}).items()
    }
    lines = [
        f"task={verdict.get('task_id')} passed_vla={verdict.get('passed_vla')}",
        f"failure_reasons={verdict.get('failure_reasons')}",
        f"v1: passed={v1.get('passed')} native_success={nb.get('success')} reason={nb.get('reason')} steps={nb.get('steps')}/{nb.get('max_steps')} stage={nb.get('stage')}",
        f"v2: passed={v2.get('passed')} contact_s={v2.get('effector_contact_s')} causal_s={v2.get('causal_contact_s')} max_spd={v2.get('max_object_speed_m_s')}",
        f"v3: passed={v3.get('passed')} roll={v3.get('max_abs_roll_deg')} pitch={v3.get('max_abs_pitch_deg')} gyro={v3.get('max_gyro_deg_s')} min_z={v3.get('min_pelvis_z_m')} jitter={v3.get('hf_jitter_deg')}",
        f"v_vis: passed={v_vis.get('passed')} stages={vis_stages}",
        f"v_pace: passed={v_pace.get('passed')} dead_ratio={v_pace.get('active_dead_time_ratio')} max_stall_s={v_pace.get('max_active_stall_s')} p95_med={v_pace.get('p95_to_median_speed')}",
    ]
    ep_json = ep_dir / "episode.json"
    if ep_json.is_file():
        try:
            ep = json.loads(ep_json.read_text())
            if ep.get("stage_trace"):
                trace = [
                    f"{s.get('stage_id')}(moved={s.get('moved')}{',trig=' + str(s['recovery_trigger']) if s.get('recovery_trigger') else ''})"
                    for s in ep["stage_trace"][:16]
                ]
                lines.append("stage_trace: " + " -> ".join(trace))
            if ep.get("teacher_output"):
                lines.append("teacher_output: " + json.dumps(ep["teacher_output"])[:300])
            if ep.get("error"):
                lines.append(f"python_error: {ep['error']}")
        except Exception:
            pass
    robot_log = ep_dir / "robot.jsonl"
    if robot_log.is_file():
        rejects = []
        for raw in robot_log.read_text().splitlines():
            if not raw.strip():
                continue
            try:
                ev = json.loads(raw)
            except Exception:
                continue
            txt = (ev.get("result") or {}).get("text", "") if isinstance(ev.get("result"), dict) else ""
            if "Planning failed" in txt:
                rejects.append(txt.splitlines()[0][:200])
        if rejects:
            lines.append("planner_rejections: " + " | ".join(rejects[:4]))
    lines.append(f"last_keyframe_image={last_img}")
    return "\n".join(lines)
