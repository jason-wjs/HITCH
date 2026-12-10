#!/usr/bin/env python3
"""Generate the Stage 1 320-episode expansion manifest (strictly episode 0..79, disjoint from eval 80..99)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

UNGATED_T2_TEACHER = '''"""Intentionally ungated privileged teacher (SimScale stall/blind-yaw anti-pattern) for Exp-B ablation ONLY.

Produces genuine ``native_success=True, passed_vla=False`` trajectories (violating ``V_pace`` via an
unnatural mid-approach deliberation pause and/or ``V_vis`` via brief turn-away before grasp) so
Exp-A vs Exp-B directly quantifies Verifier gate value on identical task physics.
"""

DRAWER_JOINT = "drawer_008c0c0a7bc73471bf35f5fb3a98c586_1_1_0_joint_0"


def run_teacher(env, spec):
    if env.is_terminal():
        return {}
    env.approach_and_look(DRAWER_JOINT, stand_dist=0.30, lateral_offset=0.12, is_articulated=True)
    if env.is_terminal():
        return {}
    # Unnatural mid-trajectory deliberation stall (3.2 s > V_pace max_active_stall_s=2.5 s)
    env.execute({"wait_s": 3.2}, stage_id="ungated_stall")
    if env.is_terminal():
        return {}
    env.articulate_joint(DRAWER_JOINT, target_fraction=0.95, hand="auto", pull_steps=3, stand_dist=0.30)
    return {"ungated_ablation": True}
'''


def build_manifest(repo_root: Path, out_dir: Path) -> dict:
    teachers = repo_root / "tasks" / "teachers"
    ungated_path = out_dir / "t2_ungated_ablation.py"
    ungated_path.parent.mkdir(parents=True, exist_ok=True)
    ungated_path.write_text(UNGATED_T2_TEACHER)

    jobs: list[dict] = []

    # 1) T2 (ApproachDrawerAndOpen_scene13) — Primary full ablation (Exp-A / Exp-B / Exp-C)
    t2_task = "IThorKitchenApproachDrawerAndOpen_scene13"
    t2_teacher = str(teachers / "t2_approach_open_drawer.py")
    # 80 yaw=0 episodes (ep 0..79)
    for ep in range(80):
        jobs.append(
            {
                "id": f"t2_ep{ep:02d}_yaw+0",
                "task": t2_task,
                "teacher": t2_teacher,
                "episode": ep,
                "seed": 0,
                "spawn_yaw_deg": 0.0,
                "is_recovery": False,
            }
        )
    # 48 yaw-recovery episodes (ep 0..47, cycling +/-30, +/-45, +/-60)
    rec_yaws = [30.0, -30.0, 45.0, -45.0, 60.0, -60.0]
    for i in range(48):
        yaw = rec_yaws[i % len(rec_yaws)]
        sign = "+" if yaw >= 0 else ""
        jobs.append(
            {
                "id": f"t2_ep{i:02d}_yaw{sign}{int(yaw)}",
                "task": t2_task,
                "teacher": t2_teacher,
                "episode": i,
                "seed": 0,
                "spawn_yaw_deg": yaw,
                "is_recovery": True,
            }
        )
    # 36 ungated privileged episodes (ep 40..75) for Exp-B gate-ablation pool
    for ep in range(40, 76):
        jobs.append(
            {
                "id": f"t2_ungated_ep{ep:02d}",
                "task": t2_task,
                "teacher": str(ungated_path),
                "episode": ep,
                "seed": 0,
                "spawn_yaw_deg": 0.0,
                "is_recovery": False,
            }
        )

    # 2) T1 (ApproachTableAndLiftApple_scene13) — Secondary fine manipulation task
    t1_task = "IThorKitchenApproachTableAndLiftApple_scene13"
    t1_teacher = str(teachers / "t1_lift_apple.py")
    for ep in range(80):
        jobs.append(
            {
                "id": f"t1_ep{ep:02d}_yaw+0",
                "task": t1_task,
                "teacher": t1_teacher,
                "episode": ep,
                "seed": 0,
                "spawn_yaw_deg": 0.0,
                "is_recovery": False,
            }
        )
    t1_yaws = [30.0, -30.0, 45.0, -45.0]
    for i in range(40):
        yaw = t1_yaws[i % len(t1_yaws)]
        sign = "+" if yaw >= 0 else ""
        jobs.append(
            {
                "id": f"t1_ep{i:02d}_yaw{sign}{int(yaw)}",
                "task": t1_task,
                "teacher": t1_teacher,
                "episode": i,
                "seed": 0,
                "spawn_yaw_deg": yaw,
                "is_recovery": True,
            }
        )

    # 3) T3 (CloseDrawer_scene13) — 40 bonus episodes for 320+ total pool
    t3_task = "IThorKitchenCloseDrawer_scene13"
    t3_teacher = str(teachers / "t3_close_drawer.py")
    for ep in range(40):
        yaw = 0.0 if ep < 28 else rec_yaws[ep % len(rec_yaws)]
        sign = "+" if yaw >= 0 else ""
        jobs.append(
            {
                "id": f"t3_ep{ep:02d}_yaw{sign}{int(yaw)}",
                "task": t3_task,
                "teacher": t3_teacher,
                "episode": ep,
                "seed": 0,
                "spawn_yaw_deg": yaw,
                "is_recovery": abs(yaw) > 0,
            }
        )

    return {"jobs": jobs, "total_jobs": len(jobs)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    manifest = build_manifest(args.repo_root.resolve(), args.out_dir.resolve())
    out_path = args.out_dir / "stage1_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest['total_jobs']} jobs to {out_path}")


if __name__ == "__main__":
    main()
