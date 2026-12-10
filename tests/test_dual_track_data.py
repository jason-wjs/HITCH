"""End-to-end unit tests for Track 1 (LeRobot v2 Parquet+MP4) and Track 2 (Fast-RUA SFT/DPO) exporters."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from wbc.core.layout import FPS
from wbc.data.fast_rua import export_fast_rua_dataset, validate_fast_rua_dataset
from wbc.data.lerobot import export_lerobot_dataset, validate_lerobot_dataset
from wbc.paths import INITIAL_REFERENCE, PROJECT
from wbc.robot.hands import HANDS
from wbc_link_server import scenes
from wbc_link_server.bridges.sim_bridge import initialize_scene

S4_SPEC = PROJECT / "tasks" / "specs" / "s4_mug_to_tray.yaml"


def _make_sample_sim_with_dead_time(sim_dir: Path, hand_name: str = "revo2") -> Path:
    os.environ["WBC_HAND"] = hand_name
    os.environ["WBC_TASK_SPEC"] = str(S4_SPEC)
    spec = scenes.scene("declarative", seed=0)
    sim_dir.mkdir(parents=True, exist_ok=True)
    model = scenes.build_scene(spec, xml_path=sim_dir / "scene.xml")
    import mujoco

    data = mujoco.MjData(model)
    initial = HANDS[hand_name].rest(np.load(INITIAL_REFERENCE, allow_pickle=False)["qpos"][0])
    initialize_scene(model, data, spec, initial)
    (sim_dir / "scene_spec.json").write_text(json.dumps(spec))

    # 3.0 s total: 1.0 s active motion + 1.5 s static LLM deliberation stall + 0.5 s active motion
    n = int(3.0 * FPS)
    qpos = np.repeat(data.qpos[None], n, axis=0)
    qvel = np.zeros((n, model.nv), dtype=float)
    times = np.arange(n, dtype=float) / FPS
    target = np.repeat(initial[7:][None], n, axis=0)

    # Inject motion during [0..50) and [125..150); keep [50..125) completely static (LLM thinking pause!)
    for i in range(50):
        qpos[i, 7 + 15] += 0.25 * np.sin(i / 10.0)
        qvel[i, 6 + 15] = 0.5
    for i in range(125, n):
        qpos[i, 7 + 15] += 0.25 * np.cos((i - 125) / 8.0)
        qvel[i, 6 + 15] = 0.4

    np.savez_compressed(sim_dir / "physics_0000.npz", qpos=qpos, qvel=qvel, time=times, target=target)
    (sim_dir / "shutdown.json").write_text(json.dumps({"frames": n, "dropped_log_frames": 0}))
    (sim_dir / "fingers.jsonl").write_text(json.dumps({"frame": 25, "time": 0.5, "right": "pinch"}) + "\n")
    return sim_dir


def _make_sample_rua_episode(
    ep_dir: Path,
    *,
    passed: bool = True,
    perception_mode: str = "visual_only",
    tool_surface: str | None = "public_mcp",
    actor_type: str = "llm_mcp",
) -> Path:
    ep_dir.mkdir(parents=True, exist_ok=True)
    img_path = ep_dir / "obs_0.png"
    Image.fromarray(np.full((180, 320, 3), 120, dtype=np.uint8)).save(img_path)
    (ep_dir / "prompt.txt").write_text("Pick up the red ceramic mug.\n")
    ep_meta = {
        "task": "s4_custom_mug_lift_v1",
        "profile": "g1_revo2_zedmini",
        "hand": "revo2",
        "camera": "zed_mini",
        "actor_type": actor_type,
        "interface": "mcp" if actor_type == "llm_mcp" else "cap",
        "execution_mode": "llm" if actor_type == "llm_mcp" else actor_type,
        "perception_mode": perception_mode,
        "instruction": "Pick up the red ceramic mug.",
    }
    if tool_surface is not None:
        ep_meta["tool_surface"] = tool_surface
    (ep_dir / "episode.json").write_text(json.dumps(ep_meta))
    events = [
        {"op": "observe", "args": {}, "text": "Observation obs-1", "images": [{"path": str(img_path)}]},
        {
            "op": "perceive",
            "args": {"observation_id": "obs-1", "points": [{"label": "mug", "point": [500, 500]}]},
            "text": "mug at [0.5, -0.1, 0.78]",
            "images": [{"path": str(img_path)}],
        },
        {
            "op": "execute",
            "args": {"observation_id": "obs-1", "request": {"hands": {"right": {"grip": "pinch"}}, "wait_s": 0.4}},
            "text": "Observation obs-2",
            "images": [{"path": str(img_path)}],
        },
        {"op": "finish", "args": {"success": passed, "summary": "done"}, "text": "finished", "images": []},
    ]
    if tool_surface is not None:
        for ev in events:
            ev["tool_surface"] = tool_surface
    with (ep_dir / "robot.jsonl").open("w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    (ep_dir / "verdict.json").write_text(
        json.dumps(
            {
                "passed_vla": passed,
                "passed_rua_sft": passed and perception_mode == "visual_only",
                "eligible_dpo_negative": not passed,
                "failure_reasons": [] if passed else ["v1:goal_lifted_hold_failed"],
            }
        )
    )
    return ep_dir


class DualTrackDataTests(unittest.TestCase):
    def test_track1_lerobot_export_excises_dead_time_and_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sim_dir = _make_sample_sim_with_dead_time(root / "sim", hand_name="revo2")
            out_dir = root / "lerobot_v2"
            info = export_lerobot_dataset(
                [
                    {
                        "sim_dir": sim_dir,
                        "task": "Pick up the red ceramic mug.",
                        "hand": "revo2",
                        "camera": "zed_mini",
                        "profile": "g1_revo2_zedmini",
                        "actor_type": "cap_visual",
                        "source_episode": "ep_0",
                    }
                ],
                out_dir,
                fps=20,
                excise_dead_time=True,
            )
            self.assertEqual(info["total_episodes"], 1)
            # 3.0 s at 20 Hz would be ~60 frames; excising 1.5 s static stall yields ~30 active frames
            self.assertLess(info["total_frames"], 50)
            self.assertGreater(info["total_frames"], 15)
            val = validate_lerobot_dataset(out_dir)
            self.assertTrue(val["valid"], val["errors"])
            self.assertTrue((out_dir / "meta" / "episodes_stats.jsonl").is_file())
            self.assertTrue((out_dir / "meta" / "modality.json").is_file())
            self.assertEqual(info["features"]["action.joint"]["shape"], [43])
            self.assertEqual(info["features"]["action.ref"]["shape"], [49])
            self.assertLess(val["max_dead_time_ratio"], 0.05)
            self.assertLessEqual(val["max_sync_error_ms"], 50.0)

            # Verify ref-only export sets canonical action to 49-D and validates cleanly
            out_ref = root / "lerobot_ref"
            info_ref = export_lerobot_dataset(
                [{"sim_dir": sim_dir, "task": "Pick up the red ceramic mug.", "hand": "revo2", "camera": "zed_mini"}],
                out_ref,
                fps=20,
                action_space="ref",
                excise_dead_time=True,
                visual_dr=True,
            )
            self.assertEqual(info_ref["features"]["action"]["shape"], [49])
            val_ref = validate_lerobot_dataset(out_ref)
            self.assertTrue(val_ref["valid"], val_ref["errors"])

    def test_ego_proprio_invariant_to_world_xy_and_yaw_and_ref_action_roundtrip(self):
        from scipy.spatial.transform import Rotation

        from wbc.data.recorder import decode_ref_chunk, ego_proprio_state, encode_ref_action

        qadr = np.arange(7, 36, dtype=int)
        vadr = np.arange(6, 35, dtype=int)
        q1 = np.zeros(36, dtype=np.float64)
        q1[:3] = [0.2, -0.5, 0.74]
        q1[3:7] = Rotation.from_euler("xyz", [0.05, -0.08, 0.3]).as_quat(scalar_first=True)
        q1[7:] = np.linspace(-0.2, 0.2, 29)
        qv = np.zeros(35, dtype=np.float64)
        qv[3:6] = [0.1, -0.2, 0.3]
        qv[6:] = np.linspace(-0.1, 0.1, 29)
        hand_q = np.linspace(0.0, 0.5, 14, dtype=np.float32)

        # Shift world XY by (+12.5, -8.3) and rotate world yaw by +137 deg (keep same roll/pitch!)
        q2 = q1.copy()
        q2[0] += 12.5
        q2[1] -= 8.3
        q2[3:7] = (Rotation.from_euler("z", np.deg2rad(137.0)) * Rotation.from_quat(q1[3:7], scalar_first=True)).as_quat(
            scalar_first=True
        )
        s1 = ego_proprio_state(q1, qv, 0, 0, qadr, vadr, hand_q)
        s2 = ego_proprio_state(q2, qv, 0, 0, qadr, vadr, hand_q)
        self.assertEqual(s1.shape, (79,))
        np.testing.assert_allclose(s1, s2, atol=1e-5)

        # Round-trip encode/decode 49-D ego-centric reference action
        p0, r0 = q1[:3].copy(), q1[3:7].copy()
        p1 = p0 + np.array([0.04, -0.02, 0.01])
        r1 = Rotation.from_euler("xyz", [0.03, -0.06, 0.45]).as_quat(scalar_first=True)
        h_cmd = np.linspace(0.1, 0.9, 14, dtype=np.float32)
        act = encode_ref_action(p0, r0, p1, r1, q1[7:], h_cmd)
        self.assertEqual(act.shape, (49,))
        ref_p, ref_q, ref_j, ref_h = decode_ref_chunk(act[None, :], p0, r0)
        np.testing.assert_allclose(ref_p[0], p1, atol=1e-4)
        np.testing.assert_allclose(
            Rotation.from_quat(ref_q[0], scalar_first=True).as_matrix(),
            Rotation.from_quat(r1, scalar_first=True).as_matrix(),
            atol=1e-4,
        )
        np.testing.assert_allclose(ref_j[0], q1[7:], atol=1e-5)
        np.testing.assert_allclose(ref_h[0], h_cmd, atol=1e-5)

    def test_track2_fast_rua_export_enforces_visual_only_disjoint_split_and_dpo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ep1 = _make_sample_rua_episode(root / "ep1", passed=True, perception_mode="visual_only")
            ep2 = _make_sample_rua_episode(root / "ep2", passed=True, perception_mode="visual_only")
            ep_fail = _make_sample_rua_episode(root / "ep_fail", passed=False, perception_mode="visual_only")
            ep_priv = _make_sample_rua_episode(root / "ep_priv", passed=True, perception_mode="privileged_sim")
            ep_no_verdict = _make_sample_rua_episode(root / "ep_no_verdict", passed=True, perception_mode="visual_only")
            (ep_no_verdict / "verdict.json").unlink()
            # P0 regression: archived visual_cap / missing tool_surface with forged positive verdict MUST be rejected!
            ep_cap_legacy = _make_sample_rua_episode(
                root / "ep_cap_legacy", passed=True, perception_mode="visual_only", tool_surface=None, actor_type="cap_visual"
            )
            ep_python_api = _make_sample_rua_episode(
                root / "ep_python_api", passed=True, perception_mode="visual_only", tool_surface="python_api", actor_type="llm_python"
            )
            # P0 re-check: archived python episode that erroneously stamped tool_surface="public_mcp" MUST still be rejected!
            ep_python_legacy = _make_sample_rua_episode(
                root / "ep_python_legacy", passed=True, perception_mode="visual_only", tool_surface="public_mcp", actor_type="llm_python"
            )
            m_leg = json.loads((ep_python_legacy / "episode.json").read_text())
            m_leg["interface"] = "python"
            (ep_python_legacy / "episode.json").write_text(json.dumps(m_leg))

            out_dir = root / "fast_rua"
            summary = export_fast_rua_dataset(
                [{"episode_dir": d} for d in (ep1, ep2, ep_fail, ep_priv, ep_no_verdict, ep_cap_legacy, ep_python_api, ep_python_legacy)],
                out_dir,
                val_ratio=0.5,
                seed=0,
            )
            self.assertEqual(summary["train_episodes"], 1)
            self.assertEqual(summary["val_episodes"], 1)
            self.assertEqual(summary["dpo_candidates"], 1)
            self.assertEqual(summary["skipped_non_visual"], 4)
            self.assertEqual(summary["skipped_privileged"], 1)

            val = validate_fast_rua_dataset(out_dir)
            self.assertTrue(val["valid"], val["errors"])
            self.assertEqual(val["train_turns"], 3)
            self.assertEqual(val["val_turns"], 3)
            row0 = json.loads((out_dir / "train.jsonl").read_text().splitlines()[0])
            self.assertIn("id", row0)
            self.assertIn("images", row0)
            self.assertGreaterEqual(len(row0["images"]), 1)


if __name__ == "__main__":
    unittest.main()
