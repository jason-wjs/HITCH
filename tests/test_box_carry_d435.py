"""Tests for the box_carry / box_lift Sim2Sim scenes, the bare-wrist hand, fixed D435 camera profile, safety gate
and real-robot FixedMount vision server."""

from __future__ import annotations

import json
import os
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from wbc.agent import prompts
from wbc.coding.run import environment_note, episode_target, is_fixed_camera, reference
from wbc.core import target as targets
from wbc.core.hands import hand_prompt
from wbc.robot import eye as sim_eye
from wbc.robot.arm import ArmGeometry
from wbc.robot.hands import HANDS
from wbc.robot.kinematics import Kinematics
from wbc.robot.model import build_model
from wbc_link_server import scenes
from wbc_link_server.scenes import success
from wbc_link_server.sensors.frame_ring import FrameRing
from wbc_link_server.sensors.vision import D435_MIN_DEPTH_M, SimCamera

VISION_DIR = Path(__file__).resolve().parents[1] / "vision"
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from g1_vision.geometry import FixedMount, d435_nominal  # noqa: E402
from g1_vision.server import Vision  # noqa: E402


class BoxCarryAndD435Tests(unittest.TestCase):
    def test_real_carry_task_and_custom_path(self):
        task = prompts.Task.load("box_carry_real")
        self.assertEqual(task.target, "http://127.0.0.1:18767")
        self.assertEqual((task.hand, task.max_turns), ("forearm", 80))
        self.assertIn("inner surfaces of your two forearms", task.text)
        self.assertIn("fully clear of its support", task.text)
        self.assertIn("five consecutive seconds", task.text)
        self.assertNotIn("rubber", task.text)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "custom.md"
            path.write_text(f"---\ntarget: {task.target}\n---\nStand still.")
            custom = prompts.Task.load(str(path))
            self.assertEqual((custom.name, custom.text, custom.hand), ("custom", "Stand still.", None))

    def test_coding_target_and_real_camera_note(self):
        args = Namespace(target=None, unpaused=True, seed=3, camera="d455", depth_noise_m=0.01)
        task = prompts.Task.load("box_carry")
        sim_url = episode_target(task, args)
        self.assertFalse(targets.paused(sim_url))
        self.assertEqual(targets.camera(sim_url), "d455")
        self.assertEqual(targets.options(sim_url)["seed"], "3")
        self.assertAlmostEqual(targets.depth_noise_m(sim_url), 0.01)
        # Custom paused=true sim URL becomes unpaused when --unpaused is set, and paused=0 reports real-time note.
        paused_true = prompts.Task("custom", "sim://box_carry?paused=true", 80, "Stand still.")
        self.assertFalse(targets.paused(episode_target(paused_true, args)))
        self.assertIn("continuously in real time", environment_note("sim://box_carry?paused=0", Namespace(camera=None)))

        args.target = "http://127.0.0.1:18767"
        with self.assertRaisesRegex(ValueError, "explicit task instruction"):
            episode_target(task, args)
        args.camera = "d435"
        task = prompts.Task("box_carry", task.target, 80, "Stand still.")
        self.assertEqual(episode_target(task, args), args.target)
        note = environment_note(args.target, args)
        self.assertIn("no pan/tilt", note)
        self.assertIn("live 50 Hz", note)
        # Observed fixed camera triggers consistent guidance in ROBOT.md and prompt even without --camera d435.
        fixed_obs = {"calls": [{"op": "observe", "result": {"eye": {"down_deg": 47.6, "heading_deg": 0.0}}}]}
        self.assertTrue(is_fixed_camera(fixed_obs, args.target, None))
        self.assertIn("fixed head camera", reference("rubber", fixed_camera=True))
        self.assertIn("no pan/tilt", environment_note(args.target, Namespace(camera=None), fixed_camera=True))

    def test_sim_and_real_d435_extrinsics_match_identically(self):
        sim_pose = sim_eye.d435_optical_in_torso()
        real_pose = d435_nominal()
        np.testing.assert_allclose(sim_pose, real_pose, atol=1e-10)
        # Optical +z should look forward (+x) and downward (-z) at ~47.6 deg in torso_link.
        forward = sim_pose[:3, 2]
        down_deg = float(np.degrees(np.arcsin(-forward[2])))
        self.assertAlmostEqual(down_deg, 47.6, places=1)
        self.assertGreater(forward[0], 0.6)

    def test_box_carry_scene_builds_with_rubber_hands(self):
        spec = scenes.scene("box_carry", seed=0)
        self.assertEqual(spec["kind"], "box_carry")
        self.assertEqual(spec["task_spec"]["goal"], "box_carry")
        self.assertEqual(spec["task_spec"]["item"], "carry_box")
        self.assertEqual(len(spec["furniture"]), 2)
        model = scenes.build_scene(spec)
        self.assertGreaterEqual(model.geom("carry_box_geom").id, 0)
        self.assertGreaterEqual(model.geom("source_support_0").id, 0)
        self.assertGreaterEqual(model.geom("destination_support_0").id, 0)

    def test_target_parses_camera_and_depth_noise(self):
        url = "sim://box_carry?seed=0&paused=0&camera=d435&depth_noise_m=0.008"
        self.assertEqual(targets.camera(url), "d435")
        self.assertAlmostEqual(targets.depth_noise_m(url), 0.008)
        self.assertFalse(targets.paused(url))
        self.assertEqual(targets.camera("sim://tabletop_pick?seed=0"), "d455")
        self.assertEqual(targets.depth_noise_m("sim://tabletop_pick?seed=0"), 0.0)

    def test_real_vision_server_fixed_d435_mode_has_no_servos(self):
        fake_cam = Mock()
        rgb = np.zeros((360, 640, 3), dtype=np.uint8)
        depth = np.full((360, 640), 1.0, dtype=np.float32)
        meta = {
            "width": 640,
            "height": 360,
            "intrinsics": {"fx": 461.0, "fy": 461.0, "cx": 319.5, "cy": 179.5},
            "frame_id": 7,
        }
        fake_cam.capture.return_value = (rgb, depth, meta)
        mount = FixedMount({})
        vision = Vision(fake_cam, None, mount, encoding="npy")
        self.assertEqual(vision.aim({"yaw_deg": 15, "pitch_deg": 30}), {"fixed": True})
        self.assertEqual(vision.head_request({"yaw_deg": 15, "pitch_deg": 30}), {"eye": None, "fixed": True})
        frame = vision.capture({"yaw_deg": 15, "pitch_deg": 30})
        self.assertIsNone(frame["eye"])
        self.assertEqual(frame["link"], "torso_link")
        np.testing.assert_allclose(frame["link_to_camera"], d435_nominal(), atol=1e-10)
        vision.close()
        fake_cam.close.assert_called_once()


class BareWristSim2SimTests(unittest.TestCase):
    def test_bare_wrist_palm_reaches_with_all_seven_joints(self):
        model = build_model(hand=HANDS["forearm"])
        kin = Kinematics(model)
        for side in ("left", "right"):
            arm = ArmGeometry(side, kin)
            self.assertGreaterEqual(arm.max_reach, 0.40)
            self.assertEqual(model.body(int(model.site_bodyid[arm.site])).name, f"{side}_wrist_yaw_link")
            data = mujoco.MjData(model)
            data.qpos[3], data.qpos[arm.slice] = 1.0, 0.3
            mujoco.mj_forward(model, data)
            jacobian = np.zeros((3, model.nv))
            mujoco.mj_jacSite(model, data, jacobian, None, arm.site)
            self.assertTrue(np.all(np.linalg.norm(jacobian[:, arm.cols], axis=0) > 0.01))
        names = [model.geom(i).name for i in range(model.ngeom)]
        self.assertFalse([n for n in names if "_hand_" in n])
        self.assertNotIn(
            model.mesh("left_rubber_hand").id, model.geom_dataid[model.geom_type == mujoco.mjtGeom.mjGEOM_MESH]
        )
        simulated = build_model(hand=HANDS["forearm"], simulate=True)
        np.testing.assert_allclose(simulated.geom("right_wrist_yaw_collision").friction, [0.5, 0.008, 0.0001])
        self.assertEqual(int(simulated.geom_condim[simulated.geom("left_elbow_yaw_collision").id]), 4)
        self.assertEqual(int(simulated.geom_priority[simulated.geom("right_wrist_yaw_collision").id]), 1)
        # Verify compiled contact friction against carry_box (friction 0.75, priority 0) actually uses bare 0.50.
        with patch.dict(os.environ, {"WBC_HAND": "forearm"}):
            lift_model = scenes.build_scene(scenes.scene("box_lift", seed=0))
        lift_data = mujoco.MjData(lift_model)
        mujoco.mj_forward(lift_model, lift_data)
        box_jnt = lift_model.jnt_qposadr[
            lift_model.body_jntadr[lift_model.geom_bodyid[lift_model.geom("carry_box_geom").id]]
        ]
        wrist_gid = lift_model.geom("left_wrist_yaw_collision").id
        box_gid = lift_model.geom("carry_box_geom").id
        lift_data.qpos[box_jnt : box_jnt + 3] = lift_data.geom_xpos[wrist_gid]
        mujoco.mj_forward(lift_model, lift_data)
        pair_contacts = [
            lift_data.contact[i]
            for i in range(lift_data.ncon)
            if {int(lift_data.contact[i].geom1), int(lift_data.contact[i].geom2)} == {wrist_gid, box_gid}
        ]
        self.assertTrue(pair_contacts)
        np.testing.assert_allclose(pair_contacts[0].friction[:3], [0.5, 0.5, 0.008])

    def test_box_lift_scene_and_bare_tasks(self):
        with patch.dict(os.environ, {"WBC_HAND": "forearm"}):
            spec = scenes.scene("box_lift", seed=0)
            self.assertEqual((spec["kind"], spec["task_spec"]["goal"]), ("box_lift", "box_lift"))
            self.assertEqual(spec["task_spec"]["hold_seconds"], 5.0)
            self.assertNotIn("destination", spec["task_spec"])
            self.assertIn("5 consecutive seconds", spec["task"]["instruction"])
            self.assertEqual([f["id"] for f in spec["furniture"]], ["source"])
            model = scenes.build_scene(spec)
            self.assertGreaterEqual(model.geom("carry_box_geom").id, 0)
            self.assertEqual(model.body(int(model.site_bodyid[model.site("left_palm").id])).name, "left_wrist_yaw_link")
        self.assertEqual(scenes.scene("box_carry", seed=0)["kind"], "box_carry")  # unchanged
        for name, scene, turns in (("box_lift_bare", "box_lift", 60), ("box_carry_bare", "box_carry", 80)):
            task = prompts.Task.load(name)
            self.assertEqual((task.hand, task.max_turns, targets.camera(task.target)), ("forearm", turns, "d435"))
            self.assertTrue(task.target.startswith(f"sim://{scene}?"))
            self.assertFalse(targets.paused(task.target))
            self.assertAlmostEqual(targets.depth_noise_m(task.target), 0.005)
        self.assertIn("bare wrist", hand_prompt("forearm"))

    def test_d435_near_depth_blind_spot(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            model = scenes.build_scene(scenes.scene("flat"), xml_path=directory / "scene.xml")
            data = mujoco.MjData(model)
            FrameRing(directory / "camera_frames.npy", nq=model.nq, nv=model.nv).write(0, 0, data)
            rendered = np.array([[0.10, 0.25, 0.279], [0.30, 1.0, 4.0]], np.float32)
            for profile, blind in (("d435", 3), ("d455", 0)):
                camera = SimCamera(directory, width=3, height=2, camera_profile=profile)
                camera.renderer = Mock()
                camera.renderer.render.side_effect = [np.zeros((2, 3, 3), np.uint8), rendered.copy()]
                depth = camera.capture().depth
                self.assertEqual(int(np.isnan(depth).sum()), blind, profile)
                np.testing.assert_allclose(depth[1], rendered[1])
            self.assertEqual(D435_MIN_DEPTH_M, 0.28)

    def _lift_log(
        self,
        directory: Path,
        lifted_frames: int,
        roll_deg: float = 0.0,
        *,
        hold_to_end: bool = True,
        tipped_only: bool = False,
        dropped_log_frames: int = 0,
    ) -> None:
        with patch.dict(os.environ, {"WBC_HAND": "forearm"}):
            spec = scenes.scene("box_lift", seed=0)
            model = scenes.build_scene(spec, xml_path=directory / "scene.xml")
        (directory / "scene_spec.json").write_text(json.dumps(spec))
        box = model.jnt_qposadr[model.body_jntadr[model.geom_bodyid[model.geom("carry_box_geom").id]]]
        frames = 400
        qpos = np.tile(model.qpos0, (frames, 1))
        qpos[:, 2] = 0.75
        qpos[:, 3:7] = Rotation.from_euler("x", roll_deg, degrees=True).as_quat(scalar_first=True)
        start = frames - lifted_frames if hold_to_end else 50
        if tipped_only:
            # Box tipped 90 deg onto its side on the stool: centre rises by 30 mm (hy - hz), bottom stays on stool.
            qpos[start : start + lifted_frames, box + 2] = spec["task_spec"]["source"]["height"] + 0.13
            qpos[start : start + lifted_frames, box + 3 : box + 7] = Rotation.from_euler(
                "x", 90.0, degrees=True
            ).as_quat(scalar_first=True)
        else:
            qpos[start : start + lifted_frames, box + 2] += 0.05
        np.savez(
            directory / "physics_0000.npz", qpos=qpos, qvel=np.zeros((frames, model.nv)), time=np.arange(frames) * 0.02
        )
        (directory / "shutdown.json").write_text(
            json.dumps({"frames": frames, "sim_time": (frames - 1) * 0.02, "dropped_log_frames": dropped_log_frames})
        )

    def test_box_lift_hold_and_safety_gate(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            self._lift_log(directory, lifted_frames=300)  # held through final frame: 5.98 s
            result = success.check(directory)
            self.assertTrue(result["success"])
            self.assertAlmostEqual(result["final_hold_s"], 5.98, places=6)
            self.assertTrue(result["safety"]["safety_passed"])
            self.assertTrue(result["safety"]["complete_coverage"])
            self.assertTrue(result["gate_passed"])
            for key in ("max_abs_roll_deg", "max_abs_pitch_deg", "max_gyro_deg_s", "min_pelvis_z_m", "hf_jitter_deg"):
                self.assertIn(key, result["safety"])
            self.assertAlmostEqual(result["safety"]["min_pelvis_z_m"], 0.75)
            # Dropping the box before the end fails box_lift even after an earlier 5.98 s hold.
            self._lift_log(directory, lifted_frames=300, hold_to_end=False)
            result = success.check(directory)
            self.assertFalse(result["success"] or result["gate_passed"])
            # Tipping the box onto its side on the stool must NOT fool box_lift.
            self._lift_log(directory, lifted_frames=300, tipped_only=True)
            result = success.check(directory)
            self.assertFalse(result["success"] or result["gate_passed"])
            # Short hold fails.
            self._lift_log(directory, lifted_frames=200)  # 3.98 s: too short
            result = success.check(directory)
            self.assertFalse(result["success"] or result["gate_passed"])
            # Excessive lean fails safety gate.
            self._lift_log(directory, lifted_frames=300, roll_deg=25.0)
            result = success.check(directory)
            self.assertTrue(result["success"])
            self.assertAlmostEqual(result["safety"]["max_abs_roll_deg"], 25.0, places=4)
            self.assertFalse(result["safety"]["safety_passed"] or result["gate_passed"])
            # Dropped physics log frames invalidate safety coverage and gate_passed.
            self._lift_log(directory, lifted_frames=300, dropped_log_frames=1500)
            result = success.check(directory)
            self.assertTrue(result["success"])
            self.assertFalse(result["safety"]["complete_coverage"])
            self.assertFalse(result["safety"]["safety_passed"] or result["gate_passed"])

    def test_safety_rejects_spin_drop_and_jitter(self):
        frames = 200
        qpos = np.zeros((frames, 36))
        qpos[:, 2], qpos[:, 3] = 0.75, 1.0
        qvel, time = np.zeros((frames, 35)), np.arange(frames) * 0.02
        self.assertTrue(success.safety(qpos, qvel, time)["safety_passed"])
        spin = qvel.copy()
        spin[100, 3] = np.radians(200.0)
        self.assertAlmostEqual(success.safety(qpos, spin, time)["max_gyro_deg_s"], 200.0)
        self.assertFalse(success.safety(qpos, spin, time)["safety_passed"])
        fallen = qpos.copy()
        fallen[150:, 2] = 0.3
        self.assertFalse(success.safety(fallen, qvel, time)["safety_passed"])
        shaking = qpos.copy()
        shaking[:, 7 + 3] = np.radians(4.0) * np.sin(2 * np.pi * 10.0 * time)  # 10 Hz, 4 deg at the left knee
        metrics = success.safety(shaking, None, time)  # no qvel: gyro from the orientation's finite difference
        self.assertGreater(metrics["hf_jitter_deg"], 2.0)
        self.assertEqual(metrics["max_gyro_deg_s"], 0.0)
        self.assertFalse(metrics["safety_passed"])


if __name__ == "__main__":
    unittest.main()
