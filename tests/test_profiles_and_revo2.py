"""Tests for EmbodimentProfile switching, BrainCo Revo2 mounting/presets, ZED Mini camera, and reachability."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np

from wbc.core.hands import hand_grips, hand_prompt
from wbc.core.request import parse_request
from wbc.link.fingers import STATES
from wbc.robot import eye as head
from wbc.robot.hands import HANDS
from wbc.robot.model import build_model, hold_fingers, nominal_pose, set_fingers, set_robot_pose
from wbc.robot.profiles import PROFILES, apply_profile_env, get_profile


class ProfilesAndRevo2Tests(unittest.TestCase):
    def test_profiles_registry_and_env(self):
        self.assertIn("g1_revo2_zedmini", PROFILES)
        self.assertIn("g1_stock_d435_forearm", PROFILES)
        self.assertIn("g1_dex3_d455", PROFILES)
        prof = get_profile("g1_revo2_zedmini")
        self.assertEqual(prof.hand, "revo2")
        self.assertEqual(prof.camera, "zed_mini")
        self.assertTrue(prof.fixed_camera)
        env = apply_profile_env({}, prof)
        self.assertEqual(env["WBC_PROFILE"], "g1_revo2_zedmini")
        self.assertEqual(env["WBC_HAND"], "revo2")

    def test_zed_mini_extrinsics_and_fov(self):
        pos, rot = head.zed_mini_mujoco_in_torso()
        self.assertEqual(pos.shape, (3,))
        self.assertEqual(rot.shape, (3, 3))
        self.assertGreater(head.ZED_MINI_HFOV_DEG, head.D435_HFOV_DEG)
        self.assertGreater(head.ZED_MINI_FOVY_DEG, head.D435_FOVY_DEG)
        optical = head.zed_mini_optical_in_torso()
        self.assertEqual(optical.shape, (4, 4))
        # Optical +z should point forward (+x) and downward (-z) in torso_link
        forward = optical[:3, 2]
        self.assertGreater(forward[0], 0.5)
        self.assertLess(forward[2], -0.5)

    def test_revo2_planning_and_sim_models(self):
        hand = HANDS["revo2"]
        self.assertTrue(hand_grips("revo2"))
        self.assertIn("Revo2", hand_prompt("revo2"))

        # Planning model: 29 body joints only
        m_plan = build_model(hand=hand, simulate=False)
        self.assertEqual(m_plan.nu, 29)
        self.assertEqual(m_plan.njnt, 30)

        # Sim model: 29 body + 12 active hand motors + 10 coupled distal equalities
        m_sim = build_model(hand=hand, simulate=True)
        self.assertEqual(m_sim.nu, 41)
        self.assertEqual(m_sim.neq, 10)
        d_sim = mujoco.MjData(m_sim)
        set_robot_pose(m_sim, d_sim, hand.rest(nominal_pose()), hand=hand)
        hold_fingers(m_sim, d_sim, hand=hand)
        mujoco.mj_forward(m_sim, d_sim)

        # Verify named grasp presets drive coupled distal joints cleanly without NaN
        for state in ("power", "pinch", "lateral", "open"):
            set_fingers(m_sim, d_sim, "right", state, hand=hand)
            for _ in range(40):
                mujoco.mj_step(m_sim, d_sim)
            self.assertTrue(np.isfinite(d_sim.qpos).all())

        # Verify embodiment-agnostic effector geom lookup
        for mode in ("any", "palm", "finger_pad", "forearm"):
            self.assertGreater(len(hand.effector_geoms(m_sim, "right", mode)), 0)
            self.assertGreater(len(HANDS["dex3"].effector_geoms(build_model(hand=HANDS["dex3"], simulate=True), "right", mode)), 0)

    def test_named_grip_presets_in_request_schema(self):
        for state in STATES:
            req = parse_request({"hands": {"right": {"grip": state}}})
            self.assertEqual(req.grips, {"right": state})


if __name__ == "__main__":
    unittest.main()
