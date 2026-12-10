"""Unit tests for the Robot-Dev semi-privileged primitives, storyboard extraction, and retiming."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from wbc.dev.primitives import retime_waypoints
from wbc.dev.storyboard import extract_storyboard_from_episode, storyboard_from_task_spec
from wbc.eval.spec import from_scene_spec


class RobotDevTests(unittest.TestCase):
    def test_retime_waypoints_arc_length_proportional(self):
        start = np.array([0.0, 0.0, 0.8])
        wps = [
            {"position": [0.22, 0.0, 0.8], "orientation": {"palm": "inward"}},
            {"position": [0.22, 0.44, 0.8], "orientation": {"palm": "inward"}},
        ]
        retimed = retime_waypoints(start, wps, ref_speed_m_s=0.22)
        self.assertAlmostEqual(retimed[0]["duration_s"], 1.0, places=2)
        self.assertAlmostEqual(retimed[1]["duration_s"], 2.0, places=2)

    def test_storyboard_from_task_spec_preserves_observe_and_multi_object_stages(self):
        spec = from_scene_spec(
            {
                "kind": "locomanilab",
                "benchmark_task": "IThorBedroomApproachDeskAndPutCanThenBoxedFoodInBasket_scene329",
                "task": {"instruction": "Approach the desk, put the can in the basket, then put the boxed food in the same basket."},
            }
        )
        targets = {
            "objects": {
                "basket": {"body": "basket_main", "geoms": ["basket_g0"]},
                "can": {"body": "can_main", "geoms": ["can_g0"]},
                "boxed_food": {"body": "boxed_food_main", "geoms": ["boxed_g0"]},
            }
        }
        sb = storyboard_from_task_spec(spec, targets)
        kinds = [s.kind for s in sb.stages]
        self.assertEqual(kinds.count("grasp"), 2)
        self.assertEqual(kinds.count("observe_dest"), 2)
        self.assertEqual(kinds.count("place"), 2)

    def test_extract_storyboard_from_visual_episode(self):
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td)
            (ep / "episode.json").write_text(
                json.dumps({"benchmark_task": "IThorKitchenApproachTableAndLiftApple_scene13", "instruction": "lift apple"})
            )
            events = [
                {"event": "request", "sequence": 1, "payload": {"op": "observe", "args": {}}},
                {"event": "request", "sequence": 2, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.5, 0.0], "turn_deg": 0}}}}},
                {"event": "request", "sequence": 3, "payload": {"op": "execute", "args": {"request": {"hands": {"right": {"waypoints": [{"position": [0.3, -0.1, 0.9], "duration_s": 1.0}], "grip": "power"}}}}}},
                {"event": "request", "sequence": 4, "payload": {"op": "observe", "args": {}}},
            ]
            (ep / "robot.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
            sb = extract_storyboard_from_episode(ep)
            self.assertEqual([s.kind for s in sb.stages], ["observe", "approach", "grasp", "observe_dest"])


if __name__ == "__main__":
    unittest.main()
