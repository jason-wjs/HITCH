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

    def test_close_drawer_storyboard_emits_articulate_close(self):
        spec = from_scene_spec(
            {
                "kind": "locomanilab",
                "benchmark_task": "IThorKitchenCloseDrawer_scene13",
                "task": {"instruction": "Close the open kitchen drawer."},
            }
        )
        sb = storyboard_from_task_spec(spec, {"articulated": {"type": "slide", "category": "Drawer"}})
        self.assertEqual([s.stage_id for s in sb.stages], ["approach_look_handle", "articulate_close"])
        self.assertIn("closed", sb.stages[1].notes)

    def test_expand_rejects_duplicate_ids_and_fingerprints_resume(self):
        from wbc.dev.engine import _job_fingerprint, expand_teacher_batch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tpath = root / "teacher.py"
            tpath.write_text("def run_teacher(env, spec): return {}\n")
            job = {"id": "j1", "task": "T", "teacher": str(tpath), "episode": 0, "spawn_yaw_deg": 0.0}
            with self.assertRaises(ValueError):
                expand_teacher_batch([job, dict(job)], root / "out")

            fp1 = _job_fingerprint(job)
            tpath.write_text("def run_teacher(env, spec): return {'v': 2}\n")
            fp2 = _job_fingerprint(job)
            self.assertNotEqual(fp1, fp2)

            # Cached result with matching fingerprint is resumed cleanly
            jdir = root / "out" / "jobs" / "j1"
            jdir.mkdir(parents=True)
            (jdir / "result.json").write_text(json.dumps({"id": "j1", "task": "T", "status": "ok", "fingerprint": fp2, "passed_vla": True, "wall_s": 10.0}))
            rep = expand_teacher_batch([job], root / "out", resume=True)
            self.assertEqual(rep["resumed_count"], 1)
            self.assertEqual(rep["newly_run_count"], 0)

    def test_jsonhttp_blocks_private_scene_targets_sidecar(self):
        from wbc.core.errors import WbcError
        from wbc.core.jsonhttp import JsonServer, fetch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "public.txt").write_text("ok")
            (root / "scene_targets.json").write_text('{"secret": true}')
            srv = JsonServer({}, files=root, deny_files=("scene_targets.json",)).start()
            try:
                self.assertEqual(fetch(f"{srv.url}/files/public.txt"), b"ok")
                with self.assertRaises(WbcError):
                    fetch(f"{srv.url}/files/scene_targets.json")
            finally:
                srv.close()

    def test_tabletop_pick_destination_name_sibling_geoms_and_empty_verify_guard(self):
        import mujoco

        from wbc.dev.engine import synthesize_teacher
        from wbc.eval.verifier import resolve_target_geoms
        from wbc_link_server.scenes.tabletop_pick import make_scene

        sc = make_scene(seed=0)
        self.assertTrue(sc["task_spec"]["destination"].get("name"))

        xml = """<mujoco><worldbody>
          <body name="drawer_root" pos="0 0 1">
            <body name="drawer_box"><geom name="g_box" type="box" size="0.1 0.1 0.1"/></body>
            <body name="drawer_handle"><geom name="g_handle" type="box" size="0.02 0.05 0.01"/></body>
          </body>
        </worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        g_box = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "g_box")
        g_handle = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "g_handle")
        resolved = resolve_target_geoms(m, g_box, collision_only=True)
        self.assertIn(g_box, resolved)
        self.assertIn(g_handle, resolved)

        with tempfile.TemporaryDirectory() as td, self.assertRaises(ValueError):
            synthesize_teacher("T", Path(td) / "t.py", Path(td) / "r", verify_episodes=())


if __name__ == "__main__":
    unittest.main()
