"""Adversarial unit tests for Causal-Aware Domain Randomization (visibility, sweep, verifier gates, balancing, metrics)."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from wbc.core.layout import FPS
from wbc.dev.causal_dr import (
    apply_local_spawn_offset,
    balance_mirror_episodes,
    check_landmark_visibility,
    check_spawn_collision_free,
    compute_dr_metrics,
    in_fov_bin_key,
    make_in_fov_grid_edges,
    out_of_fov_sector_key,
)
from wbc.dev.engine import CAUSAL_AUDIT_VERSION, _job_fingerprint
from wbc.dev.primitives import SemiPrivilegedEnv
from wbc.eval.spec import TaskSpec, from_scene_spec
from wbc.eval.verifier import (
    _resolve_geom_from_targets,
    _resolve_target_geom,
    evaluate_semantic_and_causal_prefix,
    resolve_target_geoms,
)

EXPANSION_V2 = Path("/home/bai/projects/junsong/HITCH/data/phase3a/expansion_v2")


def _build_minimal_robot_model() -> tuple[mujoco.MjModel, np.ndarray, int]:
    """Minimal MuJoCo model with floating pelvis + torso_link + visible tabletop target."""
    xml = """<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0"/>
    <body name="pelvis" pos="0 0 0.75">
      <freejoint name="floating_base_joint"/>
      <geom name="pelvis_geom" type="box" size="0.10 0.10 0.08" contype="0" conaffinity="0"/>
      <body name="torso_link" pos="0 0 0.35">
        <geom name="torso_geom" type="box" size="0.10 0.12 0.15" contype="0" conaffinity="0"/>
      </body>
    </body>
    <body name="target_obj" pos="1.0 0.0 0.40">
      <geom name="target_geom" type="box" size="0.10 0.10 0.10" rgba="0.8 0.1 0.1 1"/>
    </body>
  </worldbody>
</mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    tgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_geom")
    return model, data.qpos.copy(), int(tgid)


def _make_yaw_trajectory(
    model: mujoco.MjModel,
    base_qpos: np.ndarray,
    yaw_deg_series: np.ndarray,
    *,
    xy_series: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(yaw_deg_series)
    qpos_log = np.repeat(base_qpos[None], n, axis=0)
    data = mujoco.MjData(model)
    for i, ydeg in enumerate(yaw_deg_series):
        dx = float(xy_series[i, 0]) if xy_series is not None else 0.0
        dy = float(xy_series[i, 1]) if xy_series is not None else 0.0
        apply_local_spawn_offset(model, data, base_qpos, dx=dx, dy=dy, yaw_deg=float(ydeg))
        qpos_log[i] = data.qpos.copy()
    times = np.arange(n, dtype=float) / float(FPS)
    return qpos_log, times


def _write_robot_jsonl(ep_dir: Path, exec_reqs: list[tuple[dict, float]], *, include_obs_out: bool = True) -> None:
    lines = [
        json.dumps(
            {
                "event": "request",
                "sequence": 1,
                "payload": {"op": "observe", "args": {}},
            }
        ),
        json.dumps(
            {
                "event": "result",
                "sequence": 1,
                "result": {
                    "data": {
                        "tool": "observe",
                        "calls": [{"op": "observe", "result": {"observation_id": "obs-1"}}] if include_obs_out else [],
                    }
                },
            }
        ),
    ]
    for idx, (req, dur_s) in enumerate(exec_reqs, start=2):
        pid = f"plan-{idx - 1}"
        calls: list[dict] = [
            {"op": "plan", "result": {"plan_id": pid, "state": "ready", "duration_s": float(dur_s)}},
            {"op": "execute", "args": {"plan": pid}, "result": {"state": "queued"}},
            {"op": "wait", "result": {"state": "done", "progress": 1.0}},
        ]
        if include_obs_out:
            calls.append({"op": "observe", "result": {"observation_id": f"obs-{idx}"}})
        lines.append(
            json.dumps(
                {
                    "event": "request",
                    "sequence": idx,
                    "payload": {"op": "execute", "args": {"request": req, "observation_id": f"obs-{idx - 1}"}},
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "event": "result",
                    "sequence": idx,
                    "result": {"moved": True, "data": {"tool": "execute", "calls": calls}},
                }
            )
        )
    (ep_dir / "robot.jsonl").write_text("\n".join(lines) + "\n")


class _StubBroker:
    def __init__(self):
        self.finished = None
        self.provenance: dict = {}
        self.dispatched: list[dict] = []
        self._obs_counter = 0

    def set_provenance(self, **kwargs) -> None:
        self.provenance.update(kwargs)

    def dispatch(self, msg: dict) -> dict:
        self.dispatched.append(msg)
        self._obs_counter += 1
        return {
            "observation_id": f"obs-{self._obs_counter}",
            "moved": True,
            "observation": {"body": {"height_m": 0.75}, "hands": {}},
        }


class _StubOracle:
    def __init__(self, *, visible_after_turns: int, bearing_deg: float = -90.0):
        self.visible_after_turns = int(visible_after_turns)
        self.bearing_deg = float(bearing_deg)
        self.turns_executed = 0
        self.geometry_queries = 0
        self.visibility_queries = 0

    def check_benchmark_terminal(self):
        return None

    def query_landmark_visibility(self, role: str, *, mode: str = "target", **kwargs) -> dict:
        self.visibility_queries += 1
        vis = self.turns_executed >= self.visible_after_turns
        return {
            "visible": vis,
            "mode": mode,
            "bearing_deg": 0.0 if vis else self.bearing_deg,
            "dist_xy_m": 1.0,
            "unocc_pts": 10 if vis else 0,
            "est_px": 500.0 if vis else 0.0,
            "valid_depth_ratio": 1.0,
        }

    def query_visibility(self, role: str, **kwargs) -> dict:
        return self.query_landmark_visibility(role, mode="target")

    def query_object_geometry(self, role: str, *, obs_height_m=None) -> dict:
        self.geometry_queries += 1
        return {
            "center_obs": [0.48, 0.0, 0.85],
            "dist_xy_m": 0.48,
            "bearing_deg": 0.0,
        }


class CausalDRTests(unittest.TestCase):
    def test_1_wrong_way_turn_physics_dyaw_and_blind_translation_rejected(self):
        model, base_qpos, tgid = _build_minimal_robot_model()
        data = mujoco.MjData(model)
        spec = TaskSpec(task_id="T_sweep", lmc={}, instruction="walk to target", objects={"target": "target_geom"}, goal={})

        # A) Wrong-way physics turn (-90 -> 0 via -90 deg when sweep_dir=+1) + wrong-way request turn_deg=-45
        yaws_wrong = np.concatenate([np.linspace(90.0, 0.0, 100), np.zeros(150)])
        q_log, times = _make_yaw_trajectory(model, base_qpos, yaws_wrong)
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(ep_dir, [({"walk": {"target": [0.0, 0.0], "turn_deg": -45}}, 2.0)])
            _v_sem, v_cau = evaluate_semantic_and_causal_prefix(
                model, data, q_log, times, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_dir
            )
            self.assertFalse(v_cau["passed"], v_cau)
            self.assertIn("v_causal:physics_wrong_way_turn", v_cau["violations"])
            self.assertIn("v_causal:privileged_turn_direction", v_cau["violations"])
            self.assertEqual(v_cau["observed_turn_dir"], -1)
            self.assertTrue(v_cau["sign_matches_oracle_bearing"])

        # B) Blind walk.target=[0.4, 0.3] with turn_deg=0 rejected (both request and physics translation)
        yaws_blind = np.full(150, 90.0)
        xy_move = np.column_stack([np.linspace(0.0, 0.4, 150), np.linspace(0.0, 0.3, 150)])
        q_log_t, times_t = _make_yaw_trajectory(model, base_qpos, yaws_blind, xy_series=xy_move)
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(ep_dir, [({"walk": {"target": [0.4, 0.3], "turn_deg": 0}}, 2.0)])
            _v_sem, v_cau = evaluate_semantic_and_causal_prefix(
                model, data, q_log_t, times_t, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_dir
            )
            self.assertFalse(v_cau["passed"], v_cau)
            self.assertIn("v_causal:blind_translation_before_lockon", v_cau["violations"])
            self.assertEqual(v_cau["first_walk_target"], [0.4, 0.3])

    def test_2_monotone_long_arc_sweep_ratio_threshold(self):
        model, base_qpos, tgid = _build_minimal_robot_model()
        data = mujoco.MjData(model)
        spec = TaskSpec(task_id="T_sweep", lmc={}, instruction="walk to target", objects={"target": "target_geom"}, goal={})

        # Start at yaw=+90 (target at -90 deg bearing), sweep monotonically CCW (+1) by +270 deg to yaw=+360 (0 deg)
        # Case A: 4.0 s sweep + 6.0 s visible post-lockon -> pre_lockon_ratio ~ 0.36 <= 0.55 -> PASS
        yaws_ok = np.concatenate([np.linspace(90.0, 360.0, 200), np.full(300, 360.0)])
        q_ok, t_ok = _make_yaw_trajectory(model, base_qpos, yaws_ok)
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(
                ep_dir,
                [
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 45}}, 0.7),
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 45}}, 0.7),
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 45}}, 0.7),
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 45}}, 0.7),
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 45}}, 0.7),
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 45}}, 0.7),
                ],
            )
            _v_sem, v_cau_ok = evaluate_semantic_and_causal_prefix(
                model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_dir
            )
            self.assertTrue(v_cau_ok["passed"], v_cau_ok)
            self.assertEqual(v_cau_ok["observed_turn_dir"], 1)
            self.assertLessEqual(v_cau_ok["pre_lockon_ratio"], 0.55)

        # Case B: 4.0 s sweep + 1.0 s visible post-lockon -> pre_lockon_ratio > 0.55 -> FAIL
        yaws_slow = np.concatenate([np.linspace(90.0, 360.0, 200), np.full(50, 360.0)])
        q_slow, t_slow = _make_yaw_trajectory(model, base_qpos, yaws_slow)
        _v_sem, v_cau_slow = evaluate_semantic_and_causal_prefix(
            model, data, q_slow, t_slow, tgid, {tgid}, "zed_mini", spec
        )
        self.assertFalse(v_cau_slow["passed"], v_cau_slow)
        self.assertIn("v_causal:excessive_pre_lockon_ratio", v_cau_slow["violations"])
        self.assertGreater(v_cau_slow["pre_lockon_ratio"], 0.55)

    def test_3_in_front_of_you_semantic_and_in_fov_started_blind_rejected(self):
        model, base_qpos, tgid = _build_minimal_robot_model()
        data = mujoco.MjData(model)

        # Unlisted task with "in front of you" defaults max_initial_bearing_deg=25.0 and allow_out_of_fov_sweep=False
        spec_front = from_scene_spec(
            {
                "kind": "locomanilab",
                "benchmark_task": "CustomUnlistedFrontTask",
                "task": {"instruction": "Close the box in front of you"},
            }
        )
        self.assertEqual(spec_front.dr_policy["max_initial_bearing_deg"], 25.0)
        self.assertFalse(spec_front.dr_policy["allow_out_of_fov_sweep"])

        # yaw=-35 -> bearing=+35 deg > 25 deg -> v_semantic fails
        q_rot, t_rot = _make_yaw_trajectory(model, base_qpos, np.full(50, -35.0))
        v_sem, _v_cau = evaluate_semantic_and_causal_prefix(
            model, data, q_rot, t_rot, tgid, {tgid}, "zed_mini", spec_front
        )
        self.assertFalse(v_sem["passed"], v_sem)
        self.assertIn("v_semantic:initial_bearing_or_visibility_exceeded", v_sem["violations"])

        # dr_mode="in_fov" started blind (yaw=120) -> v_semantic fails
        spec_open = TaskSpec(task_id="T_open", lmc={}, instruction="walk to target", objects={"target": "target_geom"}, goal={})
        q_blind, t_blind = _make_yaw_trajectory(model, base_qpos, np.full(50, 120.0))
        v_sem_b, _ = evaluate_semantic_and_causal_prefix(
            model, data, q_blind, t_blind, tgid, {tgid}, "zed_mini", spec_open, ep_meta={"dr_mode": "in_fov"}
        )
        self.assertFalse(v_sem_b["passed"], v_sem_b)
        self.assertIn("v_semantic:in_fov_mode_started_blind", v_sem_b["violations"])

    def test_4_semi_privileged_env_visual_sweep_and_disallowed_guard(self):
        # A) allow_out_of_fov_sweep=True sweeps strictly in sweep_dir=+1 without querying geometry while blind
        broker = _StubBroker()
        oracle = _StubOracle(visible_after_turns=3, bearing_deg=-90.0)
        orig_dispatch = broker.dispatch

        def _counting_dispatch(msg: dict) -> dict:
            if msg.get("op") == "execute":
                oracle.turns_executed += 1
                self.assertEqual(oracle.geometry_queries, 0, "must not read geometry while blind")
            return orig_dispatch(msg)

        broker.dispatch = _counting_dispatch  # type: ignore[method-assign]
        env = SemiPrivilegedEnv(broker, oracle, sweep_dir=1, allow_out_of_fov_sweep=True)
        res = env.approach_and_look("target", stand_dist=0.50, max_steps=3)
        self.assertTrue(res["ok"], res)
        exec_msgs = [m for m in broker.dispatched if m.get("op") == "execute"]
        self.assertEqual(len(exec_msgs), 3)
        for m in exec_msgs:
            walk = m["args"]["request"]["walk"]
            self.assertEqual(walk["target"], [0.0, 0.0])
            self.assertEqual(walk["turn_deg"], 40)

        # B) allow_out_of_fov_sweep=False returns immediately without calling execute
        broker2 = _StubBroker()
        oracle2 = _StubOracle(visible_after_turns=5, bearing_deg=-90.0)
        env2 = SemiPrivilegedEnv(broker2, oracle2, sweep_dir=1, allow_out_of_fov_sweep=False)
        res2 = env2.approach_and_look("target", stand_dist=0.50, max_steps=3)
        self.assertFalse(res2["ok"])
        self.assertEqual(res2["reason"], "landmark_out_of_fov_disallowed")
        exec_msgs2 = [m for m in broker2.dispatched if m.get("op") == "execute"]
        self.assertEqual(len(exec_msgs2), 0)
        self.assertEqual(oracle2.geometry_queries, 0)

    def test_5_job_fingerprint_reflects_dr_fields(self):
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td) / "teacher.py"
            tpath.write_text("def run_teacher(env, spec): return {}\n")
            base = {"id": "j0", "task": "T2", "teacher": str(tpath), "episode": 0, "spawn_yaw_deg": 0.0}
            fp_base = _job_fingerprint(base)
            for field, val in (
                ("spawn_dx", 0.15),
                ("spawn_dy", -0.10),
                ("dr_mode", "in_fov"),
                ("sweep_dir", -1),
                ("ignore_step_budget", True),
            ):
                mut = {**base, field: val}
                self.assertNotEqual(fp_base, _job_fingerprint(mut), f"fingerprint did not change for {field}")

    def test_6_balance_mirror_episodes_and_exact_cvc_h_norm(self):
        results = [
            # Non-out_of_fov in_fov episodes across 4 valid bins (counts: 2, 1, 1, 0 -> covered=3/4=0.75)
            {"id": "a1", "task": "T2", "dr_mode": "in_fov", "dr_bin": "b0", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True, "wall_s": 20.0},
            {"id": "a2", "task": "T2", "dr_mode": "in_fov", "dr_bin": "b0", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True, "wall_s": 30.0},
            {"id": "a3", "task": "T2", "dr_mode": "in_fov", "dr_bin": "b1", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True, "wall_s": 25.0},
            {"id": "a4", "task": "T2", "dr_mode": "in_fov", "dr_bin": "b2", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True, "wall_s": 25.0},
            # Unbalanced out_of_fov passed episodes in abs_55_75: 3 short, 1 long -> balanced keeps 1 short + 1 long
            {"id": "o_s1", "task": "T2", "dr_mode": "out_of_fov", "dr_bin": "[55,75]", "mirror_abs_band": "abs_55_75", "arc_side": "short", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True, "started_out_of_fov": True, "observed_turn_dir": 1, "sweep_dir": 1, "initial_bearing_deg": 65.0, "pre_lockon_ratio": 0.2},
            {"id": "o_s2", "task": "T2", "dr_mode": "out_of_fov", "dr_bin": "[55,75]", "mirror_abs_band": "abs_55_75", "arc_side": "short", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True, "started_out_of_fov": True, "observed_turn_dir": 1, "sweep_dir": 1, "initial_bearing_deg": 60.0, "pre_lockon_ratio": 0.25},
            {"id": "o_s3", "task": "T2", "dr_mode": "out_of_fov", "dr_bin": "[55,75]", "mirror_abs_band": "abs_55_75", "arc_side": "short", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True, "started_out_of_fov": True, "observed_turn_dir": 1, "sweep_dir": 1, "initial_bearing_deg": 70.0, "pre_lockon_ratio": 0.3},
            {"id": "o_l1", "task": "T2", "dr_mode": "out_of_fov", "dr_bin": "[-75,-55]", "mirror_abs_band": "abs_55_75", "arc_side": "long", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True, "started_out_of_fov": True, "observed_turn_dir": 1, "sweep_dir": 1, "initial_bearing_deg": -65.0, "pre_lockon_ratio": 0.45},
            {"id": "o_l2", "task": "T2", "dr_mode": "out_of_fov", "dr_bin": "[-75,-55]", "mirror_abs_band": "abs_55_75", "arc_side": "long", "passed_vla": False, "v_semantic_passed": True, "v_causal_passed": True, "started_out_of_fov": True, "observed_turn_dir": 1, "sweep_dir": 1, "initial_bearing_deg": -60.0, "pre_lockon_ratio": 0.50, "failure_reasons": ["v1:goal_native_benchmark_failed"]},
        ]

        balanced = balance_mirror_episodes(results)
        bal_ids = [r["id"] for r in balanced]
        self.assertEqual(bal_ids, ["a1", "a2", "a3", "a4", "o_l1", "o_s1"])

        valid_bins = {"T2": {"in_fov": ["b0", "b1", "b2", "b3"], "out_of_fov": ["[-75,-55]", "[55,75]"]}}
        m = compute_dr_metrics(results, valid_bins_by_task=valid_bins, min_per_bin=1)
        self.assertAlmostEqual(m["CVC"]["in_fov"], 0.75, places=4)
        self.assertAlmostEqual(m["CVC"]["out_of_fov"], 1.0, places=4)
        # Exact H_norm for counts [2, 1, 1, 0] over K=4: -(0.5 ln 0.5 + 0.25 ln 0.25 + 0.25 ln 0.25) / ln 4 = 0.75
        expected_h = (-(0.5 * math.log(0.5) + 0.25 * math.log(0.25) + 0.25 * math.log(0.25))) / math.log(4)
        self.assertAlmostEqual(m["H_norm"], expected_h, places=4)
        self.assertAlmostEqual(m["CLR"], 0.0, places=4)
        self.assertAlmostEqual(m["SCR"], 1.0, places=4)
        self.assertAlmostEqual(m["sweep_dir_constancy"], 1.0, places=4)
        self.assertAlmostEqual(m["raw_out_of_fov_oracle_sign_rate"], 3 / 5, places=4)
        self.assertEqual(
            m["out_of_fov"]["mirror_passed_counts"],
            {"short": 3, "long": 1, "matched_reset_pairs": 0, "equal_count_per_band_pairs": 1},
        )

        # Grid helper sanity checks
        edges = make_in_fov_grid_edges({"in_fov_dx_range": [-0.2, 0.2], "in_fov_dy_range": [-0.2, 0.2]}, dx_bins=2, dy_bins=2, bearing_bins=2)
        self.assertEqual(in_fov_bin_key(-0.1, 0.1, 10.0, edges), "dx0_dy1_b1")
        self.assertIsNone(in_fov_bin_key(0.5, 0.0, 0.0, edges))
        self.assertEqual(out_of_fov_sector_key(-65.0, [[-75, -55], [55, 75]]), ("[-75,-55]", "abs_55_75"))

    @unittest.skipUnless(EXPANSION_V2.is_dir(), "expansion_v2 data directory not present")
    def test_7_real_scene_xml_visibility_and_collision_free(self):
        jobs_dir = EXPANSION_V2 / "jobs"

        def _load_job(job_id: str):
            res = json.loads((jobs_dir / job_id / "result.json").read_text())
            sim_dir = Path(res["sim_dir"])
            spec = from_scene_spec(json.loads((sim_dir / "scene_spec.json").read_text()))
            targets = json.loads((sim_dir / "scene_targets.json").read_text())
            m = mujoco.MjModel.from_xml_path(str(sim_dir / "scene.xml"))
            d = mujoco.MjData(m)
            q0 = np.load(sim_dir / "physics_0000.npz", allow_pickle=False)["qpos"][0].copy()
            tname = spec.objects.get("target", "")
            tgid = _resolve_geom_from_targets(m, targets, tname) or _resolve_target_geom(m, tname)
            tset = set(resolve_target_geoms(m, tgid, targets, tname))
            return m, d, q0, tgid, tset, spec

        # Nominal yaw=0 collision-free across T1, T2, T3, T6
        for jid in ("t1_ep00_yaw+0", "t2_ep00_yaw+0", "t3_ep00_yaw+0", "t6_ep00_yaw+0"):
            m, d, q0, _tgid, _tset, _spec = _load_job(jid)
            apply_local_spawn_offset(m, d, q0)
            self.assertTrue(check_spawn_collision_free(m, d), f"nominal {jid} flagged colliding")

        # T1 support_footprint: 0, +30, -30 True; -45, -60, +90 False
        m1, d1, q1, tg1, ts1, spec1 = _load_job("t1_ep00_yaw+0")
        self.assertEqual(spec1.dr_policy["approach_landmark"], "support_footprint")
        for y in (0, 30, -30):
            apply_local_spawn_offset(m1, d1, q1, yaw_deg=y)
            v = check_landmark_visibility(m1, d1, tg1, ts1, "zed_mini", mode="support_footprint")
            self.assertTrue(v["visible"], f"T1 support_footprint expected True at yaw={y}: {v}")
        for y in (-45, -60, 90):
            apply_local_spawn_offset(m1, d1, q1, yaw_deg=y)
            v = check_landmark_visibility(m1, d1, tg1, ts1, "zed_mini", mode="support_footprint")
            self.assertFalse(v["visible"], f"T1 support_footprint expected False at yaw={y}: {v}")

        # T2 target: 0, +30, -30 True; +60, -60, +120 False
        m2, d2, q2, tg2, ts2, _spec2 = _load_job("t2_ep00_yaw+0")
        for y in (0, 30, -30):
            apply_local_spawn_offset(m2, d2, q2, yaw_deg=y)
            v = check_landmark_visibility(m2, d2, tg2, ts2, "zed_mini", mode="target")
            self.assertTrue(v["visible"], f"T2 target expected True at yaw={y}: {v}")
        for y in (60, -60, 120):
            apply_local_spawn_offset(m2, d2, q2, yaw_deg=y)
            v = check_landmark_visibility(m2, d2, tg2, ts2, "zed_mini", mode="target")
            self.assertFalse(v["visible"], f"T2 target expected False at yaw={y}: {v}")

    def test_8_astra_review_p1_p2_regressions(self):
        import importlib.util

        model, base_qpos, tgid = _build_minimal_robot_model()
        data = mujoco.MjData(model)
        spec = TaskSpec(task_id="T_sweep", lmc={}, instruction="walk to target", objects={"target": "target_geom"}, goal={})

        # P1-1: Conflicting ep_meta["sweep_dir"]=-1 cannot override task policy sweep_dir=+1
        yaws_wrong = np.concatenate([np.linspace(90.0, 0.0, 100), np.zeros(150)])
        q_w, t_w = _make_yaw_trajectory(model, base_qpos, yaws_wrong)
        _, v_cau_conf = evaluate_semantic_and_causal_prefix(
            model, data, q_w, t_w, tgid, {tgid}, "zed_mini", spec, ep_meta={"sweep_dir": -1}
        )
        self.assertFalse(v_cau_conf["passed"])
        self.assertIn("v_causal:conflicting_sweep_dir", v_cau_conf["violations"])
        self.assertIn("v_causal:physics_wrong_way_turn", v_cau_conf["violations"])
        # Metric sweep_dir_constancy ignores per-row sweep_dir tampering
        m_conf = compute_dr_metrics(
            [
                {
                    "id": "r1",
                    "task": "T_sweep",
                    "dr_mode": "out_of_fov",
                    "passed_vla_pre_causal": True,
                    "passed_vla": False,
                    "v_semantic_passed": True,
                    "v_causal_passed": False,
                    "started_out_of_fov": True,
                    "observed_turn_dir": -1,
                    "sweep_dir": -1,
                    "initial_bearing_deg": -90.0,
                }
            ],
            sweep_dir_by_task={"T_sweep": 1},
        )
        self.assertEqual(m_conf["sweep_dir_constancy"], 0.0)
        self.assertEqual(m_conf["CLR"], 1.0)
        self.assertIsNone(m_conf["CLR_post_gate"])
        self.assertEqual(m_conf["total_passed_pre_gate"], 1)
        self.assertEqual(m_conf["total_passed_vla"], 0)

        # P1-2: Redacted blind failure returns omit bearing_deg / dist_xy_m
        broker = _StubBroker()
        oracle = _StubOracle(visible_after_turns=99, bearing_deg=-77.0)
        env = SemiPrivilegedEnv(broker, oracle, sweep_dir=1, allow_out_of_fov_sweep=False)
        out_blind = env.approach_and_look("target", stand_dist=0.5, max_steps=2)
        self.assertFalse(out_blind["ok"])
        self.assertNotIn("bearing_deg", out_blind["visibility"])
        self.assertNotIn("dist_xy_m", out_blind["visibility"])

        # P1-3: Tiny post 32 cm beside target does NOT count as visible support_footprint
        post_xml = """<mujoco><worldbody>
          <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0"/>
          <body name="pelvis" pos="0 0 0.75">
            <freejoint name="floating_base_joint"/>
            <geom name="p_g" type="box" size="0.1 0.1 0.08" contype="0" conaffinity="0"/>
            <body name="torso_link" pos="0 0 0.35">
              <geom name="t_g" type="box" size="0.1 0.1 0.1" contype="0" conaffinity="0"/>
            </body>
          </body>
          <body name="target_obj" pos="1.5 0.0 0.90">
            <freejoint name="t_free"/>
            <geom name="target_geom" type="sphere" size="0.03"/>
          </body>
          <geom name="tiny_post" type="box" size="0.008 0.008 0.05" pos="1.5 0.32 0.35"/>
        </worldbody></mujoco>"""
        mp = mujoco.MjModel.from_xml_string(post_xml)
        dp = mujoco.MjData(mp)
        mujoco.mj_forward(mp, dp)
        ptg = int(mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_GEOM, "target_geom"))
        vp = check_landmark_visibility(mp, dp, ptg, {ptg}, "zed_mini", mode="support_footprint")
        self.assertFalse(vp["visible"], vp)

        # P1-4: Gradual wrong-way turn (~10 deg/s, < 5 deg per 0.5 s window) AND 9 cm blind walk.target rejected
        yaws_grad = np.concatenate([np.linspace(90.0, 40.0, 250), np.full(250, 0.0)])
        q_g, t_g = _make_yaw_trajectory(model, base_qpos, yaws_grad)
        _, v_g = evaluate_semantic_and_causal_prefix(model, data, q_g, t_g, tgid, {tgid}, "zed_mini", spec)
        self.assertFalse(v_g["passed"])
        self.assertIn("v_causal:physics_wrong_way_turn", v_g["violations"])

        yaws_ok = np.concatenate([np.linspace(90.0, 360.0, 150), np.full(300, 360.0)])
        q_ok, t_ok = _make_yaw_trajectory(model, base_qpos, yaws_ok)
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(ep_dir, [({"walk": {"target": [0.09, 0.0], "turn_deg": 40}}, 1.5)])
            _, v_9cm = evaluate_semantic_and_causal_prefix(
                model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_dir, ep_meta={"obs_frames": {"obs-1": 0}}
            )
            self.assertFalse(v_9cm["passed"])
            self.assertIn("v_causal:blind_translation_before_lockon", v_9cm["violations"])

        # P1-5: Stationary blind trace with no lock-on AND stalled clock with moving pose rejected
        q_stat, t_stat = _make_yaw_trajectory(model, base_qpos, np.full(150, 120.0))
        _, v_stat = evaluate_semantic_and_causal_prefix(model, data, q_stat, t_stat, tgid, {tgid}, "zed_mini", spec)
        self.assertFalse(v_stat["passed"])
        self.assertIn("v_causal:no_landmark_lockon", v_stat["violations"])

        t_zero = np.zeros_like(t_ok)
        _, v_clk = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_zero, tgid, {tgid}, "zed_mini", spec)
        self.assertFalse(v_clk["passed"])
        self.assertIn("v_causal:stalled_or_nonmonotonic_clock", v_clk["violations"])

        # P1-6: Transient visible physics frame does not excuse blind execute issued from obs-2
        yaws_flash = np.concatenate([np.full(20, 120.0), np.full(5, 0.0), np.full(25, 120.0), np.linspace(120.0, 360.0, 100), np.full(250, 360.0)])
        q_fl, t_fl = _make_yaw_trajectory(model, base_qpos, yaws_flash)
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(
                ep_dir,
                [
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, 0.5),
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": -40}}, 0.5),
                ],
            )
            _, v_fl = evaluate_semantic_and_causal_prefix(
                model,
                data,
                q_fl,
                t_fl,
                tgid,
                {tgid},
                "zed_mini",
                spec,
                episode_dir=ep_dir,
                ep_meta={"obs_frames": {"obs-1": 0, "obs-2": 30}},
            )
            self.assertFalse(v_fl["passed"])
            self.assertIn("v_causal:privileged_turn_direction", v_fl["violations"])

        # P1-7: out_of_fov mode started visible rejected
        q_vis, t_vis = _make_yaw_trajectory(model, base_qpos, np.zeros(50))
        v_sem_oof, _ = evaluate_semantic_and_causal_prefix(
            model, data, q_vis, t_vis, tgid, {tgid}, "zed_mini", spec, ep_meta={"dr_mode": "out_of_fov"}
        )
        self.assertFalse(v_sem_oof["passed"])
        self.assertIn("v_semantic:out_of_fov_mode_started_visible", v_sem_oof["violations"])

        # P1-9: Export split validator rejects episode >= 80 or missing
        mod_spec = importlib.util.spec_from_file_location("causal_dr_eval", Path(__file__).resolve().parents[1] / "scripts" / "causal_dr_eval.py")
        assert mod_spec is not None and mod_spec.loader is not None
        cde = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(cde)
        with self.assertRaises(ValueError):
            cde._validate_train_split_episodes([{"id": "bad", "episode": 80}])
        with self.assertRaises(ValueError):
            cde._validate_train_split_episodes([{"id": "missing"}])
        cde._validate_train_split_episodes([{"id": "ok", "episode": 79}])

        # P1-10: Resume reapplies updated passthrough DR accounting labels
        from wbc.dev.engine import expand_teacher_batch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tpath = root / "t.py"
            tpath.write_text("def run_teacher(env, spec): return {}\n")
            job = {"id": "j1", "task": "T2", "teacher": str(tpath), "episode": 0, "dr_bin": "new_bin", "arc_side": "long"}
            fp = _job_fingerprint(job)
            jdir = root / "out" / "jobs" / "j1"
            jdir.mkdir(parents=True)
            (jdir / "result.json").write_text(
                json.dumps(
                    {
                        "id": "j1",
                        "task": "T2",
                        "status": "ok",
                        "fingerprint": fp,
                        "causal_audit_version": CAUSAL_AUDIT_VERSION,
                        "passed_vla": True,
                        "dr_bin": "old_bin",
                        "mirror_group": "stale",
                    }
                )
            )
            rep = expand_teacher_batch([job], root / "out", resume=True)
            row0 = rep["results"][0]
            self.assertEqual(row0["dr_bin"], "new_bin")
            self.assertEqual(row0["arc_side"], "long")
            self.assertNotIn("mirror_group", row0)

        # P2-1: Non-pelvis floating_base_joint body detected; unresolved body fails closed
        rb_xml = """<mujoco><worldbody>
          <body name="robot_base" pos="0 0 0.5">
            <freejoint name="floating_base_joint"/>
            <geom name="rb_g" type="box" size="0.2 0.2 0.2"/>
          </body>
          <geom name="wall" type="box" size="0.2 0.2 0.2" pos="0.1 0 0.5"/>
        </worldbody></mujoco>"""
        mrb = mujoco.MjModel.from_xml_string(rb_xml)
        drb = mujoco.MjData(mrb)
        mujoco.mj_forward(mrb, drb)
        self.assertFalse(check_spawn_collision_free(mrb, drb))

        empty_xml = """<mujoco><worldbody><geom name="wall" type="box" size="0.2 0.2 0.2"/></worldbody></mujoco>"""
        me = mujoco.MjModel.from_xml_string(empty_xml)
        de = mujoco.MjData(me)
        mujoco.mj_forward(me, de)
        with self.assertRaises(ValueError):
            check_spawn_collision_free(me, de)

    def test_9_astra_v2_recheck_regressions(self):
        import argparse
        import importlib.util
        from unittest import mock

        from wbc.dev.causal_dr import parse_strict_sweep_dir, sample_causal_dr_from_model

        model, base_qpos, tgid = _build_minimal_robot_model()
        data = mujoco.MjData(model)
        spec = TaskSpec(task_id="T_sweep", lmc={}, instruction="walk to target", objects={"target": "target_geom"}, goal={})

        # P1-1: Reject non-integer floats and booleans for sweep_dir before coercion
        for bad_sd in (1.9, -1.0, True, False, 0, "1"):
            with self.assertRaises(ValueError):
                parse_strict_sweep_dir(bad_sd, allow_none=False)
            with self.assertRaises(ValueError):
                _job_fingerprint({"id": "j", "task": "T", "teacher": "t.py", "sweep_dir": bad_sd})
        q_vis, t_vis = _make_yaw_trajectory(model, base_qpos, np.zeros(20))
        _, vc_float = evaluate_semantic_and_causal_prefix(
            model, data, q_vis, t_vis, tgid, {tgid}, "zed_mini", spec, ep_meta={"sweep_dir": 1.9}
        )
        self.assertFalse(vc_float["passed"])
        self.assertIn("v_causal:conflicting_sweep_dir", vc_float["violations"])

        # P1-3: Support hit strictly beyond 0.38 m footprint radius (e.g. 0.40 m) must be rejected
        ring_xml = """<mujoco><worldbody>
          <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0"/>
          <body name="pelvis" pos="0 0 0.75">
            <freejoint name="floating_base_joint"/>
            <geom name="p_g" type="box" size="0.1 0.1 0.08" contype="0" conaffinity="0"/>
            <body name="torso_link" pos="0 0 0.35">
              <geom name="t_g" type="box" size="0.1 0.1 0.1" contype="0" conaffinity="0"/>
            </body>
          </body>
          <body name="target_obj" pos="1.4 0.0 0.90">
            <freejoint name="t_free"/>
            <geom name="target_geom" type="sphere" size="0.03"/>
          </body>
          <geom name="near_occluder" type="box" size="0.39 0.39 0.45" pos="1.4 0.0 0.45"/>
          <geom name="wide_support" type="box" size="0.50 0.50 0.40" pos="1.4 0.0 0.40"/>
        </worldbody></mujoco>"""
        mr = mujoco.MjModel.from_xml_string(ring_xml)
        dr = mujoco.MjData(mr)
        mujoco.mj_forward(mr, dr)
        rtg = int(mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_GEOM, "target_geom"))
        wide_gid = int(mujoco.mj_name2id(mr, mujoco.mjtObj.mjOBJ_GEOM, "wide_support"))
        vr = check_landmark_visibility(mr, dr, rtg, {rtg}, "zed_mini", mode="support_footprint", col_gids_cache={wide_gid})
        self.assertFalse(vr["visible"], vr)

        # P1-4: Blind explicit walk.footsteps rejected
        yaws_ok = np.concatenate([np.linspace(90.0, 360.0, 150), np.full(300, 360.0)])
        q_ok, t_ok = _make_yaw_trajectory(model, base_qpos, yaws_ok)
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(
                ep_dir,
                [({"walk": {"footsteps": [{"foot": "left", "xy": [0.11, 0.1], "root_yaw_deg": -10}]}}, 1.0)],
            )
            _, v_fs = evaluate_semantic_and_causal_prefix(
                model,
                data,
                q_ok,
                t_ok,
                tgid,
                {tgid},
                "zed_mini",
                spec,
                episode_dir=ep_dir,
                ep_meta={"obs_frames": {"obs-1": 0, "obs-2": 200}},
            )
            self.assertFalse(v_fs["passed"])
            self.assertIn("v_causal:blind_footsteps_before_lockon", v_fs["violations"])
            self.assertIn("v_causal:privileged_turn_direction", v_fs["violations"])

        # P1-5: Only two blind observations fail despite transient visible physics frame; backward/negative clock fails
        yaws_flash = np.concatenate([np.full(20, 120.0), np.full(10, 0.0), np.full(70, 120.0)])
        q_fl, t_fl = _make_yaw_trajectory(model, base_qpos, yaws_flash)
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(ep_dir, [({"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, 1.0)])
            _, v_nolock = evaluate_semantic_and_causal_prefix(
                model,
                data,
                q_fl,
                t_fl,
                tgid,
                {tgid},
                "zed_mini",
                spec,
                episode_dir=ep_dir,
                ep_meta={"obs_frames": {"obs-1": 0, "obs-2": 80}},
            )
            self.assertFalse(v_nolock["passed"])
            self.assertIn("v_causal:no_landmark_lockon", v_nolock["violations"])

        t_back = t_ok.copy()
        q_back = q_ok.copy()
        q_back[10] = q_back[9]
        t_back[10] = t_back[9] - 0.02
        _, v_back = evaluate_semantic_and_causal_prefix(model, data, q_back, t_back, tgid, {tgid}, "zed_mini", spec)
        self.assertFalse(v_back["passed"])
        self.assertIn("v_causal:stalled_or_nonmonotonic_clock", v_back["violations"])

        t_neg = t_ok - 0.5
        _, v_neg = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_neg, tgid, {tgid}, "zed_mini", spec)
        self.assertFalse(v_neg["passed"])
        self.assertIn("v_causal:stalled_or_nonmonotonic_clock", v_neg["violations"])

        # P1-6: Blind torso yaw rejected; refused 8s plan and grip call under legacy timing rejected; broker obs_frame wins
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(ep_dir, [({"torso": {"pitch_deg": 0, "yaw_deg": -30}}, 1.0)])
            _, v_torso = evaluate_semantic_and_causal_prefix(
                model,
                data,
                q_ok,
                t_ok,
                tgid,
                {tgid},
                "zed_mini",
                spec,
                episode_dir=ep_dir,
                ep_meta={"obs_frames": {"obs-1": 0, "obs-2": 200}},
            )
            self.assertFalse(v_torso["passed"])
            self.assertIn("v_causal:privileged_turn_direction", v_torso["violations"])

        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            lines = [
                json.dumps({"event": "request", "sequence": 1, "payload": {"op": "observe", "args": {}}}),
                json.dumps({"event": "result", "sequence": 1, "result": {"data": {"calls": []}}}),
                json.dumps({"event": "request", "sequence": 2, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, "observation_id": "obs-1"}}}),
                json.dumps({"event": "result", "sequence": 2, "result": {"moved": False, "data": {"refused": True, "calls": [{"op": "plan", "result": {"plan_id": "p1", "state": "rejected", "duration_s": 8.0}}]}}}),
                json.dumps({"event": "request", "sequence": 3, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": -40}}, "observation_id": "obs-1"}}}),
                json.dumps({"event": "result", "sequence": 3, "result": {"moved": True, "data": {"calls": [{"op": "plan", "result": {"plan_id": "p2", "state": "ready", "duration_s": 1.0}}, {"op": "execute", "args": {"plan": "p2"}, "result": {"run_id": "r2", "state": "queued"}}, {"op": "wait", "args": {"run": "r2"}, "result": {"run_id": "r2", "state": "done", "progress": 1.0}}]}}}),
            ]
            (ep_dir / "robot.jsonl").write_text("\n".join(lines) + "\n")
            _, v_ref = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_dir)
            self.assertFalse(v_ref["passed"])
            self.assertIn("v_causal:privileged_turn_direction", v_ref["violations"])

        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            lines = [
                json.dumps({"event": "request", "sequence": 1, "payload": {"op": "observe", "args": {}}}),
                json.dumps({"event": "result", "sequence": 1, "observation_id": "obs-1", "obs_frame": 0, "obs_time": 0.0, "result": {"data": {"calls": []}}}),
                json.dumps({"event": "request", "sequence": 2, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": -40}}, "observation_id": "obs-1"}}}),
                json.dumps({"event": "result", "sequence": 2, "observation_id": "obs-2", "obs_frame": 200, "obs_time": 4.0, "result": {"moved": True, "data": {"calls": []}}}),
            ]
            (ep_dir / "robot.jsonl").write_text("\n".join(lines) + "\n")
            _, v_brk = evaluate_semantic_and_causal_prefix(
                model,
                data,
                q_ok,
                t_ok,
                tgid,
                {tgid},
                "zed_mini",
                spec,
                episode_dir=ep_dir,
                ep_meta={"obs_frames": {"obs-1": 200, "obs-2": 200}},
            )
            self.assertFalse(v_brk["passed"])
            self.assertIn("v_causal:privileged_turn_direction", v_brk["violations"])

        # Add-P1-2: Post-lock-on occlusion does not retroactively fail causal prefix
        yaws_occ = np.concatenate([np.linspace(90.0, 360.0, 120), np.full(120, 360.0), np.full(160, 180.0)])
        q_occ, t_occ = _make_yaw_trajectory(model, base_qpos, yaws_occ)
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(
                ep_dir,
                [
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, 2.4),
                    ({"walk": {"target": [0.5, 0.0], "turn_deg": -20}}, 2.4),
                    ({"walk": {"target": [0.2, 0.1], "turn_deg": -35}}, 2.0),
                ],
            )
            _, v_occ = evaluate_semantic_and_causal_prefix(
                model,
                data,
                q_occ,
                t_occ,
                tgid,
                {tgid},
                "zed_mini",
                spec,
                episode_dir=ep_dir,
                ep_meta={"obs_frames": {"obs-1": 0, "obs-2": 150, "obs-3": 300, "obs-4": 399}},
            )
            self.assertTrue(v_occ["passed"], v_occ)

        # P2-2: Preceding zero-turn blind walk does not shadow subsequent qualifying blind turn
        with tempfile.TemporaryDirectory() as td:
            ep_dir = Path(td)
            _write_robot_jsonl(
                ep_dir,
                [
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 0}}, 0.5),
                    ({"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, 1.5),
                ],
            )
            _, v_zt = evaluate_semantic_and_causal_prefix(
                model,
                data,
                q_ok,
                t_ok,
                tgid,
                {tgid},
                "zed_mini",
                spec,
                episode_dir=ep_dir,
                ep_meta={"obs_frames": {"obs-1": 0, "obs-2": 10, "obs-3": 200}},
            )
            self.assertEqual(v_zt["first_turn_deg"], 40.0)

        # P1-7: Incomplete episode_qpos_map raises KeyError
        with self.assertRaises(KeyError):
            sample_causal_dr_from_model(
                model, base_qpos, tgid, {tgid}, spec, mode="in_fov", count=2, episodes=[0, 1], episode_qpos_map={0: base_qpos}
            )

        # P2-1: Differently named freejoint on ancestor body above child pelvis catches root-wall collision
        anc_xml = """<mujoco><worldbody>
          <body name="custom_root" pos="0 0 0.5">
            <freejoint name="custom_free"/>
            <geom name="root_g" type="box" size="0.2 0.2 0.2"/>
            <body name="pelvis" pos="0 0 0.4">
              <geom name="pel_g" type="box" size="0.05 0.05 0.05"/>
            </body>
          </body>
          <geom name="wall" type="box" size="0.2 0.2 0.2" pos="0.1 0 0.5"/>
        </worldbody></mujoco>"""
        ma = mujoco.MjModel.from_xml_string(anc_xml)
        da = mujoco.MjData(ma)
        mujoco.mj_forward(ma, da)
        self.assertFalse(check_spawn_collision_free(ma, da))

        # P2-3 & Add-P2: matched_reset_pairs sums min(short, long) per group and excludes out-of-sector rows
        mg_rows = [
            {"id": f"s{i}", "task": "T2", "dr_mode": "out_of_fov", "dr_bin": "[55,75]", "mirror_abs_band": "abs_55_75", "mirror_group": "g1", "arc_side": "short", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True}
            for i in range(2)
        ] + [
            {"id": f"l{i}", "task": "T2", "dr_mode": "out_of_fov", "dr_bin": "[-75,-55]", "mirror_abs_band": "abs_55_75", "mirror_group": "g1", "arc_side": "long", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True}
            for i in range(2)
        ] + [
            {"id": "oos_s", "task": "T2", "dr_mode": "out_of_fov", "dr_bin": None, "mirror_abs_band": "abs_55_75", "mirror_group": "g2", "arc_side": "short", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True},
            {"id": "oos_l", "task": "T2", "dr_mode": "out_of_fov", "dr_bin": None, "mirror_abs_band": "abs_55_75", "mirror_group": "g2", "arc_side": "long", "passed_vla": True, "v_semantic_passed": True, "v_causal_passed": True},
        ]
        self.assertEqual(len(balance_mirror_episodes(mg_rows, require_matched_reset=True)), 4)
        mg_m = compute_dr_metrics(mg_rows)
        self.assertEqual(mg_m["out_of_fov"]["mirror_passed_counts"]["matched_reset_pairs"], 2)
        self.assertEqual(mg_m["out_of_fov"]["mirror_passed_counts"]["short"], 2)
        self.assertEqual(mg_m["out_of_fov"]["mirror_passed_counts"]["long"], 2)

        # V3-P1-1: session observation.json camera_frame maps F -> F - 1
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "sess"
            sim_d = sdir / "runtime" / "sim"
            sim_d.mkdir(parents=True)
            ep_d = Path(td) / "ep"
            ep_d.mkdir()
            yaws_edge = np.concatenate([np.full(10, 120.0), np.full(10, 0.0)])
            q_ed, t_ed = _make_yaw_trajectory(model, base_qpos, yaws_edge)
            # Row 9 is blind (120 deg), row 10 is visible (0 deg); camera_frame=10 maps to row 9 (blind!)
            for oid, cf in (("obs-1", 1), ("obs-2", 10)):
                od = sdir / "observations" / oid
                od.mkdir(parents=True)
                (od / "observation.json").write_text(json.dumps({"camera_frame": cf, "vision_error": None}))
                (od / "rgb.png").write_bytes(b"png")
            _write_robot_jsonl(ep_d, [({"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, 0.2)])
            _, v_cf = evaluate_semantic_and_causal_prefix(
                model, data, q_ed, t_ed, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d, sim_dir=sim_d
            )
            self.assertFalse(v_cf["passed"])
            self.assertEqual(v_cf["request_alignment"], "camera_frame")
            self.assertIn("v_causal:no_landmark_lockon", v_cf["violations"])

        # V3-P1-2: Failed capture (vision_error / images=[]) and empty robot.jsonl with obs_frames cannot lock on
        with tempfile.TemporaryDirectory() as td:
            ep_d = Path(td)
            lines = [
                json.dumps({"event": "request", "sequence": 1, "payload": {"op": "observe", "args": {}}}),
                json.dumps({"event": "result", "sequence": 1, "observation_id": "obs-1", "obs_frame": 0, "result": {"images": ["a.png"], "data": {"calls": []}}}),
                json.dumps({"event": "request", "sequence": 2, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, "observation_id": "obs-1"}}}),
                json.dumps({"event": "result", "sequence": 2, "observation_id": "obs-2", "obs_frame": 200, "result": {"moved": True, "vision_error": "cam timeout", "images": [], "data": {"calls": []}}}),
            ]
            (ep_d / "robot.jsonl").write_text("\n".join(lines) + "\n")
            _, v_fc = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d)
            self.assertFalse(v_fc["passed"])
            self.assertIn("v_causal:no_landmark_lockon", v_fc["violations"])

        with tempfile.TemporaryDirectory() as td:
            ep_d = Path(td)
            (ep_d / "robot.jsonl").write_text("")
            _, v_emp = evaluate_semantic_and_causal_prefix(
                model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d, ep_meta={"obs_frames": {}}
            )
            self.assertFalse(v_emp["passed"])
            self.assertIn("v_causal:no_landmark_lockon", v_emp["violations"])

        # V3-P1-3: Legacy refused execute & execute/wait error do not credit duration; running -> done wait poll succeeds
        for bad_exec_calls in (
            [{"op": "plan", "result": {"plan_id": "p1", "state": "ready", "duration_s": 8.0}}, {"op": "execute", "args": {"plan": "p1"}, "result": {"state": "refused"}}],
            [{"op": "plan", "result": {"plan_id": "p1", "state": "ready", "duration_s": 8.0}}, {"op": "execute", "args": {"plan": "p1"}, "error": "boom", "result": {}}],
            [{"op": "plan", "result": {"plan_id": "p1", "state": "ready", "duration_s": 8.0}}, {"op": "execute", "args": {"plan": "p1"}, "result": {"run_id": "r1", "state": "queued"}}, {"op": "wait", "args": {"run": "r1"}, "error": "timeout", "result": {}}],
        ):
            with tempfile.TemporaryDirectory() as td:
                ep_d = Path(td)
                lines = [
                    json.dumps({"event": "request", "sequence": 1, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, "observation_id": "obs-1"}}}),
                    json.dumps({"event": "result", "sequence": 1, "result": {"moved": True, "data": {"calls": bad_exec_calls}}}),
                    json.dumps({"event": "request", "sequence": 2, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": -40}}, "observation_id": "obs-1"}}}),
                    json.dumps({"event": "result", "sequence": 2, "result": {"moved": True, "data": {"calls": []}}}),
                ]
                (ep_d / "robot.jsonl").write_text("\n".join(lines) + "\n")
                _, v_be = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d)
                self.assertFalse(v_be["passed"], bad_exec_calls)

        with tempfile.TemporaryDirectory() as td:
            ep_d = Path(td)
            lines = [
                json.dumps({"event": "request", "sequence": 1, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, "observation_id": "obs-1"}}}),
                json.dumps({"event": "result", "sequence": 1, "result": {"moved": True, "data": {"calls": [
                    {"op": "plan", "result": {"plan_id": "p1", "state": "ready", "duration_s": 4.0}},
                    {"op": "execute", "args": {"plan": "p1"}, "result": {"run_id": "r1", "state": "queued"}},
                    {"op": "wait", "args": {"run": "r1"}, "result": {"run_id": "r1", "state": "running", "progress": 0.4}},
                    {"op": "wait", "args": {"run": "r1"}, "result": {"run_id": "r1", "state": "done", "progress": 1.0}},
                ]}}}),
            ]
            (ep_d / "robot.jsonl").write_text("\n".join(lines) + "\n")
            _, v_poll = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d)
            self.assertTrue(v_poll["passed"], v_poll)

        # V3-P1-4: Intervening occluded standalone observe after confirmed visible capture does not reopen prefix audit
        with tempfile.TemporaryDirectory() as td:
            ep_d = Path(td)
            lines = [
                json.dumps({"event": "request", "sequence": 1, "payload": {"op": "observe", "args": {}}}),
                json.dumps({"event": "result", "sequence": 1, "observation_id": "obs-1", "obs_frame": 0, "result": {"data": {"calls": []}}}),
                json.dumps({"event": "request", "sequence": 2, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, "observation_id": "obs-1"}}}),
                json.dumps({"event": "result", "sequence": 2, "observation_id": "obs-2", "obs_frame": 150, "result": {"moved": True, "data": {"calls": []}}}),
                json.dumps({"event": "request", "sequence": 3, "payload": {"op": "observe", "args": {}}}),
                json.dumps({"event": "result", "sequence": 3, "observation_id": "obs-3", "obs_frame": 300, "result": {"data": {"calls": []}}}),
                json.dumps({"event": "request", "sequence": 4, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.2, 0.0], "turn_deg": -40}}, "observation_id": "obs-3"}}}),
                json.dumps({"event": "result", "sequence": 4, "observation_id": "obs-4", "obs_frame": 399, "result": {"moved": True, "data": {"calls": []}}}),
            ]
            (ep_d / "robot.jsonl").write_text("\n".join(lines) + "\n")
            _, v_reobs = evaluate_semantic_and_causal_prefix(model, data, q_occ, t_occ, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d)
            self.assertTrue(v_reobs["passed"], v_reobs)

        # V3-P1-5 & P2-1: Initially visible negative/backward clock fails; hinge named floating_base_joint rejected
        t_vis_bad = t_vis.copy()
        t_vis_bad[5] = -0.1
        _, v_vb = evaluate_semantic_and_causal_prefix(model, data, q_vis, t_vis_bad, tgid, {tgid}, "zed_mini", spec)
        self.assertFalse(v_vb["passed"])
        self.assertIn("v_causal:stalled_or_nonmonotonic_clock", v_vb["violations"])

        hinge_xml = """<mujoco><worldbody><body name="base" pos="0 0 0.5"><joint name="floating_base_joint" type="hinge"/><geom size="0.1"/></body></worldbody></mujoco>"""
        mh = mujoco.MjModel.from_xml_string(hinge_xml)
        dh = mujoco.MjData(mh)
        mujoco.mj_forward(mh, dh)
        with self.assertRaises(ValueError):
            check_spawn_collision_free(mh, dh)

        # V4 regressions: row/data empty images, empty log + observations dir, legacy cutoff < lockon_limit_s, duplicate failed observe preserves lock-on
        for bad_row in (
            {"event": "result", "sequence": 2, "observation_id": "obs-2", "obs_frame": 200, "images": [], "result": {"moved": True, "data": {"calls": []}}},
            {"event": "result", "sequence": 2, "observation_id": "obs-2", "obs_frame": 200, "result": {"moved": True, "data": {"images": [], "calls": []}}},
        ):
            with tempfile.TemporaryDirectory() as td:
                ep_d = Path(td)
                lines = [
                    json.dumps({"event": "request", "sequence": 1, "payload": {"op": "observe", "args": {}}}),
                    json.dumps({"event": "result", "sequence": 1, "observation_id": "obs-1", "obs_frame": 0, "result": {"data": {"calls": []}}}),
                    json.dumps({"event": "request", "sequence": 2, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, "observation_id": "obs-1"}}}),
                    json.dumps(bad_row),
                ]
                (ep_d / "robot.jsonl").write_text("\n".join(lines) + "\n")
                _, v_bi = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d)
                self.assertFalse(v_bi["passed"], bad_row)
                self.assertIn("v_causal:no_landmark_lockon", v_bi["violations"])

        with tempfile.TemporaryDirectory() as td:
            sim_d = Path(td) / "sess" / "runtime" / "sim"
            sim_d.mkdir(parents=True)
            (Path(td) / "sess" / "observations").mkdir(parents=True)
            ep_d = Path(td) / "ep"
            ep_d.mkdir()
            (ep_d / "robot.jsonl").write_text("")
            _, v_sdir = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d, sim_dir=sim_d)
            self.assertFalse(v_sdir["passed"])
            self.assertIn("v_causal:no_landmark_lockon", v_sdir["violations"])

        with tempfile.TemporaryDirectory() as td:
            ep_d = Path(td)
            lines = [
                json.dumps({"event": "request", "sequence": 1, "payload": {"op": "observe", "args": {}}}),
                json.dumps({"event": "result", "sequence": 1, "observation_id": "obs-1", "obs_frame": 0, "result": {"images": ["1.png"], "data": {"calls": []}}}),
                json.dumps({"event": "request", "sequence": 2, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, "observation_id": "obs-1"}}}),
                json.dumps({"event": "result", "sequence": 2, "observation_id": "obs-2", "obs_frame": 200, "result": {"moved": True, "images": ["2.png"], "data": {"calls": []}}}),
                json.dumps({"event": "request", "sequence": 3, "payload": {"op": "observe", "args": {}}}),
                json.dumps({"event": "result", "sequence": 3, "observation_id": "obs-2", "obs_frame": 200, "result": {"vision_error": "transient", "images": [], "data": {"calls": []}}}),
            ]
            (ep_d / "robot.jsonl").write_text("\n".join(lines) + "\n")
            _, v_dup = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d)
            self.assertTrue(v_dup["passed"], v_dup)

        with tempfile.TemporaryDirectory() as td:
            ep_d = Path(td)
            _, v_ref_t = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec)
            near_s = max(0.0, float(v_ref_t["pre_lockon_s"]) - 0.04)
            lines = [
                json.dumps({"event": "request", "sequence": 1, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": 40}}, "observation_id": "obs-1"}}}),
                json.dumps({"event": "result", "sequence": 1, "result": {"moved": True, "data": {"calls": [
                    {"op": "plan", "result": {"plan_id": "p1", "state": "ready", "duration_s": near_s}},
                    {"op": "execute", "args": {"plan": "p1"}, "result": {"run_id": "r1", "state": "queued"}},
                    {"op": "wait", "args": {"run": "r1"}, "result": {"run_id": "r1", "state": "done", "progress": 1.0}},
                ]}}}),
                json.dumps({"event": "request", "sequence": 2, "payload": {"op": "execute", "args": {"request": {"walk": {"target": [0.0, 0.0], "turn_deg": -40}}, "observation_id": "obs-2"}}}),
                json.dumps({"event": "result", "sequence": 2, "result": {"moved": True, "data": {"calls": []}}}),
            ]
            (ep_d / "robot.jsonl").write_text("\n".join(lines) + "\n")
            _, v_cut = evaluate_semantic_and_causal_prefix(model, data, q_ok, t_ok, tgid, {tgid}, "zed_mini", spec, episode_dir=ep_d)
            self.assertFalse(v_cut["passed"], v_cut)
            self.assertIn("v_causal:privileged_turn_direction", v_cut["violations"])

        # P1-9 & Add-P2: cmd_run rejects omitted manifest episode before expand_teacher_batch; sector miss clears mirror labels
        mod_spec = importlib.util.spec_from_file_location("causal_dr_eval", Path(__file__).resolve().parents[1] / "scripts" / "causal_dr_eval.py")
        assert mod_spec is not None and mod_spec.loader is not None
        cde = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(cde)
        row_miss = {"task": "T2", "dr_mode": "out_of_fov", "initial_bearing_deg": 48.0, "dr_bin": "[55,75]", "mirror_abs_band": "abs_55_75", "arc_side": "short"}
        cde._assign_measured_dr_bins(row_miss, spec, None, sectors_by_task={"T2": [[-75.0, -55.0], [55.0, 75.0]]})
        self.assertIsNone(row_miss["dr_bin"])
        self.assertIsNone(row_miss["mirror_abs_band"])
        self.assertIsNone(row_miss["arc_side"])
        with tempfile.TemporaryDirectory() as td:
            mp_file = Path(td) / "manifest.json"
            mp_file.write_text(json.dumps({"jobs": [{"id": "j_no_ep", "task": "T2", "teacher": "t.py"}]}))
            ns = argparse.Namespace(
                manifest=mp_file, out=Path(td) / "out", workers=1, resume=False, timeout_s=60.0, compare=None, export_dir=Path(td) / "exp"
            )
            with mock.patch.object(cde, "expand_teacher_batch") as m_exp:
                with self.assertRaises(ValueError):
                    cde.cmd_run(ns)
                m_exp.assert_not_called()

        # P1-8: Missing sim_dir is excluded from cmd_retro_audit causal_passed_vla
        with tempfile.TemporaryDirectory() as td:
            ed = Path(td) / "exp"
            ed.mkdir()
            (ed / "expansion_report.json").write_text(json.dumps({"results": [{"id": "gone", "task": "T2", "passed_vla": True}]}))
            out_p = Path(td) / "retro.json"
            cde.cmd_retro_audit(argparse.Namespace(expansion_dir=ed, out=out_p))
            rep_r = json.loads(out_p.read_text())
            self.assertEqual(rep_r["causal_passed_vla"], 0)
            self.assertEqual(rep_r["legacy_passed_vla"], 0)
            self.assertEqual(rep_r["missing_audit_count"], 1)


if __name__ == "__main__":
    unittest.main()
