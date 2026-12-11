"""Six reusable semi-privileged whole-body primitives with active look-before-act and arc-length retiming.

All motions execute through HITCH's standard ``RobotBroker`` -> WBC -> HEFT pipeline (zero state teleport,
zero weld constraints). Every call is stamped with 4-field provenance (``tool_surface="privileged_teacher"``)
so Track 1 (VLA) admits verified trajectories while Track 2 (Fast-RUA SFT) strictly isolates them.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from wbc.coding.broker import RobotBroker
from wbc.dev.causal_dr import parse_strict_sweep_dir
from wbc.dev.oracle import SceneOracle


def retime_waypoints(
    start_xyz: np.ndarray,
    waypoints: list[dict[str, Any]],
    *,
    ref_speed_m_s: float = 0.22,
    min_dur_s: float = 0.45,
    max_dur_s: float = 4.0,
) -> list[dict[str, Any]]:
    """Assign smooth arc-length-proportional ``duration_s`` to a chain of hand waypoints (V_pace)."""
    prev = np.asarray(start_xyz, dtype=float)
    out = []
    for wp in waypoints:
        pos = np.asarray(wp["position"], dtype=float)
        dist = float(np.linalg.norm(pos - prev))
        dur = float(np.clip(dist / max(ref_speed_m_s, 0.05), min_dur_s, max_dur_s))
        item = dict(wp)
        item["position"] = [round(float(v), 4) for v in pos]
        item["duration_s"] = round(dur, 2)
        out.append(item)
        prev = pos
    return out


def _clamp_walk_step(dx: float, dy: float, max_step: float = 0.70) -> tuple[float, float]:
    dist = math.hypot(dx, dy)
    if dist <= max_step or dist < 1e-6:
        return dx, dy
    scale = max_step / dist
    return dx * scale, dy * scale


def _round5(deg: float, lo: int, hi: int) -> int:
    val = int(round(deg / 5.0) * 5)
    return max(lo, min(hi, val))


class SemiPrivilegedEnv:
    """High-level Robot-Dev execution harness exposing 6 general whole-body primitives."""

    def __init__(
        self,
        broker: RobotBroker,
        oracle: SceneOracle,
        *,
        turn_actor: str = "semi_privileged_teacher",
        tool_surface: str = "privileged_teacher",
        sweep_dir: int = 1,
        approach_landmark: str = "target",
        allow_out_of_fov_sweep: bool = True,
    ):
        eff_sweep = parse_strict_sweep_dir(sweep_dir, allow_none=False)
        assert eff_sweep is not None
        self.broker = broker
        self.oracle = oracle
        self.turn_actor = turn_actor
        self.tool_surface = tool_surface
        self.sweep_dir = eff_sweep
        self.approach_landmark = str(approach_landmark)
        self.allow_out_of_fov_sweep = bool(allow_out_of_fov_sweep)
        self.broker.set_provenance(turn_actor=turn_actor, tool_surface=tool_surface, stage_id="init")
        self.last_obs: dict = {}
        self.obs_id: str = ""
        self.obs_times: dict[str, float] = {}
        self.stage_trace: list[dict] = []
        self.observe(stage_id="init")

    # ------------------------------------------------------------------ core helpers
    def set_stage(self, stage_id: str, *, recovery_trigger: str | None = None) -> None:
        self.broker.set_provenance(
            turn_actor=self.turn_actor,
            tool_surface=self.tool_surface,
            stage_id=stage_id,
            recovery_trigger=recovery_trigger,
        )

    def is_terminal(self) -> bool:
        if self.broker.finished is not None:
            return True
        b = self.oracle.check_benchmark_terminal()
        return bool(b and b.get("terminal"))

    def _obs_height_m(self) -> float | None:
        obs = self.last_obs.get("observation") or {}
        body = obs.get("body") or {}
        h = body.get("height_m")
        return float(h) if h is not None else None

    def _palm_obs(self, side: str) -> np.ndarray:
        obs = self.last_obs.get("observation") or {}
        hands = obs.get("hands") or {}
        h = hands.get(side) or {}
        if "palm_xyz" in h:
            return np.asarray(h["palm_xyz"], dtype=float)
        rp = self.oracle.robot_pose(obs_height_m=self._obs_height_m())
        if side in rp["palms_world"]:
            return self.oracle.world_to_obs(rp["palms_world"][side], obs_height_m=self._obs_height_m())
        return np.array([0.22, 0.20 if side == "left" else -0.20, 0.85], dtype=float)

    def _record_obs_time(self, obs_id: str) -> None:
        if obs_id and hasattr(self.oracle, "sync"):
            self.obs_times[obs_id] = float(self.oracle.sync())

    @staticmethod
    def _redact_blind_visibility(vis: dict) -> dict:
        if vis.get("visible"):
            return vis
        out: dict[str, Any] = {"visible": False}
        if "mode" in vis:
            out["mode"] = vis["mode"]
        return out

    def observe(self, *, stage_id: str | None = None) -> dict:
        if stage_id is not None:
            self.set_stage(stage_id)
        res = self.broker.dispatch({"op": "observe", "args": {}})
        self.last_obs = res
        self.obs_id = str(res["observation_id"])
        self._record_obs_time(self.obs_id)
        return res

    def execute(self, request: dict, *, stage_id: str | None = None, recovery_trigger: str | None = None) -> dict:
        if self.is_terminal():
            return {"terminal": True, "moved": False}
        if stage_id is not None:
            self.set_stage(stage_id, recovery_trigger=recovery_trigger)
        res = self.broker.dispatch({"op": "execute", "args": {"request": request, "observation_id": self.obs_id}})
        self.last_obs = res
        self.obs_id = str(res["observation_id"])
        self._record_obs_time(self.obs_id)
        self.stage_trace.append(
            {
                "stage_id": self.broker.provenance.get("stage_id"),
                "recovery_trigger": recovery_trigger,
                "moved": bool(res.get("moved")),
                "refused": res.get("refused"),
            }
        )
        return res

    def finish(self, success: bool, summary: str) -> dict:
        if self.broker.finished is not None:
            return self.broker.finished
        self.set_stage("finish")
        return self.broker.dispatch({"op": "finish", "args": {"success": bool(success), "summary": str(summary)}})

    def turn_in_place(
        self,
        yaw_deg: float,
        *,
        keep_hand_side: str | None = None,
        stage_id: str = "turn",
        recovery_trigger: str | None = None,
    ) -> dict:
        """Rotate in place in safe <=105 deg increments (optionally carrying held hand with root)."""
        rem = ((yaw_deg + 180.0) % 360.0) - 180.0
        res: dict = {"moved": False}
        while abs(rem) > 6.0 and not self.is_terminal():
            step = max(-45, min(45, int(round(rem))))
            req: dict[str, Any] = {
                "walk": {"target": [0.0, 0.0], "turn_deg": step},
                "torso": {"pitch_deg": 0, "yaw_deg": 0},
            }
            if keep_hand_side:
                req["hands"] = {keep_hand_side: {"follow": "root"}}
            res = self.execute(req, stage_id=stage_id, recovery_trigger=recovery_trigger)
            rem -= step
            if not res.get("moved"):
                break
        return res

    def home_hands(self, *, open_fingers: bool = False, stage_id: str = "home") -> dict:
        cmd_l: dict[str, Any] = {"home": True}
        cmd_r: dict[str, Any] = {"home": True}
        if open_fingers:
            cmd_l["grip"] = "open"
            cmd_r["grip"] = "open"
        return self.execute({"hands": {"left": cmd_l, "right": cmd_r}}, stage_id=stage_id)

    def visual_sweep(
        self,
        role: str,
        *,
        mode: str = "target",
        step_deg: int = 40,
        max_turns: int = 9,
        keep_hand_side: str | None = None,
        stage_id: str | None = None,
    ) -> dict:
        """Deterministic causal visual sweep in fixed ``sweep_dir`` without reading bearing or obs_pt."""
        stage = stage_id or f"visual_sweep:{role}"
        lm_vis = self.oracle.query_landmark_visibility(role, mode=mode)
        turns = 0
        tucked = False
        turn_step = int(self.sweep_dir * abs(int(step_deg)))
        while not lm_vis["visible"] and not self.is_terminal() and turns < int(max_turns):
            req: dict[str, Any] = {
                "walk": {"target": [0.0, 0.0], "turn_deg": turn_step},
                "torso": {"pitch_deg": 0, "yaw_deg": 0},
            }
            if keep_hand_side:
                req["hands"] = {keep_hand_side: {"follow": "root"}}
            res = self.execute(req, stage_id=stage, recovery_trigger="causal_visual_sweep")
            turns += 1
            if not res.get("moved") and keep_hand_side and not tucked and not self.is_terminal():
                tucked = True
                ys = 1.0 if keep_hand_side == "left" else -1.0
                p0 = self._palm_obs(keep_hand_side)
                tuck = [0.24, round(ys * 0.18, 3), round(float(np.clip(p0[2], 0.84, 0.98)), 3)]
                wps_tuck = retime_waypoints(p0, [{"position": tuck}], ref_speed_m_s=0.28, min_dur_s=0.6)
                self.execute(
                    {
                        "hands": {keep_hand_side: {"waypoints": wps_tuck}},
                        "torso": {"pitch_deg": 0, "yaw_deg": 0},
                        "body_duration_s": 0.8,
                    },
                    stage_id=stage,
                    recovery_trigger="tuck_hand_before_turn",
                )
            lm_vis = self.oracle.query_landmark_visibility(role, mode=mode)
        return {
            "ok": bool(lm_vis["visible"]),
            "visible": bool(lm_vis["visible"]),
            "visibility": self._redact_blind_visibility(lm_vis),
            "turns": turns,
            "sweep_dir": self.sweep_dir,
        }

    # ------------------------------------------------------------------ 6 general primitives
    def approach_and_look(
        self,
        role: str,
        *,
        stand_dist: float = 0.50,
        lateral_offset: float = 0.0,
        max_steps: int = 8,
        height: float | None = None,
        torso_pitch_deg: int | None = None,
        keep_hand_side: str | None = None,
        is_articulated: bool = False,
        stage_id: str | None = None,
    ) -> dict:
        """Primitive 1: Walk to a reachable stand pose facing ``role`` and actively verify ZED Mini visibility."""
        stage = stage_id or f"approach_look:{role}"
        self.set_stage(stage)
        lm_mode = self.approach_landmark if (not is_articulated and keep_hand_side is None) else "target"

        for step_i in range(max_steps):
            if self.is_terminal():
                break
            lm_vis = self.oracle.query_landmark_visibility(role, mode=lm_mode)
            if not lm_vis["visible"]:
                if not self.allow_out_of_fov_sweep:
                    return {
                        "ok": False,
                        "visibility": self._redact_blind_visibility(lm_vis),
                        "steps": step_i,
                        "reason": "landmark_out_of_fov_disallowed",
                    }
                sw = self.visual_sweep(
                    role,
                    mode=lm_mode,
                    keep_hand_side=keep_hand_side,
                    stage_id=f"visual_sweep:{role}",
                )
                if not sw["visible"] or self.is_terminal():
                    return {
                        "ok": False,
                        "visibility": self._redact_blind_visibility(sw["visibility"]),
                        "steps": step_i + sw["turns"],
                        "reason": "visual_sweep_exhausted",
                    }

            info = (
                self.oracle.query_articulated(role, obs_height_m=self._obs_height_m())
                if is_articulated
                else self.oracle.query_object_geometry(role, obs_height_m=self._obs_height_m())
            )
            obs_pt = np.asarray(info["handle_obs"] if is_articulated else info["center_obs"], dtype=float)
            vis = self.oracle.query_visibility(role)
            dist = float(math.hypot(obs_pt[0], obs_pt[1]))
            bearing = math.degrees(math.atan2(obs_pt[1], obs_pt[0]))

            # Desired robot destination in current O frame: stop stand_dist before target along target vector
            if dist > 1e-4:
                ux, uy = obs_pt[0] / dist, obs_pt[1] / dist
            else:
                ux, uy = 1.0, 0.0
            # Lateral offset (+left) shifts robot left so object sits toward robot's right (-y) when lateral_offset > 0
            goal_x = obs_pt[0] - ux * stand_dist - uy * lateral_offset
            goal_y = obs_pt[1] - uy * stand_dist + ux * lateral_offset
            goal_dist = math.hypot(goal_x, goal_y)
            expected_bearing = math.degrees(math.atan2(-lateral_offset, max(stand_dist, 0.20)))

            # Check if we are already close, aligned, and clearly seeing target
            if goal_dist <= 0.15 and abs(bearing - expected_bearing) <= 22.0 and vis["visible"]:
                if height is not None or torso_pitch_deg is not None:
                    req: dict[str, Any] = {"body_duration_s": 1.2}
                    if height is not None:
                        req["height"] = round(float(np.clip(height, 0.48, 0.78)), 3)
                    if torso_pitch_deg is not None:
                        req["torso"] = {"pitch_deg": _round5(torso_pitch_deg, 0, 45), "yaw_deg": 0}
                    if keep_hand_side:
                        req["hands"] = {keep_hand_side: {"follow": "root"}}
                    self.execute(req, stage_id=stage)
                return {"ok": True, "visibility": self.oracle.query_visibility(role), "geometry": info, "steps": step_i}

            # If target is far off-axis (> 40 deg), turn cleanly in <=40 deg chunks to keep yaw gyro < 150 deg/s
            if abs(bearing) > 40.0:
                trig = "target_out_of_fov" if not vis["visible"] else None
                turn_step = max(-40, min(40, int(round(bearing))))
                req = {
                    "walk": {"target": [0.0, 0.0], "turn_deg": turn_step},
                    "torso": {"pitch_deg": 0, "yaw_deg": 0},
                }
                if keep_hand_side:
                    req["hands"] = {keep_hand_side: {"follow": "root"}}
                res = self.execute(req, stage_id=stage, recovery_trigger=trig)
                if not res.get("moved") and keep_hand_side and not self.is_terminal():
                    # If the outstretched hand hits IK limits during torso straighten + turn, tuck hand comfortably first
                    ys = 1.0 if keep_hand_side == "left" else -1.0
                    p0 = self._palm_obs(keep_hand_side)
                    tuck = [0.24, round(ys * 0.18, 3), round(float(np.clip(p0[2], 0.84, 0.98)), 3)]
                    wps_tuck = retime_waypoints(p0, [{"position": tuck}], ref_speed_m_s=0.28, min_dur_s=0.6)
                    self.execute(
                        {"hands": {keep_hand_side: {"waypoints": wps_tuck}}, "torso": {"pitch_deg": 0, "yaw_deg": 0}, "body_duration_s": 0.8},
                        stage_id=stage,
                        recovery_trigger="tuck_hand_before_turn",
                    )
                continue

            # Otherwise walk smoothly toward stand pose while turning cleanly toward target
            wx, wy = _clamp_walk_step(goal_x, goal_y, max_step=1.15)
            rem_x, rem_y = obs_pt[0] - wx, obs_pt[1] - wy
            end_bearing = (
                math.degrees(math.atan2(rem_y, rem_x))
                if math.hypot(rem_x, rem_y) > 0.18
                else bearing
            )
            turn_deg = max(-38, min(38, int(round(end_bearing))))
            req = {
                "walk": {"target": [round(wx, 3), round(wy, 3)], "turn_deg": turn_deg},
                "torso": {"pitch_deg": 0, "yaw_deg": 0},
            }
            if keep_hand_side:
                req["hands"] = {keep_hand_side: {"follow": "root"}}
            res = self.execute(req, stage_id=stage)
            if not res.get("moved") and res.get("refused"):
                # Obstacle or stride refusal: try shorter cautious sidestep or pure turn
                sx, sy = _clamp_walk_step(goal_x, goal_y, max_step=0.28)
                req_retry: dict[str, Any] = {"walk": {"target": [round(sx, 3), round(sy, 3)], "turn_deg": turn_deg}}
                if keep_hand_side:
                    req_retry["hands"] = {keep_hand_side: {"follow": "root"}}
                self.execute(req_retry, stage_id=stage, recovery_trigger="walk_refused_retry")

        # Recheck landmark immediately before end-of-loop reacquisition; never branch on fresh oracle geometry while blind.
        lm_vis_end = self.oracle.query_landmark_visibility(role, mode=lm_mode)
        if not lm_vis_end["visible"] and not self.is_terminal():
            if not self.allow_out_of_fov_sweep:
                return {
                    "ok": False,
                    "visibility": self._redact_blind_visibility(lm_vis_end),
                    "steps": max_steps,
                    "reason": "landmark_out_of_fov_disallowed",
                }
            sw_end = self.visual_sweep(
                role,
                mode=lm_mode,
                keep_hand_side=keep_hand_side,
                stage_id=f"visual_sweep:{role}:reacquire",
            )
            if not sw_end["visible"] or self.is_terminal():
                return {
                    "ok": False,
                    "visibility": self._redact_blind_visibility(sw_end["visibility"]),
                    "steps": max_steps + sw_end["turns"],
                    "reason": "visual_sweep_exhausted",
                }
        vis = self.oracle.query_visibility(role)
        if not vis["visible"] and not self.is_terminal():
            req = {"torso": {"pitch_deg": 15, "yaw_deg": 0}, "body_duration_s": 1.0}
            if keep_hand_side:
                req["hands"] = {keep_hand_side: {"follow": "root"}}
            self.execute(req, stage_id=stage, recovery_trigger="fixed_gaze_reobserve")
            vis = self.oracle.query_visibility(role)
        return {"ok": bool(vis["visible"]), "visibility": self._redact_blind_visibility(vis), "steps": max_steps}

    def grasp_aligned(
        self,
        role: str,
        *,
        hand: str = "auto",
        preset: str = "power",
        pre_offset_xy: float = 0.045,
        pre_offset_z: float = 0.075,
        grasp_x_offset: float = -0.005,
        grasp_z_offset: float = 0.0,
        palm: str = "angled",
        stand_dist: float = 0.40,
        torso_pitch_deg: int | None = None,
        stage_id: str | None = None,
    ) -> dict:
        """Primitive 2: Enforce visibility, align 6D palm pose (default 40-deg Revo2 scoop), and execute retimed grasp."""
        stage = stage_id or f"grasp:{role}"
        self.set_stage(stage)

        # Hard semi-privileged guard: MUST clearly observe target before reaching!
        vis = self.oracle.query_visibility(role)
        if not vis["visible"]:
            self.approach_and_look(role, stand_dist=stand_dist, stage_id=f"reobserve:{role}")
            vis = self.oracle.query_visibility(role)
            if not vis["visible"]:
                return {"ok": False, "reason": "target_not_visible_before_grasp", "visibility": vis}

        geom = self.oracle.query_object_geometry(role, obs_height_m=self._obs_height_m())
        c = np.asarray(geom["center_obs"], dtype=float)
        side = ("left" if c[1] >= 0.0 else "right") if hand == "auto" else hand
        y_sign = 1.0 if side == "left" else -1.0

        # Align target laterally into Revo2's verified arm sweet spot (y near +/-0.14) and close enough (x ~ 0.34)
        # so the forearm clears counter edges cleanly from above
        desired_x = min(0.34, max(0.30, stand_dist))
        max_x = max(0.38, stand_dist)
        desired_y = y_sign * 0.14
        need_x = c[0] > max_x or c[0] < 0.23
        need_y = abs(c[1] - desired_y) > 0.06
        if need_x or need_y:
            dx = float(c[0] - desired_x) if need_x else 0.0
            dy = float(c[1] - desired_y) if need_y else 0.0
            dx, dy = _clamp_walk_step(dx, dy, max_step=0.28)
            if math.hypot(dx, dy) > 0.04:
                self.execute({"walk": {"target": [round(dx, 3), round(dy, 3)], "turn_deg": 0}}, stage_id=f"align_reach:{role}")
                geom = self.oracle.query_object_geometry(role, obs_height_m=self._obs_height_m())
                c = np.asarray(geom["center_obs"], dtype=float)

        def _build_grasp_req(cur_c: np.ndarray, cur_half: np.ndarray, extra_lean: int = 0, force_height: float | None = None):
            is_tall = float(cur_half[2]) >= 0.045
            if palm == "angled" and is_tall:
                # Tall cylinders/boxes (soda cans, boxed food): vertical inward side-wrap;
                # subtract Revo2 palm-site thickness (~1.4 cm) so palm flesh seats flush against barrel wall!
                orient: dict[str, Any] = {"normal": [0.0, round(float(-y_sign), 4), 0.0], "fingers": [1.0, 0.0, 0.0]}
                palm_y_off = y_sign * float(np.clip(float(cur_half[1]) - 0.014, 0.016, 0.028))
                g_pt = np.array(
                    [
                        float(cur_c[0] + min(grasp_x_offset, -0.015)),
                        float(cur_c[1] + palm_y_off),
                        float(cur_c[2] - 0.005 + grasp_z_offset),
                    ],
                    dtype=float,
                )
            elif palm == "angled":
                # Compact tabletop objects (apples, small items): verified 40-deg Revo2 scoop orientation
                normal_vec = np.array([0.0, -y_sign * 0.766, -0.643], dtype=float)
                pocket_d = float(np.clip(float(cur_half[1]) * 0.60, 0.015, 0.024))
                orient = {"normal": [round(float(v), 4) for v in normal_vec], "fingers": [1.0, 0.0, 0.0]}
                g_pt = np.array(
                    [
                        float(cur_c[0] + grasp_x_offset),
                        float(cur_c[1] - normal_vec[1] * pocket_d),
                        float(cur_c[2] - normal_vec[2] * pocket_d + grasp_z_offset),
                    ],
                    dtype=float,
                )
            else:
                orient = {"palm": palm}
                palm_y_off = y_sign * min(0.038, max(0.018, float(cur_half[1]) - 0.002)) if palm == "inward" else 0.0
                g_pt = np.array(
                    [
                        float(cur_c[0] + grasp_x_offset),
                        float(cur_c[1] + palm_y_off),
                        float(cur_c[2] + grasp_z_offset),
                    ],
                    dtype=float,
                )
            if side == "right" and g_pt[1] > -0.05:
                g_pt[1] = -0.05
            elif side == "left" and g_pt[1] < 0.05:
                g_pt[1] = 0.05

            cur_h = float(self._obs_height_m() or 0.75)
            sh_est = np.array([0.0, y_sign * 0.16, cur_h + 0.28], dtype=float)
            sh_dist = float(np.linalg.norm(g_pt - sh_est))
            if torso_pitch_deg is not None:
                l_deg = _round5(torso_pitch_deg + extra_lean, 0, 35)
            elif sh_dist > 0.45 or g_pt[0] > 0.42:
                l_deg = _round5(15 + extra_lean, 0, 35)
            elif g_pt[0] > 0.39 or extra_lean > 0:
                l_deg = _round5(10 + extra_lean, 0, 35)
            else:
                l_deg = 0

            t_h = force_height
            if t_h is None and (g_pt[2] < 0.62 or sh_dist > 0.505):
                t_h = round(float(np.clip(g_pt[2] - 0.02, 0.58, 0.68)), 3)

            s_palm = self._palm_obs(side)
            # Always clear tabletop/desk edges vertically before extending forward!
            clear_z = min(1.13, max(float(g_pt[2]) + 0.14, float(s_palm[2]) + 0.14))
            clear_pt = np.array([0.26, float(y_sign * 0.22), float(clear_z)], dtype=float)
            pre_pt = np.array(
                [
                    float(max(0.20, g_pt[0] - (0.06 if is_tall else pre_offset_xy))),
                    float(g_pt[1] + y_sign * (0.03 if is_tall else 0.045)),
                    float(min(1.15, g_pt[2] + (0.05 if is_tall else pre_offset_z))),
                ],
                dtype=float,
            )
            raw_wps = []
            if float(s_palm[2]) < float(g_pt[2]) + 0.06:
                raw_wps.append({"position": clear_pt.tolist(), "orientation": orient})
            raw_wps.append({"position": pre_pt.tolist(), "orientation": orient})
            raw_wps.append({"position": g_pt.tolist(), "orientation": orient})
            w = retime_waypoints(s_palm, raw_wps, ref_speed_m_s=0.34, min_dur_s=0.40)
            rq: dict[str, Any] = {"hands": {side: {"waypoints": w, "grip": preset}}}
            if l_deg > 0:
                rq["torso"] = {"pitch_deg": l_deg, "yaw_deg": 0}
                rq["body_duration_s"] = 1.4
            if t_h is not None:
                rq["height"] = t_h
                rq["body_duration_s"] = 1.4
            return rq, g_pt, l_deg

        half = np.asarray(geom["half_extents"], dtype=float)
        req, grasp_pt, lean_deg = _build_grasp_req(c, half)
        res = self.execute(req, stage_id=stage)
        if not res.get("moved") and not self.is_terminal():
            # Automatic reach recovery: honor planner's suggested XY shift if present, else add lean + mild dip
            m_sug = re.search(r"moving the body by about \(\s*([+-]?[0-9.]+),\s*([+-]?[0-9.]+)\s*\)", str(res.get("text", "")))
            if m_sug:
                sdx, sdy = _clamp_walk_step(float(m_sug.group(1)), float(m_sug.group(2)), max_step=0.16)
                if math.hypot(sdx, sdy) > 0.02:
                    self.execute(
                        {"walk": {"target": [round(sdx, 3), round(sdy, 3)], "turn_deg": 0}, "torso": {"pitch_deg": 0, "yaw_deg": 0}},
                        stage_id=f"align_reach_retry:{role}",
                        recovery_trigger="grasp_ik_step_adjust",
                    )
                    geom = self.oracle.query_object_geometry(role, obs_height_m=self._obs_height_m())
                    c = np.asarray(geom["center_obs"], dtype=float)
                    half = np.asarray(geom["half_extents"], dtype=float)
            req_retry, grasp_pt, lean_deg = _build_grasp_req(
                c, half, extra_lean=10, force_height=(0.68 if grasp_pt[2] < 0.72 else None)
            )
            res = self.execute(req_retry, stage_id=stage, recovery_trigger="grasp_ik_torso_lean")
        dist_after = self.oracle.query_contact(role, side=side)
        if res.get("moved") and dist_after > 0.045 and not self.is_terminal():
            # Automatic 1-shot closed-loop re-grasp if a rolling tabletop object nudged slightly before finger closure
            p_cur = self._palm_obs(side)
            lift_pt = np.array([max(0.22, float(p_cur[0] - 0.03)), float(p_cur[1]), min(1.15, float(p_cur[2] + 0.10))], dtype=float)
            open_wps = retime_waypoints(p_cur, [{"position": lift_pt.tolist()}], ref_speed_m_s=0.25, min_dur_s=0.45)
            self.execute(
                {"hands": {side: {"waypoints": open_wps, "grip": "open"}}},
                stage_id=f"{stage}:reopen",
                recovery_trigger="grasp_miss_reopen",
            )
            if not self.is_terminal():
                geom = self.oracle.query_object_geometry(role, obs_height_m=self._obs_height_m())
                c = np.asarray(geom["center_obs"], dtype=float)
                half = np.asarray(geom["half_extents"], dtype=float)
                if c[0] > 0.43 or abs(c[1] - desired_y) > 0.12:
                    sdx, sdy = _clamp_walk_step(float(c[0] - 0.37), float(c[1] - desired_y), max_step=0.22)
                    if math.hypot(sdx, sdy) > 0.03:
                        self.execute(
                            {"walk": {"target": [round(sdx, 3), round(sdy, 3)], "turn_deg": 0}, "torso": {"pitch_deg": 0, "yaw_deg": 0}},
                            stage_id=f"{stage}:realign",
                            recovery_trigger="grasp_miss_realign",
                        )
                        geom = self.oracle.query_object_geometry(role, obs_height_m=self._obs_height_m())
                        c = np.asarray(geom["center_obs"], dtype=float)
                        half = np.asarray(geom["half_extents"], dtype=float)
                if not self.is_terminal():
                    req_re, grasp_pt, lean_deg = _build_grasp_req(c, half)
                    res = self.execute(req_re, stage_id=stage, recovery_trigger="grasp_miss_retry")
                    dist_after = self.oracle.query_contact(role, side=side)
        return {
            "ok": bool(res.get("moved") and dist_after <= 0.08),
            "side": side,
            "contact_dist_m": round(dist_after, 4),
            "grasp_obs": grasp_pt.tolist(),
            "lean_deg": lean_deg,
            "result": res,
        }

    def lift_and_hold(
        self,
        hand: str,
        *,
        delta_z: float = 0.34,
        hold_s: float = 1.2,
        stand_height: float | None = 0.75,
        retract_x: float = 0.06,
        straighten_torso: bool = True,
        stage_id: str = "lift_hold",
    ) -> dict:
        """Primitive 3: Smoothly lift grasped object by ``delta_z`` and hold steady."""
        self.set_stage(stage_id)
        p0 = self._palm_obs(hand)
        target_z = float(np.clip(p0[2] + delta_z, 0.78, 1.38))
        p1 = np.array([max(0.22, min(0.36, p0[0] - retract_x)), p0[1], target_z], dtype=float)
        wps = retime_waypoints(p0, [{"position": p1.tolist()}], ref_speed_m_s=0.22, min_dur_s=0.9)
        req: dict[str, Any] = {"hands": {hand: {"waypoints": wps}}, "wait_s": round(float(max(0.2, hold_s)), 2)}
        if straighten_torso:
            req["torso"] = {"pitch_deg": 0, "yaw_deg": 0}
            req["body_duration_s"] = 1.2
        if stand_height is not None and (self._obs_height_m() or 0.75) < stand_height - 0.03:
            req["height"] = round(float(stand_height), 3)
            req["body_duration_s"] = 1.2
        res = self.execute(req, stage_id=stage_id)
        return {"ok": bool(res.get("moved")), "hand": hand, "target_z": round(target_z, 3), "result": res}

    def place_on_or_in(
        self,
        hand: str,
        dest_role: str,
        *,
        clearance_z: float = 0.14,
        drop_z_offset: float = 0.05,
        stand_dist: float = 0.48,
        release_preset: str = "open",
        stage_id: str | None = None,
    ) -> dict:
        """Primitive 4: Actively observe destination container/surface, move above, lower, release, retreat."""
        stage = stage_id or f"place:{dest_role}"
        self.set_stage(stage)

        # Enforce pre-place V_vis: make sure destination is clearly visible before lowering!
        vis = self.oracle.query_visibility(dest_role)
        geom = self.oracle.query_object_geometry(dest_role, obs_height_m=self._obs_height_m())
        if (not vis["visible"]) or geom["dist_xy_m"] > stand_dist + 0.18 or abs(geom["bearing_deg"]) > 28.0:
            self.approach_and_look(
                dest_role,
                stand_dist=stand_dist,
                keep_hand_side=hand,
                stage_id=f"approach_dest:{dest_role}",
            )
            geom = self.oracle.query_object_geometry(dest_role, obs_height_m=self._obs_height_m())

        c = np.asarray(geom["center_obs"], dtype=float)
        half = np.asarray(geom["half_extents"], dtype=float)
        y_sign = 1.0 if hand == "left" else -1.0
        # Keep destination comfortably inside the 0.51 m arm sphere without wasting a step when already reachable
        if c[0] > 0.43 or abs(c[1] - y_sign * 0.14) > 0.24:
            dx, dy = _clamp_walk_step(max(-0.15, float(c[0] - 0.35)), float(c[1] - y_sign * 0.14), max_step=0.35)
            if math.hypot(dx, dy) > 0.05:
                self.execute(
                    {"walk": {"target": [round(dx, 3), round(dy, 3)], "turn_deg": 0}, "hands": {hand: {"follow": "root"}}},
                    stage_id=f"align_dest:{dest_role}",
                )
                geom = self.oracle.query_object_geometry(dest_role, obs_height_m=self._obs_height_m())
                c = np.asarray(geom["center_obs"], dtype=float)
                half = np.asarray(geom["half_extents"], dtype=float)

        def _build_place_req(cur_c: np.ndarray, cur_half: np.ndarray, extra_lean: int = 0):
            top_z = float(cur_c[2] + cur_half[2])
            target_x = float(cur_c[0] - 0.015)
            target_y = float(cur_c[1] + y_sign * 0.018)
            if hand == "right" and target_y > 0.04:
                target_y = 0.04
            elif hand == "left" and target_y < -0.04:
                target_y = -0.04
            above = np.array([target_x, target_y, top_z + clearance_z], dtype=float)
            drop = np.array([target_x, target_y, top_z + drop_z_offset], dtype=float)
            l_deg = _round5((20 if drop[0] > 0.40 else (10 if drop[0] > 0.35 else 0)) + extra_lean, 0, 40)
            p0 = self._palm_obs(hand)
            w = retime_waypoints(
                p0,
                [{"position": above.tolist()}, {"position": drop.tolist()}],
                ref_speed_m_s=0.32,
                min_dur_s=0.40,
            )
            rq: dict[str, Any] = {"hands": {hand: {"waypoints": w, "grip": release_preset}}, "wait_s": 0.25}
            if l_deg > 0:
                rq["torso"] = {"pitch_deg": l_deg, "yaw_deg": 0}
                rq["body_duration_s"] = 1.2
            if drop[2] < 0.65:
                rq["height"] = round(float(np.clip(drop[2] - 0.04, 0.56, 0.72)), 3)
                rq["body_duration_s"] = 1.2
            return rq

        req = _build_place_req(c, half)
        res = self.execute(req, stage_id=stage)
        if not res.get("moved") and not self.is_terminal():
            m_sug = re.search(r"moving the body by about \(\s*([+-]?[0-9.]+),\s*([+-]?[0-9.]+)\s*\)", str(res.get("text", "")))
            if m_sug:
                sdx, sdy = _clamp_walk_step(float(m_sug.group(1)), float(m_sug.group(2)), max_step=0.16)
                if math.hypot(sdx, sdy) > 0.02:
                    self.execute(
                        {"walk": {"target": [round(sdx, 3), round(sdy, 3)], "turn_deg": 0}, "torso": {"pitch_deg": 0, "yaw_deg": 0}, "hands": {hand: {"follow": "root"}}},
                        stage_id=f"align_dest_retry:{dest_role}",
                        recovery_trigger="place_ik_step_adjust",
                    )
                    geom = self.oracle.query_object_geometry(dest_role, obs_height_m=self._obs_height_m())
                    c = np.asarray(geom["center_obs"], dtype=float)
                    half = np.asarray(geom["half_extents"], dtype=float)
            req_retry = _build_place_req(c, half, extra_lean=15)
            res = self.execute(req_retry, stage_id=stage, recovery_trigger="place_ik_torso_lean")

        # Smooth upward retreat clear of the placed object
        if not self.is_terminal():
            p_after = self._palm_obs(hand)
            retreat = np.array([max(0.20, p_after[0] - 0.08), p_after[1], p_after[2] + 0.12], dtype=float)
            ret_wps = retime_waypoints(p_after, [{"position": retreat.tolist()}], ref_speed_m_s=0.25)
            self.execute({"hands": {hand: {"waypoints": ret_wps}}, "torso": {"pitch_deg": 0, "yaw_deg": 0}, "body_duration_s": 1.0}, stage_id=f"retreat:{dest_role}")
        return {"ok": bool(res.get("moved")), "destination": dest_role, "result": res}

    def articulate_joint(
        self,
        role_or_joint: str | None = None,
        *,
        target_fraction: float = 0.75,
        hand: str = "auto",
        pull_steps: int = 3,
        stand_dist: float = 0.52,
        stage_id: str = "articulate",
    ) -> dict:
        """Primitive 5: Approach & observe articulated handle, grasp, and pull/push along exact slide/hinge trajectory."""
        self.set_stage(stage_id)
        art = self.oracle.query_articulated(role_or_joint, obs_height_m=self._obs_height_m())
        role_label = role_or_joint or "drawer"
        if not self.oracle.query_visibility(role_label)["visible"] or art["dist_xy_m"] > stand_dist + 0.16:
            self.approach_and_look(role_label, stand_dist=stand_dist, is_articulated=True, stage_id=f"approach:{role_label}")
            art = self.oracle.query_articulated(role_or_joint, obs_height_m=self._obs_height_m())

        h_obs = np.asarray(art["handle_obs"], dtype=float)
        side = ("left" if h_obs[1] >= 0.0 else "right") if hand == "auto" else hand
        y_sign = 1.0 if side == "left" else -1.0
        lo, hi = art["range"]
        target_q = lo + target_fraction * (hi - lo)
        delta_q = target_q - art["qpos"]
        is_slide_push = art["type"] == "slide" and delta_q < 0

        # Align into handle sweet spot only when genuinely outside reach
        # For slide push, keep open handle close (0.18..0.33 m) so a single arm stroke reaches closed end!
        min_x_ok = 0.18 if is_slide_push else 0.28
        max_x_ok = 0.33 if is_slide_push else 0.48
        if abs(h_obs[1] - y_sign * 0.10) > 0.14 or h_obs[0] > max_x_ok or h_obs[0] < min_x_ok:
            dx = float(h_obs[0] - (0.25 if is_slide_push else 0.37)) if (h_obs[0] > max_x_ok or h_obs[0] < min_x_ok) else 0.0
            dy = float(h_obs[1] - y_sign * 0.10) if abs(h_obs[1] - y_sign * 0.10) > 0.14 else 0.0
            dx, dy = _clamp_walk_step(dx, dy, max_step=0.28)
            if math.hypot(dx, dy) > 0.03:
                self.execute({"walk": {"target": [round(dx, 3), round(dy, 3)], "turn_deg": 0}}, stage_id=f"{stage_id}:align_handle")
                art = self.oracle.query_articulated(role_or_joint, obs_height_m=self._obs_height_m())
                h_obs = np.asarray(art["handle_obs"], dtype=float)

        pull_obs = self.oracle.world_vec_to_obs(np.asarray(art["pull_dir_world"], dtype=float))
        p_norm = float(np.linalg.norm(pull_obs))
        if p_norm > 1e-6:
            pull_obs /= p_norm

        if is_slide_push:
            # Valid palm-down single-call push (zero 1 s grip-close delay, stays comfortably inside step budget!)
            orient_push = {"palm": "down"}
            y_push = float(h_obs[1])
            if side == "right" and y_push > -0.07:
                y_push = -0.07
            elif side == "left" and y_push < 0.07:
                y_push = 0.07
            pre = np.array([float(max(0.18, h_obs[0] - 0.05)), y_push, float(h_obs[2] + 0.01)], dtype=float)
            total_disp = float(np.clip(abs(delta_q) + 0.09, 0.18, 0.28))
            push_end = h_obs + (-pull_obs) * total_disp
            push_end[1] = y_push
            push_end[2] = float(h_obs[2] + 0.01)
            if float(push_end[0]) > 0.44:
                push_end[0] = 0.44
            wps_push = retime_waypoints(
                self._palm_obs(side),
                [
                    {"position": pre.tolist(), "orientation": orient_push},
                    {"position": push_end.tolist(), "orientation": orient_push},
                ],
                ref_speed_m_s=0.22,
                min_dur_s=0.45,
            )
            push_req: dict[str, Any] = {"hands": {side: {"waypoints": wps_push}}, "wait_s": 1.1}
            if push_end[0] > 0.37:
                push_req["torso"] = {"pitch_deg": 15, "yaw_deg": 0}
                push_req["body_duration_s"] = 1.0
            if push_end[2] < 0.65:
                push_req["height"] = round(float(np.clip(push_end[2] - 0.05, 0.54, 0.72)), 3)
                push_req["body_duration_s"] = 1.2
            res = self.execute(push_req, stage_id=f"{stage_id}:push")
            art_after = self.oracle.query_articulated(role_or_joint, obs_height_m=self._obs_height_m())
            if art_after["open_fraction"] > max(0.12, target_fraction + 0.10) and not self.is_terminal():
                rem_push = float(np.clip(abs(art_after["qpos"] - target_q) + 0.05, 0.07, 0.18))
                res = self.execute(
                    {
                        "walk": {"target": [round(rem_push, 3), 0.0], "turn_deg": 0},
                        "torso": {"pitch_deg": 0, "yaw_deg": 0},
                        "hands": {side: {"follow": "root"}},
                        "wait_s": 1.1,
                    },
                    stage_id=f"{stage_id}:push_stepin",
                    recovery_trigger="drawer_short_push",
                )
                art_after = self.oracle.query_articulated(role_or_joint, obs_height_m=self._obs_height_m())
        else:
            # 1) Hook deeply behind handle bar cleanly for pull (z=+0.002 keeps curled fingers locked behind bar!)
            orient_h = {"palm": "down"} if art["type"] == "slide" else {"palm": "inward"}

            def _hook_handle(cur_h: np.ndarray, stg: str, trig: str | None = None) -> tuple[bool, np.ndarray]:
                pre_pt = np.array([float(cur_h[0] - 0.06), float(cur_h[1]), float(cur_h[2] + 0.065)], dtype=float)
                gr_pt = np.array([float(cur_h[0] - 0.014), float(cur_h[1]), float(cur_h[2] + 0.002)], dtype=float)
                if side == "right" and gr_pt[1] > -0.07:
                    gr_pt[1] = pre_pt[1] = -0.07
                elif side == "left" and gr_pt[1] < 0.07:
                    gr_pt[1] = pre_pt[1] = 0.07
                w_gr = retime_waypoints(
                    self._palm_obs(side),
                    [
                        {"position": pre_pt.tolist(), "orientation": orient_h},
                        {"position": gr_pt.tolist(), "orientation": orient_h},
                    ],
                    ref_speed_m_s=0.22,
                    min_dur_s=0.45,
                )
                rq: dict[str, Any] = {"hands": {side: {"waypoints": w_gr, "grip": "power"}}}
                leaned = False
                if gr_pt[0] > 0.39:
                    rq["torso"] = {"pitch_deg": 15, "yaw_deg": 0}
                    rq["body_duration_s"] = 1.0
                    leaned = True
                if gr_pt[2] < 0.65:
                    rq["height"] = round(float(np.clip(gr_pt[2] - 0.05, 0.54, 0.72)), 3)
                    rq["body_duration_s"] = 1.2
                self.execute(rq, stage_id=stg, recovery_trigger=trig)
                return leaned, gr_pt

            leaned_for_handle, grasp = _hook_handle(h_obs, f"{stage_id}:grasp_handle")

            # 2) Compute compliant pull trajectory along exact slide axis or hinge arc
            if art["type"] == "slide" and delta_q > 0 and pull_obs[0] < -0.5:
                if leaned_for_handle:
                    p_cur = self._palm_obs(side)
                    pull_end = np.array([max(0.18, float(p_cur[0] - (abs(delta_q) + 0.08))), float(p_cur[1]), float(p_cur[2])], dtype=float)
                    wps_pull = retime_waypoints(p_cur, [{"position": pull_end.tolist(), "orientation": orient_h}], ref_speed_m_s=0.16, min_dur_s=0.9)
                    res = self.execute(
                        {"hands": {side: {"waypoints": wps_pull}}, "torso": {"pitch_deg": 0, "yaw_deg": 0}, "body_duration_s": 1.0, "wait_s": 1.1},
                        stage_id=f"{stage_id}:pull",
                    )
                else:
                    step_back = float(np.clip(abs(delta_q) + 0.12, 0.22, 0.29))
                    res = self.execute(
                        {
                            "walk": {"target": [round(-step_back, 3), 0.0], "turn_deg": 0},
                            "hands": {side: {"follow": "root"}},
                            "wait_s": 1.1,
                        },
                        stage_id=f"{stage_id}:pull",
                    )
                art_after = self.oracle.query_articulated(role_or_joint, obs_height_m=self._obs_height_m())
                if art_after["open_fraction"] < target_fraction * 0.80 and not self.is_terminal():
                    # 1-shot re-hook & follow-up pull if fingers slipped halfway through the slide
                    p_cur = self._palm_obs(side)
                    lift_pt = np.array([max(0.20, float(p_cur[0] - 0.04)), float(p_cur[1]), float(p_cur[2] + 0.06)], dtype=float)
                    self.execute(
                        {"hands": {side: {"waypoints": retime_waypoints(p_cur, [{"position": lift_pt.tolist()}], ref_speed_m_s=0.25, min_dur_s=0.35), "grip": "open"}}},
                        stage_id=f"{stage_id}:reopen",
                        recovery_trigger="drawer_pull_slip_reopen",
                    )
                    if not self.is_terminal():
                        art_retry = self.oracle.query_articulated(role_or_joint, obs_height_m=self._obs_height_m())
                        h_retry = np.asarray(art_retry["handle_obs"], dtype=float)
                        lean_r, _ = _hook_handle(h_retry, f"{stage_id}:rehook", trig="drawer_pull_slip_rehook")
                        if not self.is_terminal():
                            rem_pull = float(np.clip(abs(target_q - art_retry["qpos"]) + 0.10, 0.14, 0.26))
                            if lean_r:
                                p_r = self._palm_obs(side)
                                pe = np.array([max(0.18, float(p_r[0] - rem_pull)), float(p_r[1]), float(p_r[2])], dtype=float)
                                res = self.execute(
                                    {"hands": {side: {"waypoints": retime_waypoints(p_r, [{"position": pe.tolist(), "orientation": orient_h}], ref_speed_m_s=0.16, min_dur_s=0.7)}}, "torso": {"pitch_deg": 0, "yaw_deg": 0}, "body_duration_s": 0.9, "wait_s": 1.1},
                                    stage_id=f"{stage_id}:repull",
                                    recovery_trigger="drawer_pull_slip_repull",
                                )
                            else:
                                res = self.execute(
                                    {"walk": {"target": [round(-rem_pull, 3), 0.0], "turn_deg": 0}, "hands": {side: {"follow": "root"}}, "wait_s": 1.1},
                                    stage_id=f"{stage_id}:repull",
                                    recovery_trigger="drawer_pull_slip_repull",
                                )
                            art_after = self.oracle.query_articulated(role_or_joint, obs_height_m=self._obs_height_m())
            else:
                pull_wps = []
                if art["type"] == "slide":
                    total_disp = float(np.clip(abs(delta_q) + 0.05, 0.14, 0.26))
                    sign = 1.0 if delta_q >= 0 else -1.0
                    for k in range(1, pull_steps + 1):
                        frac = k / pull_steps
                        pt = grasp + (sign * pull_obs) * (total_disp * frac)
                        pt[0] = max(0.16, float(pt[0]))
                        pull_wps.append({"position": pt.tolist(), "orientation": orient_h})
                else:
                    anchor_obs = self.oracle.world_to_obs(
                        np.asarray(art["anchor_world"], dtype=float), obs_height_m=self._obs_height_m()
                    )
                    r_vec = grasp[:2] - anchor_obs[:2]
                    for k in range(1, pull_steps + 1):
                        ang = delta_q * (k / pull_steps)
                        c, s = math.cos(ang), math.sin(ang)
                        nx = anchor_obs[0] + c * r_vec[0] - s * r_vec[1]
                        ny = anchor_obs[1] + s * r_vec[0] + c * r_vec[1]
                        pull_wps.append({"position": [max(0.16, nx), ny, float(grasp[2])], "orientation": orient_h})

                wps_pull = retime_waypoints(self._palm_obs(side), pull_wps, ref_speed_m_s=0.16, min_dur_s=0.50)
                res = self.execute({"hands": {side: {"waypoints": wps_pull}}, "wait_s": 1.1}, stage_id=f"{stage_id}:pull")
                art_after = self.oracle.query_articulated(role_or_joint, obs_height_m=self._obs_height_m())
        ok_art = (
            art_after["open_fraction"] <= max(0.15, target_fraction + 0.12)
            if delta_q < 0
            else art_after["open_fraction"] >= target_fraction * 0.80
        )
        return {
            "ok": bool(ok_art),
            "open_fraction": art_after["open_fraction"],
            "qpos": art_after["qpos"],
            "result": res,
        }

    def bimanual_carry(
        self,
        role: str,
        *,
        dest_xy_world: tuple[float, float] | None = None,
        lift_delta_z: float = 0.22,
        hold_s: float = 1.2,
        stand_dist: float = 0.54,
        stage_id: str = "bimanual_carry",
    ) -> dict:
        """Primitive 6: Dual-arm inward squeeze lift (+ optional carry to destination XY and release)."""
        self.set_stage(stage_id)
        self.approach_and_look(role, stand_dist=stand_dist, stage_id=f"{stage_id}:approach")
        geom = self.oracle.query_object_geometry(role, obs_height_m=self._obs_height_m())
        c = np.asarray(geom["center_obs"], dtype=float)
        half = np.asarray(geom["half_extents"], dtype=float)
        squeeze_y = max(0.04, float(half[1]) - 0.015)

        l_pre = [float(c[0] - 0.08), float(c[1] + half[1] + 0.08), float(c[2] + 0.04)]
        r_pre = [float(c[0] - 0.08), float(c[1] - half[1] - 0.08), float(c[2] + 0.04)]
        l_grip = [float(c[0]), float(c[1] + squeeze_y), float(c[2])]
        r_grip = [float(c[0]), float(c[1] - squeeze_y), float(c[2])]
        l_lift = [float(c[0] - 0.04), float(c[1] + squeeze_y), float(c[2] + lift_delta_z)]
        r_lift = [float(c[0] - 0.04), float(c[1] - squeeze_y), float(c[2] + lift_delta_z)]

        l_acq = retime_waypoints(
            self._palm_obs("left"),
            [
                {"position": l_pre, "orientation": {"palm": "inward"}},
                {"position": l_grip, "orientation": {"palm": "inward"}},
            ],
            ref_speed_m_s=0.18,
        )
        r_acq = retime_waypoints(
            self._palm_obs("right"),
            [
                {"position": r_pre, "orientation": {"palm": "inward"}},
                {"position": r_grip, "orientation": {"palm": "inward"}},
            ],
            ref_speed_m_s=0.18,
        )
        hand_spec = self.oracle.hand
        has_grip = bool(getattr(hand_spec, "grip", None))
        presets = getattr(hand_spec, "presets", {}) or {}
        grip_name = "power" if "power" in presets else "closed"
        l_cmd: dict[str, Any] = {"waypoints": l_acq}
        r_cmd: dict[str, Any] = {"waypoints": r_acq}
        if has_grip:
            l_cmd["grip"] = grip_name
            r_cmd["grip"] = grip_name
        acq_req: dict[str, Any] = {"hands": {"left": l_cmd, "right": r_cmd}}
        if c[2] < 0.65:
            acq_req["height"] = round(float(np.clip(c[2] - 0.02, 0.50, 0.72)), 3)
            acq_req["body_duration_s"] = 1.4
        acq_res = self.execute(acq_req, stage_id=f"{stage_id}:acquire")
        if not acq_res.get("moved") or self.is_terminal():
            return {"ok": False, "result": acq_res}

        l_lift_wps = retime_waypoints(
            self._palm_obs("left"),
            [{"position": l_lift, "orientation": {"palm": "inward"}}],
            ref_speed_m_s=0.18,
        )
        r_lift_wps = retime_waypoints(
            self._palm_obs("right"),
            [{"position": r_lift, "orientation": {"palm": "inward"}}],
            ref_speed_m_s=0.18,
        )
        lift_res = self.execute(
            {
                "hands": {"left": {"waypoints": l_lift_wps}, "right": {"waypoints": r_lift_wps}},
                "wait_s": round(float(hold_s), 2),
            },
            stage_id=f"{stage_id}:lift",
        )
        ok = bool(lift_res.get("moved"))
        last_res = lift_res
        if ok and dest_xy_world is not None and not self.is_terminal():
            dest_obs = self.oracle.world_to_obs(np.array([dest_xy_world[0], dest_xy_world[1], c[2]]), obs_height_m=self._obs_height_m())
            wx, wy = _clamp_walk_step(float(dest_obs[0]) - stand_dist, float(dest_obs[1]), max_step=0.65)
            carry_res = self.execute(
                {
                    "walk": {"target": [round(wx, 3), round(wy, 3)], "turn_deg": 0},
                    "hands": {"left": {"follow": "root"}, "right": {"follow": "root"}},
                },
                stage_id=f"{stage_id}:carry",
            )
            ok = bool(carry_res.get("moved"))
            last_res = carry_res
        return {"ok": ok, "result": last_res}
