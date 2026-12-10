# HITCH Agentic Humanoid Data Pipeline RFC (Phase 0–2)

> Scope: Simulation-first validation & scalability proof for a teleop-free, visually grounded dual-track data pipeline on Unitree G1 (`g1_revo2_zedmini` and stock G1 profiles), evaluated with `gpt-6.2-sol (medium, ultrafast)` and `gemini-4-hydrogen (low/medium)` plus visual-only CAP.

## 1. Goal & Scope Boundary

- **Goal**: Upgrade HITCH from an evaluation harness into a modular, hardware-configurable data pipeline that produces validated dual-track datasets from the same visually grounded rollouts:
  - **Track 1 (VLA / Visuomotor)**: continuous 20 Hz synchronized sensorimotor streams (LeRobot v2 Parquet + MP4, dead-time excised, dual-level actions).
  - **Track 2 (RUA / VLM Agent)**: Fast-RUA-compatible concise non-thinking multi-turn JSONL + DPO failure/recovery labels + RL-ready deterministic verifier rewards.
- **In Scope (Pre-Phase-3)**:
  1. `EmbodimentProfile` registry (`g1_dex3_d455`, `g1_stock_d435_forearm`, `g1_revo2_zedmini`) with zero-code-change switching.
  2. BrainCo Revo2 MJCF + multi-primitive finger control (`open / power / pinch / lateral`) + ZED Mini simulation camera (`G1上盖.step` nominal extrinsics) + Revo2 reachability map.
  3. Single-source-of-truth `TaskSpec` (`(L, M, C)` grid) + embodiment-decoupled layered verifier (`V0–V5 + V_vis`).
  4. 20 Hz active-motion recorder + Track 1 (LeRobot v2) & Track 2 (Fast-RUA) exporters.
  5. 4-task vertical slice (`S1–S4`) + small-batch concurrent runner proving capability & scalability.
- **Out of Scope (Deferred to Phase 3+)**: Thousand-episode mass production, real-robot hardware drivers (only clean backend seams are reserved), and full downstream model training.

---

## 2. Core Contracts (4 Frozen Schemas)

### 2.1 `EmbodimentProfile` (`src/wbc/robot/profiles.py`)

Declarative hardware bundle selecting hand, camera, extrinsics, and safety thresholds via `--profile <name>` (or `WBC_PROFILE`):

```json
{
  "name": "g1_revo2_zedmini",
  "hand": "revo2",
  "camera_profile": "zed_mini",
  "camera_extrinsics": {
    "parent_link": "torso_link",
    "pos_m": [0.064, 0.0315, 0.515],
    "pitch_deg": 45.0,
    "baseline_m": 0.063,
    "hfov_deg": 90.0,
    "vfov_deg": 60.0,
    "width": 640,
    "height": 360,
    "min_depth_m": 0.15,
    "movable": false,
    "cad_source": "G1上盖.step (711_Head_002_D.step, y_sym=278.575mm, z=481..533mm)"
  },
  "hand_primitives": ["open", "power", "pinch", "lateral"]
}
```

- Preserves full backward compatibility with `WBC_HAND` and `camera_profile` CLI flags.
- `Hand` registry in `wbc.robot.hands` exposes `effector_geoms(model, side, mode)` so verifiers remain embodiment-agnostic across `dex3`, `revo2`, `rubber`, and `forearm`.

### 2.2 `TaskSpec` & Layered `verdict.json` (`src/wbc/eval/`)

One versioned `TaskSpec` compiles into **both** the public instruction (zero hidden thresholds) and the offline deterministic verifier:

```json
{
  "schema_version": 1,
  "task_id": "tabletop_pick_v1",
  "lmc": {"L": "L1", "M": "M2", "C": "C0"},
  "instruction_template": "Pick up the {item_label} and lift it at least {min_lift_cm:.0f} cm above the table, holding steady for {hold_s:.1f} s.",
  "objects": {"target": "item", "distractors": ["..."]},
  "goal": {"predicate": "lifted_hold", "min_lift_m": 0.05, "hold_s": 1.0},
  "contact_policy": {"allowed_modes": ["finger_pad", "palm"], "max_object_speed_m_s": 1.5, "max_distractor_shift_m": 0.05},
  "visibility_policy": {"min_visible_px": 80, "central_margin": 0.05, "min_valid_depth_ratio": 0.4},
  "robustness": {"mass_scale": [0.8, 1.2], "friction_scale": [0.8, 1.2]}
}
```

Verifier outputs `verdict.json` with independent layers:
- **`V0` Integrity**: complete contiguous physics log, finite states, no simulation explosion/NaN.
- **`V1` Goal State**: temporal/STL predicate check over continuous physical time windows (`lifted_hold`, `placed_in`, `placed_on`, `articulated_open`, `box_carry`).
- **`V2` Causal Process & Anti-Hacking**: object motion causally overlaps contact with allowed `effector_set` (e.g., Revo2 finger pads/palm for precision pick; forearm explicitly whitelisted for bimanual carry), speed cap (anti-fling), distractor stability cap.
- **`V3` Physical Safety**: existing HITCH `SAFETY` gate (`roll/pitch/gyro/pelvis_z/hf_jitter`) + Revo2 actuator saturation & self-collision checks.
- **`V4` Language & Subgoal Alignment**: target object ID matches instruction, distractor penalty, agent `finish(success=...)` matches physical `V1`.
- **`V5` Real2Sim Robustness**: optional multi-seed mass/friction perturbation replay yielding `robust_pass_rate`.
- **`V_vis` Visual Observability Gate (Hard Rule)**: before manipulation contact, target object must be visible in the ego camera (`visible_px`, valid depth, within FOV). Rejects blind/camera-misaligned rollouts for **both** Track 1 and Track 2.

### 2.3 Track 1: Visuomotor / VLA Export (LeRobot v2, `src/wbc/data/lerobot.py`)

- Recorded at 20 Hz during physics execution with explicit `active_motion` boolean mask (excising LLM deliberation stalls so static dead-time `< 5%`).
- Each frame aligns within `<= 50 ms` (1 frame):
  - `observation.images.ego`: MP4 video (`640x360`, H.264 via `ffmpeg`)
  - `observation.state`: 29-DoF body `qpos/qvel` + pelvis/IMU + hand joint state
  - `action.joint`: 29-DoF body targets + hand motor targets
  - `action.wbc`: high-level WBC/EE/pelvis/walk/hand-primitive command vector
  - `active_motion`, `timestamp`, `episode_index`, `frame_index`, `task_index`
- Supports exporting either full `V0–V3 + V_vis` passing episodes or verified sub-skill segments (`approach`/`grasp`) tagged with `segment_source`.

### 2.4 Track 2: RUA / VLM Agent Export (Fast-RUA Compatible, `src/wbc/data/fast_rua.py`)

- Strictly enforces `perception_mode == "visual_only"` and zero fabricated CoT.
- Emits `Fast-RUA` SFT structure:
  - `train.jsonl` / `val.jsonl` (episode-disjoint split)
  - `images/<sha256>.jpg` (deduplicated)
  - Sliding image window (`keep_initial=3`, `images_max=8`, `images_low=6`)
  - Concise `non-thinking` tool-call turns (`python` or MCP schema)
  - Separate `dpo_candidates.jsonl` preserving verified failure & recovery traces with exact `verdict.json` failure codes.

---

## 3. Vertical Slice & Acceptance Gate (15 Criteria)

4 validation tasks (`S1–S4`) run with `gpt-6.2-sol (medium, ultrafast)`, `gemini-4-hydrogen (low/medium)`, and visual-only CAP:
- **S1**: `tabletop_pick` (`L1/M2/C0`) — Revo2 precision pinch + `V2` pad contact + `V_vis`
- **S2**: `box_carry` (`L3/M4/C0`) — bimanual carry + forearm/palm whitelist + load balance
- **S3**: LocoManiLab native task (`HolodeckOpenDrawer_scene117` / `IThorKitchenApproachTableAndLiftApple_scene13`, `L2/M1-M3/C1-C2`) — Revo2 + ZED Mini on LocoManiLab + public `TaskSpec` contract + `native_success` parity
- **S4 (Scalability Probe)**: 1 new declarative `TaskSpec` + custom asset scene added with **0 lines** of verifier/recorder/exporter core code changed.

All 15 quantitative criteria (Embodiment Portability ×3, Verifier & Anti-Hacking ×3, Collection Capability ×2, Dual-Track Data Quality ×2, Scalability Proof ×4, plus zero regression on 56 existing tests) must pass via executed artifacts before completion.
