# HITCH Agentic Humanoid Data Pipeline RFC (v2 — Phase 0–3A)

> Scope: Simulation-first **Robot-Dev** dual-track data engine on Unitree G1 (`g1_revo2_zedmini` and stock G1 profiles), upgrading HITCH from a pure Robot-Use evaluation harness into a scalable, teleop-free data factory grounded on LocoManiLab assets.

## 1. Strategic Positioning (Robot-Use → Robot-Dev)

- **System 1 Data (Track 1 — VLA / Visuomotor)**: Flagship reasoning models (`Gemini-4 Neon High`, `GPT-6.2 Astra High`, `Claude Opus 5.5 High`) act **offline** as Robot-Dev engineers—writing, diagnosing, and refining parameterized **semi-privileged Teacher scripts** over 6 reusable whole-body primitives. Once a Teacher passes strict verification across seeds, mass production runs with **zero LLM in the loop** (view-aware pose/spawn expansion).
- **System 2 Data (Track 2 — RUA / VLM Agent)**: Pure visual Robot-Use (`public_mcp` + `visual_only`) remains integrated both as the **zero-teleop Storyboard seed** and as the clean source for Fast-RUA `non-thinking` SFT / DPO trajectories.
- **Modular Split-Readiness**: All Robot-Dev code lives cleanly in `src/wbc/dev/`, `src/wbc/eval/`, `src/wbc/data/`, and `src/wbc/teachers/` so the engine can be extracted into a standalone repository after Phase 3A with minimal glue changes.

---

## 2. Core Contracts (5 Frozen Schemas)

### 2.1 `EmbodimentProfile` (`src/wbc/robot/profiles.py`)
Declarative hardware bundle (`g1_rubber_d455`, `g1_dex3_d455`, `g1_stock_d435_forearm`, `g1_revo2_zedmini`) binding hand, camera extrinsics (`G1上盖.step` for ZED Mini: `pos=[0.064, 0.0315, 0.515] m`, `pitch=45°`, `90° HFOV`, `63 mm` baseline, `0.15 m` min depth), and hand primitives (`open / closed / power / pinch / lateral`). `WBC_PROFILE` automatically propagates to `WBC_HAND`.

### 2.2 Privileged Tiering Contract (`P0–P2`)
| Tier | Scope | Allowed Privileged Access | Hard Enforcement |
|---|---|---|---|
| **P0 (Dev & Eval)** | Scene setup, Teacher debugging, `V0–V5` verifier, DPO/RL rewards | Full simulator state & `scene_targets.json` | Never exported as observations or policy labels |
| **P1 (Semi-Privileged Teacher)** | Track 1 (VLA) scalable data generation (`src/wbc/dev/`) | Read-only object geometry, handle/axis metadata, visibility query, contact state | Mandatory `approach_and_look` before contact; no state teleport/weld; must pass **staged continuous `V_vis`** + **Pacing Gate**; tagged `tool_surface="privileged_teacher"` |
| **P2 (Visual RUA SFT)** | Track 2 (Fast-RUA) SFT export | **None** (`perception_mode == "visual_only"`, `tool_surface == "public_mcp"`) | Fail-closed: missing provenance or any `privileged_teacher` / `cap_internal` turn is strictly blocked from Track 2 SFT |

### 2.3 4-Field Per-Turn Provenance Contract
Every recorded episode (`episode.json`) and turn (`robot.jsonl`) carries:
- `execution_mode`: `"llm"` | `"cap"` | `"hybrid"` | `"robot_dev_teacher"`
- `turn_actor`: `"llm"` | `"cap"` | `"hybrid_cap"` | `"hybrid_llm_recovery"` | `"semi_privileged_teacher"`
- `tool_surface`: `"public_mcp"` | `"cap_internal"` | `"privileged_teacher"`
- `stage_id` & `recovery_trigger`: explicit storyboard stage label + failure trigger for recovery segments

### 2.4 `TaskSpec` & Verifier v2 (`src/wbc/eval/`)
Layered deterministic `verdict.json`:
- **`V0` Integrity**: contiguous physics log, finite states, no NaN/explosion.
- **`V1` Goal State**: temporal/STL predicates or unchanged LocoManiLab `native_success` + `genuine`.
- **`V2` Causal Process & Anti-Hacking**: sustained allowed effector contact overlapping target/articulated motion, speed cap (anti-fling), distractor stability cap.
- **`V3` Physical Safety**: `SAFETY` hardware gate (`roll/pitch/gyro/pelvis_z/hf_jitter`).
- **`V4` Language Alignment**: target match, distractor cleanliness, no premature `finish(success=true)`.
- **`V5` Robustness**: active-control mass/friction perturbation replay (`[0.8, 1.2]`) with real `deploy.yaml` PD gains.
- **`V_vis` Staged Continuous Visibility Gate (Fail-Closed)**:
  - Pre-grasp/approach window: `visible_frame_ratio >= 0.80` AND last `k=5` contiguous frames before contact unoccluded (`mujoco.mj_ray`).
  - Pre-place window (when destination/receptacle exists): destination container continuously visible prior to drop/release (`visible_frame_ratio >= 0.60`).
  - Unresolved target geom -> **fail-closed** (`passed: false`).
- **`V_pace` Pacing & Smoothness Gate**: validates active-motion dead-time (`< 5%`), velocity consistency (`p95/median`), and absence of excessive mid-motion stalls after arc-length retiming.

### 2.5 Dual-Track Exports (`src/wbc/data/`)
- **Track 1 (`LeRobot v2.1`)**: 20 Hz Parquet + H.264 MP4 + `meta/episodes_stats.jsonl`, `action.joint` (43-D) + `action.wbc` (14-D), dead-time `< 5%`, sync `<= 50 ms`, `actor_source` & `is_recovery` metadata. Admits `V0–V3 + V_vis + V_pace` passing episodes from `llm`, `cap`, `hybrid`, and `robot_dev_teacher`.
- **Track 2 (`Fast-RUA`)**: episode-disjoint `train.jsonl` / `val.jsonl`, SHA256 `images/`, sliding window, ordered `images`, `id`, `meta.episode`, `non-thinking` turns, plus `dpo_candidates.jsonl`. Strictly blocks `privileged_teacher` and `cap_internal` (`skipped_privileged` explicitly tracked).

---

## 3. Phase 3A Acceptance Gate (LocoManiLab Evaluation Suite)

Core 5 + Held-Out Suite on `g1_revo2_zedmini` (from locally cached official LocoManiLab `FloorPlan13` Kitchen + `FloorPlan329` Bedroom catalog):
- **T1** (`L2/M2/C0`): `IThorKitchenApproachTableAndLiftApple_scene13` (mobile approach + precision Revo2 scoop grasp + 30 cm / 1 s lift)
- **T2** (`L2/M3/C0`): `IThorKitchenApproachDrawerAndOpen_scene13` (mobile approach + articulated slide-drawer pull)
- **T3** (`L1/M3/C0`): `IThorKitchenCloseDrawer_scene13` (articulated slide-drawer push + hold)
- **T4** (`L0/M3/C0`): `IThorKitchenOpenDrawer_scene13` (articulated slide-drawer pull + hold)
- **T5** (`L2/M2/C2`): `IThorKitchenPickAppleAndTurnToTrash_scene13` (grasp + 180° turn + active re-observe trash can + drop)
- **T6 / T6b (Held-Out, 0 framework edits)**: `IThorKitchenApproachDrawerAndClose_scene13` (mobile approach + slide push) & `IThorBedroomCloseDrawer_scene329` (cross-room Bedroom bedside drawer)
- **HEFT + Revo2 Envelope Boundary Probes (E2)**: `IThorBedroomApproachStorageAndCloseBoxFlap_scene329` (floor flap `z=0.287 m`, hard reach limit), `IThorKitchenApproachCabinetAndOpen_scene13` (low squat `z=0.55 m` hinge sweep), and `IThorBedroomApproachDeskAndPutCanInBasket_scene329` (low desk `z=0.62 m` + Ø 7.5 cm smooth cylinder vs Revo2 aperture margin).

12 Hard Criteria (**A1–E2**):
- **A1–A3**: Staged continuous `V_vis` fail-closed + 3 new adversarial tests; arc-length retiming + `V_pace`; 4-field provenance + 0% privileged leak into Track 2 SFT.
- **B1–B2**: Flagship Coding Agent auto-synthesizes/refines Base Teachers (<= 5 iterations) passing >= 4/5 of T1–T5 (full denominator reported) + Held-Out T6 with 0 framework code edits.
- **C1–C3**: Zero-LLM view-aware pose/spawn expansion >= 10 seeds/task (>= 50 rollouts), >= 70% end-to-end yield, <= 45 s/ep avg wall-time, `V5 robust_pass_rate >= 0.75` on sampled rollouts.
- **D1–D2**: Unified Track 1 LeRobot v2.1 >= 40 valid episodes (including perturbation recovery); Track 2 Fast-RUA with >= 2 pure-visual LocoManiLab seeds and verified `skipped_privileged > 0`.
- **E1–E2**: 69/69 legacy tests + new tests green, GPT-6.2 Astra High Fast independent Code Review P0/P1 clean, and quantitative HEFT physical envelope boundary report.
