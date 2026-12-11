"""Versioned declarative TaskSpec: single source of truth for public instruction + offline verifier.

One TaskSpec defines:
- Orthogonal capability tags ``lmc`` = {L, M, C}
- Unambiguous public instruction template (exposing exact success thresholds so the agent never faces hidden rules)
- Offline verification rules (goal predicate, contact causality whitelist, visibility policy, Real2Sim robustness bounds)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    lmc: dict[str, str]
    instruction: str
    objects: dict
    goal: dict
    contact_policy: dict = field(
        default_factory=lambda: {
            "allowed_modes": ["finger_pad", "palm"],
            "min_contact_s": 0.12,
            "contact_dist_m": 0.02,
            "max_object_speed_m_s": 2.0,
            "max_distractor_shift_m": 0.06,
        }
    )
    visibility_policy: dict = field(
        default_factory=lambda: {
            "min_visible_px": 40,
            "central_margin": 0.02,
            "min_valid_depth_ratio": 0.25,
            "min_approach_visible_ratio": 0.80,
            "last_k_frames": 5,
            "destination_min_visible_ratio": 0.60,
            "destination_last_k_frames": 3,
        }
    )
    pacing_policy: dict = field(
        default_factory=lambda: {
            "max_active_dead_time_ratio": 0.15,
            "max_active_stall_s": 2.5,
            "max_p95_to_median_speed": 8.0,
        }
    )
    robustness: dict = field(default_factory=lambda: {"mass_scale": [0.85, 1.15], "friction_scale": [0.85, 1.15]})
    dr_policy: dict = field(
        default_factory=lambda: {
            "approach_landmark": "target",
            "max_initial_bearing_deg": None,
            "allow_out_of_fov_sweep": True,
            "sweep_dir": 1,
            "in_fov_dx_range": [-0.25, 0.35],
            "in_fov_dy_range": [-0.30, 0.30],
            "in_fov_yaw_range": [-42.0, 42.0],
            "out_of_fov_bearing_sectors": [[-105.0, -80.0], [-75.0, -55.0], [55.0, 75.0], [80.0, 105.0]],
            "max_pre_lockon_ratio": 0.55,
        }
    )
    schema_version: int = 2
    scene_config: dict | None = None

    def to_json(self) -> dict:
        return asdict(self)


def render_instruction(template: str, params: dict) -> str:
    return template.format(**params)


def load_task_spec(path: Path) -> TaskSpec:
    """Load a declarative TaskSpec YAML or JSON file and compile its public instruction."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text()) if path.suffix.lower() in (".yaml", ".yml") else json.loads(path.read_text())
    goal = dict(raw["goal"])
    objects = dict(raw["objects"])
    params = {
        "item_label": objects.get("label", objects.get("target", "object")),
        "destination_label": objects.get("destination_label", "destination"),
        "min_lift_cm": round(float(goal.get("min_lift_m", 0.03)) * 100.0, 1),
        "hold_s": float(goal.get("hold_s", 1.0)),
    }
    instruction = raw.get("instruction") or render_instruction(raw["instruction_template"], params)
    defaults = TaskSpec(task_id="", lmc={}, instruction="", objects={}, goal={})
    return TaskSpec(
        schema_version=int(raw.get("schema_version", 1)),
        task_id=str(raw["task_id"]),
        lmc=dict(raw["lmc"]),
        instruction=instruction,
        objects=objects,
        goal=goal,
        contact_policy={**defaults.contact_policy, **(raw.get("contact_policy") or {})},
        visibility_policy={**defaults.visibility_policy, **(raw.get("visibility_policy") or {})},
        pacing_policy={**defaults.pacing_policy, **(raw.get("pacing_policy") or {})},
        robustness={**defaults.robustness, **(raw.get("robustness") or {})},
        dr_policy={**defaults.dr_policy, **(raw.get("dr_policy") or {})},
        scene_config=raw.get("scene_config"),
    )


# Public contract enrichments for native LocoManiLab tasks whose raw prompts omit hidden height/hold thresholds.
LOCOMANILAB_CONTRACTS: dict[str, dict] = {
    "IThorKitchenApproachTableAndLiftApple_scene13": {
        "lmc": {"L": "L2", "M": "M2", "C": "C0"},
        "extra_instruction": "Lift the apple at least 30 cm above the table and hold it steady for at least 1.0 s.",
        "min_lift_m": 0.30,
        "hold_s": 1.0,
        "target_hint": "apple",
        "dr_policy": {
            "approach_landmark": "support_footprint",
            "allow_out_of_fov_sweep": False,
            "in_fov_dx_range": [0.0, 0.45],
            "in_fov_dy_range": [-0.35, 0.35],
            "in_fov_yaw_range": [-35.0, 60.0],
        },
    },
    "IThorBedroomApproachDeskAndPutCanInBasket_scene329": {
        "lmc": {"L": "L2", "M": "M1", "C": "C1"},
        "extra_instruction": "Walk to the desk, pick up the can, observe the basket, and place the can cleanly inside the basket.",
        "min_lift_m": 0.05,
        "hold_s": 0.5,
        "target_hint": "item",
        "destination_hint": "receptacle",
    },
    "IThorBedroomApproachDeskAndPutCanThenBoxedFoodInBasket_scene329": {
        "lmc": {"L": "L2", "M": "M1", "C": "C2"},
        "extra_instruction": "Walk to the desk, place the can into the basket, then place the boxed food into the same basket.",
        "min_lift_m": 0.05,
        "hold_s": 0.5,
        "target_hint": "can",
        "destination_hint": "basket",
        "ordered_targets": [("can", "basket"), ("boxed_food", "basket")],
    },
    "IThorBedroomApproachDeskAndPutBoxedFoodInBasket_scene329": {
        "lmc": {"L": "L2", "M": "M1", "C": "C1"},
        "extra_instruction": "Walk to the desk, pick up the boxed food, observe the basket, and place the boxed food inside the basket.",
        "min_lift_m": 0.05,
        "hold_s": 0.5,
        "target_hint": "item",
        "destination_hint": "receptacle",
    },
    "IThorKitchenOpenDrawer_scene13": {
        "lmc": {"L": "L1", "M": "M3", "C": "C0"},
        "extra_instruction": "Pull the drawer open cleanly along its slide axis without losing balance.",
        "target_hint": "drawer",
        "is_articulated": True,
        "dr_policy": {
            "max_initial_bearing_deg": 25.0,
            "allow_out_of_fov_sweep": False,
            "in_fov_dx_range": [-0.12, 0.08],
            "in_fov_dy_range": [-0.12, 0.12],
            "in_fov_yaw_range": [-20.0, 40.0],
        },
    },
    "IThorKitchenApproachDrawerAndOpen_scene13": {
        "lmc": {"L": "L2", "M": "M3", "C": "C0"},
        "extra_instruction": "Walk to the kitchen drawer and pull it open cleanly along its slide axis.",
        "target_hint": "drawer",
        "is_articulated": True,
        "dr_policy": {
            "approach_landmark": "target",
            "allow_out_of_fov_sweep": True,
            "sweep_dir": 1,
            "in_fov_dx_range": [-0.25, 0.40],
            "in_fov_dy_range": [-0.35, 0.35],
            "in_fov_yaw_range": [-42.0, 42.0],
        },
    },
    "IThorKitchenCloseDrawer_scene13": {
        "lmc": {"L": "L1", "M": "M3", "C": "C0"},
        "extra_instruction": "Push the open kitchen drawer cleanly shut along its slide axis and hold steady.",
        "target_hint": "drawer",
        "is_articulated": True,
        "dr_policy": {
            "max_initial_bearing_deg": 25.0,
            "allow_out_of_fov_sweep": False,
            "in_fov_dx_range": [-0.12, 0.08],
            "in_fov_dy_range": [-0.12, 0.12],
            "in_fov_yaw_range": [-20.0, 40.0],
        },
    },
    "IThorKitchenApproachDrawerAndClose_scene13": {
        "lmc": {"L": "L2", "M": "M3", "C": "C0"},
        "extra_instruction": "Walk to the open kitchen drawer and push it cleanly shut along its slide axis.",
        "target_hint": "drawer",
        "is_articulated": True,
    },
    "IThorBedroomCloseDrawer_scene329": {
        "lmc": {"L": "L1", "M": "M3", "C": "C0"},
        "extra_instruction": "Push the open bedside drawer cleanly shut along its slide axis and hold steady.",
        "target_hint": "drawer",
        "is_articulated": True,
        "dr_policy": {
            "max_initial_bearing_deg": 25.0,
            "allow_out_of_fov_sweep": False,
            "in_fov_dx_range": [-0.12, 0.08],
            "in_fov_dy_range": [-0.12, 0.12],
            "in_fov_yaw_range": [-20.0, 40.0],
        },
    },
    "IThorKitchenApproachCabinetAndOpen_scene13": {
        "lmc": {"L": "L2", "M": "M3", "C": "C0"},
        "extra_instruction": "Walk to the cabinet and swing its door open cleanly along its hinge arc.",
        "target_hint": "cabinet",
        "is_articulated": True,
    },
    "IThorKitchenPickAppleAndTurnToTrash_scene13": {
        "lmc": {"L": "L2", "M": "M2", "C": "C2"},
        "extra_instruction": "Pick up the apple from the table, turn around to face the trash can behind you, and drop the apple inside.",
        "min_lift_m": 0.05,
        "hold_s": 0.5,
        "target_hint": "apple",
        "destination_hint": "trash_can",
    },
    "HolodeckOpenDrawer_scene117": {
        "lmc": {"L": "L2", "M": "M3", "C": "C1"},
        "extra_instruction": "Pull the dresser drawer closest to the desk open cleanly without knocking nearby objects.",
        "target_hint": "drawer",
        "is_articulated": True,
    },
}


def from_scene_spec(scene_spec: dict) -> TaskSpec:
    """Build a canonical TaskSpec from a simulator directory's ``scene_spec.json``."""
    if "canonical_task_spec" in scene_spec:
        raw = dict(scene_spec["canonical_task_spec"])
        defaults = TaskSpec(task_id="", lmc={}, instruction="", objects={}, goal={})
        raw["visibility_policy"] = {**defaults.visibility_policy, **(raw.get("visibility_policy") or {})}
        raw["pacing_policy"] = {**defaults.pacing_policy, **(raw.get("pacing_policy") or {})}
        raw["dr_policy"] = {**defaults.dr_policy, **(raw.get("dr_policy") or {})}
        return TaskSpec(**raw)
    kind = scene_spec.get("kind", "unknown")
    base_instruction = (scene_spec.get("task") or {}).get("instruction", "")
    ts = scene_spec.get("task_spec") or {}

    if kind == "locomanilab":
        btask = scene_spec.get("benchmark_task", "locomanilab")
        contract = LOCOMANILAB_CONTRACTS.get(btask, {})
        defaults = TaskSpec(task_id="", lmc={}, instruction="", objects={}, goal={})
        contract_dr = dict(contract.get("dr_policy") or {})
        dr_policy = {**defaults.dr_policy, **contract_dr}
        if "in front of you" in base_instruction.lower() and "max_initial_bearing_deg" not in contract_dr:
            dr_policy["max_initial_bearing_deg"] = 25.0
            dr_policy["allow_out_of_fov_sweep"] = False
        instruction = base_instruction
        if contract.get("extra_instruction") and contract["extra_instruction"] not in instruction:
            instruction = f"{instruction.rstrip('.')}. {contract['extra_instruction']}"
        objs = {"target": contract.get("target_hint", ""), "distractors": []}
        if contract.get("destination_hint"):
            objs["destination_hint"] = contract["destination_hint"]
        if contract.get("ordered_targets"):
            objs["ordered_targets"] = [list(p) for p in contract["ordered_targets"]]
        return TaskSpec(
            task_id=btask,
            lmc=contract.get("lmc", {"L": "L2", "M": "M1", "C": "C2"}),
            instruction=instruction,
            objects=objs,
            goal={
                "predicate": "native_benchmark",
                "min_lift_m": contract.get("min_lift_m", 0.05),
                "hold_s": contract.get("hold_s", 1.0),
                "is_articulated": bool(contract.get("is_articulated", False)),
            },
            dr_policy=dr_policy,
        )

    item = ts.get("item", "")
    distractors = [
        obj["name"]
        for obj in scene_spec.get("objects", [])
        if obj.get("dynamic") and obj.get("name") and obj.get("name") != item
    ]
    goal_kind = ts.get("goal", kind)
    if goal_kind == "box_lift":
        hold_s = float(ts.get("hold_seconds", 5.0))
        return TaskSpec(
            task_id=f"box_lift_seed{scene_spec.get('seed', 0)}",
            lmc={"L": "L3", "M": "M4", "C": "C0"},
            instruction=base_instruction
            or f"Lift the box at least 3 cm clear of the stool and hold it upright for {hold_s:.1f} s.",
            objects={
                "target": item,
                "distractors": distractors,
                "item_half_xyz": ts.get("item_half_xyz"),
                "support_z": float(ts["source"]["height"]) if "source" in ts else None,
            },
            goal={"predicate": "lifted_hold", "min_lift_m": 0.03, "hold_s": hold_s},
            contact_policy={
                "allowed_modes": ["forearm", "palm", "finger_pad"],
                "min_contact_s": 0.15,
                "contact_dist_m": 0.025,
                "max_object_speed_m_s": 2.0,
                "max_distractor_shift_m": 0.06,
            },
        )
    if goal_kind == "box_carry":
        return TaskSpec(
            task_id=f"box_carry_seed{scene_spec.get('seed', 0)}",
            lmc={"L": "L3", "M": "M4", "C": "C2"},
            instruction=base_instruction
            or "Lift the box off the stool, carry it to the table, place it flat, and release both hands clear.",
            objects={
                "target": item,
                "distractors": distractors,
                "destination": ts.get("destination"),
                "item_height": ts.get("item_height"),
                "item_half_xyz": ts.get("item_half_xyz"),
            },
            goal={"predicate": "box_carry", "min_lift_m": 0.03, "margin_m": 0.025, "min_hand_clearance_m": 0.03},
            contact_policy={
                "allowed_modes": ["forearm", "palm", "finger_pad"],
                "min_contact_s": 0.15,
                "contact_dist_m": 0.025,
                "max_object_speed_m_s": 2.0,
                "max_distractor_shift_m": 0.06,
            },
        )
    if goal_kind == "pick":
        return TaskSpec(
            task_id=f"tabletop_pick_seed{scene_spec.get('seed', 0)}",
            lmc={"L": "L1", "M": "M2", "C": "C1" if distractors else "C0"},
            instruction=base_instruction
            or "Pick up the target object and lift it at least 3 cm above the table while staying upright.",
            objects={
                "target": item,
                "distractors": distractors,
                "item_height": ts.get("item_height"),
                "item_half_xyz": ts.get("item_half_xyz"),
            },
            goal={"predicate": "lifted_hold", "min_lift_m": 0.03, "hold_s": 0.2},
            contact_policy={
                "allowed_modes": ["finger_pad", "palm"],
                "min_contact_s": 0.10,
                "contact_dist_m": 0.02,
                "max_object_speed_m_s": 2.0,
                "max_distractor_shift_m": 0.06,
            },
        )
    # tabletop place (bin / bucket / mat / disk)
    dest = ts.get("destination") or {}
    pred = "placed_in" if dest.get("type") in ("bin", "bucket") else "placed_on"
    return TaskSpec(
        task_id=f"tabletop_place_seed{scene_spec.get('seed', 0)}",
        lmc={"L": "L2", "M": "M2", "C": "C1" if distractors else "C0"},
        instruction=base_instruction,
        objects={
            "target": item,
            "distractors": distractors,
            "destination": dest,
            "item_height": ts.get("item_height"),
            "item_half_xyz": ts.get("item_half_xyz"),
        },
        goal={"predicate": pred, "min_lift_m": 0.03, "margin_m": 0.02},
        contact_policy={
            "allowed_modes": ["finger_pad", "palm"],
            "min_contact_s": 0.10,
            "contact_dist_m": 0.02,
            "max_object_speed_m_s": 2.0,
            "max_distractor_shift_m": 0.06,
        },
    )
