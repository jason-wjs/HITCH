"""Bimanual box carry (Sim2Real pre-flight scene): crouch/lean to hug a cardboard box off a low stool,
stand up, walk around the stool in an L-shaped offset layout to a table, and place the box onto the table
using fixed rubber hands (WBC_HAND=rubber) or bare wrists (WBC_HAND=forearm) and the fixed built-in D435 camera.
``box_lift`` is its first half: lift the box off the stool and hold it.
"""

from __future__ import annotations

import numpy as np

from wbc_link_server.scenes import household, household_materials

KIND = "box_carry"
LIFT_KIND = "box_lift"
HOLD_SECONDS = 5.0  # box_lift: the box held clear of the stool this long, continuously
build = household.build


def make_scene(seed: int = 0) -> dict:
    """L-shaped offset bypass layout matching real-robot lab parameters.

    Seed 0 uses the nominal golden dimensions:
      - Box: 22 cm deep x 26 cm wide x 20 cm high, 0.50 kg, matte textured cardboard
      - Low stool: 38 x 38 cm top, 0.52 m high, at [0.58, 0.0] directly in front of the robot
      - Target table: 66 x 90 cm top, 0.75 m high, offset to the right-front at [1.25, -0.85]
    Non-zero seeds apply small bounded variations in box size/mass, stool/table heights, and table side.
    """
    rng = np.random.default_rng([seed, 2601])
    if seed == 0:
        box_depth, box_width, box_height = 0.22, 0.26, 0.20
        box_mass = 0.50
        stool_h = 0.52
        table_h = 0.75
        side = -1.0  # right-front offset
        stool_xy = [0.58, 0.0]
        table_xy = [1.25, -0.85]
        box_yaw = 0.0
    else:
        box_depth = float(rng.uniform(0.20, 0.24))
        box_width = float(rng.uniform(0.23, 0.29))
        box_height = float(rng.uniform(0.18, 0.23))
        box_mass = float(rng.uniform(0.38, 0.68))
        stool_h = float(rng.uniform(0.48, 0.58))
        table_h = float(rng.uniform(0.71, 0.79))
        side = float(rng.choice((-1.0, 1.0)))
        stool_xy = [float(rng.uniform(0.54, 0.62)), float(rng.uniform(-0.04, 0.04))]
        table_xy = [float(rng.uniform(1.18, 1.35)), side * float(rng.uniform(0.82, 0.96))]
        box_yaw = float(rng.uniform(-0.08, 0.08))

    stool_half = [0.19, 0.19]
    table_half = [0.33, 0.45]
    stool = {
        "id": "source",
        "kind": "stool",
        "center": stool_xy,
        "yaw": 0.0,
        "half_xy": stool_half,
        "height": stool_h,
        "board": 0.035,
        "surfaces": [{"geom": "source_support_0", "shape": "rect", "height": stool_h, "half_xy": stool_half}],
    }
    table = {
        "id": "destination",
        "kind": "table",
        "center": table_xy,
        "yaw": 0.0,
        "half_xy": table_half,
        "height": table_h,
        "board": 0.04,
        "surfaces": [{"geom": "destination_support_0", "shape": "rect", "height": table_h, "half_xy": table_half}],
    }

    hx, hy, hz = box_depth / 2, box_width / 2, box_height / 2
    # Visual-only tape/label strips give realistic texture for RGB & stereo matching without affecting physics.
    visual_tags = [
        {"name": "top_tape_a", "pos": [0.0, -0.05, hz + 0.0005], "rgba": [0.88, 0.80, 0.64, 1.0]},
        {"name": "top_tape_b", "pos": [0.0, 0.05, hz + 0.0005], "rgba": [0.88, 0.80, 0.64, 1.0]},
        {"name": "top_mark", "pos": [-0.04, 0.0, hz + 0.0005], "rgba": [0.22, 0.24, 0.28, 1.0]},
    ]
    box_xy = [stool_xy[0] - 0.03, stool_xy[1]]
    box_obj = {
        "name": "carry_box",
        "type": "box",
        "pos": [box_xy[0], box_xy[1], stool_h + hz + 0.002],
        "size": [hx, hy, hz],
        "mass": box_mass,
        "dynamic": True,
        "rgba": [0.68, 0.49, 0.30, 1.0],
        "friction": [0.75, 0.01, 0.0001],
        "condim": 4,
        "yaw": box_yaw,
        "visual_tags": visual_tags,
    }

    side_word = "to the right and ahead" if side < 0 else "to the left and ahead"
    instruction = (
        f"Pick up the brown cardboard box from the low stool in front of you with both hands, "
        f"carry it around the stool to the rectangular table {side_word}, and place it securely on the table. "
        "Release both hands clear of the box and remain standing."
    )
    materials = household_materials.sample(seed)
    return {
        "kind": KIND,
        "seed": seed,
        "objects": [box_obj],
        "furniture": [stool, table],
        "fixtures": [],
        "appearance": {"materials": materials},
        "settle_seconds": 0.3,
        "initial_offset": {"heading_deg": 0.0},
        "task": {"instruction": instruction},
        "task_spec": {
            "goal": "box_carry",
            "item": "carry_box",
            "item_family": "box",
            "item_height": box_height,
            "item_half_xyz": [hx, hy, hz],
            "item_mass_kg": box_mass,
            "source": {"centre": stool_xy, "half": stool_half, "height": stool_h},
            "destination": {
                "name": "destination_support_0",
                "type": "table",
                "centre": table_xy,
                "yaw": 0.0,
                "half": table_half,
                "base_z": table_h,
                "floor_z": 0.0,
                "on": "destination",
            },
        },
    }


def make_lift_scene(seed: int = 0) -> dict:
    """``box_lift``: the same low stool and cardboard box as ``make_scene`` (same seed), no table; the task is to lift
    the box clear of the stool between both bare wrists and hold it there for HOLD_SECONDS."""
    spec = make_scene(seed)
    task = spec["task_spec"]
    del task["destination"]
    spec["furniture"] = [f for f in spec["furniture"] if f["id"] == "source"]
    spec["kind"] = LIFT_KIND
    spec["task"] = {
        "instruction": (
            "Walk up to the brown cardboard box on the low stool in front of you, squat, and grasp it between the "
            "inner surfaces of both bare wrists and forearms. Lift it fully clear of the stool and hold it steadily "
            f"in place for {HOLD_SECONDS:g} consecutive seconds while remaining standing."
        )
    }
    task.update(goal="box_lift", hold_seconds=HOLD_SECONDS)
    return spec
