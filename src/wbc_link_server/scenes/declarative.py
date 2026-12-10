"""Generic declarative scene builder driven purely by a TaskSpec YAML/JSON file.

Allows onboarding new tasks and Real2Sim assets with zero new Python scene or verifier code:
specify ``WBC_TASK_SPEC=/path/to/spec.yaml`` and connect to ``sim://declarative?seed=0&camera=zed_mini``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from wbc.eval.spec import load_task_spec
from wbc_link_server.scenes import household, household_materials

KIND = "declarative"
build = household.build


def make_scene(seed: int = 0, spec_path: str | Path | None = None) -> dict:
    path = Path(spec_path or os.environ.get("WBC_TASK_SPEC", ""))
    if not path.is_file():
        raise ValueError(f"declarative scene requires an existing WBC_TASK_SPEC file, got {str(path)!r}")
    spec = load_task_spec(path)
    cfg = spec.scene_config or {}
    rng = np.random.default_rng([seed, abs(hash(spec.task_id)) % (2**31)])

    table_xy = list(cfg.get("table_xy", [0.62, 0.0]))
    table_half = list(cfg.get("table_half_xy", [0.28, 0.42]))
    table_h = float(cfg.get("table_height", 0.72))
    jitter = float(cfg.get("object_jitter_m", 0.02)) if seed != 0 else 0.0

    furniture = [
        {
            "id": "source",
            "kind": "table",
            "center": table_xy,
            "yaw": 0.0,
            "half_xy": table_half,
            "height": table_h,
            "board": 0.04,
            "surfaces": [{"geom": "source_support_0", "shape": "rect", "height": table_h, "half_xy": table_half}],
        }
    ]

    objects = []
    for raw_obj in cfg.get("objects", []):
        obj = dict(raw_obj)
        rel_xy = obj.pop("rel_xy", [0.0, 0.0])
        dx = float(rng.uniform(-jitter, jitter)) if jitter > 0 else 0.0
        dy = float(rng.uniform(-jitter, jitter)) if jitter > 0 else 0.0
        size = obj["size"]
        half_z = float(size[0] if obj["type"] == "sphere" else (size[1] if obj["type"] == "cylinder" else size[2]))
        obj["pos"] = [table_xy[0] + float(rel_xy[0]) + dx, table_xy[1] + float(rel_xy[1]) + dy, table_h + half_z + 0.002]
        obj.setdefault("dynamic", True)
        obj.setdefault("mass", 0.15)
        obj.setdefault("friction", [0.8, 0.01, 0.0001])
        obj.setdefault("condim", 4)
        objects.append(obj)

    fixtures = []
    destination_facts = None
    if "destination" in cfg:
        d = cfg["destination"]
        d_xy = [table_xy[0] + float(d["rel_xy"][0]), table_xy[1] + float(d["rel_xy"][1])]
        hx, hy = float(d["half_xy"][0]), float(d["half_xy"][1])
        thick = 0.006
        fixtures.append(
            {
                "name": "destination",
                "pos": [d_xy[0], d_xy[1], table_h],
                "yaw": 0.0,
                "geoms": [
                    {
                        "name": "mat",
                        "type": "box",
                        "pos": [0.0, 0.0, thick / 2.0],
                        "size": [hx, hy, thick / 2.0],
                        "rgba": d.get("rgba", [0.15, 0.55, 0.85, 1.0]),
                    }
                ],
            }
        )
        destination_facts = {
            "type": d.get("type", "mat"),
            "centre": d_xy,
            "yaw": 0.0,
            "half": [hx, hy],
            "base_z": table_h,
            "floor_z": thick,
        }

    # Embed destination & item geometry into canonical TaskSpec so offline verifier needs zero extra code
    spec_dict = spec.to_json()
    target_name = spec_dict["objects"]["target"]
    target_obj = next((o for o in objects if o["name"] == target_name), None)
    if target_obj is not None:
        sz = target_obj["size"]
        if target_obj["type"] == "sphere":
            spec_dict["objects"]["item_height"] = 2.0 * float(sz[0])
            spec_dict["objects"]["item_half_xyz"] = [float(sz[0])] * 3
        elif target_obj["type"] == "cylinder":
            spec_dict["objects"]["item_height"] = 2.0 * float(sz[1])
            spec_dict["objects"]["item_half_xyz"] = [float(sz[0]), float(sz[0]), float(sz[1])]
        else:
            spec_dict["objects"]["item_height"] = 2.0 * float(sz[2])
            spec_dict["objects"]["item_half_xyz"] = [float(v) for v in sz]
    if destination_facts is not None:
        spec_dict["objects"]["destination"] = destination_facts

    materials = household_materials.sample(seed)
    return {
        "kind": KIND,
        "seed": seed,
        "spec_file": str(path),
        "appearance": {"materials": materials},
        "furniture": furniture,
        "fixtures": fixtures,
        "objects": objects,
        "settle_seconds": 0.4,
        "initial_offset": {"heading_deg": 0.0},
        "task": {"instruction": spec.instruction},
        "canonical_task_spec": spec_dict,
    }
