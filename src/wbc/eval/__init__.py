"""Single-source-of-truth TaskSpec and layered deterministic verifier (V0-V5 + V_vis)."""

from wbc.eval.spec import TaskSpec, from_scene_spec, load_task_spec
from wbc.eval.verifier import verify

__all__ = ["TaskSpec", "from_scene_spec", "load_task_spec", "verify"]
