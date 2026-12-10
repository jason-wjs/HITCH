"""Track 2 Exporter: Fast-RUA compatible concise non-thinking SFT JSONL + DPO failure/recovery pool.

Matches ``roboterax/Fast-RUA``'s ``sft/scripts/export_episodes_to_sft.py`` schema:
- ``train.jsonl`` and ``val.jsonl`` with episode-disjoint splitting
- Deduplicated relative image paths ``images/<sha256>.jpg``
- Sliding image window (keep initial images + newest images)
- Concise non-thinking tool-call turns (zero fabricated CoT)
- Strict ``perception_mode == "visual_only"`` enforcement
- Separate ``dpo_candidates.jsonl`` for verified failure/recovery traces
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

from wbc.coding.mcp_server import tool_list, vlm_image


def fast_rua_tool_schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": item["name"],
                "description": item["description"],
                "parameters": item["inputSchema"],
            },
        }
        for item in tool_list()
    ]


class ImageStore:
    """Content-addressed deduplicated JPEG store (``images/<sha256>.jpg``)."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.img_dir = self.out_dir / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.seen: dict[str, str] = {}

    def add_file(self, src: Path, *, annotate_ticks: bool = True) -> str:
        src = Path(src)
        raw = vlm_image(src) if annotate_ticks else src.read_bytes()
        key = hashlib.sha256(raw).hexdigest()
        if key not in self.seen:
            rel = f"images/{key}.jpg"
            dst = self.out_dir / rel
            if not dst.exists():
                dst.write_bytes(raw)
            self.seen[key] = rel
        return self.seen[key]


def apply_image_window(messages: list[dict], images_max: int = 8, images_low: int = 6, keep_initial: int = 3) -> list[dict]:
    """Match Fast-RUA's sliding image window: preserve initial views + newest observations."""
    if images_max <= 0:
        return messages
    pic_positions: list[tuple[int, int]] = []
    for mi, msg in enumerate(messages):
        content = msg.get("content")
        if isinstance(content, list):
            for ci, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image":
                    pic_positions.append((mi, ci))
    if len(pic_positions) <= images_max:
        return messages
    drop_n = len(pic_positions) - max(keep_initial, images_low)
    drop_set = set(pic_positions[keep_initial : keep_initial + max(0, drop_n)])
    out = copy.deepcopy(messages)
    for mi, msg in enumerate(out):
        content = msg.get("content")
        if isinstance(content, list):
            new_parts = []
            for ci, part in enumerate(content):
                if (mi, ci) in drop_set:
                    new_parts.append({"type": "text", "text": "[earlier image omitted by sliding window]"})
                else:
                    new_parts.append(part)
            msg["content"] = new_parts
    return out


def _op_to_tool(op: str) -> str:
    return op if op.startswith("robot_") else f"robot_{op}"


def _extract_images(record: dict, ep_dir: Path, store: ImageStore) -> list[str]:
    out = []
    for img in record.get("images") or []:
        p = Path(img["path"] if isinstance(img, dict) else img)
        if not p.is_file():
            # Try relative to episode directory
            cand = ep_dir / p.name
            if cand.is_file():
                p = cand
            else:
                cand2 = ep_dir / "images" / p.name
                if cand2.is_file():
                    p = cand2
        if p.is_file():
            out.append(store.add_file(p))
    return out


def _pair_robot_events(raw_events: list[dict]) -> list[dict]:
    """Normalize both real RobotBroker request/result pairs and flat event dicts into canonical call records."""
    if not raw_events:
        return []
    if any("event" in ev and "sequence" in ev for ev in raw_events):
        reqs: dict[int, dict] = {}
        paired: list[dict] = []
        for ev in raw_events:
            seq = ev.get("sequence")
            kind = ev.get("event")
            if kind == "request" and seq is not None:
                reqs[int(seq)] = ev.get("payload") or {}
            elif kind == "result" and seq is not None:
                req = reqs.pop(int(seq), {})
                res = ev.get("result") or {}
                paired.append(
                    {
                        "op": req.get("op"),
                        "args": req.get("args") or {},
                        "text": res.get("text", ""),
                        "images": res.get("images") or [],
                        "moved": res.get("moved"),
                    }
                )
        return paired
    return raw_events


def _collect_message_images(messages: list[dict]) -> list[str]:
    """Return the exact ordered list of image paths referenced in ``messages`` (matching Fast-RUA sft/data.py)."""
    imgs: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image" and part.get("image"):
                    imgs.append(str(part["image"]))
    return imgs


class PrivilegedEpisodeError(ValueError):
    """Raised when an episode uses privileged_teacher or cap_internal tool surfaces."""


def _episode_to_turns(
    ep_dir: Path,
    store: ImageStore,
    *,
    images_max: int = 8,
    images_low: int = 6,
    keep_initial: int = 3,
) -> tuple[list[dict], dict]:
    """Convert one episode directory (``episode.json`` + ``robot.jsonl``) into Fast-RUA non-thinking decision rows."""
    ep_dir = Path(ep_dir)
    ep_meta = json.loads((ep_dir / "episode.json").read_text())
    perception_mode = ep_meta.get("perception_mode")
    tool_surface = ep_meta.get("tool_surface")
    execution_mode = ep_meta.get("execution_mode") or ep_meta.get("actor_type")
    if (
        tool_surface in ("privileged_teacher", "cap_internal")
        or execution_mode in ("robot_dev_teacher", "semi_privileged_teacher")
        or perception_mode == "privileged_teacher"
    ):
        raise PrivilegedEpisodeError(
            f"refusing to export privileged episode {ep_dir} into Track 2 Fast-RUA "
            f"(execution_mode={execution_mode!r}, tool_surface={tool_surface!r}, perception_mode={perception_mode!r})"
        )
    if perception_mode != "visual_only":
        raise ValueError(f"refusing to export episode {ep_dir} without explicit perception_mode='visual_only' (got {perception_mode!r})")

    robot_log = ep_dir / "robot.jsonl"
    if not robot_log.is_file():
        return [], ep_meta
    raw_events = [json.loads(line) for line in robot_log.read_text().splitlines() if line.strip()]
    for ev in raw_events:
        if ev.get("tool_surface") in ("privileged_teacher", "cap_internal"):
            raise PrivilegedEpisodeError(f"episode {ep_dir} contains non-public turn tool_surface={ev.get('tool_surface')!r}")
    events = _pair_robot_events(raw_events)
    if not events:
        return [], ep_meta

    prompt_txt = (ep_dir / "prompt.txt").read_text().strip() if (ep_dir / "prompt.txt").is_file() else ""
    instruction = ep_meta.get("instruction") or prompt_txt.splitlines()[0] if prompt_txt else f"Task: {ep_meta.get('task', '')}"

    system_msg = {
        "role": "system",
        "content": (
            "You operate a Unitree G1 humanoid through the HITCH robot_* tools. "
            "Respond concisely with direct tool calls (non-thinking mode)."
        ),
    }

    messages: list[dict] = [system_msg]
    decision_rows: list[dict] = []
    call_counter = 0

    # First event is usually the initial host-side observe; use it as the initial user observation
    start_idx = 0
    if events[0].get("op") == "observe":
        init_imgs = _extract_images(events[0], ep_dir, store)
        parts: list[dict] = [{"type": "text", "text": f"{instruction}\nInitial observation:\n{events[0].get('text', '')}"}]
        for rel in init_imgs:
            parts.append({"type": "image", "image": rel})
        messages.append({"role": "user", "content": parts})
        start_idx = 1
    else:
        messages.append({"role": "user", "content": [{"type": "text", "text": instruction}]})

    for ev in events[start_idx:]:
        op = ev.get("op")
        if not op:
            continue
        call_counter += 1
        call_id = f"call_{call_counter:04d}"
        tool_name = _op_to_tool(op)
        args = ev.get("args") or {}
        # Non-thinking concise assistant turn: empty text content + exact structured tool call (zero fabricated CoT)
        assistant_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool_name, "arguments": json.dumps(args, ensure_ascii=False, sort_keys=True)},
                }
            ],
        }
        windowed = apply_image_window(messages, images_max=images_max, images_low=images_low, keep_initial=keep_initial)
        full_msgs = [*windowed, assistant_msg]
        ordered_images = _collect_message_images(full_msgs)
        decision_rows.append(
            {
                "id": f"{ep_dir.name}:turn_{call_counter:04d}",
                "episode_id": ep_dir.name,
                "turn_index": call_counter - 1,
                "meta": {
                    "episode": ep_dir.name,
                    "task": ep_meta.get("task"),
                    "profile": ep_meta.get("profile"),
                    "actor_type": ep_meta.get("actor_type"),
                },
                "task": ep_meta.get("task"),
                "profile": ep_meta.get("profile"),
                "actor_type": ep_meta.get("actor_type"),
                "perception_mode": perception_mode,
                "enable_thinking": False,
                "images": ordered_images,
                "tools": fast_rua_tool_schemas(),
                "messages": full_msgs,
            }
        )
        messages.append(assistant_msg)
        # Tool reply message carrying text + any returned observation images
        imgs = _extract_images(ev, ep_dir, store)
        tool_parts: list[dict] = [{"type": "text", "text": ev.get("text") or json.dumps({"ok": True})}]
        for rel in imgs:
            tool_parts.append({"type": "image", "image": rel})
        messages.append({"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": tool_parts})

    return decision_rows, ep_meta


def export_fast_rua_dataset(
    episode_entries: list[dict],
    out_dir: Path,
    *,
    val_ratio: float = 0.2,
    seed: int = 0,
    images_max: int = 8,
    images_low: int = 6,
    keep_initial: int = 3,
) -> dict:
    """Export validated episodes into Fast-RUA SFT JSONL (``train.jsonl``, ``val.jsonl``) + ``dpo_candidates.jsonl``.

    Each entry in ``episode_entries`` has ``episode_dir`` and ``verdict`` (optional; reads ``verdict.json`` if present).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = ImageStore(out_dir)

    sft_episodes: list[tuple[str, list[dict]]] = []
    dpo_rows: list[dict] = []
    skipped_non_visual = 0
    skipped_privileged = 0

    for item in episode_entries:
        ep_dir = Path(item["episode_dir"])
        verdict = item.get("verdict")
        if verdict is None and (ep_dir / "verdict.json").is_file():
            verdict = json.loads((ep_dir / "verdict.json").read_text())
        try:
            rows, ep_meta = _episode_to_turns(
                ep_dir, store, images_max=images_max, images_low=images_low, keep_initial=keep_initial
            )
        except PrivilegedEpisodeError:
            skipped_privileged += 1
            skipped_non_visual += 1
            continue
        except ValueError:
            skipped_non_visual += 1
            continue
        if not rows:
            continue
        # Fail-closed: require explicit verdict with passed_rua_sft == True to admit into positive SFT.
        if isinstance(verdict, dict) and verdict.get("passed_rua_sft") is True:
            sft_episodes.append((ep_dir.name, rows))
        elif isinstance(verdict, dict) and verdict.get("eligible_dpo_negative") is True:
            dpo_rows.append(
                {
                    "episode_id": ep_dir.name,
                    "task": ep_meta.get("task"),
                    "profile": ep_meta.get("profile"),
                    "actor_type": ep_meta.get("actor_type"),
                    "perception_mode": ep_meta.get("perception_mode"),
                    "failure_reasons": verdict.get("failure_reasons", []),
                    "turns": len(rows),
                    "last_turn": rows[-1],
                }
            )

    rng = random.Random(seed)
    order = list(sft_episodes)
    rng.shuffle(order)
    n_val = max(1, round(len(order) * val_ratio)) if len(order) >= 2 else 0
    val_eps = order[:n_val]
    train_eps = order[n_val:]

    train_rows = [r for _, rs in train_eps for r in rs]
    val_rows = [r for _, rs in val_eps for r in rs]

    def _dump(path: Path, data: list[dict]) -> None:
        with path.open("w") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    _dump(out_dir / "train.jsonl", train_rows)
    _dump(out_dir / "val.jsonl", val_rows)
    _dump(out_dir / "dpo_candidates.jsonl", dpo_rows)

    summary = {
        "train_episodes": len(train_eps),
        "val_episodes": len(val_eps),
        "train_turns": len(train_rows),
        "val_turns": len(val_rows),
        "dpo_candidates": len(dpo_rows),
        "unique_images": len(store.seen),
        "skipped_non_visual": skipped_non_visual,
        "skipped_privileged": skipped_privileged,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def validate_fast_rua_dataset(out_dir: Path) -> dict:
    """Static format & supervision-boundary check aligned with Fast-RUA ``--check-data``."""
    out_dir = Path(out_dir)
    errors = []
    split_eps: dict[str, set[str]] = {"train": set(), "val": set()}
    counts = {}

    for split in ("train", "val"):
        path = out_dir / f"{split}.jsonl"
        if not path.is_file():
            errors.append(f"missing {path}")
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        counts[split] = len(rows)
        for i, row in enumerate(rows):
            split_eps[split].add(str(row.get("episode_id")))
            if not row.get("id") or not (row.get("meta") or {}).get("episode"):
                errors.append(f"{split}[{i}]: missing required id or meta.episode for Fast-RUA loader")
            if row.get("perception_mode") != "visual_only":
                errors.append(f"{split}[{i}]: perception_mode != visual_only")
            if row.get("enable_thinking") is not False:
                errors.append(f"{split}[{i}]: expected non-thinking mode (enable_thinking=False)")
            msgs = row.get("messages") or []
            if len(msgs) < 3 or msgs[0].get("role") != "system" or msgs[-1].get("role") != "assistant":
                errors.append(f"{split}[{i}]: invalid supervision boundary (must start with system and end with assistant)")
                continue
            expected_imgs = _collect_message_images(msgs)
            if row.get("images") != expected_imgs:
                errors.append(f"{split}[{i}]: row['images'] does not match ordered images in messages")
            last = msgs[-1]
            if last.get("content", "") != "":
                errors.append(f"{split}[{i}]: unexpected fabricated text content in non-thinking assistant turn")
            tcalls = last.get("tool_calls") or []
            if not tcalls:
                errors.append(f"{split}[{i}]: assistant turn has no tool_calls")
            for m in msgs:
                content = m.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "image":
                            img_path = out_dir / part["image"]
                            if not img_path.is_file():
                                errors.append(f"{split}[{i}]: missing image {part['image']}")

    overlap = split_eps["train"] & split_eps["val"]
    if overlap:
        errors.append(f"episode leakage across train/val: {sorted(overlap)}")

    return {
        "valid": len(errors) == 0,
        "train_turns": counts.get("train", 0),
        "val_turns": counts.get("val", 0),
        "train_episodes": len(split_eps["train"]),
        "val_episodes": len(split_eps["val"]),
        "errors": errors,
    }
