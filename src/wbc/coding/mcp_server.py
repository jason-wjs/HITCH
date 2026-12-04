"""Episode-local MCP stdio adapter for the HITCH robot gateway."""

from __future__ import annotations

import base64
import http.client
import json
import os
import sys
from pathlib import Path

_PROTO_OUT = sys.stdout
if __name__ == "__main__":
    # Reserve stdout strictly for newline-delimited JSON-RPC frames before importing app modules.
    sys.stdout = sys.stderr

from PIL import Image

from wbc.agent.prompts import tool_descriptions
from wbc.agent.tools import schemas
from wbc.coding import robot
from wbc.session.perception import CAPTION_HEIGHT, add_axis_ticks, encode_vlm_jpeg


def server_config(socket, images):
    # Absolute script path keeps the writable workspace off the host child's import path.
    return {
        "command": sys.executable,
        "args": ["-u", str(Path(__file__).resolve())],
        "env": {
            "HITCH_BRIDGE_SOCKET": str(socket),
            "HITCH_IMAGE_DIR": str(images),
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            "PYTHONNOUSERSITE": "1",
        },
    }


def tool_list():
    descriptions = tool_descriptions()
    descriptions["observe"] = "Get the latest body state, observation_id and head view."
    descriptions["execute"] = (
        descriptions["execute"]
        + ' Pass {"observation_id": "...", "request": {...}} '
        "(put motion fields such as walk, height, torso, hands, wait_s inside request)."
    )
    specs = schemas()
    specs["observe"] = {"type": "object", "properties": {}, "additionalProperties": False}
    for op in ("perceive", "perceive_region", "execute"):
        if op == "execute":
            specs[op] = {
                "type": "object",
                "properties": {"request": specs[op]},
                "required": ["request"],
                "additionalProperties": False,
            }
        specs[op]["properties"]["observation_id"] = {"type": "string"}
        specs[op]["required"].append("observation_id")
    return [
        {
            "name": "robot_" + op,
            "description": descriptions[op],
            "inputSchema": schema,
            "annotations": {
                "readOnlyHint": op in ("observe", "perceive", "perceive_region"),
                "destructiveHint": False,
                "openWorldHint": False,
            },
        }
        for op, schema in specs.items()
    ]


def vlm_image(path):
    with Image.open(path) as image:
        # Point verification images have a 30-pixel caption above the original RGB grid.
        if "_perceive-" in path.name or "_perceive_region-" in path.name:
            image = image.crop((0, CAPTION_HEIGHT, image.width, image.height))
        return encode_vlm_jpeg(add_axis_ticks(image))


def _valid_id(value) -> bool:
    return value is None or (isinstance(value, (str, int)) and not isinstance(value, bool))


def _reply_is_error(reply: dict) -> bool:
    if reply.get("refused"):
        return True
    for call in reply.get("calls") or ():
        if isinstance(call, dict) and call.get("error"):
            return True
    return False


def response(message):
    def error(code, detail):
        return {"jsonrpc": "2.0", "id": identifier if _valid_id(identifier) else None, "error": {"code": code, "message": detail}}

    identifier = message.get("id") if isinstance(message, dict) else None
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
        return error(-32600, "Invalid request")
    if "id" not in message:
        return None
    if not _valid_id(identifier) or identifier is None:
        return error(-32600, "Invalid request id")
    method = message["method"]
    params = message.get("params", {})
    if not isinstance(params, dict):
        return error(-32602, "Expected object params")
    if method == "initialize":
        version = params.get("protocolVersion")
        if version is not None and not isinstance(version, str):
            return error(-32602, "Invalid protocolVersion")
        supported = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
        result = {
            "protocolVersion": version if version in supported else supported[-1],
            "serverInfo": {"name": "hitch_robot", "version": "1"},
            "capabilities": {"tools": {}},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": tool_list()}
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments", {})
        if name not in [s["name"] for s in tool_list()] or not isinstance(args, dict):
            return error(-32602, "Invalid tool name or arguments")
        if name == "robot_execute" and "request" not in args and "observation_id" in args:
            motion = {k: v for k, v in args.items() if k != "observation_id"}
            if motion and set(motion) <= set(schemas()["execute"]["properties"]):
                args = {"observation_id": args["observation_id"], "request": motion}
        try:
            reply = robot._call(name.removeprefix("robot_"), **args)
        except (KeyError, TypeError, ValueError, RuntimeError, OSError, http.client.HTTPException) as exc:
            return {"jsonrpc": "2.0", "id": identifier, "result": {"content": [{"type": "text", "text": str(exc)}], "isError": True}}
        text = f"observation_id={reply['observation_id']}\n{reply['text']}"
        content = [{"type": "text", "text": text}]
        image_errors = []
        for public in reply.get("images", []):
            try:
                image = vlm_image(Path(os.environ["HITCH_IMAGE_DIR"]) / Path(public).name)
                content.append({"type": "image", "data": base64.b64encode(image).decode(), "mimeType": "image/jpeg"})
            except (KeyError, OSError, ValueError) as exc:
                image_errors.append(f"{Path(public).name}: {exc}")
        if image_errors:
            content[0]["text"] += "\n[image encoding warning: " + "; ".join(image_errors) + "]"
        result = {"content": content, "isError": _reply_is_error(reply)}
    else:
        return error(-32601, "Unknown method")
    return {"jsonrpc": "2.0", "id": identifier, "result": result}


if __name__ == "__main__":
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            reply = response(json.loads(line))
        except json.JSONDecodeError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        if reply is not None:
            _PROTO_OUT.write(json.dumps(reply, separators=(",", ":")) + "\n")
            _PROTO_OUT.flush()
