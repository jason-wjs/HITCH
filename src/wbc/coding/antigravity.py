"""Standalone Antigravity CLI (``agy``) as a headless coding-agent harness."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

ANTIGRAVITY_MODEL = "gemini-4-hydrogen"
ANTIGRAVITY_EFFORT = "medium"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


def find_agy() -> Path | None:
    if found := shutil.which("agy"):
        return Path(found)
    fallback = Path.home() / ".local" / "bin" / "agy"
    return fallback if fallback.is_file() and os.access(fallback, os.X_OK) else None


def agy_env(bridge: Path | None = None, pythonpath: Path | None = None) -> dict[str, str]:
    """Host account and network settings only; robot programs see just ``robot.py`` and the bridge."""
    env = {key: os.environ[key] for key in ("HOME", "PATH", "LANG", *PROXIES) if key in os.environ}
    if proxy := os.environ.get("HITCH_MODEL_PROXY"):
        env.update(dict.fromkeys(("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"), proxy))
    env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1"
    if bridge is not None:
        env.update(
            HITCH_BRIDGE_SOCKET=str(bridge),
            PYTHONPATH=str(pythonpath),
            PYTHONUNBUFFERED="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
    return env


def check_login(agy: Path) -> None:
    """Fail fast before an episode starts: ``agy models`` exits non-zero when signed out."""
    try:
        result = subprocess.run(
            [str(agy), "models"], env=agy_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("Antigravity CLI login check ('agy models') timed out after 15 s") from None
    if result.returncode:
        detail = " ".join((result.stderr or result.stdout).split())[-300:]
        raise RuntimeError(
            "Antigravity CLI requires login: run 'agy' interactively to sign in with your account"
            + (f" ({detail})" if detail else "")
        )


def agy_args(prompt: str, model: str = ANTIGRAVITY_MODEL, effort: str = ANTIGRAVITY_EFFORT) -> list[str]:
    # agy has no image-attachment flag (-i is --prompt-interactive): the prompt names image paths instead.
    return [
        "--model",
        model,
        "--effort",
        effort,
        "--output-format",
        "stream-json",
        "--dangerously-skip-permissions",
        "--disable-slash-commands",
        "-p",
        prompt,
    ]


def agy_result(log: Path, stderr: Path | None = None, returncode: int | None = 0) -> dict:
    """Terminal ``result`` event of a stream-json log, as episode fields."""
    result = {}
    if log.is_file():
        for line in log.read_text(errors="replace").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # stopping the process can leave a partial last event
            if isinstance(event, dict) and event.get("event") == "result":
                result = event.get("result") or {}
    record = {f"agent_{key}": result[key] for key in ("status", "duration_seconds") if key in result}
    record.update({key: result[key] for key in ("num_turns", "usage") if key in result})
    error = result.get("error")
    if isinstance(error, dict):
        error = error.get("message") or json.dumps(error)
    if not error and returncode and stderr is not None and stderr.is_file():
        error = stderr.read_text(errors="replace").strip()[-2000:]
    if error:
        record["last_agent_error"] = str(error)
    return record


def write_mcp_plugin(workspace, config):
    plugin = workspace / ".agents/plugins/hitch_robot"
    plugin.mkdir(parents=True)
    (plugin / "plugin.json").write_text(
        json.dumps({"name": "hitch-robot", "version": "1.0.0", "description": "Episode robot tools"})
    )
    (plugin / "mcp_config.json").write_text(json.dumps({"mcpServers": {"hitch_robot": config}}))
