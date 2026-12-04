"""Route the native Codex client to a Bubblewrap execution worker."""

import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

CHATGPT_MODEL = "gpt-6.2-sol"
CHATGPT_REASONING = "medium"
HERE = Path(__file__).parent


def resolve_codex_binary(codex: Path) -> Path:
    """Resolve an npm wrapper script to the standalone native ELF Codex binary."""
    resolved = Path(codex).resolve()
    try:
        with resolved.open("rb") as stream:
            if stream.read(4) == b"\x7fELF":
                return resolved
    except OSError:
        return resolved
    arch = platform.machine().lower()
    triple = "aarch64-unknown-linux-musl" if arch in ("aarch64", "arm64") else "x86_64-unknown-linux-musl"
    pkg = "codex-linux-arm64" if "aarch64" in triple else "codex-linux-x64"
    root = resolved.parent.parent
    candidates = [
        root / "node_modules" / "@openai" / pkg / "vendor" / triple / "bin" / "codex",
        root.parent / pkg / "vendor" / triple / "bin" / "codex",
        root / "vendor" / triple / "bin" / "codex",
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return resolved


@contextmanager
def subscription_env(codex: Path, temporary: Path, worker: list[str] | None, record: Path):
    """Bind the worker's loopback exec-server to a private Unix socket."""
    source_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
    auth = source_home / "auth.json"
    if not auth.is_file():
        raise RuntimeError("ChatGPT subscription requires Codex file-based login on the host")
    home = temporary / "codex-home"
    home.mkdir(mode=0o700)
    shutil.copyfile(auth, home / "auth.json")
    (home / "auth.json").chmod(0o600)
    env = {key: os.environ[key] for key in ("HOME", "PATH", "LANG") if key in os.environ}
    env["CODEX_HOME"] = str(home)
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        if key in os.environ:
            env[key] = os.environ[key]
    if proxy := os.environ.get("HITCH_MODEL_PROXY"):
        env.update(HTTP_PROXY=proxy, HTTPS_PROXY=proxy, http_proxy=proxy, https_proxy=proxy)
    result = subprocess.run([str(codex), "login", "status"], env=env, text=True, capture_output=True, timeout=15)
    if result.returncode or "Logged in using ChatGPT" not in result.stdout + result.stderr:
        raise RuntimeError("Codex requires a valid host ChatGPT login")
    if worker is None:
        # Stdio MCP children require a local Codex environment.
        yield env
        return
    transport = temporary / "executor"
    transport.mkdir()
    command = [
        *worker,
        "--bind",
        str(transport),
        "/executor",
        "/bin/sh",
        "-c",
        "/usr/bin/python3 /app/sockrelay.py unix-to-tcp /executor/worker.sock 127.0.0.1 18765 & "
        "exec /app/codex exec-server --listen ws://127.0.0.1:18765",
    ]
    processes = []
    try:
        with (record / "exec-server.log").open("w") as log:
            isolated = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True, env={})
            processes.append(isolated)
            wait_ready(isolated, lambda: (transport / "worker.sock").is_socket(), "isolated exec-server socket")
        relay_log = record / "exec-relay.log"
        with relay_log.open("w") as log:
            relay = subprocess.Popen(
                [sys.executable, str(HERE / "sockrelay.py"), "tcp-to-unix", str(transport / "worker.sock")],
                stderr=log,
                start_new_session=True,
            )
            processes.append(relay)
            match = wait_ready(
                relay,
                lambda: re.search(r"listening on AF=2 127\.0\.0\.1:(\d+)", relay_log.read_text()),
                "exec-server loopback relay",
            )
        env["CODEX_EXEC_SERVER_URL"] = f"ws://127.0.0.1:{match[1]}"
        env["NO_PROXY"] = env["no_proxy"] = "localhost,127.0.0.1"
        yield env
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=5)


def wait_ready(process, check, description):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and process.poll() is None:
        if result := check():
            return result
        time.sleep(0.05)
    raise RuntimeError(f"could not start {description}")
