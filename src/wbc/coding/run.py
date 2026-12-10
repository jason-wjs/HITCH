"""Bounded Codex or Antigravity CLI episodes sharing HITCH's persistent Tools and simulator."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

from wbc.agent import prompts
from wbc.agent.loop import _check, _robot_down, _scene, _scene_task
from wbc.coding.antigravity import (
    ANTIGRAVITY_EFFORT,
    ANTIGRAVITY_MODEL,
    EFFORTS,
    agy_args,
    agy_env,
    agy_result,
    check_login,
    find_agy,
    write_mcp_plugin,
)
from wbc.coding.broker import RobotBroker
from wbc.coding.gateway import Gateway
from wbc.coding.mcp_server import server_config, vlm_image
from wbc.coding.providers import PROVIDERS, Provider, key_from_file, write_catalog
from wbc.coding.subscription import CHATGPT_MODEL, CHATGPT_REASONING, resolve_codex_binary, subscription_env
from wbc.core import target as targets
from wbc.eval.spec import from_scene_spec, load_task_spec
from wbc.eval.verifier import verify
from wbc.robot.profiles import PROFILES, current_profile, get_profile
from wbc.session import client

HERE = Path(__file__).parent
SEEDED_SCENES = ("tabletop_pick", "box_carry", "box_lift")

GUIDE = """# Python robot interface

Use `import robot` in saved Python programs. Functions return JSON-compatible dictionaries:
Use `python3 -m robot OPERATION 'JSON_OBJECT'` for individual calls.
- `robot.perceive_region(boxes, observation_id=...)` measures visible surfaces in normalized rectangles.
- `robot.observe()` obtains the latest body state and head-camera images.
- `robot.perceive(points, observation_id=obs['observation_id'])` measures image points.
- `robot.execute(request, observation_id=obs['observation_id'])` plans, executes and observes.
- `robot.finish(success, summary)` records your final self-assessment.

The result includes text, structured data, observation_id and local image paths. Read returned
images with the image-view tool; printing their paths does not show them to the model.
Use the most recent observation_id. Never reuse coordinates after walking: observe and measure
again. Use the motion request and perception formats documented below. Every call executes in the
same persistent robot session, even when separate Python processes make the calls.

Develop the task solution as Python files in /workspace. Execute a short, inspectable stage at a
time, inspect images and structured feedback, and revise the program based on observed results.
Preserve useful measurements and reasoning in files. Do not blindly repeat an entire script that
already moved the robot. Your programs may calculate geometry and branch on returned values.
Before any contact-sensitive move, use current measurements. Call finish honestly, including
failure if appropriate; do not infer a grasp solely from a closed hand.

You can use Python standard library, NumPy and Pillow. There is no internet access or simulator
state access. Only the robot API supplies task observations. No package installation is needed.
The model and robot-call budgets are finite: prioritize physical progress over scaffolding.

## Shared HITCH motion and perception reference
"""


FIXED_CAMERA_NOTE = (
    "Note: this robot uses a fixed head camera (no pan/tilt; eye commands have no effect). "
    "Ignore any eye pan/tilt guidance below and use torso yaw/pitch or walking to change your view."
)


def reference(hand, *, fixed_camera: bool = False):
    text = prompts.system_prompt(hand)
    start = text.index("One reply may call several tools;")
    end = text.index("The first message shows", start)
    text = text[:start] + text[end:]
    header = f"> **{FIXED_CAMERA_NOTE}**\n\n" if fixed_camera else ""
    return header + GUIDE + "\n" + text + "\n\n" + prompts.template("tools")


def sandbox(workspace: Path, bridge: Path, codex: Path, catalog: Path | None) -> list[str]:
    command = ["bwrap", "--die-with-parent", "--new-session", "--unshare-all"]
    for path in ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", "/etc/ld.so.cache"):
        command += ["--ro-bind", path, path]
    command += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--dir", str(Path.home())]
    command += ["--ro-bind", str(codex), "/app/codex"]
    for name in ("robot.py", "relay.py", "sockrelay.py"):
        command += ["--ro-bind", str(HERE / name), f"/app/{name}"]
    if catalog is not None:
        command += ["--ro-bind", str(catalog), "/app/models.json"]
    mount = "/workspace" if catalog is not None else str(workspace)
    command += ["--ro-bind", str(bridge), "/bridge.sock", "--bind", str(workspace), mount]
    for name, value in {
        "HOME": str(Path.home()),
        "PATH": "/usr/bin:/bin",
        "SHELL": "/bin/bash",
        "PYTHONPATH": "/app",
        "HITCH_BRIDGE_SOCKET": "/bridge.sock",
        "PYTHONUNBUFFERED": "1",
        "LANG": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }.items():
        command += ["--setenv", name, value]
    return command + ["--chdir", mount]


def codex_args(
    prompt: str,
    image: str | None,
    provider: Provider | None = PROVIDERS["deepseek"],
    *,
    workspace="/workspace",
    service_tier: str | None = None,
    effort=CHATGPT_REASONING,
    mcp=None,
) -> list[str]:
    args = [
        "--ignore-user-config",
        "--ignore-rules",
        "--skip-git-repo-check",
        "--json",
        "--ephemeral",
        *(["--dangerously-bypass-approvals-and-sandbox"] if mcp else ["-s", "danger-full-access"]),
        "-m",
        provider.model if provider else CHATGPT_MODEL,
        "-C",
        workspace,
        "-o",
        f"{workspace}/final.txt",
    ]
    settings = {
        "approval_policy": "never",
        "web_search": "disabled",
        "features.multi_agent": False,
    }
    deepseek_settings = {
        "model_provider": "deepseek",
        "model_providers.deepseek.name": "DeepSeek",
        "model_providers.deepseek.wire_api": "responses",
        "model_providers.deepseek.requires_openai_auth": False,
        "model_providers.deepseek.supports_websockets": False,
        "model_providers.deepseek.request_max_retries": 0,
        "model_providers.deepseek.stream_max_retries": 0,
        "model_catalog_json": "/app/models.json",
        "model_reasoning_effort": "high",
    }
    if provider:
        args[:0] = ["/usr/bin/python3", "/app/relay.py"]
        settings.update(deepseek_settings)
    else:
        settings.update(
            {
                "model_provider": "openai",
                "model_reasoning_effort": effort,
                "shell_environment_policy.inherit": "none",
                "shell_environment_policy.set.PATH": "/usr/bin:/bin",
                "shell_environment_policy.set.PYTHONPATH": "/app",
                "shell_environment_policy.set.HITCH_BRIDGE_SOCKET": "/bridge.sock",
            }
        )
        if mcp:
            settings.update({"features.shell_tool": False, "features.apps": False})
            settings["mcp_servers.hitch_robot.required"] = True
            for field in ("command", "args"):
                settings[f"mcp_servers.hitch_robot.{field}"] = mcp[field]
            for key, value in mcp["env"].items():
                settings[f"mcp_servers.hitch_robot.env.{key}"] = value
        if service_tier:
            settings["service_tier"] = service_tier
    for key, value in settings.items():
        args += ["-c", f"{key}={json.dumps(value)}"]
    if image:
        args += ["-i", image]
    return args + ["--", prompt]


def flat_metrics(sim: Path) -> dict:
    from wbc_link_server.scenes.success import states

    frames = iter(states(sim))
    first = next(frames)
    last, minimum = first, float(first[2])
    for last in frames:
        minimum = min(minimum, float(last[2]))
    return {
        "root_start_xyz": first[:3].tolist(),
        "root_final_xyz": last[:3].tolist(),
        "root_displacement_m": (last[:3] - first[:3]).tolist(),
        "minimum_pelvis_height_m": minimum,
        "final_pelvis_height_m": float(last[2]),
        "note": "Independent physics measurement, not an upstream task checker.",
    }


def episode_target(task, args):
    target = args.target or task.target
    if not targets.is_sim(target):
        if prompts.SCENE_TASK in task.text:
            raise ValueError("Real robots require an explicit task instruction instead of {{instruction}}")
        return target
    if args.unpaused:
        target = targets.with_option(target, "paused", 0)
    if targets.scene(target) in SEEDED_SCENES or task.name.removesuffix("_bare") in SEEDED_SCENES:
        if args.seed is not None or "seed" not in targets.options(target):
            target = targets.with_option(target, "seed", 0 if args.seed is None else args.seed)
    if args.camera:
        target = targets.with_option(target, "camera", args.camera)
    if args.depth_noise_m > 0:
        target = targets.with_option(target, "depth_noise_m", args.depth_noise_m)
    return target


def is_fixed_camera(observation: dict | None, target: str, camera_arg: str | None) -> bool:
    fixed = ("d435", "zed_mini")
    if camera_arg in fixed or (targets.is_sim(target) and targets.camera(target) in fixed):
        return True
    if not observation:
        return False
    calls = (observation.get("data") or {}).get("calls") or observation.get("calls") or []
    for call in calls:
        eye = (call.get("result") or {}).get("eye")
        if isinstance(eye, dict) and "yaw_deg" not in eye:
            return True
    return False


def environment_note(target, args, *, fixed_camera: bool | None = None):
    if not targets.is_sim(target):
        note = (
            "Move conservatively. The real robot is always under live 50 Hz whole-body control, "
            "including while you deliberate. Real time cannot pause."
        )
    elif not targets.paused(target):
        note = (
            "Simulated physics runs continuously in real time while you deliberate and write code "
            "(like a real robot): the robot remains under live 50 Hz whole-body control while standing "
            "or holding objects."
        )
    else:
        note = "Simulated time pauses while idle."
    if fixed_camera is None:
        fixed_camera = is_fixed_camera(None, target, getattr(args, "camera", None))
    if fixed_camera:
        note += f" {FIXED_CAMERA_NOTE}"
    return note


def last_codex_error(path: Path) -> str | None:
    """Recover the latest client error when a run exits or reaches its deadline."""
    message = None
    with path.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # stopping the process can leave a partial last event
            if event.get("type") == "error":
                message = event.get("message") or message
            elif event.get("type") == "turn.failed":
                message = (event.get("error") or {}).get("message") or message
    return message


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="built-in task name or path to a .md task file")
    parser.add_argument("--target", help="override the task target URL")
    parser.add_argument("--vision", help="camera HTTP URL")
    parser.add_argument("--benchmark-task", help="native LocoManiLab task ID from its pinned tasks.yaml")
    parser.add_argument("--task-spec", type=Path, help="declarative TaskSpec YAML/JSON file (runs sim://declarative)")
    parser.add_argument("--profile", choices=sorted(PROFILES), help="declaratively select G1 embodiment profile")
    parser.add_argument("--camera", choices=("d455", "d435", "zed_mini"), help="override simulated camera profile")
    parser.add_argument("--depth-noise-m", type=float, default=0.0, help="simulated depth noise sigma at 1 m")
    parser.add_argument("--provider", choices=(*PROVIDERS, "chatgpt", "antigravity"), default="deepseek")
    parser.add_argument(
        "--service-tier",
        help="optional Codex service_tier override for --provider chatgpt (e.g. default, priority, ultrafast)",
    )
    parser.add_argument("--model", help=f"model override for --provider antigravity (default {ANTIGRAVITY_MODEL})")
    parser.add_argument(
        "--effort", choices=EFFORTS, help="ChatGPT or Antigravity reasoning effort (default medium)"
    )
    parser.add_argument("--interface", choices=("python", "mcp"), default="python")
    parser.add_argument("--inline-context", action="store_true", help="Include motion reference and initial state in prompt")
    parser.add_argument("--root", type=Path, default=Path("data/coding"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-decisions", type=int, help="maximum Responses requests for the DeepSeek providers")
    parser.add_argument("--max-calls", type=int, default=60)
    parser.add_argument("--wall-seconds", type=int, default=1200)
    parser.add_argument(
        "--unpaused",
        action="store_true",
        help="keep simulated physics running in real time while the agent deliberates (real-robot mode)",
    )
    parser.add_argument(
        "--allow-real-robot",
        action="store_true",
        help="explicitly permit --provider antigravity on real-robot targets under human E-stop supervision",
    )
    parser.add_argument("--probe", action="store_true", help="check runtime/model without starting a simulator")
    args = parser.parse_args()
    if (args.task == "locomanilab") != bool(args.benchmark_task):
        parser.error("--benchmark-task is required only for locomanilab")
    provider = PROVIDERS.get(args.provider)
    antigravity = args.provider == "antigravity"
    if provider is None and args.max_decisions is not None:
        parser.error("--max-decisions is only available for the DeepSeek gateway")
    if args.provider != "chatgpt" and args.service_tier is not None:
        parser.error("--service-tier is only available for --provider chatgpt")
    if not antigravity and args.model:
        parser.error("--model is only available for --provider antigravity")
    if provider and (args.effort or args.interface == "mcp"):
        parser.error("--effort and MCP are only available for chatgpt or antigravity")
    decisions = args.max_decisions if args.max_decisions is not None else 40
    if min(decisions, args.max_calls, args.wall_seconds) <= 0:
        parser.error("budgets must be positive")
    key = os.environ.get("DEEPSEEK_API_KEY", "") if provider else ""
    if provider and not key:
        key_path = os.environ.get("DEEPSEEK_API_KEY_FILE")
        if not key_path:
            parser.error("set DEEPSEEK_API_KEY or DEEPSEEK_API_KEY_FILE")
        try:
            key = key_from_file(Path(key_path))
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if antigravity:
        agent = find_agy()
        if agent is None:
            parser.error("agy (Antigravity CLI) must be on PATH or in ~/.local/bin")
        try:
            check_login(agent)
        except RuntimeError as error:
            parser.error(str(error))
        log, model, reasoning = "agy", args.model or ANTIGRAVITY_MODEL, args.effort or ANTIGRAVITY_EFFORT
        endpoint = "Antigravity CLI"
    else:
        codex = shutil.which("codex")
        if codex is None:
            parser.error("codex must be installed and on PATH")
        agent = codex = resolve_codex_binary(Path(codex))
        log, model, reasoning = "codex", CHATGPT_MODEL, args.effort or CHATGPT_REASONING
        endpoint = "Codex built-in OpenAI provider"
        if provider:
            model, reasoning, endpoint = provider.model, "high", provider.endpoint
    if args.task == "locomanilab":
        seed = 0 if args.seed is None else args.seed
        query = {"task": args.benchmark_task, "seed": seed, "paused": 0 if args.unpaused else 1}
        if args.unpaused:
            query["ignore_step_budget"] = 1
        task = prompts.Task(
            name="locomanilab",
            target="sim://locomanilab?" + urlencode(query),
            max_turns=decisions,
            text=prompts.SCENE_TASK,
            hand="dex3",
        )
    elif args.task_spec is not None:
        spec = load_task_spec(args.task_spec.resolve())
        os.environ["WBC_TASK_SPEC"] = str(args.task_spec.resolve())
        seed = 0 if args.seed is None else args.seed
        task = prompts.Task(
            name=spec.task_id,
            target="sim://declarative?" + urlencode({"seed": seed, "paused": 0 if args.unpaused else 1}),
            max_turns=decisions,
            text=spec.instruction,
            hand=None,
        )
    else:
        task = prompts.Task.load(args.task)
    profile = get_profile(args.profile) if args.profile else current_profile()
    if profile is not None:
        if not args.camera:
            args.camera = profile.camera
        os.environ["WBC_PROFILE"] = profile.name
    target = episode_target(task, args)
    if antigravity and not args.probe and not targets.is_sim(target) and not args.allow_real_robot:
        parser.error("--provider antigravity is restricted to sim:// targets (or --probe) unless --allow-real-robot is set")
    if not args.probe and not targets.is_sim(target) and not args.vision:
        parser.error("--vision is required for real-robot runs (e.g. --vision http://127.0.0.1:18764)")
    hand = profile.hand if profile is not None else (task.hand or os.environ.get("WBC_HAND", "rubber"))
    os.environ["WBC_HAND"] = hand
    root = args.root.resolve()
    record_dir = root / "episodes" / datetime.now().strftime("coding-%Y%m%d-%H%M%S-%f")
    workspace = record_dir / "workspace"
    workspace.mkdir(parents=True)
    effective_seed = int(targets.options(target)["seed"]) if targets.is_sim(target) and "seed" in targets.options(target) else (0 if args.seed is None else args.seed)
    effective_unpaused = (not targets.paused(target)) if targets.is_sim(target) else args.unpaused
    with tempfile.TemporaryDirectory(prefix="hitch-ver-") as ver_tmp:
        ver_env = dict(os.environ, CODEX_HOME=ver_tmp) if not antigravity else os.environ
        agent_version = subprocess.check_output([str(agent), "--version"], text=True, env=ver_env).strip()
    record = {
        "task": task.name,
        "seed": effective_seed,
        "started": time.time(),
        "probe": args.probe,
        "provider": args.provider,
        "endpoint": endpoint,
        "model": model,
        "reasoning": reasoning,
        "interface": args.interface,
        "profile": profile.name if profile is not None else None,
        "hand": hand,
        "camera": args.camera or (targets.camera(target) if targets.is_sim(target) else None),
        "perception_mode": "visual_only",
        "execution_mode": "llm",
        "turn_actor": "llm",
        "tool_surface": "public_mcp" if args.interface == "mcp" else "python_api",
        "actor_type": f"llm_{args.interface}",
        "service_tier": args.service_tier,
        "max_decisions": decisions if provider else None,
        "max_calls": args.max_calls,
        "wall_seconds": args.wall_seconds,
        "unpaused": effective_unpaused,
        f"{log}_version": agent_version,
    }
    if args.vision:
        record["vision"] = args.vision
    if args.benchmark_task:
        record["benchmark_task"] = args.benchmark_task
    record["hitch_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=HERE.parents[2], text=True
    ).strip()
    record["coding_source_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(HERE.iterdir())
        if p.suffix in (".py", ".json")
    }
    session = sim = process = server = broker = server_thread = None
    print(record_dir, flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="hitch-coding-") as temp, ExitStack() as stack:
            bridge = Path(temp) / "bridge.sock"
            catalog = Path(temp) / "models.json" if provider else None
            if provider:
                write_catalog(HERE / "models.json", catalog, provider)
            canary = Path(temp) / "host-only.txt"
            canary.write_text("host-only canary")
            # Bindable socket exists before checking the actual namespace layout.
            server = Gateway(bridge, None, record_dir, key, os.environ.get("HITCH_MODEL_PROXY"), decisions, provider)
            public_workspace = "/workspace" if provider else str(workspace)
            mcp = server_config(bridge, record_dir / "images") if args.interface == "mcp" else None
            if antigravity:
                if mcp:
                    write_mcp_plugin(workspace, mcp)
                    env = agy_env()
                else:
                    # agy runs on the host in the episode workspace; programs import only robot.py.
                    app = Path(temp) / "app"
                    app.mkdir()
                    shutil.copy(HERE / "robot.py", app)
                    env = agy_env(bridge, app)
                record["isolation"] = f"host agy process, workspace cwd, {args.interface} robot interface"
            elif mcp:
                env = stack.enter_context(subscription_env(codex, Path(temp), None, record_dir))
                record["isolation"] = "host MCP client, ephemeral CODEX_HOME, shell and apps disabled"
            else:
                base = sandbox(workspace, bridge, codex, catalog)
                check = subprocess.run(
                    base
                    + [
                        "/usr/bin/python3",
                        "-c",
                        "import socket,pathlib,numpy,PIL; "
                        f"assert not pathlib.Path({str(canary)!r}).exists(); "
                        "s=socket.socket(); assert s.connect_ex(('127.0.0.1',7890)) != 0; "
                        "print('filesystem and network isolation checked')",
                    ],
                    capture_output=True,
                    text=True,
                    env={},
                )
                if check.returncode:
                    raise RuntimeError(check.stderr)
                record["isolation"] = check.stdout.strip()
                env = {}
                if provider is None:
                    env = stack.enter_context(subscription_env(codex, Path(temp), base, record_dir))
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            if args.probe:
                prompt = (
                    f"Write {public_workspace}/probe.py that prints 6*7. Run it using python3 and report the result."
                )
                initial = None
                if provider is None and not mcp:
                    from PIL import Image

                    initial = str(workspace / "probe.png")
                    Image.new("RGB", (64, 64), "blue").save(initial)
                    if antigravity:
                        prompt += (
                            " In that program assert that the HITCH_BRIDGE_SOCKET path exists and that importing "
                            f"robot works. Open {initial} with your file-reading tool and report its color."
                        )
                    else:
                        prompt += (
                            f" In that program assert {str(canary)!r} does not exist, that /bridge.sock exists, "
                            "and that importing robot works. Open probe.png with the image tool and report its color."
                        )
                if mcp:
                    from wbc.coding.probe import Probe

                    server.broker = Probe(record_dir)
                    initial = None
                    prompt = ("Call robot_observe once. Inspect its inline image. Call robot_finish with "
                              "success=true and the image's central color as the summary. Use only MCP tools.")
            else:
                record["target"] = target
                connected = client.connect(target, vision=args.vision, root=root)
                session = connected["session"]
                record["session_id"] = connected["session_id"]
                if targets.is_sim(target):
                    sim = root / "sessions" / connected["session_id"] / "runtime" / "sim"
                if sim is not None and args.benchmark_task:
                    record["benchmark"] = json.loads((sim / "native_manifest.json").read_text())
                broker = server.broker = RobotBroker(
                    session, workspace, record_dir, args.max_calls, public_workspace=public_workspace
                )
                broker.set_provenance(turn_actor="llm", tool_surface=record["tool_surface"])
                observation = broker.dispatch({"op": "observe", "args": {}})
                if fault := _robot_down({"calls": observation["calls"]}):
                    raise RuntimeError(fault)
                images = observation.get("images", [])
                initial = images[0] if images else None
                if isinstance(initial, dict):
                    initial = initial["path"]
                if sim is None and not initial:
                    raise RuntimeError("real-robot initial observation has no camera image")
                fixed_camera = is_fixed_camera(observation, target, args.camera)
                if prompts.SCENE_TASK in task.text:
                    scene_spec_data = _scene(sim) if sim is not None else {}
                    instruction = from_scene_spec(scene_spec_data).instruction if scene_spec_data else _scene_task(task, sim)
                else:
                    instruction = task.text
                record["instruction"] = instruction
                (workspace / "ROBOT.md").write_text(
                    reference(hand, fixed_camera=fixed_camera).replace("/workspace", public_workspace)
                )
                (workspace / "initial.json").write_text(json.dumps(observation, indent=2))
                if mcp or args.inline_context:
                    system = prompts.system_prompt(hand)
                    motion = system[system.index("# Coordinates") : system.index("# How a request runs")]
                    hands = system[system.index("# Hands") : system.index("# The loop")]
                    if mcp:
                        view = (
                            "Call robot_observe for the first image."
                            if antigravity or not initial
                            else "The attached image is the initial head view."
                        )
                        if antigravity:
                            broker.cache_initial(observation)
                        mode = (
                            f"Use only the robot_* MCP tools. Work directly from their inline images and measurements "
                            f"without scripts or file reads. The 0-1000 numbered ticks along the margins reference the "
                            f"inner RGB image rectangle. {view} Use robot_finish to end."
                        )
                        if initial and not antigravity:
                            path = workspace / "initial.jpg"
                            path.write_bytes(vlm_image(Path(initial)))
                            initial = str(path)
                    else:
                        mode = (
                            "Use python3 -m robot OPERATION 'JSON_OBJECT' or import robot. "
                            f"View the returned image paths. Initial view: {initial}."
                        )
                    prompt = (
                        f"Task: {instruction}\n{mode} Use the latest observation_id for measurements and "
                        "execute. Measure in the current frame before contact. Inspect feedback after motion. "
                        f"Budget: {args.max_calls} robot calls, {args.wall_seconds} seconds. "
                        f"{environment_note(target, args, fixed_camera=fixed_camera)}\n{hands}{motion}\n"
                        f"{prompts.template('tools')}\nInitial observation_id={observation['observation_id']}\n"
                        f"{observation['text']}"
                    )
                else:
                    if antigravity:
                        view = f"Open the initial head view {initial} with your file-reading tool. " if initial else ""
                        view += f"Work only inside {workspace} and operate the robot only through `import robot`. "
                    else:
                        view = "The attached image is the initial head view. "
                    prompt = (
                        f"Operate this {'simulated' if sim is not None else 'real'} G1 through Python programs. Task: {instruction}\n"
                        f"Read ROBOT.md and initial.json. {view}"
                        "Write and run a task program, inspect feedback and images, revise it if necessary, "
                        "and execute the revised stage in this same session. Finish with robot.finish. "
                        "Budget: "
                        + (f"{decisions} model requests, " if provider else "")
                        + f"{args.max_calls} robot calls, "
                        + f"{args.wall_seconds} wall seconds. "
                        + environment_note(target, args, fixed_camera=fixed_camera)
                    )
                if sim is not None and args.benchmark_task and not args.unpaused:
                    metadata = record["benchmark"]
                    steps, frequency = metadata["max_steps"], metadata["control_freq"]
                    prompt += f" Native task limit: {steps} control steps ({steps / frequency:.2f} simulated seconds)."
            (record_dir / "prompt.txt").write_text(prompt)
            if antigravity:
                command = [str(agent), *agy_args(prompt, model, reasoning)]
            else:
                command = (base if provider else [str(codex), "exec"]) + codex_args(
                    prompt,
                    initial,
                    provider,
                    workspace=public_workspace,
                    service_tier=args.service_tier,
                    effort=reasoning,
                    mcp=mcp,
                )
            with (record_dir / f"{log}.jsonl").open("w") as out, (record_dir / f"{log}.stderr").open("w") as err:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                    env=env,
                    cwd=workspace,
                )
                deadline = time.monotonic() + args.wall_seconds
                if broker is not None:
                    broker.deadline = deadline
                while process.poll() is None:
                    if sim is not None and args.benchmark_task:
                        result = json.loads((sim / "benchmark_result.json").read_text())
                        if result["terminal"]:
                            record["stop"] = result["reason"]
                            break
                    if time.monotonic() >= deadline or server.exhausted.is_set():
                        record["stop"] = "wall_budget" if time.monotonic() >= deadline else "model_budget"
                        break
                    time.sleep(0.2)
                else:
                    record["stop"] = "agent_exit"
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=5)
                record["returncode"] = process.returncode
                if antigravity:
                    record.update(agy_result(record_dir / "agy.jsonl", record_dir / "agy.stderr", process.returncode))
                if record["stop"] == "agent_exit":
                    bad_agy = antigravity and record.get("agent_status") != "SUCCESS"
                    if process.returncode or bad_agy:
                        record["stop"] = "agent_error"
                        if bad_agy and "last_agent_error" not in record:
                            record["last_agent_error"] = (
                                f"Antigravity CLI exited with status={record.get('agent_status')!r} (missing SUCCESS result)"
                            )
                if args.probe and mcp:
                    record["probe_image_verified"] = server.broker.verified
                    if record["stop"] == "agent_exit" and not server.broker.verified:
                        record["stop"] = "probe_failed"
                codex_error = not antigravity and record["stop"] in ("agent_error", "wall_budget")
                if codex_error and (message := last_codex_error(record_dir / "codex.jsonl")):
                    record["last_codex_error"] = message
    except BaseException as error:
        record["stop"] = "infrastructure_error"
        record["error"] = repr(error)
        raise
    finally:
        if broker is not None:
            broker.deadline = 0.0
        if process is not None and (process.poll() is None or antigravity or args.interface == "mcp"):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.poll() is None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if session:
            try:
                client.call(session, "close")
            except Exception as error:
                record["close_error"] = repr(error)
            else:
                if sim is not None:
                    if args.benchmark_task:
                        record["check"] = json.loads((sim / "benchmark_result.json").read_text())
                    elif "task_spec" in _scene(sim):
                        record["check"] = _check(sim)
                    elif task.name == "flat_walk":
                        record["flat_physics"] = flat_metrics(sim)
                    if broker:
                        record["self_report"] = broker.finished
                    (record_dir / "episode.json").write_text(json.dumps(record, indent=2))
                    try:
                        verdict = verify(
                            sim,
                            episode_dir=record_dir,
                            hand_name=hand,
                            camera_profile=record.get("camera"),
                            run_robustness=bool(args.task_spec is not None),
                        )
                        (record_dir / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
                        record["verdict_summary"] = {
                            "passed_vla": verdict["passed_vla"],
                            "passed_rua_sft": verdict["passed_rua_sft"],
                            "eligible_dpo_negative": verdict["eligible_dpo_negative"],
                            "failure_reasons": verdict["failure_reasons"],
                        }
                    except Exception as error:
                        record["verdict_error"] = repr(error)
        if server_thread:
            server.shutdown()
            server_thread.join(timeout=5)
        if server:
            server.server_close()
            record["decisions"] = server.decisions if provider else None
        if broker:
            record["robot_calls"] = broker.calls
            record["self_report"] = broker.finished
        record["ended"] = time.time()
        (record_dir / "episode.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)
    if args.probe and record["stop"] != "agent_exit":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
