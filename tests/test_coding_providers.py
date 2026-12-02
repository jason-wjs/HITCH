from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from wbc.agent import prompts
from wbc.coding.antigravity import agy_args, agy_env, agy_result
from wbc.coding.providers import PROVIDERS, key_from_file, write_catalog
from wbc.coding.run import codex_args, episode_target, last_codex_error, main, sandbox
from wbc.core import target as targets


class ProviderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_plain_and_markdown_key_files(self):
        path = self.root / "key"
        for content in ("sk-test_secret\n", "# API\nEndpoint: https://example.test/v1\nKey: `sk-test_secret`\n"):
            with self.subTest(content=content):
                path.write_text(content)
                self.assertEqual(key_from_file(path), "sk-test_secret")

    def test_invalid_file_errors_never_include_contents(self):
        path = self.root / "key"
        for content in ("", "private unrelated document", "sk-first_secret sk-second_secret"):
            with self.subTest(content=content):
                path.write_text(content)
                with self.assertRaises(ValueError) as caught:
                    key_from_file(path)
                self.assertEqual(str(caught.exception), "API key file must contain exactly one sk- credential")

    def test_selected_model_matches_codex_and_read_only_catalog(self):
        template = self.root / "template.json"
        original = {"models": [{"slug": "old", "display_name": "Old", "input_modalities": ["text", "image"]}]}
        template.write_text(json.dumps(original))
        catalog = self.root / "models.json"
        provider = PROVIDERS["dpsk"]
        write_catalog(template, catalog, provider)
        generated = json.loads(catalog.read_text())
        self.assertEqual(generated["models"][0]["slug"], "deepseek-v4.1-flash")
        self.assertEqual(generated["models"][0]["input_modalities"], ["text", "image"])
        self.assertEqual(json.loads(template.read_text()), original)
        args = codex_args("task", None, provider)
        self.assertEqual(args[args.index("-m") + 1], generated["models"][0]["slug"])
        mounts = sandbox(self.root, self.root / "socket", self.root / "codex", catalog)
        index = mounts.index(str(catalog))
        self.assertEqual(mounts[index - 1 : index + 2], ["--ro-bind", str(catalog), "/app/models.json"])

    def test_chatgpt_service_tier_override(self):
        args = codex_args("task", None, None, workspace="/tmp/ws", service_tier="ultrafast")
        self.assertIn('service_tier="ultrafast"', args)
        default_args = codex_args("task", None, None, workspace="/tmp/ws")
        self.assertFalse(any(a.startswith("service_tier=") for a in default_args))
        self.assertIn('model_provider="openai"', default_args)
        self.assertFalse(any(arg.startswith("model_providers.") for arg in default_args))

    def test_interrupted_probe_preserves_provider_error(self):
        log = self.root / "codex.jsonl"
        log.write_text('{"type":"error","message":"429 Too Many Requests"}\n{"type":')
        self.assertEqual(last_codex_error(log), "429 Too Many Requests")

    def test_agy_command_defaults(self):
        args = agy_args("task")
        self.assertEqual(args[args.index("--model") + 1], "gemini-4-hydrogen")
        self.assertEqual(args[args.index("--effort") + 1], "medium")
        self.assertEqual(args[args.index("--output-format") + 1], "stream-json")
        self.assertIn("--dangerously-skip-permissions", args)
        self.assertIn("--disable-slash-commands", args)
        self.assertEqual(args[-2:], ["-p", "task"])
        self.assertNotIn("-i", args)  # agy's -i is --prompt-interactive, not an image attachment
        override = agy_args("task", "other-model", "high")
        self.assertEqual(override[override.index("--effort") + 1], "high")

    def test_agy_env_exposes_only_robot_bridge(self):
        env = agy_env(self.root / "bridge.sock", self.root / "app")
        self.assertEqual(env["HITCH_BRIDGE_SOCKET"], str(self.root / "bridge.sock"))
        self.assertEqual(env["PYTHONPATH"], str(self.root / "app"))
        self.assertEqual(env["NO_PROXY"], "localhost,127.0.0.1")
        self.assertNotIn("DEEPSEEK_API_KEY", env)

    def test_agy_stream_json_result(self):
        log, stderr = self.root / "agy.jsonl", self.root / "agy.stderr"
        usage = {"input_tokens": 10, "output_tokens": 5}
        events = [
            {"event": "init", "conversation_id": "c1", "init": {}},
            {"event": "step_update", "step_update": {"state": "DONE", "step_type": "RUN_COMMAND"}},
            {"event": "result", "result": {"status": "SUCCESS", "response": "42", "num_turns": 3, "usage": usage}},
        ]
        log.write_text("\n".join(map(json.dumps, events)) + '\n{"event":')
        record = agy_result(log, stderr, 0)
        self.assertEqual(record["agent_status"], "SUCCESS")
        self.assertEqual((record["num_turns"], record["usage"]), (3, usage))
        self.assertNotIn("last_agent_error", record)
        failed = {"event": "result", "result": {"status": "ERROR", "error": {"message": "quota exceeded"}}}
        log.write_text(json.dumps(failed) + "\n")
        self.assertEqual(agy_result(log, stderr, 1)["last_agent_error"], "quota exceeded")
        log.write_text("")
        stderr.write_text("Error: Please sign in\n")
        self.assertEqual(agy_result(log, stderr, 1), {"last_agent_error": "Error: Please sign in"})
        self.assertEqual(agy_result(log, stderr, 0), {})

    def test_antigravity_rejects_other_provider_options(self):
        for extra in (
            ["--provider", "antigravity", "--service-tier", "priority"],
            ["--provider", "antigravity", "--max-decisions", "5"],
            ["--provider", "chatgpt", "--effort", "high"],
        ):
            with self.subTest(extra=extra):
                stderr = io.StringIO()
                argv = ["run", "box_carry", *extra]
                with mock.patch("sys.argv", argv), redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                    main()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("only available", stderr.getvalue())

    def test_episode_target_seeds_box_scenes(self):
        args = SimpleNamespace(target=None, unpaused=False, seed=7, camera=None, depth_noise_m=0.0)
        for name, target in (
            ("custom", "sim://box_lift?paused=1"),
            ("box_carry_bare", "sim://box_carry?paused=1"),
            ("box_lift_bare", "sim://box_lift?paused=1"),
            ("box_carry_bare", "sim://box_carry_bare?paused=1"),
        ):
            with self.subTest(name=name, target=target):
                task = prompts.Task(name, target, 10, "x")
                self.assertEqual(targets.options(episode_target(task, args))["seed"], "7")
        flat = episode_target(prompts.Task("flat_walk", "sim://flat?paused=1", 10, "x"), args)
        self.assertNotIn("seed", targets.options(flat))
        # When --seed is omitted (None), an explicit seed in the target URL is preserved.
        no_seed = SimpleNamespace(target="sim://box_lift?seed=7&paused=0", unpaused=False, seed=None, camera=None, depth_noise_m=0.0)
        self.assertEqual(targets.options(episode_target(prompts.Task("custom", "sim://box_lift", 10, "x"), no_seed))["seed"], "7")
        no_seed.target = "sim://box_lift?paused=0"
        self.assertEqual(targets.options(episode_target(prompts.Task("custom", "sim://box_lift", 10, "x"), no_seed))["seed"], "0")

    def test_antigravity_rejects_real_robot_target(self):
        stderr = io.StringIO()
        argv = ["run", "box_carry_real", "--provider", "antigravity", "--vision", "http://127.0.0.1:18764"]
        with (
            mock.patch("sys.argv", argv),
            mock.patch("wbc.coding.run.find_agy", return_value=Path("/usr/bin/true")),
            mock.patch("wbc.coding.run.check_login"),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as caught,
        ):
            main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("restricted to sim:// targets", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
