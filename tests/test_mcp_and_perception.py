import base64
import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from wbc.coding.antigravity import agy_args, write_mcp_plugin
from wbc.coding.broker import RobotBroker
from wbc.coding.gateway import Gateway
from wbc.coding.mcp_server import response as mcp_response, server_config, tool_list
from wbc.coding.probe import Probe
from wbc.coding.run import codex_args
from wbc.session.perception import Camera, add_axis_ticks, encode_vlm_jpeg, perceive_region


class PerceptionTests(unittest.TestCase):
    def test_planar_and_elevated_regions(self):
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[2, 3] = 2
        cam = Camera(100, 100, 50, 50, 101, 101, pose)
        depth = np.full((101, 101), 2.0)
        depth[30:71, 30:71] = 1.5
        depth[30:32, 30:71] = 25
        depth[40:45, 40:45] = np.nan
        plane, raised, hole = perceive_region(
            depth, cam, [[0, 0, 200, 200], [300, 300, 700, 700], [400, 400, 420, 420]]
        )
        self.assertEqual(plane["center_xyz"], [-0.8, 0.8, 0])
        self.assertEqual(raised["median_depth_m"], 1.5)
        self.assertLess(raised["valid_ratio"], 1)
        self.assertGreater(raised["point_count"], 100)
        np.testing.assert_allclose(raised["center_xyz"], [0, 0, 0.5], atol=0.035)
        np.testing.assert_allclose(raised["size_xyz"], [0.54, 0.54, 0], atol=0.05)
        self.assertEqual((raised["bottom_z_m"], raised["top_z_m"]), (0.5, 0.5))
        self.assertFalse(hole["valid"])
        self.assertIsNone(hole["center_xyz"])

    def test_inline_axes_preserve_rgb(self):
        rgb = np.full((100, 200, 3), 123, dtype=np.uint8)
        image = add_axis_ticks(rgb)
        self.assertGreater(image.width, rgb.shape[1])
        self.assertGreater(image.height, rgb.shape[0])
        np.testing.assert_array_equal(rgb, 123)
        with Image.open(io.BytesIO(encode_vlm_jpeg(image))) as jpeg:
            self.assertEqual(jpeg.format, "JPEG")
            self.assertEqual(jpeg.size, image.size)

    def test_small_sparse_region_preserves_extent(self):
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[2, 3] = 2.0
        cam = Camera(100, 100, 50, 50, 101, 101, pose)
        depth = np.full((101, 101), np.nan)
        depth[50, 40], depth[50, 50], depth[50, 60] = 1.0, 1.5, 2.0
        (region,) = perceive_region(depth, cam, [[350, 450, 650, 550]])
        self.assertTrue(region["valid"])
        self.assertEqual(region["point_count"], 3)
        self.assertGreater(region["size_xyz"][2], 0.5)


class McpTests(unittest.TestCase):
    def test_stdio_to_robot_broker(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp)
            bridge = record / "bridge.sock"
            broker = RobotBroker("http://test-session", record / "workspace", record)
            gateway = Gateway(bridge, broker, record, "", None, 1, None)
            thread = threading.Thread(target=gateway.serve_forever)
            thread.start()
            self.addCleanup(gateway.server_close)
            config = server_config(bridge, broker.tools.images)
            messages = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "robot_observe", "arguments": {}},
                },
            ]
            png = io.BytesIO()
            Image.new("RGB", (160, 120), "green").save(png, format="PNG")
            obs = {"observation_id": "obs-1", "body": {}, "images": ["observations/obs-1/rgb.png"]}
            try:
                with (
                    patch("wbc.agent.tools.client.call", return_value=obs),
                    patch("wbc.agent.tools.client.file", return_value=png.getvalue()),
                    patch("wbc.agent.tools.render.observation", return_value="Body state"),
                ):
                    output = subprocess.run(
                        [config["command"], *config["args"]],
                        env={**os.environ, **config["env"]},
                        text=True,
                        capture_output=True,
                        input="\n".join(map(json.dumps, messages)),
                        check=True,
                        timeout=10,
                    )
            finally:
                gateway.shutdown()
                thread.join()
            init, listed, observed = [json.loads(line)["result"] for line in output.stdout.splitlines()]
            self.assertEqual(init["protocolVersion"], "2025-03-26")
            self.assertEqual(
                {s["name"] for s in listed["tools"]},
                {"robot_observe", "robot_execute", "robot_perceive", "robot_perceive_region", "robot_finish"},
            )
            self.assertFalse(observed["isError"])
            text, image = observed["content"]
            self.assertIn("obs-1", text["text"])
            self.assertEqual(image["mimeType"], "image/jpeg")
            with Image.open(io.BytesIO(base64.b64decode(image["data"], validate=True))) as decoded:
                self.assertEqual(decoded.format, "JPEG")
                decoded.verify()
            self.assertEqual(broker.calls, 1)
            self.assertEqual((broker.tools.images / "obs-1_rgb.png").read_bytes(), png.getvalue())

    def test_episode_provider_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = server_config(path / "bridge", path / "images")
            args = codex_args("task", None, None, effort="high", mcp=config)
            self.assertIn('model_reasoning_effort="high"', args)
            self.assertIn("--dangerously-bypass-approvals-and-sandbox", args)
            self.assertIn("mcp_servers.hitch_robot.env.HITCH_BRIDGE_SOCKET=" + json.dumps(str(path / "bridge")), args)
            self.assertFalse(any("defer_loading" in item for item in args))
            agy = agy_args("task", effort="high")
            self.assertEqual(agy[agy.index("--effort") + 1], "high")
            write_mcp_plugin(path, config)
            plugin = path / ".agents/plugins/hitch_robot"
            self.assertEqual(json.loads((plugin / "mcp_config.json").read_text())["mcpServers"]["hitch_robot"], config)

    def test_review_hardening_mcp_probe_and_broker(self):
        # Tool annotations: write operations are not marked readOnlyHint
        by_name = {t["name"]: t["annotations"] for t in tool_list()}
        self.assertTrue(by_name["robot_observe"]["readOnlyHint"])
        self.assertFalse(by_name["robot_execute"]["readOnlyHint"])
        self.assertFalse(by_name["robot_finish"]["readOnlyHint"])
        exec_tool = next(t for t in tool_list() if t["name"] == "robot_execute")
        self.assertIn('"request"', exec_tool["description"])
        # Top-level motion fields in robot_execute normalize into request; unknown fields still pass through untouched
        with patch("wbc.coding.mcp_server.robot._call", return_value={"observation_id": "obs-2", "text": "ok", "images": []}) as mocked:
            mcp_response(
                {
                    "jsonrpc": "2.0",
                    "id": 8,
                    "method": "tools/call",
                    "params": {"name": "robot_execute", "arguments": {"observation_id": "obs-1", "walk": {"target": [0.1, 0.0], "turn_deg": 0}}},
                }
            )
            mocked.assert_called_once_with("execute", observation_id="obs-1", request={"walk": {"target": [0.1, 0.0], "turn_deg": 0}})
        with patch("wbc.coding.mcp_server.robot._call", side_effect=ValueError("bad args")) as mocked:
            res = mcp_response(
                {
                    "jsonrpc": "2.0",
                    "id": 88,
                    "method": "tools/call",
                    "params": {"name": "robot_execute", "arguments": {"observation_id": "obs-1", "bogus": 1}},
                }
            )["result"]
            self.assertTrue(res["isError"])
            mocked.assert_called_once_with("execute", observation_id="obs-1", bogus=1)
        # Invalid request id is rejected cleanly
        bad = mcp_response({"jsonrpc": "2.0", "id": True, "method": "ping"})
        self.assertEqual(bad["error"]["code"], -32600)
        # Session error propagates isError=True; image failure preserves observation_id & text
        with patch(
            "wbc.coding.mcp_server.robot._call",
            return_value={
                "observation_id": "obs-2",
                "text": "Moved ok",
                "images": ["/workspace/images/missing.png"],
                "calls": [{"op": "perceive", "error": {"code": "INVALID"}}],
            },
        ), patch.dict(os.environ, {"HITCH_IMAGE_DIR": "/nonexistent-dir-hitch"}):
            res = mcp_response({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "robot_observe", "arguments": {}}})["result"]
        self.assertTrue(res["isError"])
        self.assertIn("observation_id=obs-2", res["content"][0]["text"])
        self.assertIn("Moved ok", res["content"][0]["text"])
        # Probe rejects negated summary and enforces terminal finish
        with tempfile.TemporaryDirectory() as tmp:
            probe = Probe(Path(tmp))
            probe.dispatch({"op": "observe", "args": {}})
            probe.dispatch({"op": "finish", "args": {"success": True, "summary": f"not {probe.color}"}})
            self.assertFalse(probe.verified)
            with self.assertRaises(ValueError):
                probe.dispatch({"op": "finish", "args": {"success": True, "summary": probe.color}})
        # Broker cached initial observation replays once without extra call; deadline stops admission
        with tempfile.TemporaryDirectory() as tmp:
            broker = RobotBroker("http://test", Path(tmp) / "ws", Path(tmp), max_calls=1)
            broker.calls = 1
            broker.cache_initial({"observation_id": "obs-1", "text": "cached"})
            self.assertEqual(broker.dispatch({"op": "observe", "args": {}})["text"], "cached")
            self.assertEqual(broker.calls, 1)
            broker.deadline = 0.0
            with self.assertRaisesRegex(ValueError, "Wall-clock budget"):
                broker.dispatch({"op": "observe", "args": {}})
