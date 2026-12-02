"""Own a persistent native capture worker; a failed/timeout stream is never reused."""

import json
import os
import select
import subprocess
import time
import numpy as np


class Camera:
    def __init__(self, config):
        self.color_width = int(config.get("color_width", 1280))
        self.color_height = int(config.get("color_height", 800))
        if self.color_width <= 0 or self.color_height <= 0 or self.color_width % 2 or self.color_height % 2:
            raise ValueError("color_width and color_height must be positive even integers")
        cmd = [config["helper"], config["serial"], str(config.get("depth_height", 360))]
        if (self.color_width, self.color_height) != (1280, 800):
            cmd += [str(self.color_width), str(self.color_height)]
        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        self.buffer = bytearray()

    def _read(self, count, deadline):
        while len(self.buffer) < count:
            remaining = deadline - time.monotonic()
            if (
                remaining <= 0
                or not select.select([self.process.stdout], [], [], remaining)[0]
            ):
                raise TimeoutError("camera capture timeout")
            chunk = os.read(
                self.process.stdout.fileno(), max(4096, count - len(self.buffer))
            )
            if not chunk:
                raise RuntimeError("camera worker exited")
            self.buffer.extend(chunk)
        result = bytes(self.buffer[:count])
        del self.buffer[:count]
        return result

    def capture(self, native=False):
        try:
            self.process.stdin.write(b"capture_native\n" if native else b"capture\n")
            deadline = time.monotonic() + 10
            header = bytearray()
            while not header.endswith(b"\n"):
                header += self._read(1, deadline)
                if len(header) > 8192:
                    raise RuntimeError("invalid camera worker header")
            meta = json.loads(header)
            h, w = meta["height"], meta["width"]
            expected = (self.color_height, self.color_width) if native else (self.color_height // 2, self.color_width // 2)
            if (h, w) != expected:
                raise RuntimeError(f"unexpected camera worker dimensions {(h, w)}, expected {expected}")
            rgb = (
                np.frombuffer(self._read(h * w * 3, deadline), np.uint8)
                .reshape(h, w, 3)
                .copy()
            )
            depth = (
                np.frombuffer(self._read(h * w * 4, deadline), "<f4")
                .reshape(h, w)
                .copy()
            )
            return rgb, depth, meta
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        for stream in (self.process.stdin, self.process.stdout):
            if stream:
                stream.close()
