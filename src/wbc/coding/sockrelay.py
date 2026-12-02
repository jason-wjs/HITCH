"""Pure-Python bidirectional TCP <-> Unix socket relay (no external socat required)."""

from __future__ import annotations

import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path


def _pump(src: socket.socket, dst: socket.socket) -> None:
    try:
        while data := src.recv(65536):
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _bridge(a: socket.socket, b: socket.socket) -> None:
    try:
        t1 = threading.Thread(target=_pump, args=(a, b), daemon=True)
        t2 = threading.Thread(target=_pump, args=(b, a), daemon=True)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
    finally:
        for sock in (a, b):
            try:
                sock.close()
            except OSError:
                pass


def _connect_tcp(host: str, port: int, timeout: float = 10.0) -> socket.socket:
    deadline = time.monotonic() + timeout
    while True:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.connect((host, port))
            return sock
        except OSError:
            sock.close()
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def unix_to_tcp(unix_path: str, host: str, port: int) -> None:
    Path(unix_path).unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(unix_path)
    os.chmod(unix_path, 0o600)
    server.listen(32)
    try:
        while True:
            client, _ = server.accept()

            def handle(conn=client):
                try:
                    upstream = _connect_tcp(host, port)
                except OSError:
                    conn.close()
                    return
                _bridge(conn, upstream)

            threading.Thread(target=handle, daemon=True).start()
    finally:
        server.close()
        Path(unix_path).unlink(missing_ok=True)


def tcp_to_unix(unix_path: str) -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", 0))
    server.listen(32)
    port = server.getsockname()[1]
    print(f"listening on AF=2 127.0.0.1:{port}", file=sys.stderr, flush=True)
    try:
        while True:
            client, _ = server.accept()

            def handle(conn=client):
                upstream = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    upstream.connect(unix_path)
                except OSError:
                    upstream.close()
                    conn.close()
                    return
                _bridge(conn, upstream)

            threading.Thread(target=handle, daemon=True).start()
    finally:
        server.close()


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    mode = sys.argv[1]
    if mode == "unix-to-tcp":
        unix_to_tcp(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif mode == "tcp-to-unix":
        tcp_to_unix(sys.argv[2])
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main()
