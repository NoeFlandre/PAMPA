"""Count the data a run moves, both ways, and stop at a limit: a small proxy on this machine that the run goes through.

It counts what really passes, so an upload that fails and is made again counts twice. The total is kept in the
file `traffic` (bytes) and the limit in the file `limit` (GB), both read again on each start. 5% is added for
what the network adds around the data.
"""

import os
import socket
import threading
import time
from pathlib import Path

AROUND = 1.05


class Meter:
    def __init__(self, folder: Path, default_gb: float):
        self.total, self.limit_file, self.default = folder / "traffic", folder / "limit", default_gb
        self.used = float(self.total.read_text() or 0) if self.total.exists() else 0.0
        self.lock, self.saved = threading.Lock(), self.used

    def limit(self) -> float:
        try:
            return float(self.limit_file.read_text()) * 1e9
        except (OSError, ValueError):
            return self.default * 1e9

    def left(self) -> float:
        return self.limit() - self.used

    def add(self, size: int) -> None:
        with self.lock:
            self.used += size * AROUND
            if self.used - self.saved > 1e6:
                self._save()

    def _save(self) -> None:
        new = self.total.with_name("traffic.new")
        new.write_text(str(int(self.used)))
        new.replace(self.total)
        self.saved = self.used

    def start(self) -> None:
        """Serve on a free local port and send the whole process through it."""
        server = socket.create_server(("127.0.0.1", 0))
        address = f"http://127.0.0.1:{server.getsockname()[1]}"
        for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            os.environ[name] = address
        for name in ("NO_PROXY", "no_proxy"):
            os.environ.pop(name, None)
        threading.Thread(target=self._serve, args=(server,), daemon=True).start()

    def _serve(self, server: socket.socket) -> None:
        while True:
            client, _ = server.accept()
            threading.Thread(target=self._tunnel, args=(client,), daemon=True).start()

    def _connect(self, host: str, port: int) -> socket.socket:
        return socket.create_connection((host, port), timeout=60)

    def _tunnel(self, client: socket.socket) -> None:
        try:
            head = b""
            while b"\r\n\r\n" not in head and len(head) < 65536 and (more := client.recv(4096)):
                head += more
            method, target = head.split(b" ")[:2]
            if method != b"CONNECT" or self.left() <= 0:
                client.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
                client.close()
                return
            host, _, port = target.decode().rpartition(":")
            remote = self._connect(host.strip("[]"), int(port))
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        except (OSError, ValueError):
            client.close()
            return
        for one, other in ((client, remote), (remote, client)):
            one.settimeout(600)
            threading.Thread(target=self._copy, args=(one, other), daemon=True).start()

    def _copy(self, one: socket.socket, other: socket.socket) -> None:
        try:
            while self.left() > 0 and (data := one.recv(65536)):
                self.add(len(data))
                other.sendall(data)
        except OSError:
            pass
        for end in (one, other):
            try:
                end.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        time.sleep(1)
        one.close()
