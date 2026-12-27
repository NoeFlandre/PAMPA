"""A mitmproxy addon: write the size of each answer, and whether it came from the Hub's file addresses."""

import json
import os
from pathlib import Path

from mitmproxy import http


class Count:
    """Pass every answer through as it comes, and note its size when it ends."""

    def __init__(self) -> None:
        self.log = Path(os.environ["READ_COST_LOG"])

    def responseheaders(self, flow: http.HTTPFlow) -> None:
        """Count the bytes of an answer while they pass."""
        flow.metadata["bytes"] = 0

        def count(chunk: bytes) -> bytes:
            flow.metadata["bytes"] += len(chunk)
            return chunk

        if flow.response:
            flow.response.stream = count

    def response(self, flow: http.HTTPFlow) -> None:
        """Write one line for an answer that ended."""
        self._write(flow, flow.response.status_code if flow.response else 0)

    def error(self, flow: http.HTTPFlow) -> None:
        """Write one line for an answer that broke off: a reader may stop before the end."""
        self._write(flow, 0)

    def _write(self, flow: http.HTTPFlow, status: int) -> None:
        hub = flow.request.pretty_host == "huggingface.co" and "/resolve/" in flow.request.path
        line = {"bytes": flow.metadata.get("bytes", 0), "status": status, "file": hub}
        with self.log.open("a", encoding="utf-8") as log:
            log.write(json.dumps(line) + "\n")


addons = [Count()]
