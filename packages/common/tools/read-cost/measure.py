# /// script
# requires-python = ">=3.11"
# dependencies = ["certifi", "datasets", "duckdb", "mitmproxy", "pillow", "polars"]
# ///
"""Run the requests of ``requests.md`` and print what each one costs a reader who has nothing on disk.

Each request runs alone, in its own process with an empty Hugging Face cache, behind a proxy on this machine
(``count.py``) that counts what comes in. The table gives the time, the MB downloaded, and the requests that
count towards the Hub's limit on files.

Usage: ``uv run measure.py [--only WORD] [--minutes 10]``.
"""

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import certifi

HERE = Path(__file__).parent
_REQUEST = re.compile(r"^### (.+?)\n.*?^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
_CA_VARIABLES = ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")
# DuckDB takes its certificates from a setting of its own.
_DUCKDB = 'import duckdb, os\nduckdb.sql(f"SET ca_cert_file=\'{os.environ["SSL_CERT_FILE"]}\'")\n'


def requests(page: str) -> list[tuple[str, str]]:
    """The title and the code of each request of ``page``."""
    return _REQUEST.findall(page)


def _port() -> int:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        return free.getsockname()[1]


def _wait(port: int) -> None:
    for _ in range(100):
        with socket.socket() as proxy:
            if proxy.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.2)
    sys.exit("the counting proxy did not start")


def measure(code: str, minutes: float) -> str:
    """Run ``code`` behind the counting proxy: the last three cells of its row."""
    with tempfile.TemporaryDirectory() as folder:
        work, port = Path(folder), _port()
        log, authorities = work / "log", work / "ca.pem"
        log.touch()
        outer = os.environ.get("HTTPS_PROXY")
        trusted = os.environ.get("SSL_CERT_FILE", certifi.where())
        proxy = subprocess.Popen(
            ["mitmdump", "-q", "-p", str(port), "-s", str(HERE / "count.py")]
            + ["--set", f"confdir={work}", "--set", f"ssl_verify_upstream_trusted_ca={trusted}"]
            + (["--mode", f"upstream:{outer}"] if outer else []),
            env=os.environ | {"READ_COST_LOG": str(log)},
        )
        try:
            _wait(port)
            authorities.write_bytes(
                Path(trusted).read_bytes() + (work / "mitmproxy-ca-cert.pem").read_bytes()
            )
            ways = dict.fromkeys(("HTTPS_PROXY", "https_proxy"), f"http://127.0.0.1:{port}")
            environment = os.environ | ways | dict.fromkeys(_CA_VARIABLES, str(authorities))
            environment |= {"HF_HOME": str(work / "hub"), "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
            start = time.monotonic()
            try:
                done = subprocess.run(
                    [sys.executable, "-c", (_DUCKDB if "duckdb" in code else "") + code],
                    env=environment, timeout=minutes * 60, check=False,
                )  # fmt: skip
                ended = "" if done.returncode == 0 else " (failed)"
            except subprocess.TimeoutExpired:
                ended = " (stopped)"
            seconds = time.monotonic() - start
        finally:
            proxy.terminate()
            proxy.wait()
        answers = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    megabytes = sum(answer["bytes"] for answer in answers) / 1e6
    return f"{seconds:,.0f} s{ended} | {megabytes:,.0f} | {sum(answer['file'] for answer in answers):,}"


def main() -> None:
    """Measure the requests whose title holds the word asked for, one after the other."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="", help="measure only the requests with this word in their title")
    parser.add_argument("--minutes", type=float, default=10, help="stop a request after this long")
    options = parser.parse_args()
    print("| Request | Time | MB downloaded | File requests |\n|---|---:|---:|---:|")
    for title, code in requests((HERE / "requests.md").read_text(encoding="utf-8")):
        if options.only in title:
            print(f"| {title} | {measure(code, options.minutes)} |", flush=True)


if __name__ == "__main__":
    main()
