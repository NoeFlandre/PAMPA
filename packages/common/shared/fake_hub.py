"""A Hugging Face Hub in memory, for the tests: it answers the real ``huggingface_hub`` over its HTTP client.

The client keeps its own checks, retries and payloads, so a test sees what a job would do. It knows the few
routes the packages use. ``fail`` makes the next requests of a route go wrong:

- an HTTP status (429, 500...) refuses the request,
- ``CUT`` drops the connection before the Hub acts,
- ``LOST`` drops it after: the Hub has done the work and the answer never arrives.

``serve`` puts it in the place of the real Hub. A request to any other address fails the test.

Each package's tests link to this file (``tests/fake_hub.py``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from pathlib import PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote

from huggingface_hub import HfFileSystem, constants, set_client_factory

from pampa_common import hub, retry

if TYPE_CHECKING:
    import httpx2
else:  # huggingface_hub 1 brings the same library under its older name
    httpx2 = import_module("httpx2" if find_spec("httpx2") else "httpx")

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping

    import pytest

CUT, LOST = "cut", "lost"
WHEN = "2026-01-01T00:00:00.000Z"
LARGE = (".parquet", ".bin")  # what the Hub stores as large files, known by their SHA-256


@contextmanager
def serve(monkeypatch: pytest.MonkeyPatch) -> Generator[FakeHub]:
    """A fake Hub that answers every request of ``huggingface_hub`` while the block runs."""
    # hf_xet sends large files over connections of its own, to the real Hub.
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", True)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(hub, "PACER", retry.Pacer(1e9))
    monkeypatch.setattr(retry.time, "sleep", lambda _: None)  # huggingface_hub's own retries included
    HfFileSystem.clear_instance_cache()  # it keeps what it has read of another test's Hub
    found = FakeHub()
    set_client_factory(found.client)
    try:
        with TemporaryDirectory() as cache:  # never the machine's own cache, where the real files are
            monkeypatch.setattr(constants, "HF_HUB_CACHE", cache)
            yield found
    finally:
        set_client_factory(hub._client)


def git_id(content: bytes) -> str:
    """Git's id of a file."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


@dataclass
class Repo:
    """The branches, commits and pull requests of one repository."""

    commits: dict[str, dict[str, Any]] = field(default_factory=dict)  # id -> its files, its message
    refs: dict[str, str] = field(default_factory=dict)
    pulls: list[dict[str, Any]] = field(default_factory=list)

    def commit(self, ref: str, files: dict[str, dict[str, Any]], message: str) -> str:
        """Move ``ref`` to a new commit that holds ``files``."""
        sha = hashlib.sha1(f"{len(self.commits)}".encode(), usedforsecurity=False).hexdigest()
        self.commits[sha] = {"files": files, "message": message}
        self.refs[ref] = sha
        return sha

    def open(self, title: str, status: str) -> int:
        """Open a pull request at the head of main."""
        self.pulls.append({"num": len(self.pulls) + 1, "title": title, "status": status})
        self.refs[f"refs/pr/{len(self.pulls)}"] = self.refs["main"]
        return len(self.pulls)

    def at(self, revision: str) -> str:
        """The commit a revision names."""
        return revision if revision in self.commits else self.refs[revision]


class _Client(httpx2.Client):
    """httpx2's client, which takes a large file as huggingface_hub still passes it: as ``data``."""

    # Python 3.11 has no typing.override.
    def request(self, *args: Any, **options: Any) -> httpx2.Response:  # ty: ignore[missing-override-decorator]
        """Send a request, a raw body as ``content``: httpx2 warns about the other way."""
        if not isinstance(options.get("data"), dict | None):
            options["content"] = options.pop("data")
        return super().request(*args, **options)


class FakeHub:
    """The Hub: ``repos`` by their API path (``datasets/me/data``), and the ``requests`` it got, by route.

    ``sent`` holds the same requests whole, with their headers, parameters and time limits.
    """

    def __init__(self) -> None:
        self.repos: dict[str, Repo] = {}
        self.requests: list[tuple[str, str]] = []
        self.sent: list[httpx2.Request] = []
        self._failures: dict[str, list[int | str]] = defaultdict(list)
        self._large: dict[str, bytes] = {}  # the large files, by SHA-256

    # --- What a test sets up and reads ---------------------------------------------------------------------

    def publish(self, repo: str, files: Mapping[str, bytes], kind: str = "datasets") -> str:
        """Put ``files`` on main, in a repository made if it is missing; returns the commit."""
        found = self.repos.setdefault(f"{kind}/{repo}", Repo())
        return found.commit(
            "main", {path: self._entry(path, data) for path, data in files.items()}, "Published"
        )

    def fail(self, route: str, *failures: int | str) -> None:
        """Make the next requests of ``route`` (see ``ROUTES``) go wrong, one failure each."""
        self._failures[route] += failures

    def files(self, repo: str, ref: str = "main", kind: str = "datasets") -> dict[str, bytes]:
        """The files of a repository at a revision."""
        found = self.repos[f"{kind}/{repo}"]
        return {path: entry["data"] for path, entry in found.commits[found.at(ref)]["files"].items()}

    def messages(self, repo: str, kind: str = "datasets") -> list[str]:
        """The message of every commit but the published ones, the oldest first."""
        commits = self.repos[f"{kind}/{repo}"].commits.values()
        return [commit["message"] for commit in commits if commit["message"] != "Published"]

    def pulls(self, repo: str, kind: str = "datasets") -> list[tuple[int, str, str]]:
        """The number, title and status of every pull request."""
        return [(p["num"], p["title"], p["status"]) for p in self.repos[f"{kind}/{repo}"].pulls]

    def count(self, route: str) -> int:
        """The requests a route got, the failed ones included."""
        return sum(name == route for name, _ in self.requests)

    def client(self) -> httpx2.Client:
        """The HTTP client that reaches this Hub, paced as the real one."""
        return _Client(
            transport=httpx2.MockTransport(self._answer),
            event_hooks={"request": [hub.pace]},
            follow_redirects=True,
        )

    # --- The answers ---------------------------------------------------------------------------------------

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        path = unquote(request.url.raw_path.decode().partition("?")[0])
        for name, method, pattern, answer in ROUTES:
            match = re.fullmatch(pattern, path)
            if match and request.method in method:
                self.requests.append((name, path))
                self.sent.append(request)
                return self._maybe_fail(name, request, lambda: answer(self, request, *match.groups()))  # noqa: B023
        raise AssertionError(f"the fake Hub does not know {request.method} {path}")

    def _maybe_fail(
        self, name: str, request: httpx2.Request, answer: Callable[[], httpx2.Response]
    ) -> httpx2.Response:
        failure = self._failures[name].pop(0) if self._failures[name] else None
        if isinstance(failure, int):
            return httpx2.Response(failure, json={"error": f"the fake Hub answers {failure}"})
        if failure == CUT:
            raise httpx2.ConnectError("the connection was cut", request=request)
        response = answer()
        if failure == LOST:
            raise httpx2.ReadError("the answer was lost", request=request)
        return response

    def _entry(self, path: str, data: bytes) -> dict[str, Any]:
        entry = {"type": "file", "path": path, "size": len(data), "oid": git_id(data), "data": data}
        if path.endswith(LARGE):
            sha256 = hashlib.sha256(data).hexdigest()
            self._large[sha256] = data
            # As on the Hub, the Git id of a large file is that of its pointer, not of its content.
            entry |= {
                "oid": git_id(sha256.encode()),
                "lfs": {"oid": sha256, "size": len(data), "pointerSize": 134},
            }
        return entry

    def _info(self, request: httpx2.Request, repo: str, revision: str | None = None) -> httpx2.Response:
        found = self.repos[repo]
        if revision and revision not in {*found.refs, *found.commits}:
            return _missing("RevisionNotFound")
        commit = found.at(revision or "main")
        info: dict[str, Any] = {"id": repo.partition("/")[2], "sha": commit}
        if "blobs" in request.url.params:
            info["siblings"] = [_sibling(entry) for entry in found.commits[commit]["files"].values()]
        return httpx2.Response(200, json=info)

    def _refs(self, _: httpx2.Request, repo: str) -> httpx2.Response:
        refs = self.repos[repo].refs.items()
        tags = [
            {"name": name, "ref": f"refs/tags/{name}", "targetCommit": commit}
            for name, commit in refs
            if name != "main" and not name.startswith("refs/")
        ]
        return httpx2.Response(200, json={"branches": [], "converts": [], "tags": tags})

    def _tree(self, request: httpx2.Request, repo: str, revision: str, folder: str | None) -> httpx2.Response:
        found = self.repos[repo]
        under = f"{folder.rstrip('/')}/" if folder else ""
        entries = found.commits[found.at(revision)]["files"]
        inside = {
            path.removeprefix(under): entry for path, entry in entries.items() if path.startswith(under)
        }
        listed = [_shown(entry) for name, entry in sorted(inside.items()) if "/" not in name]
        if request.url.params.get("recursive") == "true":
            listed = [_shown(entry) for _, entry in sorted(inside.items())]
        else:
            folders = sorted({name.partition("/")[0] for name in inside if "/" in name})
            listed += [_folder(under + name) for name in folders]
        return httpx2.Response(200, json=listed) if listed or not under else _missing("EntryNotFound")

    def _paths(self, request: httpx2.Request, repo: str, revision: str) -> httpx2.Response:
        found = self.repos[repo]
        entries = found.commits[found.at(revision)]["files"]
        asked = parse_qs(request.content.decode()).get("paths", [])
        folders = {str(folder) for path in entries for folder in PurePosixPath(path).parents[:-1]}
        listed = [_shown(entries[path]) for path in asked if path in entries]
        listed += [_folder(path) for path in asked if path in folders]
        return httpx2.Response(200, json=listed)

    def _file(self, request: httpx2.Request, repo: str, revision: str, path: str) -> httpx2.Response:
        found = self.repos[repo if repo.startswith(("datasets/", "spaces/")) else f"models/{repo}"]
        entry = found.commits[found.at(revision)]["files"].get(path)
        if entry is None:
            return _missing("EntryNotFound")
        headers = {"X-Repo-Commit": found.at(revision), "ETag": f'"{entry["oid"]}"'}
        if request.method == "HEAD":
            return httpx2.Response(200, headers=headers | {"Content-Length": str(entry["size"])})
        asked = re.fullmatch(r"bytes=(\d+)-(\d+)", request.headers.get("range", ""))
        if asked:
            return httpx2.Response(
                206, headers=headers, content=entry["data"][int(asked[1]) : int(asked[2]) + 1]
            )
        return httpx2.Response(200, headers=headers, content=entry["data"])

    def _modes(self, request: httpx2.Request, repo: str, revision: str) -> httpx2.Response:
        entries = self.repos[repo].commits[self.repos[repo].at(revision)]["files"]
        files = [
            {
                "path": file["path"],
                "uploadMode": "lfs" if file["path"].endswith(LARGE) else "regular",
                "shouldIgnore": False,
                "oid": _shown_id(entries.get(file["path"])),
            }
            for file in json.loads(request.content)["files"]
        ]
        return httpx2.Response(200, json={"files": files})

    def _batch(self, request: httpx2.Request, _: str) -> httpx2.Response:
        """Where to send each large file."""
        objects = [
            item | {"actions": {"upload": {"href": f"https://huggingface.co/upload/{item['oid']}"}}}
            for item in json.loads(request.content)["objects"]
        ]
        return httpx2.Response(200, json={"transfer": "basic", "objects": objects})

    def _upload(self, request: httpx2.Request, sha256: str) -> httpx2.Response:
        self._large[sha256] = request.read()
        return httpx2.Response(200)

    def _commit(self, request: httpx2.Request, repo: str, revision: str) -> httpx2.Response:
        found, parts = self.repos[repo], [json.loads(line) for line in request.content.splitlines()]
        header, operations = parts[0]["value"], parts[1:]
        opens = "create_pr" in request.url.params
        if not opens and not revision.startswith("refs/pr/"):
            raise AssertionError(f"a commit went to {revision}")
        if header.get("parentCommit") not in {None, found.at(revision)}:
            return httpx2.Response(412, json={"error": "a commit has happened since"})
        files = dict(found.commits[found.at(revision)]["files"])
        if any(not self._apply(operation, files) for operation in operations):
            return httpx2.Response(404, json={"error": "A file with this name doesn't exist"})
        if opens:
            revision = f"refs/pr/{found.open(header['summary'], 'open')}"
        sha = found.commit(revision, files, header["summary"])
        url = f"https://huggingface.co/{repo}"
        pull = f"{url}/discussions/{revision.rpartition('/')[2]}"
        return httpx2.Response(
            200,
            json={
                "commitUrl": f"{url}/commit/{sha}",
                "commitOid": sha,
                "pullRequestUrl": pull if opens else None,
            },
        )

    def _apply(self, operation: dict[str, Any], files: dict[str, dict[str, Any]]) -> bool:
        """Make one change to ``files``; False when it deletes a file that is not there."""
        path = operation["value"]["path"]
        if operation["key"] == "deletedFile":
            return files.pop(path, None) is not None
        if operation["key"] == "deletedFolder":
            inside = [name for name in files if name.startswith(path)]
            return bool([files.pop(name) for name in inside])
        files[path] = self._entry(path, self._sent(operation))
        return True

    def _sent(self, operation: dict[str, Any]) -> bytes:
        value = operation["value"]
        if operation["key"] == "file":
            return base64.b64decode(value["content"])
        return self._large[value["oid"]]

    def _discussions(self, request: httpx2.Request, repo: str) -> httpx2.Response:
        found = self.repos[repo]
        if request.method == "POST":
            return httpx2.Response(
                200, json={"num": found.open(json.loads(request.content)["title"], "draft")}
            )
        listed = [_discussion(repo, pull) for pull in reversed(found.pulls)]
        return httpx2.Response(200, json={"count": len(listed), "start": 0, "discussions": listed})

    def _discussion(self, _: httpx2.Request, repo: str, number: str) -> httpx2.Response:
        more = {"changes": {"base": "refs/heads/main"}, "filesWithConflicts": [], "events": []}
        return httpx2.Response(200, json=_discussion(repo, self.repos[repo].pulls[int(number) - 1]) | more)

    def _status(self, request: httpx2.Request, repo: str, number: str) -> httpx2.Response:
        status = json.loads(request.content)["status"]
        self.repos[repo].pulls[int(number) - 1]["status"] = status
        event = {
            "id": "1",
            "type": "status-change",
            "createdAt": WHEN,
            "author": {"name": "me"},
            "data": {"status": status},
        }
        return httpx2.Response(200, json={"newStatus": event})

    def _create(self, request: httpx2.Request) -> httpx2.Response:
        asked = json.loads(request.content)
        kind, name = f"{asked['type']}s", f"{asked['organization']}/{asked['name']}"
        exists = f"{kind}/{name}" in self.repos
        if not exists:
            self.publish(name, {}, kind)
        return httpx2.Response(409 if exists else 200, json={"url": f"https://huggingface.co/{kind}/{name}"})

    def _yaml(self, _: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, json={"warnings": [], "errors": []})


def _missing(code: str) -> httpx2.Response:
    return httpx2.Response(404, headers={"X-Error-Code": code}, json={"error": code})


def _shown(entry: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in entry.items() if key != "data"}


def _folder(path: str) -> dict[str, Any]:
    return {"type": "directory", "path": path, "oid": git_id(b"")}


def _sibling(entry: dict[str, Any]) -> dict[str, Any]:
    """A file as the page of its repository lists it, which has other names than the tree."""
    large = {"lfs": {**entry["lfs"], "sha256": entry["lfs"]["oid"]}} if "lfs" in entry else {}
    return {"rfilename": entry["path"], "size": entry["size"], "blobId": entry["oid"], **large}


def _shown_id(entry: dict[str, Any] | None) -> str | None:
    """The id an upload is compared with: the SHA-256 of a large file, else its Git id."""
    return str(entry.get("lfs", entry)["oid"]) if entry else None


def _discussion(repo: str, pull: dict[str, Any]) -> dict[str, Any]:
    kind, _, name = repo.partition("/")
    where = {"name": name, "type": kind.removesuffix("s")}
    return pull | {"author": {"name": "me"}, "createdAt": WHEN, "repo": where, "isPullRequest": True}


_REPO = r"/api/((?:datasets|spaces|models)/[^/]+/[^/]+)"
# Each route: its name, its methods, its path and what answers it. The first that matches does.
ROUTES: list[tuple[str, tuple[str, ...], str, Callable[..., httpx2.Response]]] = [
    (
        "file",
        ("GET", "HEAD"),
        r"/((?:datasets/|spaces/)?[^/]+/[^/]+)/resolve/(refs/pr/\d+|[^/]+)/(.+)",
        FakeHub._file,
    ),
    ("create", ("POST",), r"/api/repos/create", FakeHub._create),
    ("yaml", ("POST",), r"/api/validate-yaml", FakeHub._yaml),
    ("refs", ("GET",), _REPO + r"/refs", FakeHub._refs),
    ("tree", ("GET",), _REPO + r"/tree/(refs/pr/\d+|[^/]+)(?:/(.+))?", FakeHub._tree),
    ("paths", ("POST",), _REPO + r"/paths-info/(.+)", FakeHub._paths),
    ("modes", ("POST",), _REPO + r"/preupload/(.+)", FakeHub._modes),
    ("batch", ("POST",), r"/((?:datasets|spaces)/[^/]+/[^/]+)\.git/info/lfs/objects/batch", FakeHub._batch),
    ("upload", ("PUT",), r"/upload/(\w+)", FakeHub._upload),
    ("commit", ("POST",), _REPO + r"/commit/(.+)", FakeHub._commit),
    ("status", ("POST",), _REPO + r"/discussions/(\d+)/status", FakeHub._status),
    ("discussion", ("GET",), _REPO + r"/discussions/(\d+)", FakeHub._discussion),
    ("discussions", ("GET", "POST"), _REPO + r"/discussions", FakeHub._discussions),
    ("info", ("GET",), _REPO + r"(?:/revision/(.+))?", FakeHub._info),
]
