import hashlib
import subprocess
from base64 import b64encode
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from pampa_common import inputs, pinned
from pampa_common.inputs import Input

COMMIT, OTHER = "a" * 40, "b" * 40
MAP = "https://example.org/map.zip"
HEADER = "kind,name,pin,files,size_bytes,licence,copy,used_by\n"
MODEL_ROW = f"model,org/model,{COMMIT},,10,mit,,src/run.py\n"
LOAD = f'model = AutoModel.from_pretrained("org/model", revision="{COMMIT}")\n'


@pytest.fixture
def repository(tmp_path):
    """Makes a git repository of the given files, by path."""

    def make(files):
        for path, text in files.items():
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_text(text, encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
        return tmp_path

    return make


def test_a_list_that_matches_the_code_passes(repository, capsys):
    root = repository({"inputs.csv": HEADER + MODEL_ROW, "src/run.py": LOAD})
    assert inputs.main([str(root)]) == 0
    assert capsys.readouterr().out == "inputs.csv and the code agree\n"


@pytest.mark.parametrize(
    ("path", "text", "name"),
    [
        pytest.param("src/other.py", f'REVISION = "{OTHER}"\n', OTHER, id="a commit"),
        pytest.param("src/models.csv", f"org/new,{OTHER}\n", OTHER, id="a commit in a table"),
        pytest.param("src/other.py", f'URL = "{MAP}"\n', MAP, id="a file"),
        pytest.param("src/run.sh", f"curl {MAP}\n", MAP, id="a file in a job script"),
        pytest.param("web/map.js", f'fetch("{MAP}")\n', MAP, id="a file in a web page"),
        pytest.param("src/libraries.txt", f"x @ {MAP}\n", MAP, id="a file in a list of libraries"),
        pytest.param(
            "src/other.py", f'REVISION = "{COMMIT}"\n', COMMIT, id="a commit listed for another file"
        ),
    ],
)
def test_an_input_the_list_does_not_have_is_named(repository, capsys, path, text, name):
    root = repository({"inputs.csv": HEADER + MODEL_ROW, "src/run.py": LOAD, path: text})
    assert inputs.main([str(root)]) == 1
    assert capsys.readouterr().out == f"{path}: {name} is not in inputs.csv for this file\n"


def test_each_disagreement_has_its_line(repository, capsys):
    root = repository({"inputs.csv": HEADER, "src/a.py": f'A = "{COMMIT}"\n', "src/b.py": f'B = "{OTHER}"\n'})
    assert inputs.main([str(root)]) == 1
    assert [line.split(":")[0] for line in capsys.readouterr().out.splitlines()] == ["src/a.py", "src/b.py"]


def test_a_folder_that_git_does_not_know_is_an_error_and_not_an_empty_repository(tmp_path):
    (tmp_path / "inputs.csv").write_text(HEADER)
    with pytest.raises(subprocess.CalledProcessError):
        inputs.disagreements(tmp_path)


@pytest.mark.parametrize("path", ["src/tests/test_run.py", "engines/tiny_models.py"])
def test_the_versions_that_the_tests_make_up_are_not_inputs(repository, path):
    root = repository({"inputs.csv": HEADER, path: LOAD + f'URL = "{MAP}"\n'})
    assert inputs.disagreements(root) == []


def test_a_file_that_two_places_share_is_read_once(repository, tmp_path):
    (tmp_path / "space").mkdir()
    (tmp_path / "space/run.py").symlink_to("../src/run.py")
    root = repository({"inputs.csv": HEADER + MODEL_ROW, "src/run.py": LOAD})
    assert inputs.disagreements(root) == []


def test_a_row_that_no_code_reads_any_more_is_named(repository):
    service = "service,https://example.org/style,,,,terms,,src/gone.py\n"
    root = repository({"inputs.csv": HEADER + MODEL_ROW + service, "src/run.py": "x = 1\n"})
    assert inputs.disagreements(root) == [
        f"org/model: src/run.py does not hold {COMMIT}",
        "https://example.org/style: src/gone.py does not hold https://example.org/style",
    ]


@pytest.mark.parametrize(
    ("call", "locked"),
    [
        ('AutoTokenizer.from_pretrained("org/model")', False),
        ('SentenceTransformer("org/model", device="cpu")', False),
        ("AutoModel.from_pretrained(name, revision=revision)", True),
        ("AutoModel.from_pretrained(folder, local_files_only=True)", True),
        ('print("org/model")', True),
        ("loaders[0](name)", True),
    ],
)
def test_a_model_loaded_at_whichever_version_is_online_is_named(repository, call, locked):
    root = repository({"inputs.csv": HEADER, "src/run.py": f"\n{call}\n"})
    expected = [] if locked else ["src/run.py:2: a model is loaded without a revision"]
    assert inputs.disagreements(root) == expected


def _row(kind, name, pin="", files="", size_bytes=""):
    return Input(kind, name, pin, files, str(size_bytes), "mit", "", "src/run.py")


@pytest.fixture
def hub(monkeypatch):
    """A Hub whose one repository holds two files, of 10 and 5 bytes; returns the calls it gets."""
    calls = []

    class Hub:
        def list_repo_tree(self, name, **options):
            calls.append((name, options))
            files = [
                SimpleNamespace(path="model.bin", size=10),
                SimpleNamespace(path="docs/README.md", size=5),
            ]
            return [] if name == "org/empty" else [SimpleNamespace(path="docs"), *files]

    monkeypatch.setattr(inputs, "Hub", Hub)
    return calls


def test_a_hub_repository_is_read_at_its_commit(hub):
    whole = _row("model", "org/model", COMMIT, size_bytes=15)
    part = _row("dataset", "org/data", OTHER, "model.bin", 10)
    assert inputs.changes([whole, part]) == []
    assert sorted(hub) == [
        ("org/data", {"repo_type": "dataset", "revision": OTHER, "recursive": True}),
        ("org/model", {"repo_type": "model", "revision": COMMIT, "recursive": True}),
    ]


@pytest.mark.usefixtures("hub")
def test_a_hub_repository_without_a_file_we_read_is_reported():
    gone = _row("model", "org/model", COMMIT, "model.bin vocabulary.json", 1010)._replace(copy="ours")
    empty = _row("model", "org/empty", COMMIT, size_bytes=3)
    assert inputs.changes([gone, empty]) == [
        f"- org/model ({COMMIT}, licence mit), read by src/run.py: 10 bytes, expected 1,010. Our copy: ours.",
        f"- org/empty ({COMMIT}, licence mit), read by src/run.py: 0 bytes, expected 3. We have no copy.",
    ]


def _served(monkeypatch, content):
    monkeypatch.setattr(pinned, "_get", lambda _url, path: path.write_bytes(content))


def test_a_file_and_a_script_are_downloaded_and_compared(monkeypatch):
    digest = hashlib.sha256(b"data").hexdigest()
    integrity = "sha384-" + b64encode(hashlib.sha384(b"data").digest()).decode()
    rows = [_row("file", MAP, digest, size_bytes=inputs.LARGE), _row("script", MAP, integrity, size_bytes=4)]
    _served(monkeypatch, b"data")
    assert inputs.changes(rows) == []
    _served(monkeypatch, b"changed")
    assert [line.split(": ")[1] for line in inputs.changes(rows)] == [MAP, MAP]


def test_only_the_size_of_a_large_file_is_compared(monkeypatch):
    row = _row("file", MAP, "0" * 64, size_bytes=inputs.LARGE + 1)
    monkeypatch.setattr(inputs, "_size", {MAP: inputs.LARGE + 1}.__getitem__)
    assert inputs.changes([row]) == []
    monkeypatch.setattr(inputs, "_size", {MAP: 7}.__getitem__)
    (line,) = inputs.changes([row])
    assert line.endswith("read by src/run.py: 7 bytes, expected 100,000,001. We have no copy.")


def test_a_folder_and_a_service_are_asked_for(monkeypatch):
    asked = []
    monkeypatch.setattr(pinned, "objects", lambda *folder: asked.append(folder))
    monkeypatch.setattr(pinned, "read", asked.append)
    assert inputs.changes([_row("folder", "https://bucket.org/maps/2021/", "f" * 64)]) == []
    assert inputs.changes([_row("service", "https://example.org/style")]) == []
    assert asked == [("https://bucket.org", "maps/2021/", "f" * 64), "https://example.org/style"]


def test_a_host_that_fails_for_a_moment_is_asked_again(monkeypatch):
    waits, answers = [], [TimeoutError("slow"), TimeoutError("slow"), None]

    def read(_url):
        if error := answers.pop(0):
            raise error

    monkeypatch.setattr(pinned, "read", read)
    monkeypatch.setattr("time.sleep", waits.append)
    assert inputs.changes([_row("service", "https://example.org/style")]) == []
    assert waits == [20, 40]


def test_a_host_that_stays_down_is_asked_four_times(monkeypatch):
    waits = []

    def read(_url):
        raise TimeoutError("slow")

    monkeypatch.setattr(pinned, "read", read)
    monkeypatch.setattr("time.sleep", waits.append)
    assert len(inputs.changes([_row("service", "https://example.org/style")])) == 1
    assert waits == [20, 40, 80]


def test_the_report_counts_the_inputs_and_names_those_gone(repository, monkeypatch, capsys):
    root = repository({"inputs.csv": HEADER + "service,https://example.org/style,,,,terms,,src/map.js\n"})
    monkeypatch.setattr(pinned, "read", lambda _url: "")
    assert inputs.main([str(root), "--online"]) == 0
    assert capsys.readouterr().out == "## Inputs: 0 gone or changed of 1\n\n"

    def gone(_url):
        raise ValueError("gone")

    monkeypatch.setattr(pinned, "read", gone)
    assert inputs.main([str(root), "--online"]) == 1
    assert capsys.readouterr().out == (
        "## Inputs: 1 gone or changed of 1\n\n"
        "- https://example.org/style (no version, licence terms), read by src/map.js: "
        "gone. We have no copy.\n"
    )


def test_the_size_of_a_file_is_asked_without_downloading_it(monkeypatch):
    asked = []

    def urlopen(request, timeout):
        asked.append((request.full_url, request.get_method(), request.get_header("User-agent"), timeout))
        return nullcontext(SimpleNamespace(headers={"Content-Length": "12"}))

    monkeypatch.setattr(inputs, "urlopen", urlopen)
    assert inputs._size(MAP) == 12
    assert asked == [(MAP, "HEAD", pinned.AGENT, pinned.TIMEOUT_S)]
