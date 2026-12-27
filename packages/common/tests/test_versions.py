import io

import pytest

from pampa_common.versions import main

PROJECT = """[project]
name = "x"
dependencies = ["polars>=2", "pampa-common[hub]"]

[project.optional-dependencies]
gpu = ["vLLM==0.33.0 ; sys_platform == 'linux'"]

[dependency-groups]
dev = [{ include-group = "maps" }, "import_linter[x]>=2"]
"""
EXCEPTIONS = "# a comment\n\n"


def package(name, version, source='registry = "https://pypi.org/simple"'):
    return f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {{ {source} }}\n'


@pytest.fixture
def check(tmp_path, monkeypatch, capsys):
    """Checks a repository with these packages in each folder's lock, and these exceptions."""
    monkeypatch.chdir(tmp_path)

    def run(locks, exceptions="", project=PROJECT):
        names = []
        for folder, packages in locks.items():
            (tmp_path / folder).mkdir(parents=True)
            (tmp_path / folder / "pyproject.toml").write_text(project)
            (tmp_path / folder / "uv.lock").write_text("version = 1\n" + "".join(packages))
            names.append(f"{folder}/uv.lock\n")
        (tmp_path / "exceptions.txt").write_text(EXCEPTIONS + exceptions)
        monkeypatch.setattr("sys.stdin", io.StringIO("".join(names)))
        status = main(["exceptions.txt"])
        return status, capsys.readouterr().out

    return run


def test_one_version_everywhere_passes(check):
    status, out = check({"a": [package("polars", "2.2.0")], "b": [package("polars", "2.2.0")]})
    assert (status, out) == (0, "2 lock files give each library in one version\n")


def test_two_versions_fail_and_the_message_names_the_locks_and_the_cure(check):
    locks = {
        name: [package("polars", version)]
        for name, version in (("a", "2.2.0"), ("b", "2.10.0"), ("c", "2.2.0"))
    }
    status, out = check(locks)
    assert status == 1
    assert out == (
        "polars: 2.10.0 in b, 2.2.0 in a c. Choose one and run `uv lock --upgrade-package polars==VERSION` "
        "in the other folders, or list the exception and its reason in exceptions.txt\n"
    )


def test_each_library_that_differs_has_its_line(check):
    locks = {name: [package("polars", version), package("vllm", version)] for name, version in ("a1", "b2")}
    assert [line.split(":")[0] for line in check(locks)[1].splitlines()] == ["polars", "vllm"]


def test_a_project_that_asks_for_nothing_has_nothing_to_compare(check):
    locks = {"a": [package("polars", "1")], "b": [package("polars", "2")]}
    assert check(locks, project='[project]\nname = "x"\n')[0] == 0


def test_two_versions_in_one_lock_fail(check):
    status, out = check({"a": [package("polars", "2.1.0"), package("polars", "2.2.0")]})
    assert status == 1
    assert "2.1.0 in a, 2.2.0 in a" in out


@pytest.mark.parametrize("library", ["vllm", "import-linter"])
def test_the_libraries_of_extras_and_groups_count_however_they_are_written(check, library):
    status, out = check({"a": [package(library, "1")], "b": [package(library, "2")]})
    assert status == 1
    assert out.startswith(f"{library}: ")


def test_a_library_that_no_project_asks_for_may_differ(check):
    assert check({"a": [package("certifi", "1")], "b": [package("certifi", "2")]})[0] == 0


def test_the_packages_of_this_repository_have_no_version_to_compare(check):
    ours = '[[package]]\nname = "pampa-common"\nsource = { editable = "../common" }\n'
    git = package("pampa-common", "0.13.0", 'git = "https://example.org"')
    assert check({"a": [ours], "b": [git]})[0] == 0


def test_a_build_of_the_same_version_is_no_other_version(check):
    assert check({"a": [package("polars", "2.2.0")], "b": [package("polars", "2.2.0+cpu")]})[0] == 0


def test_an_exception_excuses_one_version_in_one_folder(check):
    locks = {"a": [package("polars", "2.2.0")], "b": [package("polars", "2.1.0"), package("polars", "2.2.0")]}
    assert check(locks, "polars b 2.1.0 the engine needs it\n")[0] == 0


@pytest.mark.parametrize("row", ["polars a 2.1.0", "polars b 2.0.0", "vllm b 2.1.0"])
def test_an_exception_for_something_else_excuses_nothing(check, row):
    status, out = check(
        {"a": [package("polars", "2.2.0")], "b": [package("polars", "2.1.0")]}, f"{row} why\n"
    )
    assert status == 1
    assert "polars: 2.1.0 in b, 2.2.0 in a." in out
    assert f"{row}: exceptions.txt lists it, and it is no longer needed" in out


def test_an_exception_for_every_folder_excuses_every_version(check):
    locks = {"a": [package("vllm", "1")], "b": [package("vllm", "2")]}
    assert check(locks, "vllm * * each job has its own\n")[0] == 0


@pytest.mark.parametrize("row", ["polars b 2.2.0", "polars * *"])
def test_an_exception_fails_once_the_versions_agree(check, row):
    locks = {"a": [package("polars", "2.2.0")], "b": [package("polars", "2.2.0")]}
    status, out = check(locks, f"{row} why\n")
    assert status == 1
    assert out == f"{row}: exceptions.txt lists it, and it is no longer needed\n"


def test_an_exception_without_a_reason_fails(check):
    with pytest.raises(ValueError, match=r"exceptions.txt: vllm \* \*: give the reason"):
        check({"a": [package("vllm", "1")]}, "vllm * *\n")


def test_a_long_reason_is_read_like_a_short_one(check):
    locks = {"a": [package("polars", "2.2.0")], "b": [package("polars", "2.1.0"), package("polars", "2.2.0")]}
    assert check(locks, "polars b 2.1.0 the engine needs it until its next version\n")[0] == 0
