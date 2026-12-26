import json
from pathlib import Path
from typing import Any

import pytest

from pampa_common import crap as module
from pampa_common.crap import Function, crap, functions, report


def coverage_of(path: Path, executed: list[int], missing: list[int]) -> dict[str, Any]:
    lines = {"executed_lines": executed, "missing_lines": missing}
    return {"files": {str(path): lines}}


def test_crap_formula() -> None:
    assert crap(complexity=1, coverage=1.0) == 1
    assert crap(complexity=3, coverage=0.0) == 12
    assert crap(complexity=2, coverage=0.5) == pytest.approx(2 + 4 * 0.125)


def test_functions_join_complexity_and_coverage(tmp_path: Path) -> None:
    source = tmp_path / "m.py"
    f = "def f(x):\n    if x:\n        return 1\n    return 2\n"
    source.write_text(f + "\n\ndef g():\n    return 3\n")
    cov = coverage_of(source, executed=[1, 2, 4, 7], missing=[3, 8])

    out = sorted(functions(cov), key=lambda f: f.name)

    assert out == [
        Function(str(source), "f", 1, 2, 3 / 4),
        Function(str(source), "g", 7, 1, 1 / 2),
    ]


def test_functions_score_methods_not_classes(tmp_path: Path) -> None:
    source = tmp_path / "m.py"
    source.write_text("class C:\n    def m(self):\n        return 1\n")

    out = functions(coverage_of(source, executed=[1, 2, 3], missing=[]))

    assert [f.name for f in out] == ["C.m"]


def test_function_without_measured_statements_counts_as_covered(tmp_path: Path) -> None:
    source = tmp_path / "m.py"
    source.write_text("def f():\n    pass\n")

    (out,) = functions(coverage_of(source, executed=[], missing=[]))

    assert out.coverage == 1.0


def test_report_flags_functions_at_or_over_threshold() -> None:
    fns = [Function("a.py", "ok", 1, 1, 1.0), Function("a.py", "bad", 5, 3, 0.0)]

    lines, worst = report(fns, threshold=6)

    assert worst == 12
    assert lines == ["CRAP  12.0  a.py:5 bad"]


def test_report_of_nothing_is_zero() -> None:
    assert report([], threshold=6) == ([], 0.0)


def test_main_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cov_file = tmp_path / "coverage.json"
    cov_file.write_text(json.dumps({"files": {}}))
    assert module.main([str(cov_file), "6"]) == 0
    assert "max CRAP 0.0 (threshold 6)" in capsys.readouterr().out

    bad = [Function("a.py", "bad", 1, 9, 1.0)]
    monkeypatch.setattr(module, "functions", lambda _: bad)
    assert module.main([str(cov_file), "6"]) == 1


def test_report_lets_a_frozen_function_through() -> None:
    fns = [Function("a.py", "old", 5, 3, 0.0), Function("a.py", "new", 9, 3, 0.0)]

    lines, worst = report(fns, threshold=6, frozen={"a.py::old"})

    assert worst == 12
    assert lines == ["CRAP  12.0  a.py:9 new"]


def test_report_flags_a_frozen_entry_that_no_longer_fails() -> None:
    fns = [Function("a.py", "fixed", 5, 1, 1.0)]

    lines, _ = report(fns, threshold=6, frozen={"a.py::fixed", "a.py::gone"})

    assert lines == [
        "frozen a.py::fixed scores under 6 now: delete its line",
        "frozen a.py::gone scores under 6 now: delete its line",
    ]


def test_main_reads_the_frozen_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cov_file = tmp_path / "coverage.json"
    cov_file.write_text(json.dumps({"files": {}}))
    frozen = tmp_path / "crap-frozen.txt"
    frozen.write_text("# functions over the threshold when the gate came in\na.py::bad\n\n")
    monkeypatch.setattr(module, "functions", lambda _: [Function("a.py", "bad", 1, 9, 1.0)])

    assert module.main([str(cov_file), "6", str(frozen)]) == 0


def test_a_function_ends_at_its_last_line(tmp_path: Path) -> None:
    source = tmp_path / "m.py"
    source.write_text("def f():\n    return 1\nprint()\n")

    (out,) = functions(coverage_of(source, executed=[1, 2], missing=[3]))

    assert out.coverage == 1.0


def test_report_lists_the_worst_first_from_the_threshold_on() -> None:
    fns = [Function("a.py", f"f{cc}", cc, cc, 1.0) for cc in (5, 6, 9, 7, 8)]

    lines, _ = report(fns, threshold=6)

    assert [line.split()[-1] for line in lines] == ["f9", "f8", "f7", "f6"]


def test_main_prints_a_line_per_failure_then_the_worst_score(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cov_file, frozen = tmp_path / "coverage.json", tmp_path / "crap-frozen.txt"
    cov_file.write_text(json.dumps({"files": {}}))
    frozen.write_text("  # an indented comment\n")
    monkeypatch.setattr(module, "functions", lambda _: [Function("a.py", "bad", 1, 9, 1.0)])

    assert module.main([str(cov_file), "6", str(frozen)]) == 1
    assert capsys.readouterr().out == "CRAP   9.0  a.py:1 bad\nmax CRAP 9.0 (threshold 6)\n"
