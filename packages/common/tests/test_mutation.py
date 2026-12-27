import json
from pathlib import Path

import pytest

from pampa_common import mutation as module
from pampa_common.mutation import Stats, verdict


def stats(**counts: int) -> Stats:
    return Stats.from_json(counts)


def test_score_counts_timeouts_and_segfaults_as_caught() -> None:
    caught = stats(killed=6, timeout=1, segfault=1, survived=1, no_tests=1, suspicious=0, skipped=5)

    assert caught.score == pytest.approx(8 / 10)


def test_score_of_no_mutant_is_one() -> None:
    assert stats().score == 1.0


def test_verdict_passes_at_the_floor() -> None:
    ok, line = verdict(stats(killed=9, survived=1), floor=0.9)

    assert ok
    assert line == "mutation score 90.0% (floor 90.0%)"


def test_verdict_fails_below_the_floor() -> None:
    ok, line = verdict(stats(killed=8, survived=2), floor=0.9)

    assert not ok
    assert line == "mutation score 80.0% is below the floor of 90.0%: kill the survivors (mutmut results)"


def test_verdict_asks_to_raise_a_floor_left_behind() -> None:
    ok, line = verdict(stats(killed=99, survived=1), floor=0.9)

    assert ok
    assert line.endswith("raise MUTATION_FLOOR to 0.99 in the Makefile")


def test_verdict_says_how_many_breaks_were_caught_only_by_a_hang() -> None:
    ok, line = verdict(stats(killed=7, timeout=1, segfault=1, survived=1), floor=0.9)

    assert ok
    assert line == "mutation score 90.0% (2 caught only because the tests hung or crashed) (floor 90.0%)"


def test_verdict_fails_when_some_mutants_never_ran() -> None:
    ok, line = verdict(stats(killed=8, timeout=1, survived=1, skipped=2, total=15), floor=0.0)

    assert not ok
    assert line == "3 mutants without a result: the score is not a result"


def test_verdict_passes_when_every_mutant_has_a_result() -> None:
    ok, _ = verdict(stats(killed=9, survived=1, skipped=2, total=12), floor=0.9)

    assert ok


def test_verdict_fails_an_interrupted_run() -> None:
    ok, line = verdict(stats(killed=1, check_was_interrupted_by_user=1, total=2), floor=0.0)

    assert not ok
    assert line == "1 mutants without a result: the score is not a result"


@pytest.mark.parametrize(("killed", "code"), [(9, 0), (1, 1)])
def test_main_reads_the_stats_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], killed: int, code: int
) -> None:
    path = tmp_path / "mutmut-cicd-stats.json"
    path.write_text(json.dumps({"killed": killed, "survived": 1}))

    assert module.main([str(path), "0.85"]) == code
    assert "mutation score" in capsys.readouterr().out


def test_a_suspicious_mutant_is_missed() -> None:
    assert stats(killed=1, suspicious=1).score == 0.5


def test_verdict_asks_to_raise_the_floor_from_exactly_one_point_above() -> None:
    _, line = verdict(stats(killed=51, survived=49), floor=0.5)
    assert line.endswith("raise MUTATION_FLOOR to 0.51 in the Makefile")

    _, line = verdict(stats(killed=50), floor=0.5)
    assert line.endswith("raise MUTATION_FLOOR to 1.00 in the Makefile")
