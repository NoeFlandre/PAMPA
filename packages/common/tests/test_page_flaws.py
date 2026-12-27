import io
import json

import pytest

from pampa_common import inputs, page_flaws, pinned

HEADER = ",".join(inputs.Input._fields) + "\n"
FLAW = {
    "id": "GHSA-1",
    "summary": "Runs code",
    "affected": [
        {"ranges": [{"events": [{"introduced": "6.0.0"}, {"fixed": "6.4.1"}]}]},
        {"ranges": [{"events": [{"introduced": "0"}, {"fixed": "5.24.1"}]}]},
    ],
}


def _script(address, page="page.py"):
    return f"script,{address},sha384-x,,1,MIT,,{page}\n"


@pytest.fixture
def check(tmp_path, monkeypatch, capsys):
    """Runs the check on a list of inputs, with what OSV answers for each (package, version)."""

    def run(rows, known):
        asked = []

        def urlopen(request, timeout):
            assert (request.full_url, request.get_method(), timeout) == (
                page_flaws.OSV,
                "POST",
                pinned.TIMEOUT_S,
            )
            assert request.get_header("Content-type") == "application/json"
            question = json.loads(request.data)
            assert question["package"]["ecosystem"] == "npm"
            asked.append((question["package"]["name"], question["version"]))
            answer = known.get(asked[-1], {})
            if isinstance(answer, list):
                answer = answer.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return io.BytesIO(json.dumps(answer).encode())

        monkeypatch.setattr("urllib.request.urlopen", urlopen)
        monkeypatch.setattr("time.sleep", lambda _seconds: None)
        (tmp_path / inputs.LIST).write_text(HEADER + "".join(rows), encoding="utf-8")
        return page_flaws.main([str(tmp_path)]), capsys.readouterr().out, asked

    return run


def test_a_flaw_is_named_with_its_page_and_its_fixes(check):
    rows = [
        _script("https://unpkg.com/map@4.7.1/dist/map.css", "b.py"),
        _script("https://unpkg.com/map@4.7.1/dist/map.js", "b.py a.py"),
        _script("https://unpkg.com/@scope/cells@4.1.0/cells.js"),
    ]
    status, out, asked = check(rows, {("map", "4.7.1"): {"vulns": [FLAW]}})
    assert status == 1
    assert out == (
        "map 4.7.1, loaded by a.py b.py: https://osv.dev/GHSA-1 (Runs code). Fixed in: 6.4.1, 5.24.1\n"
    )
    assert asked == [("map", "4.7.1"), ("@scope/cells", "4.1.0")]


def test_a_flaw_without_a_fix_or_a_summary_still_fails(check):
    flaw = {"id": "GHSA-2", "affected": [{}, {"ranges": [{"events": [{"introduced": "0"}]}]}]}
    status, out, _ = check(
        [_script("https://unpkg.com/map@5.0.0-rc1/map.js")], {("map", "5.0.0-rc1"): {"vulns": [flaw]}}
    )
    assert status == 1
    assert (
        out
        == "map 5.0.0-rc1, loaded by page.py: https://osv.dev/GHSA-2 (no summary). Fixed in: no version yet\n"
    )


def test_libraries_without_a_flaw_pass_and_the_other_inputs_are_not_asked_for(check):
    rows = [
        _script("https://unpkg.com/map@5.24.2/map.js"),
        "file,https://example.org/map.zip,x,,1,MIT,,page.py\n",
    ]
    status, out, asked = check(rows, {})
    assert (status, out) == (0, "No known flaw in the libraries that the pages load\n")
    assert asked == [("map", "5.24.2")]


@pytest.mark.parametrize(
    "address",
    [
        "https://unpkg.com/map@5/map.js",
        "https://unpkg.com/map/map.js",
        "https://example.org/map@5.24.2/map.js",
    ],
)
def test_an_address_that_names_no_exact_version_is_refused(check, address):
    with pytest.raises(ValueError, match="not https://unpkg") as refused:
        check([_script(address)], {})
    assert str(refused.value).startswith(address)


def test_osv_is_asked_again_when_it_fails_for_a_moment(check):
    status, _, asked = check(
        [_script("https://unpkg.com/map@4.7.1/map.js")],
        {("map", "4.7.1"): [TimeoutError("slow"), {"vulns": [FLAW]}]},
    )
    assert status == 1
    assert asked == [("map", "4.7.1")] * 2
