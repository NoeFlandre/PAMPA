"""The look at every site before a run, from a frontend of the fake Grid'5000."""

LOOK = "PYTHONPATH=pampa-repo/packages/common/src python3 -m pampa_common.dispatch.look"


def test_every_site_is_looked_at_without_showing_the_token(grid):
    grid.clone("pampa-repo", "nancy")
    for site in ("nancy", "rennes", "sophia", "grenoble"):
        (grid.cluster.home(site) / ".hf_token").chmod(0o600)
    look = grid.cluster.shell(LOOK)
    assert look.returncode == 0, look.stdout + look.stderr
    assert look.stdout.count("PASS") == 4 * 4
    token = (grid.cluster.home() / ".hf_token").read_text().strip()
    assert token not in look.stdout + look.stderr

    (grid.cluster.home("sophia") / ".hf_token").write_text("expired")
    grid.cluster.fill_home("rennes", 9)
    look = grid.cluster.shell(LOOK)
    assert look.returncode == 1
    failed = [line.partition("FAIL: ")[2] for line in look.stdout.splitlines() if "FAIL" in line]
    assert failed == [
        "rennes: GB free in the home: 16.0000 (at least 19.0)",
        "sophia: token the Hub accepts: 0.0000 (at least 1)",
    ]
