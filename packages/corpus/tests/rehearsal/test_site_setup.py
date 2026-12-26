"""site_setup.sh: what a site needs before its first job."""

from __future__ import annotations

from rehearsal.fixtures import IDENTITY, git


def test_a_new_site_gets_the_code_and_later_its_updates(grid, tmp_path):
    origin = tmp_path / "origin"
    git("clone", "-q", str(grid.code), str(origin), at=tmp_path)
    script = origin / "packages" / "corpus" / "scripts" / "g5k" / "site_setup.sh"
    line = f"ssh grenoble 'REPO_URL={origin} bash -s' < {script}"
    for _ in range(2):
        done = grid.cluster.shell(line)
        assert done.returncode == 0, done.stderr
        home = grid.cluster.home("grenoble")
        head = git("rev-parse", "HEAD", at=origin)
        assert git("rev-parse", "HEAD", at=home / "pampa-repo") == head
        assert (home / "pampa-src" / "scripts" / "g5k" / "embed_job.sh").is_file()
        assert (home / "pampa-logs" / "PAMPA-Corpus").is_dir()
        assert done.stdout == f"site ready: node-1, code {head[:7]}\n"
        git(*IDENTITY, "commit", "-q", "--allow-empty", "-m", "An update", at=origin)
