"""``publish-comparison``: every pool in one pull request."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from pampa_common.log import say

from pampa_assessment import settings
from pampa_assessment.cli.options import PullRequest
from pampa_assessment.cli.runs import experiment_folders

app = typer.Typer()


@app.command("publish-comparison", help="Upload several pools and the card's drawing, one pull request")
def _publish_comparison(
    roots: Annotated[list[Path], typer.Option("--root", help="A run root (repeat for each)")],
    pr: PullRequest = None,
) -> None:
    from pampa_common.hub import Hub

    from pampa_assessment.cli.hub_io import commit_to_hub
    from pampa_assessment.publish.pools import drawing_operation, legacy_deletions, operations
    from pampa_assessment.publish.record import RunRecord

    # The root card's text is written by hand on the Hub: it is never sent from here.
    uploads = [
        op
        for root in roots
        for op in operations(root / "final", experiment_folders(root), prefix=RunRecord.read(root).prefix)
    ]
    existing = Hub().list_repo_files(settings.RESULTS_DATASET, revision=pr)
    url = commit_to_hub(
        [*uploads, drawing_operation(), *legacy_deletions(existing)],
        "Publish every pool",
        pr=pr,
    )
    say(url)
