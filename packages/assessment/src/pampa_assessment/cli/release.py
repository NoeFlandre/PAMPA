"""``publish-comparison``: every pool and the root card in one pull request."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from huggingface_hub import (
    HfApi,
)
from pampa_common.log import say

from pampa_assessment import settings
from pampa_assessment.cli.hub_io import commit_to_hub
from pampa_assessment.cli.options import PullRequest
from pampa_assessment.cli.runs import experiment_folders, variant_of
from pampa_assessment.comparison import render_comparison
from pampa_assessment.publish import (
    comparison_operations,
    legacy_deletions,
    operations,
)

app = typer.Typer()


@app.command("publish-comparison", help="Upload both pools and the comparison, one pull request")
def _publish_comparison(
    roots: Annotated[
        list[Path], typer.Option("--root", help="A run root (repeat for each, the first one leads)")
    ],
    pr: PullRequest = None,
) -> None:  # pragma: no cover
    # The root card lists the pools in the order given; the first one leads.
    variants = [variant_of(root) for root in roots]
    uploads = [
        op
        for root, variant in zip(roots, variants, strict=True)
        for op in operations(root / "final", experiment_folders(root), prefix=variant.prefix)
    ]
    readme = render_comparison(variants)
    existing = HfApi().list_repo_files(settings.RESULTS_DATASET, repo_type="dataset", revision=pr)
    url = commit_to_hub(
        [*uploads, *comparison_operations(readme), *legacy_deletions(existing)],
        "Publish every pool and the root card",
        pr=pr,
    )
    say(url)
