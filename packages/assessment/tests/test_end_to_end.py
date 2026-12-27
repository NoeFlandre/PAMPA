"""A whole run on a tiny pool: order, work queue, answers, scores, card, data contracts and a dry-run commit.

Only the model is replaced, by an engine that answers in turn with each class of the legend (and now and
then with nothing usable). Everything else runs as on Grid'5000: the round-robin order over H3 cells, the
items enqueued and claimed by a worker, the results scored at every prefix, the card and maps written, and
the publish commit built and checked against the data contracts.
"""

import itertools
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest
from pampa_common.contracts import ContractError
from pampa_common.dispatch.worksite import WorkSite

from pampa_assessment.answer.pipeline import Generation
from pampa_assessment.answer.worker import Limits, WorkerJob, item_name, work
from pampa_assessment.legend import Legend
from pampa_assessment.prepare.pool import add_cells
from pampa_assessment.prepare.sampling import round_robin
from pampa_assessment.publish.pools import RunInputs, finalize, operations
from support import CONFIG

SENTENCES = 300
ITEM_SIZE = 25
PLACES = [(48.85, 2.35), (45.76, 4.84), (43.3, 5.37), (50.63, 3.06), (47.22, -1.55)]
ANSWERS = ["FINAL: MA211", "FINAL: MA2", "FINAL: URBAN", "FINAL: none", "no final line"]


class CyclingEngine:
    """Answers each prompt with the next of ``ANSWERS``."""

    def __init__(self) -> None:
        self.answers = itertools.cycle(ANSWERS)

    def generate(self, prompts: Sequence[list[dict[str, str]]]) -> list[Generation]:
        return [Generation(next(self.answers), "stop") for _ in prompts]


def _pool() -> pl.DataFrame:
    """A pool of sentences at a few places, each with a gold class of the legend."""
    places = [PLACES[i % len(PLACES)] for i in range(SENTENCES)]
    return add_cells(
        pl.DataFrame(
            {
                "id": [f"s{i:04d}" for i in range(SENTENCES)],
                "text": [f"Salt marsh and dunes, sentence {i}." for i in range(SENTENCES)],
                "region": "france",
                "polygon_id": [f"way/{i}" for i in range(SENTENCES)],
                "lat": [lat for lat, _ in places],
                "lon": [lon for _, lon in places],
                "gold_codes": [[[1101], [1000], [0]][i % 3] for i in range(SENTENCES)],
            },
            schema_overrides={"gold_codes": pl.List(pl.Int64)},
        )
    )


def _run(tmp_path: Path, legend: Legend) -> Path:
    """Order, enqueue and answer every item, then score and write the run's ``final`` folder."""
    order = round_robin(_pool(), seed=7)
    site = WorkSite(tmp_path / "site")
    site.enqueue(item_name(index) for index in range(SENTENCES // ITEM_SIZE))
    job = WorkerJob(order, legend, CyclingEngine(), site, "1", CONFIG, item_size=ITEM_SIZE)
    limits = Limits(deadline=float("inf"), idle_seconds=0, claim_count=3)
    assert len(work(job, limits, lambda: 0.0, lambda _: None, lambda: "t")) == SENTENCES // ITEM_SIZE
    final = tmp_path / "final"
    finalize(site.root / "outbox", final, RunInputs(legend, SENTENCES, landuse="yes"), prefixes=(100, 300))
    return final


def test_a_tiny_run_goes_from_the_pool_to_a_dry_run_commit(tmp_path, legend):
    final = _run(tmp_path, legend)
    predictions = pl.read_parquet(final / "llm" / "predictions.parquet")
    assert predictions["position"].to_list() == list(range(SENTENCES))
    assert predictions["id"].n_unique() == SENTENCES
    metrics = pl.read_parquet(final / "llm" / "metrics.parquet")
    assert set(metrics["prefix"]) == {100, 300}
    assert metrics["micro_f1"].is_between(0, 1).all()
    paths = sorted(op.path_in_repo for op in operations(final, prefix="eunis/sentences/yes/lfm25/"))
    assert "eunis/sentences/yes/lfm25/llm/predictions.parquet" in paths
    assert "eunis/sentences/yes/lfm25/README.md" not in paths  # `folder-cards` writes it
    assert "eunis/sentences/yes/lfm25/assets/worldmap.png" in paths


def test_a_tiny_run_that_breaks_its_contracts_is_never_committed(tmp_path, legend):
    final = _run(tmp_path, legend)
    answers = pl.read_parquet(final / "llm" / "predictions.parquet")
    pl.concat([answers, answers.head(1)]).write_parquet(
        final / "llm" / "predictions.parquet"
    )  # an item delivered twice
    with pytest.raises(ContractError, match=r"predictions.parquet: id: 1 repeated"):
        operations(final, prefix="eunis/sentences/yes/lfm25/")
