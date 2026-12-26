"""label_corpus_worldcover.sh: the land cover of the Corpus' polygons, file by file."""

from __future__ import annotations

import signal

import polars as pl
from corpus import SHAPES, publish_shapes
from lines import cpu


def test_a_killed_job_leaves_only_its_missing_files_to_the_next(deployed):
    tile = deployed.cluster.serve("ESA_WorldCover_10m_2021_v200_N45E003_Map.tif")
    revision = publish_shapes(deployed.hub, tile)
    line = cpu("label_corpus_worldcover.sh", f"PARTS='{' '.join(SHAPES)}' REVISION={revision}")
    killed = deployed.cluster.run(deployed.cluster.submit(line, site="rennes"), kill_at='echo "copied $name"')
    assert killed.status == -signal.SIGKILL
    again = deployed.cluster.run(deployed.cluster.submit(line, site="rennes"))
    assert again.status == 0, again.output()
    first, second = (path.rpartition("/")[2] for path in SHAPES)
    assert f"{first} done already" in again.output()
    assert f"copied {second}" in again.output()
    out = deployed.cluster.home() / "gr-wc-corpus" / revision
    classes = [pl.read_parquet(out / name)["max_worldcover_share_code"].item() for name in (first, second)]
    assert classes == [10, 80]
