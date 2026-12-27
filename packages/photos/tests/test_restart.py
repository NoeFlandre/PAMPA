"""A real job killed in the middle of each file it writes starts again, and gives the same tables."""

from killed import check_restart

THUMBS = """
import polars as pl
from pampa_photos.publish import explorer
plan = pl.DataFrame({"platform": ["flickr"] * 40, "photo_id": [str(n) for n in range(40)]})
plan = plan.with_columns(shard=pl.format("flickr/shard-{}.parquet", pl.int_range(40)))
thumbs = pl.col("platform", "photo_id"), pl.lit(b"x").alias("thumb")
explorer.shard_thumbs = lambda shard, wanted, revision: wanted.select(thumbs)
for part in range(2):
    explorer.run_thumbs(plan, (part, 2), "abc", folder)
"""


def test_the_thumbnails_are_made_again_after_a_kill(tmp_path):
    assert check_restart(THUMBS, tmp_path) == 2
