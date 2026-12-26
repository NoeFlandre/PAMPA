"""The private Hugging Face storage bucket holding the translation's working files.

A bucket, not a repository: files are mutable and deleted without history (so their storage is freed at
once), and writes are not git commits, so many jobs can write without hitting the commit rate limit.

    model/                       NLLB converted for CTranslate2 (deleted at the end)
    plan/<unit>.json             counts of a unit's rows per kind
    routes/<unit>.parquet        website rows whose own language differs from their page's (id, detected)
    work/<unit>/<n>.parquet      texts to translate (key, translation_language, text); deleted once translated
    claims/<unit>/<n>.<time>     a job working on a shard, with its start time (seconds since the epoch)
    crashes/<unit>/<n>.<time>    a job that crashed on a shard, with its start time
    results/<unit>/<n>.parquet   translations (key, text_en, translation_flags)
"""

from pampa_common import hub

BUCKET = "NoeFlandre/georeset-translation"


class Bucket(hub.Bucket):
    """The Hub bucket that holds the translation work, its claims and its results."""

    def __init__(self, bucket_id: str = BUCKET) -> None:
        super().__init__(bucket_id)
