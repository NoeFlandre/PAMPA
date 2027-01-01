"""Embed the texts of PAMPA issue 745 on a Mac, as one more worker of the queue that the Grid'5000 jobs use.

plan    the missing texts, in parts of 50,000, into the private bucket (once)
check   2,000 published texts embedded here and compared with their published vectors
work    part after part: download, embed, upload, delete. Stop it at any time and start it again: it goes on.

`plan` and `work` move at most 30 GB in all (see meter.py), or what the file `limit` says, and then waits.
"""

import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download
from pampa_common import harrier, parquet
from pampa_common.digest import sha256_text
from pampa_common.hub import token
from pampa_common.marks import vector_marks

from meter import Meter

from pampa_corpus import embedding, hub, workqueue
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO

RELEASE = "v5.4"
NEW = {"embeddings": 6_821_761, "embeddings_en": 4_979_137}
OLD = {"embeddings": 28_544_171, "embeddings_en": 22_432_864}
COLUMNS = ["text", "text_en", "translation", "label_lfm25", "label_gemma4"]
HERE = Path(__file__).resolve().parent
SCRATCH, STOP = HERE / "scratch", HERE / "STOP"
FREE_GB = 20
PARTS = HERE / "parts"  # the queued parts that this Mac still has: they are not downloaded
LIMIT_GB, PART_BYTES = 30, 90e6  # data in all, and the most that one part moves


def say(text):
    print(time.strftime("%d/%m %H:%M:%S"), text, flush=True)


def fetch(name):
    return Path(hf_hub_download(REPO, name, repo_type="dataset", revision=RELEASE, local_dir=SCRATCH / "release"))


def fetch_columns(name):
    """Only the columns that `split` reads, a sixth less to download than the whole file."""
    for attempt in range(5):
        try:
            with HfFileSystem(token=token()).open(f"datasets/{REPO}@{RELEASE}/{name}", cache_type="none") as file:
                table = pq.ParquetFile(file, pre_buffer=True).read(columns=COLUMNS)
            break
        except Exception as error:
            if attempt == 4:
                raise
            say(f"error, trying again in a minute: {error!r}"[:500])
            time.sleep(60)
    path = SCRATCH / "columns.parquet"
    pq.write_table(table, path)
    return path


def split(path):
    """Of one data file: the hashes of the texts that have a vector, and the texts only Gemma calls relevant."""
    rows = pl.read_parquet(path, columns=COLUMNS)
    lfm, gemma = pl.col("label_lfm25"), pl.col("label_gemma4") == "yes"
    had = (lfm == "yes") | ((lfm == "failed") & gemma)
    english = pl.when(pl.col("translation") == "nllb").then("text_en")
    rows = rows.select(had=had, only=gemma & ~had, embeddings="text", embeddings_en=english)
    old = {f: rows.filter("had").select(pl.col(f).drop_nulls().unique().hash(7)).to_series() for f in NEW}
    return old, {f: rows.filter("only").select(text=pl.col(f).drop_nulls().unique(maintain_order=True)) for f in NEW}


def missing(names, get, drop):
    """Per folder, the distinct texts without a vector, and how many texts have one."""
    old, new = {f: [] for f in NEW}, {f: [] for f in NEW}
    for i, name in enumerate(names):
        kept = SCRATCH / "read" / f"{i:03d}.pickle"  # a plan that was cut goes on, without a second download
        if not kept.exists():
            path = get(name)
            whole = pickle.dumps(split(path))
            drop(path)
            kept.parent.mkdir(exist_ok=True)
            kept.with_suffix(".new").write_bytes(whole)
            kept.with_suffix(".new").replace(kept)
        had, only = pickle.loads(kept.read_bytes())
        for f in NEW:
            old[f].append(had[f])
            new[f].append(only[f])
        if i % 25 == 0:
            say(f"plan: {i + 1} of {len(names)} data files read")
    found = {}
    for f in NEW:
        hashes = pl.concat(old.pop(f)).unique().alias("h").to_frame()
        texts = pl.concat(new.pop(f)).unique("text", maintain_order=True).with_columns(h=pl.col("text").hash(7))
        texts = texts.join(hashes, on="h", how="anti", maintain_order="left").select("text")
        if (texts.height, hashes.height) != (NEW[f], OLD[f]):
            raise SystemExit(f"{f}: {texts.height:,} new and {hashes.height:,} old texts, not the expected numbers")
        found[f] = texts
    return found


def queue(bucket, texts, files):
    """The parts of each folder in the bucket, as `embed-plan` writes them, the mark `plan/<folder>.json` last."""
    for f, rows in texts.items():
        if bucket.files(f"plan/{f}.json"):
            continue
        keys = pl.Series("key", [sha256_text(t) for t in rows["text"]])
        pairs = embedding._work_shards(rows.select(keys, "text"), f, SCRATCH / "work")
        for local, path in pairs:
            here = PARTS / path.removeprefix("work/")
            here.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, here)
        for start in range(0, len(pairs), 20):
            bucket.put(pairs[start : start + 20])
            say(f"plan: {f}, {min(start + 20, len(pairs))} of {len(pairs)} parts queued")
        none = SCRATCH / "orphans.parquet"
        parquet.save(none, pl.DataFrame(schema={"file": pl.String, "key": pl.String}))
        bucket.put([(none, f"orphans/{f}.parquet")])
        mine = [name for name in files if name.startswith(f"{f}/")]
        summary = {"needed": OLD[f] + NEW[f], "new": NEW[f], "orphans": 0, "files": mine}
        bucket.put([(json.dumps(summary, indent=2).encode(), f"plan/{f}.json")])
        shutil.rmtree(SCRATCH / "work")


def plan(bucket):
    SCRATCH.mkdir(exist_ok=True)
    bucket.create()
    if all(bucket.files(f"plan/{f}.json") for f in NEW):
        return say("plan: already done")
    files = sorted(hub.list_files(REPO, hub.revision_of(REPO, RELEASE)))
    data = [name for name in files if name.startswith("data/") and name.endswith(".parquet")]
    queue(bucket, missing(data, fetch_columns, Path.unlink), files)
    shutil.rmtree(SCRATCH / "read")
    say("plan: done")


def as_bfloat16(vectors):
    """Each number to the nearest bfloat16, the precision of every published vector (and a fifth less to upload)."""
    bits = vectors.astype(np.float32).view(np.uint32)
    kept, rest = bits >> 16, bits & 0xFFFF
    kept = kept + ((rest > 0x8000) | ((rest == 0x8000) & (kept & 1 == 1)))
    return (kept.astype(np.uint32) << 16).view(np.float32)


def encoder():
    import torch
    from sentence_transformers import SentenceTransformer

    def load(device, dtype):
        model = SentenceTransformer(
            harrier.MODEL, revision=harrier.REVISION, device=device, model_kwargs={"dtype": dtype}
        )
        model.max_seq_length = harrier.MAX_TOKENS
        return model

    fast = load("mps", torch.float16)

    def run(model, texts):
        return model.encode(
            texts, prompt=harrier.PROMPT, batch_size=32, normalize_embeddings=True, convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    def encode(texts):
        vectors = run(fast, texts)
        torch.mps.empty_cache()
        bad = np.flatnonzero(~(np.abs(np.linalg.norm(vectors, axis=1) - 1) < 0.01))  # a NaN is bad too
        if len(bad):
            say(f"{len(bad)} texts done again in float32")
            vectors[bad] = run(load("cpu", torch.float32), [texts[i] for i in bad])
        if not (np.abs(np.linalg.norm(vectors, axis=1) - 1) < 0.01).all():
            raise ValueError("a vector is not of length 1")
        return as_bfloat16(vectors)

    return encode


def check(encode):
    """Published texts of several languages, embedded here: exits with status 1 when their vectors differ."""
    vectors = pl.read_parquet(fetch("embeddings/train-00005-of-00198.parquet"))
    names = sorted(hub.list_files(REPO, hub.revision_of(REPO, RELEASE)))
    texts, found = [], 0
    for name in [n for n in names if n.startswith("data/") and "/train-00000-" in n][::6]:
        path = fetch(name)
        rows = pl.read_parquet(path, columns=["text", "label_lfm25"]).filter(label_lfm25="yes").select("text").unique()
        path.unlink()
        rows = rows.with_columns(text_sha256=pl.Series([sha256_text(t) for t in rows["text"]], dtype=pl.String))
        kept = rows.join(vectors, on="text_sha256").head(200)
        texts.append(kept.select("text", "vector"))
        found += kept.height
        if found >= 2000:
            break
    known = pl.concat(texts)
    began = time.time()
    made = encode(known["text"].to_list())
    say(f"check: {known.height} texts in {time.time() - began:.0f} s")
    marks = vector_marks(known["vector"].to_numpy(), made.astype(np.float16))
    for mark in marks:
        say(f"check: {mark.line}")
    shutil.rmtree(SCRATCH / "release", ignore_errors=True)
    if known.height < 1000 or not all(mark.passes for mark in marks):
        raise SystemExit("check: FAIL")
    say("check: PASS")


class SparingBucket(Bucket):
    """The bucket, with less data to move: parts read from this Mac when it has them, vectors packed better."""

    def get(self, files):
        far = []
        for path, local in files:
            here = PARTS / path.removeprefix("work/")
            if here.exists():
                shutil.copyfile(here, local)
                parquet.reads([local])
            else:
                far.append((path, local))
        if far:
            super().get(far)

    def put(self, files):
        for local, path in files:
            if path.startswith("results/"):
                table = pq.read_table(local)
                split_bytes = ["vector.list.element"]
                pq.write_table(table, local, compression="zstd", use_dictionary=False, use_byte_stream_split=split_bytes)
        super().put(files)


def waits(meter):
    """Why the next part must wait, or nothing."""
    if shutil.disk_usage(HERE).free < FREE_GB * 1e9:
        return f"less than {FREE_GB} GB free on the disk"
    if meter.left() < PART_BYTES:
        return f"{meter.used / 1e9:.2f} GB moved, the next part could pass the limit of {meter.limit() / 1e9:.0f} GB"
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=False).stdout
    return "on battery" if "Battery Power" in power else ""


def work(bucket, encode, meter):
    SCRATCH.mkdir(exist_ok=True)
    worker = workqueue.Worker(bucket, lambda rows: embedding.embed_shard(encode, rows), SCRATCH, 0, 0)
    last = ""
    while not STOP.exists():
        why = waits(meter)
        if why:
            if why != last:
                say(f"paused: {why}")
            last = why
            time.sleep(60)
            continue
        last = ""
        try:
            worker.sweep()
            shard = worker.next_shard()
            if shard is None:
                left = len(bucket.files("work/"))
                say(f"done: {left} parts left in the queue")
                if not left:
                    return
                time.sleep(600)  # a part claimed by a run that was cut is free again after 75 minutes
                continue
            began, before = time.time(), meter.used
            worker.process(shard, began)
            (PARTS / f"{shard}.parquet").unlink(missing_ok=True)
            done, left = len(bucket.files("results/")), len(bucket.files("work/"))
            seconds, moved = time.time() - began, meter.used - before
            forecast = (meter.used + left * moved) / 1e9
            say(
                f"{done} parts done, {left} left, {moved / 1e6:.0f} MB for this one, {meter.used / 1e9:.2f} GB in all, "
                f"{forecast:.1f} GB at the end, {left * seconds / 3600:.1f} h left"
            )
        except Exception as error:  # the network or the Hub: the part stays in the queue
            say(f"error, trying again in a minute: {error!r}"[:500])
            time.sleep(60)
    say("stopped by the STOP file")


if __name__ == "__main__":
    meter = Meter(HERE, LIMIT_GB)
    meter.start()
    queue_ = SparingBucket(embedding.BUCKET)
    for step in sys.argv[1:]:
        if step == "plan":
            plan(queue_)
            say(f"{meter.used / 1e9:.2f} GB moved in all")
        elif step == "check":
            SCRATCH.mkdir(exist_ok=True)
            check(encoder())
        elif step == "work":
            work(queue_, encoder(), meter)
