# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "unbabel-comet==2.2.7",
#     "pyarrow>=16,<18",
#     "sentencepiece",
#     "setuptools<80",
# ]
# ///
"""COMET-22 and MetricX-24 for the translation benchmark's rows (GPU job, on Grid'5000).

    uv run --locked --script scripts/translation_metrics.py IN OUT

Writes each Parquet file under the folder IN to the same place under OUT, with ``comet22`` and ``metricx24``
added to every row whose ``neural_covered`` is true (null elsewhere), from
its ``source``, ``hypothesis`` and ``reference``. A script with its own locked environment
(``translation_metrics.py.lock``), not part of ``pampa-corpus``: COMET pins numpy below 2, transformers
below 5 and huggingface-hub below 1, which the package cannot share.

* COMET-22: ``Unbabel/wmt22-comet-da``, reference-based, batches of 64. It reads the configuration and the
  tokenizer of ``FacebookAI/xlm-roberta-large``.
* MetricX-24: ``google/metricx-24-hybrid-xl-v2p6`` with the ``google/mt5-xl`` tokenizer, reference-based.
  The input is built as upstream's ``predict.py`` builds it (``source: ... candidate: ... reference: ...``,
  at most 1,536 tokens, its last token dropped), and scored by ``MT5ForRegression`` below, upstream's model
  class (github.com/google-research/metricx, ``metricx24/models.py``, Apache-2.0) cut to inference. Rows are
  batched by length, 32 at a time. A batch that runs out of memory is split, which leaves its scores unchanged
  since padding is masked.
"""

import copy
import sys
from functools import cache
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import transformers
from comet.models import RegressionMetric
from huggingface_hub import snapshot_download  # noqa: TID251 (its own environment, without pampa_corpus)
from torch import nn
from transformers.models.mt5 import modeling_mt5

# Each model at the commit that scored the published rows on 18 and 19 December 2026: none has changed since.
COMET, COMET_REVISION = "Unbabel/wmt22-comet-da", "2760a223ac957f30acfb18c8aa649b01cf1d75f2"
XLMR, XLMR_REVISION = "FacebookAI/xlm-roberta-large", "c23d21b0620b635a76227c604d44e43a9f0ee389"
XLMR_FILES = ["config.json", "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json"]
METRICX, METRICX_REVISION = "google/metricx-24-hybrid-xl-v2p6", "f6e7f99a655582f28cb998dd3e6ca86b4217430d"
MT5, MT5_REVISION = "google/mt5-xl", "63fc6450d80515b48e026b69ef2fbbd426433e84"
COMET_BATCH, METRICX_BATCH, METRICX_LENGTH = 64, 32, 1536
SCORE_TOKEN = 250089  # <extra_id_10>, whose logit is the score


class MT5ForRegression(modeling_mt5.MT5PreTrainedModel):
    """MetricX-24's model: mT5 whose first decoder step's logit for ``SCORE_TOKEN`` is the score, 0 to 25."""

    def __init__(self, config: modeling_mt5.MT5Config) -> None:
        super().__init__(config)
        self.model_dim = config.d_model
        self.shared = nn.Embedding(config.vocab_size, config.d_model)
        encoder = copy.deepcopy(config)
        encoder.is_decoder, encoder.use_cache, encoder.is_encoder_decoder = False, False, False
        self.encoder = modeling_mt5.MT5Stack(encoder, self.shared)
        decoder = copy.deepcopy(config)
        decoder.is_decoder, decoder.is_encoder_decoder = True, False
        decoder.num_layers = config.num_decoder_layers
        self.decoder = modeling_mt5.MT5Stack(decoder, self.shared)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.post_init()

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """One score per row."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)[0]
        start = torch.zeros((input_ids.size(0), 1), dtype=torch.long, device=input_ids.device)
        output = self.decoder(
            input_ids=start, encoder_hidden_states=hidden, encoder_attention_mask=attention_mask,
            use_cache=False, return_dict=True,
        )[0]  # fmt: skip
        if self.config.tie_word_embeddings:
            output = output * (self.model_dim**-0.5)
        return torch.clamp(self.lm_head(output)[:, 0, SCORE_TOKEN], 0, 25)


@cache
def _comet() -> Any:  # noqa: ANN401 (COMET's model class)
    # As ``comet.load_from_checkpoint`` does, but with XLM-R's configuration and tokenizer at a fixed commit.
    folder = Path(snapshot_download(COMET, revision=COMET_REVISION))
    return RegressionMetric.load_from_checkpoint(
        folder / "checkpoints" / "model.ckpt",
        load_pretrained_weights=False,
        map_location=torch.device("cpu"),
        strict=False,
        local_files_only=True,
        pretrained_model=snapshot_download(XLMR, revision=XLMR_REVISION, allow_patterns=XLMR_FILES),
    )


@cache
def _metricx() -> tuple[Any, MT5ForRegression]:
    tokenizer = transformers.AutoTokenizer.from_pretrained(MT5, revision=MT5_REVISION, use_fast=False)
    model = MT5ForRegression.from_pretrained(METRICX, revision=METRICX_REVISION, torch_dtype="auto")
    return tokenizer, model.to("cuda").eval()


def comet(rows: list[dict[str, str]]) -> list[float]:
    """COMET-22 of each row."""
    model = _comet()
    data = [{"src": r["source"], "mt": r["hypothesis"], "ref": r["reference"]} for r in rows]
    return [float(s) for s in model.predict(data, batch_size=COMET_BATCH, gpus=1, progress_bar=False).scores]


def _metricx_batch(model: MT5ForRegression, rows: list[list[int]], pad: int) -> list[float]:
    try:
        width = max(map(len, rows))
        ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device="cuda")
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device="cuda")
        return model(ids, mask).float().cpu().tolist()
    except torch.OutOfMemoryError:
        if len(rows) == 1:
            raise
    torch.cuda.empty_cache()
    half = len(rows) // 2
    return _metricx_batch(model, rows[:half], pad) + _metricx_batch(model, rows[half:], pad)


def metricx(rows: list[dict[str, str]]) -> list[float]:
    """MetricX-24 of each row, lower is better."""
    tokenizer, model = _metricx()
    texts = [f"source: {r['source']} candidate: {r['hypothesis']} reference: {r['reference']}" for r in rows]
    ids = [tokenizer(t, max_length=METRICX_LENGTH, truncation=True)["input_ids"][:-1] for t in texts]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    scores = [0.0] * len(ids)
    with torch.no_grad():
        for start in range(0, len(order), METRICX_BATCH):
            chunk = order[start : start + METRICX_BATCH]
            batch = _metricx_batch(model, [ids[i] for i in chunk], tokenizer.pad_token_id)
            for i, score in zip(chunk, batch, strict=True):
                scores[i] = score
    return scores


def score(source: Path, target: Path) -> None:
    """Score the rows of ``source`` into ``target``."""
    table = pq.read_table(source)
    neural = table.column("neural_covered").to_pylist()
    rows = [
        r
        for r, n in zip(table.select(["source", "hypothesis", "reference"]).to_pylist(), neural, strict=True)
        if n
    ]
    # A shard of a language neither metric covers has no row to score, and COMET fails on none.
    scored = (comet(rows), metricx(rows)) if rows else ([], [])
    for name, scores in zip(("comet22", "metricx24"), scored, strict=True):
        values = iter(scores)
        column = pa.array([next(values) if n else None for n in neural], pa.float64())
        table = table.drop_columns([c for c in [name] if c in table.column_names]).append_column(name, column)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target, compression="zstd")


def main(source: Path, target: Path) -> None:
    """Score every file under ``source`` into ``target``, the models loaded once."""
    for path in sorted(source.rglob("*.parquet")):
        score(path, target / path.relative_to(source))
        print(f"scored {path.relative_to(source)}", flush=True)  # noqa: T201 (the job's log)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
