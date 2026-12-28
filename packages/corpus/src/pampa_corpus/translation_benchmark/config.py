"""The benchmarked models and the corpus languages, with every setting of the runs.

``assets/models.csv``: one row per model. ``model`` names its folder in the results. ``hub_id`` and
``revision`` pin the checkpoint. ``label`` is its name in figures. ``parameters`` is every parameter the
checkpoint stores, as the Hub counts them (``safetensors.total``). NLLB-200 3.3B stores none, so its 3.3B is
the model card's. ``prompt`` names its template in ``prompts``. ``thinking``, ``trust_remote_code``,
``max_num_seqs`` and ``gpu_memory_utilization`` are its vLLM settings, ``memory_gb`` the GPU memory it needs.

``assets/languages.csv``: one row per corpus language. Each test set column holds the language's code in
that test set, empty when the test set does not have it. ``prompt_code`` is the code a prompt names
(TranslateGemma's template), ``neural`` whether COMET-22 and MetricX-24 know the language (their XLM-R and
mT5 training languages): the others get no neural score.
"""

from dataclasses import dataclass
from importlib.resources import files

import polars as pl
from pampa_common.failures import CannotRunError

ASSETS = files("pampa_corpus").joinpath("translation_benchmark/assets")
NLLB = "nllb-200-3.3b"
TESTSETS = ("flores_plus_devtest", "ntrex_128", "tatoeba_xen", "wmt22_xen", "wmt23_xen")


@dataclass(frozen=True)
class Model:
    """One benchmarked model and its run settings."""

    model: str
    hub_id: str
    revision: str
    label: str
    parameters: int
    prompt: str
    thinking: str
    trust_remote_code: bool
    max_num_seqs: int | None
    gpu_memory_utilization: float | None
    memory_gb: int

    @property
    def dtype(self) -> str:
        """NLLB runs in float16, as the corpus's translation does, every other model in bfloat16."""
        return "float16" if self.model == NLLB else "bfloat16"


def read_models() -> pl.DataFrame:
    """Every model, one row each."""
    return pl.read_csv(ASSETS.joinpath("models.csv").read_bytes())


def model(name: str) -> Model:
    """The settings of the model ``name``."""
    rows = read_models().filter(pl.col("model") == name).to_dicts()
    if not rows:
        names = ", ".join(read_models()["model"])
        raise CannotRunError(f"No model {name!r} in the benchmark.", f"Pick one of: {names}.")
    return Model(**rows[0])


def read_languages() -> pl.DataFrame:
    """Every corpus language: its code per test set, its prompt code and whether it gets neural scores."""
    return pl.read_csv(ASSETS.joinpath("languages.csv").read_bytes(), schema_overrides={"neural": pl.Boolean})
