"""The captioners the Grid'5000 workers can run: the image and model of each, and its folder on the Hub.

Run:  python -m pampa_photos.g5k.models NAME
      (prints the image flavour, model@revision, command and --model value of a captioner)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from pampa_photos import layout

CAPTIONERS = ("gemma", "lfm")  # the captioners `caption --model` runs
PROMPT_VERSION = "caption-v2"  # the prompt of the dataset, chosen from a pilot against caption-v1
PROMPT_VERSIONS = ("caption-v1", "caption-v2")
MAX_NEW_TOKENS = 1024  # the token budget of a caption's first try


@dataclass(frozen=True)
class Profile:
    """One captioner: its name, the Hub folder of its captions, and what its workers run."""

    name: str
    folder: str  # the Hub folder of its captions, one per model
    image: str  # the flavour of the container image its workers run (Dockerfile)
    model_file: str  # the file of this package naming the model and its revision
    items: str = "data"  # the Hub folder the work items come from: photo shards, or caption shards
    command: str = "caption"  # the pampa-photos command a worker runs
    arg: str = ""  # the --model value of that command (the name, when empty)

    @property
    def source(self) -> str:
        """The model on the Hub, `<owner>/<repo>@<revision>`."""
        return (Path(__file__).parents[1] / self.model_file).read_text(encoding="utf-8").strip()


PROFILES = {
    "gemma": Profile(
        name="gemma",
        folder=f"captions/{layout.GEMMA}",
        image="gemma",
        model_file="caption/model.txt",
    ),
    "lfm": Profile(
        name="lfm",
        folder=f"captions/{layout.LFM}",
        image="lfm",
        model_file="caption/lfm.txt",
    ),
    "lfm-embed": Profile(
        name="lfm-embed",
        folder=f"caption_embeddings/{layout.LFM}",
        image="lfm",
        model_file="caption/harrier.txt",
        items=f"captions/{layout.LFM}",
        command="caption-embed-queue",
        arg=layout.LFM,
    ),
}


if __name__ == "__main__":
    profile = PROFILES[sys.argv[1]]
    print(profile.image, profile.source, profile.command, profile.arg or profile.name)
