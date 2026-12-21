"""The captioners the Grid'5000 workers can run, and where each keeps its files on a site and on the Hub.

Run:  python -m pampa_photos.g5k.models NAME
      (prints the venv, model, project and model file of a captioner)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from pampa_photos import layout

CAPTIONERS = ("gemma", "lfm")  # the captioners `caption --model` runs
PROMPT_VERSION = "caption-v2"  # the prompt of the dataset, chosen from a pilot against caption-v1
PROMPT_VERSIONS = ("caption-v1", "caption-v2")
MAX_NEW_TOKENS = 1024  # the token budget of a caption's first try


@dataclass(frozen=True)
class Profile:
    """One captioner: its name, the Hub folder of its captions, and its files on a site."""

    name: str
    folder: str  # the Hub folder of its captions, one per model
    venv: str  # the site folder holding venv.tar.zst, the caption virtualenv
    model: str  # the site folder holding the model files
    prepare: str  # the script that prepares the environment of a site
    project: str  # the uv project of the virtualenv
    model_file: str  # the file naming the model and its revision
    env_files: tuple[str, ...]  # the files the environment is built from: its fingerprint
    items: str = "data"  # the Hub folder the work items come from: photo shards, or caption shards
    command: str = "caption"  # the pampa-photos command a worker runs
    arg: str = ""  # the --model value of that command (the name, when empty)


PREPARE = "pampa/scripts/g5k/prepare.sh"
EMBED_ENV = (
    "scripts/g5k/lfm-env/pyproject.toml",
    "scripts/g5k/lfm-env/uv.lock",
    "scripts/g5k/prepare.sh",
    "src/pampa_photos/harrier.txt",
)
PROFILES = {
    "gemma": Profile(
        name="gemma",
        folder=f"captions/{layout.GEMMA}",
        venv="pampa-env",
        model="pampa-env/model",
        prepare=PREPARE,
        project="scripts/g5k/caption-env",
        model_file="src/pampa_photos/model.txt",
        env_files=(
            "scripts/g5k/caption-env/pyproject.toml",
            "scripts/g5k/caption-env/uv.lock",
            "scripts/g5k/prepare.sh",
            "src/pampa_photos/model.txt",
        ),
    ),
    "lfm": Profile(
        name="lfm",
        folder=f"captions/{layout.LFM}",
        venv="pampa-lfm-env",
        model="pampa-lfm-env/model",
        prepare=PREPARE,
        project="scripts/g5k/lfm-env",
        model_file="src/pampa_photos/lfm.txt",
        env_files=(
            "scripts/g5k/lfm-env/pyproject.toml",
            "scripts/g5k/lfm-env/uv.lock",
            "scripts/g5k/prepare.sh",
            "src/pampa_photos/lfm.txt",
        ),
    ),
    "lfm-embed": Profile(
        name="lfm-embed",
        folder=f"caption_embeddings/{layout.LFM}",
        venv="pampa-embed-env",
        model="pampa-embed-env/model",
        prepare=PREPARE,
        project="scripts/g5k/lfm-env",
        model_file="src/pampa_photos/harrier.txt",
        env_files=EMBED_ENV,
        items=f"captions/{layout.LFM}",
        command="caption-embed-queue",
        arg=layout.LFM,
    ),
}


if __name__ == "__main__":  # pragma: no cover
    profile = PROFILES[sys.argv[1]]
    print(
        profile.venv,
        profile.model,
        profile.project,
        profile.model_file,
        profile.command,
        profile.arg or profile.name,
    )
