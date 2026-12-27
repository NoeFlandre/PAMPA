import json
import tomllib
from pathlib import Path

import pytest
from pampa_common import harrier

from pampa_photos import layout
from pampa_photos.caption import worker
from pampa_photos.g5k import models

PACKAGE = Path(__file__).parents[1]


def test_each_captioner_publishes_its_captions_to_its_model_folder():
    assert models.PROFILES["gemma"].folder == f"captions/{layout.GEMMA}"
    assert models.PROFILES["lfm"].folder == f"captions/{layout.LFM}"


def test_each_worker_downloads_the_model_that_its_rows_record():
    sources = {name: "@".join(source) for name, source in worker.MODEL_SOURCES.items()}
    sources["lfm-embed"] = f"{harrier.MODEL}@{harrier.REVISION}"
    assert {name: profile.source for name, profile in models.PROFILES.items()} == sources


@pytest.mark.parametrize("name", models.PROFILES)
def test_ci_builds_the_image_of_each_profile_from_its_dependency_group(name):
    profile = models.PROFILES[name]
    assert profile.name == name
    root = next(path for path in PACKAGE.parents if (path / ".github").is_dir())  # also from mutants/
    images = json.loads((root / ".github/images.json").read_text())
    built = {image["prefix"]: image["build-args"] for image in images if image["package"] == "photos"}
    group = f"--group {profile.image}"
    assert built[f"{profile.image}-"] == f"FLAVOUR={profile.image}\nEXTRAS=--extra figures {group}"
    assert profile.image in tomllib.loads((PACKAGE / "pyproject.toml").read_text())["dependency-groups"]
