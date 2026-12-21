from pathlib import Path

from pampa_photos import layout
from pampa_photos.g5k import models

PACKAGE = Path(__file__).parents[1]


def test_each_captioner_publishes_its_captions_to_its_model_folder():
    assert models.PROFILES["gemma"].folder == f"captions/{layout.GEMMA}"
    assert models.PROFILES["lfm"].folder == f"captions/{layout.LFM}"


def test_each_profile_names_its_worker_and_ships_its_environment():
    for name, profile in models.PROFILES.items():
        assert profile.name == name
        assert profile.model == f"{profile.venv}/model"
        assert (PACKAGE / profile.project / "pyproject.toml").is_file()
        assert profile.model_file in profile.env_files
        assert all((PACKAGE / path).is_file() for path in profile.env_files)
