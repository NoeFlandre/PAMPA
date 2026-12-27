from pampa_assessment import settings
from pampa_assessment.answer import engine


def test_settings_pin_the_model_dataset_and_run_size() -> None:
    assert settings.MODEL_ID.count("/") == 1
    assert len(settings.MODEL_REVISION) == 40
    assert len(settings.SOURCE_DATASET_REVISION) == 40
    assert settings.LIMIT % settings.ITEM_SIZE == 0


def test_max_num_seqs_grows_with_gpu_memory() -> None:
    assert engine.max_num_seqs(97_000) == 1024
    assert engine.max_num_seqs(46_000) == 512
    assert engine.max_num_seqs(24_000) == 256
