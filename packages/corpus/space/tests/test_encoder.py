import numpy as np

from explorer_base.encoder import SLOWER, with_fallback


def test_the_gpu_encoder_runs_when_it_can():
    encode = with_fallback(lambda q: np.ones(2), lambda: 1 / 0)
    assert encode("x").tolist() == [1, 1]


def test_without_a_gpu_the_cpu_encoder_is_loaded_once_and_the_visitor_warned():
    loads, warnings = [], []

    def gpu(query):
        raise RuntimeError("ZeroGPU quota exceeded")

    def load():
        loads.append(1)
        return lambda q: np.zeros(2)

    encode = with_fallback(gpu, load, warnings.append)
    assert encode("a").tolist() == [0, 0]
    assert encode("b").tolist() == [0, 0]
    assert loads == [1]
    assert warnings == [SLOWER, SLOWER]
