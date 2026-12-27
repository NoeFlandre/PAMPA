import numpy as np
import pytest

from pampa_common.vectors import unit_rows


@pytest.mark.parametrize("kind", [np.float32, np.float64])
def test_rows_get_length_one_and_a_row_of_zeros_stays_zeros(kind):
    made = unit_rows(np.array([[3, 4], [0, 0], [0, -2]], dtype=kind))
    np.testing.assert_allclose(made, [[0.6, 0.8], [0, 0], [0, -1]], rtol=1e-6)
    assert made.dtype == kind
