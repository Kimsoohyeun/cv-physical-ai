import numpy as np

from cv_physical_ai import __version__
from cv_physical_ai.utils.seed import set_seed


def test_version():
    assert __version__


def test_set_seed_is_deterministic():
    set_seed(0)
    a = np.random.rand(3)
    set_seed(0)
    b = np.random.rand(3)
    assert np.allclose(a, b)
