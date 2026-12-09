import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _seed():
    # reproducible random test data
    np.random.seed(0)
