import numpy as np
import pytest

from engine.space import Space, unit

GROUPS, EACH = 6, 30


@pytest.fixture
def space() -> Space:
    """A small catalogue with known answers: six tight, unrelated looks of thirty pieces each. Piece i has look i // 30."""
    rng = np.random.default_rng(7)
    centres = np.eye(GROUPS, 12, dtype=np.float32)
    labels = np.repeat(np.arange(GROUPS), EACH)
    x = unit(centres[labels] + 0.08 * rng.standard_normal((len(labels), 12))).astype(np.float32)
    return Space("toy", x, labels, centres)
