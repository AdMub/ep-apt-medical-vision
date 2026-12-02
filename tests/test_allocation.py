import numpy as np
import pytest

from ep_apt.allocation.quadtree import allocate, coverage_count


def test_budget_area_nonoverlap():
    scores = np.random.default_rng(17).random((64, 64))
    for budget in (1, 4, 8, 16, 64, 1000):
        leaves = allocate(scores, max_tokens=budget, min_side=8)
        assert len(leaves) <= budget
        assert np.all(coverage_count(leaves, 64) == 1)


def test_high_utility_gets_fine_patches():
    scores = np.zeros((64,64), dtype=float)
    scores[:16, :16] = 5.0
    leaves = allocate(scores, max_tokens=16, min_side=8)
    assert any(r.x0 < 16 and r.y0 < 16 and r.area == 8 * 8 for r in leaves)
    assert any(r.x0 >= 32 and r.y0 >= 32 and r.area > 8 * 8 for r in leaves)


def test_invalid_inputs_fail():
    with pytest.raises(ValueError):
        allocate(np.zeros((32, 16)), max_tokens=10)
    with pytest.raises(ValueError):
        allocate(np.zeros((30, 30)), max_tokens=10)
    with pytest.raises(ValueError):
        allocate(np.zeros((32, 32)), max_tokens=0)
    data = np.zeros((32,32))
    data[0,0] = np.nan
    with pytest.raises(ValueError):
        allocate(data, max_tokens=10)
