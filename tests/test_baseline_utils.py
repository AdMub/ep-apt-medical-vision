
import pytest

from ep_apt.training.baseline_utils import (
    calculate_positive_weight,
    is_better_score,
)


def test_positive_weight():
    labels = [0] * 90 + [1] * 10

    assert calculate_positive_weight(labels) == 9.0


def test_positive_weight_cap():
    labels = [0] * 90 + [1] * 10

    assert calculate_positive_weight(labels, cap=5) == 5.0


def test_missing_positive_class():
    with pytest.raises(ValueError):
        calculate_positive_weight([0, 0, 0])


def test_invalid_targets():
    with pytest.raises(ValueError):
        calculate_positive_weight([0, 1, 2])


def test_better_score():
    assert is_better_score(0.75, 0.70)
    assert not is_better_score(0.65, 0.70)


def test_missing_development_score():
    assert not is_better_score(None, 0.70)
    assert is_better_score(0.70, None)
