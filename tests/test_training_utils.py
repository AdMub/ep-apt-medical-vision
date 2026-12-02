import numpy as np
from ep_apt.training.fixed_vit import safe_metrics


def test_safe_metrics_single_class():
    result = safe_metrics(np.array([0,0]), np.array([0.1,0.2]))
    assert result["auroc"] is None
    assert result["auprc"] is None


def test_safe_metrics_perfect():
    result = safe_metrics(np.array([0,1,0,1]), np.array([0.1,0.9,0.2,0.8]))
    assert result["auroc"] == 1.0
    assert result["auprc"] == 1.0
