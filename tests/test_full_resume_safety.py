"""Regression tests for full-cohort recovery across devices and early stopping."""

import pytest

from ep_apt.training.full_safety import validate_resume_runtime


def recovery(*, amp=False, stale=0, legacy=False):
    record = {
        "scaler_state": {"scale": 65536.0} if amp else {},
        "epochs_without_improvement": stale,
    }
    if not legacy:
        record["effective_amp"] = amp
    return record


@pytest.mark.parametrize("legacy", [False, True])
def test_cpu_amp_requested_but_disabled_cannot_resume_with_cuda_amp(legacy):
    # CPU GradScaler is disabled, even when --amp was requested by CLI.
    # A later CUDA session must reject this before loading that empty state.
    saved = recovery(amp=False, legacy=legacy)
    with pytest.raises(ValueError, match="AMP/device mismatch"):
        validate_resume_runtime(saved, effective_amp=True, patience=3)


@pytest.mark.parametrize("amp", [False, True])
def test_matching_effective_amp_resumes(amp):
    validate_resume_runtime(recovery(amp=amp), effective_amp=amp, patience=3)


def test_cuda_amp_checkpoint_cannot_resume_in_cpu_float32():
    with pytest.raises(ValueError, match="AMP/device mismatch"):
        validate_resume_runtime(recovery(amp=True), effective_amp=False, patience=3)


def test_completed_early_stopping_cannot_be_resumed():
    with pytest.raises(ValueError, match="already stopped early"):
        validate_resume_runtime(recovery(stale=3), effective_amp=False, patience=3)


def test_early_stopping_below_patience_can_resume():
    validate_resume_runtime(recovery(stale=2), effective_amp=False, patience=3)


def test_disabled_early_stopping_allows_resume():
    validate_resume_runtime(recovery(stale=10), effective_amp=False, patience=0)


def test_invalid_stale_counter_rejected():
    with pytest.raises(ValueError, match="early-stopping counter"):
        validate_resume_runtime(
            {"effective_amp": False, "scaler_state": {}, "epochs_without_improvement": -1},
            effective_amp=False,
            patience=3,
        )


def test_invalid_amp_flag_rejected():
    with pytest.raises(ValueError, match="effective AMP setting"):
        validate_resume_runtime(
            {"effective_amp": "no", "scaler_state": {}, "epochs_without_improvement": 0},
            effective_amp=False,
            patience=3,
        )
