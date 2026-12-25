# SPDX-License-Identifier: Apache-2.0
"""The encoder's default compute and state precision, resolved in the
configuration hook."""

import logging
import pickle
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm.model_executor.models.config")

from vllm_nemotron_asr_streaming.nemotron_asr.configuration_nemotron_asr import (  # noqa: E402
    NemotronASRConfig,
)
from vllm_nemotron_asr_streaming.nemotron_asr.precision import (  # noqa: E402
    FP16_ENCODER_EXPERIMENT,
    FP16_ENCODER_STATE_EXPERIMENT,
    FP32_BRINGUP,
    resolve_precision_policy,
)
from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (  # noqa: E402
    build_nemotron_state_layout,
)
from vllm_nemotron_asr_streaming.streaming_config import (  # noqa: E402
    ENCODER_COMPUTE_DTYPE,
    ENCODER_STATE_DTYPE,
    Nemotron3_5AsrStreamingConfig,
    _resolve_encoder_precision,
)


@pytest.fixture(autouse=True)
def _batch_invariant_mode_off(monkeypatch):
    monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)


def _config(**fields):
    config = NemotronASRConfig()
    for name, value in fields.items():
        setattr(config, name, value)
    return config


# @spec REG-VAL-012
@pytest.mark.parametrize(
    ("compute", "state", "resolved", "policy"),
    [
        (None, None, ("float16", "float16"), FP16_ENCODER_STATE_EXPERIMENT),
        ("float16", None, ("float16", "float16"), FP16_ENCODER_STATE_EXPERIMENT),
        (None, "float16", ("float16", "float16"), FP16_ENCODER_STATE_EXPERIMENT),
        ("float16", "float16", ("float16", "float16"), FP16_ENCODER_STATE_EXPERIMENT),
        (None, "float32", ("float16", "float32"), FP16_ENCODER_EXPERIMENT),
        ("float16", "float32", ("float16", "float32"), FP16_ENCODER_EXPERIMENT),
        ("float32", None, ("float32", "float32"), FP32_BRINGUP),
        ("float32", "float32", ("float32", "float32"), FP32_BRINGUP),
    ],
)
@pytest.mark.parametrize("absent", [True, False])
def test_the_encoder_and_its_state_default_to_fp16_and_can_be_turned_off(
    absent, compute, state, resolved, policy
):
    """An absent key and a null one select the default alike."""
    fields = {ENCODER_COMPUTE_DTYPE: compute, ENCODER_STATE_DTYPE: state}
    if absent:
        fields = {name: value for name, value in fields.items() if value is not None}
    config = _config(**fields)
    for _ in range(2):  # Core may run the hook again on a resolved configuration.
        assert _resolve_encoder_precision(config) == []
        assert (
            getattr(config, ENCODER_COMPUTE_DTYPE),
            getattr(config, ENCODER_STATE_DTYPE),
        ) == resolved
        assert resolve_precision_policy(config) is policy


# @spec REG-VAL-012
def test_batch_invariant_mode_keeps_fp32_unless_fp16_is_given(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    config = _config()
    assert _resolve_encoder_precision(config) == []
    assert resolve_precision_policy(config) is FP32_BRINGUP
    config = _config(**{ENCODER_COMPUTE_DTYPE: "float16"})
    assert _resolve_encoder_precision(config) == []
    assert resolve_precision_policy(config) is FP16_ENCODER_STATE_EXPERIMENT
    (error,) = _resolve_encoder_precision(_config(**{ENCODER_STATE_DTYPE: "float16"}))
    assert f"remove {ENCODER_STATE_DTYPE}" in error


# @spec REG-VAL-012
@pytest.mark.parametrize(
    ("overrides", "batch_invariant", "policy"),
    [
        ({}, "0", FP16_ENCODER_STATE_EXPERIMENT),
        ({ENCODER_COMPUTE_DTYPE: None}, "0", FP16_ENCODER_STATE_EXPERIMENT),
        ({ENCODER_STATE_DTYPE: "float32"}, "0", FP16_ENCODER_EXPERIMENT),
        ({ENCODER_COMPUTE_DTYPE: "float32"}, "0", FP32_BRINGUP),
        ({}, "1", FP32_BRINGUP),
    ],
)
def test_core_configuration_carries_the_resolved_precision(
    make_model_config, card_dir, monkeypatch, overrides, batch_invariant, policy
):
    """Core runs the hook after ``--hf-overrides``, and the configuration it
    sends to the engine and worker processes keeps the resolved values, so
    core lays out the page at the resolved state precision."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", batch_invariant)
    hf_config = make_model_config(card_dir, overrides=overrides).hf_config
    received = pickle.loads(pickle.dumps(hf_config))
    for config in (hf_config, received):
        assert resolve_precision_policy(config) is policy
        dtypes = {
            descriptor.name.split(".")[-2]: descriptor.dtype
            for descriptor in build_nemotron_state_layout(config).descriptors
            if descriptor.name.endswith((".window.channel", ".conv.time"))
        }
        assert dtypes == {
            "window": policy.dtype_for("attention_cache"),
            "conv": policy.dtype_for("conv_state"),
        }


# @spec REG-VAL-012
def test_a_configuration_outside_the_hook_keeps_the_fp32_reference():
    assert resolve_precision_policy(_config()) is FP32_BRINGUP


# @spec REG-VAL-012
def test_the_resolved_precision_is_logged(caplog):
    with caplog.at_level(logging.INFO, "vllm_nemotron_asr_streaming.streaming_config"):
        assert _resolve_encoder_precision(_config()) == []
        assert (
            _resolve_encoder_precision(_config(**{ENCODER_STATE_DTYPE: "float32"}))
            == []
        )
    first, second = (record.getMessage() for record in caplog.records)
    assert "compute float16 (default), stored state float16 (default)." in first
    assert "compute float16 (default), stored state float32." in second


# @spec REG-VAL-013
@pytest.mark.parametrize("name", [ENCODER_COMPUTE_DTYPE, ENCODER_STATE_DTYPE])
@pytest.mark.parametrize("value", ["bfloat16", "fp16", True, 16, ""])
def test_another_value_is_refused_and_nothing_is_written(name, value):
    config = SimpleNamespace(**{name: value})
    (error,) = _resolve_encoder_precision(config)
    assert name in error and '"float16" or "float32"' in error
    assert vars(config) == {name: value}


# @spec REG-VAL-013
def test_fp16_state_of_an_fp32_encoder_is_refused_and_nothing_is_written():
    fields = {ENCODER_COMPUTE_DTYPE: "float32", ENCODER_STATE_DTYPE: "float16"}
    config = SimpleNamespace(**fields)
    (error,) = _resolve_encoder_precision(config)
    assert ENCODER_STATE_DTYPE in error and f"set {ENCODER_COMPUTE_DTYPE}" in error
    assert vars(config) == fields


# @spec REG-VAL-013
def test_every_refused_precision_is_named():
    config = _config(**{ENCODER_COMPUTE_DTYPE: "fp16", ENCODER_STATE_DTYPE: "fp16"})
    assert len(_resolve_encoder_precision(config)) == 2


# @spec REG-VAL-013
def test_the_model_configuration_hook_raises_the_refusal():
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(**{ENCODER_COMPUTE_DTYPE: "bfloat16"}),
        max_model_len=4096,
        try_get_generation_config=dict,
        get_diff_sampling_param=dict,
    )
    with pytest.raises(ValueError, match=ENCODER_COMPUTE_DTYPE):
        Nemotron3_5AsrStreamingConfig.verify_and_update_model_config(model_config)
