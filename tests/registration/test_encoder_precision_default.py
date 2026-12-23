# SPDX-License-Identifier: Apache-2.0
"""The encoder's default precision, resolved in the configuration hook."""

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
    FP32_BRINGUP,
    resolve_precision_policy,
)
from vllm_nemotron_asr_streaming.streaming_config import (  # noqa: E402
    ENCODER_COMPUTE_DTYPE,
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
    ("fields", "compute", "policy"),
    [
        ({}, "float16", FP16_ENCODER_EXPERIMENT),
        ({ENCODER_COMPUTE_DTYPE: None}, "float16", FP16_ENCODER_EXPERIMENT),
        ({ENCODER_COMPUTE_DTYPE: "float16"}, "float16", FP16_ENCODER_EXPERIMENT),
        ({ENCODER_COMPUTE_DTYPE: "float32"}, "float32", FP32_BRINGUP),
    ],
)
def test_the_encoder_defaults_to_fp16_and_can_be_turned_off(fields, compute, policy):
    config = _config(**fields)
    for _ in range(2):  # Core may run the hook again on a resolved configuration.
        assert _resolve_encoder_precision(config) == []
        assert getattr(config, ENCODER_COMPUTE_DTYPE) == compute
        assert resolve_precision_policy(config) is policy


# @spec REG-VAL-012
def test_batch_invariant_mode_keeps_fp32_unless_fp16_is_given(monkeypatch):
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    config = _config()
    assert _resolve_encoder_precision(config) == []
    assert resolve_precision_policy(config) is FP32_BRINGUP
    config = _config(**{ENCODER_COMPUTE_DTYPE: "float16"})
    assert _resolve_encoder_precision(config) == []
    assert resolve_precision_policy(config) is FP16_ENCODER_EXPERIMENT


# @spec REG-VAL-012
@pytest.mark.parametrize(
    ("overrides", "batch_invariant", "policy"),
    [
        ({}, "0", FP16_ENCODER_EXPERIMENT),
        ({ENCODER_COMPUTE_DTYPE: None}, "0", FP16_ENCODER_EXPERIMENT),
        ({ENCODER_COMPUTE_DTYPE: "float32"}, "0", FP32_BRINGUP),
        ({}, "1", FP32_BRINGUP),
    ],
)
def test_core_configuration_carries_the_resolved_precision(
    make_model_config, card_dir, monkeypatch, overrides, batch_invariant, policy
):
    """Core runs the hook after ``--hf-overrides``, and the configuration it
    sends to the engine and worker processes keeps the resolved value."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", batch_invariant)
    hf_config = make_model_config(card_dir, overrides=overrides).hf_config
    received = pickle.loads(pickle.dumps(hf_config))
    expected = "float16" if policy is FP16_ENCODER_EXPERIMENT else "float32"
    for config in (hf_config, received):
        assert getattr(config, ENCODER_COMPUTE_DTYPE) == expected
        assert resolve_precision_policy(config) is policy


# @spec REG-VAL-012
def test_a_configuration_outside_the_hook_keeps_the_fp32_reference():
    assert resolve_precision_policy(_config()) is FP32_BRINGUP


# @spec REG-VAL-012
def test_the_resolved_precision_is_logged(caplog):
    with caplog.at_level(logging.INFO, "vllm_nemotron_asr_streaming.streaming_config"):
        assert _resolve_encoder_precision(_config()) == []
    assert "compute float16 (default)." in caplog.text


# @spec REG-VAL-013
@pytest.mark.parametrize("value", ["bfloat16", "fp16", True, 16, ""])
def test_another_value_is_refused_and_nothing_is_written(value):
    config = SimpleNamespace(**{ENCODER_COMPUTE_DTYPE: value})
    (error,) = _resolve_encoder_precision(config)
    assert ENCODER_COMPUTE_DTYPE in error and '"float16" or "float32"' in error
    assert vars(config) == {ENCODER_COMPUTE_DTYPE: value}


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
