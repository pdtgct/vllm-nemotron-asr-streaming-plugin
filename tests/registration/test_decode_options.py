# SPDX-License-Identifier: Apache-2.0
"""The decoder's two experimental options in the configuration hook."""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm.model_executor.models.config")

from vllm_nemotron_asr_streaming.streaming_config import (  # noqa: E402
    DECODE_OPTIONS,
    Nemotron3_5AsrStreamingConfig,
    _decode_option_errors,
)

COMPILE, GATE = DECODE_OPTIONS


# @spec REG-VAL-010
@pytest.mark.parametrize(
    "fields",
    [{}, {GATE: True}, {COMPILE: True}, {GATE: True, COMPILE: False}, {GATE: False}],
)
def test_at_most_one_boolean_option_is_accepted(fields):
    assert _decode_option_errors(SimpleNamespace(**fields)) == []


# @spec REG-VAL-010
@pytest.mark.parametrize("name", DECODE_OPTIONS)
@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_a_value_that_is_not_a_boolean_is_refused(name, value):
    errors = _decode_option_errors(SimpleNamespace(**{name: value}))
    assert len(errors) == 1, errors
    assert name in errors[0] and "true or false" in errors[0]


# @spec REG-VAL-010
def test_both_options_are_refused():
    errors = _decode_option_errors(SimpleNamespace(**{COMPILE: True, GATE: True}))
    assert len(errors) == 1, errors
    assert COMPILE in errors[0] and GATE in errors[0]


# @spec REG-VAL-010
@pytest.mark.parametrize("arm", ["dense-graphed", "dense-eager"])
def test_the_model_configuration_hook_raises_the_refusal(arm):
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            **{COMPILE: True, GATE: True}, decode_dispatch_arm=arm
        ),
        max_model_len=4096,
        try_get_generation_config=dict,
        get_diff_sampling_param=dict,
    )
    with pytest.raises(ValueError, match="cannot both be set"):
        Nemotron3_5AsrStreamingConfig.verify_and_update_model_config(model_config)
