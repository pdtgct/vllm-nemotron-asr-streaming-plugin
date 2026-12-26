# SPDX-License-Identifier: Apache-2.0
"""A configuration class may declare a hook-captured graph (REG-ENG-025), and
another plugin's model may reuse the cache switch's log (REG-ENG-038)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.engine


def _nemotron_config(**arms):
    base = dict(
        architectures=["Nemotron3_5AsrStreamingForRNNT"],
        encoder_execution_arm="dense-eager",
        decode_dispatch_arm="dense-eager",
    )
    base.update(arms)
    return SimpleNamespace(**base)


# @spec REG-ENG-025
def test_an_instance_attribute_does_not_select_a_graph():
    """``--hf-overrides`` sets attributes on the instance; only the class
    attribute selects."""
    from vllm_nemotron_asr_streaming.engine_flags import selects_hook_captured_graph

    config = _nemotron_config()
    assert selects_hook_captured_graph(config) is False
    config.hook_captured_graph = True
    assert selects_hook_captured_graph(config) is False


# @spec REG-ENG-025
def test_a_class_attribute_selects_a_graph():
    from vllm_nemotron_asr_streaming.engine_flags import selects_hook_captured_graph

    class DeclaringConfig:
        hook_captured_graph = True
        architectures = ["AnotherForRNNT"]

    assert selects_hook_captured_graph(DeclaringConfig()) is True

    class FalseConfig(DeclaringConfig):
        hook_captured_graph = False

    assert selects_hook_captured_graph(FalseConfig()) is False


# @spec REG-ENG-025
def test_the_existing_arms_still_select_without_the_attribute():
    from vllm_nemotron_asr_streaming.engine_flags import selects_hook_captured_graph

    assert selects_hook_captured_graph(
        _nemotron_config(encoder_execution_arm="eager-graphed")
    )
    assert selects_hook_captured_graph(
        _nemotron_config(decode_dispatch_arm="dense-graphed")
    )


# @spec REG-ENG-038
def test_the_cache_log_names_the_given_architecture(caplog):
    from vllm_nemotron_asr_streaming.streaming_config import (
        _turn_off_mm_processor_cache,
    )

    def run(*args):
        mm = SimpleNamespace(mm_processor_cache_gb=4)
        with caplog.at_level(logging.INFO):
            caplog.clear()
            _turn_off_mm_processor_cache(SimpleNamespace(multimodal_config=mm), *args)
        assert mm.mm_processor_cache_gb == 0
        return " ".join(r.getMessage() for r in caplog.records)

    assert "Nemotron3_5AsrStreamingForRNNT" in run()
    named = run("AnotherForRNNT")
    assert "AnotherForRNNT" in named and "Nemotron3_5" not in named
