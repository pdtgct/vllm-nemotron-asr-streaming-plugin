# SPDX-License-Identifier: Apache-2.0
"""The multimodal processor cache is off for the model (REG-ENG-037,
REG-ENG-038).

These build a real ``ModelConfig``, whose ``__post_init__`` builds
``multimodal_config`` and then calls the architecture's
``verify_and_update_model_config`` (``_try_verify_and_update_model_config``,
``vllm/config/model.py``), and a real ``VllmConfig`` around it, whose
consumers of the size are core's cache factories
(``vllm/multimodal/cache/factories.py``).
"""

from __future__ import annotations

import logging

import pytest

pytestmark = pytest.mark.engine

ARCH = "Nemotron3_5AsrStreamingForRNNT"


def _cache_lines(captured_logs) -> list[logging.LogRecord]:
    return [
        r
        for r in captured_logs.records
        if "multimodal processor cache" in r.getMessage().lower()
    ]


# @spec REG-ENG-037
def test_cores_default_size_is_replaced_by_zero(make_model_config, card_dir):
    from vllm.config.multimodal import MultiModalConfig

    assert MultiModalConfig().mm_processor_cache_gb > 0, "core's default changed"
    model_config = make_model_config(card_dir)
    assert model_config.multimodal_config is not None
    assert model_config.multimodal_config.mm_processor_cache_gb == 0


@pytest.mark.parametrize("size", [0, 0.5, 4, 16])
# @spec REG-ENG-037
def test_an_explicit_size_is_replaced_by_zero(make_model_config, card_dir, size):
    model_config = make_model_config(card_dir, mm_processor_cache_gb=size)
    assert model_config.multimodal_config.mm_processor_cache_gb == 0


@pytest.mark.parametrize("cache_type", ["lru", "shm"])
# @spec REG-ENG-037
def test_every_cache_built_from_the_engine_configuration_is_off(
    make_model_config, make_vllm_config, card_dir, cache_type
):
    """The API server's processor caches, the engine core's receiver cache and
    the workers' receiver cache all read the size from the configuration that
    ``VllmConfig`` carries to every process."""
    from vllm.multimodal.cache import (
        engine_receiver_cache_from_config,
        processor_cache_from_config,
        processor_only_cache_from_config,
        worker_receiver_cache_from_config,
    )

    vllm_config = make_vllm_config(
        make_model_config(
            card_dir, mm_processor_cache_gb=4, mm_processor_cache_type=cache_type
        )
    )
    assert vllm_config.model_config.multimodal_config.mm_processor_cache_gb == 0
    assert processor_cache_from_config(vllm_config) is None
    assert processor_only_cache_from_config(vllm_config) is None
    assert engine_receiver_cache_from_config(vllm_config) is None
    assert worker_receiver_cache_from_config(vllm_config, None) is None


@pytest.mark.parametrize("size", [4, 2.5])
# @spec REG-ENG-038
def test_one_info_line_names_the_reason_and_the_replaced_size(
    make_model_config, card_dir, captured_logs, size
):
    make_model_config(card_dir, mm_processor_cache_gb=size)
    lines = _cache_lines(captured_logs)
    assert len(lines) == 1, [r.getMessage() for r in lines]
    record = lines[0]
    message = record.getMessage()
    assert record.levelno == logging.INFO
    assert record.name == "vllm_nemotron_asr_streaming.streaming_config", record.name
    assert ARCH in message
    assert "repeated multimodal item" in message
    assert "streaming audio" in message
    assert "--mm-processor-cache-gb" in message
    assert f"replaced {size:g}" in message, message


# @spec REG-ENG-038
def test_the_line_names_no_replaced_size_when_the_size_was_zero(
    make_model_config, card_dir, captured_logs
):
    make_model_config(card_dir, mm_processor_cache_gb=0)
    lines = _cache_lines(captured_logs)
    assert len(lines) == 1, [r.getMessage() for r in lines]
    assert "replaced" not in lines[0].getMessage()


# @spec REG-ENG-038, REG-021
def test_the_line_reaches_vllms_logging_configuration(make_model_config, card_dir):
    """The line goes through the module logger, which the package places
    under the ``vllm`` logger (REG-021), so a handler on that logger (vLLM's
    own, under ``vllm serve``) receives it."""
    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    target = logging.getLogger("vllm")
    handler = _Collect(level=logging.INFO)
    saved = target.level
    target.addHandler(handler)
    target.setLevel(logging.INFO)
    try:
        make_model_config(card_dir)
    finally:
        target.removeHandler(handler)
        target.setLevel(saved)
    assert any("multimodal processor cache" in r.getMessage().lower() for r in records)


# @spec REG-ENG-037, REG-ENG-038
def test_a_refused_configuration_does_not_log_the_cache_line(
    make_model_config, card_dir, captured_logs
):
    with pytest.raises(ValueError, match="configuration refused"):
        make_model_config(card_dir, lookahead=2)
    assert not _cache_lines(captured_logs)
