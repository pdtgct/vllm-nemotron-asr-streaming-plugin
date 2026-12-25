# SPDX-License-Identifier: Apache-2.0
"""Configuration hooks of the Parakeet Unified architecture.

Without ``--enforce-eager`` the architecture serves hook-captured graphs: core's
compilation and graphs stay off, and the model's capture hook records the
step. The runner refusals are the cache-aware architecture's
(``engine_flags.runner_mode_refusals``), and ``--enforce-eager`` stays the
eager reference path. The engine refusals shared with the cache-aware
architecture (``engine_flags.check_engine_config``) apply as they are.
"""

from __future__ import annotations

from typing import Any

from vllm.model_executor.models.config import VerifyAndUpdateConfig

from vllm_nemotron_asr_streaming.identity import PARAKEET_ARCHITECTURE
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
    OUTPUT_BOUND,
    serving_errors,
)

#: Cache-aware ``--hf-overrides`` keys that turn on hook-captured graphs this
#: architecture does not have.
_CACHE_AWARE_GRAPH_KEYS = (
    "encoder_execution_arm",
    "decode_dispatch_arm",
    "transaction_graph_populations",
)


def runner_errors(vllm_config: Any) -> list[str]:
    """The runner configuration's refusals: the shared hook-stage conditions
    (empty under ``--enforce-eager``) and the cache-aware graph keys."""
    from vllm_nemotron_asr_streaming.engine_flags import runner_mode_refusals

    model_config = vllm_config.model_config
    errors = runner_mode_refusals(vllm_config, stage="hook")
    hf_config = model_config.hf_config
    for key in _CACHE_AWARE_GRAPH_KEYS:
        if getattr(hf_config, key, None) not in (None, False):
            errors.append(f"{key} is not supported for {PARAKEET_ARCHITECTURE}")
    return errors


def generation_errors(model_config: Any, park: int) -> list[str]:
    """The EOS may only be the park token, and no default ``max_tokens``."""
    from vllm_nemotron_asr_streaming.streaming_config import _generation_errors

    return _generation_errors(model_config, park)


class ParakeetUnifiedStreamingConfig(VerifyAndUpdateConfig):
    """Refuse a served configuration or engine this architecture cannot run."""

    @staticmethod
    def verify_and_update_model_config(model_config: Any) -> None:
        from vllm_nemotron_asr_streaming.streaming_config import (
            _turn_off_mm_processor_cache,
        )

        hf_config = model_config.hf_config
        errors = serving_errors(
            hf_config, enforce_eager=bool(getattr(model_config, "enforce_eager", False))
        )
        smallest = 2 + OUTPUT_BOUND
        max_model_len = getattr(model_config, "max_model_len", None)
        if isinstance(max_model_len, int) and max_model_len < smallest:
            errors.append(
                f"max_model_len {max_model_len} is below {smallest}, the smallest "
                "context that holds one stream unit (the frontier token, the "
                f"input token and {OUTPUT_BOUND} emitted tokens)"
            )
        errors += generation_errors(model_config, int(hf_config.eos_token_id))
        if errors:
            raise ValueError(
                f"{PARAKEET_ARCHITECTURE} configuration refused: " + "; ".join(errors)
            )
        _turn_off_mm_processor_cache(model_config)

    @staticmethod
    def verify_and_update_config(vllm_config: Any) -> None:
        from vllm_nemotron_asr_streaming.engine_flags import check_engine_config

        errors = runner_errors(vllm_config)
        if errors:
            raise ValueError(
                f"{PARAKEET_ARCHITECTURE} configuration refused: " + "; ".join(errors)
            )
        check_engine_config(vllm_config, PARAKEET_ARCHITECTURE)
