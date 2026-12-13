# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the transcription (FILE) tests.

``served_config`` builds the served ``hf_config`` the way the plugin does at
startup (the card parser's translation, then the two values
``--hf-overrides`` and ``verify_and_update_model_config`` add), from the
synthetic card of ``support.card``. ``stt_params`` builds a real core
``SpeechToTextParams`` around it.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "inprocess_engine: builds an in-process EngineCore (enable_envs_cache() "
        "freezes vllm.envs for the session); run in its own pytest invocation "
        "(-m inprocess_engine), apart from the other gpu tests",
    )


@pytest.fixture
def served_config() -> Callable[..., Any]:
    def make(
        *,
        right_context: int = 6,
        locales: dict[str, int] | None = None,
        language_locales: dict[str, str] | None = None,
        native_burst: bool = False,
    ) -> Any:
        from support.card import card_config, processor_config

        from vllm_nemotron_asr_streaming.card_parser import translate_card
        from vllm_nemotron_asr_streaming.nemotron_asr.configuration_nemotron_asr import (  # noqa: E501
            NemotronASRConfig,
        )

        processor = processor_config()
        if locales is not None:
            processor = processor_config(prompt_dictionary=dict(locales))
        translated = dict(translate_card(card_config(), processor))
        # the server's one geometry (REG-LA-001), as --hf-overrides sets it;
        # no served lookahead set (REG-LA-008)
        translated["num_lookahead_tokens"] = right_context
        translated["att_context_right"] = right_context
        translated["experimental_native_burst"] = native_burst
        if language_locales is not None:
            translated["language_locales"] = dict(language_locales)
        return NemotronASRConfig(**translated)

    return make


@pytest.fixture
def stt_params(served_config) -> Callable[..., Any]:
    def make(
        *,
        n_samples: int = 16_000,
        samples: np.ndarray | None = None,
        language: str | None = None,
        extra_args: dict | None = None,
        max_model_len: int = 2_048,
        task_type: str = "transcribe",
        request_prompt: str = "",
        hotwords: str | None = None,
        to_language: str | None = None,
        config: Any = None,
        **config_kwargs: Any,
    ) -> Any:
        from vllm.config.speech_to_text import SpeechToTextConfig, SpeechToTextParams

        hf_config = config if config is not None else served_config(**config_kwargs)
        if samples is None:
            samples = (
                np.random.default_rng(7).standard_normal(n_samples).astype(np.float32)
            )
        # core reads only ``hf_config`` and ``max_model_len`` from the
        # model configuration in ``get_generation_prompt``
        model_config = SimpleNamespace(hf_config=hf_config, max_model_len=max_model_len)
        return SpeechToTextParams(
            audio=samples,
            stt_config=SpeechToTextConfig(
                sample_rate=16000,
                max_audio_clip_s=None,
                min_energy_split_window_size=None,
            ),
            model_config=model_config,  # type: ignore[arg-type]
            language=language,
            hotwords=hotwords,
            task_type=task_type,
            request_prompt=request_prompt,
            to_language=to_language,
            extra_args=extra_args,
        )

    return make


@pytest.fixture
def model_cls():
    from vllm_nemotron_asr_streaming.model import Nemotron3_5AsrStreamingForRNNT

    return Nemotron3_5AsrStreamingForRNNT


@pytest.fixture
def prompt_fields() -> Callable[[Any], tuple[np.ndarray, list[int]]]:
    """Check the prompt shape of FILE-PROMPT-001; return ``(samples, file_header)``.

    ``prompt_token_ids`` is one token, ``multi_modal_data`` holds one audio item
    (the samples), ``mm_processor_kwargs`` carries ``file_header`` and
    ``multi_modal_uuids`` carries one UUID for the audio item.
    """

    def get(prompt: Any) -> tuple[np.ndarray, list[int]]:
        assert len(prompt["prompt_token_ids"]) == 1
        audio = prompt["multi_modal_data"]["audio"]
        assert isinstance(audio, np.ndarray) and audio.ndim == 1
        header = [int(v) for v in prompt["mm_processor_kwargs"]["file_header"]]
        assert len(prompt["multi_modal_uuids"]["audio"]) == 1
        return audio, header

    return get


# ---------------------------------------------------------------------------
@pytest.fixture
def guarded(stt_params) -> Callable[..., Any]:
    """A real core ``SpeechToTextParams`` that carries the request guards'
    two fields, ``use_beam_search`` (default ``False``) and
    ``max_completion_tokens`` (default ``None``).

    The fields come from the pending core change; the installed core has
    neither. When it does, its own fields are set; when it does not, a
    subclass of the real class adds exactly these two with the change's
    defaults. ``stt_params`` arguments pass through.
    """
    import dataclasses

    def make(
        *, use_beam_search: bool = False, max_completion_tokens: Any = None, **kwargs
    ) -> Any:
        base = stt_params(**kwargs)
        names = {f.name for f in dataclasses.fields(base)}
        if {"use_beam_search", "max_completion_tokens"} <= names:
            return dataclasses.replace(
                base,
                use_beam_search=use_beam_search,
                max_completion_tokens=max_completion_tokens,
            )
        cls = dataclasses.make_dataclass(
            "SpeechToTextParamsWithGuards",
            [
                ("use_beam_search", bool, False),
                ("max_completion_tokens", Any, None),
            ],
            bases=(type(base),),
        )
        values = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
        return cls(
            **values,
            use_beam_search=use_beam_search,
            max_completion_tokens=max_completion_tokens,
        )

    return make


@pytest.fixture
def unguarded(stt_params) -> Callable[..., Any]:
    """A ``SpeechToTextParams`` stand-in whose class has neither
    ``use_beam_search`` nor ``max_completion_tokens``, as on a core without
    the request-field change.

    When the installed core lacks the fields, this is the real class. When
    it has them, a dataclass with the real class's other fields stands in.
    ``stt_params`` arguments pass through.
    """
    import dataclasses

    guard_fields = {"use_beam_search", "max_completion_tokens"}

    def make(**kwargs) -> Any:
        base = stt_params(**kwargs)
        fields = dataclasses.fields(base)
        if not guard_fields & {f.name for f in fields}:
            return base
        kept = [f for f in fields if f.name not in guard_fields]
        cls = dataclasses.make_dataclass(
            "SpeechToTextParamsWithoutGuards",
            [(f.name, f.type) for f in kept],
        )
        return cls(**{f.name: getattr(base, f.name) for f in kept})

    return make
