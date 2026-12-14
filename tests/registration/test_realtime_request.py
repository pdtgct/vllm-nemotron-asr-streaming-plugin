# SPDX-License-Identifier: Apache-2.0
"""``buffer_realtime_audio`` reads the realtime session's ``language`` and
``prompt``: a language selects the stream's locale by
the served locale table's rule, no language keeps the default, and a
non-empty prompt is refused with core's standard wording."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.engine

TABLE = {"en-US": 0, "es-US": 1, "de-DE": 2}


def _model_cls():
    from vllm_nemotron_asr_streaming.model import Nemotron3_5AsrStreamingForRNNT

    return Nemotron3_5AsrStreamingForRNNT


def _collect(monkeypatch, **kwargs):
    from vllm_nemotron_asr_streaming.session import packer

    seen = []

    async def fake_pack(audio_stream, input_stream, hf_config, **packing):
        seen.append(packing)
        yield {"prompt": "unit"}

    monkeypatch.setattr(packer, "pack_realtime", fake_pack)
    config = SimpleNamespace(
        hf_config=SimpleNamespace(prompt_dictionary=TABLE, language_locales=None)
    )

    async def run():
        out = []
        async for prompt in _model_cls().buffer_realtime_audio(
            None, asyncio.Queue(), config, **kwargs
        ):
            out.append(prompt)
        return out

    return asyncio.run(run()), seen


def test_no_language_keeps_the_default_locale(monkeypatch):
    prompts, seen = _collect(monkeypatch)
    assert prompts == [{"prompt": "unit"}]
    assert seen == [{}]


@pytest.mark.parametrize(
    "language, locale", [("de", "de-DE"), ("es-US", "es-US"), ("en", "en-US")]
)
def test_a_language_selects_its_locale(monkeypatch, language, locale):
    _prompts, seen = _collect(monkeypatch, language=language)
    assert seen == [{"locale": locale}]


def test_an_unserved_language_is_refused(monkeypatch):
    with pytest.raises(ValueError):
        _collect(monkeypatch, language="xx")


@pytest.mark.parametrize("empty", ["", None])
def test_an_empty_prompt_is_accepted(monkeypatch, empty):
    prompts, _seen = _collect(monkeypatch, request_prompt=empty)
    assert prompts == [{"prompt": "unit"}]


def test_a_prompt_is_refused_before_any_audio_is_packed(monkeypatch):
    with pytest.raises(ValueError, match="^prompt is not supported for this model$"):
        _collect(monkeypatch, request_prompt="hello")
