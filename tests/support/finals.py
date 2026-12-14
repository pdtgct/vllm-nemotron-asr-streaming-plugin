# SPDX-License-Identifier: Apache-2.0
"""Helpers for the utterance finals tests: the served tokenizer, scripted
label rows and a word-property checker (oracles T4, T10, T12 and T13 of the
utterance finals design)."""

from __future__ import annotations

import functools
import unicodedata
from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from vllm_nemotron_asr_streaming.session.segments import (
    MIN_CONFIDENCE,
    Segmenter,
    SegmentReport,
    UnitFrames,
)
from vllm_nemotron_asr_streaming.session.vocabulary import Vocabulary

SERVED_REPO = "nvidia/nemotron-3.5-asr-streaming-0.6b"
SERVED_REVISION = "ea30d66debe3740a08b573244286791d423d6b3e"
SERVED_BLANK = 13087
#: The model's EOU token on the served card (``blank + 3``).
SERVED_EOU = SERVED_BLANK + 3
D = 80


@functools.cache
def _served() -> tuple[Any, Vocabulary] | None:
    try:
        from huggingface_hub import try_to_load_from_cache
        from tokenizers import Tokenizer
    except ImportError:
        return None
    path = try_to_load_from_cache(
        SERVED_REPO, "tokenizer.json", revision=SERVED_REVISION
    )
    if not isinstance(path, str):
        return None
    tokenizer = Tokenizer.from_file(path)
    return tokenizer, Vocabulary.from_tokenizer(tokenizer, blank=SERVED_BLANK)


class _SyntheticTokenizer:
    """The synthetic vocabulary (``support.vocab``) behind the two tokenizer
    methods the tests use."""

    def __init__(self, vocab: Vocabulary) -> None:
        self._vocab = vocab

    def decode(self, ids: Sequence[int]) -> str:
        return self._vocab.decode(list(ids))

    def token_to_id(self, piece: str) -> int | None:
        from support.vocab import ID

        return ID.get(piece)


#: Which tokenizer the helpers use: the served one, or the synthetic
#: vocabulary with ``blank`` labels. ``use_backend`` sets it per test.
_BACKEND: dict[str, Any] = {"synthetic": None}


def use_backend(synthetic_blank: int | None) -> None:
    """Use the synthetic vocabulary with ``synthetic_blank`` labels, or the
    served tokenizer when ``None``."""
    _BACKEND["synthetic"] = synthetic_blank


def is_served() -> bool:
    return _BACKEND["synthetic"] is None


@functools.cache
def _synthetic(blank: int) -> tuple[Any, Vocabulary]:
    from support.vocab import make_vocabulary

    vocab = make_vocabulary(blank)
    return _SyntheticTokenizer(vocab), vocab


def served() -> tuple[Any, Vocabulary]:
    """The tokenizer and vocabulary the helpers use: the served tokenizer
    from the local Hugging Face cache (or a skip), or the synthetic one."""
    blank = _BACKEND["synthetic"]
    if blank is not None:
        return _synthetic(blank)
    got = _served()
    if got is None:
        pytest.skip(f"{SERVED_REPO}@{SERVED_REVISION[:8]} tokenizer.json is not cached")
    return got


def blank_id() -> int:
    return served()[1].blank


def eou_id() -> int:
    """The model's EOU token (``blank + 3``)."""
    return blank_id() + 3


def piece_id(piece: str) -> int:
    tokenizer, _ = served()
    token = tokenizer.token_to_id(piece)
    assert token is not None, f"{piece!r} is not in the vocabulary"
    return token


def segmenter(**options: Any) -> Segmenter:
    _, vocab = served()
    return Segmenter(vocab, eou_id=eou_id(), frame_ms=D, **options)


Label = tuple[str, float, float]  # (piece, in-unit frame, confidence)


def rows(labels: Sequence[Label], *, eou: bool = False) -> tuple[list[int], np.ndarray]:
    """``token_ids`` and ``token_values`` for scripted labels."""
    ids = [piece_id(p) for p, _, _ in labels]
    values = [(c, f) for _, f, c in labels]
    if eou:
        ids.append(eou_id())
        values.append((0.0, -1.0))
    return ids, np.asarray(values, dtype=np.float32).reshape(-1, 2)


def unit(
    seg: Segmenter,
    labels: Sequence[Label] = (),
    *,
    eou: bool = False,
    n_u: int = 14,
    real: int | None = None,
    padded_b: int | None = None,
    final_tail: bool = False,
) -> list[SegmentReport]:
    ids, values = rows(labels, eou=eou)
    frames = UnitFrames(
        n_u=n_u,
        real_samples=n_u * 1280 if real is None else real,
        padded_b=padded_b,
        final_tail=final_tail,
    )
    return seg.take(ids, values, frames)


def strip_ws(text: str) -> str:
    return "".join(text.split())


def check_words(report: SegmentReport, *, audio_ms: int | None = None) -> None:
    """T10's word properties on one closed report."""
    words = report.words
    assert words is not None
    assert "".join(w.word for w in words) == strip_ws(report.text)
    previous_end = None
    for w in words:
        assert w.word and not any(c.isspace() for c in w.word)
        assert w.start_ms % D == 0 and w.end_ms % D == 0
        assert w.start_ms <= w.end_ms
        if previous_end is not None:
            assert w.start_ms >= previous_end, "words overlap"
        previous_end = w.end_ms
        assert MIN_CONFIDENCE <= w.confidence <= 1.0
        if audio_ms is not None:
            assert w.end_ms <= audio_ms
        if all(_cjk(c) for c in w.word if unicodedata.category(c)[0] != "P"):
            if any(not unicodedata.category(c).startswith("P") for c in w.word):
                assert w.start_ms == w.end_ms, w


def _cjk(char: str) -> bool:
    name = unicodedata.name(char, "")
    return name.startswith(("CJK UNIFIED", "CJK COMPATIBILITY", "HIRAGANA", "KATAKANA"))
