# SPDX-License-Identifier: Apache-2.0
"""A synthetic label vocabulary for the session tests.

It has the shapes the session reads from the served tokenizer (the utterance
finals design, 3.4): special tokens below ``blank`` (``<unk>`` and locale
tags), the bare ``▁`` label, punctuation pieces with and without a leading
``▁``, a multi-mark piece, CJK pieces, digits, and continuation pieces. It
fits the smallest ``blank`` the session tests use (40); IDs from the end of
the list up to ``blank`` are filler words.
"""

from __future__ import annotations

from vllm_nemotron_asr_streaming.session.vocabulary import Vocabulary

#: Bytes of the long piece used by the text-limit tests.
LONG_PIECE_BYTES = 1 << 16

PIECES: list[str] = [
    "<unk>",  # 0, special
    "<en-US>",  # 1, special (a locale tag)
    "▁",  # 2
    ".",  # 3
    ",",  # 4
    "?",  # 5
    "¿",  # 6
    "...",  # 7
    "▁.",  # 8
    "▁,",  # 9
    '"',  # 10
    "你",  # 11
    "好",  # 12
    "'",  # 13, the apostrophe: not punctuation
    "▁hello",  # 14
    "▁world",  # 15
    "lo",  # 16
    "2",  # 17
    "0",  # 18
    "▁wor",  # 19
    "ld",  # 20
    "▁hel",  # 21
    "▁good",  # 22
    "▁day",  # 23
    "-",  # 24
    "<de-DE>",  # 25, special
    "▁" + "a" * (LONG_PIECE_BYTES - 1),  # 26, adds LONG_PIECE_BYTES bytes
    "é",  # 27
    "▁s",  # 28
    "ギ",  # 29
    # The pieces of the frontend's seam conformance suite (served vocabulary).
    "▁we",  # 30
    "▁go",  # 31
    "▁to",  # 32
    "▁work",  # 33
    "ing",  # 34
    "▁it",  # 35
    "▁is",  # 36
    "▁time",  # 37
    # Upper case for strip's lowercasing (Greek final sigma).
    "▁ΟΣ",  # 38
    "Α",  # 39
]
SPECIAL_IDS = (0, 1, 25)

ID = {piece: i for i, piece in enumerate(PIECES)}
LONG = 26


def ids(*pieces: str) -> tuple[int, ...]:
    """Label IDs of ``pieces``."""
    return tuple(ID[p] for p in pieces)


def make_vocabulary(blank: int) -> Vocabulary:
    """The synthetic vocabulary for a card with label count ``blank``."""
    if blank < len(PIECES):
        raise ValueError(f"blank {blank} is below the synthetic vocabulary")
    pieces = PIECES + [f"▁w{i}" for i in range(len(PIECES), blank)]
    return Vocabulary.from_pieces(pieces, special_ids=SPECIAL_IDS)
