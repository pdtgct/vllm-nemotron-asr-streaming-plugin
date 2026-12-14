# SPDX-License-Identifier: Apache-2.0
"""The served tokenizer as the session reads labels: kinds, text and checks.

The session decodes each segment's text from its own labels (the utterance
finals design, 3.3), so it needs, for every label ID below ``blank``, the
label's kind and the text the tokenizer decodes for it. This module reads both
once, when the factory is built, and checks the tokenizer precondition (3.4):
no piece may split a character, so every piece decodes to whole characters and
a segment's text is the concatenation of its pieces' texts.

Importing this module needs only the standard library; ``from_tokenizer``
accepts a ``tokenizers.Tokenizer`` or a Hugging Face tokenizer that wraps one.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

#: The word-start marker of a Metaspace (SentencePiece) vocabulary.
WORD_START = "▁"

#: Label kinds, over IDs below ``blank``. Every ID at or above ``blank`` is a
#: control token of the model (``blank`` to ``blank + 5``).
CONTENT, SPACE, PUNCT, SPECIAL = 0, 1, 2, 3

#: NeMo excludes the apostrophe from the punctuation it extracts from a
#: vocabulary (``asr_inference_wrapper.supported_punctuation``).
EXCLUDED_MARKS = frozenset("'")

#: Pieces NeMo's punctuation extraction treats as special and skips
#: (``tokenizer_utils.extract_punctuation_from_vocab``).
_NEMO_SKIPPED_PIECES = (
    re.compile(r"^\[.*\]$"),
    re.compile(r"^<.*>$"),
    re.compile(r"^##"),
    re.compile(r"^▁"),
    re.compile(r"^\s*$"),
)

_BYTE_PIECE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")

BYTE_FALLBACK_REFUSAL = (
    "a tokenizer with byte-fallback pieces is not supported for this model"
)


class TokenizerRefused(ValueError):
    """The served tokenizer fails the session's precondition (3.4)."""


def _is_cjk_char(char: str) -> bool:
    code = ord(char)
    return (
        0x3040 <= code <= 0x309F  # Hiragana
        or 0x30A0 <= code <= 0x30FF  # Katakana
        or 0x31F0 <= code <= 0x31FF  # Katakana phonetic extensions
        or 0xFF66 <= code <= 0xFF9F  # halfwidth Katakana
        or 0x3400 <= code <= 0x4DBF  # Han extension A
        or 0x4E00 <= code <= 0x9FFF  # Han
        or 0xF900 <= code <= 0xFAFF  # Han compatibility
        or 0x20000 <= code <= 0x3134F  # Han extensions B to G
    )


def is_cjk_piece(piece: str) -> bool:
    """A Han, Hiragana or Katakana piece: a word by itself (4.4)."""
    body = piece[1:] if piece.startswith(WORD_START) else piece
    return bool(body) and all(_is_cjk_char(c) for c in body)


def punctuation_marks(pieces: Iterable[str], special: Iterable[bool]) -> frozenset[str]:
    """NeMo's model punctuation set (E15): every character of Unicode category
    P in a piece that is not a special token and that NeMo does not skip (no
    leading ``▁``), minus the apostrophe."""
    marks: set[str] = set()
    for piece, is_special in zip(pieces, special):
        if is_special or any(p.match(piece) for p in _NEMO_SKIPPED_PIECES):
            continue
        marks.update(c for c in piece if unicodedata.category(c).startswith("P"))
    return frozenset(marks - EXCLUDED_MARKS)


@dataclass(frozen=True)
class Vocabulary:
    """Label kinds and texts for IDs ``0 … blank − 1``.

    ``lead[i]`` is the tokenizer's decoding of label ``i`` alone, as the first
    label of a text; ``follow[i]`` is the text label ``i`` adds after another
    label. A segment's text is ``lead[first] + follow[second] + …``.
    """

    blank: int
    pieces: tuple[str, ...]
    kinds: bytes
    cjk: bytes
    lead: tuple[str, ...]
    follow: tuple[str, ...]
    follow_bytes: tuple[int, ...]
    marks: frozenset[str]
    #: The ID of the bare ``▁`` label, or ``None`` if the vocabulary has none.
    space_id: int | None = None

    def kind(self, token_id: int) -> int | None:
        """The label kind, or ``None`` for a control token or an ID outside
        the vocabulary."""
        if 0 <= token_id < self.blank:
            return self.kinds[token_id]
        return None

    def starts_with_space(self, token_id: int) -> bool:
        return self.pieces[token_id].startswith(WORD_START)

    def decode(self, ids: Sequence[int]) -> str:
        """The tokenizer's decoding of text labels ``ids``."""
        if not ids:
            return ""
        return self.lead[ids[0]] + "".join(self.follow[i] for i in ids[1:])

    # ------------------------------------------------------------ builders

    @classmethod
    def build(
        cls,
        *,
        blank: int,
        pieces: Sequence[str],
        special_ids: Iterable[int],
        decode: Callable[[list[int]], str],
    ) -> Vocabulary:
        """Read kinds and texts from ``pieces`` (ID order, at least ``blank``
        of them) and ``decode``, the tokenizer's decoding of a list of IDs, and
        check the precondition of the utterance finals design (3.4)."""
        if len(pieces) < blank:
            raise ValueError(
                f"the tokenizer has {len(pieces)} pieces below blank {blank}"
            )
        pieces = tuple(pieces[:blank])
        special = frozenset(i for i in special_ids if 0 <= i < blank)
        is_special = [i in special for i in range(blank)]
        for i, piece in enumerate(pieces):
            if _BYTE_PIECE.match(piece):
                raise TokenizerRefused(
                    f"{BYTE_FALLBACK_REFUSAL}: piece {piece!r} at ID {i}"
                )
        marks = punctuation_marks(pieces, is_special)
        kinds = bytearray(blank)
        cjk = bytearray(blank)
        anchor: int | None = None
        for i, piece in enumerate(pieces):
            if is_special[i]:
                kinds[i] = SPECIAL
                continue
            body = piece[1:] if piece.startswith(WORD_START) else piece
            if piece == WORD_START:
                kinds[i] = SPACE
            elif body and all(c in marks for c in body):
                kinds[i] = PUNCT
            else:
                kinds[i] = CONTENT
                if anchor is None and not piece.startswith(WORD_START):
                    anchor = i
            cjk[i] = 1 if is_cjk_piece(piece) else 0
        lead: list[str] = [""] * blank
        follow: list[str] = [""] * blank
        if anchor is None:
            anchor = next((i for i in range(blank) if not is_special[i]), None)
        prefix = decode([anchor]) if anchor is not None else ""
        for i in range(blank):
            if is_special[i]:
                continue
            alone = decode([i])
            if "�" in alone:
                raise TokenizerRefused(
                    f"{BYTE_FALLBACK_REFUSAL}: ID {i} decodes to {alone!r}"
                )
            pair = decode([anchor, i])
            if not pair.startswith(prefix):
                raise TokenizerRefused(
                    "the tokenizer's decoding of a label depends on the labels "
                    f"after it (ID {i}); this decoder is not supported for this model"
                )
            lead[i] = alone
            follow[i] = pair[len(prefix) :]
        return cls(
            blank=blank,
            pieces=pieces,
            kinds=bytes(kinds),
            cjk=bytes(cjk),
            lead=tuple(lead),
            follow=tuple(follow),
            follow_bytes=tuple(len(t.encode()) for t in follow),
            marks=marks,
            space_id=next((i for i in range(blank) if kinds[i] == SPACE), None),
        )

    @classmethod
    def from_pieces(
        cls, pieces: Sequence[str], *, special_ids: Iterable[int] = ()
    ) -> Vocabulary:
        """A vocabulary whose tokenizer decodes as Metaspace with
        ``prepend_scheme`` ``always``: ``▁`` becomes a space and the first
        piece's leading space is dropped. For tests and synthetic cards."""

        def decode(ids: list[int]) -> str:
            text = "".join(pieces[i] for i in ids).replace(WORD_START, " ")
            return text[1:] if text.startswith(" ") else text

        return cls.build(
            blank=len(pieces), pieces=pieces, special_ids=special_ids, decode=decode
        )

    @classmethod
    def from_tokenizer(cls, tokenizer: Any, *, blank: int) -> Vocabulary:
        """Read a ``tokenizers.Tokenizer``, or a Hugging Face tokenizer that
        wraps one (``backend_tokenizer``). Decoding uses the backend, which
        applies the tokenizer's own decoder and no clean-up of spaces."""
        backend = getattr(tokenizer, "backend_tokenizer", None) or getattr(
            tokenizer, "_tokenizer", None
        )
        if backend is None and hasattr(tokenizer, "get_added_tokens_decoder"):
            backend = tokenizer
        if backend is None:
            raise TypeError("the served tokenizer has no tokenizers backend")
        pieces = [backend.id_to_token(i) or "" for i in range(blank)]
        special = {
            i
            for i, added in backend.get_added_tokens_decoder().items()
            if added.special
        }
        special.update(getattr(tokenizer, "all_special_ids", None) or ())

        def decode(ids: list[int]) -> str:
            return backend.decode(ids, skip_special_tokens=False)

        return cls.build(blank=blank, pieces=pieces, special_ids=special, decode=decode)
