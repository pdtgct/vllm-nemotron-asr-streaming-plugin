# SPDX-License-Identifier: Apache-2.0
"""Punctuation labels and the window detector (PORT-SEG-002, REG-STATE-025;
utterance finals design A14, 4.1 and the label classes of 4.3).

For the detector a frame is blank when every label it emitted is a
punctuation label without an opening mark, and such a label sets no
``has_label``. ``▁`` labels, special-token labels and opening marks (``¿``,
``¡`` or a character of Unicode category Ps or Pi) still count. The model
builds a per-ID table of those labels once per vocabulary, from the served
tokenizer's pieces, and the device reads it with a fixed-shape gather. These
tests cover the table on a synthetic and on the served vocabulary, the
detector's label kinds through both forms, and the shapes of the tensor
form's outputs.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import pytest
import torch
from support.served_punctuation import SERVED_PUNCTUATION
from support.vocab import PIECES, SPECIAL_IDS

from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
    EndpointBook,
    EndpointPolicy,
    is_opening_mark,
    observe_chunk,
    observe_chunk_tensors,
    policy_table,
    punctuation_blank_ids,
    punctuation_table,
    punctuation_table_digest,
)

EOU = 13090
SERVED_REPO = "nvidia/nemotron-3.5-asr-streaming-0.6b"
SERVED_REVISION = "ea30d66debe3740a08b573244286791d423d6b3e"
SERVED_BLANK = 13087


def _served_vocabulary() -> tuple[list[str], set[int]] | None:
    """The served tokenizer's label pieces and special IDs, when its
    ``tokenizer.json`` is in the local Hub cache."""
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
    pieces = [tokenizer.id_to_token(i) for i in range(SERVED_BLANK)]
    special = {
        i
        for i, added in tokenizer.get_added_tokens_decoder().items()
        if added.special and i < SERVED_BLANK
    }
    return pieces, special


needs_served = pytest.mark.skipif(
    _served_vocabulary() is None, reason="the served tokenizer is not cached"
)


# ---------------------------------------------------------------------------
# The table, by the class rule of 4.3


# @spec PORT-SEG-002, REG-STATE-025
def test_the_synthetic_vocabulary_table():
    """On the session tests' synthetic vocabulary: the marks without and with
    a leading ``▁``, the multi-mark piece, the quote and the hyphen are in
    the table; ``¿`` (an opening mark), the apostrophe (not a mark), ``▁``,
    special tokens and content pieces are not."""
    ids = punctuation_blank_ids(PIECES, SPECIAL_IDS)
    assert {PIECES[i] for i in ids} == {".", ",", "?", "...", "▁.", "▁,", '"', "-"}
    for piece in ("¿", "'", "▁", "<unk>", "<en-US>", "<de-DE>", "▁hello", "你"):
        assert PIECES.index(piece) not in ids, piece


# @spec PORT-SEG-002, REG-STATE-025
def test_the_class_rule_on_edge_pieces():
    """Opening marks are ``¿``, ``¡`` and Unicode Ps and Pi; closing marks
    (Pe, Pf) and other marks are blank. A piece is punctuation only when,
    with a leading ``▁`` removed, every character is a mark of the set; the
    set comes only from non-special pieces without a leading ``▁``, and a
    special token is never punctuation."""
    pieces = [
        "<unk>",  # 0 special
        "¡",  # 1 opening
        "¿",  # 2 opening
        "(",  # 3 Ps: opening
        "«",  # 4 Pi: opening
        ")",  # 5 Pe
        "»",  # 6 Pf
        ".",  # 7
        ".,",  # 8 two marks
        "(.",  # 9 holds an opening mark
        "▁.",  # 10
        "▁",  # 11
        "'",  # 12 apostrophe
        "a.",  # 13 content
        "▁!",  # 14 '!' is in no piece without a leading ▁: not a mark
        "[x]",  # 15 skipped by NeMo's extraction
        "<b>",  # 16 not special, skipped by the extraction
        ",",  # 17 special below
        "▁a",  # 18 content
    ]
    ids = punctuation_blank_ids(pieces, special_ids=(0, 17))
    assert ids == (5, 6, 7, 8, 10)
    assert all(is_opening_mark(c) for c in "¡¿(«[{")
    assert not any(is_opening_mark(c) for c in ".,)»]}\"'-")


# @spec PORT-SEG-002, REG-STATE-025
@needs_served
def test_the_served_vocabulary_table():
    """On the served vocabulary the table holds 21 IDs, among them ``.``,
    ``,``, ``?``, ``!``, ``"``, ``-``, ``...`` and the ``▁``-led marks; ``¿``,
    the apostrophe, ``▁`` and every locale tag are counted, and no piece
    holds ``¡``. The IDs are the T1 replay's written-out set."""
    pieces, special = _served_vocabulary()
    ids = punctuation_blank_ids(pieces, special)
    assert {i: pieces[i] for i in ids} == SERVED_PUNCTUATION
    for piece in (".", ",", "?", "!", '"', "-", "...", "▁.", "▁,"):
        assert pieces.index(piece) in ids, piece
    for piece in ("¿", "'", "▁"):
        assert pieces.index(piece) not in ids, piece
    assert not special & set(ids)
    assert not any("¡" in pieces[i] for i in ids)


def _session_blank_ids(pieces, special) -> tuple[int, ...]:
    from vllm_nemotron_asr_streaming.session.vocabulary import PUNCT, Vocabulary

    vocab = Vocabulary.from_pieces(pieces, special_ids=special)
    return tuple(
        i
        for i in range(vocab.blank)
        if vocab.kinds[i] == PUNCT
        and not any(is_opening_mark(c) for c in vocab.pieces[i])
    )


# @spec PORT-SEG-002, REG-STATE-025
def test_the_table_agrees_with_the_session_label_classes():
    """The model's table is the session's punctuation labels (3.3, 4.3)
    without those holding an opening mark, on the synthetic vocabulary."""
    assert punctuation_blank_ids(PIECES, SPECIAL_IDS) == _session_blank_ids(
        PIECES, SPECIAL_IDS
    )


@needs_served
def test_the_served_table_agrees_with_the_session_label_classes():
    pieces, special = _served_vocabulary()
    assert punctuation_blank_ids(pieces, special) == _session_blank_ids(pieces, special)


# @spec REG-STATE-025
def test_the_table_tensor_and_its_digest():
    table = punctuation_table((3, 8), 10)
    assert table.dtype == torch.bool and tuple(table.shape) == (10,)
    assert table.nonzero().flatten().tolist() == [3, 8]
    with pytest.raises(ValueError, match="do not fit"):
        punctuation_table((10,), 10)
    digest = punctuation_table_digest((8, 3, 3), 10)
    assert digest == punctuation_table_digest((3, 8), 10)
    assert digest != punctuation_table_digest((3, 8), 11)
    assert digest != punctuation_table_digest((3,), 10)
    assert digest.startswith("sha256:") and len(digest) == 7 + 64


# ---------------------------------------------------------------------------
# The detector's label kinds, through both forms

W, P, P2, OPEN, S, X, A = 14, 3, 8, 6, 2, 1, 13
"""Synthetic IDs: a word, two punctuation labels without an opening mark
(``.``, ``▁.``), ``¿``, ``▁``, a special token (``<en-US>``) and the
apostrophe."""
SYNTHETIC = frozenset(punctuation_blank_ids(PIECES, SPECIAL_IDS))
TABLE = punctuation_table(SYNTHETIC, EOU + 1)


class Dual:
    """One stream through the host reference and the tensor form, one frame
    per unit, comparing decisions and books on every unit."""

    def __init__(self, window: int) -> None:
        self.policy = EndpointPolicy.window(window)
        self.host = EndpointBook()
        self.book = torch.zeros(1, 3, dtype=torch.int64)
        self.fired: list[int] = []
        self.segments: list[list[int]] = [[]]
        self.frame = 0

    def run(self, frames: list[list[int]]) -> Dual:
        for labels in frames:
            ref = observe_chunk(
                self.host, [labels], policy=self.policy, punctuation=SYNTHETIC
            )
            columns = torch.tensor([self.policy.columns()], dtype=torch.int64)
            step = observe_chunk_tensors(
                book=self.book,
                frame_emission_counts=torch.tensor([[len(labels)]], dtype=torch.int32),
                valid_frame_lengths=torch.tensor([1]),
                token_ids=torch.tensor(
                    [labels + [0] * (10 - len(labels))], dtype=torch.int32
                ),
                token_lengths=torch.tensor([len(labels)], dtype=torch.int32),
                final_tail=torch.tensor([False]),
                window_frames=columns[:, 0],
                min_blank_frames=columns[:, 1],
                mask=columns[:, 2],
                policy_table=policy_table(),
                punctuation_table=TABLE,
                eou_token_id=EOU,
                row_clean=torch.tensor([True]),
            )
            assert bool(step.is_eou[0]) == ref.is_eou, (self.frame, labels)
            assert step.book[0].tolist() == [
                ref.next_book.hist,
                ref.next_book.seen,
                int(ref.next_book.has_label),
            ], (self.frame, labels)
            self.host, self.book = ref.next_book, step.book
            self.segments[-1].extend(labels)
            if ref.is_eou:
                self.fired.append(self.frame)
                self.segments.append([])
            self.frame += 1
        return self


def _quiet(n: int) -> list[list[int]]:
    return [[] for _ in range(n)]


# @spec PORT-SEG-002
@pytest.mark.parametrize("mark", [P, P2])
def test_a_mark_only_frame_is_blank(mark):
    """Word, a mark two frames later, then silence: at ``T`` = 3 the EOU
    fires 3 frames after the word, the mark's frame among the blanks, and the
    mark stays in the closed segment."""
    stream = Dual(3).run([[W], [], [mark]] + _quiet(5))
    assert stream.fired == [3]
    assert stream.segments[0] == [W, mark]


# @spec PORT-SEG-002
def test_a_mark_sets_no_has_label():
    """Marks alone never open an utterance: no EOU fires however long the
    silence after them, at stream start or after an EOU."""
    assert Dual(2).run([[P], [P2, P]] + _quiet(12)).fired == []
    stream = Dual(2).run([[W]] + _quiet(3) + [[P]] + _quiet(12))
    assert stream.fired == [2]


# @spec PORT-SEG-002
@pytest.mark.parametrize(
    "label", [OPEN, S, X, A], ids=["opening", "space", "special", "apostrophe"]
)
def test_counted_kinds_fill_a_frame_and_set_has_label(label):
    """``¿``, ``▁``, a special token and the apostrophe count: after a word,
    one of them two frames later holds the EOU until ``T`` blank frames follow
    it; alone, it opens an utterance that closes."""
    assert Dual(3).run([[W], [], [label]] + _quiet(5)).fired == [5]
    assert Dual(3).run([[label]] + _quiet(5)).fired == [3]


# @spec PORT-SEG-002
@pytest.mark.parametrize("labels", [[W, P], [P, W], [P, P2, W], [OPEN, P]])
def test_a_frame_with_a_counted_label_and_marks_counts(labels):
    stream = Dual(2).run([labels] + _quiet(4))
    assert stream.fired == [2]
    assert stream.segments[0] == labels


# @spec PORT-SEG-002
def test_punctuation_ids_beyond_the_table_and_past_the_row_are_ignored():
    """A label ID outside the table counts (it is clamped into the table's
    last entry, the blank's), and the labels past the row's length are
    never read."""
    table = punctuation_table((3,), 5)
    columns = torch.tensor([EndpointPolicy.window(1).columns()], dtype=torch.int64)
    step = observe_chunk_tensors(
        book=torch.zeros(1, 3, dtype=torch.int64),
        frame_emission_counts=torch.tensor([[1, 1]], dtype=torch.int32),
        valid_frame_lengths=torch.tensor([2]),
        token_ids=torch.tensor([[3, 900, 7, 7]], dtype=torch.int32),
        token_lengths=torch.tensor([2], dtype=torch.int32),
        final_tail=torch.tensor([False]),
        window_frames=columns[:, 0],
        min_blank_frames=columns[:, 1],
        mask=columns[:, 2],
        policy_table=policy_table(),
        punctuation_table=table,
        eou_token_id=EOU,
        row_clean=torch.tensor([True]),
    )
    # Frame 0 holds only the mark (blank); frame 1 holds ID 900 (counted).
    assert step.book[0].tolist() == [0b10, 2, 1]


# @spec PORT-SEG-002
@pytest.mark.parametrize(
    "table",
    [
        torch.zeros(4, dtype=torch.int64),
        torch.zeros(0, dtype=torch.bool),
        torch.zeros(2, 2, dtype=torch.bool),
    ],
    ids=["int64", "empty", "matrix"],
)
def test_a_punctuation_table_of_another_kind_is_refused(table):
    columns = torch.tensor([EndpointPolicy.window(1).columns()], dtype=torch.int64)
    with pytest.raises(ValueError, match="punctuation table"):
        observe_chunk_tensors(
            book=torch.zeros(1, 3, dtype=torch.int64),
            frame_emission_counts=torch.zeros(1, 1, dtype=torch.int32),
            valid_frame_lengths=torch.ones(1, dtype=torch.int64),
            token_ids=torch.zeros(1, 2, dtype=torch.int32),
            token_lengths=torch.zeros(1, dtype=torch.int32),
            final_tail=torch.zeros(1, dtype=torch.bool),
            window_frames=columns[:, 0],
            min_blank_frames=columns[:, 1],
            mask=columns[:, 2],
            policy_table=policy_table(),
            punctuation_table=table,
            eou_token_id=EOU,
            row_clean=torch.ones(1, dtype=torch.bool),
        )


# @spec PORT-SEG-002
@pytest.mark.parametrize("frames", (1, 2, 4, 7, 14))
def test_the_table_changes_no_output_shape(frames):
    """Over the same random unit, the tensor form with the synthetic table
    and with a table that marks nothing returns tensors of the same shapes,
    dtypes and devices, and the same labels and values before the EOU
    column: the table changes only which rows fire and their books."""
    rng = random.Random(frames)
    rows = 8
    counts = torch.tensor(
        [[rng.randint(0, 2) for _ in range(frames)] for _ in range(rows)],
        dtype=torch.int32,
    )
    lengths = counts.sum(1).to(torch.int32)
    tokens = torch.zeros(rows, frames * 10, dtype=torch.int32)
    for r in range(rows):
        flat = [rng.choice((W, P, P2, OPEN, S, X)) for _ in range(int(lengths[r]))]
        tokens[r, : len(flat)] = torch.tensor(flat, dtype=torch.int32)
    values = torch.rand(rows, frames * 10, 2)
    columns = torch.tensor(
        [EndpointPolicy.window(1).columns()] * rows, dtype=torch.int64
    )
    common = dict(
        book=torch.tensor([[0, 64, 1]] * rows, dtype=torch.int64),
        frame_emission_counts=counts,
        valid_frame_lengths=torch.full((rows,), frames),
        token_ids=tokens,
        token_lengths=lengths,
        token_values=values,
        final_tail=torch.zeros(rows, dtype=torch.bool),
        window_frames=columns[:, 0],
        min_blank_frames=columns[:, 1],
        mask=columns[:, 2],
        policy_table=policy_table(),
        eou_token_id=EOU,
        row_clean=torch.ones(rows, dtype=torch.bool),
    )
    a14 = observe_chunk_tensors(punctuation_table=TABLE, **common)
    every = observe_chunk_tensors(
        punctuation_table=punctuation_table((), EOU + 1), **common
    )
    for name in (
        "book",
        "token_ids",
        "token_lengths",
        "is_eou",
        "overflow",
        "token_values",
    ):
        x, y = getattr(a14, name), getattr(every, name)
        assert (x.shape, x.dtype, x.device) == (y.shape, y.dtype, y.device), name
    for r in range(rows):
        n = int(lengths[r])
        assert torch.equal(a14.token_ids[r, :n], tokens[r, :n])
        assert torch.equal(every.token_ids[r, :n], tokens[r, :n])
        assert torch.equal(a14.token_values[r, :n], values[r, :n])
        assert torch.equal(every.token_values[r, :n], values[r, :n])
    assert not torch.equal(a14.book, every.book), "the table changed nothing"


# ---------------------------------------------------------------------------
# The model builds the table from the served tokenizer


def _punctuation_card(tmp_path: Path) -> Path:
    """A runnable synthetic card whose tokenizer holds punctuation pieces."""
    from support import card as card_module
    from support import model_harness as h
    from tokenizers import Tokenizer, models, pre_tokenizers

    card = h.write_runnable_card(tmp_path / "card")
    blank = card_module.BLANK
    vocab = {"<unk>": 0, "<en-US>": 1, "▁": 2, ".": 3, "▁,": 4, "¿": 5, "'": 6, ",": 7}
    while len(vocab) < blank:
        vocab[f"▁w{len(vocab)}"] = len(vocab)
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.add_special_tokens(["<unk>", "<en-US>", "<pad>", "<blank>"])
    tokenizer.save(str(card / "tokenizer.json"))
    return card


# @spec PORT-SEG-002, REG-STATE-025
def test_the_model_builds_the_table_from_the_served_tokenizer(tmp_path, caplog):
    """The model reads the served tokenizer once when it is constructed and
    keeps the table as a non-persistent bool buffer over every decode ID, the
    blank included, on the model's device; it logs the table's digest."""
    from support import model_harness as h

    from vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr import (
        read_label_vocabulary,
    )

    card = _punctuation_card(tmp_path)
    vllm_config = h.build_vllm_config(card, max_num_seqs=1)
    pieces, special = read_label_vocabulary(vllm_config.model_config, 40)
    assert pieces[:7] == ["<unk>", "<en-US>", "▁", ".", "▁,", "¿", "'"]
    assert special == {0, 1}
    with caplog.at_level(logging.INFO):
        model = h.build_model(vllm_config)
    core = model.core
    table = core.endpoint_punctuation_table
    assert table.dtype == torch.bool and tuple(table.shape) == (core.blank_id + 1,)
    assert table.nonzero().flatten().tolist() == [3, 4, 7]
    assert core.endpoint_punctuation_ids == (3, 4, 7)
    assert core.endpoint_punctuation_digest == punctuation_table_digest(
        (3, 4, 7), core.blank_id + 1
    )
    assert "endpoint_punctuation_table" not in core.state_dict()
    assert any(
        core.endpoint_punctuation_digest in record.getMessage()
        for record in caplog.records
    )


# @spec REG-STATE-025
def test_a_tokenizer_without_tokenizer_json_is_refused(tmp_path):
    from support import model_harness as h

    from vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr import (
        read_label_vocabulary,
    )

    card = h.write_runnable_card(tmp_path / "card")
    vllm_config = h.build_vllm_config(card, max_num_seqs=1)
    (card / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="tokenizer.json"):
        read_label_vocabulary(vllm_config.model_config, 40)


# @spec REG-STATE-025
def test_the_model_refuses_a_tokenizer_without_tokenizer_json(tmp_path):
    """Model construction reads the served tokenizer, so a card without
    ``tokenizer.json`` fails when the model is built, not at the first
    step."""
    from support import model_harness as h

    card = h.write_runnable_card(tmp_path / "card")
    vllm_config = h.build_vllm_config(card, max_num_seqs=1)
    (card / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="tokenizer.json"):
        h.build_model(vllm_config)


# @spec REG-STATE-025
def test_a_tokenizer_with_fewer_pieces_than_blank_is_refused(tmp_path):
    """A ``tokenizer.json`` whose pieces end before ``blank`` leaves label
    IDs without a piece, so the table cannot classify them."""
    from support import card as card_module
    from support import model_harness as h
    from tokenizers import Tokenizer, models

    from vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr import (
        read_label_vocabulary,
    )

    card = h.write_runnable_card(tmp_path / "card")
    vllm_config = h.build_vllm_config(card, max_num_seqs=1)
    short = Tokenizer(
        models.BPE(vocab={"<unk>": 0, "▁": 1, ".": 2}, merges=[], unk_token="<unk>")
    )
    short.save(str(card / "tokenizer.json"))
    with pytest.raises(ValueError, match="fewer than"):
        read_label_vocabulary(vllm_config.model_config, card_module.BLANK)


def test_the_geometry_manifest_names_the_counted_labels():
    from vllm_nemotron_asr_streaming.nemotron_asr.configuration_nemotron_asr import (
        NemotronASRConfig,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        author_geometry_manifest,
    )

    endpoint = author_geometry_manifest(NemotronASRConfig())["endpoint"]
    assert endpoint["counted_labels"] == "all-but-punctuation-without-opening-mark"
    assert json.dumps(endpoint)  # canonical JSON input stays plain data
