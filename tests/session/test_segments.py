# SPDX-License-Identifier: Apache-2.0
"""Segments, cleanup and words from scripted labels (utterance finals design,
oracles T4, T10, T12 (b) and the session's part of T13).

These tests drive the session's ``Segmenter`` directly with scripted
``token_ids`` and ``token_values`` rows over the served tokenizer
(``nvidia/nemotron-3.5-asr-streaming-0.6b`` at ``ea30d66d``, read from the
local Hugging Face cache; the tests skip without it). The lease-level rules
(padding, origin, options, engine binding) are in ``test_finals``.
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from support.finals import (
    SERVED_BLANK,
    D,
    blank_id,
    check_words,
    eou_id,
    is_served,
    piece_id,
    rows,
    segmenter,
    served,
    unit,
)
from support.vocab import LONG, make_vocabulary

from vllm_nemotron_asr_streaming.session.segments import (
    MIN_CONFIDENCE,
    ReportRejected,
    Segmenter,
    UnitFrames,
)
from vllm_nemotron_asr_streaming.session.vocabulary import (
    BYTE_FALLBACK_REFUSAL,
    PUNCT,
    SPACE,
    SPECIAL,
    TokenizerRefused,
    Vocabulary,
)

LOCALE_TAG = "<en-US>"


@pytest.fixture(autouse=True, params=["synthetic", "served"])
def backend(request, layout):
    """Every rule runs on the synthetic vocabulary (``support.vocab``, always
    present) and on the served tokenizer (skipped when it is not cached)."""
    from support import finals

    finals.use_backend(layout if request.param == "synthetic" else None)
    yield request.param
    finals.use_backend(None)


def served_only():
    if not is_served():
        pytest.skip("a served-tokenizer check")


def L(*pieces: str, frame: float = 0, conf: float = 0.5):
    """Labels of ``pieces``, all on ``frame`` with ``conf``."""
    return [(p, frame, conf) for p in pieces]


def at(*pairs):
    """Labels from ``(piece, frame)`` pairs, confidence 0.5."""
    return [(p, f, 0.5) for p, f in pairs]


# ------------------------------------------------------------ tokenizer


# @spec SESS-TOK-001
def test_the_served_tokenizer_passes_the_precondition():
    served_only()
    _, vocab = served()
    assert vocab.blank == SERVED_BLANK
    assert vocab.kind(piece_id(LOCALE_TAG)) == SPECIAL
    assert vocab.kind(piece_id("<unk>")) == SPECIAL
    assert vocab.kind(piece_id("▁")) == SPACE
    assert vocab.kind(piece_id("...")) == PUNCT
    assert vocab.kind(piece_id("▁.")) == PUNCT
    assert vocab.kind(eou_id()) is None


# @spec SESS-TOK-001
def test_the_apostrophe_is_not_punctuation():
    _, vocab = served()
    assert "'" not in vocab.marks
    assert {".", ",", "?", "¿", '"', "-"} <= vocab.marks


# @spec SESS-TOK-001
def test_a_tokenizer_with_a_byte_piece_is_refused():
    """T12 (b): one ``<0x80>`` piece refuses the tokenizer."""
    pieces = ["<unk>", "▁a", "<0x80>", "b"]
    with pytest.raises(TokenizerRefused, match=BYTE_FALLBACK_REFUSAL):
        Vocabulary.from_pieces(pieces, special_ids=[0])


# @spec SESS-TOK-001
def test_a_piece_that_decodes_to_a_replacement_character_is_refused():
    pieces = ["<unk>", "▁a", "�"]
    with pytest.raises(TokenizerRefused, match=BYTE_FALLBACK_REFUSAL):
        Vocabulary.from_pieces(pieces, special_ids=[0])


# @spec SESS-TOK-001
def test_the_served_tokenizer_read_through_a_hugging_face_wrapper():
    served_only()
    tokenizer, vocab = served()
    from types import SimpleNamespace

    wrapped = SimpleNamespace(backend_tokenizer=tokenizer, all_special_ids=[0])
    again = Vocabulary.from_tokenizer(wrapped, blank=SERVED_BLANK)
    assert again.kinds == vocab.kinds and again.lead == vocab.lead


# ----------------------------------------------------------------- text


# @spec SESS-TXT-001, SESS-SEG-012
def test_text_is_the_tokenizers_decoding_and_keeps_its_spacing():
    """Q11: the space before a ``▁``-initial mark stays in the text; words
    drop it."""
    seg = segmenter(words=True)
    tokenizer, _ = served()
    labels = L("你", "好", "▁.")
    unit(seg, labels)
    report = seg.terminal()
    assert report.text == tokenizer.decode([piece_id(p) for p, _, _ in labels])
    assert report.text == "你好 ."
    assert [w.word for w in report.words] == ["你", "好."]
    check_words(report)


# @spec SESS-WORD-003, SESS-SEG-017
@pytest.mark.parametrize("cleanup, text", [(False, "你  好"), (True, "你 好")])
def test_cjk_pieces_separated_by_bare_spaces_are_two_words(cleanup, text):
    """T10: ``你 ▁ ▁ 好`` keeps both spaces without cleanup and one with it
    (W1); the words are the same."""
    seg = segmenter(words=True, cleanup=cleanup)
    unit(seg, L("你", "▁", "▁", "好"))
    report = seg.terminal()
    assert report.text == text
    assert [w.word for w in report.words] == ["你", "好"]
    check_words(report)


# @spec SESS-SEG-012
def test_finals_after_the_first_keep_their_leading_space_and_concatenate():
    """N3: the stream's first final has no leading space; every later final
    keeps the ``▁`` of its first label, and a continuation piece has
    none, so the finals concatenate into the transcript."""
    seg = segmenter()
    (interim,) = unit(seg, L("▁we"))
    assert interim.text == "we"
    (first,) = unit(seg, L("▁go"), eou=True)
    assert first.text == "we go"
    (interim,) = unit(seg, L(LOCALE_TAG, "ing"))
    assert interim.text == "ing"
    (second,) = unit(seg, L("▁it"), eou=True)
    assert second.text == "ing it"
    (third,) = unit(seg, L(LOCALE_TAG, "▁", "2", "0"), eou=True)
    assert third.text == " 20"
    (interim,) = unit(seg, L("▁to"))
    assert interim.text == " to", "after a final, interims keep the space too"
    fourth = seg.terminal()
    assert "".join(r.text for r in (first, second, third, fourth)) == (
        "we going it 20 to"
    )


# @spec SESS-SEG-012
def test_an_empty_final_does_not_end_the_first_finals_rule():
    seg = segmenter()
    unit(seg, L("▁"))
    assert seg.force().text == ""
    (first,) = unit(seg, L("▁we"), eou=True)
    assert first.text == "we"


# @spec SESS-SEG-012
def test_without_leading_space_every_report_loses_its_leading_spaces():
    seg = segmenter(leading_space=False)
    (first,) = unit(seg, L("▁we"), eou=True)
    (interim,) = unit(seg, L("▁", "▁", "2"))
    assert (first.text, interim.text) == ("we", "2")
    (second,) = unit(seg, L("▁go"), eou=True)
    assert second.text == "2 go"


# ------------------------------------------------------------- reports


# @spec SESS-SEG-002, SESS-SEG-004
def test_reports_generations_and_processed_samples():
    seg = segmenter()
    assert unit(seg, L("▁"), n_u=1) == [], "whitespace only: no report"
    # The first final loses one leading space: the bare ``▁``'s.
    assert unit(seg, L("▁we"), n_u=1)[0].text == " we"
    (again,) = unit(seg, n_u=1)
    assert again.text == " we", "a report for every unit, changed or not"
    assert again.processed_samples == 3 * 1280
    (closed,) = unit(seg, L("▁go"), eou=True, n_u=1)
    assert (closed.generation, closed.reason, closed.text) == (0, "model", " we go")
    assert closed.processed_samples == 4 * 1280
    (open_,) = unit(seg, L("▁to"), n_u=2, real=640, padded_b=1)
    assert open_.generation == 1 and open_.reason is None
    assert open_.processed_samples == 4 * 1280 + 640, "O counts real samples"


# @spec SESS-SEG-004
def test_an_empty_report_reads_no_row_and_advances_the_origin():
    seg = segmenter()
    seg.take([], np.empty((0, 2), np.float32), UnitFrames(n_u=4, real_samples=5120))
    assert seg.processed_samples == 4 * 1280


# @spec SESS-SEG-005, SESS-SEG-006
@pytest.mark.parametrize("pieces", [(LOCALE_TAG, LOCALE_TAG), ("▁", "▁")])
def test_an_empty_segments_model_boundary_is_dropped_and_its_labels_stay(pieces):
    """A segment of locale tags only, or of ``▁`` labels only (text " "), is
    empty: its model boundary is dropped, the labels stay, and a forced
    report of it is empty."""
    seg = segmenter(words=True)
    assert unit(seg, L(*pieces), eou=True) == []
    assert seg.generation == 0
    (closed,) = unit(seg, L("2"), eou=True)
    expected = " 2" if pieces[0] == "▁" else "2"
    assert closed.text == expected and closed.generation == 0
    unit(seg, L(*pieces))
    forced = seg.force()
    assert (forced.reason, forced.text, forced.words) == ("forced", "", ())
    assert forced.generation == 1 and seg.generation == 2


# @spec SESS-SEG-005, SESS-SEG-016
def test_seg_transparent_with_a_whitespace_only_stretch():
    """Cleanup off, no forced EOU: the joined segment texts equal the
    decoding of the unsegmented labels, up to trailing whitespace."""
    script = [
        (L("▁we", "▁go"), True),
        (L("▁"), True),
        (L("▁", "▁"), True),
        (L("▁to", "▁work", "ing"), True),
        (L("▁"), False),
        (L(".", "▁it"), True),
    ]
    tokenizer, _ = served()
    seg = segmenter()
    texts = []
    for labels, eou in script:
        for r in unit(seg, labels, eou=eou):
            if r.reason is not None:
                texts.append(r.text)
    texts.append(seg.terminal().text)
    joined = "".join(texts)
    everything = [piece_id(p) for labels, _ in script for p, _, _ in labels]
    assert joined.rstrip() == tokenizer.decode(everything).rstrip()


# @spec SESS-SEG-004
def test_a_padded_unit_keeps_labels_before_b_and_ignores_the_eou():
    seg = segmenter(words=True)
    seg.processed_samples = 30 * 1280
    labels = at(("▁we", 0), ("▁go", 1), (LOCALE_TAG, 2), ("▁to", 2), ("▁it", 5))
    reports = unit(seg, labels, eou=True, n_u=14, real=1500, padded_b=2)
    assert [r.text for r in reports] == ["we go"]
    assert seg.processed_samples == 30 * 1280 + 1500, "O advances by m, not b"
    forced = seg.force()
    assert forced.text == "we go"
    assert [(w.start_ms, w.end_ms) for w in forced.words] == [
        (30 * D,) * 2,
        (31 * D,) * 2,
    ]
    # The next unit's frame 0 is floor(O / s) = 31: the real audio's frame,
    # not b = 32, so forced EOUs never push times ahead of the audio.
    unit(seg, at(("▁to", 0)), n_u=2)
    (word,) = seg.terminal().words
    assert word.start_ms == 31 * D


# @spec SESS-SEG-008
def test_the_final_tail_never_closes_a_model_segment():
    seg = segmenter()
    assert unit(seg, L("▁we"), eou=True, final_tail=True, n_u=2) == []
    report = seg.terminal()
    assert (report.reason, report.text, report.generation) == ("terminal", "we", 0)


# ----------------------------------------------------------- the check


# @spec SESS-SEG-003
@pytest.mark.parametrize(
    "case", ["mismatch", "non-integral", "negative", "at n_u", "nan", "missing"]
)
def test_a_report_that_breaks_the_label_contract_fails(case):
    seg = segmenter()
    ids, values = rows(L("▁we"))
    if case == "mismatch":
        values = values[:0]
    elif case == "non-integral":
        values[0, 1] = 1.5
    elif case == "negative":
        values[0, 1] = -1
    elif case == "at n_u":
        values[0, 1] = 14
    elif case == "nan":
        values[0, 1] = np.nan
    elif case == "missing":
        values = None
    with pytest.raises(ReportRejected) as raised:
        seg.take(ids, values, UnitFrames(n_u=14, real_samples=0))
    assert raised.value.reason == "abnormal_end"


# @spec SESS-SEG-003
def test_a_control_row_is_not_checked():
    seg = segmenter()
    ids, values = rows(L("▁we"), eou=True)
    assert values[-1].tolist() == [0.0, -1.0]
    (report,) = seg.take(ids, values, UnitFrames(n_u=1, real_samples=0))
    assert report.reason == "model"


# --------------------------------------------------------------- limits


# @spec SESS-TXT-004
def test_a_segment_past_one_mebibyte_of_text_fails_and_a_new_segment_starts_at_zero():
    vocab = make_vocabulary(40)
    seg = Segmenter(vocab, eou_id=43, frame_ms=D)
    for _ in range(2):
        seg.take([LONG] * 16, np.zeros((16, 2), np.float32), UnitFrames(1, 0))
        seg.take([43], np.array([[0, -1]], np.float32), UnitFrames(1, 0))
    with pytest.raises(ReportRejected) as raised:
        seg.take([LONG] * 17, np.zeros((17, 2), np.float32), UnitFrames(1, 0))
    assert raised.value.reason == "output_capacity"


# @spec SESS-TXT-004
@pytest.mark.parametrize("leading_space", [True, False])
@pytest.mark.parametrize("spoken", [False, True])
def test_the_text_limit_counts_every_label_with_its_leading_space(
    leading_space, spoken
):
    """16 long pieces store exactly 1 MiB; one more byte fails, whatever the
    stream's ``leading_space`` and whether a final with text came first."""
    vocab = make_vocabulary(40)
    seg = Segmenter(vocab, eou_id=43, frame_ms=D, leading_space=leading_space)
    if spoken:
        (first,) = seg.take(
            [30, 43], np.array([[0.5, 0], [0, -1]], np.float32), UnitFrames(1, 0)
        )
        assert first.text == "we"
    seg.take([LONG] * 16, np.zeros((16, 2), np.float32), UnitFrames(1, 0))
    with pytest.raises(ReportRejected) as raised:
        seg.take([3], np.array([[0.5, 0]], np.float32), UnitFrames(1, 0))
    assert raised.value.reason == "output_capacity"


# @spec SESS-SEG-011
def test_a_segment_past_the_label_limit_fails():
    vocab = make_vocabulary(40)
    seg = Segmenter(vocab, eou_id=43, frame_ms=D, label_limit=300)
    tags = np.zeros((140, 2), np.float32)
    seg.take([1] * 140, tags, UnitFrames(1, 0))
    seg.take([1] * 140, tags, UnitFrames(1, 0))
    with pytest.raises(ReportRejected) as raised:
        seg.take([1] * 140, tags, UnitFrames(1, 0))
    assert raised.value.reason == "output_capacity"


# @spec SESS-SEG-011
def test_the_label_limit_is_one_mebi_labels_text_and_special_together():
    from vllm_nemotron_asr_streaming.session.segments import (
        SEGMENT_LABEL_LIMIT,
        SEGMENT_TEXT_LIMIT_BYTES,
    )

    assert SEGMENT_LABEL_LIMIT == 1_048_576
    assert SEGMENT_TEXT_LIMIT_BYTES == 1 << 20


# -------------------------------------------------------------- cleanup


def texts_of(reports):
    return [r.text for r in reports]


# @spec SESS-SEG-009
def test_cleanup_off_keeps_every_text_label():
    seg = segmenter()
    unit(seg, L(".", "▁", ".", "▁", "2", "0", "?", "?", "▁,"))
    assert seg.terminal().text == ". . 20?? ,"


# @spec SESS-SEG-009
def test_c_lead_removes_leading_marks_and_their_spaces():
    """``▁ . ▁ 2 0`` becomes ``▁ 2 0``: text "20", one word "20"."""
    seg = segmenter(cleanup=True, words=True)
    reports = unit(seg, L("▁", ".", "▁", "2", "0"))
    assert texts_of(reports) == ["20"]
    final = seg.terminal()
    assert final.text == "20"
    assert [w.word for w in final.words] == ["20"]


# @spec SESS-SEG-009
def test_c_lead_keeps_the_space_that_starts_the_first_word():
    seg = segmenter(cleanup=True, words=True)
    unit(seg, L("▁", "2", "0"))
    final = seg.terminal()
    assert final.text == "20"
    assert [w.word for w in final.words] == ["20"]


# @spec SESS-SEG-009
def test_c_lead_applies_after_each_boundary_and_ignores_locale_tags():
    seg = segmenter(cleanup=True)
    unit(seg, L("▁we", "?"), eou=True)
    (report,) = unit(seg, L(LOCALE_TAG, ".", "▁", ",", "▁go"))
    assert report.text == " go"


# @spec SESS-SEG-009
@pytest.mark.parametrize("spoken", [False, True])
def test_c_lead_removes_every_space_before_a_removed_mark(spoken):
    """A15: ``? ▁ <es-US> ▁ ¿ P or`` reads ``Por``. Every ``▁`` label before
    the last removed leading mark goes, not only the one directly before
    it; the locale tag stays for the frame move."""
    seg = segmenter(cleanup=True, words=True)
    if spoken:
        unit(seg, L("▁we"), eou=True)
    reports = unit(
        seg,
        at(("?", 1), ("▁", 2), (LOCALE_TAG, 3), ("▁", 4), ("¿", 5), ("ing", 6)),
    )
    assert texts_of(reports) == ["ing"]
    assert piece_id(LOCALE_TAG) in seg._segment.ids
    final = seg.terminal()
    assert final.text == "ing"
    assert [w.word for w in final.words] == ["ing"]


# @spec SESS-SEG-009
def test_c_lead_keeps_a_space_after_the_last_removed_mark():
    """``, ▁ no`` reads `` no`` after the stream's first final."""
    seg = segmenter(cleanup=True)
    unit(seg, L("▁we"), eou=True)
    (report,) = unit(seg, L(",", "▁", "ing"))
    assert report.text == " ing"


# @spec SESS-SEG-010
def test_c_run_keeps_one_label_of_adjacent_marks():
    seg = segmenter(cleanup=True)
    unit(seg, L("▁we", ".", ","))
    assert seg.terminal().text == "we."


# @spec SESS-SEG-010
@pytest.mark.parametrize(
    "pieces, first, last",
    [
        (("?", "▁", "¿", "ing"), "we? ing", "we ¿ing"),
        # W1 collapses the spaces the run keeps.
        ((".", "▁", ",", "▁", "▁go"), "we. go", "we , go"),
        ((".", "▁,", "▁go"), "we. go", "we , go"),
        (("...", "▁go"), "we... go", "we... go"),
    ],
)
def test_a_run_spans_bare_spaces_and_keeps_them(pieces, first, last):
    """N7: a run is a mark and the marks and ``▁`` labels after it, up to
    the next content label; it keeps one mark, whole, and every ``▁``
    label (``, ▁ ¿ cómo`` reads ``, cómo``)."""
    for keep, text in (("first", first), ("last", last)):
        seg = segmenter(cleanup=True, run_keep=keep)
        unit(seg, L("▁we", *pieces))
        assert seg.terminal().text == text, keep


# @spec SESS-SEG-010
def test_a_content_label_ends_the_run():
    seg = segmenter(cleanup=True)
    unit(seg, L("▁we", ".", "▁go", ",", "▁", "?"))
    # W2: the closed report drops the trailing ``▁``.
    assert seg.terminal().text == "we. go,"


# @spec SESS-SEG-010
@pytest.mark.parametrize("keep, text", [("first", "we?"), ("last", "we.")])
def test_punct_run_keep_selects_the_label_of_a_run(keep, text):
    seg = segmenter(cleanup=True, run_keep=keep)
    unit(seg, L("▁we", "?", "."))
    assert seg.terminal().text == text


# @spec SESS-SEG-010
@pytest.mark.parametrize("keep", ["first", "last"])
@pytest.mark.parametrize("boundary", ["model", "forced"])
def test_a_final_is_never_revised_by_a_mark_after_its_boundary(keep, boundary):
    seg = segmenter(cleanup=True, run_keep=keep)
    if boundary == "model":
        (first,) = unit(seg, L("▁we", "?"), eou=True)
    else:
        unit(seg, L("▁we", "?"))
        first = seg.force()
    assert first.text == "we?"
    assert unit(seg, L(".")) == []
    final = seg.terminal()
    assert final.text == "" and final.generation == 1


# @spec SESS-SEG-010
@pytest.mark.parametrize("keep", ["first"])
def test_interims_are_prefix_stable(keep):
    """Under ``first`` cleanup only drops arriving labels, so interims grow
    by appending; under ``last`` they may change (A12, the next test)."""
    seg = segmenter(cleanup=True, run_keep=keep)
    script = [
        L("▁we", "?"),
        L(".", "▁go"),
        L(",", "▁to", "...", "?"),
        L(LOCALE_TAG, "▁", "▁work"),
    ]
    seen = []
    for labels in script:
        seen += texts_of(unit(seg, labels))
    seen.append(seg.terminal().text)
    for earlier, later in zip(seen, seen[1:]):
        assert later.startswith(earlier), (earlier, later)


# @spec SESS-SEG-002, SESS-SEG-010
def test_under_last_an_interim_shows_the_runs_latest_mark():
    """A12: the next interim replaces the run's mark; the final keeps the
    run's last mark and is never revised."""
    seg = segmenter(cleanup=True, run_keep="last")
    (one,) = unit(seg, L("▁we", "?"))
    (two,) = unit(seg, L("▁", "."))
    assert (one.text, two.text) == ("we?", "we .")
    (final,) = unit(seg, L("▁go"), eou=True)
    assert final.text == "we . go"


# @spec SESS-SEG-010, SESS-WORD-001, SESS-WORD-005
@pytest.mark.parametrize(
    "keep, text, word, mean",
    [
        # The ``▁`` before ``▁go`` is a word of its own, empty, so dropped;
        # W1 collapses the text's two spaces.
        ("first", "we? go", "we?", (0.2 + 0.9) / 2),
        ("last", "we . go", "we.", (0.2 + 0.0 + 0.4) / 3),
    ],
)
def test_a_run_survivor_carries_its_own_frame_and_confidence(keep, text, word, mean):
    """The run ``? ▁ <tag> .`` keeps one mark, the ``▁`` and the tag: the
    removed mark leaves text, words, times and the mean, whichever mark
    survives."""
    seg = segmenter(cleanup=True, run_keep=keep, words=True)
    unit(
        seg,
        [
            ("▁we", 1, 0.2),
            ("?", 2, 0.9),
            ("▁", 3, 0.0),
            (LOCALE_TAG, 4, 0.0),
            (".", 5, 0.4),
            ("▁go", 6, 0.6),
        ],
    )
    final = seg.terminal()
    assert final.text == text
    first, second = final.words
    assert (first.word, first.start_ms, first.end_ms) == (word, 1 * D, 1 * D)
    assert first.confidence == pytest.approx(mean)
    assert (second.word, second.start_ms) == ("go", 6 * D)
    assert second.confidence == pytest.approx(0.6)
    check_words(final)


# @spec SESS-SEG-010, SESS-WORD-003
def test_under_last_the_words_follow_the_replaced_mark():
    """``▁we . ▁ <tag> , ▁go`` under ``last``: the ``,`` replaces the ``.``
    two text labels back, and the words read ``we,`` and ``go``."""
    seg = segmenter(cleanup=True, run_keep="last", words=True)
    unit(seg, L("▁we", ".", "▁", LOCALE_TAG, ",", "▁go"))
    final = seg.terminal()
    assert final.text == "we , go"
    assert [w.word for w in final.words] == ["we,", "go"]
    check_words(final)


# @spec SESS-SEG-010, SESS-WORD-005
def test_a_removed_label_is_absent_from_text_times_and_the_mean():
    seg = segmenter(cleanup=True, words=True)
    labels = [("▁we", 1, 0.2), (".", 9, 0.0), (",", 9, 1.0), ("▁go", 3, 0.6)]
    unit(seg, labels)
    final = seg.terminal()
    assert final.text == "we. go"
    first, second = final.words
    assert first.word == "we." and first.end_ms == 1 * D
    assert first.confidence == pytest.approx((0.2 + 0.0) / 2)
    assert second.word == "go"


# ---------------------------------------------------------------- strip


def synthetic_only():
    if is_served():
        pytest.skip("uses the synthetic vocabulary's upper-case pieces")


# @spec SESS-SEG-015
def test_strip_removes_every_mark_and_lowercases_text_and_words():
    synthetic_only()
    seg = segmenter(strip=True, cleanup=True, words=True)
    (interim,) = unit(seg, L(".", "▁ΟΣ", ".", "▁go", "?", "¿"))
    assert interim.text == "ος go"
    final = seg.terminal()
    assert final.text == "ος go"
    assert [w.word for w in final.words] == ["ος", "go"]


# @spec SESS-SEG-002, SESS-SEG-015
def test_strip_lowercases_the_whole_string_so_an_interim_may_change():
    """A12: ``ΟΣ`` reads ``ος`` (final sigma), then ``ΟΣΑ`` reads ``οσα``."""
    synthetic_only()
    seg = segmenter(strip=True, words=True)
    (one,) = unit(seg, L("▁ΟΣ"))
    (two,) = unit(seg, L("Α"))
    assert (one.text, two.text) == ("ος", "οσα")
    final = seg.terminal()
    assert final.text == "οσα"
    assert [w.word for w in final.words] == ["οσα"], "the word is lowered whole"


# @spec SESS-SEG-015, SESS-WORD-005
def test_a_stripped_spaced_mark_leaves_a_separator_with_the_next_labels_frame():
    seg = segmenter(strip=True, words=True)
    unit(seg, [("▁we", 1, 0.2), ("▁.", 3, 0.9), ("2", 5, 0.4)])
    final = seg.terminal()
    assert final.text == "we 2"
    assert [(w.word, w.start_ms, w.end_ms) for w in final.words] == [
        ("we", 1 * D, 1 * D),
        ("2", 5 * D, 5 * D),
    ]
    assert final.words[1].confidence == pytest.approx(0.4), "no confidence"


# @spec SESS-SEG-015
@pytest.mark.parametrize(
    "script, text",
    [
        # The next kept label begins with ``▁``: no separator.
        ([L("▁we", "▁.", "▁go")], "we go"),
        # A ``▁`` label already ends the kept text: no flag, no double space.
        ([L("▁we", "▁", "▁.", "2")], "we 2"),
        # A mark without ``▁`` leaves no separator.
        ([L("▁we", ".", "ing")], "weing"),
        # ... and does not clear one already pending.
        ([L("▁we", "▁.", ",", "ing")], "we ing"),
        # The flag waits across reports of the segment; a locale tag does not
        # take it.
        ([L("▁we", "▁,"), L(LOCALE_TAG), L("ing")], "we ing"),
    ],
)
def test_the_separator_rule(script, text):
    seg = segmenter(strip=True)
    for labels in script:
        unit(seg, labels)
    assert seg.terminal().text == text


# @spec SESS-SEG-015
def test_a_boundary_clears_the_pending_separator():
    seg = segmenter(strip=True)
    (first,) = unit(seg, L("▁we", "▁."), eou=True)
    (second,) = unit(seg, L("ing"), eou=True)
    assert (first.text, second.text) == ("we", "ing")


# @spec SESS-SEG-015
@pytest.mark.parametrize("seed", range(10))
def test_strip_leaves_no_mark_and_no_double_space_from_a_separator(seed):
    rng = random.Random(seed)
    _, vocab = served()
    seg = segmenter(strip=True, cleanup=True, words=True)
    finals = []
    for _ in range(40):
        labels = [
            (rng.choice(PROPERTY_PIECES), 0, 0.5) for _ in range(rng.randrange(6))
        ]
        finals += [
            r for r in unit(seg, labels, eou=rng.random() < 0.2, n_u=1) if r.reason
        ]
        stored = [t for t in seg._segment.ids if vocab.kind(t) != SPECIAL]
        assert all(vocab.kind(t) != PUNCT for t in stored)
    finals.append(seg.terminal())
    for report in finals:
        check_words(report)
        assert report.text == report.text.lower()


# ----------------------------------------------------------- frame move


def moved(seg, labels, eou=False):
    unit(seg, labels, eou=eou)
    report = seg.terminal() if not eou else None
    return report


# @spec SESS-WORD-001
def test_frame_move_content_space_tag_content():
    """content, ▁, locale tag, content at frames [1, 5, 6, 7]: the run of
    ``▁`` and the tag takes frame 1, then the tag is discarded."""
    seg = segmenter(words=True)
    unit(seg, at(("▁we", 1), ("▁", 5), (LOCALE_TAG, 6), ("ing", 7)))
    assert seg._moved_frames() == [1, 1, 1, 7]


# @spec SESS-WORD-001
@pytest.mark.parametrize(
    "labels, expected",
    [
        # A space before, inside and after a run of marks.
        ([("▁we", 2), ("▁", 4), (".", 5), ("▁go", 6)], [2, 2, 2, 6]),
        ([("▁we", 2), (".", 4), ("▁", 5), (",", 5), ("▁go", 6)], [2, 2, 2, 2, 6]),
        ([("▁we", 2), (".", 4), ("▁", 5), ("▁go", 6)], [2, 2, 5, 6]),
        # A mark after a locale tag.
        ([("▁we", 2), (LOCALE_TAG, 3), (".", 4), ("▁go", 6)], [2, 2, 2, 6]),
        # A run of spaces alone is not moved.
        ([("▁we", 2), ("▁", 4), ("▁", 5), ("2", 6)], [2, 4, 5, 6]),
        # Every label movable: frames stay.
        ([(".", 3), ("▁", 4), (",", 5)], [3, 4, 5]),
        # A run at the stream's start takes 0.
        ([(".", 3), ("▁go", 6)], [0, 6]),
    ],
)
def test_frame_move_branches(labels, expected):
    seg = segmenter(words=True)
    unit(seg, at(*labels))
    assert seg._moved_frames() == expected


# @spec SESS-WORD-001
def test_a_run_that_opens_a_later_segment_takes_the_last_non_space_frame():
    seg = segmenter(words=True)
    (first,) = unit(seg, at(("▁we", 2), ("▁go", 4), ("▁", 6)), eou=True)
    assert first.words[-1].end_ms == 4 * D
    seg.processed_samples = 20 * 1280
    unit(seg, at((".", 1), ("▁to", 3)))
    final = seg.terminal()
    assert [(w.word, w.start_ms, w.end_ms) for w in final.words] == [
        (".", 4 * D, 4 * D),
        ("to", 23 * D, 23 * D),
    ]


# ---------------------------------------------------------------- words


# @spec SESS-WORD-003, SESS-WORD-004
def test_word_times_are_first_and_last_label_frames_times_d():
    seg = segmenter(words=True)
    seg.processed_samples = 7 * 1280
    unit(seg, at(("▁to", 0), ("▁work", 2), ("ing", 5), (".", 9), ("▁it", 11)))
    final = seg.terminal()
    assert [(w.word, w.start_ms, w.end_ms) for w in final.words] == [
        ("to", 7 * D, 7 * D),
        ("working.", 9 * D, 12 * D),
        ("it", 18 * D, 18 * D),
    ]
    check_words(final)


# @spec SESS-WORD-003
def test_a_segment_that_begins_with_a_continuation_piece():
    seg = segmenter(words=True)
    unit(seg, L("ing", "▁it"))
    assert [w.word for w in seg.terminal().words] == ["ing", "it"]


# @spec SESS-WORD-003
def test_a_mark_with_no_word_before_it_is_a_word():
    seg = segmenter(words=True)
    unit(seg, L(".", "▁it"))
    assert [w.word for w in seg.terminal().words] == [".", "it"]


# @spec SESS-WORD-005
@pytest.mark.parametrize(
    "confidences, expected",
    [((0.0, 0.0), 1.17549435e-38), ((1.0, 1.0), 1.0), ((0.2, 0.4), 0.3)],
)
def test_word_confidence_is_the_clamped_mean(confidences, expected):
    seg = segmenter(words=True)
    unit(seg, [("▁work", 0, confidences[0]), ("ing", 1, confidences[1])])
    (word,) = seg.terminal().words
    assert word.confidence == pytest.approx(expected, rel=1e-6)
    assert word.confidence >= MIN_CONFIDENCE


# @spec SESS-WORD-005
def test_word_confidence_clamps_a_value_above_one():
    seg = segmenter(words=True)
    unit(seg, [("▁we", 0, 1.5)])
    assert seg.terminal().words[0].confidence == 1.0


# @spec SESS-WORD-002
def test_words_only_on_closed_reports_and_only_when_requested():
    seg = segmenter(words=True)
    (open_,) = unit(seg, L("▁we"))
    assert open_.words is None
    (closed,) = unit(seg, L("▁go"), eou=True)
    assert [w.word for w in closed.words] == ["we", "go"]
    plain = segmenter()
    (closed,) = unit(plain, L("▁we"), eou=True)
    assert closed.words is None


# ------------------------------------------------------------ properties


PROPERTY_PIECES = [
    "▁we", "▁go", "▁to", "▁work", "ing", "▁it", "▁is", "▁time", "▁", ".",
    ",", "?", "¿", "...", "▁.", "▁,", "你", "好", "ギ", "2", "0", LOCALE_TAG,
]  # fmt: skip


# @spec SESS-WORD-003, SESS-WORD-004, SESS-WORD-005, SESS-SEG-009, SESS-SEG-010
@pytest.mark.parametrize("cleanup", [None, "first", "last"])
@pytest.mark.parametrize("seed", range(20))
def test_word_properties_hold_on_every_final(seed, cleanup):
    """T10 on random scripted streams, with cleanup off and under each
    ``PUNCT_RUN_KEEP``."""
    rng = random.Random(seed)
    seg = segmenter(
        words=True, cleanup=cleanup is not None, run_keep=cleanup or "first"
    )
    finals = []
    n_u = 4
    for _ in range(60):
        frames = sorted(rng.randrange(n_u) for _ in range(rng.randrange(5)))
        labels = [(rng.choice(PROPERTY_PIECES), f, rng.random()) for f in frames]
        eou = rng.random() < 0.2
        for report in unit(seg, labels, eou=eou, n_u=n_u):
            assert report.reason is None or report.words is not None
            if report.reason is None:
                assert report.words is None
            else:
                finals.append(report)
        if rng.random() < 0.1:
            finals.append(seg.force())
    finals.append(seg.terminal())
    audio_ms = seg.processed_samples // 1280 * D
    for report in finals:
        check_words(report, audio_ms=audio_ms)
        if cleanup and report.text:
            assert report.text.lstrip()[:1] not in seg._vocab.marks
    ends = [w.end_ms for r in finals for w in r.words]
    assert ends == sorted(ends)


# @spec SESS-SEG-009, SESS-SEG-010
@pytest.mark.parametrize("keep", ["first", "last"])
@pytest.mark.parametrize("seed", range(10))
def test_cleanup_leaves_at_most_one_mark_per_run(seed, keep):
    """N7: between two content labels, counting across ``▁`` labels, at most
    one mark is stored, and before the first content label none; the text
    positions always name exactly the stored text labels."""
    rng = random.Random(seed)
    _, vocab = served()
    seg = segmenter(cleanup=True, words=True, run_keep=keep)
    for _ in range(40):
        labels = [
            (rng.choice(PROPERTY_PIECES), 0, 0.5) for _ in range(rng.randrange(6))
        ]
        unit(seg, labels, eou=rng.random() < 0.2, n_u=1)
        segment = seg._segment
        stored = [t for t in segment.ids if vocab.kind(t) != SPECIAL]
        assert [segment.ids[p] for p in segment.text_positions] == stored
        assert segment.pieces == [vocab.follow[t] for t in stored]
        assert segment.text_bytes == sum(vocab.follow_bytes[t] for t in stored)
        marks, seen_content = 0, False
        for token in stored:
            kind = vocab.kind(token)
            if kind == PUNCT:
                marks += 1
                assert seen_content and marks <= 1, [vocab.pieces[t] for t in stored]
            elif kind != SPACE:
                marks, seen_content = 0, True


# ------------------------------------------------------- bounded memory


# @spec SESS-SEG-011, SESS-TXT-004
def test_ten_thousand_locale_tags_stay_bounded_and_close_with_speech():
    """T12 (a) on the session: a scripted run of 10,000 locale-tag labels
    adds no text and no report; the next word's boundary frees them."""
    seg = segmenter(words=True)
    for _ in range(100):
        assert unit(seg, L(*[LOCALE_TAG] * 100), eou=True) == []
    assert len(seg._segment.ids) == 10_000
    (closed,) = unit(seg, L("▁we"), eou=True)
    assert closed.text == "we" and len(seg._segment.ids) == 0


# @spec SESS-SEG-011
def test_retained_segment_state_reaches_a_plateau_over_many_segments():
    import tracemalloc

    seg = segmenter(words=True, cleanup=True)

    def segments(count):
        for _ in range(count):
            unit(seg, L("▁we", "▁go", "▁to", "▁work", "ing", "."), n_u=1)
            unit(seg, [], eou=True, n_u=1)
            unit(seg, L("▁it"), eou=True, n_u=1)

    segments(50)
    tracemalloc.start()
    segments(50)
    first, _ = tracemalloc.get_traced_memory()
    segments(500)
    second, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert second - first < 4096, (first, second)


# @spec SESS-SEG-005
def test_control_tokens_after_the_eou_do_not_move_the_boundary():
    seg = segmenter()
    ids, values = rows(L("▁we"), eou=True)
    park = blank_id() + 1
    ids.append(park)
    values = np.vstack([values, np.array([[0.0, -1.0]], np.float32)])
    (closed,) = seg.take(ids, values, UnitFrames(n_u=1, real_samples=0))
    assert (closed.reason, closed.text) == ("model", "we")


# ------------------------------------------------------- whitespace (A15)


# @spec SESS-SEG-017
@pytest.mark.parametrize("cleanup, text", [(True, "we? go"), (False, "we?  go")])
def test_w1_collapses_a_run_of_spaces_only_with_cleanup(cleanup, text):
    """``▁Really ? ▁ <en-US> ▁Yes`` reads ``Really? Yes`` with cleanup and
    ``Really?  Yes`` without."""
    seg = segmenter(cleanup=cleanup)
    (interim,) = unit(seg, L("▁we", "?", "▁", LOCALE_TAG, "▁go"))
    assert interim.text == text
    assert seg.terminal().text == text


# @spec SESS-SEG-017
def test_w1_runs_before_the_first_final_loses_its_space():
    """The stream's first final ``▁ <en-US> ▁Hello`` reads ``Hello``."""
    seg = segmenter(cleanup=True)
    (interim,) = unit(seg, L("▁", LOCALE_TAG, "▁go"))
    assert interim.text == "go"
    assert seg.terminal().text == "go"


def _second_segment(seg, lead):
    """``lead``, ``2`` and ``0`` in separate units, then a model EOU; the
    interims and the final."""
    reports = unit(seg, at(*[(p, 3) for p in lead], ("2", 4)))
    reports += unit(seg, at(("0", 5)))
    reports += unit(seg, eou=True)
    return reports


# @spec SESS-SEG-017
@pytest.mark.parametrize("boundary", ["model", "forced"])
@pytest.mark.parametrize("lead", [(), (".",)])
def test_w2_carries_a_closed_reports_trailing_space_to_the_next_segment(boundary, lead):
    """``▁costs ▁``, a boundary, then ``2 0`` or ``. 2 0`` gives ``costs`` and
    `` 20``, and the second segment's interims begin with the space too. The
    carry is text only: the words and times equal a stream without it."""
    seg = segmenter(cleanup=True, words=True)
    (interim,) = unit(seg, at(("▁we", 1), ("▁", 2)))
    assert interim.text == "we "  # an open report keeps its space
    if boundary == "model":
        (first,) = unit(seg, eou=True)
    else:
        first = seg.force()
    assert first.text == "we"
    reports = _second_segment(seg, lead)
    assert texts_of(reports) == [" 2", " 20", " 20"]
    assert reports[-1].reason == "model"

    plain = segmenter(cleanup=True, words=True)
    unit(plain, at(("▁we", 1)))
    if boundary == "model":
        (plain_first,) = unit(plain, eou=True)
    else:
        plain_first = plain.force()
    plain_reports = _second_segment(plain, lead)
    assert texts_of(plain_reports) == ["2", "20", "20"]
    assert first.words == plain_first.words
    assert reports[-1].words == plain_reports[-1].words
    assert reports[-1].processed_samples == plain_reports[-1].processed_samples


# @spec SESS-SEG-017
@pytest.mark.parametrize("lead", [(), (".",)])
def test_w2_an_empty_closed_report_leaves_the_carry_set(lead):
    """``hello ?``, a forced EOU after ``. ▁``, an empty forced final, then
    ``2 0`` (or ``. 2 0``) gives `` 20``; the carry then ends."""
    seg = segmenter(cleanup=True)
    unit(seg, L("▁go", "?", ".", "▁"))
    assert seg.force().text == "go?"
    assert seg.force().text == ""
    assert texts_of(unit(seg, L(*lead, "2", "0"), eou=True)) == [" 20"]
    assert texts_of(unit(seg, L("2", "0"), eou=True)) == ["20"]


# @spec SESS-SEG-017
def test_w2_a_whitespace_only_forced_segment_sets_the_carry():
    """A forced segment of ``▁`` labels only is empty, and its dropped
    ``▁`` still reaches the next segment's text."""
    seg = segmenter(cleanup=True)
    unit(seg, L("▁we"), eou=True)
    unit(seg, L("▁"))
    assert seg.force().text == ""
    assert texts_of(unit(seg, L("ing"), eou=True)) == [" ing"]


# @spec SESS-SEG-017, SESS-SEG-012
def test_w2_the_first_final_rule_wins_over_the_carry():
    """A stream that starts ``▁``, an empty forced final, then ``Hello``
    gives ``Hello``."""
    seg = segmenter(cleanup=True)
    unit(seg, L("▁"))
    assert seg.force().text == ""
    assert texts_of(unit(seg, L("▁go"), eou=True)) == ["go"]


# @spec SESS-SEG-017, SESS-SEG-012
def test_w2_leading_space_false_wins_over_the_carry():
    seg = segmenter(cleanup=True, leading_space=False)
    unit(seg, L("▁we", "▁"), eou=True)
    assert texts_of(unit(seg, L("2", "0"), eou=True)) == ["20"]


# @spec SESS-SEG-017
@pytest.mark.parametrize("reason", ["model", "terminal"])
def test_w2_drops_trailing_spaces_across_locale_tags(reason):
    """``ten . ▁ <en-US>`` reads ``ten.``; a model EOU sets the carry, the
    terminal report sets none."""
    seg = segmenter(cleanup=True)
    labels = L("▁we", ".", "▁", LOCALE_TAG)
    if reason == "model":
        (final,) = unit(seg, labels, eou=True)
    else:
        unit(seg, labels)
        final = seg.terminal()
    assert final.text == "we."
    assert seg._carry is (reason == "model")


# @spec SESS-SEG-017
def test_w2_then_c_lead_gives_a_spaced_continuation():
    """``? ▁ <es-US>`` closed by a model EOU, then ``▁ ¿ P or``, gives
    ``...?`` and `` Por``."""
    seg = segmenter(cleanup=True)
    (first,) = unit(seg, L("▁we", "?", "▁", LOCALE_TAG), eou=True)
    assert first.text == "we?"
    assert texts_of(unit(seg, L("▁", "¿", "ing"), eou=True)) == [" ing"]


# @spec SESS-SEG-017
@pytest.mark.parametrize("cjk", ["你", "ギ"])
@pytest.mark.parametrize("carry", [False, True])
def test_w3_a_cjk_first_word_has_no_leading_space(cjk, carry):
    """A later segment ``, ▁ 今 天`` reads ``今天``; W3 wins over the
    carry."""
    seg = segmenter(cleanup=True)
    unit(seg, L("▁we", *(("▁",) if carry else ())), eou=True)
    reports = unit(seg, L(",", "▁", cjk, "好"), eou=True)
    assert texts_of(reports) == [cjk + "好"]


# @spec SESS-SEG-017
def test_w3_does_not_apply_without_cleanup():
    seg = segmenter()
    unit(seg, L("▁we"), eou=True)
    assert texts_of(unit(seg, L("▁", "你"), eou=True)) == [" 你"]
