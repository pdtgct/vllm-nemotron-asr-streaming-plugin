# SPDX-License-Identifier: Apache-2.0
"""Run-length end-of-utterance detector (PORT-SEG-002; design T3, unit lane).

At the end of a regular unit the detector fires when the stream's last
``T + 2`` frames are blank, the newest included, and the segment holds a
label. The tensor form must equal the host reference on every pattern.
"""

from __future__ import annotations

import random

import pytest
import torch

from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
    BOOK_HAS_LABEL,
    BOOK_RUN,
    ENDPOINT_BOOK_FIELDS,
    MAX_THRESHOLD_FRAMES,
    TRAILING_BLANK_MARGIN,
    EndpointBook,
    EndpointPolicy,
    observe_chunk,
    observe_chunk_tensors,
)

EOU = 13090
#: Encoder frames per regular unit of the five served geometries.
GEOMETRY_FRAMES = (1, 2, 4, 7, 14)


def _policy(threshold: int) -> EndpointPolicy:
    return EndpointPolicy("greedy_blank", threshold * 80, threshold, 80)


def _run(units, threshold, *, final_tail_last=False):
    """Feed unit patterns (strings, '.' blank, 'x' label) to the host rule."""
    book = EndpointBook()
    fired = []
    policy = _policy(threshold)
    for index, pattern in enumerate(units):
        frames = [[] if ch == "." else [7] for ch in pattern]
        tail = final_tail_last and index == len(units) - 1
        step = observe_chunk(book, frames, policy=policy, final_tail=tail)
        book = step.next_book
        fired.append(step.is_eou)
    return fired, book


def test_book_has_two_slots():
    assert ENDPOINT_BOOK_FIELDS == ("run", "has_label")


def test_fires_when_t_plus_two_blanks_complete():
    # T = 2: a label, then T + 2 = 4 trailing blanks at a unit end.
    fired, _ = _run(["x.", "..", "."], threshold=2)
    assert fired == [False, False, True]
    # Three blanks (T + 1) at the unit end: NeMo's count, not enough here.
    fired, _ = _run(["x.", ".."], threshold=2)
    assert fired == [False, False]


def test_newest_frame_label_never_fires():
    # The pause is long enough, but the unit ends on a label (an onset).
    fired, book = _run(["x...", "...x"], threshold=2)
    assert fired == [False, False]
    assert book.run == 0 and book.has_label


def test_stream_start_does_not_count_as_silence():
    fired, _ = _run(["...x"], threshold=1)
    assert fired == [False]


def test_continuing_silence_fires_once_per_segment():
    fired, _ = _run(["x...", "....", "....", "....", "x...", "...."], threshold=2)
    assert fired == [False, True, False, False, False, True]


def test_pause_ending_inside_a_unit_is_missed():
    # T = 3 needs five trailing blanks at a unit end; the pause of five
    # frames ends mid-unit, so no unit end sees it.
    fired, _ = _run(["x..", "...x"], threshold=3)
    assert fired == [False, False]


def test_final_tail_never_fires():
    fired, _ = _run(["x...", "...."], threshold=2, final_tail_last=True)
    assert fired == [False, False]


def test_disabled_mode_never_fires():
    policy = EndpointPolicy.resolve(
        mode="disabled", stop_history_ms=None, frame_stride_ms=80
    )
    step = observe_chunk(EndpointBook(run=9, has_label=True), [[]] * 4, policy=policy)
    assert not step.is_eou


def test_policy_resolution_rounds_up_to_frames():
    policy = EndpointPolicy.resolve(
        mode="greedy_blank", stop_history_ms=800, frame_stride_ms=80
    )
    assert policy.threshold_frames == 10 and policy.required_blanks == 12
    assert (
        EndpointPolicy.resolve(
            mode="greedy_blank", stop_history_ms=81, frame_stride_ms=80
        ).threshold_frames
        == 2
    )
    with pytest.raises(ValueError):
        EndpointPolicy.resolve(
            mode="greedy_blank", stop_history_ms=0, frame_stride_ms=80
        )
    with pytest.raises(ValueError):
        EndpointPolicy.resolve(mode="window", stop_history_ms=800, frame_stride_ms=80)


def _tensor_step(
    book,
    counts,
    lengths,
    *,
    mode,
    threshold,
    final_tail=None,
    clean=None,
    tokens=None,
    token_lengths=None,
    values=None,
):
    rows, width = counts.shape
    if tokens is None:
        tokens = torch.zeros(rows, width * 10, dtype=torch.int32)
        token_lengths = counts.sum(1).to(torch.int32)
    return observe_chunk_tensors(
        book=book,
        frame_emission_counts=counts,
        valid_frame_lengths=lengths,
        token_ids=tokens,
        token_lengths=token_lengths,
        token_values=values,
        final_tail=torch.zeros(rows, dtype=torch.bool)
        if final_tail is None
        else final_tail,
        mode=mode,
        threshold_frames=threshold,
        eou_token_id=EOU,
        row_clean=torch.ones(rows, dtype=torch.bool) if clean is None else clean,
    )


@pytest.mark.parametrize("frames", GEOMETRY_FRAMES)
def test_tensor_form_equals_host_reference(frames):
    rng = random.Random(frames)
    rows, units = 16, 12
    thresholds = [rng.choice([1, 2, 3, 5, 10]) for _ in range(rows)]
    modes = [rng.choice([0, 1, 1]) for _ in range(rows)]
    density = [rng.choice([0.05, 0.2, 0.5]) for _ in range(rows)]
    host = [EndpointBook() for _ in range(rows)]
    book = torch.zeros(rows, 2, dtype=torch.int32)
    for unit in range(units):
        lengths = [frames if unit else rng.randint(0, frames) for _ in range(rows)]
        tails = [rng.random() < 0.15 for _ in range(rows)]
        counts = torch.zeros(rows, frames, dtype=torch.int32)
        for r in range(rows):
            for f in range(lengths[r]):
                if rng.random() < density[r]:
                    counts[r, f] = rng.randint(1, 3)
            # Garbage past the valid length must be ignored.
            for f in range(lengths[r], frames):
                counts[r, f] = 5
        step = _tensor_step(
            book,
            counts,
            torch.tensor(lengths),
            mode=torch.tensor(modes),
            threshold=torch.tensor(thresholds),
            final_tail=torch.tensor(tails),
        )
        for r in range(rows):
            policy = (
                _policy(thresholds[r])
                if modes[r]
                else EndpointPolicy("disabled", None, thresholds[r], 80)
            )
            frames_r = [[7] * int(counts[r, f]) for f in range(lengths[r])]
            ref = observe_chunk(host[r], frames_r, policy=policy, final_tail=tails[r])
            host[r] = ref.next_book
            assert bool(step.is_eou[r]) == ref.is_eou, (unit, r)
            assert int(step.book[r, BOOK_RUN]) == ref.next_book.run, (unit, r)
            assert bool(step.book[r, BOOK_HAS_LABEL]) == ref.next_book.has_label
        book = step.book


def test_eou_appended_after_labels_with_control_values():
    counts = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.int32)
    book = torch.tensor([[0, 1], [5, 1]], dtype=torch.int32)
    tokens = torch.tensor([[11, 0, 0], [0, 0, 0]], dtype=torch.int32)
    values = torch.tensor(
        [[[0.75, 0.0], [0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0]] * 3], dtype=torch.float32
    )
    step = _tensor_step(
        book,
        counts,
        torch.tensor([4, 4]),
        mode=torch.tensor([1, 1]),
        threshold=torch.tensor([1, 1]),
        tokens=tokens,
        token_lengths=torch.tensor([1, 0], dtype=torch.int32),
        values=values,
    )
    assert step.is_eou.tolist() == [True, True]
    assert step.token_ids[0, :2].tolist() == [11, EOU]
    assert step.token_ids[1, :1].tolist() == [EOU]
    assert step.token_lengths.tolist() == [2, 1]
    assert step.token_values.shape == (2, 4, 2)
    assert step.token_values[0, 0].tolist() == [0.75, 0.0]
    assert step.token_values[0, 1].tolist() == [0.0, -1.0]
    assert step.token_values[1, 0].tolist() == [0.0, -1.0]
    assert step.book[:, BOOK_HAS_LABEL].tolist() == [0, 0]


def test_unclean_row_and_final_tail_keep_the_book():
    book = torch.tensor([[3, 1], [3, 1]], dtype=torch.int32)
    counts = torch.zeros(2, 4, dtype=torch.int32)
    step = _tensor_step(
        book,
        counts,
        torch.tensor([4, 4]),
        mode=torch.tensor([1, 1]),
        threshold=torch.tensor([1, 1]),
        final_tail=torch.tensor([False, True]),
        clean=torch.tensor([False, True]),
    )
    assert step.is_eou.tolist() == [False, False]
    assert torch.equal(step.book, book)


def test_malformed_policy_is_flagged():
    step = _tensor_step(
        torch.zeros(2, 2, dtype=torch.int32),
        torch.zeros(2, 1, dtype=torch.int32),
        torch.tensor([1, 1]),
        mode=torch.tensor([2, 1]),
        threshold=torch.tensor([1, -1]),
    )
    assert step.overflow.tolist() == [True, True]


def test_a_row_does_not_depend_on_its_neighbours():
    counts = torch.tensor([[0, 0, 0, 0], [1, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.int32)
    book = torch.tensor([[4, 1], [0, 0], [1, 1]], dtype=torch.int32)
    kwargs = dict(mode=torch.tensor([1, 0, 1]), threshold=torch.tensor([2, 7, 1]))
    full = _tensor_step(book, counts, torch.tensor([4, 4, 2]), **kwargs)
    for r in range(3):
        alone = _tensor_step(
            book[r : r + 1],
            counts[r : r + 1],
            torch.tensor([4, 4, 2])[r : r + 1],
            mode=kwargs["mode"][r : r + 1],
            threshold=kwargs["threshold"][r : r + 1],
        )
        assert torch.equal(alone.book[0], full.book[r])
        assert bool(alone.is_eou[0]) == bool(full.is_eou[r])


# @spec PORT-SEG-002, REG-STATE-020
@pytest.mark.parametrize("threshold", [MAX_THRESHOLD_FRAMES, 2**31, 2**63 - 1])
def test_a_huge_threshold_neither_overflows_nor_fires(threshold):
    """An accepted int64 threshold saturates the int32 run count at the
    int32 maximum: a label frame never fires, the count never wraps, and
    the host reference agrees."""
    cap = MAX_THRESHOLD_FRAMES + TRAILING_BLANK_MARGIN
    assert cap == 2**31 - 1
    mode = torch.tensor([1, 1])
    limit = torch.tensor([threshold, threshold], dtype=torch.int64)
    # Row 0: empty book, one label frame. Row 1: run one short of the cap,
    # has_label set, then two blank frames.
    book = torch.tensor([[0, 0], [cap - 1, 1]], dtype=torch.int32)
    counts = torch.tensor([[1, 0], [0, 0]], dtype=torch.int32)
    lengths = torch.tensor([1, 2])
    step = _tensor_step(book, counts, lengths, mode=mode, threshold=limit)
    assert not bool(step.overflow.any())
    assert step.book[:, BOOK_RUN].tolist() == [0, cap]
    assert step.is_eou.tolist() == [False, True]
    policy = EndpointPolicy("greedy_blank", None, threshold, 80)
    host = observe_chunk(
        EndpointBook(run=cap - 1, has_label=True), [[], []], policy=policy
    )
    assert host.next_book.run == cap and host.is_eou
    first = observe_chunk(EndpointBook(), [[7]], policy=policy)
    assert first.next_book.run == 0 and not first.is_eou


# @spec PORT-SEG-002
def test_a_corrupt_negative_run_counts_from_zero():
    book = torch.tensor([[-5, 1]], dtype=torch.int32)
    counts = torch.zeros(1, 4, dtype=torch.int32)
    step = _tensor_step(
        book,
        counts,
        torch.tensor([4]),
        mode=torch.tensor([1]),
        threshold=torch.tensor([2]),
    )
    assert int(step.book[0, BOOK_RUN]) == 4 and bool(step.is_eou[0])
