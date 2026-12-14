# SPDX-License-Identifier: Apache-2.0
"""Window end-of-utterance detector (PORT-SEG-002; design T3 and T1, unit lane).

At the end of a regular unit the detector fires when a counted label arrived
since the last end of utterance (EOU), at least ``T`` frames passed since it,
and at least ``K = ceil(0.98 T)`` of the trailing ``T`` frames emitted no
counted label; an EOU resets the window. A counted label is any label except a
punctuation label without an opening mark (A14); the scenarios here that use
one label kind count it, and ``test_endpoint_punctuation`` covers the kinds.
Every scenario runs through both the host reference (``observe_chunk``) and
the tensor form that the transaction runs (``observe_chunk_tensors``), which
must agree on every decision and every book. The T1 replay compares the
tensor form on NeMo label goldens with a replay written here from the design's
rule as a list of frames, sharing no code with the model.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
from support.served_punctuation import SERVED_PUNCTUATION

from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
    BOOK_HAS_LABEL,
    BOOK_HIST,
    BOOK_SEEN,
    ENDPOINT_BOOK_FIELDS,
    MASK_TABLE,
    MIN_BLANK_TABLE,
    EndpointBook,
    EndpointPolicy,
    min_blank_frames,
    observe_chunk,
    observe_chunk_tensors,
    policy_table,
    popcount64,
    punctuation_table,
    valid_policy_columns,
    window_mask,
)

EOU = 13090
#: A punctuation table that marks no label: every label counts.
NO_PUNCTUATION = punctuation_table((), EOU + 1)
#: Encoder frames per regular unit of the five served geometries.
GEOMETRY_FRAMES = (1, 2, 4, 7, 14)
#: The windows the design's oracle T3 names.
WINDOWS = (1, 10, 49, 50, 56, 64)
_U64 = (1 << 64) - 1


def _i64(value: int) -> int:
    value &= _U64
    return value - (1 << 64) if value >> 63 else value


def _book_tensor(books: list[EndpointBook]) -> torch.Tensor:
    return torch.tensor(
        [[b.hist, b.seen, int(b.has_label)] for b in books], dtype=torch.int64
    )


def _tensor_step(
    book,
    counts,
    lengths,
    *,
    policies,
    final_tail=None,
    clean=None,
    tokens=None,
    token_lengths=None,
    values=None,
    punctuation=None,
):
    rows, width = counts.shape
    if tokens is None:
        tokens = torch.zeros(rows, width * 10, dtype=torch.int32)
        token_lengths = counts.sum(1).to(torch.int32)
    columns = torch.tensor([p.columns() for p in policies], dtype=torch.int64)
    return observe_chunk_tensors(
        book=book,
        frame_emission_counts=counts,
        valid_frame_lengths=lengths,
        token_ids=tokens,
        token_lengths=token_lengths,
        token_values=values,
        final_tail=(
            torch.zeros(rows, dtype=torch.bool) if final_tail is None else final_tail
        ),
        window_frames=columns[:, 0],
        min_blank_frames=columns[:, 1],
        mask=columns[:, 2],
        policy_table=policy_table(),
        punctuation_table=NO_PUNCTUATION if punctuation is None else punctuation,
        eou_token_id=EOU,
        row_clean=torch.ones(rows, dtype=torch.bool) if clean is None else clean,
    )


class Stream:
    """One stream through both forms, unit by unit. A unit is a string of
    frames, ``.`` blank and ``x`` a label; each label is its stream frame."""

    def __init__(self, window: int | None, book: EndpointBook | None = None):
        self.policy = (
            EndpointPolicy.disabled()
            if window is None
            else EndpointPolicy.window(window)
        )
        self.host = book or EndpointBook()
        self.book = _book_tensor([self.host])
        self.frame = 0
        self.fired: list[bool] = []
        self.segments: list[list[int]] = [[]]

    def unit(self, pattern: str, *, final_tail: bool = False) -> bool:
        labels = [[self.frame + i] if ch == "x" else [] for i, ch in enumerate(pattern)]
        self.frame += len(pattern)
        ref = observe_chunk(
            self.host,
            labels,
            policy=self.policy,
            punctuation=frozenset(),
            final_tail=final_tail,
        )
        width = max(len(pattern), 1)
        counts = torch.zeros(1, width, dtype=torch.int32)
        for i, ch in enumerate(pattern):
            counts[0, i] = int(ch == "x")
        step = _tensor_step(
            self.book,
            counts,
            torch.tensor([len(pattern)]),
            policies=[self.policy],
            final_tail=torch.tensor([final_tail]),
        )
        assert bool(step.is_eou[0]) == ref.is_eou, (pattern, self.host)
        assert step.book[0].tolist() == [
            ref.next_book.hist,
            ref.next_book.seen,
            int(ref.next_book.has_label),
        ], (pattern, self.host)
        self.host, self.book = ref.next_book, step.book
        self.segments[-1].extend(label for frame in labels for label in frame)
        if ref.is_eou:
            self.segments.append([])
        self.fired.append(ref.is_eou)
        return ref.is_eou

    def frames(self, text: str, unit_frames: int) -> list[bool]:
        """Feed ``text`` in units of ``unit_frames`` frames."""
        assert len(text) % unit_frames == 0, (len(text), unit_frames)
        return [
            self.unit(text[i : i + unit_frames])
            for i in range(0, len(text), unit_frames)
        ]


def _fire_frames(stream: Stream, unit_frames: int) -> list[int]:
    """The last stream frame of each unit that fired."""
    return [(i + 1) * unit_frames - 1 for i, f in enumerate(stream.fired) if f]


# ---------------------------------------------------------------------------
# Policy: T, K and the mask


def test_book_has_three_slots():
    assert ENDPOINT_BOOK_FIELDS == ("hist", "seen", "has_label")
    assert (BOOK_HIST, BOOK_SEEN, BOOK_HAS_LABEL) == (0, 1, 2)


# @spec REG-STATE-024, PORT-SEG-002
def test_the_page_ends_with_the_schema_v3_book():
    """The state manifest ends with the three ``int64`` endpoint book
    entries, 8-byte aligned and adjacent, so the book projects as one
    ``[blocks, 3]`` write-through matrix; the published checkpoint's page is
    6,307,720 bytes (24 for the book)."""
    from vllm_nemotron_asr_streaming.nemotron_asr.configuration_nemotron_asr import (
        NemotronASRConfig,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        author_geometry_manifest,
        author_state_manifest,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
        build_nemotron_state_layout,
    )

    config = NemotronASRConfig()
    manifest = author_state_manifest(config)
    tail = manifest["entries"][-3:]
    assert [e["name"] for e in tail] == [
        "endpoint.book.hist",
        "endpoint.book.seen",
        "endpoint.book.has_label",
    ]
    assert all(e["dtype"] == "int64" and e["shape"] == [1] for e in tail)
    assert all(e["init"] == "zeros" for e in tail)
    assert manifest["total_page_bytes"] == 6_307_720
    layout = build_nemotron_state_layout(config)
    offsets = [d.offset_bytes for d in layout.descriptors[-3:]]
    assert offsets[0] % 8 == 0 and offsets == [offsets[0] + 8 * i for i in range(3)]
    assert offsets[-1] + 8 == layout.page_size_bytes
    endpoint = author_geometry_manifest(config)["endpoint"]
    assert endpoint["installed_modes"] == ["disabled", "window"]
    assert endpoint["book_schema"] == 3


# @spec PORT-SEG-002, REG-STATE-020
@pytest.mark.parametrize(
    ("window", "k"),
    [(1, 1), (2, 2), (10, 10), (49, 49), (50, 49), (56, 55), (57, 56), (64, 63)],
)
def test_k_is_computed_on_the_host_from_t(window, k):
    policy = EndpointPolicy.window(window)
    assert min_blank_frames(window) == k
    assert policy.columns() == (window, k, window_mask(window))
    assert window_mask(window) == _i64((1 << window) - 1)


def test_the_mask_of_t_64_is_all_ones():
    assert window_mask(64) == -1
    assert window_mask(63) == (1 << 63) - 1
    assert window_mask(1) == 1


# @spec REG-STATE-020
@pytest.mark.parametrize(
    "policy",
    [
        {"mode": "window", "window_frames": 0},
        {"mode": "window", "window_frames": 65},
        {"mode": "window", "window_frames": -1},
        {"mode": "window", "window_frames": True},
        {"mode": "window", "window_frames": 10.0},
        {"mode": "window", "window_frames": "10"},
        {"mode": "window"},
        {"mode": "window", "window_frames": 10, "min_blank_frames": 10},
        {"mode": "disabled", "window_frames": 10},
        {"mode": "greedy_blank", "threshold_frames": 10, "residue_frames": 0},
        {"window_frames": 10},
        "window",
        None,
    ],
)
def test_a_policy_outside_the_contract_is_refused(policy):
    with pytest.raises(ValueError):
        EndpointPolicy.from_request(policy)


def test_disabled_is_endpointing_off():
    resolved = EndpointPolicy.from_request({"mode": "disabled"})
    assert not resolved.enabled and resolved.columns() == (0, 0, 0)
    assert EndpointPolicy.from_request(
        {"mode": "window", "window_frames": 10}
    ).columns() == (10, 10, 1023)


# ---------------------------------------------------------------------------
# popcount


# @spec PORT-SEG-002
def test_swar_popcount_equals_a_reference_popcount():
    rng = random.Random(7)
    values = [0, 1, -1, 2**63 - 1, -(2**63), -(2**63) + 1, 0x5555555555555555]
    values += [_i64(rng.getrandbits(64)) for _ in range(4000)]
    values += [_i64(rng.getrandbits(64) | (1 << 63)) for _ in range(1000)]
    x = torch.tensor(values, dtype=torch.int64)
    got = popcount64(x).tolist()
    assert got == [bin(v & _U64).count("1") for v in values]
    assert any(v < 0 for v in values)


# ---------------------------------------------------------------------------
# T3: the threshold, exactly


def _primed(window: int, blanks: int, rng: random.Random) -> EndpointBook:
    """A book whose next one-blank-frame unit leaves exactly ``blanks`` set
    bits in the low ``window`` bits of ``hist``, garbage above them, the
    window full and a label seen."""
    zeros = rng.sample(range(1, window), window - blanks) if window > 1 else []
    final = _U64
    for z in zeros:
        final &= ~(1 << z)
    assert final & 1, "the unit's one frame is blank"
    assert bin(final & ((1 << window) - 1)).count("1") == blanks
    return EndpointBook(hist=_i64(final >> 1), seen=64, has_label=True)


# @spec PORT-SEG-002
@pytest.mark.parametrize("window", WINDOWS)
def test_popcount_k_fires_and_k_minus_one_holds(window):
    rng = random.Random(window)
    k = min_blank_frames(window)
    for _ in range(20):
        fires = Stream(window, _primed(window, k, rng))
        assert fires.unit("."), "popcount K must fire"
        if k > 1:
            holds = Stream(window, _primed(window, k - 1, rng))
            assert not holds.unit("."), "popcount K - 1 must hold"


# @spec PORT-SEG-002
def test_49_blanks_of_50_fire_and_48_hold():
    speech = "x" * 60
    for blanks, expected in ((49, True), (48, False)):
        stream = Stream(50)
        stream.frames(speech, 1)
        stream.frames("x" * (50 - blanks) + "." * blanks, 1)
        assert stream.fired[-1] is expected
        assert not any(stream.fired[:-1])


# @spec PORT-SEG-002
def test_t_64_uses_the_full_mask_with_bit_63_set():
    # hist after the unit: every bit set except bit 5, so bit 63 (the oldest
    # frame of the window) is blank and 63 = K bits count.
    final = _U64 & ~(1 << 5)
    book = EndpointBook(hist=_i64(final >> 1), seen=64, has_label=True)
    stream = Stream(64, book)
    assert stream.unit(".")
    # Two labels in the window: 62 < K.
    final &= ~(1 << 9)
    stream = Stream(64, EndpointBook(hist=_i64(final >> 1), seen=64, has_label=True))
    assert not stream.unit(".")
    # Bit 63 counts like any other bit: clearing it as well leaves 62.
    final = _U64 & ~(1 << 5) & ~(1 << 63)
    stream = Stream(64, EndpointBook(hist=_i64(final >> 1), seen=64, has_label=True))
    assert not stream.unit(".")


# @spec PORT-SEG-002
@pytest.mark.parametrize("window", WINDOWS)
def test_no_fire_before_t_frames_since_open_or_since_an_eou(window):
    k = min_blank_frames(window)
    # A label, then blanks: the window is not full before T frames, whatever
    # the earlier history held (all ones here).
    stream = Stream(window, EndpointBook(hist=-1, seen=0, has_label=False))
    stream.frames("x" + "." * (window - 1), 1)
    assert stream.fired[-1] is (window - 1 >= k)
    assert not any(stream.fired[:-1])
    # After an EOU: speech, silence until it fires, then a label at once and
    # blanks. The reset clears the silence before the EOU, so the next EOU
    # needs T frames after it, not fewer.
    stream = Stream(window)
    stream.frames("x" * 64, 1)
    while not stream.unit("."):
        pass
    fired_at = stream.frame
    stream.frames("x" + "." * 70, 1)
    first = next(i for i, f in enumerate(stream.fired) if f and i >= fired_at)
    assert first + 1 - fired_at >= window
    # It fires exactly where K of the last T frames since the EOU are blank.
    expected = fired_at + (window if window - 1 >= k else window + 1) - 1
    assert first == expected, (first, expected)


# ---------------------------------------------------------------------------
# T3: the case table of design 4.1, the model's rows


# @spec PORT-SEG-002
@pytest.mark.parametrize("unit_frames", GEOMETRY_FRAMES)
@pytest.mark.parametrize("window", (2, 10, 49, 50, 56, 64))
def test_no_label_in_the_last_t_frames_fires_on_that_unit(unit_frames, window):
    stream = Stream(window)
    stream.frames("x" * unit_frames * 5, unit_frames)
    assert not any(stream.fired)
    while not stream.unit("." * unit_frames):
        pass
    blanks = stream.frame - unit_frames * 5
    # The first unit end that has at least K blank frames in the window; a
    # window of 50 or more tolerates the one last speech frame.
    need = window if window <= 49 else window - 1
    assert blanks >= need and blanks - unit_frames < need


# @spec PORT-SEG-002
@pytest.mark.parametrize("unit_frames", (2, 4, 7, 14))
@pytest.mark.parametrize(("window", "fires"), [(49, False), (50, True), (56, True)])
def test_onset_on_a_units_last_frame_after_t_minus_one_blanks(
    unit_frames, window, fires
):
    """No EOU in the pause: ``T <= 49`` holds and the pause merges the two
    utterances; ``T >= 50`` fires and the onset label ends the previous
    segment."""
    pause = "." * (window - 1) + "x"
    lead = -len(pause) % unit_frames + unit_frames
    stream = Stream(window)
    stream.frames("x" * lead + pause, unit_frames)
    assert not any(stream.fired[:-1]), "the premise: no EOU in the pause"
    assert stream.fired[-1] is fires
    onset = stream.frame - 1
    if fires:
        assert stream.segments[0][-1] == onset and stream.segments[1] == []


# @spec PORT-SEG-002
@pytest.mark.parametrize(("window", "fires"), [(49, False), (50, True), (56, True)])
def test_onset_after_an_eou_and_t_minus_one_blanks(window, fires):
    """``T >= 50`` fires on the onset's unit, so the onset piece alone is a
    final; ``T <= 49`` holds."""
    unit_frames = 2 if window % 2 == 0 else 1
    stream = Stream(window)
    stream.frames("xx", unit_frames)
    while not stream.unit("." * unit_frames):
        pass
    first_segment = len(stream.segments) - 1
    stream.frames("." * (window - 1) + "x", unit_frames)
    onset = stream.frame - 1
    assert stream.fired[-1] is fires
    assert not any(stream.fired[len(stream.fired) - window // unit_frames : -1])
    if fires:
        assert stream.segments[first_segment] == [onset]


# @spec PORT-SEG-002
@pytest.mark.parametrize(("window", "fire_frame"), [(49, 23 + 49), (50, 52)])
def test_a_stray_label_inside_a_pause(window, fire_frame):
    """Speech at frames 0-2, a stray label at frame 23 of the pause. ``T <=
    49``: the wait restarts at the stray. ``T >= 50``: one stray label is
    tolerated, so the EOU fires once the speech leaves the window."""
    text = "xxx" + "." * 20 + "x" + "." * 60
    stream = Stream(window)
    stream.frames(text, 1)
    assert _fire_frames(stream, 1)[0] == fire_frame


# @spec PORT-SEG-002
def test_a_sentence_mark_k_frames_after_the_last_word_stays_in_its_segment():
    window = 10
    text = "xxx" + "..." + "x" + "." * 20
    stream = Stream(window)
    stream.frames(text, 1)
    assert _fire_frames(stream, 1)[0] == 6 + window
    assert stream.segments[0] == [0, 1, 2, 6]


# @spec PORT-SEG-002
def test_a_pause_that_ends_inside_a_unit_is_missed():
    # T = 3, K = 3: four blank frames span a unit end that sees only two.
    stream = Stream(3)
    stream.frames("xx.." + "..xx", 4)
    assert stream.fired == [False, False]


# @spec PORT-SEG-002
@pytest.mark.parametrize("unit_frames", GEOMETRY_FRAMES)
def test_continuing_silence_fires_once_per_segment(unit_frames):
    window = 2 * unit_frames
    stream = Stream(window)
    stream.frames("x" * unit_frames, unit_frames)
    stream.frames("." * unit_frames * 12, unit_frames)
    stream.frames("x" * unit_frames, unit_frames)
    stream.frames("." * unit_frames * 12, unit_frames)
    assert sum(stream.fired) == 2


# @spec PORT-SEG-003
def test_final_tail_never_fires_but_advances():
    stream = Stream(2, EndpointBook(hist=0, seen=1, has_label=True))
    assert not stream.unit("....", final_tail=True)
    assert stream.host == EndpointBook(hist=0b1111, seen=5, has_label=True)


# @spec PORT-SEG-002
def test_a_padded_unit_is_an_ordinary_unit():
    """The model has no forced path: a unit the session padded with zeros is
    a regular unit whose frames enter the window, and an EOU fired on it
    resets the window like any other."""
    import inspect

    assert "forced" not in inspect.signature(observe_chunk_tensors).parameters
    assert "forced" not in inspect.signature(observe_chunk).parameters
    stream = Stream(4)
    stream.frames("xx..", 4)
    assert stream.unit("....")  # the padded unit fires and resets
    assert stream.host == EndpointBook()
    assert not stream.unit("....")


# @spec PORT-SEG-002
def test_disabled_policy_never_fires_and_keeps_its_book():
    stream = Stream(None, EndpointBook(hist=-1, seen=64, has_label=True))
    stream.frames("x...." + "." * 30, 5)
    assert not any(stream.fired)
    assert stream.host == EndpointBook(hist=-1, seen=64, has_label=True)


# ---------------------------------------------------------------------------
# The tensor form against the host reference


#: Label IDs of the random streams: two punctuation labels without an opening
#: mark (the table's IDs), an opening mark, a ``▁`` label, a special token and
#: two content labels. Only the table's IDs leave a frame blank.
RANDOM_PUNCTUATION = (3, 8)
RANDOM_LABELS = (3, 8, 6, 2, 1, 7, 7, 14)


def _random_frame_labels(rng: random.Random, count: int) -> list[int]:
    """``count`` labels of one frame; a frame of marks only is common."""
    if rng.random() < 0.4:
        return [rng.choice(RANDOM_PUNCTUATION) for _ in range(count)]
    return [rng.choice(RANDOM_LABELS) for _ in range(count)]


# @spec PORT-SEG-002
@pytest.mark.parametrize("frames", GEOMETRY_FRAMES)
def test_tensor_form_equals_host_reference(frames):
    """Random streams whose frames emit content labels, marks, opening
    marks, ``▁`` and special labels, alone or mixed: the tensor form's
    decisions and books equal the host reference's, with the punctuation
    table of the same IDs."""
    rng = random.Random(frames)
    punctuation = punctuation_table(RANDOM_PUNCTUATION, EOU + 1)
    rows, units = 16, 40
    policies = [
        rng.choice(
            [EndpointPolicy.disabled()]
            + [EndpointPolicy.window(t) for t in (1, 2, 3, 5, 10, 49, 50, 56, 64)]
        )
        for _ in range(rows)
    ]
    density = [rng.choice([0.02, 0.1, 0.5]) for _ in range(rows)]
    host = [EndpointBook() for _ in range(rows)]
    book = _book_tensor(host)
    fired = 0
    for unit in range(units):
        lengths = [frames if unit else rng.randint(0, frames) for _ in range(rows)]
        tails = [rng.random() < 0.1 for _ in range(rows)]
        quiet = rng.random() < 0.6
        counts = torch.zeros(rows, frames, dtype=torch.int32)
        tokens = torch.zeros(rows, frames * 10, dtype=torch.int32)
        unit_labels: list[list[list[int]]] = []
        for r in range(rows):
            row_labels: list[list[int]] = []
            for f in range(lengths[r]):
                count = 0
                if rng.random() < (density[r] * (0.05 if quiet else 1.0)):
                    count = rng.randint(1, 3)
                row_labels.append(_random_frame_labels(rng, count))
            # Garbage past the valid length must be ignored.
            garbage = [
                [rng.choice(RANDOM_LABELS)] * 5 for _ in range(lengths[r], frames)
            ]
            flat = [label for labels in row_labels + garbage for label in labels]
            for f, labels in enumerate(row_labels + garbage):
                counts[r, f] = len(labels)
            tokens[r, : len(flat)] = torch.tensor(flat, dtype=torch.int32)
            unit_labels.append(row_labels)
        step = _tensor_step(
            book,
            counts,
            torch.tensor(lengths),
            policies=policies,
            final_tail=torch.tensor(tails),
            tokens=tokens,
            token_lengths=counts.sum(1).to(torch.int32),
            punctuation=punctuation,
        )
        for r in range(rows):
            ref = observe_chunk(
                host[r],
                unit_labels[r],
                policy=policies[r],
                punctuation=frozenset(RANDOM_PUNCTUATION),
                final_tail=tails[r],
            )
            host[r] = ref.next_book
            assert bool(step.is_eou[r]) == ref.is_eou, (unit, r)
            assert step.book[r].tolist() == [
                ref.next_book.hist,
                ref.next_book.seen,
                int(ref.next_book.has_label),
            ], (unit, r)
            fired += ref.is_eou
        book = step.book
    assert fired, "the comparison is vacuous: nothing fired"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("frames", GEOMETRY_FRAMES)
def test_cuda_tensor_form_equals_the_cpu_tensor_form(frames):
    """The int64 shifts, the wrapping SWAR multiply and the table compare give
    the same books, decisions and outputs on CUDA as on the CPU (whose tensor
    form equals the host reference above), with windows up to T = 64 and
    histories with bit 63 set."""
    rng = random.Random(1000 + frames)
    rows, units = 32, 60
    windows = (1, 2, 10, 49, 50, 56, 63, 64)
    policies = [
        EndpointPolicy.disabled()
        if r % 9 == 0
        else EndpointPolicy.window(windows[r % 8])
        for r in range(rows)
    ]
    columns = torch.tensor([p.columns() for p in policies], dtype=torch.int64)
    table = policy_table()
    punctuation = punctuation_table(RANDOM_PUNCTUATION, EOU + 1)
    book = torch.tensor(
        [
            [rng.getrandbits(64) - (1 << 63), rng.randint(0, 64), rng.randint(0, 1)]
            for _ in range(rows)
        ],
        dtype=torch.int64,
    )
    book[columns[:, 0] == 0] = 0
    fired = 0
    for _ in range(units):
        lengths = torch.tensor([rng.randint(0, frames) for _ in range(rows)])
        counts = torch.zeros(rows, frames, dtype=torch.int32)
        tokens = torch.zeros(rows, frames * 10, dtype=torch.int32)
        for r in range(rows):
            for f in range(frames):
                counts[r, f] = 5 if f >= int(lengths[r]) else int(rng.random() < 0.05)
            flat = _random_frame_labels(rng, int(counts[r].sum()))
            tokens[r, : len(flat)] = torch.tensor(flat, dtype=torch.int32)
        kwargs = dict(
            frame_emission_counts=counts,
            valid_frame_lengths=lengths,
            token_ids=tokens,
            token_lengths=counts.sum(1).to(torch.int32),
            token_values=torch.zeros(rows, frames * 10, 2, dtype=torch.float32),
            final_tail=torch.tensor([rng.random() < 0.1 for _ in range(rows)]),
            window_frames=columns[:, 0],
            min_blank_frames=columns[:, 1],
            mask=columns[:, 2],
            row_clean=torch.tensor([rng.random() < 0.95 for _ in range(rows)]),
        )
        cpu = observe_chunk_tensors(
            book=book,
            policy_table=table,
            punctuation_table=punctuation,
            eou_token_id=EOU,
            **kwargs,
        )
        gpu = observe_chunk_tensors(
            book=book.cuda(),
            policy_table=table.cuda(),
            punctuation_table=punctuation.cuda(),
            eou_token_id=EOU,
            **{k: v.cuda() for k, v in kwargs.items()},
        )
        torch.cuda.synchronize()
        for name in ("book", "is_eou", "token_ids", "token_lengths", "overflow"):
            assert torch.equal(getattr(gpu, name).cpu(), getattr(cpu, name)), name
        assert torch.equal(gpu.token_values.cpu(), cpu.token_values)
        fired += int(cpu.is_eou.sum())
        book = cpu.book
    assert fired, "the comparison is vacuous: nothing fired"


def test_eou_appended_after_labels_with_control_values():
    counts = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.int32)
    book = torch.tensor([[0, 0, 0], [-1, 64, 1]], dtype=torch.int64)
    tokens = torch.tensor([[11, 0, 0], [0, 0, 0]], dtype=torch.int32)
    values = torch.tensor(
        [[[0.75, 0.0], [0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0]] * 3], dtype=torch.float32
    )
    policy = EndpointPolicy.window(3)
    step = _tensor_step(
        book,
        counts,
        torch.tensor([4, 4]),
        policies=[policy, policy],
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
    # An EOU resets hist, seen and has_label.
    assert step.book.tolist() == [[0, 0, 0], [0, 0, 0]]


def test_unclean_row_keeps_the_book():
    book = torch.tensor([[-1, 64, 1], [5, 3, 1]], dtype=torch.int64)
    counts = torch.zeros(2, 4, dtype=torch.int32)
    policy = EndpointPolicy.window(1)
    step = _tensor_step(
        book,
        counts,
        torch.tensor([4, 4]),
        policies=[policy, policy],
        clean=torch.tensor([False, False]),
    )
    assert step.is_eou.tolist() == [False, False]
    assert torch.equal(step.book, book)


def _flagged(triples, *, counts=None, book=None):
    """Run one unit through the tensor form for rows of ``(T, K, mask)``
    triples; with no ``counts`` every row's unit is one blank frame."""
    rows = len(triples)
    columns = torch.tensor(triples, dtype=torch.int64)
    if counts is None:
        counts = torch.zeros(rows, 1, dtype=torch.int32)
    return observe_chunk_tensors(
        book=(
            torch.tensor([[0, 64, 1]] * rows, dtype=torch.int64)
            if book is None
            else book
        ),
        frame_emission_counts=counts,
        valid_frame_lengths=torch.full((rows,), counts.shape[1], dtype=torch.int64),
        token_ids=torch.zeros(rows, 2, dtype=torch.int32),
        token_lengths=torch.zeros(rows, dtype=torch.int32),
        final_tail=torch.zeros(rows, dtype=torch.bool),
        window_frames=columns[:, 0],
        min_blank_frames=columns[:, 1],
        mask=columns[:, 2],
        policy_table=policy_table(),
        punctuation_table=NO_PUNCTUATION,
        eou_token_id=EOU,
        row_clean=torch.ones(rows, dtype=torch.bool),
    )


#: ``(T, K, mask)`` triples admission cannot produce: each differs from the
#: host table's row ``T`` (or ``T`` is outside 0 to 64).
_BAD_TRIPLES = {
    "T 65": (65, 64, -1),
    "T -1": (-1, 1, 1),
    "disabled T with a K": (0, 1, 0),
    "disabled T with a mask": (0, 0, 1),
    "wrong K, low": (10, 1, 1023),
    "wrong K, high": (10, 11, 1023),
    "zero mask": (10, 10, 0),
    "wrong mask": (10, 10, 511),
    "wide mask": (10, 10, 2047),
    "T 64, wrong mask": (64, 63, (1 << 63) - 1),
    "T 64, wrong K": (64, 64, -1),
    "T 1, wrong mask": (1, 1, 3),
}


@pytest.mark.parametrize("name", list(_BAD_TRIPLES))
# @spec PORT-SEG-002, REG-STATE-020
def test_a_policy_admission_cannot_produce_is_flagged(name):
    """The device flags any triple that is not exactly a host-valid one, and
    the row neither fires nor advances its book: ``(10, 1, 1023)`` would
    fire after one blank frame if only ``1 <= K <= T`` were checked. The host
    check refuses the same triples."""
    triple = _BAD_TRIPLES[name]
    book = torch.tensor([[-1, 64, 1]], dtype=torch.int64)
    step = _flagged([triple], book=book.clone())
    assert step.overflow.tolist() == [True]
    assert step.is_eou.tolist() == [False]
    assert torch.equal(step.book, book)
    t, k, m = (torch.tensor([v]) for v in triple)
    assert valid_policy_columns(t, k, m).tolist() == [False]


# @spec PORT-SEG-002
def test_every_admitted_triple_passes_the_device_check():
    triples = [(0, 0, 0)] + [EndpointPolicy.window(t).columns() for t in range(1, 65)]
    step = _flagged(triples)
    assert not bool(step.overflow.any())
    columns = torch.tensor(triples, dtype=torch.int64)
    assert bool(valid_policy_columns(columns[:, 0], columns[:, 1], columns[:, 2]).all())


# @spec PORT-SEG-002
def test_the_policy_table_is_the_host_computation():
    """Row ``T`` of the table is ``(K, mask)`` of the window policy of ``T``,
    row 0 the disabled ``(0, 0)``; the table is ``[65, 2]`` ``int64``."""
    table = policy_table()
    assert table.dtype == torch.int64 and tuple(table.shape) == (65, 2)
    assert table[0].tolist() == [0, 0]
    for t in range(1, 65):
        assert table[t].tolist() == [min_blank_frames(t), window_mask(t)]
        assert (MIN_BLANK_TABLE[t], MASK_TABLE[t]) == (
            min_blank_frames(t),
            window_mask(t),
        )


def test_a_policy_table_of_another_shape_is_refused():
    with pytest.raises(ValueError, match="policy table"):
        observe_chunk_tensors(
            book=torch.zeros(1, 3, dtype=torch.int64),
            frame_emission_counts=torch.zeros(1, 1, dtype=torch.int32),
            valid_frame_lengths=torch.ones(1, dtype=torch.int64),
            token_ids=torch.zeros(1, 2, dtype=torch.int32),
            token_lengths=torch.zeros(1, dtype=torch.int32),
            final_tail=torch.zeros(1, dtype=torch.bool),
            window_frames=torch.zeros(1, dtype=torch.int64),
            min_blank_frames=torch.zeros(1, dtype=torch.int64),
            mask=torch.zeros(1, dtype=torch.int64),
            policy_table=policy_table()[:64],
            punctuation_table=NO_PUNCTUATION,
            eou_token_id=EOU,
            row_clean=torch.ones(1, dtype=torch.bool),
        )


def test_a_row_does_not_depend_on_its_neighbours():
    counts = torch.tensor([[0, 0, 0, 0], [1, 0, 1, 1], [0, 0, 0, 0]], dtype=torch.int32)
    book = torch.tensor([[0, 4, 1], [0, 0, 0], [-1, 64, 1]], dtype=torch.int64)
    policies = [
        EndpointPolicy.window(2),
        EndpointPolicy.disabled(),
        EndpointPolicy.window(64),
    ]
    lengths = torch.tensor([4, 4, 2])
    full = _tensor_step(book, counts, lengths, policies=policies)
    assert full.is_eou.tolist() == [True, False, True]
    for r in range(3):
        alone = _tensor_step(
            book[r : r + 1],
            counts[r : r + 1],
            lengths[r : r + 1],
            policies=policies[r : r + 1],
        )
        assert torch.equal(alone.book[0], full.book[r])
        assert bool(alone.is_eou[0]) == bool(full.is_eou[r])


# ---------------------------------------------------------------------------
# T1, local leg: NeMo label goldens through the model's detector and an
# independent replay

GOLDENS = Path(__file__).parent / "data" / "eou_window_goldens_la1.json"
#: ``stop_history`` 160, 800 and 4500 ms: ``T = max(1, (ms + 40) // 80)``.
T1_WINDOWS = {160: 2, 800: 10, 4500: 56}


def _independent_replay(
    unit_labels: list[list[tuple[int, int]]],
    unit_frames: int,
    window: int,
    punctuation: frozenset[int],
) -> tuple[list[bool], list[list[int]]]:
    """Design 4.1 restated as a list of frames: per unit end, fire when the
    segment holds a counted label, at least ``window`` frames passed since
    the last EOU (or the start), and at least ``ceil(0.98 * window)`` of the
    last ``window`` of them emitted no counted label; a label in
    ``punctuation`` is not counted (A14); the final tail never fires; an EOU
    starts a new list. Returns the per-unit decisions and the segments."""
    need = -(-98 * window // 100)
    since: list[bool] = []  # one entry per frame since the last EOU: blank?
    decisions: list[bool] = []
    segments: list[list[int]] = [[]]
    last = len(unit_labels) - 1
    for u, labels in enumerate(unit_labels):
        label_frames = {
            frame - u * unit_frames
            for token, frame in labels
            if token not in punctuation
        }
        since += [f not in label_frames for f in range(unit_frames)]
        segments[-1] += [token for token, _ in labels]
        has = not all(since)
        fire = (
            u != last and has and len(since) >= window and sum(since[-window:]) >= need
        )
        decisions.append(fire)
        if fire:
            since = []
            segments.append([])
    return decisions, segments


def _model_replay(
    unit_labels: list[list[tuple[int, int]]],
    unit_frames: int,
    window: int,
    punctuation: torch.Tensor,
) -> tuple[list[bool], list[list[int]]]:
    """The tensor form, as the transaction runs it, one unit at a time."""
    policy = EndpointPolicy.window(window)
    book = torch.zeros(1, 3, dtype=torch.int64)
    decisions: list[bool] = []
    segments: list[list[int]] = [[]]
    last = len(unit_labels) - 1
    for u, labels in enumerate(unit_labels):
        counts = torch.zeros(1, unit_frames, dtype=torch.int32)
        for _, frame in labels:
            counts[0, frame - u * unit_frames] += 1
        tokens = torch.tensor(
            [[token for token, _ in labels] + [0]],
            dtype=torch.int32,
        )
        step = _tensor_step(
            book,
            counts,
            torch.tensor([unit_frames]),
            policies=[policy],
            final_tail=torch.tensor([u == last]),
            tokens=tokens,
            token_lengths=torch.tensor([len(labels)], dtype=torch.int32),
            punctuation=punctuation,
        )
        book = step.book
        emitted = step.token_ids[0, : int(step.token_lengths[0])].tolist()
        fired = bool(step.is_eou[0])
        assert (emitted[-1:] == [EOU]) is fired
        segments[-1] += emitted[:-1] if fired else emitted
        decisions.append(fired)
        if fired:
            segments.append([])
    return decisions, segments


def _golden_units() -> tuple[int, dict[str, list[list[tuple[int, int]]]]]:
    doc = json.loads(GOLDENS.read_text())
    unit_frames = doc["unit_frames"]
    units: dict[str, list[list[tuple[int, int]]]] = {}
    for name, fixture in sorted(doc["fixtures"].items()):
        unit_labels: list[list[tuple[int, int]]] = [
            [] for _ in range(fixture["n_units"])
        ]
        for token, frame in fixture["labels"]:
            unit_labels[frame // unit_frames].append((token, frame))
        units[name] = unit_labels
    return unit_frames, units


# @spec PORT-SEG-002, PORT-SEG-003
@pytest.mark.parametrize("counted", ["a14", "every-label"])
def test_t1_goldens_replay_equal_through_the_detector_and_an_independent_replay(
    counted,
):
    """T1, local leg: the detector's tensor form over the golden lookahead-1
    labels equals an independent replay of the rule, with the served
    vocabulary's punctuation labels without an opening mark blank (A14), and
    also with every label counted, the rule before A14. The leg on the
    plugin's own labels, and T15, run on the GPU lane."""
    ids = frozenset(SERVED_PUNCTUATION) if counted == "a14" else frozenset()
    table = punctuation_table(ids, EOU + 1)
    doc = json.loads(GOLDENS.read_text())
    unit_frames = doc["unit_frames"]
    fixtures = doc["fixtures"]
    assert len(fixtures) == 65
    differences = []
    fires = 0
    for name, fixture in sorted(fixtures.items()):
        unit_labels: list[list[tuple[int, int]]] = [
            [] for _ in range(fixture["n_units"])
        ]
        for token, frame in fixture["labels"]:
            unit_labels[frame // unit_frames].append((token, frame))
        for stop_ms, window in T1_WINDOWS.items():
            assert max(1, (stop_ms + 40) // 80) == window
            model = _model_replay(unit_labels, unit_frames, window, table)
            independent = _independent_replay(unit_labels, unit_frames, window, ids)
            fires += sum(model[0])
            if model != independent:
                differences.append((name, stop_ms))
            # Endpointing never moves or drops a label.
            assert [t for s in model[1] for t in s] == [
                token for token, _ in fixture["labels"]
            ]
    assert differences == []
    assert fires > 100, fires


# @spec PORT-SEG-002
def test_t1_goldens_a14_closes_earlier_and_never_later():
    """On the golden lookahead-1 labels, A14 changes the detector's
    decisions (the comparison above is not vacuous), and on these goldens it
    never delays a close: each fixture's first EOU comes no later than with
    every label counted. That is an observation on these labels, not a
    property of A14: A14 also stops a mark from setting ``has_label``, so in
    general a stream that opens with marks alone could reach its first EOU
    later than with every label counted."""
    unit_frames, units = _golden_units()
    served = punctuation_table(SERVED_PUNCTUATION, EOU + 1)
    changed = 0
    for name, unit_labels in units.items():
        for window in T1_WINDOWS.values():
            a14 = _model_replay(unit_labels, unit_frames, window, served)[0]
            before = _model_replay(unit_labels, unit_frames, window, NO_PUNCTUATION)[0]
            changed += a14 != before
            if True in before:
                assert True in a14 and a14.index(True) <= before.index(True), (
                    name,
                    window,
                )
    assert changed > 0
