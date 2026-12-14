# SPDX-License-Identifier: Apache-2.0
"""Frame counts per unit (SESS-SEG-004) against the model's own encoder
length function and its final-tail commit rule, at every geometry, and the
conversion of a label's unit-local frame to its stream frame."""

from __future__ import annotations

import pytest

from vllm_nemotron_asr_streaming.session.timebase import FrameGeometry, TimeBase

pytestmark = pytest.mark.engine

GEOMETRIES = [0, 1, 3, 6, 13]


def geometry(r: int) -> FrameGeometry:
    from vllm_nemotron_asr_streaming.session.factory import _frame_geometry

    return _frame_geometry(r)


def model_lengths(r: int):
    """``n_u`` from the model itself: its encoder's pre-encode length of the
    geometry's prefix plus the unit's frames, less the model's drop."""
    torch = pytest.importorskip("torch")
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import PRE_ENCODE_DROP
    from vllm_nemotron_asr_streaming.nemotron_asr.encoder import SubsamplingDwStriding
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        pre_encode_prefix_frames,
    )

    sub = SubsamplingDwStriding(feat_in=16, d_model=4, conv_channels=2)
    p = pre_encode_prefix_frames(r)

    def n_u(count: int) -> int:
        if count <= 0:
            return 0
        length = int(sub.output_lengths(torch.tensor([p + count]))[0])
        return max(length - PRE_ENCODE_DROP, 0)

    return n_u


def tail_count(valid_samples: int) -> int:
    """The model front end's final-tail commit, copied from
    ``nemotron_asr/frontend.py`` (``final_count``: every whole hop of the
    tail's valid samples). This copy must track that module: the encoder
    lengths come from the model itself, this rule does not."""
    return valid_samples // 160


@pytest.mark.parametrize("r", GEOMETRIES)
def test_the_factory_reads_the_prefix_width_of_the_geometry(r):
    assert geometry(r).prefix_frames == (8 if r == 0 else 9)


@pytest.mark.parametrize("r", GEOMETRIES)
def test_every_regular_unit_commits_r_plus_one_frames(r):
    n_u = model_lengths(r)
    tb = TimeBase(geometry(r))
    c = 8 * (r + 1)
    for _ in range(4):
        assert tb.regular() == n_u(c) == r + 1


@pytest.mark.parametrize("r", GEOMETRIES)
@pytest.mark.parametrize("units", [0, 1, 2])
def test_final_tails_match_the_model(r, units):
    n_u = model_lengths(r)
    g = geometry(r)
    lengths = {0, 1, 159, 160, 319, 320, 1119, 1120, 1121, g.unit_samples - 1}
    for valid in sorted(lengths):
        if valid >= g.unit_samples:
            continue
        tb = TimeBase(g)
        for _ in range(units):
            tb.regular()
        assert tb.final_tail(valid) == n_u(tail_count(valid)), (r, units, valid)


@pytest.mark.parametrize("r", GEOMETRIES)
def test_one_hop_of_final_tail_decodes_nothing_at_80_ms_and_one_frame_otherwise(r):
    assert TimeBase(geometry(r)).final_tail(160) == (0 if r == 0 else 1)


@pytest.mark.parametrize("r", GEOMETRIES)
def test_a_label_frame_converts_to_its_stream_frame(r):
    """``token_values.frame`` is the unit-local decoded-frame index; the
    stream frame is ``floor(O / s) + frame`` with ``O`` the real samples
    before the unit. Regular units advance ``O`` by ``n_u · s``, so unit
    ``k``'s local frame ``i`` is stream frame ``k(r + 1) + i``, the model's
    own global frame index; a padded unit advances ``O`` by its real samples
    only."""
    from vllm_nemotron_asr_streaming.session.segments import UnitFrames

    g = geometry(r)
    tb = TimeBase(g)
    s = g.frame_samples
    origin = 0
    for k in range(3):
        unit = UnitFrames(n_u=tb.regular(), real_samples=g.unit_samples)
        for i in range(unit.n_u):
            assert origin // s + i == k * (r + 1) + i
        origin += unit.real_samples
    assert origin == 3 * (r + 1) * s
    m = 700
    padded = UnitFrames(n_u=tb.regular(), real_samples=m, padded_b=tb.padded_frames(m))
    assert padded.padded_b == 1
    kept = [origin // s + i for i in range(padded.n_u) if i < padded.padded_b]
    origin += padded.real_samples
    after = origin // s
    assert kept and max(kept) <= after
    assert all(i * s < m for i in range(padded.padded_b))


# @spec SESS-SEG-004
@pytest.mark.parametrize(
    "r,k", [(r, k) for r in GEOMETRIES for k in range(1, r + 1) if k <= 3]
)
def test_the_padded_cut_keeps_a_frame_that_starts_in_real_audio(r, k):
    """``m = 1280k + 80`` real samples: the band ``1280k < m < 1280k + 160``
    where ``b = ceil(m / s) = k + 1`` and a cut by whole committed mel
    frames, ``ceil(floor(m / 160) / 8) = k``, differ. A label's time is its
    frame's start, so frame ``k`` starts at ``1280k``, inside the real audio,
    and a label there is a delayed emission of real speech; keeping it obeys
    the time contract (every kept label's time lies before the real audio
    sent), and dropping it would lose content and gain nothing for that
    contract."""
    g = geometry(r)
    s = g.frame_samples
    m = 1280 * k + 80
    assert m < g.unit_samples
    b = TimeBase(g).padded_frames(m)
    assert b == k + 1
    assert -(-(m // 160) // 8) == k, "the band where the two cuts differ"
    assert all(i * s < m for i in range(b))
    assert b * s >= m, "the first frame not kept starts past the real audio"
