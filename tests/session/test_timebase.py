# SPDX-License-Identifier: Apache-2.0
"""Frame counts per unit (SESS-SEG-004) against the model's own encoder
length function and its final-tail commit rule, at every geometry."""

from __future__ import annotations

import pytest

from vllm_nemotron_asr_streaming.session.timebase import FrameGeometry, TimeBase

pytestmark = pytest.mark.engine

GEOMETRIES = [0, 1, 3, 6, 13]


def model_lengths():
    torch = pytest.importorskip("torch")
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import PRE_ENCODE_DROP
    from vllm_nemotron_asr_streaming.nemotron_asr.encoder import SubsamplingDwStriding
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import MEL_TAIL_FRAMES

    sub = SubsamplingDwStriding(feat_in=16, d_model=4, conv_channels=2)

    def n_u(count: int, *, first: bool) -> int:
        if count <= 0:
            return 0
        p, drop = (0, 0) if first else (MEL_TAIL_FRAMES, PRE_ENCODE_DROP)
        length = int(sub.output_lengths(torch.tensor([p + count]))[0]) - drop
        return max(length, 0)

    return n_u


def tail_count(committed: int, total_samples: int, cadence: int) -> int:
    """The model front end's final-tail commit, copied from
    ``nemotron_asr/frontend.py`` (``final_count``: a session-first final
    commits at most ``C - 7`` frames; a later one commits ``min(rest, C)``
    when at least 7 frames remain, else none). This copy must track that
    module: the encoder lengths come from the model itself, this rule does
    not."""
    remaining = total_samples // 160 - committed
    if committed == 0:
        return max(min(remaining, cadence - 7), 0)
    return min(remaining, cadence) if remaining >= 7 else 0


@pytest.mark.parametrize("r", GEOMETRIES)
def test_regular_units_commit_r_plus_one_frames(r):
    n_u = model_lengths()
    tb = TimeBase(FrameGeometry(right_context=r))
    c = 8 * (r + 1)
    assert tb.regular() == n_u(c - 7, first=True) == r + 1
    for _ in range(3):
        assert tb.regular() == n_u(c, first=False) == r + 1


@pytest.mark.parametrize("r", GEOMETRIES)
@pytest.mark.parametrize("units", [0, 1, 2])
def test_final_tails_match_the_model(r, units):
    n_u = model_lengths()
    g = FrameGeometry(right_context=r)
    c = 8 * (r + 1)
    for valid in sorted({0, 1, 159, 160, 1119, 1120, 1121, g.unit_samples - 1}):
        if valid >= g.unit_samples:
            continue
        tb = TimeBase(g)
        committed = 0
        for k in range(units):
            tb.regular()
            committed += c - 7 if k == 0 else c
        count = tail_count(committed, units * g.unit_samples + valid, c)
        expected = n_u(count, first=committed == 0)
        assert tb.final_tail(valid) == expected, (r, units, valid)
