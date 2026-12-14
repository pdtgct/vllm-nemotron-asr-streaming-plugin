# SPDX-License-Identifier: Apache-2.0
"""The frontend commits NeMo's inference-pipeline chunks (PORT-FEAT-004).

The commit rule restates public NeMo's cache-aware inference pipeline
(NeMo ``981fd4e``, ``nemo/collections/asr/inference``): every chunk of
``C = 8(L + 1)`` mel frames commits ``C`` frames, the stream's first
included; the final chunk is zero-padded to one chunk and commits
``floor(v / 160)`` frames for ``v`` valid samples (``mono_stream.py``
``pad_last_frame``, ``cache_feature_bufferer.py`` ``preprocess``); every
chunk's encoder input carries the geometry's ``P``-frame prefix and drops two
outputs, and the final chunk keeps every output it yields. The encoder-count
assertions apply the subsampling formula without executing the encoder: a
length ``x`` becomes ``g(x)``, three steps of ``x // 2 + 1`` (``calc_length``
in ``subsampling.py``). The feature values themselves are pinned bitwise
against the pipeline in ``tests/registration/test_frontend_inference_pipeline.py``.

The tests drive ``advance_frontend`` the way the packer segments a stream:
one regular unit per complete ``C * 160`` samples, then one final tail with
the residual samples, possibly none. They need only this package and torch.
"""

from __future__ import annotations

import pytest
import torch

LOOKAHEADS = (0, 1, 3, 6, 13)
HOP = 160
N_FFT = 512
DROP = 2


def g(x: int) -> int:
    for _ in range(3):
        x = x // 2 + 1
    return x


def prefix(lookahead: int) -> int:
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        pre_encode_prefix_frames,
    )

    return pre_encode_prefix_frames(lookahead)


def encoder_frames(chunks: list[int], lookahead: int) -> int:
    """Encoder outputs of a chunk sequence: every chunk with the ``P``-frame
    prefix and a two-output drop."""
    p = prefix(lookahead)
    return sum(max(g(n + p) - DROP, 0) for n in chunks if n > 0)


def _featurizer():
    from vllm_nemotron_asr_streaming.nemotron_asr.featurizer import MelFeaturizer

    gen = torch.Generator().manual_seed(7)
    filterbank = torch.rand(128, N_FFT // 2 + 1, generator=gen)
    return MelFeaturizer(filterbank=filterbank, window=torch.hann_window(400))


def _drive(lookahead: int, lengths: list[int]):
    """Run each stream through regular units and its final tail, batched.
    Returns per-stream commit counts and the counters."""
    from vllm_nemotron_asr_streaming.nemotron_asr import frontend

    cadence = 8 * (lookahead + 1)
    unit = cadence * HOP
    feat = _featurizer()
    gen = torch.Generator().manual_seed(lookahead)
    audio = [0.1 * torch.randn(n, generator=gen) for n in lengths]
    regular = [n // unit for n in lengths]
    rows = len(lengths)
    raw_tail = torch.zeros(rows, HOP)
    mel_tail = torch.zeros(rows, 128, frontend.MEL_TAIL_FRAMES)
    counters = torch.zeros(rows, 8, dtype=torch.long)
    counts = [[] for _ in lengths]
    for step in range(max(regular) + 1):
        samples = torch.zeros(rows, unit)
        valid = torch.zeros(rows, dtype=torch.long)
        final = torch.zeros(rows, dtype=torch.bool)
        target = torch.zeros(rows, dtype=torch.long)
        for b in range(rows):
            if step < regular[b]:
                samples[b] = audio[b][step * unit : (step + 1) * unit]
                valid[b] = unit
                target[b] = frontend.cadence_boundary(step + 1, lookahead=lookahead)
            elif step == regular[b]:
                rest = audio[b][step * unit :]
                samples[b, : rest.numel()] = rest
                valid[b] = rest.numel()
                final[b] = True
        _, committed, status = frontend.advance_frontend(
            feat,
            samples,
            valid,
            final,
            target,
            raw_tail=raw_tail,
            mel_tail=mel_tail,
            counters=counters,
            cadence_frames=cadence,
            pad_frames=cadence,
        )
        for b in range(rows):
            if step <= regular[b]:
                assert int(status[b]) == 0, (lengths[b], step, int(status[b]))
                counts[b].append(int(committed[b]))
    return counts, counters


def _lengths(lookahead: int) -> list[int]:
    """Every valid-length residue modulo C over three cadences, at sample
    offsets 0 and 159 within the last hop."""
    cadence = 8 * (lookahead + 1)
    out = []
    for k in range(3):
        for j in range(cadence):
            for offset in (0, HOP - 1):
                n = (k * cadence + j) * HOP + offset
                if n > 0:
                    out.append(n)
    return out


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", LOOKAHEADS)
def test_the_commits_follow_the_pipeline_at_every_remainder(lookahead):
    cadence = 8 * (lookahead + 1)
    lengths = _lengths(lookahead)
    counts, _ = _drive(lookahead, lengths)
    for n, seq in zip(lengths, counts):
        k, v = divmod(n, cadence * HOP)
        assert seq == [cadence] * k + [v // HOP], (n, seq)


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", LOOKAHEADS)
def test_the_encoder_frame_count_is_the_pipelines(lookahead):
    """Each regular chunk yields ``L + 1`` frames and the final chunk
    ``g(P + floor(v / 160)) − 2``."""
    cadence = 8 * (lookahead + 1)
    lengths = _lengths(lookahead)
    counts, _ = _drive(lookahead, lengths)
    p = prefix(lookahead)
    for n, seq in zip(lengths, counts):
        k, v = divmod(n, cadence * HOP)
        final = max(g(p + v // HOP) - DROP, 0) if v // HOP else 0
        assert encoder_frames(seq, lookahead) == k * (lookahead + 1) + final, (n, seq)


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", LOOKAHEADS)
def test_a_stream_ending_on_a_cadence_sends_an_empty_final(lookahead):
    cadence = 8 * (lookahead + 1)
    lengths = [k * cadence * HOP for k in (1, 2, 3)]
    counts, _ = _drive(lookahead, lengths)
    for n, seq in zip(lengths, counts):
        assert seq[-1] == 0, (n, seq)
        assert encoder_frames(seq, lookahead) == len(seq[:-1]) * (lookahead + 1)


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", (0, 3))
def test_a_stream_under_one_hop_commits_nothing(lookahead):
    counts, _ = _drive(lookahead, [1, 80, HOP - 1])
    assert counts == [[0], [0], [0]]


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", (0, 3, 13))
def test_the_counter_invariant_holds_for_every_finalized_stream(lookahead):
    from vllm_nemotron_asr_streaming.nemotron_asr import frontend
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        _counter_invariant_rows,
    )

    cadence = 8 * (lookahead + 1)
    lengths = _lengths(lookahead)
    _, counters = _drive(lookahead, lengths)
    counters[:, frontend.CTR_ENCODED_MEL_FRAMES] = counters[
        :, frontend.CTR_COMMITTED_MEL_FRAMES
    ]
    counters[:, frontend.CTR_EXPECTED_CHUNK_SEQUENCE] = (
        torch.tensor(lengths) // (cadence * HOP) + 1
    )

    def bad(c):
        return _counter_invariant_rows(
            c,
            raw_tail_capacity=HOP,
            mel_tail_capacity=frontend.MEL_TAIL_FRAMES,
            hop_length=HOP,
            cadence_frames=torch.full((len(lengths),), cadence),
        )

    for i, n in enumerate(lengths):
        assert int(counters[i, frontend.CTR_COMMITTED_MEL_FRAMES]) == n // HOP
    assert not bool(bad(counters).any())
    # A finalized state seven frames short of every whole hop is not legal.
    started = [i for i, n in enumerate(lengths) if n >= cadence * HOP]
    assert started
    old = counters.clone()
    old[started, frontend.CTR_COMMITTED_MEL_FRAMES] -= 7
    old[started, frontend.CTR_ENCODED_MEL_FRAMES] -= 7
    assert bool(bad(old)[started].all())


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", (0, 3))
def test_a_malformed_regular_row_is_masked_with_its_status(lookahead):
    """A regular row must carry exactly one chunk of samples and target one
    chunk past its committed frames; otherwise it commits nothing, leaves
    its state unchanged and reports ``ROW_STATUS_CHUNK_SAMPLES`` or
    ``ROW_STATUS_TARGET_ORDER``. A well-formed row in the same batch
    commits."""
    from vllm_nemotron_asr_streaming.nemotron_asr import frontend

    cadence = 8 * (lookahead + 1)
    unit = cadence * HOP
    gen = torch.Generator().manual_seed(11)
    samples = 0.1 * torch.randn(3, unit, generator=gen)
    valid = torch.tensor([unit, unit - 1, unit])
    final = torch.zeros(3, dtype=torch.bool)
    target = torch.tensor([cadence, cadence, cadence - 1])
    raw_tail = torch.zeros(3, HOP)
    mel_tail = torch.zeros(3, 128, frontend.MEL_TAIL_FRAMES)
    counters = torch.zeros(3, 8, dtype=torch.long)
    before = (raw_tail.clone(), mel_tail.clone(), counters.clone())
    _, committed, status = frontend.advance_frontend(
        _featurizer(),
        samples,
        valid,
        final,
        target,
        raw_tail=raw_tail,
        mel_tail=mel_tail,
        counters=counters,
        cadence_frames=cadence,
        pad_frames=cadence,
    )
    assert status.tolist() == [
        0,
        frontend.ROW_STATUS_CHUNK_SAMPLES,
        frontend.ROW_STATUS_TARGET_ORDER,
    ]
    assert committed.tolist() == [cadence, 0, 0]
    for now, then in zip((raw_tail, mel_tail, counters), before):
        assert torch.equal(now[1:], then[1:])
    assert int(counters[0, frontend.CTR_COMMITTED_MEL_FRAMES]) == cadence
