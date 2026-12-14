# SPDX-License-Identifier: Apache-2.0
"""The final tail takes NeMo's cache-aware buffer walk's chunks (PORT-FEAT-004).

The chunk selector mirrors NeMo's ``CacheAwareStreamingAudioBuffer``
(``nemo/collections/asr/parts/utils/streaming_utils.py``), restated from
the public source. For ``N > 0`` samples the centered STFT has ``M + 1``
columns, ``M = N // 160`` of them valid; the preprocessor masks the last to
zero. The buffer steps over all ``M + 1`` columns: a first chunk of
``8L + 1`` columns that needs one column, then ``C = 8(L + 1)``-column
chunks that each need eight, and it stops at a shorter chunk. NeMo's
buffer records the physical width as each chunk's length; this port
deliberately supplies the logical (valid) length instead. The encoder-count
assertions apply the subsampling formula without executing the encoder: a
length ``x`` becomes ``g(x)``, three steps of ``x // 2 + 1`` (``calc_length``
in ``subsampling.py``), and every chunk after the first carries nine
pre-encode frames and drops two outputs.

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
PRE_ENCODE = 9
DROP = 2


def g(x: int) -> int:
    for _ in range(3):
        x = x // 2 + 1
    return x


def nemo_walk(m: int, lookahead: int) -> list[int]:
    """Valid frames of each chunk NeMo's buffer yields for ``m >= 1`` valid
    frames (``m + 1`` physical columns)."""
    width = m + 1
    cadence = 8 * (lookahead + 1)
    idx, chunks = 0, []
    while idx < width:
        size = 8 * lookahead + 1 if idx == 0 else cadence
        need = 1 if idx == 0 else 8
        if min(size, width - idx) < need:
            break
        chunks.append(max(0, min(m - idx, size)))
        idx += size
    return chunks


def encoder_frames(chunks: list[int]) -> int:
    """Encoder outputs of a chunk sequence: the first without pre-encode
    frames or drop, every later one with nine frames and a two-output drop."""
    return sum(
        g(n) if i == 0 else g(n + PRE_ENCODE) - DROP for i, n in enumerate(chunks)
    )


def _featurizer():
    from vllm_nemotron_asr_streaming.nemotron_asr.featurizer import MelFeaturizer

    gen = torch.Generator().manual_seed(7)
    filterbank = torch.rand(128, N_FFT // 2 + 1, generator=gen)
    return MelFeaturizer(filterbank=filterbank, window=torch.hann_window(400))


def _drive(lookahead: int, lengths: list[int]):
    """Run each stream through regular units and its final tail, batched.
    Returns per-stream commit counts, committed frames and the counters."""
    from vllm_nemotron_asr_streaming.nemotron_asr import frontend

    cadence = 8 * (lookahead + 1)
    unit = cadence * HOP
    feat = _featurizer()
    gen = torch.Generator().manual_seed(lookahead)
    audio = [0.1 * torch.randn(n, generator=gen) for n in lengths]
    regular = [n // unit for n in lengths]
    rows = len(lengths)
    raw_tail = torch.zeros(rows, PRE_ENCODE * HOP + N_FFT + 1)
    mel_tail = torch.zeros(rows, 128, frontend.MEL_TAIL_FRAMES)
    counters = torch.zeros(rows, 8, dtype=torch.long)
    counts = [[] for _ in lengths]
    frames = [[] for _ in lengths]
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
        mel, committed, status = frontend.advance_frontend(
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
                n = int(committed[b])
                counts[b].append(n)
                frames[b].append(mel[b, :, :n])
    return feat, audio, counts, frames, counters


def _lengths(lookahead: int) -> list[int]:
    """Every valid-length residue modulo C over three cadences, at sample
    offsets 0 and 159 within the last hop; streams under one hop excluded."""
    cadence = 8 * (lookahead + 1)
    out = []
    for k in range(3):
        for j in range(cadence):
            for offset in (0, HOP - 1):
                n = (k * cadence + j) * HOP + offset
                if n >= HOP:
                    out.append(n)
    return out


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", LOOKAHEADS)
def test_the_commits_equal_the_reference_walk_at_every_remainder(lookahead):
    lengths = _lengths(lookahead)
    _, _, counts, _, _ = _drive(lookahead, lengths)
    for n, seq in zip(lengths, counts):
        expected = [c for c in nemo_walk(n // HOP, lookahead) if c]
        assert [c for c in seq if c] == expected, (n, seq, expected)


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", LOOKAHEADS)
def test_a_stream_ending_on_a_cadence_keeps_its_last_encoder_frame(lookahead):
    cadence = 8 * (lookahead + 1)
    lengths = [k * cadence * HOP + offset for k in (1, 2, 3) for offset in (0, 1, 159)]
    _, _, counts, _, _ = _drive(lookahead, lengths)
    for n, seq in zip(lengths, counts):
        m = n // HOP
        assert seq[-1] == 7, (n, seq)
        assert encoder_frames([c for c in seq if c]) == g(m), (n, seq)


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", LOOKAHEADS)
def test_the_encoder_frame_count_is_the_whole_utterance_count_for_m_mod_8_of_0_or_1(
    lookahead,
):
    """The encoder receives valid lengths, so where the reference buffer would
    count its masked column (a final chunk whose valid plus pre-encode frames
    are 1 mod 8), the count stays the whole-utterance pass's ``g(M)``."""
    lengths = _lengths(lookahead)
    _, _, counts, _, _ = _drive(lookahead, lengths)
    checked = 0
    for n, seq in zip(lengths, counts):
        m = n // HOP
        if m % 8 in (0, 1):
            assert encoder_frames([c for c in seq if c]) == g(m), (n, seq)
            checked += 1
    assert checked


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", (0, 3, 13))
def test_committed_frames_are_the_valid_whole_utterance_frames(lookahead):
    lengths = _lengths(lookahead)[:: max(1, lookahead)]
    feat, audio, counts, frames, counters = _drive(lookahead, lengths)
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
        CTR_COMMITTED_MEL_FRAMES,
    )

    for b, n in enumerate(lengths):
        m = n // HOP
        total = sum(counts[b])
        assert total == int(counters[b, CTR_COMMITTED_MEL_FRAMES]) <= m, (n, total)
        whole, mel_len = feat(audio[b].unsqueeze(0), torch.tensor([n]))
        assert int(mel_len[0]) == m
        got = torch.cat(frames[b], dim=1)
        torch.testing.assert_close(got, whole[0, :, :total], atol=1e-4, rtol=1e-5)


# @spec PORT-FEAT-004
@pytest.mark.parametrize("lookahead", (0, 3))
def test_a_stream_under_one_hop_commits_nothing(lookahead):
    _, _, counts, _, _ = _drive(lookahead, [1, 80, HOP - 1])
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
    _, _, _, _, counters = _drive(lookahead, lengths)
    counters[:, frontend.CTR_ENCODED_MEL_FRAMES] = counters[
        :, frontend.CTR_COMMITTED_MEL_FRAMES
    ]
    counters[:, frontend.CTR_EXPECTED_CHUNK_SEQUENCE] = (
        torch.tensor(lengths) // (cadence * HOP) + 1
    )

    def bad(c):
        return _counter_invariant_rows(
            c,
            raw_tail_capacity=PRE_ENCODE * HOP + N_FFT + 1,
            mel_tail_capacity=frontend.MEL_TAIL_FRAMES,
            hop_length=HOP,
            n_fft=N_FFT,
            cadence_frames=torch.full((len(lengths),), cadence),
        )

    on_cadence = [i for i, n in enumerate(lengths) if (n // HOP) % cadence == 0]
    assert on_cadence
    for i in on_cadence:
        assert int(counters[i, frontend.CTR_COMMITTED_MEL_FRAMES]) == lengths[i] // HOP
    assert not bool(bad(counters).any())
    # The previous rule's result for a stream ending on a cadence (seven
    # frames dropped) is no longer a legal finalized state.
    old = counters.clone()
    old[on_cadence, frontend.CTR_COMMITTED_MEL_FRAMES] -= 7
    old[on_cadence, frontend.CTR_ENCODED_MEL_FRAMES] -= 7
    assert bool(bad(old)[on_cadence].all())
