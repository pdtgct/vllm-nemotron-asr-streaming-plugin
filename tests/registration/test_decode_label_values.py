# SPDX-License-Identifier: Apache-2.0
"""Per-label values from the RNN-T decode (design 3.2, ``frame`` and ``confidence``).

Each emitted label carries the entropy confidence of the decode trip that
emitted it and the index, within the unit, of the encoder frame that trip
decoded. The oracle is a separately written single-row greedy loop.
"""

from __future__ import annotations

import pytest
import torch

from vllm_nemotron_asr_streaming.nemotron_asr.label_values import (
    entropy_confidence_reference,
)
from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
    DecodeState,
    Joint,
    Predictor,
    decode_compact_active_frames,
    decode_dense_masked_frames,
)

V, ENC, PRED, JOINT, LAYERS, MAX_SYMBOLS = 24, 12, 10, 16, 1, 3


def _model(seed: int):
    torch.manual_seed(seed)
    predictor = Predictor(vocab_size=V, pred_hidden=PRED, pred_rnn_layers=LAYERS)
    joint = Joint(enc_hidden=ENC, pred_hidden=PRED, joint_hidden=JOINT, vocab_size=V)
    with torch.no_grad():
        # A weaker blank so that frames emit labels and some emit several.
        joint.joint_net[1].bias[V] -= 1.5
    return predictor.eval(), joint.eval()


def _oracle(enc, length, predictor, joint, state):
    """One row: the greedy loop, recording (label, confidence, frame)."""
    h, c, last = state
    out = []
    pred_out, (ph, pc) = predictor.step(last.view(1), (h, c))
    for t in range(length):
        for _ in range(MAX_SYMBOLS):
            logits = joint.logits(enc[t].view(1, -1), pred_out)
            label = int(logits.argmax(-1))
            if label == V:
                break
            out.append((label, float(entropy_confidence_reference(logits)[0]), t))
            h, c, last = ph, pc, torch.tensor([label])
            pred_out, (ph, pc) = predictor.step(last, (h, c))
    return out


@pytest.mark.parametrize(
    "decode", [decode_dense_masked_frames, decode_compact_active_frames]
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_values_follow_the_emitting_trip(decode, seed):
    predictor, joint = _model(seed)
    rows, frames = 5, 7
    gen = torch.Generator().manual_seed(100 + seed)
    enc = torch.randn(rows, frames, ENC, generator=gen) * 2
    lengths = torch.tensor([7, 4, 0, 7, 1])
    state = DecodeState(
        h=torch.randn(LAYERS, rows, PRED, generator=gen),
        c=torch.randn(LAYERS, rows, PRED, generator=gen),
        last_label=torch.tensor([V, 3, V, 5, V]),
    )
    with torch.no_grad():
        result = decode(enc, lengths, predictor, joint, state, max_symbols=MAX_SYMBOLS)
        emitted_any = False
        for r in range(rows):
            expected = _oracle(
                enc[r],
                int(lengths[r]),
                predictor,
                joint,
                (state.h[:, r : r + 1], state.c[:, r : r + 1], state.last_label[r]),
            )
            n = int(result.token_lengths[r])
            assert n == len(expected)
            emitted_any |= n > 0
            assert result.token_ids[r, :n].tolist() == [e[0] for e in expected]
            assert result.token_frames[r, :n].tolist() == [e[2] for e in expected]
            torch.testing.assert_close(
                result.token_confidence[r, :n],
                torch.tensor([e[1] for e in expected]),
                atol=1e-5,
                rtol=0,
            )
            assert torch.all(result.token_confidence[r, n:] == 0)
            assert torch.all(result.token_frames[r, n:] == 0)
            # The frame of every label agrees with the per-frame counts.
            counts = torch.bincount(result.token_frames[r, :n].long(), minlength=frames)
            assert torch.equal(counts.to(torch.int32), result.frame_emission_counts[r])
        assert emitted_any
    assert result.token_confidence.dtype == torch.float32
    assert result.token_frames.dtype == torch.int32


def test_dense_and_compact_values_agree():
    predictor, joint = _model(4)
    gen = torch.Generator().manual_seed(9)
    enc = torch.randn(3, 4, ENC, generator=gen) * 2
    lengths = torch.tensor([4, 2, 3])
    state = DecodeState(
        h=torch.zeros(LAYERS, 3, PRED),
        c=torch.zeros(LAYERS, 3, PRED),
        last_label=torch.full((3,), V),
    )
    with torch.no_grad():
        dense = decode_dense_masked_frames(
            enc, lengths, predictor, joint, state, max_symbols=MAX_SYMBOLS
        )
        compact = decode_compact_active_frames(
            enc, lengths, predictor, joint, state, max_symbols=MAX_SYMBOLS
        )
    assert torch.equal(dense.token_ids, compact.token_ids)
    assert torch.equal(dense.token_frames, compact.token_frames)
    torch.testing.assert_close(
        dense.token_confidence, compact.token_confidence, atol=1e-6, rtol=0
    )
