# SPDX-License-Identifier: Apache-2.0
"""The compiled dense decode returns the eager decode's labels.

``experimental_decode_compile`` serves :func:`compiled_dense_masked_frames`
in place of :func:`decode_dense_masked_frames`. Labels, lengths, frames and
per-frame counts must match exactly; the predictor state and confidences
agree to rounding.
"""

from __future__ import annotations

import pytest
import torch

from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
    DecodeState,
    Joint,
    Predictor,
    compiled_dense_masked_frames,
    decode_dense_masked_frames,
)

pytestmark = pytest.mark.gpu

V, ENC, PRED, JOINT, LAYERS = 64, 32, 24, 48, 2


def _model(seed: int, device: torch.device):
    torch.manual_seed(seed)
    predictor = Predictor(vocab_size=V, pred_hidden=PRED, pred_rnn_layers=LAYERS)
    joint = Joint(enc_hidden=ENC, pred_hidden=PRED, joint_hidden=JOINT, vocab_size=V)
    with torch.no_grad():
        # A weaker blank so that frames emit labels and some emit several.
        joint.joint_net[1].bias[V] -= 1.5
    return predictor.to(device).eval(), joint.to(device).eval()


def test_compiled_decode_matches_eager():
    device = torch.device("cuda")
    predictor, joint = _model(0, device)
    compiled = compiled_dense_masked_frames()
    emitted = 0
    # Several populations and frame widths, as the captured tiers see them.
    for rows, frames in ((1, 2), (2, 2), (4, 2), (8, 2), (3, 5), (16, 2)):
        gen = torch.Generator().manual_seed(rows * 100 + frames)
        enc = (torch.randn(rows, frames, ENC, generator=gen) * 2).to(device)
        lengths = torch.randint(0, frames + 1, (rows,), generator=gen).to(device)
        state = DecodeState(
            h=torch.randn(LAYERS, rows, PRED, generator=gen).to(device),
            c=torch.randn(LAYERS, rows, PRED, generator=gen).to(device),
            last_label=torch.randint(0, V + 1, (rows,), generator=gen).to(device),
        )
        with torch.no_grad():
            want = decode_dense_masked_frames(enc, lengths, predictor, joint, state)
            got = compiled(enc, lengths, predictor, joint, state)
        assert torch.equal(got.token_lengths, want.token_lengths)
        assert torch.equal(got.token_ids, want.token_ids)
        assert torch.equal(got.token_frames, want.token_frames)
        assert torch.equal(got.frame_emission_counts, want.frame_emission_counts)
        assert torch.equal(got.frame_final_labels, want.frame_final_labels)
        assert torch.equal(got.state.last_label, want.state.last_label)
        torch.testing.assert_close(got.state.h, want.state.h, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got.state.c, want.state.c, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            got.token_confidence, want.token_confidence, atol=1e-5, rtol=0
        )
        emitted += int(want.token_lengths.sum())
    assert emitted > 0
