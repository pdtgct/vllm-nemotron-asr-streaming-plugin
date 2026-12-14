# SPDX-License-Identifier: Apache-2.0
"""The synthesized featurizer buffers equal the ones NeMo builds from the
checkpoint configuration (PORT-FEAT-001): librosa's slaney filterbank,
``librosa.filters.mel(sr=16000, n_fft=512, n_mels, fmin=0, fmax=8000,
norm="slaney")``, and ``torch.hann_window(400, periodic=False)``, bitwise.

The filterbank comparison runs against librosa where it is installed and
against committed digests everywhere; the digests do not depend on the torch
release. The window is the running release's ``torch.hann_window``, which is
what NeMo uses; it differs across torch releases in the last bit of some
entries, so it has no release-independent digest.
"""

from __future__ import annotations

import hashlib

import pytest

torch = pytest.importorskip("torch")

#: sha256 of the synthesized filterbank's float32 bytes, by ``n_mels``.
FILTERBANK_SHA256 = {
    128: "bce5ec5f194a5913f6508cee5a85512e7bad2352db8fc28f5c6ff75af8b09137",
    80: "cf7139b587acf3e8743ed9e7f9c196ed8742b733e0ff5d91145370d79fe499c6",
}


def _buffers(n_mels: int):
    from vllm_nemotron_asr_streaming.nemotron_asr.featurizer import (
        synthesize_card_featurizer_buffers,
    )

    return synthesize_card_featurizer_buffers(n_mels=n_mels)


# @spec PORT-FEAT-001
@pytest.mark.parametrize("n_mels", sorted(FILTERBANK_SHA256))
def test_the_filterbank_matches_its_digest(n_mels):
    fb, _ = _buffers(n_mels)
    assert fb.dtype == torch.float32 and tuple(fb.shape) == (n_mels, 257)
    data = fb.contiguous().numpy().tobytes()
    assert hashlib.sha256(data).hexdigest() == FILTERBANK_SHA256[n_mels]


# @spec PORT-FEAT-001
@pytest.mark.parametrize("n_mels", sorted(FILTERBANK_SHA256))
def test_the_filterbank_equals_librosa_bitwise(n_mels):
    librosa = pytest.importorskip("librosa")
    fb, _ = _buffers(n_mels)
    ref = librosa.filters.mel(
        sr=16000, n_fft=512, n_mels=n_mels, fmin=0, fmax=8000, norm="slaney"
    )
    assert torch.equal(fb, torch.from_numpy(ref))


# @spec PORT-FEAT-001
def test_the_window_is_the_running_releases_hann_window():
    _, window = _buffers(128)
    assert torch.equal(window, torch.hann_window(400, periodic=False))
