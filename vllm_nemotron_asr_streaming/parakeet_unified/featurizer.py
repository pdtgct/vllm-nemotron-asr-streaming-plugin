# SPDX-License-Identifier: Apache-2.0
"""Log-mel features with ``per_feature`` normalization (offline and window).

The log-mel itself is the plugin's ``MelFeaturizer`` (masked pre-emphasis,
centred constant-padded STFT, magnitude then power, mel, ``log(x + 2**-24)``).
This module adds NeMo's ``normalize_batch`` for ``per_feature``
(``nemo/collections/asr/parts/preprocessing/features.py:63-95`` at
``fa60262c18``) and the final zeroing of invalid frames. Dither is a
training-only effect and is absent.
"""

from __future__ import annotations

import torch
from torch import nn

from vllm_nemotron_asr_streaming.nemotron_asr.featurizer import MelFeaturizer

# Added to the standard deviation after the square root (features.py:52).
STD_FLOOR = 1e-5


def per_feature_normalize(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Normalize each feature over the first ``valid`` frames of each row.

    ``x`` is ``[batch, features, time]``. The mean is reference-centred (the
    first frame is subtracted before summing, then added back), the standard
    deviation uses ``N - 1`` and is zeroed where it is NaN (one valid frame),
    ``1e-5`` is added after the square root, and invalid frames become 0.
    Zero valid frames give mean 0 and an all-zero output. Unlike NeMo on a
    CUDA host, one valid frame is not refused: it normalizes to 0.
    """
    batch, _, max_time = x.shape
    steps = torch.arange(max_time, device=x.device).unsqueeze(0).expand(batch, -1)
    mask = steps < valid.unsqueeze(1)
    count = mask.sum(dim=1)
    reference = x[:, :, 0] if max_time else x.new_zeros((batch, x.shape[1]))
    reference = reference.masked_fill((count == 0).unsqueeze(1), 0.0)
    centered = torch.where(mask.unsqueeze(1), x - reference.unsqueeze(2), 0.0)
    mean = reference + centered.sum(dim=2) / count.clamp_min(1).unsqueeze(1)
    var = torch.sum(
        torch.where(mask.unsqueeze(1), x - mean.unsqueeze(2), 0.0) ** 2, dim=2
    ) / (count.unsqueeze(1) - 1.0)
    std = torch.sqrt(var)
    std = std.masked_fill(std.isnan(), 0.0) + STD_FLOOR
    out = (x - mean.unsqueeze(2)) / std.unsqueeze(2)
    return out.masked_fill(~mask.unsqueeze(1), 0.0)


class ParakeetMelFeaturizer(nn.Module):
    """Waveform ``[batch, samples]`` to normalized log-mel ``[batch, mels, T]``.

    ``T`` is the physical width ``max(valid) + 1``; frames at or past each
    row's valid length are zero. The filterbank and window are checkpoint
    buffers, used as stored.
    """

    def __init__(
        self,
        *,
        filterbank: torch.Tensor,
        window: torch.Tensor,
        n_fft: int = 512,
        hop_length: int = 160,
    ) -> None:
        super().__init__()
        if filterbank.dim() == 3:
            filterbank = filterbank[0]
        self.mel = MelFeaturizer(
            filterbank=filterbank,
            window=window,
            n_fft=n_fft,
            win_length=window.shape[0],
            hop_length=hop_length,
        )

    def output_lengths(self, sample_lengths: torch.Tensor) -> torch.Tensor:
        """Valid mel frames, ``N // hop`` for the centred STFT."""
        return self.mel.output_lengths(sample_lengths)

    def forward(
        self, waveform: torch.Tensor, sample_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_mel, valid = self.mel(waveform, sample_lengths)
        return per_feature_normalize(log_mel, valid), valid
