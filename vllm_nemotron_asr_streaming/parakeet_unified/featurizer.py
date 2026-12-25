# SPDX-License-Identifier: Apache-2.0
"""Log-mel features with ``per_feature`` normalization (offline and window).

Follows NeMo ``FilterbankFeatures`` at ``fa60262c18``
(``nemo/collections/asr/parts/preprocessing/features.py``): masked
pre-emphasis (``:641-710``), centred constant-padded STFT, magnitude then
power, mel projection, ``log(x + 2**-24)``, ``normalize_batch`` (``:63-95``)
and a final zeroing of invalid frames. Dither is a training-only effect and
is absent. The filterbank and window are checkpoint buffers, used as stored.
"""

from __future__ import annotations

import torch
from torch import nn

PREEMPH = 0.97
LOG_ZERO_GUARD = 2.0**-24
# Added to the standard deviation after the square root (features.py:52).
STD_FLOOR = 1e-5


def mel_valid_length(sample_lengths: torch.Tensor, *, n_fft: int, hop: int):
    """Valid mel frames: ``(N + 2 * (n_fft // 2) - n_fft) // hop`` = ``N // hop``."""
    pad = 2 * (n_fft // 2)
    return torch.div(sample_lengths + pad - n_fft, hop, rounding_mode="floor").to(
        torch.long
    )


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
    row's valid length are zero.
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
        if filterbank.shape[1] != n_fft // 2 + 1:
            raise ValueError(f"filterbank width {filterbank.shape[1]} != n_fft/2+1")
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("fb", filterbank.to(torch.float32))
        self.register_buffer("window", window.to(torch.float32))

    def forward(
        self, waveform: torch.Tensor, sample_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mel_valid_length(sample_lengths, n_fft=self.n_fft, hop=self.hop_length)
        steps = torch.arange(waveform.shape[1], device=waveform.device)
        in_signal = steps.unsqueeze(0) < sample_lengths.unsqueeze(1)
        x = torch.cat(
            (waveform[:, :1], waveform[:, 1:] - PREEMPH * waveform[:, :-1]), dim=1
        )
        x = x.masked_fill(~in_signal, 0.0)
        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.window.shape[0],
            center=True,
            window=self.window,
            return_complex=True,
            pad_mode="constant",
        )
        # Magnitude, then power: NeMo's two roundings are part of the numerics.
        magnitude = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1))
        mel = torch.matmul(self.fb, magnitude.pow(2.0))
        feats = per_feature_normalize(torch.log(mel + LOG_ZERO_GUARD), valid)
        return feats, valid
