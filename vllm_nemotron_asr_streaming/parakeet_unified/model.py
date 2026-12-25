# SPDX-License-Identifier: Apache-2.0
"""Offline Parakeet Unified: waveform to token ids, from a ``.nemo`` archive.

The prediction network, the joint and the greedy label loop are the plugin's
RNN-T modules (``nemotron_asr/rnnt.py``), so the offline path decodes through
the same code, and the same carried state, as the streaming path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
    DecodeState,
    Joint,
    Predictor,
    greedy_decode_chunk,
)
from vllm_nemotron_asr_streaming.parakeet_unified.checkpoint import load_nemo_archive
from vllm_nemotron_asr_streaming.parakeet_unified.config import (
    ParakeetUnifiedConfig,
)
from vllm_nemotron_asr_streaming.parakeet_unified.encoder import (
    ParakeetUnifiedEncoder,
)
from vllm_nemotron_asr_streaming.parakeet_unified.featurizer import (
    ParakeetMelFeaturizer,
)


@dataclass
class OfflineResult:
    feats: torch.Tensor  # [mels, n_mel] valid frames
    n_mel: int
    enc: torch.Tensor  # [d_model, n_enc] valid frames
    n_enc: int
    ids: list[int]


class ParakeetUnifiedOffline(nn.Module):
    def __init__(self, cfg: ParakeetUnifiedConfig, filterbank, window) -> None:
        super().__init__()
        self.cfg = cfg
        self.featurizer = ParakeetMelFeaturizer(
            filterbank=filterbank,
            window=window,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
        )
        self.encoder = ParakeetUnifiedEncoder(cfg)
        self.predictor = Predictor(
            vocab_size=cfg.vocab_size,
            pred_hidden=cfg.pred_hidden,
            pred_rnn_layers=cfg.pred_layers,
        )
        self.joint = Joint(
            enc_hidden=cfg.d_model,
            pred_hidden=cfg.pred_hidden,
            joint_hidden=cfg.joint_hidden,
            vocab_size=cfg.vocab_size,
        )

    @classmethod
    def from_nemo(cls, path: str | Path) -> ParakeetUnifiedOffline:
        raw_cfg, state = load_nemo_archive(path)
        cfg = ParakeetUnifiedConfig.from_model_config(raw_cfg)
        window = state["preprocessor.featurizer.window"]
        if window.shape != (cfg.win_length,):
            raise ValueError(f"window {tuple(window.shape)} != ({cfg.win_length},)")
        model = cls(
            cfg,
            state["preprocessor.featurizer.fb"],
            state["preprocessor.featurizer.window"],
        )
        model.load_nemo_state(state)
        return model.eval()

    # NeMo checkpoint prefix -> this module tree. ``ManualLSTM`` keeps
    # ``nn.LSTM``'s parameter names; NeMo's joint_net is (ReLU, Dropout,
    # Linear) and the plugin's is (ReLU, Linear).
    _RENAMES = (
        ("encoder.", "encoder."),
        ("decoder.prediction.embed.", "predictor.embed."),
        ("decoder.prediction.dec_rnn.lstm.", "predictor.rnn."),
        ("joint.enc.", "joint.enc."),
        ("joint.pred.", "joint.pred."),
        ("joint.joint_net.2.", "joint.joint_net.1."),
    )

    def load_nemo_state(self, state: dict[str, torch.Tensor]) -> None:
        """Map NeMo parameter names onto this module tree, refusing leftovers."""
        mapped: dict[str, torch.Tensor] = {}
        for name, value in state.items():
            if name.startswith("preprocessor.featurizer."):
                continue  # filterbank and window are constructor inputs
            for old, new in self._RENAMES:
                if name.startswith(old):
                    mapped[new + name[len(old) :]] = value
                    break
            else:
                raise KeyError(f"unmapped checkpoint tensor {name}")
        result = self.load_state_dict(mapped, strict=False)
        missing = [k for k in result.missing_keys if not k.startswith("featurizer.")]
        if missing or result.unexpected_keys:
            raise KeyError(
                f"missing {missing[:3]}, unexpected {result.unexpected_keys[:3]}"
            )

    def initial_decode_state(self, batch: int = 1) -> DecodeState:
        """Start of stream: zero ``(h, c)`` and the blank as the last label."""
        shape = (self.cfg.pred_layers, batch, self.cfg.pred_hidden)
        return DecodeState(
            h=torch.zeros(shape),
            c=torch.zeros(shape),
            last_label=torch.full((batch,), self.cfg.blank_id, dtype=torch.long),
        )

    @torch.no_grad()
    def decode(
        self,
        enc: torch.Tensor,
        state: DecodeState,
        frames: list[int] | None = None,
    ) -> tuple[list[int], DecodeState]:
        """Greedy labels for ``enc`` ``[T, d_model]``, from and to carried state;
        each label's frame index is appended to ``frames`` when given."""
        return greedy_decode_chunk(
            enc,
            self.predictor,
            self.joint,
            state,
            max_symbols=self.cfg.max_symbols,
            frames=frames,
        )

    @torch.no_grad()
    def transcribe(self, samples: torch.Tensor) -> OfflineResult:
        """``samples`` ``[N]`` fp32 PCM in [-1, 1]."""
        wave = samples.reshape(1, -1).to(torch.float32)
        lengths = torch.tensor([wave.shape[1]])
        feats, n_mel = self.featurizer(wave, lengths)
        enc, n_enc = self.encoder(feats, n_mel)
        ne = int(n_enc[0])
        ids, _ = self.decode(
            enc[0, :, :ne].transpose(0, 1), self.initial_decode_state()
        )
        return OfflineResult(
            feats=feats[0, :, : int(n_mel[0])],
            n_mel=int(n_mel[0]),
            enc=enc[0, :, :ne],
            n_enc=ne,
            ids=ids,
        )
