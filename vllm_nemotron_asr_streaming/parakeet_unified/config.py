# SPDX-License-Identifier: Apache-2.0
"""Model geometry read from the checkpoint's ``model_config.yaml``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParakeetUnifiedConfig:
    """The fields the numerics need; every one is read, none defaulted by guess."""

    sample_rate: int
    n_mels: int
    n_fft: int
    win_length: int
    hop_length: int
    normalize: str
    d_model: int
    n_layers: int
    n_heads: int
    ff_expansion: int
    subsampling_factor: int
    subsampling_channels: int
    conv_kernel: int
    causal_downsampling: bool
    xscaling: bool
    pos_emb_max_len: int
    att_context_style: str
    pred_hidden: int
    pred_layers: int
    joint_hidden: int
    vocab_size: int
    max_symbols: int

    @property
    def blank_id(self) -> int:
        """The blank is the last class (``vocab_size``), also the start label."""
        return self.vocab_size

    @classmethod
    def from_model_config(cls, cfg: Mapping[str, Any]) -> ParakeetUnifiedConfig:
        pre = cfg["preprocessor"]
        enc = cfg["encoder"]
        sr = int(pre["sample_rate"])
        if enc["self_attention_model"] != "rel_pos":
            raise ValueError("only rel_pos attention is implemented")
        if enc["subsampling"] != "dw_striding":
            raise ValueError("only dw_striding subsampling is implemented")
        if enc.get("causal_downsampling", False):
            raise ValueError("this model is non-causal; causal_downsampling is set")
        if enc["conv_norm_type"] != "batch_norm":
            raise ValueError("only batch_norm in the conv module is implemented")
        if not enc.get("untie_biases", True):
            raise ValueError("only untied position biases are implemented")
        if pre["window"] != "hann" or pre["normalize"] != "per_feature":
            raise ValueError("featurizer supports hann window, per_feature only")
        return cls(
            sample_rate=sr,
            n_mels=int(pre["features"]),
            n_fft=int(pre["n_fft"]),
            win_length=int(round(pre["window_size"] * sr)),
            hop_length=int(round(pre["window_stride"] * sr)),
            normalize=str(pre["normalize"]),
            d_model=int(enc["d_model"]),
            n_layers=int(enc["n_layers"]),
            n_heads=int(enc["n_heads"]),
            ff_expansion=int(enc["ff_expansion_factor"]),
            subsampling_factor=int(enc["subsampling_factor"]),
            subsampling_channels=int(enc["subsampling_conv_channels"]),
            conv_kernel=int(enc["conv_kernel_size"]),
            causal_downsampling=bool(enc["causal_downsampling"]),
            xscaling=bool(enc["xscaling"]),
            pos_emb_max_len=int(enc["pos_emb_max_len"]),
            att_context_style=str(enc["att_context_style"]),
            pred_hidden=int(cfg["decoder"]["prednet"]["pred_hidden"]),
            pred_layers=int(cfg["decoder"]["prednet"]["pred_rnn_layers"]),
            joint_hidden=int(cfg["joint"]["jointnet"]["joint_hidden"]),
            vocab_size=int(cfg["decoder"]["vocab_size"]),
            max_symbols=int(cfg["decoding"]["greedy"]["max_symbols"]),
        )
