# SPDX-License-Identifier: Apache-2.0
"""Model geometry read from the checkpoint's ``model_config.yaml``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ParakeetUnifiedConfig:
    """The fields the numerics need, each read from the checkpoint.

    A featurizer option the config leaves out takes NeMo's documented default
    (``AudioToMelSpectrogramPreprocessor``); the reader refuses any value the
    implementation does not follow.
    """

    sample_rate: int
    n_mels: int
    n_fft: int
    win_length: int
    hop_length: int
    d_model: int
    n_layers: int
    n_heads: int
    ff_expansion: int
    subsampling_factor: int
    subsampling_channels: int
    conv_kernel: int
    causal_downsampling: bool
    xscaling: bool
    # Trained (left, chunk, right) values in encoder frames, from
    # ``att_chunk_context_size``; buffered geometries are admitted from these.
    trained_left: tuple[int, ...]
    trained_chunk: tuple[int, ...]
    trained_right: tuple[int, ...]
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
        # Featurizer options, with NeMo's default where the config may omit one
        # (AudioToMelSpectrogramPreprocessor at fa60262c18); any other value is
        # refused. pad_to defaults to 16 there, so it must be present and 0.
        if pre["pad_to"] != 0:
            raise ValueError(f"preprocessor.pad_to={pre['pad_to']!r} is not supported")
        featurizer_defaults = {
            "preemph": 0.97,
            "log": True,
            "log_zero_guard_type": "add",
            "log_zero_guard_value": 2.0**-24,
            "mag_power": 2.0,
            "frame_splicing": 1,
            "pad_value": 0.0,
            "exact_pad": False,
            "snip_edges": False,
            "log_base": None,
        }
        for key, expected in featurizer_defaults.items():
            if pre.get(key, expected) != expected:
                raise ValueError(f"preprocessor.{key}={pre[key]!r} is not supported")
        if pre["window"] != "hann" or pre["normalize"] != "per_feature":
            raise ValueError("featurizer supports hann window, per_feature only")
        if int(enc["feat_in"]) != int(pre["features"]):
            raise ValueError("encoder.feat_in differs from preprocessor.features")
        if enc["self_attention_model"] != "rel_pos":
            raise ValueError("only rel_pos attention is implemented")
        if enc["subsampling"] != "dw_striding":
            raise ValueError("only dw_striding subsampling is implemented")
        if enc["causal_downsampling"]:
            raise ValueError("this model is non-causal; causal_downsampling is set")
        if enc.get("reduction") is not None:
            raise ValueError("encoder reduction is not implemented")
        if enc["conv_norm_type"] != "batch_norm":
            raise ValueError("only batch_norm in the conv module is implemented")
        kernel = int(enc["conv_kernel_size"])
        half = (kernel - 1) // 2
        if enc["conv_context_size"] not in (None, [half, half]):
            raise ValueError("only symmetric conv padding is implemented")
        if not enc["untie_biases"]:
            raise ValueError("only untied position biases are implemented")
        if enc["att_context_style"] != "chunked_limited_with_rc":
            raise ValueError("only chunked_limited_with_rc attention is implemented")
        factor = int(enc["subsampling_factor"])
        if factor < 2 or factor & (factor - 1):
            raise ValueError(f"subsampling_factor={factor} is not a power of two")
        left, chunk, right = enc["att_chunk_context_size"]
        if not (left and chunk and right):
            raise ValueError("att_chunk_context_size has an empty set")
        if min(left) < 0 or min(right) < 0 or min(chunk) < 1:
            raise ValueError("att_chunk_context_size has an out-of-range value")
        return cls(
            sample_rate=sr,
            n_mels=int(pre["features"]),
            n_fft=int(pre["n_fft"]),
            win_length=int(round(pre["window_size"] * sr)),
            hop_length=int(round(pre["window_stride"] * sr)),
            d_model=int(enc["d_model"]),
            n_layers=int(enc["n_layers"]),
            n_heads=int(enc["n_heads"]),
            ff_expansion=int(enc["ff_expansion_factor"]),
            subsampling_factor=int(enc["subsampling_factor"]),
            subsampling_channels=int(enc["subsampling_conv_channels"]),
            conv_kernel=kernel,
            causal_downsampling=bool(enc["causal_downsampling"]),
            xscaling=bool(enc["xscaling"]),
            trained_left=tuple(int(v) for v in left),
            trained_chunk=tuple(int(v) for v in chunk),
            trained_right=tuple(int(v) for v in right),
            pred_hidden=int(cfg["decoder"]["prednet"]["pred_hidden"]),
            pred_layers=int(cfg["decoder"]["prednet"]["pred_rnn_layers"]),
            joint_hidden=int(cfg["joint"]["jointnet"]["joint_hidden"]),
            vocab_size=int(cfg["decoder"]["vocab_size"]),
            max_symbols=int(cfg["decoding"]["greedy"]["max_symbols"]),
        )
