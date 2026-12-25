# SPDX-License-Identifier: Apache-2.0
"""Parakeet Unified on the CPU engine harness: a converted model directory
(a small random model, or the real conversion when it is present), its engine
configuration and model, and unit requests in its envelope.

The directory is laid out as the converter lays it out (``convert.py``): the
serving ``config.json`` with the archive's ``model_config`` under
``nemo_model_config``, the tensors under their archive names, a tokenizer
whose base vocabulary ends at the blank, and the processor and generation
configurations."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

#: The real converted directory, when a developer has made it.
CONVERTED_DIR = Path(
    os.environ.get(
        "PARAKEET_UNIFIED_CONVERTED",
        str(Path.home() / ".cache/parakeet-unified-parity/converted"),
    )
)

#: NeMo name prefix for each module prefix of ``ParakeetUnifiedOffline``.
_TO_NEMO = (
    ("predictor.embed.", "decoder.prediction.embed."),
    ("predictor.rnn.", "decoder.prediction.dec_rnn.lstm."),
    ("joint.joint_net.1.", "joint.joint_net.2."),
    ("joint.", "joint."),
    ("encoder.", "encoder."),
)


def tiny_nemo_config(**encoder: Any) -> dict[str, Any]:
    """A ``model_config`` the numerical configuration admits, small enough to
    run every geometry on the CPU: the published model's featurizer, a
    two-layer 32-wide encoder and a 16-wide decoder over 1024 labels."""
    enc = {
        "feat_in": 8,
        "n_layers": 2,
        "d_model": 32,
        "subsampling": "dw_striding",
        "subsampling_factor": 8,
        "subsampling_conv_channels": 8,
        "causal_downsampling": False,
        "reduction": None,
        "ff_expansion_factor": 2,
        "self_attention_model": "rel_pos",
        "n_heads": 4,
        "att_chunk_context_size": [[70], [1, 2, 7, 13], [0, 1, 2, 3, 4, 7, 13]],
        "att_context_style": "chunked_limited_with_rc",
        "xscaling": True,
        "untie_biases": True,
        "conv_kernel_size": 9,
        "conv_norm_type": "batch_norm",
        "conv_context_size": None,
    }
    enc.update(encoder)
    return {
        "preprocessor": {
            "sample_rate": 16000,
            "normalize": "per_feature",
            "window_size": 0.025,
            "window_stride": 0.01,
            "window": "hann",
            "features": 8,
            "n_fft": 512,
            "frame_splicing": 1,
            "pad_to": 0,
            "pad_value": 0.0,
        },
        "encoder": enc,
        "decoder": {
            "vocab_size": 1024,
            "prednet": {"pred_hidden": 16, "pred_rnn_layers": 2},
        },
        "joint": {"jointnet": {"joint_hidden": 16}},
        "decoding": {"greedy": {"max_symbols": 10}},
    }


def _nemo_name(name: str) -> str:
    for ours, theirs in _TO_NEMO:
        if name.startswith(ours):
            return theirs + name[len(ours) :]
    raise KeyError(name)


def write_parakeet_dir(path: Path, *, seed: int = 0, joint_gain: float = 1.0) -> Path:
    """A converted directory of a small random model. ``joint_gain`` scales
    the joint's output layer, so a test can make the decoder emit more."""
    from safetensors.torch import save_file

    from support.card import _tokenizer_files
    from vllm_nemotron_asr_streaming.parakeet_unified.model import (
        ParakeetUnifiedOffline,
    )
    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        ParakeetUnifiedServingConfig,
    )

    raw = tiny_nemo_config()
    config = ParakeetUnifiedServingConfig(
        nemo_model_config=raw, num_asr_labels=1024, n_layers=2
    )
    numerics = config.numerics()
    torch.manual_seed(seed)
    fb = torch.rand(numerics.n_mels, numerics.n_fft // 2 + 1) * 0.02
    window = torch.hann_window(numerics.win_length, periodic=False)
    model = ParakeetUnifiedOffline(numerics, fb, window).eval()
    with torch.no_grad():
        model.joint.joint_net[-1].weight.mul_(joint_gain)
    state = {
        _nemo_name(name): tensor.contiguous()
        for name, tensor in model.state_dict().items()
        if not name.startswith("featurizer.")
    }
    state["preprocessor.featurizer.fb"] = fb.unsqueeze(0).contiguous()
    state["preprocessor.featurizer.window"] = window.contiguous()
    path.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(path)
    save_file(state, str(path / "model.safetensors"))
    _tokenizer_files(path, 1024, [])
    (path / "processor_config.json").write_text(
        json.dumps({"num_prompts": 1, "prompt_dictionary": {"en-US": 0}})
    )
    (path / "generation_config.json").write_text(
        json.dumps(
            {
                "_from_model_config": True,
                "decoder_start_token_id": config.blank_token_id,
                "eos_token_id": config.eos_token_id,
                "pad_token_id": 0,
            }
        )
    )
    return path


def build_vllm_config(
    model_dir: Path,
    *,
    max_num_seqs: int = 4,
    enforce_eager: bool = True,
    overrides: dict[str, Any] | None = None,
    device: str = "cpu",
) -> Any:
    from vllm.config import (
        CacheConfig,
        CompilationConfig,
        DeviceConfig,
        ModelConfig,
        SchedulerConfig,
        VllmConfig,
    )
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    from vllm_nemotron_asr_streaming import register

    register()
    model_config = ModelConfig(
        model=str(model_dir),
        config_format="nemotron_asr_streaming",
        hf_overrides=dict(overrides or {}),
        enforce_eager=enforce_eager,
        dtype="float32",
        max_model_len=2048,
    )
    # The hook configuration (REG-ENG-005): core compiles and captures nothing.
    compilation: dict[str, Any] = {}
    if not enforce_eager:
        compilation["compilation_config"] = CompilationConfig(
            mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
        )
    return VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device=device),
        cache_config=CacheConfig(enable_prefix_caching=False),
        **compilation,
        scheduler_config=SchedulerConfig.default_factory(
            async_scheduling=False,
            max_num_seqs=max_num_seqs,
            max_model_len=model_config.max_model_len,
            enable_chunked_prefill=False,
            max_num_batched_tokens=model_config.max_model_len,
        ),
    )


def build_model(vllm_config: Any, *, load: bool = True) -> Any:
    from safetensors.torch import load_file
    from vllm.config.vllm import set_current_vllm_config

    from vllm_nemotron_asr_streaming.parakeet_unified.serving_model import (
        ParakeetUnifiedForRNNT,
    )

    device = torch.device(vllm_config.device_config.device)
    with set_current_vllm_config(vllm_config), torch.device(device):
        model = ParakeetUnifiedForRNNT(vllm_config=vllm_config, prefix="nemotron")
    model = model.to(device)
    if load:
        path = Path(vllm_config.model_config.model) / "model.safetensors"
        model.load_weights(load_file(str(path)).items())
    return model.requires_grad_(False).eval()


def envelope(
    samples: np.ndarray | torch.Tensor,
    *,
    geometry_index: int,
    final: bool = False,
    width: int | None = None,
    version: int = 3,
    reserved: float = 0.0,
    valid: int | None = None,
) -> torch.Tensor:
    """One unit's carrier item: the header, then the samples (the item is as
    wide as its header and samples unless ``width`` is given)."""
    data = torch.as_tensor(np.asarray(samples, dtype=np.float32)).reshape(-1)
    n = int(data.shape[0])
    size = 7 + n if width is None else int(width)
    row = torch.zeros(size, dtype=torch.float32)
    row[:7] = torch.tensor(
        [
            version,
            n if valid is None else valid,
            geometry_index,
            1 if final else 0,
            0,
            reserved,
            int(time.time() * 1000) % (1 << 24),
        ],
        dtype=torch.float32,
    )
    row[7 : 7 + n] = data
    return row


def unit_request(
    config: Any,
    req_id: str,
    sequence: int,
    item: torch.Tensor,
    *,
    token: int | None = None,
    extra_args: dict[str, Any] | None = None,
) -> Any:
    from support import model_harness as h

    request = h.new_request(
        req_id,
        int(config.audio_chunk_token_id if token is None else token),
        audio=item,
        identifier=f"uuid-{req_id}-{sequence}",
    )
    if extra_args is not None:
        request = h.with_extra_args(request, extra_args)
    return request
