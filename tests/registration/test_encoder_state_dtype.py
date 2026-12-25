# SPDX-License-Identifier: Apache-2.0
"""The FP16 encoder state (``experimental_encoder_state_dtype``).

Under the FP16 encoder policy every value the encoder writes to its
attention and convolution state is an FP16 result widened to FP32, so FP16
storage carries the same values in half the bytes. These tests pin the
selector as the model reads it, the page it authors, and the encoder's
bitwise equality between the two storages. The served default, which the
configuration hook writes, is in ``test_encoder_precision_default.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_nemotron_asr_streaming.nemotron_asr.configuration_nemotron_asr import (
    NemotronASRConfig,
)
from vllm_nemotron_asr_streaming.nemotron_asr.encoder import (
    FastConformerEncoder,
    StreamingCaches,
    stream_step,
)
from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
    author_state_manifest,
    encoder_state_dtype_name,
)
from vllm_nemotron_asr_streaming.nemotron_asr.precision import (
    FP16_ENCODER_EXPERIMENT,
    FP16_ENCODER_STATE_EXPERIMENT,
    FP32_BRINGUP,
    resolve_precision_policy,
)
from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
    build_nemotron_state_layout,
)


def _config(compute=None, state=None) -> NemotronASRConfig:
    config = NemotronASRConfig()
    if compute is not None:
        config.experimental_encoder_compute_dtype = compute
    if state is not None:
        config.experimental_encoder_state_dtype = state
    return config


def test_an_unresolved_selector_keeps_the_published_page():
    for config in (_config(), _config("float16"), _config("float16", "float32")):
        assert encoder_state_dtype_name(config) == "float32"
    assert author_state_manifest(_config("float16")) == author_state_manifest(_config())


def test_selector_requires_the_fp16_encoder():
    with pytest.raises(ValueError, match="requires"):
        encoder_state_dtype_name(_config(state="float16"))
    with pytest.raises(ValueError, match="requires"):
        encoder_state_dtype_name(_config("float32", "float16"))
    with pytest.raises(ValueError, match="must be"):
        encoder_state_dtype_name(_config("float16", "bfloat16"))


def test_policy_resolution():
    assert resolve_precision_policy(_config()) is FP32_BRINGUP
    assert resolve_precision_policy(_config("float16")) is FP16_ENCODER_EXPERIMENT
    policy = resolve_precision_policy(_config("float16", "float16"))
    assert policy is FP16_ENCODER_STATE_EXPERIMENT
    assert policy.dtype_for("attention_cache") == torch.float16
    assert policy.dtype_for("conv_state") == torch.float16
    for state_class in ("lstm_state", "frontend_state", "queue_state"):
        assert policy.dtype_for(state_class) == torch.float32


def test_fp16_page_halves_only_the_encoder_state():
    base = author_state_manifest(_config("float16"))
    half = author_state_manifest(_config("float16", "float16"))
    config = _config()
    encoder_elements = config.n_layers * (
        config.att_context_left * config.d_model
        + config.d_model * (config.conv_kernel - 1)
    )
    assert base["total_page_bytes"] - half["total_page_bytes"] == 2 * encoder_elements
    # The published checkpoint's two page sizes, which the user manual states.
    assert (half["total_page_bytes"], base["total_page_bytes"]) == (
        3_161_992,
        6_307_720,
    )
    for a, b in zip(base["entries"], half["entries"], strict=True):
        assert a["name"] == b["name"] and a["shape"] == b["shape"]
        encoder_state = a["name"].endswith((".window.channel", ".conv.time"))
        assert b["dtype"] == ("float16" if encoder_state else a["dtype"])
    layout = build_nemotron_state_layout(_config("float16", "float16"))
    assert layout.page_size_bytes == half["total_page_bytes"]


def test_fp16_storage_is_bitwise_equal_to_fp32_storage():
    """Ten chunks of a small FP16 encoder, with rows of different lengths
    (one row zero-length on some chunks): outputs and caches agree bit for
    bit between FP32 and FP16 storage."""
    torch.manual_seed(0)
    encoder = (
        FastConformerEncoder(
            feat_in=128,
            d_model=64,
            d_ff=128,
            n_layers=2,
            n_heads=4,
            subsampling_channels=16,
        )
        .eval()
        .half()
    )
    batch = 3

    def caches(dtype):
        return StreamingCaches(
            n_layers=2,
            batch=batch,
            d_model=64,
            left_context=56,
            conv_kernel=9,
            device=torch.device("cpu"),
            dtype=dtype,
        )

    wide, narrow = caches(torch.float32), caches(torch.float16)
    for index, width in enumerate((25,) + (17,) * 9):
        mel = torch.randn(batch, 128, width).half()
        kwargs = SimpleNamespace(
            out_offsets=torch.tensor([0, 1, 1]),
            out_lengths=torch.tensor([2, 2, 0 if index % 3 == 1 else 1]),
            out_width=2,
            preserve_conv_cache_precision=True,
            sdpa_attention=True,
        ).__dict__
        with torch.inference_mode():
            y_wide = stream_step(encoder, mel, wide, **kwargs)
            y_narrow = stream_step(encoder, mel, narrow, **kwargs)
        assert torch.equal(y_wide, y_narrow)
        assert torch.equal(wide.channel, narrow.channel.float())
        assert torch.equal(wide.time, narrow.time.float())
        assert torch.equal(wide.valid, narrow.valid)
    assert wide.channel.abs().sum() > 0
