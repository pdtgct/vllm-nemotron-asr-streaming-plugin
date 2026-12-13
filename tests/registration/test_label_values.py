# SPDX-License-Identifier: Apache-2.0
"""Per-label confidence numerics (design T13, unit lane).

The NeMo oracle is the public ``entropy_tsallis_exp`` measure. With
``NEMO_SPEECH_DIR`` naming a checkout of NVIDIA-NeMo/Speech, the test loads
``get_confidence_measure_bank`` from that checkout's
``nemo/collections/asr/parts/utils/asr_confidence_utils.py`` (the function
needs only ``math``); otherwise it uses a separately written float64 form.
"""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path

import pytest
import torch

from vllm_nemotron_asr_streaming.nemotron_asr.label_values import (
    CONFIDENCE_ALPHA,
    TOKEN_VALUE_NAMES,
    entropy_confidence,
    entropy_confidence_reference,
    entropy_floor,
    masked_confidence,
    resolve_label_confidence,
)

N = 13088  # V + 1 of the served checkpoint, blank included


def _nemo_measure():
    root = os.environ.get("NEMO_SPEECH_DIR")
    if not root:
        return None
    path = Path(root) / "nemo/collections/asr/parts/utils/asr_confidence_utils.py"
    tree = ast.parse(path.read_text())
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "get_confidence_measure_bank"
    )
    namespace: dict = {"math": math}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["get_confidence_measure_bank"]()["entropy_tsallis_exp"]


def _float64_oracle(log_probs: torch.Tensor, alpha: float) -> torch.Tensor:
    x = log_probs.double()
    v = x.shape[-1]
    s = (alpha * x).exp().sum(-1)
    e = math.exp((1 - v ** (1 - alpha)) / (1 - alpha))
    return (((1 - s) / (1 - alpha)).exp() - e) / (1 - e)


def _oracle(logits: torch.Tensor) -> torch.Tensor:
    # NeMo applies its measure to the step's log-softmax.
    log_probs = torch.log_softmax(logits.double(), dim=-1)
    nemo = _nemo_measure()
    if nemo is not None:
        return nemo(log_probs, log_probs.shape[-1], CONFIDENCE_ALPHA).double()
    return _float64_oracle(log_probs, CONFIDENCE_ALPHA)


def test_columns_are_confidence_then_frame():
    assert TOKEN_VALUE_NAMES == ("confidence", "frame")


@pytest.mark.parametrize("scale", [0.5, 3.0, 12.0])
def test_matches_nemo_within_fp32_tolerance(scale):
    gen = torch.Generator().manual_seed(7)
    logits = torch.randn(6, N, generator=gen) * scale
    ours = entropy_confidence_reference(logits)
    assert ours.dtype == torch.float32
    torch.testing.assert_close(ours.double(), _oracle(logits), atol=1e-5, rtol=0)


def test_one_hot_is_one_uniform_is_zero():
    peaked = torch.full((1, N), -1e4)
    peaked[0, 17] = 0.0
    uniform = torch.zeros(1, N)
    assert entropy_confidence_reference(peaked).item() == pytest.approx(1.0, abs=1e-6)
    assert entropy_confidence_reference(uniform).item() == pytest.approx(0.0, abs=1e-5)


def test_design_examples_with_1025_classes():
    probs = torch.zeros(1025, dtype=torch.float64)
    probs[0], probs[1] = 0.5, 0.5
    half = entropy_confidence_reference(probs.log().float().unsqueeze(0)).item()
    assert half == pytest.approx(0.437, abs=5e-4)
    probs = torch.full((1025,), 0.1 / 1024, dtype=torch.float64)
    probs[0] = 0.9
    tail = entropy_confidence_reference(probs.log().float().unsqueeze(0)).item()
    assert tail == pytest.approx(1.8e-9, rel=0.05)


def test_permuting_other_classes_leaves_value_unchanged():
    gen = torch.Generator().manual_seed(3)
    logits = torch.randn(1, N, generator=gen) * 4
    perm = torch.cat([torch.tensor([0]), torch.randperm(N - 1, generator=gen) + 1])
    a = entropy_confidence_reference(logits)
    b = entropy_confidence_reference(logits[:, perm])
    torch.testing.assert_close(a, b, atol=1e-6, rtol=0)


def test_row_value_does_not_depend_on_batch():
    gen = torch.Generator().manual_seed(11)
    logits = torch.randn(9, N, generator=gen) * 5
    batched = entropy_confidence_reference(logits)
    for row in range(9):
        alone = entropy_confidence_reference(logits[row : row + 1])
        assert torch.equal(batched[row : row + 1], alone)


def test_low_precision_logits_are_cast_to_fp32():
    gen = torch.Generator().manual_seed(5)
    logits = (torch.randn(3, N, generator=gen) * 4).to(torch.bfloat16)
    ours = entropy_confidence_reference(logits)
    assert ours.dtype == torch.float32
    torch.testing.assert_close(
        ours.double(), _oracle(logits.float()), atol=1e-5, rtol=0
    )


def test_custom_op_on_cpu_equals_reference():
    gen = torch.Generator().manual_seed(1)
    logits = torch.randn(4, N, generator=gen)
    assert torch.equal(
        entropy_confidence(logits, CONFIDENCE_ALPHA),
        entropy_confidence_reference(logits),
    )


def test_mask_writes_zero_for_rows_that_did_not_opt_in():
    gen = torch.Generator().manual_seed(2)
    logits = torch.randn(4, N, generator=gen) * 6
    wanted = torch.tensor([True, False, True, False])
    out = masked_confidence(logits, wanted)
    full = entropy_confidence_reference(logits)
    assert torch.equal(out[wanted], full[wanted])
    assert torch.equal(out[~wanted], torch.zeros(2))


def test_entropy_floor_rejects_bad_parameters():
    assert entropy_floor(N) < 1e-90
    with pytest.raises(ValueError):
        entropy_floor(1)
    with pytest.raises(ValueError):
        entropy_floor(N, 1.0)


@pytest.mark.parametrize(
    "extra_args, expected",
    [
        (None, False),
        ({}, False),
        ({"label_confidence": True}, True),
        ({"label_confidence": False}, False),
        ({"endpoint_policy": {}}, False),
    ],
)
def test_opt_in_resolution(extra_args, expected):
    assert resolve_label_confidence(extra_args) is expected


@pytest.mark.parametrize(
    "bad", [{"label_confidence": 1}, {"label_confidence": "yes"}, [1]]
)
def test_opt_in_malformed_is_refused(bad):
    with pytest.raises(ValueError):
        resolve_label_confidence(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.gpu
def test_triton_kernel_matches_nemo_and_is_batch_invariant():
    gen = torch.Generator().manual_seed(13)
    logits = (torch.randn(63, N, generator=gen) * 6).cuda()
    batched = entropy_confidence(logits, CONFIDENCE_ALPHA)
    torch.testing.assert_close(
        batched.double().cpu(), _oracle(logits.cpu()), atol=1e-5, rtol=0
    )
    for rows in (1, 31):
        part = entropy_confidence(logits[:rows].contiguous(), CONFIDENCE_ALPHA)
        assert torch.equal(part, batched[:rows])
    bf16 = entropy_confidence(logits.to(torch.bfloat16), CONFIDENCE_ALPHA)
    assert bf16.dtype == torch.float32
