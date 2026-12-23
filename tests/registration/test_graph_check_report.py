# SPDX-License-Identifier: Apache-2.0
"""The encoder capture self-check's refusal names what differs.

The rule stays ``torch.equal``; the message reports per tensor the input
variant, the comparison, the count of differing elements, the largest finite
absolute difference and the non-finite count on each side."""

import pytest
import torch

from vllm_nemotron_asr_streaming.nemotron_asr.encoder_execution import (
    ResolvedEncoderExecution,
)

check = ResolvedEncoderExecution._assert_graph_equal


# @spec REG-MEM-040
def test_equal_outputs_pass():
    a = (torch.ones(2, 3), torch.arange(4))
    check((1, 8), a, tuple(t.clone() for t in a), variant="full", comparison="captured")


# @spec REG-MEM-040
def test_a_finite_difference_is_named_and_sized():
    left = (torch.zeros(2, 3), torch.ones(4))
    right = (torch.zeros(2, 3), torch.tensor([1.0, 1.0, 1.5, 1.0]))
    with pytest.raises(RuntimeError) as err:
        check(
            (1, 320),
            left,
            right,
            variant="mixed",
            comparison="replayed",
            names=("raw", "conditioned"),
        )
    text = str(err.value)
    assert "key (1, 320)" in text
    assert "variant mixed, replayed against uncaptured" in text
    assert "conditioned: 1 of 4 elements differ" in text
    assert "largest finite abs difference 5.000e-01" in text
    assert "raw:" not in text


# @spec REG-MEM-040
def test_nan_on_both_sides_is_reported_as_non_finite_not_as_a_value_difference():
    nan = torch.tensor([float("nan"), 2.0], dtype=torch.float16)
    with pytest.raises(RuntimeError) as err:
        check((1, 320), (nan,), (nan.clone(),), names=("raw",))
    text = str(err.value)
    # torch.equal refuses NaN == NaN; the report shows that no value differs.
    assert "raw: 0 of 2 elements differ (NaN equal to NaN)" in text
    assert "non-finite uncaptured 1, graph 1" in text


# @spec REG-MEM-040
def test_integer_tensors_count_differences():
    with pytest.raises(RuntimeError) as err:
        check(
            (1, 8),
            (torch.tensor([1, 2, 3]),),
            (torch.tensor([1, 0, 3]),),
            names=("valid[0]",),
        )
    assert "valid[0]: 1 of 3 elements differ" in str(err.value)
