# SPDX-License-Identifier: Apache-2.0
"""The encoder capture self-check's inputs (REG-MEM-040): bounded at every
population, different in every row, and refused when they overflow."""

import pytest
import torch

from vllm_nemotron_asr_streaming.nemotron_asr.encoder_execution import (
    ResolvedEncoderExecution,
    _seed_values,
)

pytestmark = pytest.mark.engine


# @spec REG-MEM-040
@pytest.mark.parametrize("population", (1, 2, 64, 256, 320, 512, 1024))
def test_inputs_are_bounded_and_every_row_differs(population):
    # The released card has 49 inputs: the features and two caches for each of
    # its 24 layers. 69 inputs is 34 layers.
    for index in (0, 48, 68):
        values = _seed_values(torch.Size((population, 8, 32)), index, "cpu")
        assert values.shape == (population, 8, 32)
        assert float(values.min()) > 0 and float(values.max()) < 4.0
        # Still different at FP16, the precision that the encoder computes in.
        rows = values.to(torch.float16).flatten(1).float()
        assert len(torch.unique(rows, dim=0)) == population
        # And by more than its rounding: at least 0.01 somewhere in every pair.
        apart = torch.cdist(rows, rows, p=float("inf")).fill_diagonal_(1.0)
        assert float(apart.min()) >= 0.01


# @spec REG-MEM-040
def test_a_run_that_is_not_finite_is_refused_by_name():
    good, bad = torch.ones(2, 3), torch.tensor([1.0, float("nan"), float("inf")])
    check = ResolvedEncoderExecution._assert_seed_outputs_finite
    check((1, 8), (good, torch.arange(3)), variant="full", names=("raw", "valid[0]"))
    with pytest.raises(
        RuntimeError, match=r"key \(1, 320\) \(variant mixed\): time\[0\]: 2$"
    ):
        check((1, 320), (good, bad), variant="mixed", names=("raw", "time[0]"))
