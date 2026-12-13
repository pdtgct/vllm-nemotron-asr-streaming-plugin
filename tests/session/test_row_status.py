# SPDX-License-Identifier: Apache-2.0
"""Row status in the model (SESS-MODEL-003): no row status is recoverable.

Every nonzero row status, of any class, sets that row's failure flag in the
step's output ring slot, so that core ends that request alone, and the
step's other rows report their labels. The model state recording a
planning-failed request for ``take_failed_requests`` (REG-MS-003, REG-MS-004)
is ``tests/registration/test_state_layer.py``; a device status failing one
row beside a clean neighbour is ``tests/registration/test_input_driven.py``;
the served behaviour is ``test_geometry_check_gpu``.
"""

from __future__ import annotations

import pytest
import torch


def _status_classes() -> dict[str, int]:
    from vllm_nemotron_asr_streaming.nemotron_asr import advance, frontend

    classes = {}
    for module in (frontend, advance):
        for name, value in vars(module).items():
            if name.startswith("ROW_STATUS_") and isinstance(value, int) and value:
                classes[name] = value
    return classes


def test_the_status_classes_are_found():
    classes = _status_classes()
    assert "ROW_STATUS_GEOMETRY" in classes and "ROW_STATUS_SEQUENCE" in classes
    assert len(classes) >= 10


def _commit(statuses: list[int]):
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        BodyResult,
        commit_model_rows,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.output_ring import OutputRing

    ring = OutputRing(
        slots=1, max_rows=3, row_bound=4, max_tokens=3, vocab_size=5, device="cpu"
    )
    slot = ring.take()
    rows = len(statuses)
    status = torch.tensor(statuses, dtype=torch.int32)
    counts = torch.where(status == 0, 2, 0).to(torch.int32)
    labels = torch.zeros(rows, 4, dtype=torch.int64)
    labels[:, :2] = torch.where(status == 0, 3, 0).unsqueeze(1)
    body = BodyResult(
        status=status,
        labels=labels,
        values=torch.zeros(rows, 4, 2),
        counts=counts,
        scatters=(),
    )
    commit_model_rows(body, output=slot)
    return slot


# @spec SESS-MODEL-003
@pytest.mark.parametrize("name", sorted(_status_classes()))
def test_every_nonzero_status_class_fails_that_request_alone(name):
    status = _status_classes()[name]
    slot = _commit([status, 0, 0])
    assert slot.failed[:3].tolist() == [True, False, False], (
        f"{name} left the request alive"
    )
    assert slot.num_sampled[:3].tolist() == [0, 2, 2]
    assert slot.labels[1, :2].tolist() == [3, 3]
    assert int(slot.status[0]) == status


# @spec SESS-MODEL-003
def test_a_composite_status_including_geometry_is_terminal():
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
        ROW_STATUS_GEOMETRY,
        ROW_STATUS_SEQUENCE,
    )

    slot = _commit([ROW_STATUS_GEOMETRY, ROW_STATUS_GEOMETRY | ROW_STATUS_SEQUENCE])
    assert slot.failed[:2].tolist() == [True, True]
    assert slot.failed[2:].tolist() == [False, False]  # unused and scratch rows
