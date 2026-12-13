# SPDX-License-Identifier: Apache-2.0
"""The processor refuses a malformed file header (CPU).

The model state's isolation of a malformed file request from its
neighbours left with the file-row path; a file request now fails at planning
with ``transcription.FILE_TRANSCRIPTION_UNSUPPORTED`` beside a clean stream
(``tests/registration/test_input_driven.py``).
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.engine


@pytest.mark.parametrize(
    "header, count",
    [
        ([3, 0], 10),  # wrong shape
        ([5, 0, 10], 10),  # geometry outside the table
        ([3, -1, 10], 10),
        ([3, 16, 10], 10),  # row == num_prompts
        ([3, 0, 9], 10),  # sample-count mismatch
    ],
)
# @spec FILE-PROMPT-002
def test_processor_refuses_each_malformed_header(header, count):
    from vllm_nemotron_asr_streaming.nemotron_asr.processor import (
        validate_file_header,
    )

    with pytest.raises(ValueError):
        validate_file_header(header, [count], 16)
    validate_file_header([3, 15, count], [count], 16)
