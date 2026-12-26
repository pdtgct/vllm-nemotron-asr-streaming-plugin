# SPDX-License-Identifier: Apache-2.0
"""The names another plugin uses (``docs/implementation-layout.md``, "Modules
other plugins import"). Every runtime name imports and the string-registered
tokenizer target resolves, so a removal or rename fails here; the pin-protected
names are checked only so that the document stays true. The document's two
tables and the two below hold the same names."""

from __future__ import annotations

import dataclasses
import dis
import importlib
import inspect
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.engine

PKG = "vllm_nemotron_asr_streaming"

#: Module (relative to the package) -> the promised names.
RUNTIME = {
    "capture_sizes": (
        "KEY",
        "capture_size_errors",
        "capture_size_for",
        "encoder_capture_sizes",
        "served_mode",
    ),
    "engine_flags": (
        "check_engine_config",
        "missing_core_items",
        "runner_mode_refusals",
    ),
    "locales": ("default_locale",),
    "nemotron_asr.advance": (
        "ROW_STATUS_BURST_OVERFLOW",
        "ROW_STATUS_DECODE_INVARIANT",
        "ROW_STATUS_ENVELOPE",
        "ROW_STATUS_PLANNED_REJECTION",
        "ROW_STATUS_ROLE_MISMATCH",
        "ROW_STATUS_STREAM_FAILED",
        "write_rejected_rows",
    ),
    "nemotron_asr.featurizer": ("MelFeaturizer",),
    "nemotron_asr.frontend": (
        "ROW_STATUS_CHUNK_SAMPLES",
        "ROW_STATUS_FINALIZED",
        "ROW_STATUS_GEOMETRY",
    ),
    "nemotron_asr.graph_memory": (
        "HeldMemory",
        "allocate_margin",
        "format_bytes",
        "free_memory",
        "kept_memory",
        "profiling_requirement",
        "release_error_frames",
        "retained",
        "serving_excess",
    ),
    "nemotron_asr.label_values": (
        "CONFIDENCE_COLUMN",
        "FRAME_COLUMN",
        "TOKEN_VALUE_NAMES",
    ),
    "nemotron_asr.model_state_v2": ("NemotronASRModelState",),
    "nemotron_asr.nemotron_asr": ("NemotronASRForRNNT",),
    "nemotron_asr.output_ring": ("RingSampler", "core_carries_token_values"),
    "nemotron_asr.plan": ("RequestRowFault",),
    "nemotron_asr.processor": (
        "FILE_HEADER_KEY",
        "NemotronASRDummyInputsBuilder",
        "NemotronASRMultiModalProcessor",
        "NemotronASRProcessingInfo",
    ),
    "nemotron_asr.rnnt": (
        "DecodeState",
        "Joint",
        "Predictor",
        "decode_dense_masked_frames",
        "greedy_decode_chunk",
    ),
    "nemotron_asr.state_layer": ("NemotronStateLayer",),
    "nemotron_asr.state_profile": ("StateDescriptor", "StateLayout"),
    "nemotron_asr.state_scatter": (
        "execute_masked_page_scatter_",
        "launch_rejected_row_scatter",
        "validate_masked_page_scatter",
    ),
    "session.errors": ("SessionRefused",),
    "session.factory": (
        "FILE_FEED_UNITS",
        "FLUSHED",
        "OPEN",
        "PUNCT_RUN_KEEP",
        "SessionLease",
        "StreamingSessionFactory",
        "VALUE_COLUMNS",
        "build_session_factory",
    ),
    "session.options": ("EndpointingRefused", "UNSUPPORTED", "stream_extra_args"),
    "session.packer": ("ENVELOPE_VERSION", "HEADER_LIMIT", "wall_clock_ms"),
    "session.segments": (
        "FileTranscript",
        "SegmentReport",
        "UnitFrames",
        "join_finals",
    ),
    "session.vocabulary": ("Vocabulary",),
}

#: Names registered by string, absent from any import closure.
STRING_TARGETS = (f"{PKG}.tokenizer_mode:NemotronAsrStreamingTokenizer",)

#: ``module`` or ``module:Class`` -> the names used but not promised.
PIN_PROTECTED = {
    "nemotron_asr.transaction_graph": (
        "_all_fit",
        "_describe_layouts",
        "_views_layout",
    ),
    "session.factory": ("_check_samples",),
    "session.packer": ("_drain",),
    "streaming_config": ("_generation_errors", "_turn_off_mm_processor_cache"),
    "nemotron_asr.nemotron_asr:NemotronASRForRNNT": (
        "_endpoint_controls",
        "_forward_return",
        "_label_confidence",
        "_rows_by_position",
        "compute_logits",
        "embed_input_ids",
        "embed_multimodal",
        "get_generation_prompt",
        "get_speech_to_text_config",
    ),
    "nemotron_asr.model_state_v2": ("_Request", "_Screen"),
    "nemotron_asr.model_state_v2:NemotronASRModelState": (
        "_request_shape_fault",
        "_requests",
        "_ring",
        "_row_features",
        "_screen_rows",
        "_snapshot",
        "custom_sampler",
        "envelope_fault",
        "envelope_geometry_count",
        "get_supported_generation_tasks",
        "project_state_pools",
        "retire_stream",
    ),
    "nemotron_asr.model_state_v2:_Request": ("fault", "metadata", "planning_failed"),
    "nemotron_asr.model_state_v2:_Screen": (
        "encoder_inputs",
        "failed",
        "headers",
        "input_batch",
    ),
    "nemotron_asr.model_state_v2:ProjectionSnapshot": ("stream_headers",),
}

LAYOUT = Path(__file__).resolve().parents[2] / "docs" / "implementation-layout.md"


def _owner(path: str):
    """The module, or the class of ``module:Class``, under the package."""
    module, _, attribute = path.partition(":")
    owner = importlib.import_module(f"{PKG}.{module}")
    return getattr(owner, attribute) if attribute else owner


def _has(owner, name: str) -> bool:
    """Whether ``owner`` has the attribute, or its instances do: a dataclass
    field, or a name the class's ``__init__`` assigns."""
    if hasattr(owner, name):
        return True
    if dataclasses.is_dataclass(owner):
        return name in {field.name for field in dataclasses.fields(owner)}
    if not inspect.isclass(owner):
        return False
    return any(
        instruction.opname == "STORE_ATTR" and instruction.argval == name
        for instruction in dis.get_instructions(owner.__init__)
    )


def _pairs(table):
    return [(owner, name) for owner, names in table.items() for name in names]


def _section() -> str:
    text = LAYOUT.read_text()
    start = text.index("## Modules other plugins import\n")
    return text[start : text.index("\n## ", start)]


def _documented(title: str) -> dict[str, tuple[str, ...]]:
    """The rows of the table under the bold ``title``: the first cell's code
    span -> the code spans of the second cell."""
    section = _section()
    body = section[section.index(f"**{title}**") :]
    table = re.search(r"^\| --- \| --- \|\n((?:\|.*\n)+)", body, re.M)
    assert table, f"no table under {title!r}"
    rows = {}
    for line in table.group(1).splitlines():
        owner, names = line.strip("|").split("|")
        rows[re.search(r"`([^`]+)`", owner).group(1)] = tuple(
            re.findall(r"`([^`]+)`", names)
        )
    return rows


@pytest.mark.parametrize(("module", "name"), _pairs(RUNTIME))
def test_the_runtime_name_imports(module, name):
    assert hasattr(_owner(module), name)


@pytest.mark.parametrize("target", STRING_TARGETS)
def test_the_string_registered_target_resolves(target):
    module, _, attribute = target.partition(":")
    assert callable(getattr(importlib.import_module(module), attribute))


@pytest.mark.parametrize(("owner", "name"), _pairs(PIN_PROTECTED))
def test_the_listed_pin_protected_name_exists(owner, name):
    """Not a promise: when this fails, update both lists with the change."""
    assert _has(_owner(owner), name)


def test_a_name_that_is_gone_is_found_missing():
    for owner in PIN_PROTECTED:
        assert not _has(_owner(owner), "_no_such_name")


@pytest.mark.parametrize(
    ("title", "names"),
    [("Runtime names", RUNTIME), ("Pin-protected names", PIN_PROTECTED)],
)
def test_the_layout_document_lists_the_same_names(title, names):
    assert _documented(title) == names


def test_the_layout_document_lists_the_string_registered_targets():
    for target in STRING_TARGETS:
        assert f"`{target}`" in _section()
