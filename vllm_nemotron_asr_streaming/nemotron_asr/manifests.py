# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint-profile manifests (PORT-WGT-004 / PORT-STATE-009 / PORT-INT-005).

The reusable capability boundary the port authors at publish time and
asserts at model startup: four small, checkpoint-derived manifests
(state / geometry / transition / emission) plus a checkpoint profile
naming their content hashes. Every manifest is canonical-JSON-hashable
so a startup mismatch names the first offending field rather than
silently drifting (PORT-STATE-009).

This module is the single source of the canonical field NAMES and
ORDER for the seven-slot session book, the eight frontend counters,
the seven envelope header slots, and the frontend constants/boundary
formulas — ``advance.py``'s torch-side slot constants and the Phase-6
The persistent-state descriptor and ``rnnt`` layouts must match these tuples
exactly.

STDLIB ONLY — no ``torch``, no ``vllm`` package import. This is
what lets ``test_manifests.py`` load this module by file path and run
locally on macOS, unlike the rest of the port (contrast
``test_advance.py``, which is pod-tier).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import regex as re

from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
    BLANK_FRACTION_DENOMINATOR,
    BLANK_FRACTION_NUMERATOR,
    ENDPOINT_BOOK_FIELDS,
    ENDPOINT_BOOK_SCHEMA,
    MAX_WINDOW_FRAMES,
)

#: The five published att-context (left, right) pairs, by nominal
#: cadence label — PORT-EVAL's five-cadence contract (port-design.md).
CADENCES: dict[str, tuple[int, int]] = {
    "80ms": (56, 0),
    "160ms": (56, 1),
    "320ms": (56, 3),
    "560ms": (56, 6),
    "1120ms": (56, 13),
}

#: Raw FP32 mono samples per CHUNK at 16 kHz, by cadence label.
RAW_SAMPLES_PER_CHUNK: dict[str, int] = {
    "80ms": 1_280,
    "160ms": 2_560,
    "320ms": 5_120,
    "560ms": 8_960,
    "1120ms": 17_920,
}

#: Chunk-envelope header slot names, in slot order (design §Chunk
#: envelope; ``advance.py``'s ``ENV_*`` indices mirror this tuple).
#: ``admission_ms_mod`` carries the PORT-owned cadence segmenter's
#: acceptance wall-clock stamp across the frontend-process/worker-
#: process boundary (design §Ingress-deadline plumbing) — vLLM's own
#: scheduler crosses that same boundary with ``time.time()``
#: (``Request.arrival_time``), so wall-clock is the established
#: cross-process basis; it rides the header as milliseconds-since-
#: epoch MODULO :data:`ADMISSION_EPOCH_MODULUS_MS` because an
#: unreduced epoch value is far outside the FP32-exact-integer range
#: every header integer must stay within.
ENVELOPE_HEADER_FIELDS: tuple[str, ...] = (
    "version",
    "valid_samples",
    "geometry_id",
    "final_tail",
    "prompt_index",
    "chunk_sequence",
    "admission_ms_mod",
)

#: The wraparound period for the envelope's admission timestamp: a
#: standard bounded-width relative-clock encoding (the RTP/NTP-
#: short-format pattern) chosen because absolute epoch milliseconds
#: (~1.8e12 today) cannot fit under the FP32-exact-integer ceiling
#: ``2**24``. ~4.66 hours of wraparound headroom is enormous against
#: the ready-to-park latency this timestamp orders (target cadence
#: 80–1120 ms; even severe backlog is expected in seconds, not
#: hours) — reconstruction assumes true elapsed time never reaches
#: this modulus.
ADMISSION_EPOCH_MODULUS_MS = 2**24

#: The seven-slot session book, in page-slot order with each field's
#: OWN initialization rule (the book never initializes wholesale as
#: ``blank_label``). The first four slots keep ``rnnt.py``'s pinned
#: QUEUE_HEAD/QUEUE_LEN/QUEUE_LAST_LABEL/QUEUE_PROMPT order; init
#: sources: ``zeros`` — literal zero; ``blank_label`` — the
#: checkpoint's blank id; ``admitted_prompt``/``admitted_geometry`` —
#: stamped from scheduler admission metadata at fresh-row init, never
#: read from a recycled page.
BOOK_FIELDS: tuple[tuple[str, str], ...] = (
    ("queue_head", "zeros"),
    ("queue_length", "zeros"),
    ("last_label", "blank_label"),
    ("prompt", "admitted_prompt"),
    ("geometry", "admitted_geometry"),
    ("pending_echo", "zeros"),
    ("expected_label", "zeros"),
)

#: The eight int64 frontend counters, in page-slot order. The LLD's
#: six named concepts plus the two accounting slots the transition
#: needs: ``encoded_mel_frames`` (mel frames already consumed by
#: encoder chunking, equal to ``committed_mel_frames`` after every
#: transition) and
#: ``mel_tail_length`` (valid frames in the fixed-width mel tail,
#: < 9 early in a session). All initialize to zero.
FRONTEND_COUNTER_FIELDS: tuple[str, ...] = (
    "total_valid_samples",
    "committed_mel_frames",
    "encoded_mel_frames",
    "raw_tail_origin",
    "raw_tail_length",
    "mel_tail_length",
    "expected_chunk_sequence",
    "finalized",
)

#: The pre-encode prefix width ``P`` of each geometry, in mel frames: the
#: committed frames before the chunk that every encoder input carries
#: (registration design, Frontend geometry). NeMo's
#: cache-aware inference pipeline (public NeMo ``981fd4e``,
#: ``nemo/collections/asr/inference/pipelines/cache_aware_rnnt_pipeline.py``
#: lines 144-172) sizes its feature buffer as
#: ``int((9 * 0.01 + C * 0.01) / 0.01)`` frames, ``9`` being the encoder's
#: pre-encode cache and ``C = 8(r + 1)`` the chunk. Float truncation gives 16
#: rather than 17 at ``C = 8``, so the 80 ms geometry carries an 8-frame
#: prefix; every other geometry carries 9. The port reproduces the pipeline
#: at every geometry.
PRE_ENCODE_PREFIX_FRAMES: dict[str, int] = {
    "80ms": 8,
    "160ms": 9,
    "320ms": 9,
    "560ms": 9,
    "1120ms": 9,
}

#: Frontend constants and boundary formulas — authored into the geometry
#: manifest so a checkpoint whose featurizer differs cannot silently reuse
#: another profile. ``commit_rule``: chunk ``k`` of a stream commits mel
#: frames ``[kC, (k + 1)C)``, featurized over the samples
#: ``[160kC − 160, 160(k + 1)C)`` with pre-emphasis restarted at the window
#: start. ``final_tail_rule``: the final chunk is zero-padded to one chunk,
#: commits ``floor(v / 160)`` frames for ``v`` valid samples, and keeps every
#: encoder output. ``final_tail_min_new_mel_frames``: a final tail commits
#: mel frames only from one whole hop of valid samples; it bounds the mel
#: frames committed, not the frames decoded (a one-frame final tail decodes
#: none at 80 ms). The raw tail holds the one hop of samples before the next
#: chunk.
FRONTEND_CONSTANTS: dict[str, Any] = {
    "sample_rate": 16_000,
    "preemphasis": 0.97,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160,
    "n_mels": 128,
    "log_guard": "2**-24",
    "pre_encode_cache_frames": PRE_ENCODE_PREFIX_FRAMES,
    "prefix_fill": "log(2**-24)",
    "subsampling_factor": 8,
    "raw_tail_capacity": 160,
    "raw_tail_formula": "hop_length",
    "commit_rule": "inference-pipeline-chunk-window-v1",
    "final_tail_rule": "zero-padded-chunk-keep-all-v1",
    "final_tail_min_new_mel_frames": 1,
}

#: The mel tail's capacity: the widest prefix of any geometry.
MEL_TAIL_CAPACITY: int = max(PRE_ENCODE_PREFIX_FRAMES.values())


def pre_encode_prefix_frames(right_context: int) -> int:
    """The prefix width ``P`` of the geometry with this right context."""
    for label, (_, right) in CADENCES.items():
        if right == right_context:
            return PRE_ENCODE_PREFIX_FRAMES[label]
    raise ValueError(f"no geometry has right context {right_context}")


#: The component-scoped precision-policy identity for FP32 bring-up
#: (A8: weight/compute precision changes never implicitly change the
#: state manifest).
PRECISION_POLICY_ID = "fp32-bringup-v1"

#: Session limits, the PORT-INT-002 inputs. A stream's position is its
#: page's int64 input counter, never an envelope header value (Input-driven
#: streams, Sequence rule; slot 5 of the header is reserved), so no header
#: value bounds a stream's length. ``carrier_sequence_modulus`` is the
#: exact-FP32 range of an envelope header integer (``2**24``), which bounds
#: the header values the model reads, such as ``admission_ms_mod``.
SESSION_LIMITS: dict[str, int] = {
    "max_symbols_per_step": 10,
    "max_frames_per_chunk": 14,
    # The row bound: the full checkpoint label capacity of one unit at the
    # largest geometry, 14 frames of at most 10 labels, plus one optional
    # EOU (Input-driven streams, Row bound).
    "queue_capacity": 141,
    "carrier_sequence_modulus": 2**24,
}


def max_emission_tokens(right_context: int) -> int:
    """The per-unit token bound of a geometry: ``(right_context + 1)``
    encoder frames of at most ``max_symbols_per_step`` labels each and one
    optional EOU (PORT-INT-002). The model emits no park token
    (REG-INPUT-002)."""
    return (right_context + 1) * SESSION_LIMITS["max_symbols_per_step"] + 1


#: The one definition of the per-unit emission bound: the largest bound of
#: any implemented geometry, which is the row bound
#: ``SESSION_LIMITS["queue_capacity"]``. The model class's
#: ``realtime_max_tokens`` and ``persistent_state_max_row_output_tokens``
#: and the startup threshold all take this value.
REALTIME_MAX_TOKENS: int = max(
    max_emission_tokens(right) for _, right in CADENCES.values()
)
if REALTIME_MAX_TOKENS != SESSION_LIMITS["queue_capacity"]:
    raise AssertionError("the per-unit emission bound is not the row bound")


def canonical_json(obj: Any) -> str:
    """The canonical JSON serialization every manifest hash is over.

    Sorted keys, compact separators, ASCII-only — so byte-identical
    content always hashes identically regardless of key insertion
    order or platform default separators.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def manifest_hash(obj: Any) -> str:
    """``"sha256:" + hex`` over :func:`canonical_json`'s bytes."""
    digest = hashlib.sha256(canonical_json(obj).encode("ascii")).hexdigest()
    return f"sha256:{digest}"


_DTYPE_BYTES = {"float32": 4, "float16": 2, "int32": 4, "int64": 8}


def encoder_state_dtype_name(config: Any) -> str:
    """The dtype name of the encoder's attention and convolution state.

    ``experimental_encoder_state_dtype`` is an opt-in startup selector,
    valid only with ``experimental_encoder_compute_dtype`` ``"float16"``.
    Under that policy every value the encoder writes to its attention
    and convolution state is an FP16 result widened to FP32, so FP16
    storage holds the same values in half the bytes. Omitted, null or
    ``"float32"`` keeps the published FP32 page.
    """
    selection = getattr(config, "experimental_encoder_state_dtype", None)
    if selection is None or selection == "float32":
        return "float32"
    if selection != "float16":
        raise ValueError(
            "experimental_encoder_state_dtype must be None (null), 'float32' "
            f"or 'float16'; got {selection!r}"
        )
    if getattr(config, "experimental_encoder_compute_dtype", None) != "float16":
        raise ValueError(
            "experimental_encoder_state_dtype 'float16' requires "
            "experimental_encoder_compute_dtype 'float16'"
        )
    return "float16"


#: The values of ``experimental_encoder_window_state``.
ENCODER_WINDOW_STATES: tuple[str, ...] = ("inputs", "projections")


def encoder_window_state_name(config: Any) -> str:
    """The form of each encoder layer's attention window state.

    ``experimental_encoder_window_state`` is an opt-in startup selector.
    ``"inputs"`` (omitted or null) keeps the published page: each layer
    stores its last ``att_context_left`` normed attention inputs
    (``window.channel``). ``"projections"`` stores their ``linear_k`` and
    ``linear_v`` projections instead (``window.key``, ``window.value``) in
    a ring whose next slot is ``window.head``; a step projects only its new
    frames and stores only its valid ones. Both forms take the attention
    cache dtype (:func:`encoder_state_dtype_name`).

    The ring stores at most the most valid frames one step appends, F, of
    any admitted geometry, in distinct slots, so it requires ``F <=
    att_context_left``; any other configuration is refused here, at
    startup.
    """
    selection = getattr(config, "experimental_encoder_window_state", None)
    if selection is None or selection == "inputs":
        return "inputs"
    if selection != "projections":
        raise ValueError(
            "experimental_encoder_window_state must be None (null), 'inputs' "
            f"or 'projections'; got {selection!r}"
        )
    most_valid_frames = max(right + 1 for _, right in CADENCES.values())
    capacity = int(config.att_context_left)
    if most_valid_frames > capacity:
        raise ValueError(
            "experimental_encoder_window_state 'projections' requires the most "
            f"valid frames of one step ({most_valid_frames}) to be at most "
            f"att_context_left ({capacity})"
        )
    return "projections"


#: The values of ``experimental_encoder_window_layout``.
ENCODER_WINDOW_LAYOUTS: tuple[str, ...] = ("ring", "shift")


def encoder_window_layout_name(config: Any) -> str:
    """The storage layout of the projected attention window.

    ``experimental_encoder_window_layout`` is an opt-in startup selector that
    refines ``experimental_encoder_window_state`` ``"projections"`` and is
    not supported with any other window state. ``"ring"`` (omitted or null,
    the default) stores the window's projections in a ring whose next slot
    is ``window.head``. ``"shift"`` keeps the planes in logical order and
    advances them each step by the per-row gather the ``"inputs"`` form uses
    on its inputs; it needs no head for ordering, so ``window.head`` stays
    in the page as ``window.spare`` (the page has the same bytes under both
    layouts) and is never written: it holds zero.
    """
    selection = getattr(config, "experimental_encoder_window_layout", None)
    if selection is None:
        return "ring"
    if encoder_window_state_name(config) != "projections":
        raise ValueError(
            "experimental_encoder_window_layout is not supported without "
            "experimental_encoder_window_state 'projections'; got "
            f"{selection!r}"
        )
    if selection not in ENCODER_WINDOW_LAYOUTS:
        raise ValueError(
            "experimental_encoder_window_layout is not supported with "
            f"{selection!r}; it must be None (null), 'ring' or 'shift'"
        )
    return selection


_INIT_VOCABULARY = frozenset(
    {"zeros", "blank_label", "admitted_prompt", "admitted_geometry"}
)


def _entry_bytes(entry: dict[str, Any]) -> int:
    size = _DTYPE_BYTES[entry["dtype"]]
    n = 1
    for dim in entry["shape"]:
        n *= dim
    return n * size


def author_state_manifest(config: Any) -> dict[str, Any]:
    """Author the state manifest (PORT-WGT-004).

    Schema (``"schema": "state-manifest-v1"``): ``{"schema": ...,
    "precision_policy": PRECISION_POLICY_ID, "entries": [{"name",
    "shape", "dtype", "init"}, ...], "total_page_bytes": int}``.
    ``entries`` enumerate the per-session resumable state exactly
    (PORT-STATE-001), in this order:

    - per encoder layer ``i`` in ``range(config.n_layers)``:
      ``encoder.layers.{i}.window.channel`` ``[att_context_left,
      d_model]`` zeros; ``encoder.layers.{i}.conv.time``
      ``[d_model, conv_kernel - 1]`` zeros, both float32 unless
      :func:`encoder_state_dtype_name` selects float16;
      ``encoder.layers.{i}.window.valid`` ``[1]`` int32 zeros. When
      :func:`encoder_window_state_name` selects ``"projections"``,
      ``window.key`` and ``window.value`` (each ``[att_context_left,
      d_model]`` zeros, the attention cache dtype) and ``window.head``
      (``[1]`` int32 zeros) take ``window.channel``'s place, in that
      order; under :func:`encoder_window_layout_name` ``"shift"`` the third
      entry is named ``window.spare`` (the page has the same bytes and the
      entry is never written);
    - ``frontend.raw_tail`` ``[FRONTEND_CONSTANTS["raw_tail_capacity"]]``
      float32 zeros; ``frontend.mel_tail`` ``[n_mels, MEL_TAIL_CAPACITY]``
      float32 zeros;
    - ``decode.layers.0.replay.queue``
      ``[SESSION_LIMITS["queue_capacity"]]`` int32 zeros; then one
      ``decode.layers.0.replay.book.{name}`` ``[1]`` int32 entry per
      :data:`BOOK_FIELDS` pair, in tuple order, each with ITS OWN
      ``init`` (the pair's second element — the book never initializes
      wholesale);
    - ``padding.frontend_counters_alignment``, int32 zeros, only when the
      counters would otherwise start off an 8-byte boundary;
    - one ``frontend.counters.{name}`` ``[1]`` int64 zeros per
      :data:`FRONTEND_COUNTER_FIELDS` name, in tuple order;
    - ``predictor.layers.0.lstm_state.h`` and ``....c``, each
      ``[pred_rnn_layers, pred_hidden]`` float32 zeros;
    - one ``endpoint.book.{name}`` ``[1]`` int64 zeros per
      :data:`~vllm_nemotron_asr_streaming.nemotron_asr.endpointing.ENDPOINT_BOOK_FIELDS`
      name (``hist``, ``seen``, ``has_label``: the window detector's
      schema v3 book, PORT-SEG-002).

    ``init`` vocabulary: ``"zeros"`` | ``"blank_label"`` |
    ``"admitted_prompt"`` | ``"admitted_geometry"``.
    ``total_page_bytes`` is the exact sum over entries (the A8 pin:
    6,307,720 for the published checkpoint's geometry).

    Args:
        config: the checkpoint's ``NemotronASRConfig`` (or equivalent),
            supplying ``n_layers``, ``att_context_left``, ``d_model``,
            ``conv_kernel``, ``pred_rnn_layers``, ``pred_hidden``, and
            ``n_mels``.

    Returns:
        The state manifest dict.

    """
    entries: list[dict[str, Any]] = []
    encoder_state = encoder_state_dtype_name(config)
    projections = encoder_window_state_name(config) == "projections"
    shift = encoder_window_layout_name(config) == "shift"
    window_planes = ("key", "value") if projections else ("channel",)
    for i in range(config.n_layers):
        for plane in window_planes:
            entries.append(
                {
                    "name": f"encoder.layers.{i}.window.{plane}",
                    "shape": [config.att_context_left, config.d_model],
                    "dtype": encoder_state,
                    "init": "zeros",
                }
            )
        if projections:
            # The ring's next slot; under the shift layout the same bytes
            # are a spare, never written, so that the page's size does not
            # depend on the layout.
            entries.append(
                {
                    "name": f"encoder.layers.{i}.window."
                    + ("spare" if shift else "head"),
                    "shape": [1],
                    "dtype": "int32",
                    "init": "zeros",
                }
            )
        entries.append(
            {
                "name": f"encoder.layers.{i}.conv.time",
                "shape": [config.d_model, config.conv_kernel - 1],
                "dtype": encoder_state,
                "init": "zeros",
            }
        )
        entries.append(
            {
                "name": f"encoder.layers.{i}.window.valid",
                "shape": [1],
                "dtype": "int32",
                "init": "zeros",
            }
        )
    entries.append(
        {
            "name": "frontend.raw_tail",
            "shape": [FRONTEND_CONSTANTS["raw_tail_capacity"]],
            "dtype": "float32",
            "init": "zeros",
        }
    )
    entries.append(
        {
            "name": "frontend.mel_tail",
            "shape": [config.n_mels, MEL_TAIL_CAPACITY],
            "dtype": "float32",
            "init": "zeros",
        }
    )
    # The replay group precedes the int64 frontend counters. The counters
    # start 8-byte aligned: any shortfall is published as explicit int32
    # padding, and no padding entry exists when there is none (REG-STATE-024).
    entries.append(
        {
            "name": "decode.layers.0.replay.queue",
            "shape": [SESSION_LIMITS["queue_capacity"]],
            "dtype": "int32",
            "init": "zeros",
        }
    )
    for name, init in BOOK_FIELDS:
        entries.append(
            {
                "name": f"decode.layers.0.replay.book.{name}",
                "shape": [1],
                "dtype": "int32",
                "init": init,
            }
        )
    shortfall = -sum(_entry_bytes(e) for e in entries) % 8
    if shortfall:
        entries.append(
            {
                "name": "padding.frontend_counters_alignment",
                "shape": [shortfall // _DTYPE_BYTES["int32"]],
                "dtype": "int32",
                "init": "zeros",
            }
        )
    for counter in FRONTEND_COUNTER_FIELDS:
        entries.append(
            {
                "name": f"frontend.counters.{counter}",
                "shape": [1],
                "dtype": "int64",
                "init": "zeros",
            }
        )
    for tensor in ("h", "c"):
        entries.append(
            {
                "name": f"predictor.layers.0.lstm_state.{tensor}",
                "shape": [config.pred_rnn_layers, config.pred_hidden],
                "dtype": "float32",
                "init": "zeros",
            }
        )
    # PORT-SEG-002: the window detector's book, schema v3 (hist, seen,
    # has_label), one int64 each; the predictor's float32 entries end on an
    # 8-byte boundary, so the book needs no padding.
    for name in ENDPOINT_BOOK_FIELDS:
        entries.append(
            {
                "name": f"endpoint.book.{name}",
                "shape": [1],
                "dtype": "int64",
                "init": "zeros",
            }
        )
    return {
        "schema": "state-manifest-v1",
        "precision_policy": PRECISION_POLICY_ID,
        "entries": entries,
        "total_page_bytes": sum(_entry_bytes(e) for e in entries),
    }


def author_geometry_manifest(config: Any) -> dict[str, Any]:
    """Author the geometry manifest (PORT-WGT-004).

    Schema: ``{"schema": "geometry-manifest-v1", "cadences": {label:
    {"att_context": [l, r], "frames_per_chunk": r + 1,
    "raw_samples_per_chunk": RAW_SAMPLES_PER_CHUNK[label]}, ...},
    "envelope": {"version": 2, "header_fields":
    list(ENVELOPE_HEADER_FIELDS)}, "carrier_width":
    config.hidden_size, "frontend": FRONTEND_CONSTANTS}``. One cadence
    entry per :data:`CADENCES` label — the five published cadences,
    immutable per session. ``carrier_width`` must cover the header
    plus the largest admitted raw cadence
    (``len(ENVELOPE_HEADER_FIELDS) + max(RAW_SAMPLES_PER_CHUNK
    .values())``); it is derived and authored, never a copied magic
    constant. Envelope version 2 (bumped from 1) adds the
    ``admission_ms_mod`` header slot (design §Ingress-deadline
    plumbing) — a genuine wire-schema change, not additive-compatible,
    since every consumer validates the exact header slot count.

    Raises:
        ValueError: if ``config.hidden_size`` cannot carry the header
            plus the largest admitted raw cadence.

    """
    needed = len(ENVELOPE_HEADER_FIELDS) + max(RAW_SAMPLES_PER_CHUNK.values())
    if config.hidden_size < needed:
        raise ValueError(
            f"carrier_width (hidden_size={config.hidden_size}) cannot "
            f"carry the chunk envelope: need >= {needed} "
            "(header + largest admitted raw cadence)"
        )
    return {
        "schema": "geometry-manifest-v1",
        "cadences": {
            label: {
                "att_context": [left, right],
                "frames_per_chunk": right + 1,
                "raw_samples_per_chunk": RAW_SAMPLES_PER_CHUNK[label],
            }
            for label, (left, right) in CADENCES.items()
        },
        "envelope": {
            "version": 2,
            "header_fields": list(ENVELOPE_HEADER_FIELDS),
        },
        "carrier_width": config.hidden_size,
        "frontend": FRONTEND_CONSTANTS,
        "endpoint": {
            "algorithm": "blank-fraction-window-v3",
            "installed_modes": ["disabled", "window"],
            "book_schema": ENDPOINT_BOOK_SCHEMA,
            "frame_stride_ms": 80,
            "max_window_frames": MAX_WINDOW_FRAMES,
            "blank_fraction": [BLANK_FRACTION_NUMERATOR, BLANK_FRACTION_DENOMINATOR],
            # A frame whose labels are all punctuation labels without an
            # opening mark is blank; the per-ID table comes from the served
            # tokenizer, and the model reports its digest when it is built.
            "counted_labels": "all-but-punctuation-without-opening-mark",
        },
    }


def author_transition_manifest(config: Any) -> dict[str, Any]:
    """Author the transition manifest (PORT-WGT-004).

    Schema: ``{"schema": "transition-manifest-v1", "transition":
    "advance_session-v1", "roles": ["CHUNK", "REPLAY", "FLUSH"],
    "chunk_roles_entering_transition": ["CHUNK"],
    "session_first_init": "metadata-books-zero-scratch",
    "encode_overlap": "pre-encode-prefix-on-every-chunk",
    "final_tail": "zero-padded-final-chunk-keep-all",
    "echo_policy": "mrv1-echo-verify"}`` — the fixed contract every
    native/fallback/probe caller invokes through (PORT-ADV-001/003).
    ``config`` is accepted for signature uniformity; the transition
    contract is checkpoint-family-fixed.
    """
    del config
    return {
        "schema": "transition-manifest-v1",
        "transition": "advance_session-v1",
        "roles": ["CHUNK", "REPLAY", "EOU", "FLUSH"],
        "chunk_roles_entering_transition": ["CHUNK"],
        "session_first_init": "metadata-books-zero-scratch",
        "encode_overlap": "pre-encode-prefix-on-every-chunk",
        "final_tail": "zero-padded-final-chunk-keep-all",
        "echo_policy": "mrv1-echo-verify",
    }


def author_emission_manifest(config: Any) -> dict[str, Any]:
    """Author the emission manifest (PORT-WGT-004).

    Schema: ``{"schema": "emission-manifest-v1", "limits":
    SESSION_LIMITS, "per_geometry": {label:
    {"max_valid_encoder_frames": int, "max_symbols_per_step":
    SESSION_LIMITS["max_symbols_per_step"], "max_emission_tokens":
    frames * symbols + 1}, ...}}`` — the PORT-INT-002 budget formula,
    ``+ 1`` for the optional EOU, one entry per :data:`CADENCES` label
    with ``max_valid_encoder_frames = frames_per_chunk`` for that
    cadence. ``config`` is accepted for signature uniformity.
    """
    del config
    symbols = SESSION_LIMITS["max_symbols_per_step"]
    return {
        "schema": "emission-manifest-v1",
        "limits": SESSION_LIMITS,
        "per_geometry": {
            label: {
                "max_valid_encoder_frames": right + 1,
                "max_symbols_per_step": symbols,
                "max_emission_tokens": max_emission_tokens(right),
            }
            for label, (_, right) in CADENCES.items()
        },
    }


def author_checkpoint_profile(
    manifest_hashes: dict[str, str],
    *,
    source_checkpoint_digest: str,
    converted_dump_digest: str,
    derived_model_digest: str,
    prompt_dictionary_hash: str,
) -> dict[str, Any]:
    """Author the checkpoint profile (PORT-INT-005).

    Schema: ``{"schema": "checkpoint-profile-v2", "id":
    "cp-nemotron-3.5-asr-streaming-0.6b", "precision_policy":
    PRECISION_POLICY_ID, "limits": SESSION_LIMITS,
    "state_manifest_hash": ..., "geometry_manifest_hash": ...,
    "transition_manifest_hash": ..., "emission_manifest_hash": ...,
    "source_checkpoint_digest": ..., "converted_dump_digest": ...,
    "derived_model_digest": ...,
    "prompt_dictionary_hash": ...,
    "content_hash": "sha256:..."}`` — ``content_hash`` is
    :func:`manifest_hash` over the profile dict WITHOUT the
    ``content_hash`` key itself (no self-reference).

    Args:
        manifest_hashes: the four manifest hashes, keyed
            ``"state"``/``"geometry"``/``"transition"``/``"emission"``.
        source_checkpoint_digest: Exact source ``.nemo`` file digest.
        converted_dump_digest: Exact converted ``nemo_state.safetensors``
            digest recorded by the source-restoring dump step.
        derived_model_digest: Exact published ``model.safetensors`` digest.
        prompt_dictionary_hash: Canonical hash of the complete locale to
            prompt-index dictionary authored into ``config.json``.

    Raises:
        ValueError: if a required digest is missing or malformed.

    """
    for key in ("state", "geometry", "transition", "emission"):
        value = manifest_hashes.get(key)
        if value is None:
            raise ValueError(f"manifest_hashes missing the '{key}' hash")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
            raise ValueError(
                f"manifest_hashes['{key}'] is not a sha256:<64-hex> string: {value!r}"
            )
    identity_hashes = {
        "source_checkpoint_digest": source_checkpoint_digest,
        "converted_dump_digest": converted_dump_digest,
        "derived_model_digest": derived_model_digest,
        "prompt_dictionary_hash": prompt_dictionary_hash,
    }
    for key, value in identity_hashes.items():
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
            raise ValueError(f"{key} is not a sha256:<64-hex> string: {value!r}")
    body: dict[str, Any] = {
        "schema": "checkpoint-profile-v2",
        "id": "cp-nemotron-3.5-asr-streaming-0.6b",
        "precision_policy": PRECISION_POLICY_ID,
        "limits": SESSION_LIMITS,
        "state_manifest_hash": manifest_hashes["state"],
        "geometry_manifest_hash": manifest_hashes["geometry"],
        "transition_manifest_hash": manifest_hashes["transition"],
        "emission_manifest_hash": manifest_hashes["emission"],
        **identity_hashes,
    }
    return dict(body, content_hash=manifest_hash(body))


def verify_state_manifest(
    manifest: dict[str, Any],
    page_specs: list[dict[str, Any]],
) -> None:
    """Assert the state manifest against the ACTUAL registered pages
    (PORT-STATE-009).

    The startup assertion seam. ``page_specs`` is the live model's
    registered per-session state inventory — one ``{"name", "shape",
    "dtype"}`` dict per state tensor, flattened from the semantic
    page-layer classes' emitted specs in registration order — NOT a
    handful of scalar geometry arguments, so the comparison covers
    exactly what the engine allocated. Verification raises naming the
    FIRST mismatch: an entry missing from either side, an
    out-of-order/misnamed entry, a shape or dtype disagreement, an
    unknown ``init`` value, or a ``total_page_bytes`` that disagrees
    with the summed entries or with the summed live specs.

    Args:
        manifest: the state manifest to check
            (``author_state_manifest``'s schema).
        page_specs: the live registered page inventory as described
            above.

    Raises:
        ValueError: naming the first mismatching entry/field — never a
            bare mismatch count.

    """
    if manifest.get("schema") != "state-manifest-v1":
        raise ValueError(
            f"state manifest schema is {manifest.get('schema')!r}, expected "
            "'state-manifest-v1'"
        )
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("state manifest has no 'entries' list")
    for i in range(max(len(entries), len(page_specs))):
        if i >= len(entries):
            raise ValueError(
                f"state manifest is missing entry '{page_specs[i]['name']}' "
                f"(registered page {i})"
            )
        if i >= len(page_specs):
            raise ValueError(
                f"state manifest entry '{entries[i]['name']}' has no registered page "
                f"(entry {i})"
            )
        entry, spec = entries[i], page_specs[i]
        if entry["name"] != spec["name"]:
            raise ValueError(
                f"state manifest entry {i} is '{entry['name']}' but the registered "
                f"page is '{spec['name']}'"
            )
        if list(entry["shape"]) != list(spec["shape"]):
            raise ValueError(
                f"entry '{entry['name']}' shape {list(entry['shape'])} "
                f"disagrees with the registered page shape "
                f"{list(spec['shape'])}"
            )
        if entry["dtype"] != spec["dtype"]:
            raise ValueError(
                f"entry '{entry['name']}' dtype {entry['dtype']!r} "
                f"disagrees with the registered page dtype "
                f"{spec['dtype']!r}"
            )
        if entry.get("init") not in _INIT_VOCABULARY:
            raise ValueError(
                f"entry '{entry['name']}' has unknown init {entry.get('init')!r} "
                f"(allowed: {sorted(_INIT_VOCABULARY)})"
            )
    summed = sum(_entry_bytes(e) for e in entries)
    if manifest.get("total_page_bytes") != summed:
        raise ValueError(
            f"total_page_bytes {manifest.get('total_page_bytes')!r} disagrees with the "
            f"summed entries ({summed})"
        )
