# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Task-5 plan provider: host row authority for the transaction.

`advance_model_rows` proves that its :class:`RowPlan` columns reproduce
each row's :class:`PreparedRowBinding`; this module is where those
bindings are MINTED truthfully. The model's ``prepare_row_plan_context``
runner hook observes the final host row order (request ids, scheduled
CPU token ids, per-request block ids, and each CHUNK's CPU envelope
header from its request-side multimodal feature) and asks the
:class:`SessionRegistry` to join them
into one immutable, consume-once :class:`PlanContext`; ``forward`` then
combines that context with the attention metadata's host row counts
into the transaction's ``RowPlan`` (design §Phase-6c transaction
seams, PORT-ADV-003 as amended).

Authority boundaries, stated exactly:

- The ENGINE is the authority for row order, decode/prefill counts,
  and block allocation (``CachedRequestState.block_ids`` at the pin).
- The REGISTRY is the authority for session identity across steps:
  admission generation, admitted geometry, the current session-control
  prompt, and block-remap rejection. It is stamped host-side from the
  FIRST minted CHUNK's envelope header — the serving tier's twin
  admission record read on CPU before any device work — and updated
  only by later minted CHUNKs.
- The DEVICE remains the cross-check: every envelope is re-validated
  against the plan authority by the transaction's row-status bits, so
  host/device drift masks rows instead of corrupting sessions.

Registry mutations are atomic per hook call. Prompt transitions remain
provisional until the transaction's status is consumed at the normal
scheduling boundary: a failed row clears the proposal and preserves
the prior admitted prompt, while a clean row publishes it.

Torch + stdlib only at import (CPU tensors): the whole module runs under
the macOS loader chain and is differentially tested locally. The item rule
(``encoder_item_fault``) reads core's batched field class from the
processor's field configuration when it is first called.
"""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, fields

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
    ENV_ADMISSION_MS_MOD,
    ENV_CHUNK_SEQUENCE,
    ENV_FINAL_TAIL,
    ENV_GEOMETRY_ID,
    ENV_PROMPT_INDEX,
    ENV_VALID_SAMPLES,
    ENV_VERSION,
    ENVELOPE_HEADER_SLOTS,
    ENVELOPE_VERSION,
    PreparedRowBinding,
    RowPlan,
    forced_eou_candidates,
)
from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
    ADMISSION_EPOCH_MODULUS_MS,
    FRONTEND_CONSTANTS,
    RAW_SAMPLES_PER_CHUNK,
)

#: Per-geometry deadline SLO budget, in ns: the cadence period itself
#: (a row must be serviced before its next chunk would arrive) —
#: derived from the manifest's sample counts and sample rate, never a
#: copied constant. Index = geometry id, in ``RAW_SAMPLES_PER_CHUNK``'s
#: (== ``CADENCES``'s) order.
_SAMPLES_PER_MS = FRONTEND_CONSTANTS["sample_rate"] / 1000
_DEADLINE_BUDGET_NS_BY_GEOMETRY: tuple[int, ...] = tuple(
    round(samples / _SAMPLES_PER_MS * 1_000_000)
    for samples in RAW_SAMPLES_PER_CHUNK.values()
)


#: Ready deadline of a FILE row's chunk: far beyond any stream deadline, so a
#: FILE row never makes its geometry's bucket more urgent (FILE-ROW-001: a
#: file request's rows carry no unit deadline). An absolute nanosecond stamp,
#: comparable with the stream deadlines it is ordered against.
FILE_READY_DEADLINE_NS = 1 << 62


def file_envelope_header(
    *,
    valid_samples: int,
    geometry_id: int,
    final_tail: bool,
    prompt_index: int,
    chunk_sequence: int,
    now_ms: int,
) -> tuple[float, ...]:
    """The CHUNK header a FILE row's chunk carries: the same seven values a
    stream unit carries, so the file runs the streaming transition."""
    header = [0.0] * ENVELOPE_HEADER_SLOTS
    header[ENV_VERSION] = float(ENVELOPE_VERSION)
    header[ENV_VALID_SAMPLES] = float(valid_samples)
    header[ENV_GEOMETRY_ID] = float(geometry_id)
    header[ENV_FINAL_TAIL] = 1.0 if final_tail else 0.0
    header[ENV_PROMPT_INDEX] = float(prompt_index)
    header[ENV_CHUNK_SEQUENCE] = float(chunk_sequence)
    header[ENV_ADMISSION_MS_MOD] = float(int(now_ms) % ADMISSION_EPOCH_MODULUS_MS)
    return tuple(header)


def stream_order_key(header: Sequence[float], *, now_ns: int) -> tuple[int, int]:
    """``(geometry index, ready deadline in ns)`` of a stream CHUNK header,
    for ordering the step's chunk groups."""
    geometry = int(header[ENV_GEOMETRY_ID])
    return geometry, _reconstruct_deadline_ns(
        int(header[ENV_ADMISSION_MS_MOD]), now_ns=now_ns, geometry=geometry
    )


class RequestRowFault(ValueError):
    """A planning fault that the row's request causes through its own prompt
    or multimodal items, as a direct engine client can send them
    (REG-STATE-015): the model state fails that row alone at planning and
    never raises it out of a step. Any other planning ``ValueError`` is a
    violation of core's model-state contract and is raised."""


def envelope_width_fault(width: int, *, carrier_width: int) -> str | None:
    """Why a flat stream envelope of ``width`` values does not fit the
    carrier row of ``carrier_width`` values (the model's ``hidden_size``), or
    ``None``: an envelope holds at least its header and at most the carrier.
    The one width rule of screening (REG-STATE-015) and ``embed_multimodal``."""
    if width < ENVELOPE_HEADER_SLOTS:
        return "envelope is smaller than its header"
    if width > carrier_width:
        return (
            f"envelope of {width} values is wider than the carrier row of "
            f"{carrier_width}"
        )
    return None


# @spec REG-STATE-015
def resolve_row_envelope_header(
    *,
    scheduled_token_id: int,
    placeholder_id: int,
    num_computed_tokens: int,
    mm_features: Sequence[object],
    scheduled_encoder_input_ids: Sequence[int],
    carrier_width: int,
) -> tuple[float, ...] | None:
    """Resolve one row's host CHUNK header independently of cache state.

    ``scheduled_encoder_input_ids`` names encoder cache misses/new compute,
    not every semantically present multimodal feature. The scheduled CPU
    token and the request feature overlapping that one-token window are the
    row authorities; a present encoder-input id only cross-checks them
    (PORT-ADV-003 / PORT-INT-003).

    Its faults fall in two classes (REG-STATE-015). Those the request's
    prompt and items cause raise :class:`RequestRowFault`: a feature not
    placed as the processor places it (:func:`feature_placement_fault`); a
    non-CHUNK row that a feature overlaps; a CHUNK row that no feature, or
    more than one, overlaps; an overlapping feature that is not audio,
    carries no kwargs payload or no envelope payload; an item not shaped as
    the processor builds it (:func:`encoder_item_fault`); an envelope smaller
    than its header or wider than the carrier row (``carrier_width``, the
    model's ``hidden_size``). Those only core's scheduling or multimodal
    delivery can produce raise a plain ``ValueError``: a feature without
    position metadata; a non-CHUNK row with a scheduled encoder input; a
    CHUNK row with more than one scheduled encoder input, or one naming a
    feature other than the overlapping one; an envelope payload that is not
    host-resident. A row with faults of both classes raises
    :class:`RequestRowFault`: the request caused it. A feature without
    position metadata raises at once, and a feature not placed as the
    processor places it fails the row at once: no overlap can be judged
    without either.
    """
    start = int(num_computed_tokens)
    end = start + 1
    contract: list[str] = []
    for index, feature in enumerate(mm_features):
        if getattr(feature, "mm_position", None) is None:
            raise ValueError(f"multimodal feature {index} has no position metadata")
    placement = feature_placement_fault(mm_features)
    if placement is not None:
        raise RequestRowFault(placement)
    overlapping: list[tuple[int, object]] = []
    for index, feature in enumerate(mm_features):
        offset = int(feature.mm_position.offset)
        if offset < end and offset + int(feature.mm_position.length) > start:
            overlapping.append((index, feature))

    scheduled = tuple(int(index) for index in scheduled_encoder_input_ids)
    is_chunk = int(scheduled_token_id) == int(placeholder_id)
    request: str | None = None
    envelope: torch.Tensor | None = None
    if not is_chunk:
        if overlapping:
            request = "non-CHUNK row has an overlapping multimodal feature"
        elif scheduled:
            contract.append("non-CHUNK row has a scheduled encoder input")
    elif len(overlapping) != 1:
        request = (
            "CHUNK row requires exactly one overlapping multimodal feature, found "
            f"{len(overlapping)}"
        )
    else:
        feature_index, feature = overlapping[0]
        if len(scheduled) > 1:
            contract.append("CHUNK row may have at most one encoder input scheduled")
        elif scheduled and scheduled[0] != feature_index:
            contract.append(
                "scheduled encoder input must name the same overlapping feature"
            )
        request, envelope = _envelope_payload(feature, carrier_width=carrier_width)
        if request is None and envelope is not None and envelope.device.type != "cpu":
            contract.append("envelope payload must be host-resident at the hook")
    if request is not None:
        raise RequestRowFault(request)
    if contract:
        raise ValueError("; ".join(contract))
    if envelope is None:
        return None
    return tuple(float(value) for value in envelope[:ENVELOPE_HEADER_SLOTS].tolist())


def _envelope_payload(
    feature: object, *, carrier_width: int
) -> tuple[str | None, torch.Tensor | None]:
    """The overlapping feature's envelope, or the request-caused fault that
    leaves it without one (REG-STATE-015): a CHUNK row's feature carries a
    stream unit's item that the item rule (:func:`encoder_item_fault`)
    takes."""
    fault = encoder_item_fault(feature, carrier_width=carrier_width)
    if fault is not None:
        return f"CHUNK row {fault}", None
    item = feature.data
    if frozenset(item.keys()) != frozenset(STREAM_ITEM_FIELDS):
        return "CHUNK row audio feature has no envelope payload", None
    return None, item["audio"].data


#: The number of prompt positions the model's processor places each unit's
#: feature on: its one carrier token.
FEATURE_POSITIONS = 1


# @spec REG-STATE-015
def feature_placement_fault(mm_features: Sequence[object]) -> str | None:
    """Why a request's features are not placed as the model's processor and
    core's session turns place them, or ``None``.

    The processor places each unit's feature on its one carrier position
    with no embedding mask (a placeholder range of length
    :data:`FEATURE_POSITIONS` and ``is_embed`` ``None``), at its prompt's
    first position, and core moves a later turn's features past the tokens
    before them, so a request's features sit at non-negative, increasing
    offsets. Core's msgpack decoder keeps a placeholder range's ``offset``,
    ``length`` and ``is_embed`` as a direct engine client sends them, and
    core's encoder-input scheduling and gather read all three: they search a
    request's features by offset, assuming that order, slice the encoder
    output by the mask's running count and merge the mask into the step's
    Boolean placement mask with a logical OR. The checks read only the
    placement, never the item. A placement is the request's, not its item's,
    so a request whose feature shares the item's identifier keeps that item's
    encoder output. Every feature must have position metadata (core's decoder
    refuses a feature without it)."""
    previous_end = 0
    for index, feature in enumerate(mm_features):
        position = feature.mm_position
        offset, length = int(position.offset), int(position.length)
        if length != FEATURE_POSITIONS:
            return (
                f"multimodal feature {index} spans {length} positions, not "
                f"{FEATURE_POSITIONS}"
            )
        if position.is_embed is not None:
            return f"multimodal feature {index} carries an embedding mask"
        if offset < previous_end:
            before = "the prompt" if index == 0 else "the end of the feature before it"
            return f"multimodal feature {index} at position {offset} is before {before}"
        previous_end = offset + length
    return None


#: The item of each kind of audio feature as the model's processor builds it
#: (FILE-PROMPT-003; a stream unit's envelope row, SESS-PACK-001): each field
#: name with its tensor's dtype. Each field is batched
#: (``MultiModalFieldConfig.batched``) and holds a one-dimensional tensor; a
#: complete file's fields are kept on the host.
STREAM_ITEM_FIELDS = {"audio": torch.float32}
FILE_ITEM_FIELDS = {"samples": torch.float32, "file_header": torch.int64}

#: The values of a complete file's ``file_header``: geometry index, locale row
#: and sample count.
FILE_HEADER_VALUES = 3


@functools.cache
def _batched_field_class() -> type:
    """The class of a field the processor declares batched: the only field
    class of an item the item rule takes."""
    from vllm.multimodal.inputs import MultiModalFieldConfig

    return type(MultiModalFieldConfig.batched("audio").field)


# @spec REG-STATE-015, FILE-PROMPT-003
def encoder_item_fault(feature: object, *, carrier_width: int) -> str | None:
    """Why core's encoder path or the model's encoder (``embed_multimodal``)
    would refuse this feature's own item, or ``None`` when they take it.

    They take only an audio item shaped as the model's processor builds it:
    exactly the fields of :data:`STREAM_ITEM_FIELDS` or of
    :data:`FILE_ITEM_FIELDS`, each a batched field holding a dense
    one-dimensional tensor of that field's dtype, a file's fields kept on the
    host, a file header of :data:`FILE_HEADER_VALUES` values and an envelope
    whose width fits the carrier row. Core's msgpack decoder rebuilds each
    field's class from the factory name the sender gives and each tensor
    with the dtype it was sent with, so a direct engine client can send any
    other shape; core batches consecutive items with the same fields and
    field classes and stacks same-shape tensors into the first one's dtype,
    so another shape raises for the whole step or changes a neighbour's
    input. The checks read only the item's metadata, never its values.

    The faults are the item's content, so every request whose feature has
    the same encoder-cache identifier has them too; a fault of a row's
    prompt structure or of a feature's placement
    (:func:`feature_placement_fault`) is not one of them."""
    modality = getattr(feature, "modality", None)
    if modality != "audio":
        return f"feature must be audio, got {modality!r}"
    item = getattr(feature, "data", None)
    if item is None:
        return "audio feature has no kwargs payload"
    try:
        names = frozenset(item.keys())
    except (AttributeError, TypeError):
        return "audio feature has no kwargs payload"
    if names == frozenset(STREAM_ITEM_FIELDS):
        kind = STREAM_ITEM_FIELDS
    elif names == frozenset(FILE_ITEM_FIELDS):
        kind = FILE_ITEM_FIELDS
    else:
        return (
            f"audio item has fields {sorted(map(str, names))}, neither a stream "
            f"unit's {sorted(STREAM_ITEM_FIELDS)} nor a file's "
            f"{sorted(FILE_ITEM_FIELDS)}"
        )
    for name, dtype in kind.items():
        elem = item[name]
        elem_field = getattr(elem, "field", None)
        payload = getattr(elem, "data", None)
        if type(elem_field) is not _batched_field_class():
            return f"audio item field {name!r} is not a batched field"
        if kind is FILE_ITEM_FIELDS and not elem_field.keep_on_cpu:
            return f"file item field {name!r} is not kept on the host"
        if not isinstance(payload, torch.Tensor) or payload.layout != torch.strided:
            return f"audio item field {name!r} is not a dense tensor"
        if payload.dtype != dtype:
            return f"audio item field {name!r} is {payload.dtype}, not {dtype}"
        if payload.dim() != 1:
            return f"audio item field {name!r} has {payload.dim()} dimensions, not 1"
    if kind is FILE_ITEM_FIELDS:
        values = int(item["file_header"].data.shape[0])
        if values != FILE_HEADER_VALUES:
            return f"file header holds {values} values, not {FILE_HEADER_VALUES}"
        return None
    return envelope_width_fault(
        int(item["audio"].data.shape[0]), carrier_width=carrier_width
    )


def _item_of_kind_fault(
    feature: object, kind: dict[str, torch.dtype], *, carrier_width: int
) -> str | None:
    """Why ``feature``'s item is not an item of ``kind`` (a stream unit's,
    :data:`STREAM_ITEM_FIELDS`, or a file's, :data:`FILE_ITEM_FIELDS`) that
    passes :func:`encoder_item_fault`, or ``None``."""
    fault = encoder_item_fault(feature, carrier_width=carrier_width)
    if fault is not None:
        return fault
    names = frozenset(feature.data.keys())
    if names != frozenset(kind):
        return f"audio item has fields {sorted(names)}, not {sorted(kind)}"
    return None


# @spec REG-STATE-015, FILE-PROMPT-003
def request_shape_fault(
    prompt: Sequence[int],
    mm_features: Sequence[object],
    *,
    num_computed_tokens: int,
    chunk_token_id: int,
    file_carrier_id: int,
    carrier_width: int,
) -> str | None:
    """Why a request, as core delivers it to the model state (its prompt,
    ``num_computed_tokens`` and features), is not shaped as the model's
    processor and core's session turns build it, or ``None``: the one rule
    for the requests the model serves (REG-STATE-015).

    The processor builds a stream unit's request from the session packer's
    prompt, the stream-carrier token alone, with the unit's feature on it
    (SESS-PACK-001), and a complete file's request from the file prompt, the
    file-carrier token alone, with the file's feature on it (FILE-PROMPT-001,
    FILE-PROMPT-003). Core folds a stream's later input into the stream as
    its frontier token followed by the input, with ``num_computed_tokens`` 1
    and the input's features moved past the frontier (REG-STATE-008). So a
    request in the rule has its features placed as the processor places them
    (:func:`feature_placement_fault`), and:

    - a fresh request (``num_computed_tokens`` 0) whose first token is the
      file carrier is a file: its prompt is that token alone, and its one
      feature carries a file's item;
    - any other request is a stream. A fresh stream's first token is the
      stream carrier, so its first row is a CHUNK, which registers the
      stream with the session registry. From ``num_computed_tokens`` on, no
      position holds the file carrier, every stream-carrier token carries
      exactly one feature, every feature sits on one, and each carries a
      stream unit's item.

    Every item must pass :func:`encoder_item_fault`. Every request, stream
    or file, holds exactly one token from its ``num_computed_tokens`` on
    (core refuses an empty prompt, so the rule refuses more than one): a
    fresh request is one token long, and a continuing turn is the frontier
    token and one new token. The model declares chunked prefill
    (``persistent_state_chunked_prefill``), so core may schedule a prefix
    of a longer input as a row of its own; a valid first chunk would then
    commit state, and whether the request fails would depend on the split.
    The verdict recorded at ``add_request`` instead fails the request on the
    first step that schedules any chunk of it, so every split ends as the unsplit input does
    (REG-STATE-023). The rule refuses no other token of a stream: the one
    new token of a continuing turn may be a label or a control token, which
    the transaction's protocol checks judge (a forced EOU, TXG-COV-012). It
    reads the prompt, the placements and the items' metadata, never an
    item's values. A feature without position metadata raises
    ``ValueError``: core's msgpack decoder refuses one, so only core can
    deliver it."""
    for index, feature in enumerate(mm_features):
        if getattr(feature, "mm_position", None) is None:
            raise ValueError(f"multimodal feature {index} has no position metadata")
    placement = feature_placement_fault(mm_features)
    if placement is not None:
        return placement
    start = int(num_computed_tokens)
    chunk, file_carrier = int(chunk_token_id), int(file_carrier_id)
    tokens = [int(token) for token in prompt]
    if start == 0 and tokens[:1] == [file_carrier]:
        if len(tokens) != 1:
            return f"file prompt holds {len(tokens)} tokens, not its carrier alone"
        if len(mm_features) != 1:
            return f"file request carries {len(mm_features)} features, not one"
        offset = int(mm_features[0].mm_position.offset)
        if offset != 0:
            return f"file feature at position {offset} is not on its carrier"
        return _item_of_kind_fault(
            mm_features[0], FILE_ITEM_FIELDS, carrier_width=carrier_width
        )
    if start == 0 and tokens[:1] != [chunk]:
        return "a fresh stream request's first token is not the stream carrier"
    rest = tokens[start:]
    if file_carrier in rest:
        position = start + rest.index(file_carrier)
        return f"stream prompt holds the file carrier at position {position}"
    carriers = [start + i for i, token in enumerate(rest) if token == chunk]
    offsets = [int(feature.mm_position.offset) for feature in mm_features]
    # Offsets increase (the placement rule), so the features sit one on each
    # carrier exactly when the two position lists are equal.
    for carrier, offset in itertools.zip_longest(carriers, offsets):
        if carrier == offset:
            continue
        if offset is None or (carrier is not None and carrier < offset):
            return f"stream carrier at position {carrier} carries no feature"
        return f"multimodal feature at position {offset} is not on a stream carrier"
    for index, feature in enumerate(mm_features):
        fault = _item_of_kind_fault(
            feature, STREAM_ITEM_FIELDS, carrier_width=carrier_width
        )
        if fault is not None:
            return f"multimodal feature {index}: {fault}"
    # The one-token clause; a file prompt's length is judged above.
    if len(rest) > 1:
        return (
            f"request holds {len(rest)} tokens to prefill from position "
            f"{start}, not one"
        )
    return None


# @spec REG-STATE-015
def check_envelope_header(
    header: Sequence[float] | None,
    request_id: str,
    *,
    num_prompts: int,
    num_geometries: int,
) -> tuple[int, int, int]:
    """Validate a stream CHUNK row's envelope header; return its geometry,
    prompt index and admission stamp. Every fault is the request's
    (:class:`RequestRowFault`): the header is the client's envelope."""
    if header is None:
        raise RequestRowFault(
            f"CHUNK row {request_id!r} has no overlapping envelope header"
        )
    if len(header) != ENVELOPE_HEADER_SLOTS:
        raise RequestRowFault(
            f"envelope header for {request_id!r} has {len(header)} slots, "
            f"expected {ENVELOPE_HEADER_SLOTS}"
        )
    if _header_int(header, ENV_VERSION, "version") != ENVELOPE_VERSION:
        raise RequestRowFault(
            f"envelope header for {request_id!r} carries version "
            f"{header[ENV_VERSION]!r}, expected {ENVELOPE_VERSION}"
        )
    if _header_int(header, ENV_VALID_SAMPLES, "valid_samples") < 0:
        raise RequestRowFault(
            f"envelope header for {request_id!r} carries a negative valid-sample count"
        )
    final = _header_int(header, ENV_FINAL_TAIL, "final_tail")
    if final not in (0, 1):
        raise RequestRowFault(
            f"envelope header for {request_id!r} carries a non-boolean final "
            f"flag {final}"
        )
    _header_int(header, ENV_CHUNK_SEQUENCE, "chunk_sequence")
    geometry = _header_int(header, ENV_GEOMETRY_ID, "geometry_id")
    if not 0 <= geometry < num_geometries:
        raise RequestRowFault(
            f"envelope header for {request_id!r} carries geometry {geometry} "
            "outside the admitted set"
        )
    prompt = _header_int(header, ENV_PROMPT_INDEX, "prompt_index")
    if not 0 <= prompt < num_prompts:
        raise RequestRowFault(
            f"envelope header for {request_id!r} carries prompt {prompt} "
            "outside the prompt dictionary"
        )
    # Host-side mirror of the device-side range check (design
    # §Ingress-deadline plumbing) — the same dual-validation pattern used
    # for geometry/prompt.
    admission_ms_mod = _header_int(header, ENV_ADMISSION_MS_MOD, "admission_ms_mod")
    if not 0 <= admission_ms_mod < ADMISSION_EPOCH_MODULUS_MS:
        raise RequestRowFault(
            f"envelope header for {request_id!r} carries "
            f"admission_ms_mod {admission_ms_mod} outside "
            f"[0, {ADMISSION_EPOCH_MODULUS_MS})"
        )
    return geometry, prompt, admission_ms_mod


def _reconstruct_deadline_ns(
    admission_ms_mod: int, *, now_ns: int, geometry: int
) -> int:
    """The absolute deadline from the envelope's wraparound admission
    stamp, the worker's own wall-clock ``now_ns``, and the geometry's
    cadence-period budget (design §Ingress-deadline plumbing).

    Wraparound-safe by construction: correct as long as true elapsed
    time between minting and this reconstruction stays under
    ``ADMISSION_EPOCH_MODULUS_MS`` milliseconds (~4.66 hours) — see
    that constant's docstring for the headroom argument.
    """
    now_ms_mod = (now_ns // 1_000_000) % ADMISSION_EPOCH_MODULUS_MS
    elapsed_ms = (now_ms_mod - admission_ms_mod) % ADMISSION_EPOCH_MODULUS_MS
    admission_ns = now_ns - elapsed_ms * 1_000_000
    return admission_ns + _DEADLINE_BUDGET_NS_BY_GEOMETRY[geometry]


def _row_deadline_ns(
    row: ObservedRow, admission_ms_mod: int, *, now_ns: int, geometry: int
) -> int:
    """A CHUNK row's ready deadline; a FILE row has none (it sorts last)."""
    if row.is_file:
        return FILE_READY_DEADLINE_NS
    return _reconstruct_deadline_ns(admission_ms_mod, now_ns=now_ns, geometry=geometry)


@dataclass(frozen=True)
class ObservedRow:
    """One scheduled model row as the runner hook sees it, host-side.

    ``envelope_header``: the first :data:`ENVELOPE_HEADER_SLOTS` values
    of the CPU feature overlapping a CHUNK row's scheduled token,
    irrespective of encoder-cache hit/miss; ``None`` for non-CHUNK rows.
    ``has_prior_state`` mirrors the scheduler's freshness authority
    (``num_computed_tokens > 0``).
    """

    request_id: str
    block_id: int
    scheduled_token_id: int
    has_prior_state: bool
    envelope_header: tuple[float, ...] | None
    endpoint_mode: int = 0
    endpoint_threshold_frames: int = 0
    endpoint_residue_frames: int = 0
    is_file: bool = False
    file_advances: bool = False
    #: Bind the row as non-CHUNK so the transaction fails it alone.
    reject: bool = False

    def advances_chunk(self, placeholder_id: int) -> bool:
        """Whether the row's role this step is a CHUNK (host authority)."""
        if self.is_file:
            return self.file_advances
        return self.scheduled_token_id == placeholder_id


@dataclass(frozen=True)
class PlanContext:
    """One step's immutable host row authority (consume-once).

    Parallel CPU columns plus the atomically minted bindings; ``forward``
    splits rows by the metadata's decode/prefill counts and hands the
    result to the transaction, whose preflight re-proves that every
    column reproduces its binding.
    """

    step: int
    request_ids: tuple[str, ...]
    bindings: tuple[PreparedRowBinding, ...]
    block_ids: torch.Tensor
    geometry_id: torch.Tensor
    prompt_index: torch.Tensor
    is_chunk: torch.Tensor
    has_prior_state: torch.Tensor
    admission_generation: torch.Tensor
    ready_deadline_ns: torch.Tensor
    live_block_ids: torch.Tensor
    endpoint_mode: torch.Tensor
    endpoint_threshold_frames: torch.Tensor
    endpoint_residue_frames: torch.Tensor
    is_file: torch.Tensor = field(
        default_factory=lambda: torch.zeros(0, dtype=torch.bool)
    )
    #: Per-row planned-rejection bits (TXG-COV-010): a row that planning
    #: failed stays in the plan, bound non-CHUNK, with its bit set. Empty
    #: when no row failed at planning.
    planned_rejection: torch.Tensor = field(
        default_factory=lambda: torch.zeros(0, dtype=torch.bool)
    )
    #: Per-row forced-EOU candidate bits (TXG-COV-012): a non-CHUNK row whose
    #: host-recorded scheduled token is the EOU token. Empty when no row is
    #: one.
    forced_eou_candidate: torch.Tensor = field(
        default_factory=lambda: torch.zeros(0, dtype=torch.bool)
    )


@dataclass
class _Session:
    block_id: int
    generation: int
    geometry_id: int
    prompt_index: int
    pending_prompt_index: int | None = None
    progress_unit: int = -1
    progress_counter: int = 0
    progress_key: tuple[int, int, int] = (-1, -1, -1)
    progress_flushed: bool = False


def _header_int(header: Sequence[float], slot: int, name: str) -> int:
    value = header[slot]
    if not math.isfinite(value) or value != math.trunc(value):
        raise RequestRowFault(
            f"envelope header {name} is not an exact integer: {value!r}"
        )
    return int(value)


class SessionRegistry:
    """Worker-side session identity authority (design §Phase-6c seams).

    Registers a session atomically at its first minted CHUNK, retains
    parked sessions, prunes on request completion, and rejects block
    remapping, duplicate block ownership, and re-admission of a live
    request before any state access. ``admission_generation`` is a
    process-monotonic counter — the capture/status ABA guard across
    block reuse.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, _Session] = {}
        self._blocks: dict[int, str] = {}
        self._generation = 0

    def __len__(self) -> int:
        return len(self._sessions)

    def prune(self, resident_request_ids: Collection[str]) -> None:
        """Drop sessions whose request is no longer worker-resident."""
        keep = set(resident_request_ids)
        for req_id in [r for r in self._sessions if r not in keep]:
            session = self._sessions.pop(req_id)
            self._blocks.pop(session.block_id, None)

    # @spec PORT-SESS-016
    def publish_progress(
        self,
        request_id: str,
        generation: int,
        raw: tuple[int, int, int],
        *,
        starts_chunk: bool,
    ) -> tuple[int, int, int] | None:
        """Consume one status-clean transaction after registry lease validation.

        The worker's consume-once commit sink is the authority for control
        commits. Logical units include forced controls as well as CHUNKs;
        frontend counters alone cannot identify those ticketless units.
        """
        session = self._sessions.get(request_id)
        if (
            session is None
            or session.generation != generation
            or session.progress_flushed
        ):
            return None
        sequence, cursor, phase = raw
        if starts_chunk:
            if sequence <= session.progress_counter:
                return None
            session.progress_counter = sequence
            session.progress_unit += 1
        elif phase in (4, 5):
            session.progress_unit += 1
            phase -= 3
            if phase == 1:
                # Forced EOU commit alone is not a CHUNK, cursor advance,
                # or legal park. Retain its unit identity without progress.
                return None
        elif phase == 3:
            session.progress_unit += 1
            session.progress_flushed = True
        key = (session.progress_unit, cursor, phase)
        if key <= session.progress_key:
            return None
        session.progress_key = key
        return key

    def live_block_ids(self) -> list[int]:
        """The registry's allocated-block liveness authority, sorted."""
        return sorted(self._blocks)

    def validate_lease(self, bindings: Sequence[PreparedRowBinding]) -> None:
        """Reserve-time lease check: every binding must be CURRENT.

        Raises:
            ValueError: a binding whose request is unknown or whose
                block/generation no longer matches the registry — the
                composite reservation must fail pre-commit rather than
                stage status for a swapped or reused row.

        """
        for binding in bindings:
            session = self._sessions.get(binding.request_id)
            if session is None:
                raise ValueError(
                    f"lease check: request {binding.request_id!r} is not registered"
                )
            if (
                session.block_id != binding.block_id
                or session.generation != binding.admission_generation
            ):
                raise ValueError(
                    f"lease check: request {binding.request_id!r} binding does not "
                    "match the current registry lease"
                )

    def lease_is_current(self, bindings: Sequence[PreparedRowBinding]) -> bool:
        """No-fail stage-time revalidation of the same lease facts."""
        try:
            self.validate_lease(bindings)
        except ValueError:
            return False
        return True

    def resolve_status(
        self,
        *,
        request_id: str,
        admission_generation: int,
        clean: bool,
    ) -> bool:
        """Resolve one staged prompt proposal at status consumption.

        Returns ``False`` for a stale request/generation report instead
        of raising: this runs after resident commit at the scheduling
        boundary, where ABA drift is a recorded fatal fact.
        """
        session = self._sessions.get(request_id)
        if session is None or session.generation != admission_generation:
            return False
        if clean and session.pending_prompt_index is not None:
            session.prompt_index = session.pending_prompt_index
        session.pending_prompt_index = None
        return True

    @staticmethod
    def _parse_chunk_header(
        row: ObservedRow,
        *,
        num_prompts: int,
        num_geometries: int,
    ) -> tuple[int, int, int]:
        return check_envelope_header(
            row.envelope_header,
            row.request_id,
            num_prompts=num_prompts,
            num_geometries=num_geometries,
        )

    # @spec SESS-MODEL-001, SESS-MODEL-002
    def bind_rows(
        self,
        rows: Sequence[ObservedRow],
        *,
        placeholder_id: int,
        num_prompts: int,
        num_geometries: int,
        now_ns: int,
        resident_request_ids: Sequence[str] | None = None,
        server_geometry: int | None = None,
    ) -> tuple[PreparedRowBinding, ...]:
        """Mint one binding per observed row, atomically per step.

        Registration, remap rejection, prompt-transition detection, and
        deadline minting happen here — the single writer of registry
        state. A defect at this tier (malformed header from OUR serving
        tier, block remap, duplicate ownership, unregistered
        continuation) raises: this is the host structural tier, before
        any resident read (PORT-STATE-007 posture).

        ``now_ns``: the WORKER's own wall-clock nanoseconds since
        epoch (design §Ingress-deadline plumbing) — NOT monotonic;
        every CHUNK row's true deadline is reconstructed from the
        envelope's wraparound admission stamp against this reference,
        so it must be directly comparable to the frontend process's
        wall clock (the same cross-process basis vLLM's own scheduler
        uses for ``Request.arrival_time``).

        ``server_geometry``: the server's one geometry index. A CHUNK row
        whose first unit names another geometry, or whose later unit names a
        geometry other than the server's or the one its stream started with,
        is registered (so the lease stays valid) but bound as a non-CHUNK
        row: it fails at planning, alone, ending its request with an error
        instead of running at a foreign geometry (SESS-MODEL-001,
        SESS-MODEL-002, FILE-PROMPT-007). ``None`` checks no geometry.
        """
        if now_ns <= 0:
            raise ValueError("now_ns must be a positive wall-clock nanosecond stamp")
        # Two-phase delta commit: validate the complete row set against
        # a filtered registry view, staging only newly admitted sessions
        # and prompt proposals. No resident map is cloned on the hot path.
        keep = None if resident_request_ids is None else set(resident_request_ids)
        if keep is not None:
            missing = {row.request_id for row in rows if row.request_id not in keep}
            if missing:
                raise ValueError(
                    "scheduled rows absent from worker-resident authority: "
                    f"{sorted(missing)}"
                )
        new_sessions: dict[str, _Session] = {}
        new_blocks: dict[int, str] = {}
        prompt_updates: dict[str, int | None] = {}
        staged_generation = self._generation

        def visible_session(request_id: str) -> _Session | None:
            if request_id in new_sessions:
                return new_sessions[request_id]
            if keep is not None and request_id not in keep:
                return None
            return self._sessions.get(request_id)

        def visible_block_owner(block_id: int) -> str | None:
            if block_id in new_blocks:
                return new_blocks[block_id]
            owner = self._blocks.get(block_id)
            if owner is not None and (keep is None or owner in keep):
                return owner
            return None

        seen: set[str] = set()
        bindings: list[PreparedRowBinding] = []
        for row in rows:
            if row.request_id in seen:
                raise ValueError(
                    f"request {row.request_id!r} appears twice in one step's row plan"
                )
            seen.add(row.request_id)
            if row.reject:
                # TXG-COV-010, REG-STATE-015: a row the model state failed at
                # planning stays at its position, bound non-CHUNK. Its request
                # is registered when it is new, so the step's lease holds.
                session = visible_session(row.request_id)
                if session is None:
                    owner = visible_block_owner(row.block_id)
                    if owner is not None:
                        raise ValueError(
                            f"block {row.block_id} is already owned by {owner!r} — "
                            "duplicate ownership"
                        )
                    staged_generation += 1
                    session = _Session(
                        block_id=row.block_id,
                        generation=staged_generation,
                        geometry_id=0 if server_geometry is None else server_geometry,
                        prompt_index=0,
                    )
                    new_sessions[row.request_id] = session
                    new_blocks[row.block_id] = row.request_id
                elif session.block_id != row.block_id:
                    raise ValueError(
                        f"request {row.request_id!r} block remapped from "
                        f"{session.block_id} to {row.block_id} — resident "
                        "state never migrates outside park serialization"
                    )
                bindings.append(
                    PreparedRowBinding(
                        request_id=row.request_id,
                        block_id=row.block_id,
                        admission_generation=session.generation,
                        geometry_id=session.geometry_id,
                        prompt_index=session.prompt_index,
                        prior_prompt_index=session.prompt_index,
                        allow_prompt_transition=False,
                        is_chunk=False,
                        ready_deadline_ns=0,
                    )
                )
                continue
            is_chunk = row.advances_chunk(placeholder_id)
            if not is_chunk and row.envelope_header is not None:
                raise ValueError(
                    f"non-CHUNK row {row.request_id!r} carries a scheduled envelope"
                )
            session = visible_session(row.request_id)
            if is_chunk and not row.has_prior_state:
                if session is not None:
                    raise ValueError(
                        f"request {row.request_id!r} re-admitted while "
                        "still registered — resident sessions are never "
                        "recomputed (PORT-STATE-005)"
                    )
                owner = visible_block_owner(row.block_id)
                if owner is not None:
                    raise ValueError(
                        f"block {row.block_id} is already owned by {owner!r} — "
                        "duplicate ownership"
                    )
                geometry, prompt, admission_ms_mod = self._parse_chunk_header(
                    row,
                    num_prompts=num_prompts,
                    num_geometries=num_geometries,
                )
                staged_generation += 1
                session = _Session(
                    block_id=row.block_id,
                    generation=staged_generation,
                    geometry_id=geometry,
                    prompt_index=prompt,
                )
                new_sessions[row.request_id] = session
                new_blocks[row.block_id] = row.request_id
                # SESS-MODEL-002: the first unit fixes the stream's geometry;
                # one other than the server's fails the row.
                unserved = server_geometry is not None and geometry != server_geometry
                bindings.append(
                    PreparedRowBinding(
                        request_id=row.request_id,
                        block_id=row.block_id,
                        admission_generation=session.generation,
                        geometry_id=geometry,
                        prompt_index=prompt,
                        prior_prompt_index=prompt,
                        allow_prompt_transition=False,
                        is_chunk=not unserved,
                        ready_deadline_ns=0
                        if unserved
                        else _row_deadline_ns(
                            row, admission_ms_mod, now_ns=now_ns, geometry=geometry
                        ),
                    )
                )
                continue
            if session is None:
                raise ValueError(
                    f"continuing row {row.request_id!r} is not registered — the worker "
                    "never observed its first CHUNK"
                )
            if session.block_id != row.block_id:
                raise ValueError(
                    f"request {row.request_id!r} block remapped from "
                    f"{session.block_id} to {row.block_id} — resident "
                    "state never migrates outside park serialization"
                )
            if session.pending_prompt_index is not None:
                raise ValueError(
                    f"request {row.request_id!r} has a prompt status pending from the "
                    "previous CHUNK"
                )
            if is_chunk:
                header_geometry, prompt, admission_ms_mod = self._parse_chunk_header(
                    row,
                    num_prompts=num_prompts,
                    num_geometries=num_geometries,
                )
                if header_geometry != session.geometry_id or (
                    server_geometry is not None and header_geometry != server_geometry
                ):
                    # SESS-MODEL-001: a stream's geometry is fixed by its
                    # first unit; a later unit for another geometry fails the
                    # row (bound as non-CHUNK, so the role cross-check masks
                    # it and its state is left untouched).
                    bindings.append(
                        PreparedRowBinding(
                            request_id=row.request_id,
                            block_id=row.block_id,
                            admission_generation=session.generation,
                            geometry_id=session.geometry_id,
                            prompt_index=session.prompt_index,
                            prior_prompt_index=session.prompt_index,
                            allow_prompt_transition=False,
                            is_chunk=False,
                            ready_deadline_ns=0,
                        )
                    )
                    continue
                prior = session.prompt_index
                # Provisional only: resolve_status publishes it after a
                # clean transaction status, or clears it on failure.
                prompt_updates[row.request_id] = prompt if prompt != prior else None
                bindings.append(
                    PreparedRowBinding(
                        request_id=row.request_id,
                        block_id=row.block_id,
                        admission_generation=session.generation,
                        geometry_id=session.geometry_id,
                        prompt_index=prompt,
                        prior_prompt_index=prior,
                        allow_prompt_transition=prompt != prior,
                        is_chunk=True,
                        # The SESSION's admitted geometry, not the
                        # envelope's parsed value — the same
                        # authority-over-cross-check pattern used for
                        # the admitted prompt (device-side
                        # ROW_STATUS_GEOMETRY already cross-checks the
                        # envelope against this same host authority).
                        ready_deadline_ns=_row_deadline_ns(
                            row,
                            admission_ms_mod,
                            now_ns=now_ns,
                            geometry=session.geometry_id,
                        ),
                    )
                )
                continue
            bindings.append(
                PreparedRowBinding(
                    request_id=row.request_id,
                    block_id=row.block_id,
                    admission_generation=session.generation,
                    geometry_id=session.geometry_id,
                    prompt_index=session.prompt_index,
                    prior_prompt_index=session.prompt_index,
                    allow_prompt_transition=False,
                    is_chunk=False,
                    ready_deadline_ns=0,
                )
            )
        if keep is not None:
            self.prune(keep)
        self._sessions.update(new_sessions)
        self._blocks.update(new_blocks)
        for request_id, pending_prompt in prompt_updates.items():
            self._sessions[request_id].pending_prompt_index = pending_prompt
        self._generation = staged_generation
        return tuple(bindings)


# @spec TXG-COV-010
def prepare_plan_context(
    registry: SessionRegistry,
    rows: Sequence[ObservedRow],
    *,
    resident_request_ids: Sequence[str],
    placeholder_id: int,
    num_prompts: int,
    num_geometries: int,
    now_ns: int,
    step: int,
    server_geometry: int | None = None,
    eou_token_id: int | None = None,
) -> PlanContext:
    """One hook invocation: prune, mint bindings, build the columns.

    A row that planning failed (a foreign geometry, or a row the caller
    marked ``reject``) stays at its position, bound non-CHUNK, with its
    planned-rejection bit set (TXG-COV-010).

    ``eou_token_id``: the served EOU token; with it, every non-CHUNK row
    whose scheduled token is that token is marked a forced-EOU candidate
    (TXG-COV-012).
    """
    bindings = registry.bind_rows(
        rows,
        placeholder_id=placeholder_id,
        num_prompts=num_prompts,
        num_geometries=num_geometries,
        now_ns=now_ns,
        resident_request_ids=resident_request_ids,
        server_geometry=server_geometry,
    )
    failed = [
        row.reject or (row.advances_chunk(placeholder_id) and not binding.is_chunk)
        for row, binding in zip(rows, bindings)
    ]
    candidates = forced_eou_candidates(
        [row.scheduled_token_id for row in rows],
        [binding.is_chunk for binding in bindings],
        eou_token_id,
    )
    return PlanContext(
        step=step,
        request_ids=tuple(b.request_id for b in bindings),
        bindings=bindings,
        block_ids=torch.tensor([b.block_id for b in bindings], dtype=torch.int64),
        geometry_id=torch.tensor([b.geometry_id for b in bindings], dtype=torch.int64),
        prompt_index=torch.tensor(
            [b.prompt_index for b in bindings], dtype=torch.int64
        ),
        is_chunk=torch.tensor([b.is_chunk for b in bindings], dtype=torch.bool),
        has_prior_state=torch.tensor(
            [row.has_prior_state for row in rows], dtype=torch.bool
        ),
        admission_generation=torch.tensor(
            [b.admission_generation for b in bindings], dtype=torch.int64
        ),
        ready_deadline_ns=torch.tensor(
            [b.ready_deadline_ns for b in bindings], dtype=torch.int64
        ),
        live_block_ids=torch.tensor(registry.live_block_ids(), dtype=torch.int64),
        endpoint_mode=torch.tensor(
            [row.endpoint_mode for row in rows], dtype=torch.int64
        ),
        endpoint_threshold_frames=torch.tensor(
            [row.endpoint_threshold_frames for row in rows],
            dtype=torch.int64,
        ),
        endpoint_residue_frames=torch.tensor(
            [row.endpoint_residue_frames for row in rows],
            dtype=torch.int64,
        ),
        is_file=torch.tensor([row.is_file for row in rows], dtype=torch.bool),
        planned_rejection=torch.tensor(failed if any(failed) else [], dtype=torch.bool),
        forced_eou_candidate=torch.tensor(
            candidates if any(candidates) else [], dtype=torch.bool
        ),
    )


class PlanContextSlot:
    """Consume-once staging between the runner hook and ``forward``.

    ``stage`` replaces any unconsumed context (a context stranded by an
    exception or warm-up call can never leak into a later step);
    ``consume`` pops exactly once and fails loudly when nothing was
    staged this step.
    """

    def __init__(self) -> None:
        self._context: PlanContext | None = None

    def stage(self, context: PlanContext) -> None:
        self._context = context

    def consume(self) -> PlanContext:
        context = self._context
        self._context = None
        if context is None:
            raise ValueError(
                "no staged PlanContext: the prepare_row_plan_context "
                "runner hook did not run for this step (or the context "
                "was already consumed)"
            )
        return context


def build_row_plan(
    context: PlanContext,
    *,
    num_decodes: int,
    num_prefills: int,
    null_block_id: int,
    num_pool_blocks: int,
    execution_tier: int = 0,
) -> RowPlan:
    """Combine the consumed context with the metadata's host counts.

    The engine's decode/prefill split must agree with the context's
    prior-state column (a decode row without prior state, or a fresh
    row classified decode, is host/engine drift and fails the call
    here — before the transaction's own preflight re-proves the
    bindings).
    """
    n_real = len(context.bindings)
    if num_decodes < 0 or num_prefills < 0:
        raise ValueError("negative metadata row counts")
    if num_decodes + num_prefills != n_real:
        raise ValueError(
            f"metadata rows {num_decodes}+{num_prefills} disagree with the staged "
            f"context's {n_real} rows"
        )
    if bool((~context.has_prior_state[:num_decodes]).any()):
        raise ValueError("a decode row has no prior state — engine/context row drift")
    return RowPlan(
        state_indices_d=context.block_ids[:num_decodes].reshape(-1, 1),
        num_decodes=num_decodes,
        state_indices_p=context.block_ids[num_decodes:],
        num_prefills=num_prefills,
        has_initial_states_p=context.has_prior_state[num_decodes:],
        null_block_id=null_block_id,
        num_pool_blocks=num_pool_blocks,
        live_block_ids=context.live_block_ids,
        geometry_id=context.geometry_id,
        prompt_index=context.prompt_index,
        is_chunk=context.is_chunk,
        admission_generation=context.admission_generation,
        ready_deadline_ns=context.ready_deadline_ns,
        request_ids=context.request_ids,
        execution_tier=execution_tier,
        bindings=context.bindings,
        endpoint_mode=context.endpoint_mode,
        endpoint_threshold_frames=context.endpoint_threshold_frames,
        endpoint_residue_frames=context.endpoint_residue_frames,
        is_file=context.is_file,
        forced_eou_candidate=context.forced_eou_candidate,
        **_planned_rejection_field(context),
    )


def _planned_rejection_field(context: PlanContext) -> dict[str, torch.Tensor]:
    """The plan's ``planned_rejection`` argument, when ``RowPlan`` has the
    field (the transaction's planned-rejection mask, TXG-MASK-006)."""
    if "planned_rejection" not in {f.name for f in fields(RowPlan)}:
        return {}
    return {"planned_rejection": context.planned_rejection}
