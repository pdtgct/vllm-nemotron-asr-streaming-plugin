# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The advance seam split (ledger P5-1; PORT-ADV-001/003).

The legacy ``run_forward_step`` (``forward_step.py``, deleted at
Task 7) was replaced by two narrower operations that separate the
storage-agnostic checkpoint transition from the outer page-pool
transaction:

- :func:`advance_session` — the ONE storage- and adapter-agnostic
  CHUNK transition (PORT-ADV-001). It owns the incremental frontend:
  the caller hands it raw PCM plus validated controls
  (:class:`ChunkBatch`) and gathered checkpoint state
  (:class:`SessionStateBatch`, including the frontend raw/mel tails and
  counters), and it advances the bounded frontend, encoder,
  conditioning, and RNN-T label loop. It never sees a pool, a
  ``state_indices`` tensor, a queue, or a book.
- :func:`advance_model_rows` — the ONE shared outer transaction
  (PORT-ADV-003) every native/fallback/probe caller passes through. It
  receives the scheduler's row mapping (:class:`RowPlan`) — not a
  pre-joined index tensor — so it itself composes decode-then-prefill
  indices, derives freshness from scheduler metadata (never recycled
  page contents), runs whole-call structural preflight (PORT-STATE-007)
  before any resident read, classifies CHUNK/REPLAY/FLUSH,
  gathers-only-for-CHUNK (PORT-STATE-008), calls ``advance_session``,
  materializes/validates captures, and projects the committed
  adapter-neutral :class:`AdvanceResult` through the selected emission
  adapter in one transaction.

Both operations are implemented as of Phase 6c (the four contract
seams — plan provenance, decode resolver, capture reservation, and
the row-status handoff — are the design's §Phase-6c transaction
seams). The former ``forward_step.py`` / ``run_forward_step`` legacy
path and regression oracle was deleted at Task 7, once the model
``forward`` was rewired through :func:`advance_model_rows` and the
five-cadence pod parity gate passed (ledger P5-1 — a semantic split,
never a second legacy forward path).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

import torch

from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
    ENDPOINT_BOOK_FIELDS,
    valid_policy_columns,
)
from vllm_nemotron_asr_streaming.nemotron_asr.output_ring import (
    TOKEN_VALUE_NAMES,
    RingSlot,
)
from vllm_nemotron_asr_streaming.nemotron_asr.profiling import phase
from vllm_nemotron_asr_streaming.nemotron_asr.state_scatter import (
    execute_masked_page_scatter_,
    execute_masked_slot_scatter_,
    validate_masked_page_scatter,
    validate_masked_slot_scatter,
    warmup_masked_page_scatter,
    warmup_masked_slot_scatter,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from vllm_nemotron_asr_streaming.nemotron_asr.encoder_execution import (
        EncoderCaches,
        EncoderTransition,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr import (
        NemotronASRCore,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
        DecodeState,
        FrameAlignedDecode,
    )

#: An RNN-T bucket decode: ``(conditioned_frames, enc_lengths,
#: predictor, joint, state) -> (token_ids, token_lengths, next_state)``.
#: Both production candidates (``decode_compact_active``,
#: ``decode_dense_masked``) satisfy it; selection is a startup
#: dispatch-table decision from the measured dense-vs-compact profile
#: (PORT-DEC-008), never a hardcoded default.
RnntDecodeFn = Callable[
    ...,
    "tuple[torch.Tensor, torch.Tensor, DecodeState] | FrameAlignedDecode",
]


# @spec PORT-PERF-010
def prepare_encoder_transition_inputs(
    mel: torch.Tensor,
    caches: EncoderCaches,
    out_offsets: torch.Tensor,
    out_lengths: torch.Tensor,
    out_width: int,
    prompt_index: torch.Tensor,
    mel_lengths: torch.Tensor,
) -> tuple[
    torch.Tensor,
    EncoderCaches,
    torch.Tensor,
    torch.Tensor,
    int,
    torch.Tensor,
    torch.Tensor,
]:
    """Build the one transition tuple shared by profile, warmup, and serve.

    ``mel_lengths`` is each row's valid input mel width (pre-encode prefix
    included); the encoder masks its subsampling past it.
    """
    return (
        mel,
        caches,
        out_offsets,
        out_lengths,
        int(out_width),
        prompt_index,
        mel_lengths,
    )


def _has_packed_decode_state_interior(tensor: torch.Tensor) -> bool:
    """Whether ``(batch, hidden)`` is packed with optional layer padding.

    A tiered graph owns ``(layers, P, hidden)`` output storage and returns the
    exact-live ``[:, :B]`` prefix.  For ``B < P`` that prefix is not globally
    contiguous: the unused tier rows remain between predictor layers.  It is
    nevertheless non-overlapping and dense within every live layer when

    ``stride = (sL, hidden, 1)`` and ``sL >= B * hidden``.

    That is the complete layout needed by the read-only validation and
    batch-major resident-state commit below.  Requiring global contiguity
    would force an uncaptured D2D repack after every non-tier-exact replay;
    accepting anything weaker would admit transposed, stepped, or broadcast
    state interiors.
    """
    if tensor.dim() != 3:
        return False
    # Preserve the canonical eager contract exactly. PyTorch may assign
    # arbitrary strides to size-one dimensions while still correctly
    # classifying the tensor as contiguous (for example ``(H, 2H, 1)`` for
    # shape ``(L, 1, H)``), so the fixed-stride proof below is only the
    # additional graph-prefix case.
    if tensor.is_contiguous():
        return True
    _layers, batch, hidden = tensor.shape
    layer_stride, batch_stride, hidden_stride = tensor.stride()
    return (
        hidden_stride == 1 and batch_stride == hidden and layer_stride >= batch * hidden
    )


#: Chunk-envelope header layout (design §Chunk envelope): the versioned
#: FP32 carrier row is ``[version, valid_samples, geometry_id,
#: final_tail, prompt_index, chunk_sequence, admission_ms_mod,
#: samples...]``. Every header integer must be exactly representable
#: in FP32 (< 2**24). Slot order is the LLD's listing order — and
#: ``manifests.ENVELOPE_HEADER_FIELDS`` is the single canonical source
#: of that order; this tuple is cross-pinned to it by test, the same
#: pattern the module docstring already uses for the book/counter
#: slot layouts. VERSION 2 (bumped from 1, design §Ingress-deadline
#: plumbing): adds ``admission_ms_mod``, the PORT-owned segmenter's
#: acceptance wall-clock stamp (milliseconds since epoch modulo
#: ``manifests.ADMISSION_EPOCH_MODULUS_MS``) — a genuine schema
#: change, not additive-compatible, since the transaction validates
#: the exact header slot count on every row. VERSION 3 (Input-driven
#: streams, Sequence rule): the stream's position is the page's input
#: counter, so slot 5 is reserved and producers write 0 there.
ENVELOPE_VERSION = 3
#: The versions a row may carry. Version 2 differs only in stamping a
#: sequence in slot 5, which the model no longer reads; it is accepted
#: until every producer packs version 3.
ACCEPTED_ENVELOPE_VERSIONS = (2, ENVELOPE_VERSION)
(
    ENV_VERSION,
    ENV_VALID_SAMPLES,
    ENV_GEOMETRY_ID,
    ENV_FINAL_TAIL,
    ENV_PROMPT_INDEX,
    ENV_CHUNK_SEQUENCE,
    ENV_ADMISSION_MS_MOD,
) = range(7)
ENVELOPE_HEADER_SLOTS = 7


@dataclass(frozen=True)
class ChunkBatch:
    """Raw PCM plus validated controls for a batch of CHUNK rows.

    The multimodal processor is stateless: it packs raw samples and
    controls, never mel (PORT-REGIME-001 / design §Chunk envelope). One
    row per CHUNK — every cadence unit ``buffer_realtime_audio`` mints,
    including the single explicit final-tail. Transport packet
    boundaries never mint a CHUNK.

    ``samples``: ``(B, S)`` FP32 mono, padded only inside the transport
    row to the largest admitted raw cadence; padding is never
    semantically appended to the audio.
    ``valid_samples``: ``(B,)`` long, the true sample count per row.
    ``geometry_id``: ``(B,)`` long, the admitted geometry; every
    envelope must match the session's admitted geometry before any
    state mutation.
    ``final_tail``: ``(B,)`` bool, the one explicit final-tail marker.
    ``prompt_index``: ``(B,)`` long, the LID prompt slot.
    ``chunk_sequence``: ``(B,)`` long, the monotonically increasing
    expected chunk sequence, validated against the session book.

    All control fields are validated (integer-valued, in range,
    sequence order) before the row is used.
    """

    samples: torch.Tensor
    valid_samples: torch.Tensor
    geometry_id: torch.Tensor
    final_tail: torch.Tensor
    prompt_index: torch.Tensor
    chunk_sequence: torch.Tensor


@dataclass
class SessionStateBatch:
    """Gathered checkpoint state :func:`advance_session` reads and
    mutates in place into the next state (design §advance_session).

    Storage-agnostic: the caller gathers page-backed (or any other)
    tensor views into these fields; NO pools, ``state_indices``, queue,
    or book live here — those are :func:`advance_model_rows`' concern.

    Frontend continuity (the incremental STFT frontend advances inside
    ``advance_session``):
      ``raw_tail``: ``(B, R)`` FP32 raw-sample tail, the hop of samples
      before the next chunk;
      ``mel_tail``: ``(B, 128, 9)`` FP32 committed-boundary mel tail;
      ``frontend_counters``: ``(B, 8)`` int64 control counters, in
      ``manifests.FRONTEND_COUNTER_FIELDS`` order (the manifest is the
      single source of the slot names and order): total valid samples,
      committed mel frames, encoded mel frames, raw-tail origin,
      raw-tail length, mel-tail length, expected chunk sequence, and
      finalization state.

    Encoder / conv (per layer, list index = encoder layer):
      ``channel``: each ``(B, window, d_model)`` left-context window;
      ``window_valid``: each ``(B, 1)`` int32 valid length;
      ``time``: each ``(B, d_model, conv_tail)`` depthwise-conv tail.

    Predictor:
      ``h`` / ``c``: each ``(B, pred_layers, pred_hidden)`` LSTM state;
      ``last_label``: ``(B,)`` long, the predictor's most recent label
      (the RNN-T loop's continuation across chunks).

    Projected window (``experimental_encoder_window_state``
    ``"projections"``; every field ``None`` and ``channel`` populated
    otherwise, ``channel`` empty under it):
      ``key`` / ``value``: each ``(B, window, d_model)``, the window's
      stored projections staged in logical order, dead columns zero;
      ``new_key`` / ``new_value``: each ``(B, F, d_model)`` scratch the
      encoder writes with the step's first F new projections;
      ``count``: ``(B,)`` int64, each row's count of new valid frames, which
      the encoder writes;
      ``head``: one ``(B,)`` int32 tensor, the rows' pre-step ring head
      (layer 0's, shared by every layer).

    Shift layout (``experimental_encoder_window_layout`` ``"shift"``):
    ``key`` / ``value`` are the logical-order planes the encoder advances in
    place, as it does ``channel``; ``new_key``, ``new_value``, ``count`` and
    ``head`` are ``None``.
    """

    raw_tail: torch.Tensor
    mel_tail: torch.Tensor
    frontend_counters: torch.Tensor
    channel: list[torch.Tensor]
    window_valid: list[torch.Tensor]
    time: list[torch.Tensor]
    h: torch.Tensor
    c: torch.Tensor
    last_label: torch.Tensor
    key: list[torch.Tensor] | None = None
    value: list[torch.Tensor] | None = None
    new_key: list[torch.Tensor] | None = None
    new_value: list[torch.Tensor] | None = None
    count: torch.Tensor | None = None
    head: list[torch.Tensor] | None = None

    def window_plane(self) -> torch.Tensor:
        """Layer 0's staged window plane (``channel`` or ``key``)."""
        return self.channel[0] if self.key is None else self.key[0]


@dataclass(frozen=True)
class PreparedCaptures:
    """GPU-resident named captures: padded storage + exact valid
    lengths, never Python lists (PORT-PERF-001). A finalized
    zero-frame CHUNK stages all three tensors with zero valid length
    — the checkpoint record survives even when no model work ran.

    ``frontend_mel``: ``(B, n_mels, T_mel_pad)``; ``mel_lengths``:
    ``(B,)`` long. ``encoder_raw`` / ``encoder_conditioned``:
    ``(B, T_enc_pad, d_model)``; ``encoder_lengths``: ``(B,)`` long.
    """

    frontend_mel: torch.Tensor
    mel_lengths: torch.Tensor
    encoder_raw: torch.Tensor
    encoder_conditioned: torch.Tensor
    encoder_lengths: torch.Tensor


@dataclass(frozen=True)
class AdvanceResult:
    """The adapter-neutral, GPU-RESIDENT result of one
    :func:`advance_session` call (no host synchronization on the
    result path, PORT-PERF-001).

    ``token_ids``: ``(B, K)`` int32, padded; ``token_lengths``:
    ``(B,)`` int32 — row ``b``'s burst is ``token_ids[b,
    :token_lengths[b]]``, ordered, NONBLANK, bounded by
    ``valid_encoder_frames × max_symbols_per_step`` for the row's
    geometry (PORT-INT-002), NOT by the attention window.
    ``row_status``: ``(B,)`` int32 — the device-resolved per-row
    status bitmask (PORT-ADV-004; bit names are
    ``frontend.ROW_STATUS_*``, 0 == committed clean). A row with any
    bit set mutated no state and its burst is zero-length; the
    transaction stages this tensor through its reserved asynchronous
    output handoff and the scheduler consumes it at its next boundary, mapping
    protocol bits to PORT-STATE-008's row tier and invariant bits to
    port-defect escalation — never a raise or device assertion from
    inside the transition.
    ``captures``: :class:`PreparedCaptures` or ``None`` when capture
    is disabled.
    ``token_values``: ``(B, K, 2)`` float32 beside ``token_ids`` or
    ``None`` when the decode arm exposes none: per label, column 0 the
    entropy confidence of the step that emitted it (every row, before the
    ``label_confidence`` select) and column 1 the in-unit encoder frame;
    the EOU token's row is ``(0.0, -1.0)``.

    The result carries no MRV1/runner projection: the selected
    emission adapter turns it into runner rows via an explicit
    :class:`EmissionProjection`; the outer transaction is the sole
    scatter owner.
    """

    token_ids: torch.Tensor
    token_lengths: torch.Tensor
    row_status: torch.Tensor | None = None
    captures: PreparedCaptures | None = None
    frame_emission_counts: torch.Tensor | None = None
    frame_final_labels: torch.Tensor | None = None
    frame_valid_lengths: torch.Tensor | None = None
    token_values: torch.Tensor | None = None

    @property
    def row_valid(self) -> torch.Tensor | None:
        """``(B,)`` bool view of ``row_status``: True == clean."""
        if self.row_status is None:
            return None
        return self.row_status == 0


@dataclass(frozen=True)
class PreparedRowBinding:
    """One atomically prepared request-to-execution authority row.

    Task 5's runner-hook provider mints this immutable snapshot only after
    joining the request id to the session registry and current scheduler
    controls.  :class:`RowPlan` retains vector columns for efficient CPU and
    device operations; structural preflight requires those columns and the
    attention-metadata block composition to reproduce this binding exactly.
    That catches row swaps, generation-column drift, and control-vector drift
    before any resident read. It does not prove registry currency; Task 5's
    consume-once registry lease supplies that live ABA check.
    """

    request_id: str
    block_id: int
    admission_generation: int
    geometry_id: int
    prompt_index: int
    prior_prompt_index: int
    allow_prompt_transition: bool
    is_chunk: bool
    ready_deadline_ns: int


@dataclass(frozen=True)
class RowPlan:
    """The scheduler's authoritative row mapping (design §Initialization
    and row-to-page mapping).

    :func:`advance_model_rows` receives this — NOT a pre-joined index
    tensor — so it composes decode-then-prefill indices itself and can
    prove the composition (PORT-STATE-007), derives freshness from
    scheduler metadata rather than recycled page contents, and knows
    liveness and per-row geometry without a content sentinel.

    ``state_indices_d``: ``(num_decodes_padded, K)`` decode block
    indices; only ``[:num_decodes, 0]`` are real (extra columns are a
    speculative-decode configuration error, not values to flatten;
    CUDA-graph padding rows are excluded by ``num_decodes``).
    ``num_decodes`` / ``num_prefills``: real row counts.
    ``state_indices_p``: ``(num_prefills,)`` prefill block indices.
    ``has_initial_states_p``: ``(num_prefills,)`` bool; ``~mask`` is the
    fresh-row mask (first-chunk prefills initialize from metadata).
    ``null_block_id``: the reserved block that is never a live session
    page. In core's resident pools its page holds the zeros of the pool
    allocation and nothing stores to it, so fresh rows gather their
    zero-initial state from it (TXG-MASK-001, TXG-MASK-007). Profiling
    scratch is not a core pool: its slot 0 holds the descriptor
    initializers, which are zero for every zero-initial component (the
    book row, which is not, keeps its own-page gather and select).
    ``num_pool_blocks``: the resident block-pool size (in-range bound).
    ``live_block_ids``: ``(L,)`` long, the scheduler's liveness
    authority — the block ids currently allocated to resident sessions
    (including blocks allocated to this call's fresh prefills). Every
    real row's index must be a member; a valid-but-non-live index is a
    whole-call structural defect. Liveness is never inferred from page
    contents.
    ``geometry_id``: ``(num_decodes + num_prefills,)`` long, the
    admitted geometry per real row, in decode-then-prefill order.
    ``prompt_index``: ``(num_decodes + num_prefills,)`` long, the
    CURRENT admitted session-control prompt per REAL row (the
    registry's authority under PORT-LID-003 as amended) —
    conditioning uses this value; the envelope's stamped prompt is a
    device cross-check (``ROW_STATUS_PROMPT_MISMATCH``).
    ``is_chunk``: ``(num_decodes + num_prefills,)`` bool, the HOST
    role authority — True for a row whose scheduled token is the
    minted placeholder (design §Phase-6c transaction seams: sync-free
    bucketing requires host-side roles; the device token is the
    cross-check via ``ROW_STATUS_ROLE_MISMATCH``, never the bucketing
    authority).
    ``admission_generation``: ``(num_decodes + num_prefills,)`` long,
    the registry's admission generation per row — the capture
    record's block-reuse/ABA guard.
    ``request_ids``: ordered request identities per real row — the
    status handoff's and capture records' provenance authority.
    ``ready_deadline_ns``: ``(num_decodes + num_prefills,)`` long,
    the scheduler's absolute ready deadline for each selected CHUNK;
    non-CHUNK rows carry zero. Buckets execute by their earliest
    selected-row deadline, never enum/geometry order.
    ``execution_tier``: the engine's padded decode execution-tier
    ceiling under a graph-covered profile; 0 for eager profiles, where
    the live bucket size IS the execution size (PORT-DEC-008 as
    amended).
    ``bindings``: one immutable :class:`PreparedRowBinding` per real
    row, minted atomically by the provider from registry + scheduler
    authority. Preflight requires the composed block and every parallel
    control column to reproduce it exactly; neither an ordered request-id
    tuple nor live-set membership alone establishes row identity. Its
    prior-prompt snapshot and explicit transition authorization let the
    first newly minted CHUNK after a valid locale update replace the old
    persisted prompt; REPLAY/FLUSH can never authorize that transition.

    ``planned_rejection``: empty (no row failed at planning) or
    ``(num_decodes + num_prefills,)`` bool, the HOST authority for rows that
    planning failed (TXG-COV-010). Such a row stays at its scheduled position;
    the body gives it a nonzero status whatever its kind, freshness or token,
    so its masked scatter stores nothing (TXG-MASK-006).

    ``endpoint_window``, ``endpoint_min_blank`` and ``endpoint_mask``: empty
    (no row has an endpoint policy) or one ``int64`` per row, the row's
    admitted window policy ``(T, K, mask)`` (REG-STATE-020, PORT-SEG-002);
    ``(0, 0, 0)`` is endpointing disabled.

    ``label_confidence``: empty (no row opted in) or
    ``(num_decodes + num_prefills,)`` bool, the rows whose stream set
    ``label_confidence``: only their labels' confidence column is reported;
    every other row's is 0.0.

    ``multi_token``: whether a row of the plan scheduled more than one token
    (a multi-token row, which planning fails, REG-STATE-014). The rows are
    then placed by their token positions before the transaction (TXG-TXN-010);
    the transaction never reads it, and transaction graphs decline the step
    by ``multi-token`` (TXG-COV-014).

    :attr:`is_fresh` is the per-row freshness mask the body's gather index
    and book select read (TXG-MASK-001), derived from
    ``has_initial_states_p``.

    All plan tensors are HOST-side (CPU) scheduler/registry authority:
    structural preflight validates them without any device
    synchronization, and the transaction uploads validated indices
    asynchronously for its device gathers.
    """

    state_indices_d: torch.Tensor
    num_decodes: int
    state_indices_p: torch.Tensor
    num_prefills: int
    has_initial_states_p: torch.Tensor
    null_block_id: int
    num_pool_blocks: int
    live_block_ids: torch.Tensor
    geometry_id: torch.Tensor
    prompt_index: torch.Tensor
    is_chunk: torch.Tensor
    admission_generation: torch.Tensor
    ready_deadline_ns: torch.Tensor
    request_ids: tuple[str, ...]
    execution_tier: int
    bindings: tuple[PreparedRowBinding, ...]
    endpoint_window: torch.Tensor = field(
        default_factory=lambda: torch.zeros(0, dtype=torch.int64)
    )
    endpoint_min_blank: torch.Tensor = field(
        default_factory=lambda: torch.zeros(0, dtype=torch.int64)
    )
    endpoint_mask: torch.Tensor = field(
        default_factory=lambda: torch.zeros(0, dtype=torch.int64)
    )
    planned_rejection: torch.Tensor = field(
        default_factory=lambda: torch.zeros(0, dtype=torch.bool)
    )
    label_confidence: torch.Tensor = field(
        default_factory=lambda: torch.zeros(0, dtype=torch.bool)
    )
    multi_token: bool = False

    @property
    def is_fresh(self) -> torch.Tensor:
        """``(num_decodes + num_prefills,)`` CPU bool, True for a slot's first
        step in a new generation: ``~has_initial_states_p`` for the prefill
        rows; a decode row always continues."""
        fresh = torch.zeros(self.num_decodes + self.num_prefills, dtype=torch.bool)
        fresh[self.num_decodes :] = ~self.has_initial_states_p
        return fresh


#: Transaction-owned per-row status bits — the PORT-ADV-004 vocabulary
#: extension settled at the Phase-6c preflight (design §Phase-6c
#: transaction seams; PORT-DEC-007 as amended). The frontend owns bits
#: 1..256 (``frontend.ROW_STATUS_*``); these continue the same int32
#: mask for defects the OUTER transaction detects around the CHUNK
#: transition. Any set bit makes the row a safe masked no-op (no label,
#: no state scatter, its failure flag set in the output ring), never a
#: raise or device assertion on the trusted-identity path.
#:
#: The row's stream carries a failure mark from an earlier row
#: (Input-driven streams, Failure).
ROW_STATUS_STREAM_FAILED = 512
#: A unit row whose scheduled token is not the stream carrier: the carrier
#: check runs on the device, because core keeps no host copy of a later
#: input's token.
ROW_STATUS_ROLE_MISMATCH = 2048
ROW_STATUS_ENVELOPE = 4096
ROW_STATUS_BOOK_IDENTITY = 8192
ROW_STATUS_SESSION_PROTOCOL = 16384
#: The envelope's stamped prompt disagrees with the host admission
#: authority (PORT-LID-003 as amended): conditioning always uses the
#: admitted value, so a valid-but-different carrier prompt masks the
#: row instead of silently changing model output.
ROW_STATUS_PROMPT_MISMATCH = 32768
#: The gathered session book violates its own invariants
#: (0 <= head <= length <= capacity, boolean echo flag, label ranges);
#: values are sanitized to safe substitutes before any use that could
#: fault, and the row masks.
ROW_STATUS_BOOK_INVARIANT = 65536
#: The decode produced more labels than the row bound — rejected as a port
#: defect, never truncated.
ROW_STATUS_BURST_OVERFLOW = 131072
#: The decode result violates the tensor/result contract (negative or
#: over-width length, invalid active nonblank id, or status mismatch).
#: Its length is sanitized to zero before the adapter sees it.
ROW_STATUS_DECODE_INVARIANT = 262144
#: Planning failed the row (``RowPlan.planned_rejection``, TXG-COV-010): the
#: body rejects it by this bit alone, whatever its kind, freshness, file bit or
#: token (TXG-MASK-006).
ROW_STATUS_PLANNED_REJECTION = 524288
#: Every bit of the transaction's status vocabulary.
_ROW_STATUS_VOCABULARY = (ROW_STATUS_PLANNED_REJECTION << 1) - 1

#: The book slot that holds a stream's failure mark (Input-driven streams,
#: Failure): the failing row's status bits, 0 meaning none. The port keeps
#: the page layout and uses the retired pending-echo slot (REG-STATE-024); a
#: later layout change gives the mark its own component (registration design,
#: Future roadmap).
BOOK_FAILURE_MARK = 5


@dataclass(frozen=True)
class DecodeRequest:
    """One profile+geometry bucket's dispatch query (design §Phase-6c
    transaction seams).

    ``geometry``: the bucket's admitted geometry id.
    ``execution_batch_size``: the live size of this geometry bucket.
    Eager profiles execute it directly; a regional graph resolver maps
    it to the smallest captured tier not smaller than the live size.
    ``graph_covers_decode``: invocation-specific graph coverage; a
    covering graph structurally forces the capture-eligible arm.
    ``ready_decode_buckets``: decode buckets ready in this engine
    iteration — the multi-bucket compact-override input (the dispatch
    record's step-4 obligation: compact's occupancy-1.000 host lock is
    priced for single buckets only).
    ``execution_tier_limit``: the RowPlan's graph-tier authority for
    this invocation. The binding selects the smallest captured tier
    for the bucket and must not exceed this ceiling. Eager requests
    carry zero.
    ``memory_profile``: this bucket belongs to the disposable
    pre-capture activation-memory profile. The served resolver uses
    the same dense decoder eagerly without claiming graph coverage.
    """

    geometry: int
    execution_batch_size: int
    graph_covers_decode: bool
    ready_decode_buckets: int
    execution_tier_limit: int = 0
    memory_profile: bool = False


@dataclass(frozen=True)
class ResolvedDecode:
    """The resolver's typed answer: the selected arm name (telemetry),
    its bound callable, and the reason when a safety rule — graph
    coverage or the multi-bucket override — displaced the table's raw
    selection."""

    arm: str
    decode_fn: RnntDecodeFn
    override_reason: str | None = None


#: The immutable startup-constructed dispatch seam: the transaction
#: invokes it exactly once per CHUNK bucket. Construction validates
#: table identity (``DispatchTable.validate_runtime``) and compiles an
#: O(1) lookup; the hot path performs no parsing, sorting, logging, or
#: synchronization. A transaction without a resolver fails before any
#: resident-state read (PORT-DEC-008: no hardcoded default).
DecodeResolver = Callable[[DecodeRequest], ResolvedDecode]


def make_table_resolver(
    table: Any,
    *,
    lane: str,
    arms: Mapping[str, RnntDecodeFn],
    max_batch: int,
) -> DecodeResolver:
    """Compile a validated :class:`DispatchTable` into a resolver.

    Startup-only: for every geometry id (``manifests.CADENCES`` order)
    and every execution batch size ``1..max_batch``, the measured-tier
    entries are resolved ONCE — nearest measured tier, sync-free arm
    when the bracketing tiers disagree (the crossover-gap rule) —
    into a dense lookup, with one aggregate log line per geometry
    instead of per-lookup warnings. The returned resolver then:

    - structurally selects the capture-eligible arm whenever the
      invocation's regional graph covers decode;
    - forces the sync-free eager arm whenever more than one decode
      bucket is ready in the iteration (the multi-bucket override),
      recording ``override_reason`` for telemetry;
    - otherwise returns the compiled table arm.

    The caller has already run ``table.validate_runtime`` for its
    deployment profile; this factory trusts the table's content.

    Args:
        table: the validated ``decode_dispatch.DispatchTable``.
        lane: the execution/precision lane key (e.g. ``"fp32"``).
        arms: arm name -> decode callable bindings (``rnnt``'s two
            candidates; ``dense-graphed`` binds the dense callable).
        max_batch: the largest execution batch size to compile
            (resolved ``max_num_seqs``); larger requests clamp.

    Returns:
        The frozen resolver.

    Raises:
        KeyError: a geometry with no measured tiers, or an arm the
            ``arms`` mapping does not bind — startup failures, never
            hot-path ones.

    """
    from vllm_nemotron_asr_streaming.nemotron_asr.decode_dispatch import (
        SYNC_FREE_ARMS,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        CADENCES,
    )

    labels = list(CADENCES)
    for required in ("dense-graphed", "dense-eager"):
        if required not in arms:
            raise KeyError(f"no callable bound for arm {required!r}")
    compiled: list[tuple[str, ...]] = []
    for label in labels:
        tiers = sorted(t for (g, t, la) in table.entries if g == label and la == lane)
        if not tiers:
            raise KeyError(f"no measured tiers for {label!r}/{lane!r}")
        by_batch: list[str] = [""]
        fallbacks = 0
        for batch in range(1, max_batch + 1):
            if batch in tiers:
                by_batch.append(table.entries[(label, batch, lane)])
                continue
            fallbacks += 1
            lower = max((t for t in tiers if t < batch), default=None)
            upper = min((t for t in tiers if t > batch), default=None)
            if lower is None:
                assert upper is not None
                by_batch.append(table.entries[(label, upper, lane)])
            elif upper is None:
                by_batch.append(table.entries[(label, lower, lane)])
            else:
                low_arm = table.entries[(label, lower, lane)]
                high_arm = table.entries[(label, upper, lane)]
                if low_arm != high_arm:
                    by_batch.append(low_arm if low_arm in SYNC_FREE_ARMS else high_arm)
                else:
                    by_batch.append(
                        low_arm if (batch - lower) <= (upper - batch) else high_arm
                    )
        for arm in set(by_batch[1:]):
            if arm not in arms:
                raise KeyError(f"no callable bound for arm {arm!r}")
        logger.info(
            "decode dispatch %s/%s: compiled batches 1..%d (%d unmeasured resolved by "
            "nearest/crossover-gap)",
            label,
            lane,
            max_batch,
            fallbacks,
        )
        compiled.append(tuple(by_batch))
    compiled_t = tuple(compiled)
    sync_free_eager = "dense-eager"

    def resolve(request: DecodeRequest) -> ResolvedDecode:
        if request.graph_covers_decode:
            return ResolvedDecode(
                arm="dense-graphed",
                decode_fn=arms["dense-graphed"],
                override_reason="regional-graph-coverage",
            )
        batch = min(max(request.execution_batch_size, 1), max_batch)
        arm = compiled_t[request.geometry][batch]
        if request.ready_decode_buckets > 1 and arm not in SYNC_FREE_ARMS:
            return ResolvedDecode(
                arm=sync_free_eager,
                decode_fn=arms[sync_free_eager],
                override_reason="multi-bucket-serialization-guard",
            )
        return ResolvedDecode(arm=arm, decode_fn=arms[arm])

    return resolve


@dataclass(frozen=True)
class CapturePlan:
    """The exact bounded footprint of one call's prepared capture
    records: record count AND payload bytes (PORT-HOOK-001 — a sink
    reserves both before any resident-state commit)."""

    rows: int
    payload_bytes: int


@dataclass(frozen=True)
class CaptureRecord:
    """One candidate CHUNK row's named-capture record.

    Host identity: ``row`` (call row position), ``block_id``, the
    registry's ``admission_generation`` (the block-reuse/ABA guard),
    and the admitted ``geometry``. Device identity/tensors stay
    GPU-resident scalar views/rows of the prepared padded captures —
    publication is an in-memory handoff; any D2H or durable I/O is
    the consumer's concern outside the transaction.
    """

    row: int
    request_id: str
    block_id: int
    admission_generation: int
    geometry: int
    chunk_sequence: torch.Tensor
    prompt_index: torch.Tensor
    row_status: torch.Tensor
    frontend_mel: torch.Tensor
    mel_length: torch.Tensor
    encoder_raw: torch.Tensor
    encoder_conditioned: torch.Tensor
    encoder_length: torch.Tensor


@dataclass(frozen=True)
class CommitPlan:
    """Atomic status + optional capture reservation request.

    The complete ordered row bindings bind the eventual device status rows
    to request, block, generation, and controls. Task 5's production sink
    revalidates/pins their registry lease through ``stage``/``cancel``;
    carrying only request ids and generations would not prevent row swaps.
    ``capture`` is ``None`` when capture is disabled, so the measured path
    prepares no capture-only state. Candidate records are frozen into this
    PRE-COMMIT plan; ``stage`` therefore performs no container allocation.
    ``queue_counts`` is ``None`` or the device ``int32`` ``(rows,)`` view of
    each binding's remaining queue count after the step, in binding order
    (FILE-QC-001, TXG-QC-001); the sink validates it at ``reserve``.
    """

    bindings: tuple[PreparedRowBinding, ...]
    capture: CapturePlan | None
    records: tuple[CaptureRecord, ...] = ()
    progress: torch.Tensor | None = None
    queue_counts: torch.Tensor | None = None

    @property
    def request_ids(self) -> tuple[str, ...]:
        """Ordered request identities for bounded-sink indexing."""
        return tuple(binding.request_id for binding in self.bindings)

    @property
    def generations(self) -> tuple[int, ...]:
        """Ordered admission generations for ABA filtering."""
        return tuple(binding.admission_generation for binding in self.bindings)


class CommitReservation(Protocol):
    """One composite ticket spanning status and capture capacity.

    ``stage`` is the sole post-commit operation and is no-fail by
    construction: it stages the device status plus already-prepared
    candidate records into reserved storage. The sink exposes only
    status-clean records after the asynchronous status completes.
    ``cancel`` is idempotent and releases the whole reservation.
    """

    def stage(self, row_status: torch.Tensor) -> None: ...

    def cancel(self) -> None: ...


class CommitSink(Protocol):
    """Model/worker-owned bounded composite handoff (PORT-HOOK-001).

    Serving always provides this sink; GPU-free probes may omit it
    when capture is disabled. One pre-commit ``reserve`` admits both
    status and optional capture capacity atomically.
    """

    def reserve(self, plan: CommitPlan) -> CommitReservation: ...


# @spec PORT-ADV-001, PORT-ADV-004
def advance_session(
    core: NemotronASRCore,
    batch: ChunkBatch,
    state: SessionStateBatch,
    *,
    geometry: int,
    decode_fn: RnntDecodeFn,
    encoder_transition: EncoderTransition | None = None,
    capture: bool = False,
    row_status: torch.Tensor | None = None,
) -> AdvanceResult:
    """The ONE storage- and adapter-agnostic CHUNK transition.

    CHUNK-only: REPLAY and FLUSH rows never enter this function. It owns
    every stateful checkpoint step — the incremental bounded frontend
    (advancing ``state``'s raw/mel tails and counters from ``batch``'s
    raw samples and controls), encoder-cache advancement, language
    conditioning, predictor advancement, and RNN-T emission ordering —
    so no caller reimplements any of them (PORT-ADV-001). It reads and
    mutates ``state`` in place into the next state and returns the
    adapter-neutral :class:`AdvanceResult`.

    Length-aware (PORT-ADV-004): one call serves one profile+geometry
    bucket carrying mixed first / continuing / final / zero-frame rows,
    every row the same computation. Every shape is host-derived from the
    bucket geometry (padded frontend width ``C``, one chunk, the encoder
    input ``P + C`` mel frames, and the encoder width from the subsampling
    formula); decode receives only the
    geometry manifest's maximum-valid encoder prefix, while named
    captures retain the full padded encoder width. Validity is per-row
    length tensors. Every per-row failure — wrong chunk sequence, audio
    after finalization, an envelope geometry different from the
    bucket's, an oversized final residual, or a frontend design
    invariant — is a masked no-op reported as a bit in
    ``AdvanceResult.row_status``; the transaction consumes that
    tensor at its commit readback. The transition never raises on a
    device predicate and never uses a device assertion. The call
    issues no host/device synchronization outside ``decode_fn``.

    Args:
        core: the assembled pipeline (encoder / lid / predictor /
            joint / featurizer).
        batch: raw PCM plus validated controls, one row per CHUNK.
        state: gathered checkpoint state, read and mutated into the
            next state.
        geometry: the bucket's admitted geometry id — a host value,
            per the profile+geometry bucket contract (PORT-PERF-001).
        decode_fn: the RNN-T decode to run — REQUIRED and never
            defaulted here (PORT-DEC-008): ``decode_compact_active``
            (eager, synchronizes on compaction) and
            ``decode_dense_masked`` (fixed-trip, sync-free) stay
            unselected candidates until the measured dense-vs-compact
            profile; startup then builds a dispatch table keyed by
            geometry, padded batch tier, and execution/precision
            profile, and passes the selected callable per bucket.
        encoder_transition: optional startup-bound execution mechanism for
            the exact encoder+conditioning transition. ``None`` executes
            the eager reference directly (unit probes and compatibility).
        capture: the explicit capture policy (PORT-HOOK-001). OFF by
            default: performance runs return ``captures=None`` with no
            capture-only allocations and no extended lifetime for the
            raw/conditioned encoder tensors. ON stages the three named
            tensors at the bucket's fixed padded widths with exact
            logical lengths — including zero length for a finalized
            zero-frame CHUNK.
        row_status: optional ``(B,)`` int32 incoming status carrying
            transaction-owned protocol bits (``ROW_STATUS_ROLE_MISMATCH``,
            ``ROW_STATUS_ENVELOPE``, ``ROW_STATUS_BOOK_IDENTITY``) composed BEFORE
            the transition's own envelope-protocol predicates; a row
            arriving with any bit set is a masked no-op end to end.
            ``None`` means all rows arrive clean. Never mutated.

    Returns:
        The GPU-resident :class:`AdvanceResult` (padded token
        tensors, per-row status, prepared captures).

    Raises:
        ValueError: if ``geometry`` is not an admitted geometry id
            (a host configuration error, not a row condition).

    """
    from vllm_nemotron_asr_streaming.nemotron_asr.encoder_execution import (
        encoder_geometry_shape,
        execute_encoder_transition,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
        CTR_COMMITTED_MEL_FRAMES,
        CTR_ENCODED_MEL_FRAMES,
        CTR_EXPECTED_CHUNK_SEQUENCE,
        CTR_MEL_TAIL_LENGTH,
        ROW_STATUS_FINAL_OVERSIZE,
        ROW_STATUS_GEOMETRY,
        ROW_STATUS_SEQUENCE,
        advance_frontend,
        assemble_encoder_input,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        CADENCES,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
        DecodeState,
    )

    n_rows = batch.samples.shape[0]
    device = batch.samples.device
    lookaheads = [right for (_, right) in CADENCES.values()]
    if not 0 <= geometry < len(lookaheads):
        raise ValueError(f"unknown bucket geometry id {geometry}")
    lookahead = lookaheads[geometry]
    geometry_shape = encoder_geometry_shape(core, geometry)
    cadence = geometry_shape.cadence_frames
    # The bucket's padded frontend width is one chunk: a regular row commits
    # C frames and a final row floor(v / hop) < C.
    pad_frames = cadence
    prefix_frames = geometry_shape.mel_width - cadence

    counters = state.frontend_counters
    # Envelope-protocol status bits (PORT-ADV-004), all on device: the
    # envelope geometry must match the bucket, the sequence must match
    # the session's expected counter, and a final residual must be
    # strictly smaller than one cadence unit (an oversized final is an
    # ingress defect, never priced into the padded width). The
    # frontend composes in its own FINALIZED and invariant bits.
    hop = core.featurizer.hop_length
    if row_status is None:
        incoming = torch.zeros(n_rows, dtype=torch.int32, device=device)
    else:
        incoming = row_status.to(device=device, dtype=torch.int32).clone()
    incoming |= (batch.geometry_id.to(device) != geometry).to(
        torch.int32
    ) * ROW_STATUS_GEOMETRY
    incoming |= (
        batch.chunk_sequence.to(device) != counters[:, CTR_EXPECTED_CHUNK_SEQUENCE]
    ).to(torch.int32) * ROW_STATUS_SEQUENCE
    incoming |= (
        batch.final_tail.to(device) & (batch.valid_samples.to(device) >= cadence * hop)
    ).to(torch.int32) * ROW_STATUS_FINAL_OVERSIZE
    # Regular-chunk targets, vectorized: (seq + 1)·C (final rows ignore
    # targets inside the frontend).
    targets = (batch.chunk_sequence + 1) * cadence

    # Pre-consume snapshot: the encoder's prefix is the mel tail and its
    # valid length BEFORE this chunk's update.
    prefix = state.mel_tail.clone()
    prefix_length = counters[:, CTR_MEL_TAIL_LENGTH].clone()

    with phase("port.featurize"):
        new_frames, counts, row_status = advance_frontend(
            core.featurizer,
            batch.samples,
            batch.valid_samples,
            batch.final_tail,
            targets,
            raw_tail=state.raw_tail,
            mel_tail=state.mel_tail,
            counters=state.frontend_counters,
            cadence_frames=cadence,
            pad_frames=pad_frames,
            row_status=incoming,
        )
    row_ok = row_status == 0
    counters[:, CTR_EXPECTED_CHUNK_SEQUENCE] += row_ok.to(torch.int64)

    # Every row's encoder input on the bucket's fixed grid: the P-frame
    # prefix, then the chunk's frames; every row drops the configured
    # pre-encode outputs. One computation for every row, no phase branch.
    mel, mel_len = assemble_encoder_input(
        prefix,
        prefix_length,
        new_frames,
        counts,
        prefix_frames=prefix_frames,
        cadence_frames=cadence,
    )
    col = torch.arange(geometry_shape.mel_width, device=device).view(1, 1, -1)

    # Per-row pre-encode drop and logical encoder lengths; the padded
    # encoder width is the host formula on the fixed mel width. A final
    # row keeps every output it yields (at most L + 1).
    drop = torch.full_like(counts, PRE_ENCODE_DROP)
    enc_lengths = torch.where(
        counts > 0,
        torch.clamp(
            core.encoder.pre_encode.output_lengths(mel_len) - drop,
            min=0,
        ),
        torch.zeros_like(counts),
    )
    out_width = geometry_shape.out_width

    caches = _GatheredCaches(state)
    transition_inputs = prepare_encoder_transition_inputs(
        mel,
        caches,
        drop,
        enc_lengths,
        out_width,
        batch.prompt_index,
        mel_len,
    )
    with torch.no_grad():
        with phase("port.encode"):
            if encoder_transition is None:
                enc, conditioned = execute_encoder_transition(
                    core,
                    *transition_inputs,
                )
            else:
                enc, conditioned = encoder_transition(*transition_inputs)
        with phase("port.decode"):
            decode_in = DecodeState(
                h=state.h.transpose(0, 1).contiguous(),
                c=state.c.transpose(0, 1).contiguous(),
                last_label=state.last_label.clone(),
            )
            # Extension callables receive writable tensors. Preserve an
            # independent oracle before handing them over so an in-place decoder
            # cannot rewrite the baseline used for no-emission/state checks.
            decode_baseline = DecodeState(
                h=decode_in.h.clone(),
                c=decode_in.c.clone(),
                last_label=decode_in.last_label.clone(),
            )
            # The padded encoder grid includes PRE_ENCODE_DROP trailing
            # outputs produced from its pre-encode prefix. They are
            # zeroed above and excluded by enc_lengths, but are not part of
            # the geometry's valid decode domain or dense graph key. Keep the
            # full tensor for named captures and pass a zero-copy prefix view
            # to both eager and graphed decoders.
            max_valid_frames = lookahead + 1
            if out_width != max_valid_frames + PRE_ENCODE_DROP:
                raise ValueError(
                    "padded encoder width disagrees with the geometry-valid decode "
                    "prefix"
                )
            decode_frames = conditioned[:, :max_valid_frames]
            decoded = decode_fn(
                decode_frames,
                enc_lengths,
                core.predictor,
                core.joint,
                decode_in,
            )
        from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
            FrameAlignedDecode,
        )

        if isinstance(decoded, FrameAlignedDecode):
            token_ids = decoded.token_ids
            token_lengths = decoded.token_lengths
            decode_out = decoded.state
            frame_emission_counts = decoded.frame_emission_counts
            frame_final_labels = decoded.frame_final_labels
            token_values = (
                None
                if decoded.token_confidence is None or decoded.token_frames is None
                else torch.stack(
                    (decoded.token_confidence, decoded.token_frames.float()), dim=-1
                )
            )
        else:
            token_ids, token_lengths, decode_out = decoded
            frame_emission_counts = None
            frame_final_labels = None
            token_values = None
    if (
        token_ids.device != device
        or token_ids.dtype != torch.int32
        or token_ids.dim() != 2
        or token_ids.shape[0] != n_rows
        or not token_ids.is_contiguous()
        or token_lengths.device != device
        or token_lengths.dtype != torch.int32
        or tuple(token_lengths.shape) != (n_rows,)
        or not token_lengths.is_contiguous()
    ):
        raise ValueError("decode_fn returned malformed token tensors")
    decode_type = type(decode_out)
    if (
        decode_type.__module__ != DecodeState.__module__
        or decode_type.__qualname__ != DecodeState.__qualname__
    ):
        raise ValueError("decode_fn must return DecodeState")
    for name, actual, expected, layout_valid in (
        (
            "h",
            decode_out.h,
            decode_baseline.h,
            _has_packed_decode_state_interior(decode_out.h),
        ),
        (
            "c",
            decode_out.c,
            decode_baseline.c,
            _has_packed_decode_state_interior(decode_out.c),
        ),
        (
            "last_label",
            decode_out.last_label,
            decode_baseline.last_label,
            decode_out.last_label.is_contiguous(),
        ),
    ):
        if (
            tuple(actual.shape) != tuple(expected.shape)
            or actual.dtype != expected.dtype
            or actual.device != expected.device
            or not layout_valid
        ):
            raise ValueError(
                f"decode_fn next-state {name} changed shape/dtype/device/layout"
            )
    lengths = token_lengths.long()
    token_width = int(token_ids.shape[1])
    length_valid = (lengths >= 0) & (lengths <= token_width)
    has_emission = length_valid & (lengths > 0)
    if token_width:
        last_emitted = (
            token_ids.gather(
                1,
                (lengths - 1).clamp(min=0, max=token_width - 1).unsqueeze(1),
            )
            .squeeze(1)
            .long()
        )
    else:
        last_emitted = torch.zeros_like(decode_out.last_label)
    zero_state_changed = (
        (decode_out.h != decode_baseline.h).any(dim=(0, 2))
        | (decode_out.c != decode_baseline.c).any(dim=(0, 2))
        | (decode_out.last_label != decode_baseline.last_label)
    )
    decode_bad = (
        (~torch.isfinite(decode_out.h)).any(dim=(0, 2))
        | (~torch.isfinite(decode_out.c)).any(dim=(0, 2))
        | (decode_out.last_label < 0)
        | (decode_out.last_label > int(core.blank_id))
        | (~length_valid)
        | (has_emission & (decode_out.last_label != last_emitted))
        | ((lengths == 0) & zero_state_changed)
    )
    row_status = row_status | (decode_bad.to(torch.int32) * ROW_STATUS_DECODE_INVARIANT)
    decode_clean = (row_status == 0).view(-1, 1, 1)
    state.h.copy_(torch.where(decode_clean, decode_out.h.transpose(0, 1), state.h))
    state.c.copy_(torch.where(decode_clean, decode_out.c.transpose(0, 1), state.c))
    state.last_label.copy_(
        torch.where(
            row_status == 0,
            decode_out.last_label,
            state.last_label,
        )
    )
    counters[:, CTR_ENCODED_MEL_FRAMES] = torch.where(
        row_ok,
        counters[:, CTR_COMMITTED_MEL_FRAMES],
        counters[:, CTR_ENCODED_MEL_FRAMES],
    )

    if not capture:
        return AdvanceResult(
            token_ids=token_ids,
            token_lengths=token_lengths,
            row_status=row_status,
            frame_emission_counts=frame_emission_counts,
            frame_final_labels=frame_final_labels,
            frame_valid_lengths=enc_lengths,
            token_values=token_values,
        )
    # Capture lengths come from logical lengths (PORT-HOOK-001): a
    # zero-commit row stages all three tensors at zero length — its
    # mel capture is fully zero even where the encoder input carried
    # the pre-encode prefix.
    cap_mel_len = torch.where(counts > 0, mel_len, torch.zeros_like(mel_len))
    return AdvanceResult(
        token_ids=token_ids,
        token_lengths=token_lengths,
        row_status=row_status,
        captures=PreparedCaptures(
            frontend_mel=torch.where(
                col < cap_mel_len.view(-1, 1, 1),
                mel,
                mel.new_zeros(()),
            ),
            mel_lengths=cap_mel_len,
            encoder_raw=enc,
            encoder_conditioned=conditioned,
            encoder_lengths=enc_lengths,
        ),
        frame_emission_counts=frame_emission_counts,
        frame_final_labels=frame_final_labels,
        frame_valid_lengths=enc_lengths,
        token_values=token_values,
    )


# ``PRE_ENCODE_DROP`` (the configured pre-encode outputs dropped from every
# chunk's encoder output, the first chunk included) is defined in ``encoder``,
# whose projected-window count clamp needs it, and re-exported here.
from vllm_nemotron_asr_streaming.nemotron_asr.encoder import (  # noqa: E402
    PRE_ENCODE_DROP,
)


class _StackedRows:
    """Per-layer gathered views behind stacked-tensor indexing:
    ``stream_step`` reads ``caches.channel.shape[2]`` and does
    ``caches.channel[idx]`` reads / slice-assign writes; reads return
    the (B, ...) view, writes copy through to the gathered tensors."""

    def __init__(self, views: list[torch.Tensor]) -> None:
        self._views = views

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self._views[idx]

    def __setitem__(self, idx: int, value: torch.Tensor) -> None:
        self._views[idx].copy_(value)

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self._views), *self._views[0].shape)

    @property
    def tensors(self) -> tuple[torch.Tensor, ...]:
        """Expose the complete storage for graph-owned adapter cloning."""
        return tuple(self._views)


class _GatheredCaches:
    """``StreamingCaches``' surface over a gathered
    :class:`SessionStateBatch` (channel/time/valid/left_context) —
    ``stream_step`` advances the gathered views directly, so the
    golden-proven advance IS the scratch write.

    Under the projected window (``experimental_encoder_window_state``
    ``"projections"``) ``channel`` is ``None`` and the adapter carries the
    staged ``key``/``value`` planes, the ``new_key``/``new_value`` scratch
    and the ``count`` vector ``stream_step`` writes; every one of those is
    ``None`` otherwise."""

    def __init__(self, state: SessionStateBatch) -> None:
        projected = state.key is not None
        self.channel = None if projected else _StackedRows(state.channel)
        self.time = _StackedRows(state.time)
        self._window_valid = state.window_valid
        self.left_context = state.window_plane().shape[1]
        self.key = self.value = self.new_key = self.new_value = None
        self.count: torch.Tensor | None = None
        if projected:
            assert state.value is not None
            self.key = _StackedRows(state.key)
            self.value = _StackedRows(state.value)
            if state.new_key is not None:
                # The ring layout; under the shift layout the planes are
                # advanced in place and there is no scratch or count.
                assert state.new_value is not None and state.count is not None
                self.new_key = _StackedRows(state.new_key)
                self.new_value = _StackedRows(state.new_value)
                self.count = state.count

    @classmethod
    def _from_tensors(
        cls,
        *,
        channel: tuple[torch.Tensor, ...],
        time: tuple[torch.Tensor, ...],
        valid: tuple[torch.Tensor, ...],
        left_context: int,
        key: tuple[torch.Tensor, ...] = (),
        value: tuple[torch.Tensor, ...] = (),
        new_key: tuple[torch.Tensor, ...] = (),
        new_value: tuple[torch.Tensor, ...] = (),
        count: tuple[torch.Tensor, ...] = (),
    ) -> _GatheredCaches:
        adapter = cls.__new__(cls)
        projected = bool(key)
        adapter.channel = None if projected else _StackedRows(list(channel))
        adapter.time = _StackedRows(list(time))
        adapter._window_valid = list(valid)
        adapter.left_context = int(left_context)
        adapter.key = _StackedRows(list(key)) if projected else None
        adapter.value = _StackedRows(list(value)) if projected else None
        adapter.new_key = _StackedRows(list(new_key)) if new_key else None
        adapter.new_value = _StackedRows(list(new_value)) if new_key else None
        adapter.count = count[0] if count else None
        return adapter

    @classmethod
    def _from_storage(cls, storage: Any, left_context: int) -> _GatheredCaches:
        return cls._from_tensors(
            channel=storage.channel,
            time=storage.time,
            valid=storage.valid,
            left_context=left_context,
            key=storage.key,
            value=storage.value,
            new_key=storage.new_key,
            new_value=storage.new_value,
            count=storage.count,
        )

    @property
    def valid(self) -> torch.Tensor:
        return self._window_valid[0].reshape(-1).to(torch.long)

    @valid.setter
    def valid(self, value: torch.Tensor) -> None:
        for slot in self._window_valid:
            slot.copy_(value.reshape(slot.shape).to(slot.dtype))

    def graph_storage(self) -> Any:
        """Return all cache tensors, including every valid-length slot."""
        from vllm_nemotron_asr_streaming.nemotron_asr.encoder_execution import (
            EncoderCacheStorage,
        )

        if self.key is None:
            assert self.channel is not None
            return EncoderCacheStorage(
                channel=self.channel.tensors,
                time=self.time.tensors,
                valid=tuple(self._window_valid),
            )
        assert self.value is not None
        if self.new_key is None:
            # The shift layout: the planes the encoder advances in place.
            return EncoderCacheStorage(
                channel=(),
                time=self.time.tensors,
                valid=tuple(self._window_valid),
                key=self.key.tensors,
                value=self.value.tensors,
            )
        assert self.count is not None and self.new_value is not None
        return EncoderCacheStorage(
            channel=(),
            time=self.time.tensors,
            valid=tuple(self._window_valid),
            key=self.key.tensors,
            value=self.value.tensors,
            new_key=self.new_key.tensors,
            new_value=self.new_value.tensors,
            count=(self.count,),
        )

    def empty_like(self) -> _GatheredCaches:
        """Clone this adapter's exact Python layout over fresh storage."""
        storage = self.graph_storage()
        return type(self)._from_storage(
            type(storage)(
                *(
                    tuple(torch.empty_like(tensor) for tensor in family)
                    for family in storage
                )
            ),
            self.left_context,
        )

    def narrow_rows(self, rows: int) -> _GatheredCaches:
        """Clone this adapter's layout over a leading-row view of its storage."""
        storage = self.graph_storage()
        return type(self)._from_storage(
            type(storage)(
                *(tuple(tensor.narrow(0, 0, rows) for tensor in family) for family in storage)
            ),
            self.left_context,
        )


# @spec TXG-MASK-001
def _window_ring_index(
    head: torch.Tensor, valid: torch.Tensor, capacity: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The projected window's logical order over its ring.

    ``head`` and ``valid`` are each row's pre-step ring head and valid
    count (any integer dtype, ``B`` entries). Returns ``slot`` ``(B, C)``
    int64, the ring slot that logical column ``j`` (0 = oldest) reads,
    ``(head - C + j) mod C``, and ``live`` ``(B, C)`` bool, whether column
    ``j`` holds one of the row's ``valid`` newest frames (``j >= C -
    valid``). Fixed shapes, device arithmetic only; the ``mod`` keeps every
    slot in range whatever a page holds."""
    column = torch.arange(capacity, device=head.device)
    slot = (head.reshape(-1, 1).to(torch.int64) - capacity + column).remainder(
        capacity
    )
    live = column >= capacity - valid.reshape(-1, 1).to(torch.int64)
    return slot, live


def _gather_window_plane(
    pool: torch.Tensor,
    pages: torch.Tensor,
    slot: torch.Tensor,
    live: torch.Tensor,
) -> torch.Tensor:
    """One projected-window plane ``(B, C, d)`` in logical order: row ``b``,
    column ``j`` reads ``pool[pages[b], slot[b, j]]`` when ``live[b, j]``,
    and is zero otherwise, so a dead column is zero whatever stale slot a
    reused page holds."""
    rows = pool[pages.reshape(-1, 1), slot]
    return rows.masked_fill_(~live.unsqueeze(-1), 0)


def window_frame_counts() -> tuple[int, ...]:
    """Every admitted geometry's F, the most valid frames one step appends
    (``right_context + 1``): the slot scatter's scratch frame counts."""
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import CADENCES

    return tuple(sorted({right + 1 for _, right in CADENCES.values()}))


#: Whether a transaction-graph flat capture is in progress in this context:
#: a cell's warm-ups and its outer capture (TXG-CAP-001). Every nested encoder
#: and decoder launch site of a cell reads it and runs eagerly while it is
#: set, and host-to-device staging raises (TXG-CAP-002).
_FLAT_CAPTURE: ContextVar[bool] = ContextVar("nemotron_flat_capture", default=False)


def flat_capture_active() -> bool:
    """Whether a transaction-graph flat capture is in progress."""
    return _FLAT_CAPTURE.get()


# @spec TXG-CAP-001
@contextmanager
def flat_capture() -> Iterator[None]:
    """The scope of a cell's warm-ups and outer capture: nested segment
    bindings run eagerly inside it, and no host-to-device staging copy may
    be issued."""
    token = _FLAT_CAPTURE.set(True)
    try:
        yield
    finally:
        _FLAT_CAPTURE.reset(token)


# @spec TXG-CAP-002
def _refuse_staging_in_capture(device: torch.device) -> None:
    """Raise when a host-to-device staging copy is issued inside a graph
    capture: the captured copy would replay a frozen pinned source."""
    if _FLAT_CAPTURE.get() or (
        device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    ):
        raise RuntimeError(
            "host-to-device staging inside a CUDA graph capture: a captured "
            "copy would replay a frozen pinned source. A captured body reads "
            "its host inputs only as device tensors given to it"
        )


def _h2d(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Host-authority tensor to the compute device without a hot-path
    synchronization: pinned staging + non-blocking copy on CUDA (a
    fresh ``pin_memory()`` allocation every call — the un-pooled
    fallback :class:`HostStaging` exists to avoid), plain move
    elsewhere."""
    _refuse_staging_in_capture(device)
    if device.type == "cuda":
        return t.pin_memory().to(device, non_blocking=True)
    return t.to(device)


@dataclass
class _StagingBuffers:
    """One step's pinned staging buffers: every purpose of
    :class:`HostStaging` once, sized ``capacity`` rows."""

    arena: torch.Tensor
    book_init: torch.Tensor
    is_chunk: torch.Tensor
    label_confidence: torch.Tensor
    is_fresh: torch.Tensor
    planned_rejection: torch.Tensor
    bucket_arena: torch.Tensor
    #: The event recorded on the issuing stream behind this set's copies;
    #: ``None`` when no copy is outstanding (or on a host without one).
    copied: Any = None


# @spec REG-STAGE-002
@dataclass
class HostStaging:
    """Model-owned reusable pinned H2D staging (PORT-PERF-001).

    Preallocated once per worker at ``capacity`` rows: each named
    purpose below copies host data into its OWN dedicated slice of a
    persistent pinned buffer and issues one non-blocking H2D from
    that same storage every call, eliminating the per-call
    ``pin_memory()`` allocation :func:`_h2d` otherwise performs.
    ``None`` (the default everywhere staging is threaded through)
    keeps the un-pooled ``_h2d`` path for probes/CPU.

    Every named purpose is staged AT MOST ONCE per
    :func:`advance_model_rows` call: the composed decode-then-prefill
    indices, every row's initial book row (``fresh_init_book``), the
    ``is_chunk``, ``is_fresh``, ``planned_rejection`` and ``label_confidence``
    vectors, geometry, admitted prompt, prior prompt, per-row cadence
    frames, the endpoint policy vectors, and the merged CHUNK row
    positions (``chunk_all``). Every vector has one entry per row, so
    the staged shapes never depend on how many rows are fresh
    (TXG-TXN-004).
    Distinct purposes are distinct storage — two purposes must never
    share a slot within one call, since a slot's non-blocking H2D
    copy can still be in flight (unsynchronized on the host) when the
    next ``stage()`` overwrites its pinned memory. The per-bucket
    CHUNK row-position vector is staged once per RESOLVED BUCKET (a
    call can resolve several buckets), so it cannot share the
    once-per-call arena; instead :meth:`stage_bucket` gives it one
    dedicated buffer PER GEOMETRY (each geometry resolves at most once
    per call), which is both allocation-free and free of the
    overwrite race a single shared bucket slot would carry.

    Steps in flight (REG-STAGE-002): with core's asynchronous scheduling a
    step's host planning runs while earlier steps' copies may still be
    outstanding, so the same race spans steps. The staging is a ring of
    ``depth`` buffer sets (``B + 1`` for ``B = max_concurrent_batches``);
    :meth:`begin_step` moves to the next set, and :meth:`end_step` records
    an event on the issuing stream behind the step's copies. A set is
    reused only after its event completed: :meth:`begin_step` waits on the
    host only when the set it moves to still has a copy outstanding, which
    happens only when all ``depth`` sets are pending (one stream completes
    its copies in order). On a host without a CUDA device the copies are
    synchronous and no event is recorded.
    """

    capacity: int
    depth: int = 1
    #: Builds the event that :meth:`end_step` records; ``None`` records
    #: ``torch.cuda.Event`` on a CUDA device and nothing elsewhere. Tests
    #: substitute an event whose completion they control.
    event_factory: Callable[[], Any] | None = None

    #: The single-occurrence-per-call int64 purposes, in arena row
    #: order. ``is_chunk`` (bool) and ``fresh_init_book`` ((n, 7))
    #: live in their own dedicated buffers below, not this arena.
    _INT64_SLOTS: ClassVar[tuple[str, ...]] = (
        "composed_indices",
        "chunk_all",
        "geometry",
        "admitted_prompt",
        "prior_prompt",
        "cadence_frames",
        "endpoint_window",
        "endpoint_min_blank",
        "endpoint_mask",
        # The model's forward stages these two, before the transaction, in a
        # staging ring of its own (``NemotronASRModel._page_staging``): the
        # fresh rows' slots for the fresh-page initialization (REG-STATE-010)
        # and each row's last token position on a multi-token step.
        "fresh_slots",
        "row_ends",
    )

    _sets: list[_StagingBuffers] = field(init=False, repr=False)
    _current: int = field(init=False, repr=False, default=0)
    #: How many times :meth:`begin_step` waited for an outstanding copy.
    waits: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("HostStaging capacity must be positive")
        if self.depth <= 0:
            raise ValueError("HostStaging depth must be positive")
        self._sets = [self._allocate() for _ in range(self.depth)]
        self._current = self.depth - 1

    def _allocate(self) -> _StagingBuffers:
        from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
            CADENCES,
        )

        pin = torch.cuda.is_available()

        def empty(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.empty(shape, dtype=dtype, pin_memory=pin)

        return _StagingBuffers(
            arena=empty((len(self._INT64_SLOTS), self.capacity), torch.int64),
            book_init=empty((self.capacity, 7), torch.int64),
            is_chunk=empty((self.capacity,), torch.bool),
            # The confidence opt-in vector: its own buffer, never
            # ``is_chunk``'s, whose transfer may still be outstanding.
            label_confidence=empty((self.capacity,), torch.bool),
            # The freshness and planned-rejection masks: their own buffers too.
            is_fresh=empty((self.capacity,), torch.bool),
            planned_rejection=empty((self.capacity,), torch.bool),
            # One dedicated bucket-position buffer PER GEOMETRY: each
            # geometry resolves at most once per call, so a per-geometry
            # buffer's in-flight non-blocking copy is never overwritten
            # within a call — which is exactly what a single shared slot
            # could not guarantee, and why the per-bucket vector used to
            # fall back to the un-pooled (pin_memory-per-call) _h2d path.
            bucket_arena=empty((len(CADENCES), self.capacity), torch.int64),
        )

    @property
    def _buffers(self) -> _StagingBuffers:
        return self._sets[self._current]

    def begin_step(self) -> None:
        """Move to the next buffer set, waiting on the host for its last
        copy when that copy is still outstanding."""
        self._current = (self._current + 1) % self.depth
        buffers = self._sets[self._current]
        event = buffers.copied
        if event is not None:
            if not event.query():
                self.waits += 1
                event.synchronize()
            buffers.copied = None

    def end_step(self, device: torch.device) -> None:
        """Record the event behind the current set's copies on the issuing
        stream (a CUDA device, or the test's ``event_factory``)."""
        if self.event_factory is not None:
            event = self.event_factory()
        elif device.type == "cuda":
            event = torch.cuda.Event()
        else:
            return
        event.record()
        self._buffers.copied = event

    def stage(
        self,
        slot_name: str,
        cpu_tensor: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Copy ``cpu_tensor`` into ``slot_name``'s leading rows and
        return its non-blocking device copy.

        Raises:
            ValueError: ``cpu_tensor`` has more rows than
                ``capacity``, or ``slot_name`` names no known slot.

        """
        _refuse_staging_in_capture(device)
        n = int(cpu_tensor.shape[0])
        if n > self.capacity:
            raise ValueError(
                f"staged vector of {n} rows exceeds HostStaging capacity "
                f"{self.capacity}"
            )
        buffers = self._buffers
        if slot_name == "fresh_init_book":
            buf = buffers.book_init[:n]
        elif slot_name == "is_chunk":
            buf = buffers.is_chunk[:n]
        elif slot_name == "label_confidence":
            buf = buffers.label_confidence[:n]
        elif slot_name == "is_fresh":
            buf = buffers.is_fresh[:n]
        elif slot_name == "planned_rejection":
            buf = buffers.planned_rejection[:n]
        else:
            try:
                row = self._INT64_SLOTS.index(slot_name)
            except ValueError:
                raise ValueError(f"unknown HostStaging slot {slot_name!r}") from None
            buf = buffers.arena[row, :n]
        buf.copy_(cpu_tensor)
        return buf.to(device, non_blocking=True)

    def stage_bucket(
        self,
        geometry: int,
        cpu_tensor: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        """Copy one resolved bucket's row-position vector into
        ``geometry``'s OWN pinned buffer and return its non-blocking
        device copy. Safe to call once per resolved bucket within a
        call: distinct geometries use distinct buffers, so no bucket's
        in-flight copy is ever overwritten by a later bucket in the
        same call.

        Raises:
            ValueError: ``cpu_tensor`` has more rows than ``capacity``,
                or ``geometry`` is outside the per-geometry arena.

        """
        _refuse_staging_in_capture(device)
        n = int(cpu_tensor.shape[0])
        if n > self.capacity:
            raise ValueError(
                f"staged bucket of {n} rows exceeds HostStaging capacity "
                f"{self.capacity}"
            )
        bucket_arena = self._buffers.bucket_arena
        if not 0 <= geometry < bucket_arena.shape[0]:
            raise ValueError(f"bucket geometry {geometry} outside the staging arena")
        buf = bucket_arena[geometry, :n]
        buf.copy_(cpu_tensor)
        return buf.to(device, non_blocking=True)


# @spec REG-STATE-022, TXG-CAP-017
def _structural_preflight(
    plan: RowPlan, n_ids: int, n_embeds: int, *, capture_only: bool = False
) -> torch.Tensor:
    """PORT-STATE-007: whole-call structural validation, HOST-side
    over the plan's CPU authority tensors, before any page read.

    ``capture_only`` is the mode a capture call's cell programs pass
    (TXG-CAP-017): every row must name the null block ID and the live set
    must be empty, and exactly three row checks are waived (a real row naming
    the null block ID, a block ID two rows name, a block ID outside the live
    set). Every other check holds in the mode.

    Returns:
        The composed decode-then-prefill CPU index tensor.

    Raises:
        ValueError: naming the first structural defect.

    """
    if plan.num_decodes < 0 or plan.num_prefills < 0:
        raise ValueError("plan row counts must be nonnegative")
    if plan.num_pool_blocks <= 0:
        raise ValueError("plan.num_pool_blocks must be positive")
    if not 0 <= plan.null_block_id < plan.num_pool_blocks:
        raise ValueError("plan.null_block_id outside the resident pool")
    n_real = plan.num_decodes + plan.num_prefills
    if n_ids != n_real or n_embeds != n_real:
        raise ValueError(
            f"row count mismatch: plan has {n_real} real rows, input_ids {n_ids}, "
            f"inputs_embeds {n_embeds}"
        )
    d = plan.state_indices_d
    if d.device.type != "cpu" or d.dtype != torch.int64:
        raise ValueError("state_indices_d must be CPU int64 authority")
    if d.dim() != 2:
        raise ValueError(f"state_indices_d must be (rows, K); got dim {d.dim()}")
    if d.shape[1] != 1:
        raise ValueError(
            f"{d.shape[1]} decode index columns: extra speculative "
            "columns are a configuration error, never values to "
            "flatten (PORT-STATE-007)"
        )
    if d.shape[0] < plan.num_decodes:
        raise ValueError(
            f"state_indices_d has {d.shape[0]} rows for {plan.num_decodes} real decodes"
        )
    real_d = d[: plan.num_decodes, 0]
    pad_d = d[plan.num_decodes :, 0]
    if pad_d.numel() and bool((pad_d != plan.null_block_id).any()):
        raise ValueError(
            f"graph-padding rows must carry the null block id {plan.null_block_id} "
            "(real/padding mismatch)"
        )
    p = plan.state_indices_p
    if p.device.type != "cpu" or p.dtype != torch.int64:
        raise ValueError("state_indices_p must be CPU int64 authority")
    if p.dim() != 1 or p.shape[0] != plan.num_prefills:
        raise ValueError(
            f"state_indices_p shape {tuple(p.shape)} for {plan.num_prefills} prefills"
        )
    if (
        plan.has_initial_states_p.device.type != "cpu"
        or plan.has_initial_states_p.dtype != torch.bool
        or plan.has_initial_states_p.dim() != 1
        or plan.has_initial_states_p.shape[0] != plan.num_prefills
    ):
        raise ValueError("has_initial_states_p shape mismatch")
    per_row = (
        ("geometry_id", plan.geometry_id, torch.int64),
        ("prompt_index", plan.prompt_index, torch.int64),
        ("is_chunk", plan.is_chunk, torch.bool),
        ("admission_generation", plan.admission_generation, torch.int64),
        ("ready_deadline_ns", plan.ready_deadline_ns, torch.int64),
    )
    for name, tensor, dtype in per_row:
        if (
            tensor.device.type != "cpu"
            or tensor.dtype != dtype
            or tensor.dim() != 1
            or tensor.shape[0] != n_real
        ):
            raise ValueError(f"plan.{name} must be CPU {dtype} shaped ({n_real},)")
    for name, tensor in (
        ("endpoint_window", plan.endpoint_window),
        ("endpoint_min_blank", plan.endpoint_min_blank),
        ("endpoint_mask", plan.endpoint_mask),
    ):
        if tensor.numel() and (
            tensor.device.type != "cpu"
            or tensor.dtype != torch.int64
            or tensor.dim() != 1
            or tensor.shape[0] != n_real
        ):
            raise ValueError(
                f"plan.{name} must be empty or CPU int64 shaped ({n_real},)"
            )
    if plan.label_confidence.numel() and (
        plan.label_confidence.device.type != "cpu"
        or plan.label_confidence.dtype != torch.bool
        or plan.label_confidence.dim() != 1
        or plan.label_confidence.shape[0] != n_real
    ):
        raise ValueError(
            f"plan.label_confidence must be empty or CPU bool shaped ({n_real},)"
        )
    if plan.planned_rejection.numel() and (
        plan.planned_rejection.device.type != "cpu"
        or plan.planned_rejection.dtype != torch.bool
        or plan.planned_rejection.dim() != 1
        or plan.planned_rejection.shape[0] != n_real
    ):
        raise ValueError(
            f"plan.planned_rejection must be empty or CPU bool shaped ({n_real},)"
        )
    live = plan.live_block_ids
    if live.device.type != "cpu" or live.dtype != torch.int64 or live.dim() != 1:
        raise ValueError("plan.live_block_ids must be rank-one CPU int64")
    if len(plan.request_ids) != n_real:
        raise ValueError(
            f"plan.request_ids has {len(plan.request_ids)} entries, expected {n_real}"
        )
    # REG-STATE-022: a request ID is any string core accepts, the empty
    # string included; core holds one request per ID, so a step's IDs are
    # distinct.
    if any(not isinstance(req_id, str) for req_id in plan.request_ids):
        raise ValueError("plan.request_ids must be strings")
    if len(set(plan.request_ids)) != len(plan.request_ids):
        raise ValueError("plan.request_ids must be unique within the call")
    if len(plan.bindings) != n_real:
        raise ValueError(
            f"plan.bindings has {len(plan.bindings)} entries, expected {n_real}"
        )
    if bool((plan.admission_generation < 0).any()):
        raise ValueError("plan.admission_generation must be nonnegative")
    chunk_deadlines = plan.ready_deadline_ns[plan.is_chunk]
    if chunk_deadlines.numel() and bool((chunk_deadlines <= 0).any()):
        raise ValueError("selected CHUNK deadlines must be positive")
    if bool((plan.ready_deadline_ns[~plan.is_chunk] != 0).any()):
        raise ValueError("non-CHUNK rows must carry deadline zero")
    if plan.execution_tier < 0:
        raise ValueError("plan.execution_tier must be >= 0")
    idx = torch.cat([real_d, p])
    if capture_only:
        # Capture rows hold no page: each names the null page, and no block
        # is live, so the mode can never name a page a request holds.
        if live.numel():
            raise ValueError("a capture-only plan must have an empty live block set")
        if idx.numel() and bool((idx != plan.null_block_id).any()):
            raise ValueError(
                "a capture-only plan's rows must all name the null block id "
                f"{plan.null_block_id}"
            )
    if idx.numel():
        if not capture_only and bool((idx == plan.null_block_id).any()):
            raise ValueError("null block id claimed by a real row")
        if bool((idx < 0).any()) or bool((idx >= plan.num_pool_blocks).any()):
            raise ValueError(f"state index out of range [0, {plan.num_pool_blocks})")
        if not capture_only and int(torch.unique(idx).numel()) != int(idx.numel()):
            raise ValueError(
                "duplicate state index across the decode/prefill composition"
            )
        if not capture_only and bool((~torch.isin(idx, plan.live_block_ids)).any()):
            raise ValueError(
                "state index outside the live (registry-allocated) block set"
            )
    for row, binding in enumerate(plan.bindings):
        if not isinstance(binding, PreparedRowBinding):
            raise ValueError("plan.bindings must contain PreparedRowBinding")
        if type(binding.request_id) is not str:
            raise ValueError("binding request_id must be a string")
        integer_fields = (
            binding.block_id,
            binding.admission_generation,
            binding.geometry_id,
            binding.prompt_index,
            binding.prior_prompt_index,
            binding.ready_deadline_ns,
        )
        if any(type(value) is not int for value in integer_fields):
            raise ValueError("binding numeric controls must be exact ints")
        if type(binding.is_chunk) is not bool:
            raise ValueError("binding is_chunk must be bool")
        if type(binding.allow_prompt_transition) is not bool:
            raise ValueError("binding allow_prompt_transition must be bool")
        expected = PreparedRowBinding(
            request_id=plan.request_ids[row],
            block_id=int(idx[row]),
            admission_generation=int(plan.admission_generation[row]),
            geometry_id=int(plan.geometry_id[row]),
            prompt_index=int(plan.prompt_index[row]),
            prior_prompt_index=binding.prior_prompt_index,
            allow_prompt_transition=binding.allow_prompt_transition,
            is_chunk=bool(plan.is_chunk[row]),
            ready_deadline_ns=int(plan.ready_deadline_ns[row]),
        )
        if binding != expected:
            raise ValueError(
                f"row {row} does not reproduce its atomically prepared "
                "request/block/control binding"
            )
        prompt_changed = binding.prior_prompt_index != binding.prompt_index
        if binding.allow_prompt_transition != prompt_changed:
            raise ValueError(
                "prompt transition authorization must exactly match a prior-to-current "
                "prompt change"
            )
        if binding.allow_prompt_transition and not binding.is_chunk:
            raise ValueError("only a newly minted CHUNK may change prompt")
    fresh_prefills = (~plan.has_initial_states_p).nonzero(as_tuple=True)[0]
    for local_row in fresh_prefills.tolist():
        binding = plan.bindings[plan.num_decodes + local_row]
        if binding.allow_prompt_transition:
            raise ValueError("a fresh admission has no persisted prompt to transition")
    if live.numel():
        if bool((live < 0).any()) or bool((live >= plan.num_pool_blocks).any()):
            raise ValueError("live block authority contains an out-of-range id")
        if bool((live == plan.null_block_id).any()):
            raise ValueError("live block authority must exclude the null block")
        if int(torch.unique(live).numel()) != int(live.numel()):
            raise ValueError("live block authority contains duplicates")
    return idx


# @spec TXG-MASK-001, TXG-MASK-007
def _initial_state_index(
    blocks: torch.Tensor,
    is_fresh: torch.Tensor,
    null_block_id: int,
) -> torch.Tensor:
    """The page each row reads its zero-initial state tensors from: the null
    page for a fresh row, the row's own block otherwise (TXG-MASK-001).

    The null page holds zero bytes and nothing stores to it (TXG-MASK-007), so
    a gather by this index gives a fresh row exact zero state whatever its
    recycled page holds. One select on the index replaces a select on every
    gathered tensor, and it is the same operation whatever the fresh count
    (TXG-TXN-004). Scatters keep naming each row's own block.
    """
    return torch.where(is_fresh, null_block_id, blocks)


def _endpoint_gather_index(
    endpoint_window: torch.Tensor,
    state_index: torch.Tensor,
    null_block_id: int,
) -> torch.Tensor:
    """The page each row reads its endpoint book from: the row's state index
    (:func:`_initial_state_index`) when the row carries a policy, the null
    page when it does not (``T = 0``), so a row without a policy never reads
    its own endpoint book. One select, the same whatever the rows' policies,
    so every shape stays fixed (PORT-SEG-002)."""
    return torch.where(endpoint_window != 0, state_index, null_block_id)


def _counter_invariant_rows(
    counters: torch.Tensor,
    *,
    raw_tail_capacity: int,
    mel_tail_capacity: int,
    hop_length: int,
    cadence_frames: torch.Tensor,
) -> torch.Tensor:
    """Return rows whose persisted frontend-control state is impossible."""
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
        CTR_COMMITTED_MEL_FRAMES,
        CTR_ENCODED_MEL_FRAMES,
        CTR_EXPECTED_CHUNK_SEQUENCE,
        CTR_FINALIZED,
        CTR_MEL_TAIL_LENGTH,
        CTR_RAW_TAIL_LENGTH,
        CTR_RAW_TAIL_ORIGIN,
        CTR_TOTAL_VALID_SAMPLES,
    )

    total = counters[:, CTR_TOTAL_VALID_SAMPLES]
    committed = counters[:, CTR_COMMITTED_MEL_FRAMES]
    encoded = counters[:, CTR_ENCODED_MEL_FRAMES]
    raw_origin = counters[:, CTR_RAW_TAIL_ORIGIN]
    raw_length = counters[:, CTR_RAW_TAIL_LENGTH]
    mel_length = counters[:, CTR_MEL_TAIL_LENGTH]
    finalized = counters[:, CTR_FINALIZED]
    expected_sequence = counters[:, CTR_EXPECTED_CHUNK_SEQUENCE]
    chunk_samples = cadence_frames * hop_length
    regular_chunks_from_total = total // chunk_samples
    regular_remainder = total % chunk_samples
    # Chunk k commits frames [kC, (k + 1)C); a final chunk commits every
    # whole hop of its valid samples (mirrors ``advance_frontend``).
    expected_regular_committed = regular_chunks_from_total * cadence_frames
    expected_final_committed = total // hop_length
    finalized_bad = (finalized == 1) & (
        (expected_sequence != regular_chunks_from_total + 1)
        | (committed != expected_final_committed)
    )
    expected_mel_length = torch.minimum(
        committed,
        torch.full_like(committed, mel_tail_capacity),
    )
    # The raw tail is the last hop of samples before the next chunk.
    expected_raw_origin = torch.clamp(total - hop_length, min=0)
    expected_raw_length = total - expected_raw_origin
    raw_retention_bad = torch.where(
        finalized == 1,
        (raw_origin != total) | (raw_length != 0),
        (raw_origin != expected_raw_origin) | (raw_length != expected_raw_length),
    )
    return (
        (counters < 0).any(dim=1)
        | (encoded != committed)
        | (committed > total // hop_length)
        | (
            (finalized == 0)
            & (
                (expected_sequence != regular_chunks_from_total)
                | (regular_remainder != 0)
                | (committed != expected_regular_committed)
            )
        )
        | finalized_bad
        | (raw_origin > total)
        | (raw_length > raw_tail_capacity)
        | (raw_origin + raw_length != total)
        | raw_retention_bad
        | (mel_length > mel_tail_capacity)
        | (mel_length != expected_mel_length)
        | ((finalized != 0) & (finalized != 1))
    )


def _validate_result_structure(
    result: AdvanceResult,
    *,
    rows: int,
    device: torch.device,
    capture: bool,
    expected_capture: (
        tuple[tuple[int, int, int], tuple[int, int, int], torch.dtype] | None
    ) = None,
) -> None:
    """Validate result/capture metadata without reading device values."""
    if (
        result.token_ids.device != device
        or result.token_ids.dtype != torch.int32
        or result.token_ids.dim() != 2
        or result.token_ids.shape[0] != rows
        or not result.token_ids.is_contiguous()
    ):
        raise ValueError(
            "AdvanceResult.token_ids must be device-local int32 shaped (B, K)"
        )
    if (
        result.token_lengths.device != device
        or result.token_lengths.dtype != torch.int32
        or tuple(result.token_lengths.shape) != (rows,)
        or not result.token_lengths.is_contiguous()
    ):
        raise ValueError(
            "AdvanceResult.token_lengths must be device-local int32 shaped (B,)"
        )
    if (
        result.row_status is None
        or result.row_status.device != device
        or result.row_status.dtype != torch.int32
        or tuple(result.row_status.shape) != (rows,)
        or not result.row_status.is_contiguous()
    ):
        raise ValueError(
            "AdvanceResult.row_status must be device-local int32 shaped (B,)"
        )
    captures = result.captures
    if not capture:
        if captures is not None:
            raise ValueError("capture-off transition returned capture tensors")
        return
    if captures is None:
        raise ValueError("capture enabled but AdvanceResult has no captures")
    if expected_capture is None:
        raise ValueError("capture validation requires host-derived geometry")
    expected_mel, expected_encoder, expected_encoder_dtype = expected_capture
    if (
        captures.frontend_mel.device != device
        or tuple(captures.frontend_mel.shape) != expected_mel
        or captures.frontend_mel.dtype != torch.float32
        or not captures.frontend_mel.is_contiguous()
        or captures.mel_lengths.device != device
        or captures.mel_lengths.dtype != torch.int64
        or tuple(captures.mel_lengths.shape) != (rows,)
        or not captures.mel_lengths.is_contiguous()
    ):
        raise ValueError("malformed frontend capture tensors")
    raw = captures.encoder_raw
    conditioned = captures.encoder_conditioned
    if (
        raw.device != device
        or conditioned.device != device
        or tuple(raw.shape) != expected_encoder
        or tuple(conditioned.shape) != expected_encoder
        or raw.dtype != expected_encoder_dtype
        or conditioned.dtype != expected_encoder_dtype
        or not raw.is_contiguous()
        or not conditioned.is_contiguous()
        or raw.shape[0] != rows
        or captures.encoder_lengths.device != device
        or captures.encoder_lengths.dtype != torch.int64
        or tuple(captures.encoder_lengths.shape) != (rows,)
        or not captures.encoder_lengths.is_contiguous()
    ):
        raise ValueError("malformed encoder capture tensors")


def _validated_result(
    result: AdvanceResult,
    *,
    incoming: torch.Tensor,
    blank_id: int,
    queue_capacity: int,
    geometry_bound: int,
    capture: bool,
    expected_capture: (
        tuple[tuple[int, int, int], tuple[int, int, int], torch.dtype] | None
    ) = None,
    expected_capture_lengths: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> AdvanceResult:
    """Compose device result predicates and sanitize every failed burst."""
    rows = int(incoming.shape[0])
    _validate_result_structure(
        result,
        rows=rows,
        device=incoming.device,
        capture=capture,
        expected_capture=expected_capture,
    )
    assert result.row_status is not None
    lengths = result.token_lengths.long()
    width = int(result.token_ids.shape[1])
    safe_for_mask = lengths.clamp(min=0, max=width)
    columns = torch.arange(width, device=incoming.device).unsqueeze(0)
    active = columns < safe_for_mask.unsqueeze(1)
    invalid_token = (
        ((result.token_ids < 0) | (result.token_ids >= blank_id)) & active
    ).any(dim=1)
    lost_incoming = (result.row_status & incoming) != incoming
    unknown = (result.row_status & ~_ROW_STATUS_VOCABULARY) != 0
    invalid = (
        (lengths < 0)
        | (lengths > width)
        | invalid_token
        | lost_incoming
        | unknown
        | ((incoming != 0) & (lengths != 0))
    )
    status = (
        incoming
        | result.row_status
        | (invalid.to(torch.int32) * ROW_STATUS_DECODE_INVARIANT)
    )
    legal_bound = min(queue_capacity, geometry_bound)
    overflow = lengths > legal_bound
    status |= overflow.to(torch.int32) * ROW_STATUS_BURST_OVERFLOW
    captures = result.captures
    if captures is not None:
        if expected_capture_lengths is None:
            raise ValueError(
                "capture validation requires independently derived logical lengths"
            )
        expected_mel_lengths, expected_encoder_lengths = expected_capture_lengths
        capture_bad = (
            (captures.mel_lengths < 0)
            | (captures.mel_lengths > captures.frontend_mel.shape[2])
            | (captures.encoder_lengths < 0)
            | (captures.encoder_lengths > captures.encoder_raw.shape[1])
            | (captures.mel_lengths != expected_mel_lengths)
            | (captures.encoder_lengths != expected_encoder_lengths)
        )
        status |= capture_bad.to(torch.int32) * ROW_STATUS_DECODE_INVARIANT
    sanitized_lengths = torch.where(
        status == 0,
        lengths.clamp(max=legal_bound),
        torch.zeros_like(lengths),
    ).to(torch.int32)
    return AdvanceResult(
        token_ids=result.token_ids,
        token_lengths=sanitized_lengths,
        row_status=status,
        captures=result.captures,
        frame_emission_counts=result.frame_emission_counts,
        frame_final_labels=result.frame_final_labels,
        frame_valid_lengths=result.frame_valid_lengths,
        token_values=result.token_values,
    )


@dataclass(frozen=True)
class ChunkBucketResult:
    """Scratch transition outputs; counter status is merged after endpointing.

    ``over_bound_counts`` (``int32``, one per bucket row): the label count of
    each over-bound row, a row whose decode reported more labels than the row
    bound (REG-FAIL-005), and 0 for every other row. Validation zeroes such a
    row's ``token_lengths`` like any failed row's; this field carries its
    count past validation and endpointing to the output slot, unclamped, so
    that core's runner classifies the row as ``row_bound_exceeded``.
    ``None`` means no row is over the bound."""

    batch: ChunkBatch
    result: AdvanceResult
    counter_invariant_bad: torch.Tensor
    counter_delta_bad: torch.Tensor
    over_bound_counts: torch.Tensor | None = None


def advance_chunk_bucket(
    core: NemotronASRCore,
    env: torch.Tensor,
    state: SessionStateBatch,
    *,
    geometry: int,
    admitted_prompt: torch.Tensor,
    incoming_status: torch.Tensor,
    queue_capacity: int,
    decode_fn: RnntDecodeFn,
    encoder_transition: EncoderTransition | None = None,
    capture: bool = False,
    capture_geometry: Any | None = None,
    row_bound: int | None = None,
) -> ChunkBucketResult:
    """Execute one already-gathered CHUNK bucket without resident writes.

    Endpointing stays with the outer transaction. The unconditional counter
    invariant and unmasked delta predicates are returned separately so the
    latter still use the clean-row mask AFTER endpoint status is composed.

    ``row_bound`` (default ``queue_capacity``, which the transaction passes
    as the row bound): a row that arrived clean and whose decode reports more
    labels than this fails like any other invalid result, and its count is
    returned in ``over_bound_counts`` (REG-FAIL-005).
    """
    from vllm_nemotron_asr_streaming.nemotron_asr.encoder_execution import (
        encoder_geometry_shape,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
        CTR_COMMITTED_MEL_FRAMES,
        CTR_EXPECTED_CHUNK_SEQUENCE,
        CTR_FINALIZED,
        CTR_TOTAL_VALID_SAMPLES,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        ADMISSION_EPOCH_MODULUS_MS,
        CADENCES,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import MAX_SYMBOLS_PER_STEP

    g, capture_on, cap = geometry, capture, queue_capacity
    lookaheads = [right for _, right in CADENCES.values()]
    hop = int(core.featurizer.hop_length)
    cadence = 8 * (lookaheads[g] + 1)
    s_g = cadence * hop
    blank = int(core.blank_id)
    adm_prompt_b = admitted_prompt
    if capture_on and capture_geometry is None:
        capture_geometry = encoder_geometry_shape(core, g)
    old_counters = state.frontend_counters.clone()
    hdr = env[:, :ENVELOPE_HEADER_SLOTS]
    final_col = hdr[:, ENV_FINAL_TAIL]
    valid_col = hdr[:, ENV_VALID_SAMPLES]
    version_col = hdr[:, ENV_VERSION]
    env_bad = torch.ones_like(version_col, dtype=torch.bool)
    for version in ACCEPTED_ENVELOPE_VERSIONS:
        env_bad &= version_col != version
    # Every slot the model reads holds an integer; the reserved slot 5
    # (``ENV_CHUNK_SEQUENCE``) is read nowhere, whatever it holds
    # (REG-INPUT-008, REG-INPUT-009).
    # Two slices, not an index list: no host-to-device copy, and capturable.
    read = torch.cat(
        (hdr[:, :ENV_CHUNK_SEQUENCE], hdr[:, ENV_CHUNK_SEQUENCE + 1 :]), dim=1
    )
    env_bad |= (read != read.trunc()).any(dim=1)
    env_bad |= (final_col != 0) & (final_col != 1)
    env_bad |= valid_col > s_g
    env_bad |= (final_col == 0) & (valid_col != s_g)
    admission_col = hdr[:, ENV_ADMISSION_MS_MOD]
    env_bad |= (admission_col < 0) | (admission_col >= ADMISSION_EPOCH_MODULUS_MS)
    tail = env[:, ENVELOPE_HEADER_SLOTS + s_g :]
    if tail.shape[1]:
        env_bad |= (tail != 0).any(dim=1)
    prompt_mm = hdr[:, ENV_PROMPT_INDEX].long() != adm_prompt_b
    incoming = (
        incoming_status
        | env_bad.to(torch.int32) * ROW_STATUS_ENVELOPE
        | prompt_mm.to(torch.int32) * ROW_STATUS_PROMPT_MISMATCH
    )
    batch = ChunkBatch(
        samples=env[:, ENVELOPE_HEADER_SLOTS : ENVELOPE_HEADER_SLOTS + s_g],
        valid_samples=valid_col.long(),
        geometry_id=hdr[:, ENV_GEOMETRY_ID].long(),
        final_tail=final_col != 0,
        # Conditioning uses the ADMITTED authority (PORT-LID-003
        # as amended); the envelope prompt was cross-checked above.
        prompt_index=adm_prompt_b,
        # Sequence rule: the stream's position is the page's input counter,
        # never a header value (slot 5 is reserved).
        chunk_sequence=state.frontend_counters[:, CTR_EXPECTED_CHUNK_SEQUENCE].clone(),
    )
    result = advance_session(
        core,
        batch,
        state,
        geometry=g,
        decode_fn=decode_fn,
        encoder_transition=encoder_transition,
        capture=capture_on,
        row_status=incoming,
    )
    # REG-FAIL-005: a clean row whose decode reports more labels than the row
    # bound keeps its count, unclamped, for its output slot row; validation
    # below fails the row and zeroes its length like any failed row's.
    bound = int(queue_capacity if row_bound is None else row_bound)
    raw_lengths = result.token_lengths
    over_bound_counts = torch.where(
        (incoming == 0) & (raw_lengths.long() > bound),
        raw_lengths.to(torch.int32),
        torch.zeros_like(raw_lengths, dtype=torch.int32),
    )
    next_counters = state.frontend_counters
    if capture_on:
        committed_delta = (
            next_counters[:, CTR_COMMITTED_MEL_FRAMES]
            - old_counters[:, CTR_COMMITTED_MEL_FRAMES]
        ).clamp(min=0)
        capture_prefix = capture_geometry.mel_width - capture_geometry.cadence_frames
        capture_mel_lengths = torch.where(
            committed_delta > 0,
            committed_delta + capture_prefix,
            torch.zeros_like(committed_delta),
        )
        capture_drop = torch.full_like(committed_delta, PRE_ENCODE_DROP)
        capture_encoder_lengths = torch.where(
            committed_delta > 0,
            torch.clamp(
                core.encoder.pre_encode.output_lengths(capture_mel_lengths)
                - capture_drop,
                min=0,
            ),
            torch.zeros_like(committed_delta),
        )
    result = _validated_result(
        result,
        incoming=incoming,
        blank_id=blank,
        queue_capacity=cap,
        geometry_bound=(lookaheads[g] + 1) * MAX_SYMBOLS_PER_STEP,
        capture=capture_on,
        expected_capture=(
            (
                int(env.shape[0]),
                int(state.mel_tail.shape[1]),
                capture_geometry.mel_width,
            ),
            (
                int(env.shape[0]),
                capture_geometry.out_width,
                int(state.window_plane().shape[2]),
            ),
            state.window_plane().dtype,
        )
        if capture_geometry is not None
        else None,
        expected_capture_lengths=(
            capture_mel_lengths,
            capture_encoder_lengths,
        )
        if capture_on
        else None,
    )
    counter_invariant_bad = _counter_invariant_rows(
        state.frontend_counters,
        raw_tail_capacity=int(state.raw_tail.shape[1]),
        mel_tail_capacity=int(state.mel_tail.shape[2]),
        hop_length=hop,
        cadence_frames=torch.full_like(
            state.frontend_counters[:, CTR_EXPECTED_CHUNK_SEQUENCE], cadence
        ),
    )
    counter_delta_bad = (
        (
            state.frontend_counters[:, CTR_EXPECTED_CHUNK_SEQUENCE]
            != old_counters[:, CTR_EXPECTED_CHUNK_SEQUENCE] + 1
        )
        | (
            state.frontend_counters[:, CTR_TOTAL_VALID_SAMPLES]
            - old_counters[:, CTR_TOTAL_VALID_SAMPLES]
            != batch.valid_samples
        )
        | (
            state.frontend_counters[:, CTR_FINALIZED]
            != batch.final_tail.to(torch.int64)
        )
    )
    return ChunkBucketResult(
        batch,
        result,
        counter_invariant_bad,
        counter_delta_bad,
        over_bound_counts=over_bound_counts,
    )


@dataclass(frozen=True)
class _ScatterDescriptor:
    pool: torch.Tensor
    scratch: torch.Tensor
    blocks: torch.Tensor
    row_status: torch.Tensor


@dataclass(frozen=True)
class _SlotScatterDescriptor:
    """One projected-window plane's commit: row ``r``'s first ``count[r]``
    frames of ``scratch`` go to slots ``head[r]..`` (mod C) of its block,
    for clean rows only (:func:`~.state_scatter.masked_slot_scatter_`)."""

    pool: torch.Tensor
    scratch: torch.Tensor
    blocks: torch.Tensor
    head: torch.Tensor
    count: torch.Tensor
    row_status: torch.Tensor


#: The scatter kinds of :func:`tagged_resident_pool_sequence`.
PAGE_SCATTER = "page"
SLOT_SCATTER = "slot"


def tagged_resident_pool_sequence(
    *,
    channel_pools: Sequence[torch.Tensor],
    time_pools: Sequence[torch.Tensor],
    len_pools: Sequence[torch.Tensor],
    h_pool: torch.Tensor,
    c_pool: torch.Tensor,
    book_pool: torch.Tensor,
    frontend_raw_pool: torch.Tensor,
    frontend_mel_pool: torch.Tensor,
    frontend_counter_pool: torch.Tensor,
    endpoint_book_pool: torch.Tensor | None = None,
    queue_pool: torch.Tensor | None = None,
    key_pools: Sequence[torch.Tensor] = (),
    value_pools: Sequence[torch.Tensor] = (),
    head_pools: Sequence[torch.Tensor] = (),
) -> tuple[tuple[torch.Tensor, str], ...]:
    """:func:`resident_pool_sequence` with each pool's scatter kind:
    :data:`SLOT_SCATTER` for the projected window's key and value pools
    (``experimental_encoder_window_state`` ``"projections"``), whose commit
    is the slot scatter, and :data:`PAGE_SCATTER` for every other pool,
    including the key and value pools of the shift layout (no head pools:
    ``experimental_encoder_window_layout`` ``"shift"``), whose planes are in
    logical order and are committed whole."""
    slot = (
        {id(pool) for pool in (*key_pools, *value_pools)} if head_pools else set()
    )
    return tuple(
        (pool, SLOT_SCATTER if id(pool) in slot else PAGE_SCATTER)
        for pool in resident_pool_sequence(
            channel_pools=channel_pools,
            time_pools=time_pools,
            len_pools=len_pools,
            h_pool=h_pool,
            c_pool=c_pool,
            book_pool=book_pool,
            frontend_raw_pool=frontend_raw_pool,
            frontend_mel_pool=frontend_mel_pool,
            frontend_counter_pool=frontend_counter_pool,
            endpoint_book_pool=endpoint_book_pool,
            queue_pool=queue_pool,
            key_pools=key_pools,
            value_pools=value_pools,
            head_pools=head_pools,
        )
    )


def resident_pool_sequence(
    *,
    channel_pools: Sequence[torch.Tensor],
    time_pools: Sequence[torch.Tensor],
    len_pools: Sequence[torch.Tensor],
    h_pool: torch.Tensor,
    c_pool: torch.Tensor,
    book_pool: torch.Tensor,
    frontend_raw_pool: torch.Tensor,
    frontend_mel_pool: torch.Tensor,
    frontend_counter_pool: torch.Tensor,
    endpoint_book_pool: torch.Tensor | None = None,
    queue_pool: torch.Tensor | None = None,
    key_pools: Sequence[torch.Tensor] = (),
    value_pools: Sequence[torch.Tensor] = (),
    head_pools: Sequence[torch.Tensor] = (),
) -> tuple[torch.Tensor, ...]:
    """Return the complete resident-pool inventory in commit order. The
    replay queue (``queue_pool``) is a pool only of the transaction graphs'
    layout; an input-driven step neither reads nor writes it. The projected
    window's key, value and head pools (empty unless
    ``experimental_encoder_window_state`` is ``"projections"``, when
    ``channel_pools`` is empty) take the channel pools' place."""
    pools: tuple[torch.Tensor, ...] = (
        *channel_pools,
        *key_pools,
        *value_pools,
        *head_pools,
        *time_pools,
        *len_pools,
        h_pool,
        c_pool,
        *(() if queue_pool is None else (queue_pool,)),
        book_pool,
        frontend_raw_pool,
        frontend_mel_pool,
        frontend_counter_pool,
    )
    if endpoint_book_pool is not None:
        pools += (endpoint_book_pool,)
    return pools


# @spec PORT-PERF-001, PORT-STATE-008
def warmup_advance_model_rows_scatter(
    *,
    channel_pools: Sequence[torch.Tensor],
    time_pools: Sequence[torch.Tensor],
    len_pools: Sequence[torch.Tensor],
    h_pool: torch.Tensor,
    c_pool: torch.Tensor,
    book_pool: torch.Tensor,
    frontend_raw_pool: torch.Tensor,
    frontend_mel_pool: torch.Tensor,
    frontend_counter_pool: torch.Tensor,
    endpoint_book_pool: torch.Tensor | None = None,
    queue_pool: torch.Tensor | None = None,
    key_pools: Sequence[torch.Tensor] = (),
    value_pools: Sequence[torch.Tensor] = (),
    head_pools: Sequence[torch.Tensor] = (),
) -> None:
    """Warm every fixed-shape commit specialization before admission.

    Task 5 calls this once after the actual resident pools are allocated and
    before the first session is admitted. Transaction scratch is contiguous,
    so each one-row scratch below reproduces the runtime source stride while
    preserving the destination pool's actual (possibly padded) block stride.
    Runtime validation then fails closed if a later pool/layout was omitted.
    The projected window's key and value pools warm the slot scatter, once
    for every admitted geometry's frame count; every other pool warms the
    page scatter.
    """
    pools = tagged_resident_pool_sequence(
        channel_pools=channel_pools,
        time_pools=time_pools,
        len_pools=len_pools,
        h_pool=h_pool,
        c_pool=c_pool,
        queue_pool=queue_pool,
        book_pool=book_pool,
        frontend_raw_pool=frontend_raw_pool,
        frontend_mel_pool=frontend_mel_pool,
        frontend_counter_pool=frontend_counter_pool,
        endpoint_book_pool=endpoint_book_pool,
        key_pools=key_pools,
        value_pools=value_pools,
        head_pools=head_pools,
    )
    for pool, kind in pools:
        if pool.dim() < 1:
            raise ValueError("every resident pool must have a block dimension")
        if kind == SLOT_SCATTER:
            for frames in window_frame_counts():
                warmup_masked_slot_scatter(pool, frames)
            continue
        scratch = torch.empty(
            (1, *pool.shape[1:]),
            dtype=pool.dtype,
            device=pool.device,
        )
        warmup_masked_page_scatter(pool, scratch)


# ---- PORT-OBS-008 batch-size sub-stat: consume-once extraction hook ----
#: Module-level (not per-instance, mirroring ``plan.PlanContextSlot``'s
#: stage/consume shape but never raising on an empty/absent stage):
#: ``advance_model_rows`` overwrites this every call, so a stranded
#: earlier list can never leak into a later transaction's read.
#:
#: Queued EARS amendment (Phase-6 round 2, Q3, lead-authorized
#: spec-tightening): OBS-008 now reads "one (cadence_ms, rows) entry per
#: executed nonempty CHUNK geometry bucket, cadence resolved at
#: recording from the geometry authority" — cadence is resolved HERE
#: (the manifest-table authority is this model package's own), not by
#: any downstream consumer, so the metrics/orchestrator layers stay
#: model-agnostic (never importing a geometry->cadence table of their
#: own).
_batch_stats_slot: list[tuple[str, int]] | None = None


def _stage_batch_stats(stats: list[tuple[str, int]]) -> None:
    """Record one transaction's executed-bucket stats (PORT-OBS-008)."""
    global _batch_stats_slot
    _batch_stats_slot = stats


def consume_batch_stats() -> list[tuple[str, int]] | None:
    """Drain this call's per-executed-bucket ``(cadence_ms, rows)`` list.

    PORT-OBS-008/009 (amended): ``advance_model_rows`` records one entry
    per executed nonempty CHUNK geometry bucket — bounded by the five
    admitted geometries, CPU-only, no device synchronization —
    unconditionally (recording stands even when export is disabled),
    cadence resolved from the geometry authority (``manifests.CADENCES``)
    at recording time, exposed through this consume-once hook, drained
    by the runner once per execution (mirroring ``plan.PlanContextSlot``'s
    stage/consume shape). ``None`` means not collecting (nothing staged
    since the last drain); ``[]`` means a transaction that executed no
    nonempty CHUNK bucket; downstream consumers skip both.
    """
    global _batch_stats_slot
    stats = _batch_stats_slot
    _batch_stats_slot = None
    return stats


# ---- the transaction's phases (TXG-TXN-006) ----


@dataclass(frozen=True)
class PoolLayout:
    """Host metadata of one resident pool: what the prepare phase checks
    without receiving the pool itself (TXG-TXN-001)."""

    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device

    @classmethod
    def of(cls, pool: torch.Tensor) -> PoolLayout:
        return cls(tuple(pool.shape), pool.dtype, pool.device)

    @property
    def dim(self) -> int:
        return len(self.shape)


@dataclass(frozen=True)
class ResidentLayout:
    """The resident pools' host metadata, in :func:`resident_pool_sequence`
    groups. The endpoint entries are ``None`` when that pool is absent."""

    channel: tuple[PoolLayout, ...]
    time: tuple[PoolLayout, ...]
    length: tuple[PoolLayout, ...]
    h: PoolLayout
    c: PoolLayout
    queue: PoolLayout | None
    book: PoolLayout
    frontend_raw: PoolLayout
    frontend_mel: PoolLayout
    frontend_counter: PoolLayout
    endpoint_book: PoolLayout | None = None
    key: tuple[PoolLayout, ...] = ()
    value: tuple[PoolLayout, ...] = ()
    head: tuple[PoolLayout, ...] = ()

    def sequence(self) -> tuple[PoolLayout, ...]:
        """Every present pool's layout in commit order."""
        layouts: tuple[PoolLayout, ...] = (
            *self.channel,
            *self.key,
            *self.value,
            *self.head,
            *self.time,
            *self.length,
            self.h,
            self.c,
            *(() if self.queue is None else (self.queue,)),
            self.book,
            self.frontend_raw,
            self.frontend_mel,
            self.frontend_counter,
        )
        if self.endpoint_book is not None:
            layouts += (self.endpoint_book,)
        return layouts


def resident_layout(
    *,
    channel_pools: Sequence[torch.Tensor],
    time_pools: Sequence[torch.Tensor],
    len_pools: Sequence[torch.Tensor],
    h_pool: torch.Tensor,
    c_pool: torch.Tensor,
    book_pool: torch.Tensor,
    frontend_raw_pool: torch.Tensor,
    frontend_mel_pool: torch.Tensor,
    frontend_counter_pool: torch.Tensor,
    endpoint_book_pool: torch.Tensor | None = None,
    queue_pool: torch.Tensor | None = None,
    key_pools: Sequence[torch.Tensor] = (),
    value_pools: Sequence[torch.Tensor] = (),
    head_pools: Sequence[torch.Tensor] = (),
) -> ResidentLayout:
    """The host metadata of the resident pools (no tensor is retained)."""
    return ResidentLayout(
        channel=tuple(PoolLayout.of(pool) for pool in channel_pools),
        time=tuple(PoolLayout.of(pool) for pool in time_pools),
        length=tuple(PoolLayout.of(pool) for pool in len_pools),
        h=PoolLayout.of(h_pool),
        c=PoolLayout.of(c_pool),
        queue=None if queue_pool is None else PoolLayout.of(queue_pool),
        book=PoolLayout.of(book_pool),
        frontend_raw=PoolLayout.of(frontend_raw_pool),
        frontend_mel=PoolLayout.of(frontend_mel_pool),
        frontend_counter=PoolLayout.of(frontend_counter_pool),
        endpoint_book=(
            None if endpoint_book_pool is None else PoolLayout.of(endpoint_book_pool)
        ),
        key=tuple(PoolLayout.of(pool) for pool in key_pools),
        value=tuple(PoolLayout.of(pool) for pool in value_pools),
        head=tuple(PoolLayout.of(pool) for pool in head_pools),
    )


@dataclass(frozen=True)
class PreparedBucket:
    """One CHUNK bucket resolved by the prepare phase from CPU authority:
    its geometry, its rows' step positions (CPU, ascending), its decode
    binding and its transition."""

    geometry: int
    positions: torch.Tensor
    resolved: ResolvedDecode
    transition: Callable[..., ChunkBucketResult]


@dataclass(frozen=True)
class PreparedRows:
    """The prepare phase's output (TXG-TXN-001): host metadata and every
    ``int64`` and ``bool`` per-row vector the body reads, on the host, one
    entry per row of the row plan at its scheduled position.

    ``initial_book`` is every row's initial book row (blank last label,
    admitted prompt, geometry); the body selects it for fresh rows only.
    ``chunk_all`` is the step positions of the buckets' rows in bucket
    order.
    """

    plan: RowPlan
    rows: int
    hidden: int
    device: torch.device
    row_bound: int
    endpoint_enabled: bool
    composed_indices: torch.Tensor
    is_chunk: torch.Tensor
    is_fresh: torch.Tensor
    planned_rejection: torch.Tensor
    label_confidence: torch.Tensor
    initial_book: torch.Tensor
    geometry: torch.Tensor
    admitted_prompt: torch.Tensor
    prior_prompt: torch.Tensor
    cadence_frames: torch.Tensor
    endpoint_window: torch.Tensor
    endpoint_min_blank: torch.Tensor
    endpoint_mask: torch.Tensor
    buckets: tuple[PreparedBucket, ...]
    chunk_all: torch.Tensor


@dataclass(frozen=True)
class RowVectors:
    """The body's per-row ``int64`` and ``bool`` inputs as device tensors,
    the prepare phase's vectors after upload. The body reads host inputs only
    through these (TXG-TXN-002). ``bucket_rows`` holds one step-position
    vector per prepared bucket; the endpoint vectors are ``None`` when
    endpointing is off."""

    composed_indices: torch.Tensor
    is_chunk: torch.Tensor
    is_fresh: torch.Tensor
    planned_rejection: torch.Tensor
    label_confidence: torch.Tensor
    initial_book: torch.Tensor
    geometry: torch.Tensor
    admitted_prompt: torch.Tensor
    prior_prompt: torch.Tensor
    cadence_frames: torch.Tensor
    bucket_rows: tuple[torch.Tensor, ...]
    chunk_all: torch.Tensor
    endpoint_window: torch.Tensor | None = None
    endpoint_min_blank: torch.Tensor | None = None
    endpoint_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class BodyResult:
    """The body's outputs for the commit phase, one entry per row at its step
    position: the row status (``int32``), the labels (``int64`` ``[P,
    row bound]``, zero past the count), the per-label values (``float32``
    ``[P, row bound, 2]``, :data:`TOKEN_VALUE_NAMES`), the label count
    (``int32``, 0 for a failed row), and the validated scatter plan: the
    page scatters, then the projected window's slot scatters (empty unless
    ``experimental_encoder_window_state`` is ``"projections"``)."""

    status: torch.Tensor
    labels: torch.Tensor
    values: torch.Tensor
    counts: torch.Tensor
    scatters: tuple[_ScatterDescriptor, ...]
    slot_scatters: tuple[_SlotScatterDescriptor, ...] = ()


# @spec TXG-TXN-001, TXG-CAP-017
def prepare_model_rows(
    core: NemotronASRCore,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    plan: RowPlan,
    *,
    resident: ResidentLayout,
    decode_resolver: DecodeResolver,
    eou_token_id: int | None = None,
    encoder_transition: EncoderTransition | None = None,
    bucket_transition: Callable[..., ChunkBucketResult] | None = None,
    row_bound: int,
    graph_covers_decode: bool = False,
    memory_profile: bool = False,
    geometry_order: Sequence[int] | None = None,
    capture_only: bool = False,
) -> PreparedRows:
    """Phase 1 of :func:`advance_model_rows` (host only).

    Structural preflight of the whole row plan, the resident pools' layout
    checks, decode and transition resolution for every CHUNK bucket, the
    per-step batch statistics and every other host-only check; then every
    ``int64`` and ``bool`` vector the body reads, built from CPU plan
    authority with one entry per row, so no shape depends on the number of
    fresh or planning-failed rows. ``row_bound`` is the width of a row's
    labels (the class's ``persistent_state_max_row_output_tokens``); a
    geometry whose legal burst exceeds it is refused. It reads no device memory and
    receives no resident pool (only their :class:`ResidentLayout`).

    ``capture_only`` is the structural preflight's capture-only mode
    (TXG-CAP-017), which only a capture call's cell programs pass: their
    capture rows all name the null page over an empty live set.
    :func:`advance_model_rows` never passes it.

    Raises:
        ValueError: a structural mapping defect or a missing/invalid
            resolver, before any resident read.

    """
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        CADENCES,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
        BOOK_GEOMETRY,
        MAX_SYMBOLS_PER_STEP,
        QUEUE_LAST_LABEL,
        QUEUE_PROMPT,
    )

    del encoder_transition
    if not callable(decode_resolver):
        raise ValueError(
            "advance_model_rows requires a decode resolver: dispatch is never a "
            "hardcoded default (PORT-DEC-008)"
        )
    if input_ids.dim() != 1 or inputs_embeds.dim() != 2:
        raise ValueError("input_ids/inputs_embeds must be rank one/two")
    if input_ids.dtype != torch.int64 or inputs_embeds.dtype != torch.float32:
        raise ValueError("row ids must be int64 and raw envelopes must be fp32")
    if input_ids.device != inputs_embeds.device:
        raise ValueError("input ids and envelopes must share a device")
    n_real = plan.num_decodes + plan.num_prefills
    hidden = int(inputs_embeds.shape[1])
    device = inputs_embeds.device
    idx_cpu = _structural_preflight(
        plan,
        int(input_ids.shape[0]),
        int(inputs_embeds.shape[0]),
        capture_only=capture_only,
    )
    has_chunk = bool(plan.is_chunk.any())
    if graph_covers_decode and has_chunk and plan.execution_tier <= 0:
        raise ValueError(
            "regional graph decode requires a positive RowPlan execution tier"
        )
    if not graph_covers_decode and plan.execution_tier != 0:
        raise ValueError("eager execution requires plan.execution_tier == 0")
    if memory_profile and graph_covers_decode:
        raise ValueError("memory profile cannot claim graph coverage")
    lookaheads = [right for (_, right) in CADENCES.values()]
    hop = int(core.featurizer.hop_length)
    num_prompts = int(core.lid.num_prompts)
    if resident.book.dim != 2:
        raise ValueError("the book pool must be rank two")
    cap = int(row_bound)
    if cap <= 0:
        raise ValueError("the row bound must be positive")
    if resident.book.shape[1] != 7:
        raise ValueError("session book must match the seven-slot manifest")
    blank = int(core.blank_id)
    if n_real and (
        bool((plan.geometry_id < 0).any())
        or bool((plan.geometry_id >= len(lookaheads)).any())
    ):
        raise ValueError("plan.geometry_id outside the admitted set")
    if n_real and (
        bool((plan.prompt_index < 0).any())
        or bool((plan.prompt_index >= num_prompts).any())
    ):
        raise ValueError(
            "plan.prompt_index outside the prompt dictionary — the admitted authority "
            "is host-validated at admission"
        )
    if any(
        binding.prior_prompt_index < 0 or binding.prior_prompt_index >= num_prompts
        for binding in plan.bindings
    ):
        raise ValueError("binding prior prompt outside the prompt dictionary")
    required_hidden = 1  # every runner row must carry one decision id
    for geometry, lookahead in enumerate(lookaheads):
        if bool((plan.is_chunk & (plan.geometry_id == geometry)).any()):
            required_hidden = max(
                required_hidden,
                ENVELOPE_HEADER_SLOTS + 8 * (lookahead + 1) * hop,
            )
    if hidden < required_hidden:
        raise ValueError(
            f"carrier width {hidden} is smaller than the selected rows require "
            f"({required_hidden})"
        )

    pools = resident.sequence()
    endpoint_enabled = any(
        value is not None
        for value in (
            resident.endpoint_book,
            eou_token_id,
        )
    )
    if endpoint_enabled:
        if resident.endpoint_book is None or eou_token_id is None:
            raise ValueError("endpoint execution requires a book and the EOU id")
        if (
            resident.endpoint_book.dtype != torch.int64
            or resident.endpoint_book.dim != 2
            or resident.endpoint_book.shape[1] != len(ENDPOINT_BOOK_FIELDS)
        ):
            raise ValueError("endpoint resident pools disagree with the manifest")
    if any(pool.dim < 1 for pool in pools):
        raise ValueError("every resident pool must have a block dimension")
    if any(int(pool.shape[0]) != plan.num_pool_blocks for pool in pools):
        raise ValueError("resident pool extent disagrees with RowPlan authority")
    if any(pool.device != device for pool in pools):
        raise ValueError("every resident pool must share the compute device")
    if resident.book.dtype != torch.int32:
        raise ValueError("the book pool must use int32")
    if resident.frontend_counter.dtype != torch.int64:
        raise ValueError("frontend counters must use int64")
    policy = getattr(core, "policy", None)
    channel_dtype = (
        torch.float32 if policy is None else policy.dtype_for("attention_cache")
    )
    time_dtype = torch.float32 if policy is None else policy.dtype_for("conv_state")
    if (
        any(pool.dtype != channel_dtype for pool in resident.channel)
        or any(pool.dtype != channel_dtype for pool in resident.key)
        or any(pool.dtype != channel_dtype for pool in resident.value)
        or any(pool.dtype != torch.int32 for pool in resident.head)
        or any(pool.dtype != time_dtype for pool in resident.time)
        or any(pool.dtype != torch.int32 for pool in resident.length)
        or resident.h.dtype != torch.float32
        or resident.c.dtype != torch.float32
        or resident.frontend_raw.dtype != torch.float32
        or resident.frontend_mel.dtype != torch.float32
    ):
        raise ValueError("resident pool dtypes disagree with the state manifest")
    if (
        resident.frontend_raw.dim != 2
        or resident.frontend_mel.dim != 3
        or resident.frontend_counter.dim != 2
        or resident.frontend_counter.shape[1] != 8
        or resident.h.dim != 3
        or resident.c.dim != 3
        or resident.h.shape != resident.c.shape
        or resident.h.dtype != resident.c.dtype
    ):
        raise ValueError("frontend/predictor resident pool geometry is invalid")
    layer_count = len(core.encoder.layers)
    # One window family: the channel pools, or the projected window's key,
    # value and head pools (``experimental_encoder_window_state``).
    projected = bool(resident.key)
    window_pools = resident.key if projected else resident.channel
    if (projected and resident.channel) or not (
        len(window_pools)
        == len(resident.time)
        == len(resident.length)
        == layer_count
    ) or (
        projected
        and not (
            len(resident.key) == len(resident.value)
            and len(resident.head) in (0, len(resident.key))
        )
    ):
        raise ValueError("encoder state pool counts disagree with model layers")
    if (
        any(pool.dim != 3 for pool in resident.channel)
        or any(pool.dim != 3 for pool in resident.key)
        or any(pool.dim != 3 for pool in resident.value)
        or any(pool.dim != 2 or pool.shape[1] != 1 for pool in resident.head)
        or any(pool.dim != 3 for pool in resident.time)
        or any(pool.dim != 2 or pool.shape[1] != 1 for pool in resident.length)
    ):
        raise ValueError("encoder resident pool geometry is invalid")
    if projected:
        capacity = int(resident.key[0].shape[1])
        if any(
            pool.shape[1:] != resident.key[0].shape[1:]
            for pool in (*resident.key, *resident.value)
        ):
            raise ValueError("projected window pools disagree in geometry")
        if max(window_frame_counts()) > capacity:
            raise ValueError(
                "the projected window requires every geometry's valid frame "
                f"count to be at most its {capacity} slots"
            )

    # Resolve ALL buckets from CPU authority before the first resident read.
    unresolved: list[tuple[int, torch.Tensor, int, int]] = []
    for geometry in range(len(lookaheads)):
        positions = (plan.is_chunk & (plan.geometry_id == geometry)).nonzero(
            as_tuple=True
        )[0]
        if int(positions.numel()):
            deadline = int(plan.ready_deadline_ns.index_select(0, positions).min())
            unresolved.append((geometry, positions, deadline, int(positions[0])))
    order_rank = {int(g): i for i, g in enumerate(geometry_order or ())}
    unresolved.sort(
        key=lambda item: (order_rank.get(item[0], len(order_rank)), item[2], item[0])
    )
    ready = len(unresolved)
    buckets: list[PreparedBucket] = []
    for geometry, positions, _, _ in unresolved:
        live = int(positions.numel())
        if (lookaheads[geometry] + 1) * MAX_SYMBOLS_PER_STEP + int(
            endpoint_enabled
        ) > cap:
            raise ValueError(
                f"geometry {geometry}'s legal burst bound exceeds the row bound {cap}"
            )
        resolved = decode_resolver(
            DecodeRequest(
                geometry=geometry,
                execution_batch_size=live,
                graph_covers_decode=graph_covers_decode,
                ready_decode_buckets=ready,
                execution_tier_limit=plan.execution_tier,
                memory_profile=memory_profile,
            )
        )
        if not isinstance(resolved, ResolvedDecode) or not callable(resolved.decode_fn):
            raise ValueError("decode resolver returned an invalid binding")
        transition: Callable[..., ChunkBucketResult] = (
            advance_chunk_bucket if bucket_transition is None else bucket_transition
        )
        buckets.append(PreparedBucket(geometry, positions, resolved, transition))

    # PORT-OBS-008 (amended): one (cadence_ms, rows) entry per executed
    # nonempty CHUNK geometry bucket, unconditionally — CPU-only (``live``
    # above is already a plain int, no device sync; ``cadence_labels`` is
    # a python list index, not a tensor read), independent of ``capture``
    # or export being enabled. ``buckets`` is exactly the executed set
    # (the body processes every entry; nothing filters it further).
    # Cadence is resolved HERE, at the manifest-table authority, so every
    # downstream consumer (metrics, orchestrator) stays model-agnostic.
    cadence_labels = list(CADENCES)
    _stage_batch_stats(
        [
            (cadence_labels[b.geometry].removesuffix("ms"), int(b.positions.numel()))
            for b in buckets
        ]
    )

    endpoint_window_cpu = (
        plan.endpoint_window
        if plan.endpoint_window.numel()
        else torch.zeros(n_real, dtype=torch.int64)
    )
    endpoint_min_blank_cpu = (
        plan.endpoint_min_blank
        if plan.endpoint_min_blank.numel()
        else torch.zeros(n_real, dtype=torch.int64)
    )
    endpoint_mask_cpu = (
        plan.endpoint_mask
        if plan.endpoint_mask.numel()
        else torch.zeros(n_real, dtype=torch.int64)
    )
    # Every row's policy is one that admission produces (REG-STATE-020):
    # disabled (0, 0, 0), or a window T in 1..64 with its host-computed K and
    # mask (PORT-SEG-002), checked against the host tables in one comparison.
    if not bool(
        valid_policy_columns(
            endpoint_window_cpu, endpoint_min_blank_cpu, endpoint_mask_cpu
        ).all()
    ):
        raise ValueError("endpoint policy is outside the admitted vocabulary")

    # Every row's initial book row from plan authority; the body selects it
    # for fresh rows only (TXG-MASK-001), so its shape never depends on the
    # fresh count (TXG-TXN-004).
    initial_book = torch.zeros(n_real, 7, dtype=torch.int64)
    initial_book[:, QUEUE_LAST_LABEL] = blank
    initial_book[:, QUEUE_PROMPT] = plan.prompt_index
    initial_book[:, BOOK_GEOMETRY] = plan.geometry_id
    planned_rejection = (
        plan.planned_rejection
        if plan.planned_rejection.numel()
        else torch.zeros(n_real, dtype=torch.bool)
    )
    label_confidence = (
        plan.label_confidence
        if plan.label_confidence.numel()
        else torch.zeros(n_real, dtype=torch.bool)
    )
    return PreparedRows(
        plan=plan,
        rows=n_real,
        hidden=hidden,
        device=device,
        row_bound=cap,
        endpoint_enabled=endpoint_enabled,
        composed_indices=idx_cpu,
        is_chunk=plan.is_chunk,
        is_fresh=plan.is_fresh,
        planned_rejection=planned_rejection,
        label_confidence=label_confidence,
        initial_book=initial_book,
        geometry=plan.geometry_id,
        admitted_prompt=plan.prompt_index,
        prior_prompt=torch.tensor(
            [binding.prior_prompt_index for binding in plan.bindings],
            dtype=torch.int64,
        ),
        # Build the per-geometry cadence table on the HOST and index it by
        # the CPU RowPlan geometry authority; the upload then stages the
        # per-row result — never ``torch.tensor(list, device=cuda)``, which
        # is a synchronizing host→device construction on the per-turn hot
        # path (the full-turn probe's sync tripwire named exactly this call).
        cadence_frames=torch.tensor(
            [8 * (lookahead + 1) for lookahead in lookaheads],
            dtype=torch.int64,
        ).index_select(0, plan.geometry_id),
        endpoint_window=endpoint_window_cpu,
        endpoint_min_blank=endpoint_min_blank_cpu,
        endpoint_mask=endpoint_mask_cpu,
        buckets=tuple(buckets),
        chunk_all=(
            torch.cat([b.positions for b in buckets])
            if buckets
            else torch.zeros(0, dtype=torch.long)
        ),
    )


# @spec TXG-TXN-002, TXG-TXN-003, TXG-TXN-004, TXG-TXN-005, TXG-TXN-010,
# @spec TXG-MASK-001, TXG-MASK-002, TXG-MASK-006, TXG-MASK-007, REG-RING-004
# @spec REG-FAIL-001, REG-FAIL-002, REG-STATE-008
def model_rows_body(
    core: NemotronASRCore,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    prepared: PreparedRows,
    vectors: RowVectors,
    *,
    channel_pools: list[torch.Tensor],
    time_pools: list[torch.Tensor],
    len_pools: list[torch.Tensor],
    h_pool: torch.Tensor,
    c_pool: torch.Tensor,
    book_pool: torch.Tensor,
    frontend_raw_pool: torch.Tensor,
    frontend_mel_pool: torch.Tensor,
    frontend_counter_pool: torch.Tensor,
    endpoint_book_pool: torch.Tensor | None = None,
    eou_token_id: int | None = None,
    encoder_transition: EncoderTransition | None = None,
    placeholder_id: int,
    key_pools: Sequence[torch.Tensor] = (),
    value_pools: Sequence[torch.Tensor] = (),
    head_pools: Sequence[torch.Tensor] = (),
) -> BodyResult:
    """Phase 2 of :func:`advance_model_rows` (device only).

    Every row applies one unit (Input-driven streams, One row kind). The
    body gathers every row's state, a fresh row's zero-initial tensors from
    the null page and its book row through ``where(is_fresh, initial,
    gathered)`` (TXG-MASK-001), while every scatter names the row's own
    block; composes the planned-rejection, failure-mark, carrier-token,
    identity and invariant statuses as elementwise selects on device masks;
    runs the prepared CHUNK buckets (frontend, encoder, decode,
    endpointing); and returns each row's labels, per-label values, label
    count and status at its step position, with the complete scatter plan,
    validated before any scatter. It reads host inputs only as the device
    tensors in ``vectors`` and stages nothing. Row ``i`` reads only
    ``input_ids[i]``, ``inputs_embeds[i]`` and binding ``i``, and writes only
    output row ``i`` (TXG-TXN-010).

    The carrier check runs here, on the device: core keeps no host copy of a
    later input's token, so a row the host planned as a unit row whose
    scheduled token is not the stream carrier gets ``ROW_STATUS_ROLE_MISMATCH``
    and fails alone. A failed row commits no state and emits no label; it
    writes its status into its page's failure mark, never into block 0, so
    every later row of its stream fails here too (Input-driven streams,
    Failure).

    Projected window (``key_pools`` etc. nonempty): each row's staged keys
    and values are its ring read in logical order from the page it gathers
    (the null page for a fresh row), dead columns zero; its commit stores
    only its new valid frames (the slot scatter), its advanced head and its
    valid count, all under the same row status as every other descriptor.
    """
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        CADENCES,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.rnnt import (
        BOOK_GEOMETRY,
        QUEUE_LAST_LABEL,
        QUEUE_PROMPT,
    )

    plan = prepared.plan
    n_real = prepared.rows
    hidden = prepared.hidden
    device = prepared.device
    bound = prepared.row_bound
    endpoint_enabled = prepared.endpoint_enabled
    lookaheads = [right for (_, right) in CADENCES.values()]
    hop = int(core.featurizer.hop_length)
    blank = int(core.blank_id)

    # ---- gather every row's state, fresh rows from the initial state ----
    didx = vectors.composed_indices
    is_fresh_dev = vectors.is_fresh
    gidx = _initial_state_index(didx, is_fresh_dev, plan.null_block_id)
    gathered_book = torch.where(
        is_fresh_dev.unsqueeze(1),
        vectors.initial_book.to(book_pool.dtype),
        book_pool.index_select(0, didx),
    )
    counters_small = frontend_counter_pool.index_select(0, gidx)
    endpoint_book: torch.Tensor | None = None
    endpoint_row: torch.Tensor | None = None
    if endpoint_enabled:
        assert endpoint_book_pool is not None
        assert vectors.endpoint_window is not None
        # A row without a policy (T = 0) neither reads nor writes its
        # endpoint book: its gather reads the null page and its scatter is
        # skipped below, with every shape fixed (PORT-SEG-002).
        endpoint_row = vectors.endpoint_window != 0
        endpoint_book = endpoint_book_pool.index_select(
            0,
            _endpoint_gather_index(
                vectors.endpoint_window, gidx, int(plan.null_block_id)
            ),
        )

    # ---- device status composition ----
    is_chunk_dev = vectors.is_chunk
    planned_dev = vectors.planned_rejection
    plan_geom_dev = vectors.geometry
    admitted_prompt_dev = vectors.admitted_prompt
    prior_prompt_dev = vectors.prior_prompt
    ids_dev = input_ids.long()
    last = gathered_book[:, QUEUE_LAST_LABEL].long()
    mark = gathered_book[:, BOOK_FAILURE_MARK]
    counter_bad = _counter_invariant_rows(
        counters_small,
        raw_tail_capacity=int(frontend_raw_pool.shape[1]),
        mel_tail_capacity=int(frontend_mel_pool.shape[2]),
        hop_length=hop,
        cadence_frames=vectors.cadence_frames,
    )
    status = torch.zeros(n_real, dtype=torch.int32, device=device)
    # A planning-failed row is rejected by its own bit (TXG-MASK-006).
    status |= planned_dev.to(torch.int32) * ROW_STATUS_PLANNED_REJECTION
    # The carrier check: a unit row's scheduled token must be the stream
    # carrier; a row the host did not plan as a unit row is planning-failed.
    status |= (is_chunk_dev & (ids_dev != int(placeholder_id))).to(
        torch.int32
    ) * ROW_STATUS_ROLE_MISMATCH
    status |= ((~is_chunk_dev) & (~planned_dev)).to(
        torch.int32
    ) * ROW_STATUS_SESSION_PROTOCOL
    # The stream's failure mark (a fresh row reads its initial book's 0).
    status |= (mark != 0).to(torch.int32) * ROW_STATUS_STREAM_FAILED
    status |= (gathered_book[:, BOOK_GEOMETRY].long() != plan_geom_dev).to(
        torch.int32
    ) * ROW_STATUS_BOOK_IDENTITY
    status |= (gathered_book[:, QUEUE_PROMPT].long() != prior_prompt_dev).to(
        torch.int32
    ) * ROW_STATUS_BOOK_IDENTITY
    book_bad = (last < 0) | (last > blank)
    status |= (book_bad | counter_bad).to(torch.int32) * ROW_STATUS_BOOK_INVARIANT
    # A planning-failed row's status is its planned-rejection bit alone
    # (TXG-MASK-006), whatever its page holds: the value the transaction
    # graphs' rejected-row select and the all-failed bypass write.
    status = torch.where(
        planned_dev, torch.full_like(status, ROW_STATUS_PLANNED_REJECTION), status
    )
    # Safe substitution: a corrupt book's last label never reaches the
    # predictor embedding.
    safe_last = torch.where(
        book_bad | counter_bad,
        torch.full_like(last, blank),
        last.clamp(0, blank),
    )
    book = gathered_book.clone()

    out_labels = torch.zeros(n_real, bound, dtype=torch.int64, device=device)
    out_values = torch.zeros(
        n_real, bound, len(TOKEN_VALUE_NAMES), dtype=torch.float32, device=device
    )
    out_counts = torch.zeros(n_real, dtype=torch.int32, device=device)
    # Each over-bound row's count (REG-FAIL-005), 0 for every other row.
    out_over = torch.zeros(n_real, dtype=torch.int32, device=device)

    # ---- deadline-ordered buckets → initial-state gather → transition ----
    executed: list[dict[str, Any]] = []
    for prepared_bucket, rows_dev in zip(
        prepared.buckets, vectors.bucket_rows, strict=True
    ):
        g = prepared_bucket.geometry
        resolved = prepared_bucket.resolved
        blocks_dev = didx.index_select(0, rows_dev)
        gather_bucket = gidx.index_select(0, rows_dev)
        cadence = 8 * (lookaheads[g] + 1)
        s_g = cadence * hop
        if ENVELOPE_HEADER_SLOTS + s_g > hidden:
            raise ValueError(
                f"carrier width {hidden} cannot hold geometry {g}'s {s_g}-sample "
                "cadence"
            )
        env = inputs_embeds.index_select(0, rows_dev)
        adm_prompt_b = admitted_prompt_dev.index_select(0, rows_dev)
        incoming = status.index_select(0, rows_dev)
        window_valid = [pool.index_select(0, gather_bucket) for pool in len_pools]
        projected_window: dict[str, Any] = {}
        if key_pools and not head_pools:
            # The shift layout: the planes are in logical order on the page
            # (a fresh row gathers the null page: zeros) and no permutation
            # or scratch is needed.
            projected_window = dict(
                key=[pool.index_select(0, gather_bucket) for pool in key_pools],
                value=[pool.index_select(0, gather_bucket) for pool in value_pools],
            )
        elif key_pools:
            # The projected window: layer 0's pre-step head and valid count
            # index every layer's ring (one advance for all layers).
            rows_b = int(rows_dev.shape[0])
            capacity = int(key_pools[0].shape[1])
            stored = lookaheads[g] + 1
            head0 = head_pools[0].index_select(0, gather_bucket).reshape(-1)
            slot, live = _window_ring_index(head0, window_valid[0], capacity)

            def scratch(pool: torch.Tensor) -> torch.Tensor:
                return torch.empty(
                    (rows_b, stored, int(pool.shape[2])),
                    dtype=pool.dtype,
                    device=device,
                )

            projected_window = dict(
                key=[
                    _gather_window_plane(pool, gather_bucket, slot, live)
                    for pool in key_pools
                ],
                value=[
                    _gather_window_plane(pool, gather_bucket, slot, live)
                    for pool in value_pools
                ],
                new_key=[scratch(pool) for pool in key_pools],
                new_value=[scratch(pool) for pool in value_pools],
                count=torch.zeros(rows_b, dtype=torch.int64, device=device),
                head=[head0],
            )
        state = SessionStateBatch(
            raw_tail=frontend_raw_pool.index_select(0, gather_bucket),
            mel_tail=frontend_mel_pool.index_select(0, gather_bucket),
            frontend_counters=counters_small.index_select(0, rows_dev),
            channel=[pool.index_select(0, gather_bucket) for pool in channel_pools],
            window_valid=window_valid,
            time=[pool.index_select(0, gather_bucket) for pool in time_pools],
            h=h_pool.index_select(0, gather_bucket),
            c=c_pool.index_select(0, gather_bucket),
            last_label=safe_last.index_select(0, rows_dev),
            **projected_window,
        )
        bucket = prepared_bucket.transition(
            core,
            env,
            state,
            geometry=g,
            admitted_prompt=adm_prompt_b,
            incoming_status=incoming,
            queue_capacity=bound,
            decode_fn=resolved.decode_fn,
            encoder_transition=encoder_transition,
            capture=False,
            capture_geometry=None,
        )
        if not isinstance(bucket, ChunkBucketResult):
            raise TypeError("bucket transition must return ChunkBucketResult")
        batch, result = bucket.batch, bucket.result
        _validate_result_structure(
            result,
            rows=int(rows_dev.shape[0]),
            device=device,
            capture=False,
            expected_capture=None,
        )
        for predicate in (bucket.counter_invariant_bad, bucket.counter_delta_bad):
            if (
                predicate.shape != (rows_dev.shape[0],)
                or predicate.dtype != torch.bool
                or predicate.device != device
            ):
                raise ValueError(
                    "bucket counter predicates differ from the row contract"
                )
        if endpoint_enabled:
            from vllm_nemotron_asr_streaming.nemotron_asr.endpointing import (
                observe_chunk_tensors,
            )

            if (
                result.frame_emission_counts is None
                or result.frame_valid_lengths is None
            ):
                raise ValueError(
                    "selected decode arm does not expose frame-aligned endpoint symbols"
                )
            assert endpoint_book is not None
            assert eou_token_id is not None
            assert vectors.endpoint_window is not None
            assert vectors.endpoint_min_blank is not None
            assert vectors.endpoint_mask is not None
            endpoint_transition = observe_chunk_tensors(
                book=endpoint_book.index_select(0, rows_dev),
                frame_emission_counts=result.frame_emission_counts,
                valid_frame_lengths=result.frame_valid_lengths,
                token_ids=result.token_ids,
                token_lengths=result.token_lengths,
                token_values=result.token_values,
                final_tail=batch.final_tail.to(device),
                window_frames=vectors.endpoint_window.index_select(0, rows_dev),
                min_blank_frames=vectors.endpoint_min_blank.index_select(0, rows_dev),
                mask=vectors.endpoint_mask.index_select(0, rows_dev),
                policy_table=core.endpoint_policy_table,
                punctuation_table=core.endpoint_punctuation_table,
                eou_token_id=int(eou_token_id),
                row_clean=result.row_status == 0,
            )
            assert result.row_status is not None
            endpoint_status = result.row_status | (
                endpoint_transition.overflow.to(torch.int32)
                * ROW_STATUS_DECODE_INVARIANT
            )
            result = AdvanceResult(
                token_ids=endpoint_transition.token_ids,
                token_lengths=endpoint_transition.token_lengths,
                row_status=endpoint_status,
                token_values=endpoint_transition.token_values,
            )
            endpoint_book.index_copy_(0, rows_dev, endpoint_transition.book)
        assert result.row_status is not None
        rs = result.row_status
        # Endpoint overflow changes the clean-row mask; apply delta failures
        # after it.
        bucket_counter_bad = bucket.counter_invariant_bad | (
            (rs == 0) & bucket.counter_delta_bad
        )
        rs = rs | bucket_counter_bad.to(torch.int32) * ROW_STATUS_BOOK_INVARIANT
        status.index_copy_(0, rows_dev, rs)
        # The transition's advanced last label and the admitted prompt go into
        # the book scratch; the final select keeps a failed row's old book.
        brows = book.index_select(0, rows_dev)
        brows[:, QUEUE_LAST_LABEL] = state.last_label.to(brows.dtype)
        brows[:, QUEUE_PROMPT] = adm_prompt_b.to(brows.dtype)
        book.index_copy_(0, rows_dev, brows)
        # Each row's labels and values at its step position (Output ring). A
        # clean row's count is at most the row bound, so its labels lie in
        # the first ``bound`` columns; a row with more is an over-bound row,
        # which reports its count and no label (REG-FAIL-005).
        width = min(int(result.token_ids.shape[1]), bound)
        rows_b = int(rows_dev.shape[0])
        labels_b = torch.zeros(rows_b, bound, dtype=torch.int64, device=device)
        labels_b[:, :width] = result.token_ids[:, :width].to(torch.int64)
        out_labels.index_copy_(0, rows_dev, labels_b)
        out_counts.index_copy_(0, rows_dev, result.token_lengths.to(torch.int32))
        if bucket.over_bound_counts is not None:
            out_over.index_copy_(0, rows_dev, bucket.over_bound_counts.to(torch.int32))
        if result.token_values is not None:
            values_b = torch.zeros(
                rows_b,
                bound,
                len(TOKEN_VALUE_NAMES),
                dtype=torch.float32,
                device=device,
            )
            values_b[:, :width] = result.token_values[:, :width].to(torch.float32)
            out_values.index_copy_(0, rows_dev, values_b)
        executed.append(
            {"rows_dev": rows_dev, "blocks_dev": blocks_dev, "state": state}
        )

    # ---- the rows' outputs: a failed row reports no label ----
    # An over-bound row fails (its status carries the burst overflow) and
    # reports its count above the row bound, unclamped: core's runner derives
    # the invalid-count flag from it, zeroes it and ends the stream with
    # ``row_bound_exceeded`` (REG-FAIL-005). Every other failed row reports 0.
    over_bound = out_over > bound
    status |= over_bound.to(torch.int32) * ROW_STATUS_BURST_OVERFLOW
    failed = status != 0
    out_counts = torch.where(
        over_bound,
        out_over,
        torch.where(failed, torch.zeros_like(out_counts), out_counts),
    )
    out_labels.masked_fill_(failed.unsqueeze(1), 0)
    out_values.masked_fill_(failed.reshape(-1, 1, 1), 0.0)
    # The confidence column only for a row whose stream opted in.
    out_values[:, :, 0] = torch.where(
        vectors.label_confidence.unsqueeze(1),
        out_values[:, :, 0],
        torch.zeros_like(out_values[:, :, 0]),
    )

    # ---- the scatter plan ----
    scatter_ops: list[_ScatterDescriptor] = []
    slot_ops: list[_SlotScatterDescriptor] = []
    for ex in executed:
        rows_dev = ex["rows_dev"]
        blocks = ex["blocks_dev"]
        st = ex["state"]
        bucket_status = status.index_select(0, rows_dev)
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = [
            (frontend_raw_pool, st.raw_tail),
            (frontend_mel_pool, st.mel_tail),
            (frontend_counter_pool, st.frontend_counters),
            (h_pool, st.h),
            (c_pool, st.c),
        ]
        pairs += list(zip(channel_pools, st.channel, strict=True))
        if st.key is not None and st.new_key is None:
            # The shift layout: the advanced planes, committed whole.
            assert st.value is not None
            pairs += list(zip(key_pools, st.key, strict=True))
            pairs += list(zip(value_pools, st.value, strict=True))
        elif st.key is not None:
            assert st.value is not None and st.count is not None
            assert st.new_key is not None and st.new_value is not None
            assert st.head is not None
            # The ring advance (I1): every layer stores the same next head,
            # computed from layer 0's pre-step head and the encoder's count.
            head0 = st.head[0]
            capacity = int(key_pools[0].shape[1])
            # The count is at most the frames the step stored; the clamp keeps
            # a violation from advancing the head past them (device only).
            count32 = st.count.to(torch.int32).clamp(
                min=0, max=int(st.new_key[0].shape[1])
            )
            head_next = (
                ((head0 + count32) % capacity).to(torch.int32).reshape(-1, 1)
            )
            pairs += [(pool, head_next) for pool in head_pools]
            for pools_, planes in (
                (key_pools, st.new_key),
                (value_pools, st.new_value),
            ):
                for pool, plane in zip(pools_, planes, strict=True):
                    slot_ops.append(
                        _SlotScatterDescriptor(
                            pool, plane, blocks, head0, count32, bucket_status
                        )
                    )
        pairs += list(zip(time_pools, st.time, strict=True))
        pairs += list(zip(len_pools, st.window_valid, strict=True))
        for pool, scratch in pairs:
            scatter_ops.append(_ScatterDescriptor(pool, scratch, blocks, bucket_status))
    # The book: a clean row stores its advanced book; a row that failed on
    # the device stores its prior book with the failure mark set to its
    # status, so every later row of its stream fails (REG-FAIL-002). A fresh
    # row's prior book is its initialized page (zeros, the blank last label),
    # not the admitted book it would have started from. A row that failed at
    # planning needs no mark (REG-FAIL-003) and stores nothing, and no row
    # stores to the null page (block 0).
    initialized_book = torch.zeros_like(gathered_book)
    initialized_book[:, QUEUE_LAST_LABEL] = vectors.initial_book[
        :, QUEUE_LAST_LABEL
    ].to(initialized_book.dtype)
    marked_book = torch.where(
        is_fresh_dev.unsqueeze(1), initialized_book, gathered_book
    ).clone()
    marked_book[:, BOOK_FAILURE_MARK] = status.to(marked_book.dtype)
    final_book = torch.where(failed.unsqueeze(1), marked_book, book).contiguous()
    book_skip = (didx == int(plan.null_block_id)) | planned_dev.bool()
    book_skip = book_skip.to(torch.int32).contiguous()
    scatter_ops.append(_ScatterDescriptor(book_pool, final_book, didx, book_skip))
    if endpoint_enabled:
        assert endpoint_book_pool is not None
        assert endpoint_book is not None
        assert endpoint_row is not None
        # A failed row and a row without a policy store no endpoint book, and
        # nothing is ever stored to the null page that disabled rows gather.
        endpoint_skip = (
            ((status != 0) | ~endpoint_row | (didx == int(plan.null_block_id)))
            .to(torch.int32)
            .contiguous()
        )
        scatter_ops.append(
            _ScatterDescriptor(endpoint_book_pool, endpoint_book, didx, endpoint_skip)
        )
    # Complete-plan validation: no descriptor launches before every later
    # descriptor is known good.
    for op in scatter_ops:
        validate_masked_page_scatter(op.pool, op.scratch, op.blocks, op.row_status)
    for slot_op in slot_ops:
        validate_masked_slot_scatter(
            slot_op.pool,
            slot_op.scratch,
            slot_op.blocks,
            slot_op.head,
            slot_op.count,
            slot_op.row_status,
        )
    return BodyResult(
        status=status,
        labels=out_labels,
        values=out_values,
        counts=out_counts,
        scatters=tuple(scatter_ops),
        slot_scatters=tuple(slot_ops),
    )


def execute_body_scatters(body: BodyResult) -> None:
    """The body's prevalidated commit: its page scatters, then its slot
    scatters, each with its own executor (both commit loops call this)."""
    for op in body.scatters:
        execute_masked_page_scatter_(op.pool, op.scratch, op.blocks, op.row_status)
    for slot_op in body.slot_scatters:
        execute_masked_slot_scatter_(
            slot_op.pool,
            slot_op.scratch,
            slot_op.blocks,
            slot_op.head,
            slot_op.count,
            slot_op.row_status,
        )


# @spec TXG-TXN-008, REG-RING-004
def commit_model_rows(body: BodyResult, *, output: RingSlot | None = None) -> None:
    """Phase 3 of :func:`advance_model_rows`: the prevalidated predicated
    scatters, then the rows' outputs into ``output``, the step's output ring
    slot, at the rows' step positions (``None`` writes no slot: the memory
    profile)."""
    with phase("port.scatter"):
        execute_body_scatters(body)
    if output is None:
        return
    rows = int(body.status.shape[0])
    if rows > output.rows:
        raise ValueError(
            f"a step of {rows} rows exceeds the output slot's {output.rows} rows"
        )
    output.labels[:rows].copy_(body.labels)
    output.values[:rows].copy_(body.values)
    output.num_sampled[:rows].copy_(body.counts)
    output.failed[:rows].copy_(body.status != 0)
    output.status[:rows].copy_(body.status)


def write_rejected_rows(output: RingSlot, rows: int) -> None:
    """The output of a step whose ``rows`` rows all failed at planning: each
    row reports no label, its failure flag and the planned-rejection status
    (TXG-FAIL-009)."""
    if rows > output.rows:
        raise ValueError(
            f"a step of {rows} rows exceeds the output slot's {output.rows} rows"
        )
    output.labels[:rows].zero_()
    output.values[:rows].zero_()
    output.num_sampled[:rows].zero_()
    output.failed[:rows].fill_(True)
    output.status[:rows].fill_(ROW_STATUS_PLANNED_REJECTION)


# @spec PORT-ADV-003, PORT-ADV-004, PORT-LID-003, PORT-PERF-001,
# @spec PORT-PERF-004, PORT-STATE-007, PORT-STATE-008, TXG-TXN-006, TXG-TXN-007
def advance_model_rows(
    core: NemotronASRCore,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    plan: RowPlan,
    *,
    channel_pools: list[torch.Tensor],
    time_pools: list[torch.Tensor],
    len_pools: list[torch.Tensor],
    h_pool: torch.Tensor,
    c_pool: torch.Tensor,
    book_pool: torch.Tensor,
    frontend_raw_pool: torch.Tensor,
    frontend_mel_pool: torch.Tensor,
    frontend_counter_pool: torch.Tensor,
    endpoint_book_pool: torch.Tensor | None = None,
    eou_token_id: int | None = None,
    decode_resolver: DecodeResolver,
    encoder_transition: EncoderTransition | None = None,
    bucket_transition: Callable[..., ChunkBucketResult] | None = None,
    placeholder_id: int,
    row_bound: int,
    output: RingSlot | None = None,
    graph_covers_decode: bool = False,
    memory_profile: bool = False,
    staging: HostStaging | None = None,
    geometry_order: Sequence[int] | None = None,
    key_pools: Sequence[torch.Tensor] = (),
    value_pools: Sequence[torch.Tensor] = (),
    head_pools: Sequence[torch.Tensor] = (),
) -> BodyResult:
    """The one shared outer transaction (PORT-ADV-003) of an input-driven
    step: every row applies one unit.

    It runs three phases over the whole row plan, each a module-level
    function looked up at call time (TXG-TXN-006): :func:`prepare_model_rows`
    (host only), then the upload of its host vectors through ``staging``,
    then :func:`model_rows_body` (device only) and :func:`commit_model_rows`,
    which scatters the clean rows' state and the failed rows' failure marks
    and writes every row's outputs into ``output``, the step's output ring
    slot (Input-driven streams, Output ring).

    Suppression (PORT-STATE-008): any structural defect fails the whole call
    before a read; an expected per-row defect resolves to a device status bit
    and a masked no-op that reports no label. A row whose decode reports more
    labels than ``row_bound`` fails and reports that count, unclamped, in its
    output slot row (REG-FAIL-005).

    Returns the body's result (status, labels, values and counts at the rows'
    step positions), already written into ``output``.
    """
    prepared = prepare_model_rows(
        core,
        input_ids,
        inputs_embeds,
        plan,
        resident=resident_layout(
            channel_pools=channel_pools,
            time_pools=time_pools,
            len_pools=len_pools,
            h_pool=h_pool,
            c_pool=c_pool,
            book_pool=book_pool,
            frontend_raw_pool=frontend_raw_pool,
            frontend_mel_pool=frontend_mel_pool,
            frontend_counter_pool=frontend_counter_pool,
            endpoint_book_pool=endpoint_book_pool,
            key_pools=key_pools,
            value_pools=value_pools,
            head_pools=head_pools,
        ),
        decode_resolver=decode_resolver,
        eou_token_id=eou_token_id,
        encoder_transition=encoder_transition,
        bucket_transition=bucket_transition,
        row_bound=row_bound,
        graph_covers_decode=graph_covers_decode,
        memory_profile=memory_profile,
        geometry_order=geometry_order,
    )

    # ---- upload the prepared host vectors (the body stages nothing) ----
    device = prepared.device
    if staging is not None:
        # REG-STAGE-002: this step's own buffer set, reused only after its
        # earlier copies completed.
        staging.begin_step()

    def _stage(slot_name: str, cpu_tensor: torch.Tensor) -> torch.Tensor:
        """Route one once-per-call vector through ``staging`` when given,
        else the un-pooled :func:`_h2d` path."""
        if staging is not None:
            return staging.stage(slot_name, cpu_tensor, device)
        return _h2d(cpu_tensor, device)

    # The step's buffer set is fenced even when staging raises: end_step
    # records the event behind whatever copies were issued (REG-STAGE-002).
    try:
        endpoint_on = prepared.endpoint_enabled
        vectors = RowVectors(
            composed_indices=_stage("composed_indices", prepared.composed_indices),
            is_chunk=_stage("is_chunk", prepared.is_chunk),
            is_fresh=_stage("is_fresh", prepared.is_fresh),
            planned_rejection=_stage("planned_rejection", prepared.planned_rejection),
            label_confidence=_stage("label_confidence", prepared.label_confidence),
            initial_book=_stage("fresh_init_book", prepared.initial_book),
            geometry=_stage("geometry", prepared.geometry),
            admitted_prompt=_stage("admitted_prompt", prepared.admitted_prompt),
            prior_prompt=_stage("prior_prompt", prepared.prior_prompt),
            cadence_frames=_stage("cadence_frames", prepared.cadence_frames),
            # Routed through ``staging`` by geometry: each geometry resolves at
            # most once per call, so its dedicated buffer's non-blocking copy is
            # never overwritten by a later bucket in this call.
            bucket_rows=tuple(
                staging.stage_bucket(b.geometry, b.positions, device)
                if staging is not None
                else _h2d(b.positions, device)
                for b in prepared.buckets
            ),
            chunk_all=_stage("chunk_all", prepared.chunk_all),
            endpoint_window=(
                _stage("endpoint_window", prepared.endpoint_window)
                if endpoint_on
                else None
            ),
            endpoint_min_blank=(
                _stage("endpoint_min_blank", prepared.endpoint_min_blank)
                if endpoint_on
                else None
            ),
            endpoint_mask=(
                _stage("endpoint_mask", prepared.endpoint_mask) if endpoint_on else None
            ),
        )
    finally:
        if staging is not None:
            staging.end_step(device)
    body = model_rows_body(
        core,
        input_ids,
        inputs_embeds,
        prepared,
        vectors,
        channel_pools=channel_pools,
        time_pools=time_pools,
        len_pools=len_pools,
        h_pool=h_pool,
        c_pool=c_pool,
        book_pool=book_pool,
        frontend_raw_pool=frontend_raw_pool,
        frontend_mel_pool=frontend_mel_pool,
        frontend_counter_pool=frontend_counter_pool,
        endpoint_book_pool=endpoint_book_pool,
        eou_token_id=eou_token_id,
        encoder_transition=encoder_transition,
        placeholder_id=placeholder_id,
        key_pools=key_pools,
        value_pools=value_pools,
        head_pools=head_pools,
    )
    commit_model_rows(body, output=output)
    return body
