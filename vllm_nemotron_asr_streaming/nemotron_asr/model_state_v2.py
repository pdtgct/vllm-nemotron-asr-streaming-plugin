# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MRv2 projection of the state layer's views into Nemotron transactions.

The state is one ``MambaSpec`` page per request (``state_layer``), allocated
by core's ``MambaManager``. The model serves a stream as an input-driven
stream (``persistent_state_stream_mode = "input_driven"``): core adds the
stream once, with its first input, and delivers every later input to the same
row with no model-state call, replacing the row's tokens with the compacted
layout (the frontier token, then the input) and its features with the
input's. Each scheduled row applies one unit.

Per stream the model state records, at ``add_request``, the slot
(``block_ids[0][0]``), the ``NewRequestData`` and an admission generation; a
row is fresh when its ``num_computed_tokens`` is 0 (the Mamba builder's
``has_initial_states_p``), and a fresh row's page is initialized before the
forward. A dummy step is a step with a row ``add_request`` never recorded;
the profiling dummy step is a dummy step with no ``prepare_attn`` call before
``prepare_inputs``.

A row whose request causes a planning fault (a first input not shaped as the
model's processor builds it, which ``add_request`` records; a later input
that is not one unit; more than one scheduled token; a malformed envelope or
endpoint policy) fails alone at planning, before core's encoder path reads
it; ``postprocess_state`` records it, and core ends the request through
``take_failed_requests``. A row that fails on the device sets its failure
flag in the step's output slot. A violation of core's model-state contract
raises.

Each real step writes its rows' outputs into one slot of the output ring
(``output_ring``), taken at ``prepare_inputs``; the model's sampler returns
views of that slot to core.

The model owns every graph it runs: core's runner captures no graph over its
forward (``get_additional_cg_support``, ``initialize_kv_cache``,
``prepare_dummy_inputs`` and ``prepare_attn`` refuse every other outcome).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup

from vllm_nemotron_asr_streaming import engine_flags
from vllm_nemotron_asr_streaming.engine_flags import selects_hook_captured_graph
from vllm_nemotron_asr_streaming.nemotron_asr.manifests import CADENCES
from vllm_nemotron_asr_streaming.nemotron_asr.output_ring import (
    OutputRing,
    RingSampler,
    RingSlot,
)
from vllm_nemotron_asr_streaming.nemotron_asr.plan import (
    RequestRowFault,
    check_envelope_header,
    encoder_item_fault,
    later_input_fault,
    request_shape_fault,
    resolve_row_envelope_header,
)
from vllm_nemotron_asr_streaming.nemotron_asr.state_profile import (
    StateLayout,
    project_nemotron_state_pools,
)

logger = init_logger(__name__)

#: The backend name of the model state's runner-graph support (REG-ENG-016).
CG_SUPPORT_NAME = "nemotron_asr_streaming model state (captures its own graphs)"

#: What every refusal of a runner-graph path states (REG-ENG-017, REG-ENG-029).
NO_RUNNER_GRAPH = (
    "the Nemotron streaming model captures its own graphs and supports no runner graph"
)

#: Whether the runner-mode line of REG-ENG-018 was logged in this process.
_runner_modes_logged = False


def _mode_name(mode: Any) -> str:
    """A ``cudagraph_mode`` or compilation mode by its whole name."""
    if mode is None:
        return "unset"
    return str(getattr(mode, "name", mode))


def _cuda_platform() -> bool:
    """Whether vLLM's current platform is CUDA. The platform module is a
    graph-runtime dependency (REG-014), imported only when a hook-captured
    graph is selected."""
    from vllm.platforms import current_platform

    return bool(current_platform.is_cuda())


@dataclass(frozen=True)
class SlotHandle:
    """A stream's slot and admission generation. The slot is the request's
    ``MambaManager`` block; the generation comes from the model state's own
    counter and is new for every stream."""

    slot: int
    generation: int


@dataclass
class _Request:
    """What ``add_request`` recorded for one held stream. ``fault``: why the
    stream's first input is not shaped as the model's processor builds it
    (``request_shape_fault``), or ``None``; a stream with a fault fails at
    planning (REG-STATE-015)."""

    handle: SlotHandle
    metadata: NewRequestData
    #: The ``req_index`` core gave the stream at ``add_request``: every row
    #: of the stream must carry it in ``idx_mapping_np`` (REG-STATE-004).
    req_index: int = -1
    fault: str | None = None
    #: A row of the stream failed at planning: every later row fails at
    #: planning too, and the stream is recorded once (REG-FAIL-003).
    planning_failed: bool = False
    #: The stream's endpoint ``(T, K, mask)``, resolved from its request at
    #: its first screened row and fixed for the stream (REG-STATE-020).
    endpoint: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class _Screen:
    """One real step's rows as planning screens them, before core's encoder
    path reads them: the rows failed at planning for a fault their request
    caused (REG-STATE-008, REG-STATE-014, REG-STATE-015), each clean row's
    validated envelope header, and the scheduled encoder inputs core's
    encoder may run (every input whose own item the model's encoder
    takes)."""

    input_batch: Any
    failed: frozenset[str]
    headers: dict[str, tuple[float, ...]]
    encoder_inputs: dict[str, list[int]]
    #: Each clean row's endpoint ``(T, K, mask)``.
    endpoints: dict[str, tuple[int, int, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class RowBinding:
    request_id: str
    handle: SlotHandle
    fresh: bool

    @property
    def slot_id(self) -> int:
        return self.handle.slot

    @property
    def generation(self) -> int:
        return self.handle.generation


@dataclass(frozen=True)
class ProjectionSnapshot:
    epoch: int
    req_ids: tuple[str, ...]
    scheduled_encoder_inputs: dict[str, list[int]]
    encoder_features: object
    bindings: tuple[RowBinding, ...]
    block_ids: tuple[tuple[int, ...], ...]
    input_batch: Any
    req_states: Any
    model_kwargs: dict[str, Any]
    request_metadata: dict[str, NewRequestData] | None = None
    dummy_run: bool = False
    is_profile: bool = False
    no_page_io: bool = False
    state_batch: StateBatch | None = None
    #: The step's planning-failed set (TXG-FAIL-008): the model state records
    #: the rows it fails at planning, and the model's forward adds every row
    #: the plan binds with its planned-rejection bit (TXG-COV-010).
    planning_failed: set[str] = field(default_factory=set)
    #: Each row's admission generation in this step's plan, recorded by the
    #: model's forward.
    admission_generations: dict[str, int] = field(default_factory=dict)
    #: Each clean row's validated envelope header, from the step's screening
    #: (REG-STATE-015).
    stream_headers: dict[str, tuple[float, ...]] = field(default_factory=dict)
    #: Each clean row's endpoint ``(T, K, mask)``, resolved once per stream.
    stream_endpoints: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    #: The output ring, whose forward-return buffer every forward returns.
    ring: OutputRing | None = None
    #: The real step's output slot (``None`` for a dummy step).
    output_slot: RingSlot | None = None


class StateBatch:
    """Zero-copy resident pools of one step's rows.

    The views are read from the state layer when the step is bound, never
    kept across steps: the extensible KV cache rebinds them."""

    # @spec REG-STATE-003, REG-STATE-005
    def __init__(
        self,
        layer: Any,
        bindings: tuple[RowBinding, ...],
        layout: StateLayout,
        n_layers: int,
        project: Any = None,
    ):
        # The bound views; the state layer raises when core bound none.
        views = layer.component_pools
        num_blocks = layer.num_blocks
        self.layer = layer
        self.request_ids = tuple(b.request_id for b in bindings)
        self.slot_indices = tuple(int(b.slot_id) for b in bindings)
        self.fresh_slots = tuple(int(b.slot_id) for b in bindings if b.fresh)
        outside = [s for s in self.slot_indices if not 0 < s < num_blocks]
        if outside:
            raise ValueError(
                f"state slots {outside} are outside the bound pool of "
                f"{num_blocks} blocks"
            )
        # ``project`` is the model state's ``project_state_pools`` hook; the
        # cache-aware projection otherwise.
        if project is None:
            self.pools = project_nemotron_state_pools(views, layout, n_layers=n_layers)
        else:
            self.pools = project(views)

    def initialize_fresh_pages(self, staging: Any = None) -> None:
        """Initialize the pages of the step's fresh rows, as a newly taken
        page must be (core does not clear a reused block): the model's
        forward calls this before its transaction, on the current stream,
        with its staging ring for the slot indices (REG-STAGE-001)."""
        if staging is None:
            self.layer.initialize_pages(self.fresh_slots)
        else:
            self.layer.initialize_pages(self.fresh_slots, staging=staging)


class NemotronASRModelState(ModelState):
    """Model-local projection with no slot allocation or retirement authority."""

    # @spec REG-ENG-006, REG-ENG-027
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The final engine configuration may differ from what the
        # configuration hook saw: check it again before any state exists,
        # the hook configuration's conditions through
        # ``engine_flags.runner_mode_refusals`` (stage ``"constructor"``).
        engine_flags.check_engine_config(
            self.vllm_config, "the Nemotron streaming model state", resolved=True
        )
        compilation = getattr(self.vllm_config, "compilation_config", None)
        #: The modes this construction saw (REG-ENG-018).
        self._construction_modes = (
            getattr(compilation, "cudagraph_mode", None),
            getattr(compilation, "mode", None),
        )
        #: Each held stream's record, from its ``add_request``.
        self._requests: dict[str, _Request] = {}
        #: The admission-generation counter (``SlotHandle.generation``).
        self._generation = 0
        #: The output ring (Input-driven streams, Output ring), allocated in
        #: ``prepare_execution_memory`` and released at ``shutdown``.
        self._ring: OutputRing | None = None
        #: Whether ``prepare_attn`` ran since the last ``prepare_inputs``.
        self._attn_prepared = False
        self._epoch = 0
        self._snapshot: ProjectionSnapshot | None = None
        self._dummy_run = False
        self._is_profile = False
        self._scheduled_encoder_inputs: dict[str, list[int]] = {}
        self._features: torch.Tensor | None = None
        #: The current step's screening, from ``prepare_inputs_embeds``.
        self._screen: _Screen | None = None
        #: The requests ``postprocess_state`` recorded as failed since the
        #: last ``take_failed_requests`` (REG-MS-003, REG-MS-004).
        self._failed_requests: set[str] = set()

    # Core's graph hooks (vllm#67583), required in every runner configuration
    # (REG-ENG-009). Under ``--enforce-eager`` core calls none of the three
    # capture hooks, and the model captures on its first profiling step.
    def _graphs_by_core(self) -> bool:
        """Whether core captures this model's graphs through
        ``capture_cudagraphs`` (core asks only when the runner is not eager)."""
        return (
            not self.vllm_config.model_config.enforce_eager
            and self.needs_cudagraph_capture()
        )

    # @spec REG-MEM-018, REG-RING-001, REG-RING-008
    def prepare_execution_memory(self) -> None:
        # The output ring first: the profiling dummy step that follows
        # returns its forward-return buffer.
        self._allocate_ring()
        self.model.prepare_execution_memory_hook(
            self.device, graphs_by_core=self._graphs_by_core()
        )

    def _allocate_ring(self) -> None:
        """Allocate the output ring once: ``max_concurrent_batches`` slots of
        ``P_max = min(max_num_seqs, max_num_batched_tokens)`` rows, each row
        ``persistent_state_max_row_output_tokens`` labels wide."""
        if self._ring is not None:
            return
        self._ring = OutputRing(
            slots=int(getattr(self.vllm_config, "max_concurrent_batches", 1)),
            max_rows=min(int(self.max_num_reqs), int(self.max_num_tokens)),
            row_bound=int(self.model.row_bound),
            max_tokens=int(self.max_num_tokens),
            vocab_size=int(self.model.num_logits),
            device=self.device,
        )

    # @spec REG-MEM-019
    def needs_cudagraph_capture(self) -> bool:
        # Configuration and platform only: the engine check accepts a
        # non-eager runner only for a graph the capture hook captures
        # (``selects_hook_captured_graph``). Both are read on the first call
        # and the answer is kept for the model state's lifetime.
        answer = getattr(self, "_needs_cudagraph_capture", None)
        if answer is None:
            answer = bool(
                selects_hook_captured_graph(self.model.config) and _cuda_platform()
            )
            self._needs_cudagraph_capture = answer
        return answer

    # @spec REG-MEM-020, REG-MEM-022, TXG-CAP-008
    def capture_cudagraphs(
        self,
        *,
        graph_pool: Any,
        stream: torch.cuda.Stream,
        profile_only: bool,
    ) -> None:
        self.model.capture_graphs_hook(
            self.device,
            graph_pool=graph_pool,
            stream=stream,
            profile_only=profile_only,
            # TXG-CAP-008: core's state-group layout, read during this call
            # only, is how the transaction-graph part reaches the pools.
            state_group_layouts=lambda: self.state_group_layouts,
            # REG-RING-008: the cells write the output ring's slots.
            output_ring=self._ring,
        )

    # @spec REG-MEM-021, REG-STATE-018
    def clear_cudagraphs(self) -> None:
        model = getattr(self, "model", None)
        try:
            if model is not None and hasattr(model, "clear_graphs_hook"):
                model.clear_graphs_hook()
        finally:
            # The plugin's own references to the bound KV cache (the profiling
            # one, during core's graph-memory estimate) go here, whether or
            # not anything was captured.
            layer = getattr(model, "_persistent_state_layer", None)
            if layer is not None:
                layer.drop_views()

    # @spec REG-MEM-025
    def post_warmup(self) -> None:
        self.model.post_warmup_hook()

    # @spec REG-MEM-026
    def shutdown(self) -> None:
        model = getattr(self, "model", None)
        try:
            if model is not None and hasattr(model, "shutdown_graphs_hook"):
                model.shutdown_graphs_hook()
        finally:
            self._ring = None

    # @spec REG-TASK-002
    def get_supported_generation_tasks(self) -> tuple[Any, ...]:
        # Core would infer "generate" from compute_logits; the model emits
        # transcript labels, not text generation.
        return ("transcription", "realtime")

    # @spec REG-ENG-016
    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        # Core's runner captures no graph over the forward: its mode
        # resolution takes the least capable backend and reduces every mode
        # it can reduce to NONE.
        return AttentionCGSupport.NEVER, CG_SUPPORT_NAME

    @property
    def _metadata(self) -> dict[str, NewRequestData]:
        """Each live stream's ``NewRequestData``."""
        return {r: record.metadata for r, record in self._requests.items()}

    def _state_layer(self) -> Any:
        return self.model._persistent_state_layer

    # @spec REG-ENG-017, REG-ENG-018, REG-STATE-013, TXG-CFG-018
    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: Any
    ) -> None:
        compilation = getattr(self.vllm_config, "compilation_config", None)
        resolved = getattr(compilation, "cudagraph_mode", None)
        if resolved is not None and resolved != CUDAGraphMode.NONE:
            raise RuntimeError(
                f"core resolved cudagraph_mode {_mode_name(resolved)}, but "
                f"{NO_RUNNER_GRAPH}: core's runner may capture no graph over "
                "its forward (pass -cc.cudagraph_mode none)"
            )
        self._log_runner_modes(resolved)
        super().initialize_kv_cache(kv_cache_config, block_tables)
        layer = self._state_layer()
        groups = [list(group.layer_names) for group in kv_cache_config.kv_cache_groups]
        if groups != [[layer.prefix]]:
            raise ValueError(
                "Nemotron requires exactly its one state layer in one KV cache "
                f"group, got {groups}"
            )
        try:
            layer.component_pools  # noqa: B018 - the bound views, or a raise
        except RuntimeError as error:
            raise RuntimeError(
                "core did not bind the state pages to the state layer of the "
                f"KV cache groups {groups}"
            ) from error

    def _log_runner_modes(self, resolved: Any) -> None:
        """REG-ENG-018: once per process, outside ``--enforce-eager``."""
        global _runner_modes_logged
        if _runner_modes_logged or self.vllm_config.model_config.enforce_eager:
            return
        _runner_modes_logged = True
        graph_mode, compilation_mode = self._construction_modes
        logger.info(
            "Nemotron streaming: core's runner captures no graph over the "
            "model's forward (construction saw cudagraph_mode %s and "
            "compilation mode %s; resolved cudagraph_mode %s), and the model "
            "captures its own graphs through the capture hook "
            "(capture_cudagraphs)",
            _mode_name(graph_mode),
            _mode_name(compilation_mode),
            _mode_name(resolved),
        )

    # -- architecture hooks ---------------------------------------------------
    # Each default is the cache-aware model's behaviour; another architecture
    # served through this model state overrides them.

    def envelope_geometry_count(self) -> int:
        """The geometry indices an envelope header may carry."""
        return len(CADENCES)

    def envelope_fault(
        self, header: tuple[float, ...], item_width: int, is_first: bool
    ) -> str | None:
        """An architecture's own envelope rule beyond
        ``check_envelope_header``, given the item's width before padding and
        whether the row is the stream's first input; ``None`` when it holds."""
        del header, item_width, is_first
        return None

    def project_state_pools(self, views: Any) -> Any:
        """The step's typed pools from the state layer's bound views;
        ``None`` keeps the cache-aware projection."""
        del views
        return None

    def retire_stream(self, req_id: str) -> None:
        """Drop the model's own record of a retired stream."""
        del req_id
        self.model._registry.prune(tuple(self._requests))

    # -- request lifetime (worker side) --------------------------------------

    def _retire(self, req_id: str) -> None:
        """Drop everything kept for ``req_id``: its record and its registry
        entry."""
        self._requests.pop(req_id, None)
        self.retire_stream(req_id)

    # @spec REG-STATE-002, REG-STATE-007, REG-STATE-011, REG-STATE-015
    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        """Record a stream's first input: core adds an input-driven stream
        once and delivers every later input to the same row with no
        model-state call (REG-STATE-008)."""
        req_id = new_req_data.req_id
        groups = new_req_data.block_ids
        if len(groups) != 1 or len(groups[0]) != 1:
            raise ValueError(
                f"request {req_id!r} needs exactly one state block in one KV "
                f"cache group, got block_ids {[list(g) for g in groups]}"
            )
        slot = int(groups[0][0])
        if req_id in self._requests:
            # Core removes every request before it adds it again.
            raise RuntimeError(f"request {req_id!r} was added again without a removal")
        if int(new_req_data.num_computed_tokens) != 0:
            raise RuntimeError(
                f"request {req_id!r} arrived with prior state "
                f"({new_req_data.num_computed_tokens} computed tokens): an "
                "input-driven stream is added once, before its first input runs"
            )
        tokens = new_req_data.prefill_token_ids
        if tokens is None:
            raise ValueError("state step omitted new host token slice")
        self._generation += 1
        self._requests[req_id] = _Request(
            SlotHandle(slot, self._generation),
            new_req_data,
            req_index=int(req_index),
            fault=self._request_shape_fault(tokens, new_req_data),
        )

    # @spec REG-STATE-015
    def _request_shape_fault(
        self, tokens: Any, new_req_data: NewRequestData
    ) -> str | None:
        """Why ``new_req_data``, as core delivered it, is not shaped as the
        model's processor builds it (``request_shape_fault``), or ``None``. A
        feature without position metadata raises: core's msgpack decoder
        refuses one, so only core can deliver it (REG-STATE-015)."""
        config = getattr(self.model, "config", None)
        chunk = getattr(config, "audio_chunk_token_id", None)
        file_carrier = getattr(config, "file_carrier_token_id", None)
        if chunk is None or file_carrier is None:
            return None
        return request_shape_fault(
            tokens,
            new_req_data.mm_features,
            num_computed_tokens=int(new_req_data.num_computed_tokens),
            chunk_token_id=int(chunk),
            file_carrier_id=int(file_carrier),
            carrier_width=int(config.hidden_size),
        )

    # @spec REG-STATE-011, REG-STATE-016
    def remove_request(self, req_id: str) -> None:
        # Core calls this once for a finished stream; a stream is never
        # continued by a second add_request. Retirement frees nothing (core
        # owns the stream's page and rows) and is idempotent: a second call,
        # or a call for a request never added, drops nothing more.
        self._retire(req_id)

    # @spec REG-MS-009, REG-RING-004
    def custom_sampler(self, sampler: Any) -> tuple[Any, Any] | None:
        # Installed once, before prepare_execution_memory allocates the ring:
        # the sampler reads the ring through the model state at each call.
        return RingSampler(sampler, lambda: self._ring), None

    # @spec REG-MS-009, REG-RING-007
    def compute_sample_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Rows of the fixed logits buffer: the ring sampler reads no logits,
        so nothing is computed and nothing reads the forward's return."""
        ring = self._ring
        if ring is None:
            raise RuntimeError(
                "the output ring is not allocated: core sampled before "
                "prepare_execution_memory"
            )
        return ring.sample_logits(int(hidden_states.shape[0]))

    # @spec REG-MEM-013, REG-RING-003
    def dummy_sampler_run(self, sampler: Any, hidden_states: torch.Tensor) -> bool:
        """Core's sampler warm-up: the ring sampler has no kernels to warm,
        so the warm-up writes no slot, takes none and skips core's default
        pass."""
        del sampler, hidden_states
        return True

    # @spec REG-MS-002
    def dummy_inputs_embeds(
        self, num_tokens: int, input_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        # The dummy forward reads no embedding values, so randomized
        # ``input_ids`` need not be embedded.
        return self.encoder_runner.inputs_embeds[:num_tokens]

    # @spec REG-STATE-015
    def prepare_inputs_embeds(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor | None:
        self._scheduled_encoder_inputs = scheduled_encoder_inputs
        self._features = None
        # A row whose request caused a planning fault leaves core's encoder
        # path, so core never meets the fault (it would raise for the whole
        # step): its features are not gathered, and an encoder input whose
        # own item the model's encoder refuses is not run. Every other input
        # runs, a failed row's included: core's scheduler encodes an item
        # once and treats it as cached for each request that shares it.
        screen = self._screen_rows(input_batch, scheduled_encoder_inputs)
        self._screen = screen
        if screen is None:
            failed, encoder_inputs = frozenset(), scheduled_encoder_inputs
        else:
            failed, encoder_inputs = screen.failed, screen.encoder_inputs
        if self.supports_mm_inputs:
            self.execute_mm_encoder(encoder_inputs)
            mm_embeds, is_mm_embed = self._gather_mm_embeddings(input_batch, failed)
            self._features = self.encoder_runner.get_inputs_embeds(
                input_batch.input_ids[: input_batch.num_tokens], mm_embeds, is_mm_embed
            )[: input_batch.num_tokens_after_padding]
        return self._features

    def _gather_mm_embeddings(
        self, input_batch: InputBatch, failed: frozenset[str]
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Core's gather of the step's cached multimodal embeddings, over
        the rows planning did not fail."""
        if not failed:
            return self.gather_mm_embeddings(input_batch)
        keep = [i for i, r in enumerate(input_batch.req_ids) if r not in failed]
        return self.encoder_runner.gather_mm_embeddings(
            [input_batch.req_ids[i] for i in keep],
            input_batch.num_tokens,
            input_batch.num_scheduled_tokens[keep],
            input_batch.query_start_loc_np[keep],
            input_batch.prefill_len_np[keep],
            input_batch.num_computed_tokens_np[keep],
        )

    def _row_features(self, req_id: str) -> list[Any]:
        """The features core holds for the row's current input: the first
        input's from ``add_request``, a later input's as core delivered them
        to the row (it replaces the row's features with the input's)."""
        cache = getattr(self, "encoder_cache", None)
        features = None if cache is None else cache.mm_features.get(req_id)
        if features is None:
            features = self._requests[req_id].metadata.mm_features
        return list(features)

    # @spec REG-STATE-008, REG-STATE-014, REG-STATE-015, REG-STATE-020
    def _screen_rows(
        self,
        input_batch: Any,
        scheduled_encoder_inputs: dict[str, list[int]],
    ) -> _Screen | None:
        """Classify a real step's rows before any of them is read: the rows
        that fail at planning for a fault their request caused, each clean
        row's validated envelope header and the encoder inputs core's encoder
        may run (``_runnable_encoder_inputs``). ``None`` for a dummy step (a
        row the model state does not hold). A fault of core's contract
        raises.

        Every row applies one unit. A first input (``num_computed_tokens``
        0) is judged by the request-shape rule ``add_request`` recorded; a
        later input by ``later_input_fault``, from the features core
        delivered to the row and its layout length (``prefill_len``). Both
        are checked on the host; a later input's token, of which core keeps
        no host copy, is checked on the device (REG-STATE-008)."""
        req_ids = tuple(input_batch.req_ids)
        if any(r not in self._requests for r in req_ids):
            return None
        config = self.model.config
        placeholder = getattr(config, "audio_chunk_token_id", None)
        # The carrier row's width: a stream envelope fits it (REG-STATE-015).
        carrier_width = int(config.hidden_size)
        endpoint_controls = getattr(self.model, "_endpoint_controls", None)
        label_confidence = getattr(self.model, "_label_confidence", None)
        prefill_lens = getattr(input_batch, "prefill_len_np", None)
        failed: set[str] = set()
        headers: dict[str, tuple[float, ...]] = {}
        endpoints: dict[str, tuple[int, int, int]] = {}
        features: dict[str, list[Any]] = {}
        for index, req_id in enumerate(req_ids):
            record = self._requests[req_id]
            start = int(input_batch.num_computed_tokens_np[index])
            count = int(input_batch.num_scheduled_tokens[index])
            row_features = self._row_features(req_id)
            features[req_id] = row_features
            if count != 1:
                # More than one token (REG-STATE-014): the row is no unit.
                failed.add(req_id)
                continue
            if record.fault is not None or record.planning_failed:
                # A stream whose first input is not shaped as the model's
                # processor builds it (REG-STATE-015), or one with a row that
                # failed at planning (REG-FAIL-003).
                failed.add(req_id)
                continue
            try:
                if start > 0:
                    layout = (
                        start + 1 if prefill_lens is None else int(prefill_lens[index])
                    )
                    fault = later_input_fault(
                        row_features,
                        num_computed_tokens=start,
                        layout_length=layout,
                        carrier_width=carrier_width,
                    )
                    if fault is not None:
                        raise RequestRowFault(fault)
                if endpoint_controls is not None:
                    # Every request's endpoint policy is the client's
                    # (REG-STATE-020), resolved once per stream: a policy
                    # that faults fails the stream at planning for good.
                    if record.endpoint is None:
                        record.endpoint = endpoint_controls(record.metadata)
                    endpoints[req_id] = record.endpoint
                if label_confidence is not None:
                    # A malformed opt-in fails its request alone.
                    label_confidence(record.metadata)
                if placeholder is None:
                    continue
                header, item_width = resolve_row_envelope_header(
                    # The host treats every unit row as a carrier row; the
                    # device checks the token.
                    scheduled_token_id=int(placeholder),
                    placeholder_id=int(placeholder),
                    num_computed_tokens=start,
                    mm_features=row_features,
                    scheduled_encoder_input_ids=scheduled_encoder_inputs.get(
                        req_id, ()
                    ),
                    carrier_width=carrier_width,
                    with_width=True,
                )
                if header is not None:
                    check_envelope_header(
                        header,
                        req_id,
                        num_prompts=int(config.num_prompts),
                        num_geometries=self.envelope_geometry_count(),
                    )
                    fault = self.envelope_fault(header, item_width, start == 0)
                    if fault is not None:
                        raise RequestRowFault(f"envelope for {req_id!r}: {fault}")
                    headers[req_id] = header
            except RequestRowFault:
                failed.add(req_id)
        return _Screen(
            input_batch,
            frozenset(failed),
            headers,
            self._runnable_encoder_inputs(
                scheduled_encoder_inputs, features, carrier_width=carrier_width
            ),
            {r: e for r, e in endpoints.items() if r not in failed},
        )

    # @spec REG-STATE-015
    def _runnable_encoder_inputs(
        self,
        scheduled_encoder_inputs: dict[str, list[int]],
        features: dict[str, list[Any]],
        *,
        carrier_width: int,
    ) -> dict[str, list[int]]:
        """The scheduled encoder inputs core's encoder may run: each input
        whose own item the encoder path takes (``encoder_item_fault``).
        An input whose item it refuses (its modality, an item not shaped as
        the processor builds it, an envelope smaller than its header or wider
        than the carrier) is dropped; its row fails at planning, and a
        request whose feature has the same identifier has the same item and
        fails too. A row that fails for its request's prompt or its features'
        placement keeps its valid inputs, which another request sharing their
        identifier gathers, in this step or a later one. An input that names
        no feature of its request is core's to refuse."""
        runnable: dict[str, list[int]] = {}
        for req_id, inputs in scheduled_encoder_inputs.items():
            row_features = features.get(req_id)
            if row_features is None:
                runnable[req_id] = list(inputs)
                continue
            kept = [
                index
                for index in inputs
                if not 0 <= int(index) < len(row_features)
                or encoder_item_fault(
                    row_features[int(index)], carrier_width=carrier_width
                )
                is None
            ]
            if kept:
                runnable[req_id] = kept
        return runnable

    # @spec REG-MEM-001, REG-MEM-012, REG-STATE-002, REG-STATE-003, REG-STATE-004
    # @spec REG-STATE-007, REG-STATE-010, REG-STATE-014, REG-RING-003
    def prepare_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> dict[str, Any]:
        attn_prepared, self._attn_prepared = self._attn_prepared, False
        screen, self._screen = self._screen, None
        self._epoch = getattr(self, "_epoch", 0) + 1
        self._snapshot = None
        ring = self._ring
        req_ids = tuple(input_batch.req_ids)
        # A dummy batch carries fresh random request IDs that no add_request
        # recorded; only the memory profile's dummy step (core's
        # ``skip_attn``) builds no attention metadata.
        dummy_run = any(r not in self._requests for r in req_ids)
        is_profile = dummy_run and not attn_prepared
        self._dummy_run = dummy_run
        self._is_profile = is_profile
        if dummy_run:
            # A dummy step takes no output slot (REG-RING-003).
            if ring is not None:
                ring.take_none()
            snapshot = ProjectionSnapshot(
                self._epoch,
                req_ids,
                {},
                None,
                (),
                (),
                input_batch,
                req_states,
                {},
                dummy_run=True,
                is_profile=is_profile,
                no_page_io=True,
                ring=ring,
            )
        else:
            if ring is None:
                raise RuntimeError(
                    "a real step before prepare_execution_memory: the output "
                    "ring is not allocated"
                )
            if screen is None or screen.input_batch is not input_batch:
                screen = self._screen_rows(input_batch, self._scheduled_encoder_inputs)
            assert screen is not None
            # Before any page is read or written: each row is the request
            # its add_request recorded (REG-STATE-004).
            self._check_row_identity(input_batch, req_ids)
            layer = self._state_layer()
            bindings = tuple(
                RowBinding(
                    req_id,
                    self._requests[req_id].handle,
                    int(input_batch.num_computed_tokens_np[index]) == 0,
                )
                for index, req_id in enumerate(req_ids)
            )
            # Refuses a slot outside the bound pages before any page is read.
            project = None
            if type(self).project_state_pools is not (
                NemotronASRModelState.project_state_pools
            ):
                project = self.project_state_pools
            batch = StateBatch(
                layer,
                bindings,
                self.model._state_spec,
                int(self.model.config.n_layers),
                project=project,
            )
            # The real step's output slot: the host counter advances once.
            slot = ring.take()
            snapshot = ProjectionSnapshot(
                self._epoch,
                req_ids,
                self._scheduled_encoder_inputs,
                self._features,
                bindings,
                tuple((b.slot_id,) for b in bindings),
                input_batch,
                req_states,
                {},
                {r: self._requests[r].metadata for r in req_ids},
                state_batch=batch,
                # TXG-FAIL-008: the rows the model state failed at planning.
                planning_failed=set(screen.failed),
                stream_headers=dict(screen.headers),
                stream_endpoints=dict(screen.endpoints),
                ring=ring,
                output_slot=slot,
            )
        self._scheduled_encoder_inputs = {}
        self._features = None
        self._snapshot = snapshot
        return {"persistent_state_projection": snapshot}

    # @spec REG-STATE-004
    def _check_row_identity(self, input_batch: Any, req_ids: tuple[str, ...]) -> None:
        """Raise unless every row ``i`` of the step carries, in core's host
        mapping ``idx_mapping_np[i]``, the ``req_index`` its request recorded
        at ``add_request``: a row bound to another request's index would
        read and write that request's page."""
        mapping = getattr(input_batch, "idx_mapping_np", None)
        if mapping is None or len(mapping) < len(req_ids):
            raise RuntimeError(
                "the step's input batch carries no idx_mapping_np for its "
                f"{len(req_ids)} rows: the model state cannot check row identity"
            )
        for row, req_id in enumerate(req_ids):
            recorded = self._requests[req_id].req_index
            given = int(mapping[row])
            if given != recorded:
                raise RuntimeError(
                    f"row {row} (request {req_id!r}) has idx_mapping_np "
                    f"{given}, but its add_request recorded req_index "
                    f"{recorded}: core's row mapping and the model state's "
                    "records disagree"
                )

    # @spec SESS-MODEL-003, TXG-FAIL-008, REG-MS-003, REG-MS-006, REG-MS-008
    # @spec REG-FAIL-003
    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        """Record the step's planning-failed rows; it waits for nothing. A
        row that fails on the device reports its failure flag in its output
        slot, which core copies with the step's outputs."""
        del idx_mapping, num_sampled, num_computed_tokens
        snapshot, self._snapshot = self._snapshot, None
        if snapshot is None or snapshot.dummy_run:
            return
        consume = getattr(self.model, "consume_batch_stats", None)
        if consume is not None:
            consume()
        recorded: set[str] = set()
        for req_id in snapshot.planning_failed:
            record = self._requests.get(req_id)
            if record is not None and record.planning_failed:
                continue
            if record is not None:
                record.planning_failed = True
            recorded.add(req_id)
        self._failed_requests |= recorded

    # @spec REG-MS-004
    def take_failed_requests(self) -> set[str] | None:
        failed, self._failed_requests = self._failed_requests, set()
        return failed or None

    # @spec REG-ENG-029
    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        compilation = getattr(self.vllm_config, "compilation_config", None)
        raise RuntimeError(
            f"core asked for runner-graph capture inputs (cudagraph_mode "
            f"{_mode_name(getattr(compilation, 'cudagraph_mode', None))}), "
            f"but {NO_RUNNER_GRAPH}"
        )

    # @spec REG-ENG-029
    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
    ) -> dict[str, Any]:
        if for_capture or cudagraph_mode == CUDAGraphMode.FULL:
            raise RuntimeError(
                f"core prepared a {'capture' if for_capture else 'step'} under "
                f"cudagraph_mode {_mode_name(cudagraph_mode)}, but {NO_RUNNER_GRAPH}"
            )
        if ubatch_idx:
            raise RuntimeError(
                "the Nemotron streaming model does not support micro-batches "
                "(dual batch overlap)"
            )
        # The model builds no Mamba metadata: it plans its rows on the host.
        self._attn_prepared = True
        return {}
