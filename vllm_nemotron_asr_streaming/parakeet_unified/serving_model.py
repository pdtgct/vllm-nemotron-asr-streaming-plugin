# SPDX-License-Identifier: Apache-2.0
"""The engine-facing Parakeet Unified model and its model state (step 3a).

The model serves the buffered streaming call of step 2 through core's
input-driven streams: one unit per row, one page per stream, the shared
state layer, output ring, screening and failure reporting. Step 3a is the
eager reference path: no CUDA graph, every shape fixed by the geometry, and
nothing read back to the host inside a step beyond what the screened envelope
header already told it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from vllm.model_executor.models.interfaces import (
    SupportsPersistentState,
    SupportsTranscription,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_nemotron_asr_streaming import engine_flags
from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
    ROW_STATUS_BURST_OVERFLOW,
    ROW_STATUS_DECODE_INVARIANT,
    ROW_STATUS_ENVELOPE,
    ROW_STATUS_PLANNED_REJECTION,
    ROW_STATUS_ROLE_MISMATCH,
    ROW_STATUS_STREAM_FAILED,
    write_rejected_rows,
)
from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
    ROW_STATUS_CHUNK_SAMPLES,
    ROW_STATUS_FINALIZED,
    ROW_STATUS_GEOMETRY,
)
from vllm_nemotron_asr_streaming.nemotron_asr.label_values import (
    CONFIDENCE_COLUMN,
    FRAME_COLUMN,
    TOKEN_VALUE_NAMES,
)
from vllm_nemotron_asr_streaming.nemotron_asr.model_state_v2 import (
    NemotronASRModelState,
)
from vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr import NemotronASRForRNNT
from vllm_nemotron_asr_streaming.nemotron_asr.output_ring import (
    core_carries_token_values,
)
from vllm_nemotron_asr_streaming.nemotron_asr.plan import RequestRowFault
from vllm_nemotron_asr_streaming.nemotron_asr.processor import (
    FILE_HEADER_KEY,
    NemotronASRDummyInputsBuilder,
    NemotronASRMultiModalProcessor,
    NemotronASRProcessingInfo,
)
from vllm_nemotron_asr_streaming.nemotron_asr.state_layer import NemotronStateLayer
from vllm_nemotron_asr_streaming.parakeet_unified import batched
from vllm_nemotron_asr_streaming.parakeet_unified.buffered import (
    LEFT_SAMPLES,
    RING_SAMPLES,
    SAMPLES_PER_FRAME,
    Geometry,
    build_state_layout,
)
from vllm_nemotron_asr_streaming.parakeet_unified.model import (
    ParakeetUnifiedOffline,
)
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
    ARCHITECTURE,
    ENVELOPE_HEADER_VALUES,
    GEOMETRY_TABLE,
    OUTPUT_BOUND,
)
from vllm_nemotron_asr_streaming.parakeet_unified.streaming_config import (
    runner_errors,
)

#: The one envelope version this architecture takes.
ENVELOPE_VERSION = 3
#: Header slots (``plan.py``): version, valid samples, geometry index, final
#: flag, prompt index, reserved, admission stamp.
_VERSION, _VALID, _GEOMETRY, _FINAL, _PROMPT, _RESERVED, _STAMP = range(7)

#: Each batched-call status bit as the shared row-status vocabulary names it.
_STATUS_MAP = (
    (batched.STATUS_STREAM_FAILED, ROW_STATUS_STREAM_FAILED),
    (batched.STATUS_ENDED, ROW_STATUS_FINALIZED),
    (batched.STATUS_GEOMETRY, ROW_STATUS_GEOMETRY),
    (batched.STATUS_LENGTH, ROW_STATUS_CHUNK_SAMPLES),
    (batched.STATUS_OVERFLOW, ROW_STATUS_DECODE_INVARIANT),
    (batched.STATUS_NONFINITE, ROW_STATUS_DECODE_INVARIANT),
)

#: The profile step's geometry: the widest window and the most frames.
PROFILE_GEOMETRY = max(GEOMETRY_TABLE, key=lambda g: (sum(g), g[1] + g[2]))


def envelope_rule_fault(
    header: tuple[float, ...], item_width: int, is_first: bool
) -> str | None:
    """This architecture's host envelope rules beyond the shared header
    check, or ``None``: version 3 only, slot 5 zero, valid samples within the
    item's payload, and a non-final call of exactly its geometry's size
    (``(C + R)`` frames first, ``C`` later); a final call at most that."""
    version = int(header[_VERSION])
    if version != ENVELOPE_VERSION:
        return f"version {version} is not {ENVELOPE_VERSION}"
    if header[_RESERVED] != 0:
        return f"reserved slot 5 is {header[_RESERVED]!r}, not 0"
    valid = int(header[_VALID])
    payload = int(item_width) - ENVELOPE_HEADER_VALUES
    if valid > payload:
        return f"{valid} valid samples exceed the item's {payload}"
    geometry = Geometry(*GEOMETRY_TABLE[int(header[_GEOMETRY])])
    size = geometry.first_call_samples if is_first else geometry.chunk_samples
    which = "first" if is_first else "later"
    if int(header[_FINAL]):
        if valid > size:
            return f"a final {which} call of {valid} samples exceeds {size}"
    elif valid != size:
        return f"a non-final {which} call carries {valid} samples, not {size}"
    return None


class ParakeetUnifiedProcessor(NemotronASRMultiModalProcessor):
    """The shared processor, without the whole-file carrier: this
    architecture's files go through the session, unit by unit."""

    def _apply_hf_processor_main(self, mm_items: Any, hf_kwargs: Mapping[str, object]):
        if hf_kwargs.get(FILE_HEADER_KEY) is not None:
            raise ValueError(
                f"{FILE_HEADER_KEY} is not supported for {ARCHITECTURE}; send a "
                "file through the session's file route"
            )
        return super()._apply_hf_processor_main(mm_items, hf_kwargs)


class ParakeetUnifiedModelState(NemotronASRModelState):
    """The shared model state with this architecture's hooks."""

    def envelope_geometry_count(self) -> int:
        return len(GEOMETRY_TABLE)

    def envelope_fault(
        self, header: tuple[float, ...], item_width: int, is_first: bool
    ) -> str | None:
        return envelope_rule_fault(header, item_width, is_first)

    def project_state_pools(self, views: Any) -> Any:
        # The state layer's typed views, batched by slot, by name.
        return dict(views)

    def retire_stream(self, req_id: str) -> None:
        # The model keeps nothing per stream outside the page but its owner:
        # keep only the live requests' pages, as the cache-aware registry
        # prunes against the live set.
        del req_id
        self.model.keep_slot_owners(set(self._requests))


@MULTIMODAL_REGISTRY.register_processor(
    ParakeetUnifiedProcessor,
    info=NemotronASRProcessingInfo,
    dummy_inputs=NemotronASRDummyInputsBuilder,
)
class ParakeetUnifiedForRNNT(nn.Module, SupportsTranscription, SupportsPersistentState):
    """Buffered streaming Parakeet Unified over one page per stream."""

    supports_multimodal = True
    requires_raw_input_tokens = True
    supports_realtime = True
    supports_transcription_only = False
    supports_segment_timestamp = False
    supports_diarized_transcription = False
    supports_persistent_state = True
    persistent_state_reads_positions = False
    persistent_state_accepts_synthetic_warmup = False
    persistent_state_stream_mode = "input_driven"
    persistent_state_max_row_output_tokens = OUTPUT_BOUND
    realtime_feeds_output_tokens = False
    if core_carries_token_values():
        token_value_names = TOKEN_VALUE_NAMES
    is_attention_free = True
    supported_languages = {"en": "English"}
    realtime_max_tokens = OUTPUT_BOUND
    realtime_input_tokens = 1
    num_logits: int

    def __init__(self, *, vllm_config: Any = None, prefix: str = "") -> None:
        super().__init__()
        if vllm_config is None:
            raise ValueError(f"{ARCHITECTURE} requires vllm_config")
        model_config = vllm_config.model_config
        min_history = 1 + self.realtime_input_tokens + self.realtime_max_tokens
        max_model_len = getattr(model_config, "max_model_len", None)
        if max_model_len is not None and max_model_len < min_history:
            raise ValueError(
                f"max_model_len must contain one streaming unit ({min_history} tokens)"
            )
        errors = runner_errors(vllm_config)
        if errors:
            raise ValueError(f"{ARCHITECTURE} refused: " + "; ".join(errors))
        engine_flags.check_engine_config(
            vllm_config, "the Parakeet Unified model", resolved=True
        )
        dtype = getattr(model_config, "dtype", None)
        if dtype is not None and dtype != torch.float32:
            raise ValueError(
                f"--dtype {dtype} is not supported for {ARCHITECTURE}; pass "
                "--dtype float32"
            )
        hf_config = model_config.hf_config
        numerics = hf_config.numerics()
        self.config = hf_config
        self.num_logits = int(hf_config.vocab_size)
        self.core = ParakeetUnifiedOffline(
            numerics,
            torch.zeros(numerics.n_mels, numerics.n_fft // 2 + 1),
            torch.zeros(numerics.win_length),
        )
        self._state_spec = build_state_layout(numerics)
        self._persistent_state_layer = NemotronStateLayer(
            self._state_spec,
            prefix=f"{prefix}.state" if prefix else "state",
            vllm_config=vllm_config,
        )
        self._geometries = tuple(Geometry(*g) for g in GEOMETRY_TABLE)
        self._max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
        self._vllm_config = vllm_config
        self._working_memory_prepared = False
        self._execution_memory_prepared = False
        self._execution_memory_failed = False
        #: The profile step's figures, for its oracle (OR-16).
        self.profile_shape: dict[str, Any] | None = None
        #: Each bound page's live stream, by slot: a page belongs to one
        #: stream from its first step until the stream retires.
        self._slot_owners: dict[int, str] = {}

    # -------------------------------------------------------------- weights

    def load_weights(self, weights: Any) -> set[str]:
        """Load the converted directory's tensors, named as in the archive."""
        state = {name: tensor for name, tensor in weights}
        featurizer = self.core.featurizer.mel
        for name, target in (
            ("preprocessor.featurizer.fb", featurizer.fb),
            ("preprocessor.featurizer.window", featurizer.window),
        ):
            if name not in state:
                raise ValueError(f"the checkpoint has no {name!r}")
            value = state[name]
            if value.dim() == 3 and target.dim() == 2:
                value = value[0]
            if tuple(value.shape) != tuple(target.shape):
                raise ValueError(
                    f"{name!r} has shape {tuple(value.shape)}, not "
                    f"{tuple(target.shape)}"
                )
            with torch.no_grad():
                target.copy_(value)
        self.core.load_nemo_state(state)
        self.core.eval()
        return {f"core.{name}" for name in self.core.state_dict()}

    # ------------------------------------------------------ class interface

    @classmethod
    async def buffer_realtime_audio(
        cls,
        audio_stream: Any,
        input_stream: Any,
        model_config: Any,
        language: str | None = None,
        request_prompt: str | None = "",
        **_: Any,
    ) -> Any:
        """Pack core's realtime audio at the server's geometry."""
        from vllm_nemotron_asr_streaming.parakeet_unified.packer import pack_realtime

        if request_prompt:
            raise ValueError("prompt is not supported for this model")
        if language not in (None, "en", "en-US"):
            raise ValueError(f"language {language!r} is not served")
        async for prompt in pack_realtime(
            audio_stream, input_stream, model_config.hf_config
        ):
            yield prompt

    get_speech_to_text_config = NemotronASRForRNNT.get_speech_to_text_config
    get_generation_prompt = NemotronASRForRNNT.get_generation_prompt

    @property
    def row_bound(self) -> int:
        return int(self.persistent_state_max_row_output_tokens)

    @staticmethod
    def _endpoint_controls(request: Any) -> tuple[int, int, int]:
        """Only a disabled endpoint policy: this architecture has no
        end-of-utterance detector."""
        controls = NemotronASRForRNNT._endpoint_controls(request)
        if controls != (0, 0, 0):
            raise RequestRowFault(
                f"request's endpoint policy is not supported for {ARCHITECTURE}"
            )
        return controls

    _label_confidence = staticmethod(NemotronASRForRNNT._label_confidence)
    _forward_return = staticmethod(NemotronASRForRNNT._forward_return)
    _rows_by_position = staticmethod(NemotronASRForRNNT._rows_by_position)
    embed_multimodal = NemotronASRForRNNT.embed_multimodal
    embed_input_ids = NemotronASRForRNNT.embed_input_ids
    compute_logits = NemotronASRForRNNT.compute_logits

    @classmethod
    def get_model_state_cls(cls) -> type[Any]:
        return ParakeetUnifiedModelState

    # --------------------------------------------------------- memory hooks

    def prepare_execution_memory_hook(
        self, device: torch.device, *, graphs_by_core: bool
    ) -> None:
        """Nothing is captured, and each group's staged call is allocated by
        the step itself (the profile step measures its largest shape)."""
        if graphs_by_core:
            raise RuntimeError(f"{ARCHITECTURE} captures no graph in step 3a")
        del device
        self._working_memory_prepared = True

    def capture_graphs_hook(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError(f"{ARCHITECTURE} captures no graph in step 3a")

    def clear_graphs_hook(self) -> None:
        return None

    def post_warmup_hook(self) -> None:
        if self._execution_memory_failed:
            raise RuntimeError(
                "execution memory preparation failed; a fresh worker is required"
            )

    def shutdown_graphs_hook(self) -> None:
        return None

    # -------------------------------------------------------------- profile

    def _profile_dummy_step(self, device: torch.device) -> None:
        """Run the widest call once per worker, on scratch pages, so core's
        memory profile sees its peak: ``max_num_seqs`` rows at the profile
        geometry, each page holding a full window, a final call over the
        fixed window width and the padded ``C + R + 1`` frames."""
        if self._execution_memory_failed:
            raise RuntimeError(
                "execution memory preparation failed; a fresh worker is required"
            )
        if self._execution_memory_prepared:
            return
        if not self._working_memory_prepared:
            self.prepare_execution_memory_hook(device, graphs_by_core=False)
        try:
            self._run_profile_call(device)
        except Exception:
            self._execution_memory_failed = True
            raise
        self._execution_memory_prepared = True

    @torch.inference_mode()
    def _run_profile_call(self, device: torch.device) -> None:
        geometry = Geometry(*PROFILE_GEOMETRY)
        rows = self._max_num_seqs
        pools = {
            d.name: d.initializer((rows + 1, *d.shape), dtype=d.dtype, device=device)
            for d in self._state_spec.descriptors
        }
        pools["counters"][:, RING_SAMPLES] = geometry.window_samples
        pools["counters"][:, LEFT_SAMPLES] = geometry.left * SAMPLES_PER_FRAME
        pools["geometry"][:] = torch.tensor(geometry.as_context(), device=device)
        slots = torch.arange(1, rows + 1, device=device)
        samples = torch.zeros(rows, geometry.first_call_samples, device=device)
        n_new = torch.full((rows,), geometry.chunk_samples, device=device)
        final = torch.ones(rows, dtype=torch.bool, device=device)
        staged = batched.stage(self.core, geometry, pools, slots, samples, n_new, final)
        batched.commit(pools, staged)
        self.profile_shape = {
            "rows": rows,
            "geometry": geometry.as_context(),
            "window_samples": int(staged.window.shape[1]),
            "decode_frames": geometry.chunk + geometry.right + 1,
            "labels_width": int(staged.labels.shape[1]),
        }

    # -------------------------------------------------------------- forward

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        persistent_state_projection: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        del positions, intermediate_tensors, kwargs
        if inputs_embeds is None:
            raise RuntimeError(f"{ARCHITECTURE} forward requires embeddings")
        projection = persistent_state_projection
        if projection is not None and projection.no_page_io:
            if not projection.dummy_run:
                raise RuntimeError("no-page-I/O projection must be a dummy invocation")
            if projection.is_profile:
                self._profile_dummy_step(inputs_embeds.device)
            return self._forward_return(projection, inputs_embeds)
        if input_ids is None or projection is None:
            raise RuntimeError(
                f"{ARCHITECTURE} forward requires raw ids and a projection"
            )
        if not self._execution_memory_prepared:
            raise RuntimeError(
                "execution memory was not prepared on this worker (core's "
                "profiling step prepares it)"
            )
        slot = projection.output_slot
        if slot is None:
            raise RuntimeError("a real step's projection carries no output slot")
        output = self._forward_return(projection, inputs_embeds)
        state_batch = projection.state_batch
        if state_batch is None:
            raise RuntimeError("the projection carries no state views")
        self._claim_slots(projection.bindings)
        state_batch.initialize_fresh_pages()
        row_ids, row_embeds, _ = self._rows_by_position(
            input_ids, inputs_embeds, projection.input_batch
        )
        req_ids = tuple(projection.req_ids)
        failed = projection.planning_failed
        projection.admission_generations.update(
            (b.request_id, int(b.handle.generation)) for b in projection.bindings
        )
        if all(r in failed for r in req_ids):
            write_rejected_rows(slot, len(req_ids))
            return output
        self._run_step(projection, slot, row_ids, row_embeds, req_ids)
        return output

    def _claim_slots(self, bindings: Any) -> None:
        """Refuse, before any page is initialized or read, a step that binds
        one request twice, one page to two requests, or a live stream's page
        to another request; then record each page's stream."""
        ids = [b.request_id for b in bindings]
        if len(set(ids)) != len(ids):
            raise ValueError(f"a request appears twice in one step: {ids}")
        slots = [int(b.slot_id) for b in bindings]
        if len(set(slots)) != len(slots):
            raise ValueError(f"a page is bound to two requests in one step: {slots}")
        for binding, slot in zip(bindings, slots, strict=True):
            owner = self._slot_owners.get(slot)
            if owner is not None and owner != binding.request_id:
                raise ValueError(
                    f"block {slot} is already owned by {owner!r}, not "
                    f"{binding.request_id!r}: duplicate ownership"
                )
        for binding, slot in zip(bindings, slots, strict=True):
            self._slot_owners[slot] = binding.request_id

    def keep_slot_owners(self, live: set[str]) -> None:
        """Forget every page whose stream is not in ``live``."""
        for slot in [s for s, r in self._slot_owners.items() if r not in live]:
            del self._slot_owners[slot]

    @torch.inference_mode()
    def _run_step(
        self,
        projection: Any,
        slot: Any,
        row_ids: torch.Tensor,
        row_embeds: torch.Tensor,
        req_ids: tuple[str, ...],
    ) -> None:
        device = row_embeds.device
        pools = projection.state_batch.pools
        failed = projection.planning_failed
        headers = projection.stream_headers
        metadata = projection.request_metadata or {}
        rows = len(req_ids)
        bound = self.row_bound
        carrier = int(self.config.audio_chunk_token_id)
        width = int(row_embeds.shape[1])

        # Host grouping by the screened header's geometry index.
        groups: dict[int, list[int]] = {}
        for position, req_id in enumerate(req_ids):
            if req_id not in failed:
                groups.setdefault(int(headers[req_id][_GEOMETRY]), []).append(position)

        staged_groups: list[tuple[torch.Tensor, batched.Staged]] = []
        for index, positions in groups.items():
            geometry = self._geometries[index]
            rows_dev = torch.tensor(positions, dtype=torch.long, device=device)
            header_rows = [headers[req_ids[p]] for p in positions]
            screened = torch.tensor(header_rows, dtype=torch.float32, device=device)
            valid = screened[:, _VALID].long()
            final = screened[:, _FINAL] != 0
            embeds = row_embeds.index_select(0, rows_dev)
            # Device checks: the stream carrier, the header as screened, and
            # nothing past the valid samples.
            status = torch.zeros(len(positions), dtype=torch.int32, device=device)
            role = row_ids.index_select(0, rows_dev) != carrier
            status |= role.to(torch.int32) * ROW_STATUS_ROLE_MISMATCH
            header_moved = (embeds[:, :ENVELOPE_HEADER_VALUES] != screened).any(dim=1)
            j = torch.arange(width - ENVELOPE_HEADER_VALUES, device=device)
            tail = (j.unsqueeze(0) >= valid.unsqueeze(1)) & (
                embeds[:, ENVELOPE_HEADER_VALUES:] != 0
            )
            status |= (header_moved | tail.any(dim=1)).to(torch.int32) * (
                ROW_STATUS_ENVELOPE
            )
            samples = embeds[
                :,
                ENVELOPE_HEADER_VALUES : ENVELOPE_HEADER_VALUES
                + geometry.first_call_samples,
            ]
            slots = torch.tensor(
                [projection.bindings[p].slot_id for p in positions],
                dtype=torch.long,
                device=device,
            )
            staged = batched.stage(
                self.core, geometry, pools, slots, samples, valid, final
            )
            for bit, shared in _STATUS_MAP:
                status |= ((staged.status & bit) != 0).to(torch.int32) * shared
            over = staged.num_labels > bound
            status |= over.to(torch.int32) * ROW_STATUS_BURST_OVERFLOW
            staged.status = status
            staged_groups.append((rows_dev, staged))

        # One commit phase, after every group has staged.
        for _, staged in staged_groups:
            batched.commit(pools, staged)

        labels = torch.zeros(rows, bound, dtype=torch.int64, device=device)
        values = torch.zeros(
            rows, bound, len(TOKEN_VALUE_NAMES), dtype=torch.float32, device=device
        )
        counts = torch.zeros(rows, dtype=torch.int32, device=device)
        status = torch.full(
            (rows,), ROW_STATUS_PLANNED_REJECTION, dtype=torch.int32, device=device
        )
        opted = torch.tensor(
            [
                bool(r not in failed and self._label_confidence(metadata[r]))
                for r in req_ids
            ],
            dtype=torch.bool,
            device=device,
        )
        for rows_dev, staged in staged_groups:
            k = min(int(staged.labels.shape[1]), bound)
            group_labels = torch.zeros(
                len(rows_dev), bound, dtype=torch.int64, device=device
            )
            group_labels[:, :k] = staged.labels[:, :k].to(torch.int64)
            group_values = torch.zeros(
                len(rows_dev), bound, len(TOKEN_VALUE_NAMES), device=device
            )
            group_values[:, :k, CONFIDENCE_COLUMN] = staged.confidence[:, :k]
            group_values[:, :k, FRAME_COLUMN] = staged.frames[:, :k].to(torch.float32)
            labels.index_copy_(0, rows_dev, group_labels)
            values.index_copy_(0, rows_dev, group_values)
            counts.index_copy_(0, rows_dev, staged.num_labels.to(torch.int32))
            status.index_copy_(0, rows_dev, staged.status)
        is_failed = status != 0
        # A failed row reports no label, except that an overflowed row keeps
        # its count, above the bound, so core sees the overflow.
        overflowed = (status & ROW_STATUS_BURST_OVERFLOW) != 0
        counts = torch.where(is_failed & ~overflowed, torch.zeros_like(counts), counts)
        labels.masked_fill_(is_failed.unsqueeze(1), 0)
        values.masked_fill_(is_failed.view(-1, 1, 1), 0.0)
        values[:, :, CONFIDENCE_COLUMN] = torch.where(
            opted.unsqueeze(1),
            values[:, :, CONFIDENCE_COLUMN],
            torch.zeros_like(values[:, :, CONFIDENCE_COLUMN]),
        )
        slot.labels[:rows].copy_(labels)
        slot.values[:rows].copy_(values)
        slot.num_sampled[:rows].copy_(counts)
        slot.failed[:rows].copy_(is_failed)
        slot.status[:rows].copy_(status)
