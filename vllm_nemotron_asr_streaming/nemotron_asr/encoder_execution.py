# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Feature-gated execution for the static streaming encoder transition.

All arms execute the same encoder, language-conditioning, and padded-row
zeroing function. Inductor compiles the compiled arms with compiler-owned
CUDA graphs disabled, as one singleton frame plus one bounded dynamic
population frame per geometry, with batch-invariant mode on or off.
The dense-graphed arm then
captures that compiled transition with explicit, stable graph-owned scratch.
The experimental eager-graphed arm captures native eager arithmetic with the
same scratch ownership and fail-closed lifecycle. Both graphed arms capture at
the encoder capture sizes (``capture_sizes``); a served bucket replays the
smallest captured size that holds it, with masked pad rows.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from threading import RLock
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypeVar, cast

import torch

from vllm_nemotron_asr_streaming.capture_sizes import (
    capture_size_errors,
    capture_size_for,
    encoder_capture_sizes,
    served_mode,
)
from vllm_nemotron_asr_streaming.nemotron_asr.batch_invariance import (
    MODE_OFF,
    BatchInvariantExecution,
    execution_mode,
)
from vllm_nemotron_asr_streaming.nemotron_asr.decode_graph import (
    GraphRuntime,
    platform_graph_runtime,
    wrapper_holds_graph,
)
from vllm_nemotron_asr_streaming.nemotron_asr.encoder import (
    StreamingCaches,
    stream_step,
)
from vllm_nemotron_asr_streaming.nemotron_asr.precision import FP32_BRINGUP
from vllm_nemotron_asr_streaming.nemotron_asr.profiling import phase

logger = logging.getLogger(__name__)

_Result = TypeVar("_Result")
_GATHERED_CACHE_TYPE = "vllm_nemotron_asr_streaming.nemotron_asr.advance._GatheredCaches"

if TYPE_CHECKING:
    from vllm_nemotron_asr_streaming.nemotron_asr.nemotron_asr import (
        NemotronASRCore,
    )


class EncoderCaches(Protocol):
    """Structural cache surface shared by resident and profile execution."""

    channel: Any
    time: Any
    valid: torch.Tensor
    left_context: int

    def graph_storage(self) -> EncoderCacheStorage:
        """Return every mutable cache tensor, including all valid slots."""
        ...

    def empty_like(self) -> EncoderCaches:
        """Build the same adapter class/layout over fresh tensor storage."""
        ...

    def narrow_rows(self, rows: int) -> EncoderCaches:
        """Build the same adapter class over this storage's leading rows."""
        ...


class EncoderTransition(Protocol):
    """One encoder+conditioning transition over the shared input tuple.

    ``mel_lengths`` (B,) int64 is each row's valid input mel width; ``None``
    means every row spans the full mel width (no subsampling mask).
    """

    def __call__(
        self,
        mel: torch.Tensor,
        caches: EncoderCaches,
        out_offsets: torch.Tensor,
        out_lengths: torch.Tensor,
        out_width: int,
        prompt_index: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
        /,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...


class TensorSignature(NamedTuple):
    """Static tensor metadata admitted after warmup."""

    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    device: str
    layout: str
    requires_grad: bool
    storage_offset: int
    tensor_type: str
    dispatch_keys: str


class EncoderCacheStorage(NamedTuple):
    """All mutable cache tensors behind one encoder cache adapter."""

    channel: tuple[torch.Tensor, ...]
    time: tuple[torch.Tensor, ...]
    valid: tuple[torch.Tensor, ...]


class EncoderGeometryShape(NamedTuple):
    """One manifest-backed encoder shape for a declared geometry."""

    cadence_frames: int
    mel_width: int
    out_width: int


class CompilerTensorState(NamedTuple):
    """Compiler-visible state for one model-owned tensor."""

    identity: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    device: str
    layout: str
    dispatch_keys: str
    requires_grad: bool


class CompilerModelState(NamedTuple):
    """Complete compiler-visible parameter, buffer, and module state."""

    parameters: tuple[tuple[str, CompilerTensorState], ...]
    buffers: tuple[tuple[str, CompilerTensorState], ...]
    modules: tuple[tuple[str, bool], ...]
    precision_policy: str | None


class EncoderSignature(NamedTuple):
    """Complete static input contract for one encoder specialization."""

    mel: TensorSignature
    channel: tuple[TensorSignature, ...]
    time: tuple[TensorSignature, ...]
    valid: TensorSignature
    left_context: int
    out_offsets: TensorSignature
    out_lengths: TensorSignature
    out_width: int
    prompt_index: TensorSignature
    cache_type: str
    mel_lengths: TensorSignature | None = None


def _tensor_signature(tensor: torch.Tensor) -> TensorSignature:
    return TensorSignature(
        tuple(tensor.shape),
        tuple(tensor.stride()),
        str(tensor.dtype),
        str(tensor.device),
        str(tensor.layout),
        bool(tensor.requires_grad),
        int(tensor.storage_offset()),
        f"{type(tensor).__module__}.{type(tensor).__qualname__}",
        str(torch._C._dispatch_keys(tensor)),
    )


def _compiler_tensor_state(tensor: torch.Tensor) -> CompilerTensorState:
    stride = tuple(tensor.stride()) if tensor.layout == torch.strided else ()
    return CompilerTensorState(
        identity=id(tensor),
        shape=tuple(tensor.shape),
        stride=stride,
        dtype=str(tensor.dtype),
        device=str(tensor.device),
        layout=str(tensor.layout),
        dispatch_keys=str(torch._C._dispatch_keys(tensor)),
        requires_grad=bool(tensor.requires_grad),
    )


def _compiled_transition_model_state(core: Any) -> CompilerModelState:
    roots = (
        ("encoder", core.encoder),
        ("lid", core.lid),
    )

    def qualified(root: str, name: str) -> str:
        return f"{root}.{name}" if name else root

    return CompilerModelState(
        precision_policy=getattr(core.policy, "content_hash", None),
        parameters=tuple(
            (qualified(root, name), _compiler_tensor_state(parameter))
            for root, module in roots
            for name, parameter in module.named_parameters()
        ),
        buffers=tuple(
            (qualified(root, name), _compiler_tensor_state(buffer))
            for root, module in roots
            for name, buffer in module.named_buffers()
        ),
        modules=tuple(
            (qualified(root, name), bool(child.training))
            for root, module in roots
            for name, child in module.named_modules()
        ),
    )


def _compiled_transition_runner_device(
    core: Any,
    *,
    activation_dtype: torch.dtype,
) -> torch.device:
    """Validate finalized compute metadata and return the runner device."""
    parameters: tuple[torch.nn.Parameter, ...] = tuple(
        core.encoder.parameters()
    ) + tuple(core.lid.parameters())
    if not parameters:
        raise ValueError("compiled-static encoder transition has no device authority")
    devices = {parameter.device for parameter in parameters}
    if len(devices) != 1:
        raise ValueError(
            "compiled-static encoder transition spans multiple model devices"
        )
    for module, expected_dtype in (
        (core.encoder, activation_dtype),
        (core.lid, core.policy.dtype_for("activations")),
    ):
        dtypes = {parameter.dtype for parameter in module.parameters()}
        if dtypes != {expected_dtype}:
            raise ValueError(
                "compiled-static encoder transition parameter dtype differs from "
                f"activation policy: parameters={sorted(map(str, dtypes))}, "
                f"activation={expected_dtype}"
            )
    return next(iter(devices))


def _changed_model_state_name(
    expected: CompilerModelState,
    actual: CompilerModelState,
) -> str | None:
    if expected.precision_policy != actual.precision_policy:
        return "precision_policy"
    for expected_family, actual_family in (
        (expected.parameters, actual.parameters),
        (expected.buffers, actual.buffers),
    ):
        expected_values = dict(expected_family)
        actual_values = dict(actual_family)
        added = sorted(actual_values.keys() - expected_values.keys())
        if added:
            return added[0]
        removed = sorted(expected_values.keys() - actual_values.keys())
        if removed:
            return removed[0]
        for name, state in expected_values.items():
            if actual_values[name] != state:
                return name
    expected_modules = dict(expected.modules)
    actual_modules = dict(actual.modules)
    added_modules = sorted(actual_modules.keys() - expected_modules.keys())
    if added_modules:
        return added_modules[0]
    removed_modules = sorted(expected_modules.keys() - actual_modules.keys())
    if removed_modules:
        return removed_modules[0]
    for name, training in expected_modules.items():
        if actual_modules[name] != training:
            prefix = f"{name}." if name else ""
            return f"{prefix}training"
    return None


# @spec PORT-PERF-010
def encoder_geometry_shape(
    core: NemotronASRCore,
    geometry: int,
) -> EncoderGeometryShape:
    """Derive one encoder shape from the canonical geometry manifest."""
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        CADENCES,
        FRONTEND_CONSTANTS,
    )

    labels = tuple(CADENCES)
    if isinstance(geometry, bool) or not isinstance(geometry, int):
        raise ValueError("encoder geometry id must be an integer")
    if not 0 <= geometry < len(labels):
        raise ValueError(f"unknown encoder geometry id {geometry}")
    label = labels[geometry]
    _, right_context = CADENCES[label]
    cadence_frames = int(FRONTEND_CONSTANTS["subsampling_factor"]) * (
        int(right_context) + 1
    )
    # The P-frame pre-encode prefix of this geometry, then one chunk.
    prefix_frames = int(FRONTEND_CONSTANTS["pre_encode_cache_frames"][label])
    mel_width = prefix_frames + cadence_frames
    length = torch.tensor(
        [mel_width],
        dtype=torch.int64,
        device="cpu",
    )
    out_width = int(core.encoder.pre_encode.output_lengths(length)[0])
    return EncoderGeometryShape(
        cadence_frames=cadence_frames,
        mel_width=mel_width,
        out_width=out_width,
    )


def _tensor_group_signature(value: Any) -> tuple[TensorSignature, ...]:
    if isinstance(value, torch.Tensor):
        return (_tensor_signature(value),)
    return tuple(_tensor_signature(tensor) for tensor in value)


def _transition_tensor_items(
    mel: torch.Tensor,
    caches: EncoderCaches,
    out_offsets: torch.Tensor,
    out_lengths: torch.Tensor,
    prompt_index: torch.Tensor,
    mel_lengths: torch.Tensor | None = None,
) -> tuple[tuple[str, torch.Tensor], ...]:
    items: list[tuple[str, torch.Tensor]] = [("mel", mel)]
    for family_name in ("channel", "time"):
        value = getattr(caches, family_name)
        tensors = (value,) if isinstance(value, torch.Tensor) else tuple(value)
        items.extend(
            (f"caches.{family_name}[{index}]", tensor)
            for index, tensor in enumerate(tensors)
        )
    items.extend(
        (
            ("caches.valid", caches.valid),
            ("out_offsets", out_offsets),
            ("out_lengths", out_lengths),
            ("prompt_index", prompt_index),
        )
    )
    if mel_lengths is not None:
        items.append(("mel_lengths", mel_lengths))
    return tuple(items)


def _validate_transition_tensor_contract(
    mel: torch.Tensor,
    caches: EncoderCaches,
    out_offsets: torch.Tensor,
    out_lengths: torch.Tensor,
    prompt_index: torch.Tensor,
    mel_lengths: torch.Tensor | None = None,
    *,
    runner_device: torch.device,
    channel_dtype: torch.dtype = torch.float32,
    time_dtype: torch.dtype = torch.float32,
) -> None:
    expected_dtypes = {
        "mel": torch.float32,
        "caches.valid": torch.int64,
        "out_offsets": torch.int64,
        "out_lengths": torch.int64,
        "prompt_index": torch.int64,
        "mel_lengths": torch.int64,
    }
    for name, tensor in _transition_tensor_items(
        mel,
        caches,
        out_offsets,
        out_lengths,
        prompt_index,
        mel_lengths,
    ):
        if tensor.device != runner_device:
            raise ValueError(
                f"encoder transition tensor {name} differs from runner device"
            )
        if tensor.layout != torch.strided:
            raise ValueError(
                f"encoder transition tensor {name} must use strided layout"
            )
        if name.startswith("caches.channel["):
            expected_dtype = channel_dtype
        elif name.startswith("caches.time["):
            expected_dtype = time_dtype
        else:
            expected_dtype = expected_dtypes.get(name, torch.float32)
        if tensor.dtype != expected_dtype:
            raise ValueError(
                f"encoder transition tensor {name} must use {expected_dtype}"
            )
        dispatch_keys = str(torch._C._dispatch_keys(tensor))
        if "Autograd" in dispatch_keys or "ADInplaceOrView" in dispatch_keys:
            raise ValueError(
                f"encoder transition tensor {name} is outside serving inference mode"
            )


def _encoder_signature(
    mel: torch.Tensor,
    caches: EncoderCaches,
    out_offsets: torch.Tensor,
    out_lengths: torch.Tensor,
    out_width: int,
    prompt_index: torch.Tensor,
    mel_lengths: torch.Tensor | None = None,
) -> EncoderSignature:
    """Return the complete static compiler input contract."""
    return EncoderSignature(
        _tensor_signature(mel),
        _tensor_group_signature(caches.channel),
        _tensor_group_signature(caches.time),
        _tensor_signature(caches.valid),
        int(caches.left_context),
        _tensor_signature(out_offsets),
        _tensor_signature(out_lengths),
        int(out_width),
        _tensor_signature(prompt_index),
        f"{type(caches).__module__}.{type(caches).__qualname__}",
        None if mel_lengths is None else _tensor_signature(mel_lengths),
    )


def _cache_storage(caches: EncoderCaches) -> EncoderCacheStorage:
    storage_factory = getattr(caches, "graph_storage", None)
    if not callable(storage_factory):
        raise TypeError("graphed encoder caches require graph_storage()")
    storage = storage_factory()
    if not isinstance(storage, EncoderCacheStorage):
        raise TypeError("encoder cache graph_storage() returned malformed storage")
    if not storage.channel or not storage.time or not storage.valid:
        raise ValueError("graphed encoder cache storage is incomplete")
    if any(
        not isinstance(tensor, torch.Tensor) for family in storage for tensor in family
    ):
        raise TypeError("graphed encoder cache storage must contain tensors")
    return storage


def _cache_storage_signature(
    storage: EncoderCacheStorage,
) -> tuple[tuple[TensorSignature, ...], ...]:
    return tuple(
        tuple(_tensor_signature(tensor) for tensor in family) for family in storage
    )


def _copy_cache_storage_(
    destination: EncoderCacheStorage,
    source: EncoderCacheStorage,
) -> None:
    # Layouts are validated once, before any staging mutation. Graph-owned
    # storage remains fixed for the lifetime of the published domain.
    for destination_family, source_family in zip(destination, source, strict=True):
        for destination_tensor, source_tensor in zip(
            destination_family,
            source_family,
            strict=True,
        ):
            destination_tensor.copy_(source_tensor)


def _bank_rows(bank: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Borrow a zero-offset leading-row prefix laid out exactly like ``like``."""
    rows = bank.narrow(0, 0, like.shape[0])
    if (
        rows.shape != like.shape
        or rows.stride() != like.stride()
        or rows.dtype != like.dtype
    ):
        raise ValueError("graphed encoder bank changed tensor layout")
    return rows


def _row_major_bucket_signature(
    signature: TensorSignature,
    *,
    live: int,
    tier: int,
    name: str,
) -> TensorSignature:
    """Normalize one validated row-major tensor to its captured size's shape."""
    if (
        not signature.shape
        or signature.shape[0] != live
        or signature.layout != str(torch.strided)
        or signature.storage_offset != 0
    ):
        raise ValueError(
            f"padded encoder {name} is not zero-offset row-major storage"
        )
    expected_stride: list[int] = []
    stride = 1
    for dimension in reversed(signature.shape):
        expected_stride.append(stride)
        stride *= dimension
    if tuple(reversed(expected_stride)) != signature.stride:
        raise ValueError(f"padded encoder {name} is not contiguous row-major storage")
    return signature._replace(shape=(tier, *signature.shape[1:]))


def _bucketed_encoder_signature(
    signature: EncoderSignature,
    *,
    live: int,
    tier: int,
) -> EncoderSignature:
    """Map an admitted live row prefix to one declared static graph contract."""
    if signature.cache_type != _GATHERED_CACHE_TYPE:
        raise TypeError(
            "padded encoder replay requires the row-major gathered-cache adapter"
        )

    def row(item: TensorSignature, name: str) -> TensorSignature:
        return _row_major_bucket_signature(item, live=live, tier=tier, name=name)

    channel = tuple(row(item, "channel") for item in signature.channel)
    time = tuple(row(item, "time") for item in signature.time)
    return signature._replace(
        mel=row(signature.mel, "mel"),
        channel=channel,
        time=time,
        valid=row(signature.valid, "valid"),
        out_offsets=row(signature.out_offsets, "out_offsets"),
        out_lengths=row(signature.out_lengths, "out_lengths"),
        prompt_index=row(signature.prompt_index, "prompt_index"),
        mel_lengths=None
        if signature.mel_lengths is None
        else row(signature.mel_lengths, "mel_lengths"),
    )


def _bucketed_cache_storage_signature(
    storage: EncoderCacheStorage,
    *,
    live: int,
    tier: int,
) -> tuple[tuple[TensorSignature, ...], ...]:
    return tuple(
        tuple(
            _row_major_bucket_signature(
                _tensor_signature(tensor), live=live, tier=tier, name="cache"
            )
            for tensor in family
        )
        for family in storage
    )


def _cuda_memory_snapshot(
    device: torch.device,
    *,
    stage: str,
    key: tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """Record diagnostic graph memory without becoming capacity authority."""
    if device.type != "cuda":
        return None
    free_bytes, total_bytes = torch.accelerator.get_memory_info(device)
    snapshot: dict[str, Any] = {
        "stage": stage,
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
        "allocated_bytes": int(torch.accelerator.memory_allocated(device)),
        "reserved_bytes": int(torch.accelerator.memory_reserved(device)),
    }
    if key is not None:
        snapshot["key"] = [key[0], key[1]]
    return snapshot


@dataclass
class _EncoderGraphEntry:
    """Stable storage and one no-argument platform graph wrapper."""

    key: tuple[int, int]
    signature: EncoderSignature
    storage_signature: tuple[tuple[TensorSignature, ...], ...]
    mel: torch.Tensor
    caches: EncoderCaches
    out_offsets: torch.Tensor
    out_lengths: torch.Tensor
    out_width: int
    prompt_index: torch.Tensor
    mel_lengths: torch.Tensor | None
    raw: torch.Tensor
    conditioned: torch.Tensor
    descriptor: Any
    wrapper: Any

    def cache_storage(self) -> EncoderCacheStorage:
        return _cache_storage(self.caches)

    def output_names(self) -> tuple[str, ...]:
        """Names of ``output_tuple``'s tensors, in its order, for diagnostics."""
        storage = self.cache_storage()
        return (
            "raw",
            "conditioned",
            *(f"channel[{i}]" for i in range(len(storage.channel))),
            *(f"time[{i}]" for i in range(len(storage.time))),
            *(f"valid[{i}]" for i in range(len(storage.valid))),
        )

    def output_tuple(self) -> tuple[torch.Tensor, ...]:
        storage = self.cache_storage()
        return (
            self.raw,
            self.conditioned,
            *storage.channel,
            *storage.time,
            *storage.valid,
        )


# Dynamo's cache limits are process-global. Nemotron enters this lock only
# during startup-owned, pre-admission compilation so nested or overlapping
# Nemotron scopes cannot restore stale values.
_COMPILER_BUDGET_LOCK = RLock()
_COMPILED_ARMS = frozenset({"compiled-static", "dense-graphed"})
_GRAPHED_ARMS = frozenset({"dense-graphed", "eager-graphed"})
_STATIC_ARMS = _COMPILED_ARMS | _GRAPHED_ARMS


# @spec PORT-PERF-009
@contextmanager
def _compiler_specialization_budget(
    specializations: int,
    *,
    exact: bool = False,
    entries_taken: int = 0,
) -> Generator[None, None, None]:
    """Scope Dynamo's process-global limits to one declared-domain call.

    ``entries_taken`` counts the cache entries other compilations of the same
    code object already hold (an earlier binding in the process); Dynamo
    counts them against the per-code-object limit, so ``exact`` permits
    exactly ``specializations`` entries beyond them."""
    if specializations <= 0:
        raise ValueError("compiler specialization budget must be positive")
    with _COMPILER_BUDGET_LOCK:
        config = torch._dynamo.config
        original_cache_size = int(config.cache_size_limit)
        original_accumulated_cache_size = int(config.accumulated_cache_size_limit)
        try:
            config.cache_size_limit = (
                entries_taken + specializations
                if exact
                else max(
                    original_cache_size,
                    specializations,
                )
            )
            config.accumulated_cache_size_limit = max(
                original_accumulated_cache_size,
                entries_taken + specializations,
            )
            yield
        finally:
            config.cache_size_limit = original_cache_size
            config.accumulated_cache_size_limit = original_accumulated_cache_size


@dataclass
class ResolvedEncoderExecution:
    """One startup selection plus its sealed static-shape authority."""

    arm: str
    transition: EncoderTransition
    warmup_geometries: tuple[int, ...] = ()
    #: The encoder capture sizes of a graphed arm (REG-MEM-030); every count
    #: from 1 to ``max_num_seqs`` for ``compiled-static``.
    warmup_populations: tuple[int, ...] = ()
    #: The served ``encoder_capture_sizes`` of a graphed arm.
    capture_sizes_mode: str = "exact"
    _batch_invariant_mode: BatchInvariantExecution = MODE_OFF
    t_cap: int = 0
    _history_frames: int = 0
    _geometry_shapes: dict[int, EncoderGeometryShape] = field(
        default_factory=dict,
        repr=False,
    )
    _core: Any | None = field(default=None, repr=False)
    _runner_device: torch.device | None = field(default=None, repr=False)
    _invocations: int = 0
    _last_signature: EncoderSignature | None = None
    _warmup_signatures: dict[tuple[int, int], EncoderSignature] = field(
        default_factory=dict
    )
    _profile_signature: tuple[tuple[int, int], EncoderSignature] | None = None
    _allowed_signatures: frozenset[EncoderSignature] = frozenset()
    _active_cell: tuple[int, int] | None = None
    _sealed: bool = False
    _failed: bool = False
    _model_state: CompilerModelState | None = None
    # Direct native callable for eager-graphed; compiled callable for older arms.
    _compiled_transition: EncoderTransition | None = field(default=None, repr=False)
    _vllm_config: Any | None = field(default=None, repr=False)
    _graph_runtime: GraphRuntime | None = field(default=None, repr=False)
    _graph_entries: dict[tuple[Any, ...], _EncoderGraphEntry] = field(
        default_factory=dict,
        repr=False,
    )
    _staging_cell: tuple[int, int] | None = field(default=None, repr=False)
    _pending_graph_entries: dict[tuple[Any, ...], _EncoderGraphEntry] = field(
        default_factory=dict,
        repr=False,
    )
    _memory_diagnostics: list[dict[str, Any]] = field(
        default_factory=list,
        repr=False,
    )
    #: Set while :meth:`profile_uncaptured_cell` authorizes the uncaptured
    #: transition of a sealed graphed arm whose graphs are not captured.
    _uncaptured_active: bool = field(default=False, repr=False)
    #: A compiled arm's frames as they compiled: ``(geometry, singleton,
    #: wall seconds of the call that traced and compiled the frame)``.
    _compiled_frames: list[tuple[int, bool, float]] = field(
        default_factory=list, repr=False
    )
    _uncaptured_transitions: dict[tuple[Any, ...], EncoderTransition] = field(
        default_factory=dict, repr=False
    )
    #: The graph pool of the capture in progress (core's capture hook).
    _capture_graph_pool: Any = field(default=None, repr=False)
    #: The cell :meth:`capture_graph_domain` is staging or capturing; still
    #: set after a failed capture, for its diagnosis.
    capture_in_progress: tuple[int, int] | None = field(default=None, repr=False)

    @property
    def ready(self) -> bool:
        """Whether the selected arm is safe to admit served work."""
        if self.arm == "eager":
            return True
        if self.arm in _GRAPHED_ARMS:
            expected = {
                (geometry, population)
                for geometry in self.warmup_geometries
                for population in self.warmup_populations
            }
            return (
                self._sealed
                and set(self._graph_entries)
                == {self.graph_key("cuda", cell) for cell in expected}
                and not self._failed
            )
        return self._sealed and not self._failed

    @property
    def graphs_present(self) -> bool:
        """Whether every published graph entry's wrapper holds its graph."""
        return all(
            wrapper_holds_graph(entry.wrapper, entry.descriptor)
            for entry in self._graph_entries.values()
        )

    def graph_key(self, kind: str, cell: tuple[int, int]) -> tuple[Any, ...]:
        """@spec PORT-PREC-019, PORT-PREC-025: preserve the off-mode cell tuple."""
        return self._batch_invariant_mode.graph_key(kind, cell)

    @property
    def cell_active(self) -> bool:
        """Whether product-owned startup code authorized the current call."""
        return self._active_cell is not None

    def warmup_cell(
        self,
        *,
        geometry: int,
        population: int,
        invoke: Callable[[], Any],
    ) -> None:
        """Execute and attest exactly one transition invocation for a cell."""
        if self.arm not in _STATIC_ARMS:
            raise ValueError("encoder warmup cells require a static encoder arm")
        self._raise_if_failed()
        if self._sealed:
            raise ValueError(f"{self.arm} encoder execution is already sealed")
        cell = (int(geometry), int(population))
        if cell in self._warmup_signatures:
            raise ValueError(f"encoder warmup cell {cell} was repeated")
        if cell[0] not in self.warmup_geometries:
            raise ValueError(f"encoder warmup geometry {cell[0]} was not declared")
        if cell[1] not in self.warmup_populations:
            raise ValueError(f"encoder warmup population {cell[1]} was not declared")
        try:
            before = self._invocations
            self._invoke_declared_cell(cell=cell, invoke=invoke)
            if self._invocations != before + 1 or self._last_signature is None:
                raise ValueError(
                    "encoder warmup cell must execute exactly one transition"
                )
            observed_population = self._last_signature.mel.shape[0]
            if observed_population != cell[1]:
                raise ValueError(
                    "encoder warmup population differs from executed batch"
                )
            if self._profile_signature is not None:
                profile_cell, profile_signature = self._profile_signature
                if cell == profile_cell and self._last_signature != profile_signature:
                    raise ValueError(
                        "encoder warmup signature differs from memory profile"
                    )
            self._assert_model_state()
            self._warmup_signatures[cell] = self._last_signature
        except Exception:
            self._discard()
            raise

    def profile_cell(
        self,
        *,
        geometry: int,
        population: int,
        invoke: Callable[[], _Result],
    ) -> _Result:
        """Authorize and attest the sole activation-memory profile cell."""
        if self.arm not in _STATIC_ARMS:
            return invoke()
        self._raise_if_failed()
        if self._sealed:
            raise ValueError(f"{self.arm} encoder execution is already sealed")
        if self._profile_signature is not None:
            raise ValueError(f"{self.arm} encoder memory profile was repeated")
        cell = (int(geometry), int(population))
        try:
            before = self._invocations
            result = self._invoke_declared_cell(cell=cell, invoke=invoke)
            if self._invocations != before + 1 or self._last_signature is None:
                raise ValueError(
                    "encoder memory profile must execute exactly one transition"
                )
            self._assert_model_state()
            self._profile_signature = (cell, self._last_signature)
            return result
        except Exception:
            self._discard()
            raise

    # @spec PORT-PERF-009, PORT-PERF-011
    def profile_ready_cell(
        self,
        *,
        geometry: int,
        population: int,
        invoke: Callable[[], _Result],
    ) -> _Result:
        """Profile transient work with the complete execution inventory resident."""
        self._raise_if_failed()
        if not self.ready:
            raise ValueError("final encoder memory profile requires a ready domain")
        cell = (int(geometry), int(population))
        try:
            self._assert_model_state()
            before = self._invocations
            result = self._invoke_declared_cell(cell=cell, invoke=invoke)
            if (
                self._invocations != before + 1
                or self._last_signature != self._warmup_signatures.get(cell)
            ):
                raise ValueError(
                    "final encoder memory profile differs from its sealed signature"
                )
            self._assert_model_state()
            return result
        except Exception:
            self._discard()
            raise

    def _invoke_declared_cell(
        self,
        *,
        cell: tuple[int, int],
        invoke: Callable[[], _Result],
    ) -> _Result:
        if cell[0] not in self.warmup_geometries:
            raise ValueError(f"encoder geometry {cell[0]} was not declared")
        if cell[1] not in self.warmup_populations:
            raise ValueError(f"encoder population {cell[1]} was not declared")
        if self._active_cell is not None:
            raise ValueError(f"{self.arm} encoder cell invocation overlapped")
        self._active_cell = cell
        try:
            with torch.inference_mode():
                return invoke()
        finally:
            self._active_cell = None

    def _raise_if_failed(self) -> None:
        if self._failed:
            raise ValueError(f"{self.arm} encoder authority is failed and discarded")

    def _discard(self) -> None:
        self._failed = True
        self._sealed = False
        self._warmup_signatures.clear()
        self._profile_signature = None
        self._allowed_signatures = frozenset()
        self._graph_entries.clear()
        self._pending_graph_entries.clear()
        self._uncaptured_transitions.clear()
        self._staging_cell = None
        self._capture_graph_pool = None

    def _materialize_preprofile_state(
        self,
        out_width: int,
    ) -> None:
        if self._core is None or self.t_cap <= 0:
            raise ValueError(f"{self.arm} encoder positional capacity is unavailable")
        required = int(out_width) + self._history_frames
        if required > self.t_cap:
            raise ValueError(
                "encoder.pos_enc.pe capacity is smaller than the transition window: "
                f"required={required}, declared={self.t_cap}"
            )
        self._assert_native_projection_state()
        if self._model_state is not None:
            return
        encoder = self._core.encoder
        activation_dtype = self._core.policy.dtype_for("encoder_compute")
        runner_device = _compiled_transition_runner_device(
            self._core,
            activation_dtype=activation_dtype,
        )
        reference = torch.empty(
            (),
            dtype=activation_dtype,
            device=runner_device,
        )
        encoder.pos_enc._extend(self.t_cap, reference)
        positional = encoder.pos_enc.pe
        expected_width = 2 * self.t_cap - 1
        if (
            tuple(positional.shape) != (1, expected_width, int(encoder.pos_enc.d_model))
            or positional.dtype != reference.dtype
            or positional.device != reference.device
            or positional.layout != torch.strided
        ):
            raise ValueError(
                "encoder.pos_enc.pe materialization differs from declared capacity or "
                "activation metadata"
            )
        dispatch_keys = str(torch._C._dispatch_keys(positional))
        if "Autograd" in dispatch_keys or "ADInplaceOrView" in dispatch_keys:
            raise ValueError(
                "encoder.pos_enc.pe materialization is outside serving inference mode"
            )
        prepare_projections = getattr(
            encoder, "prepare_stream_relative_position_projections", None
        )
        if self.arm in _COMPILED_ARMS and callable(prepare_projections):
            prepare_projections(
                out_widths=tuple(
                    shape.out_width for shape in self._geometry_shapes.values()
                ),
                cache_len=self._history_frames,
                reference=reference,
            )
        self._runner_device = runner_device
        self._model_state = _compiled_transition_model_state(self._core)

    def _assert_native_projection_state(self) -> None:
        if self.arm != "eager-graphed" or self._core is None:
            return
        encoder = self._core.encoder
        if getattr(encoder, "_stream_relative_position_lengths", ()) or any(
            name.rsplit(".", 1)[-1].startswith("_stream_relative_position_")
            for name, _buffer in encoder.named_buffers()
        ):
            raise ValueError(
                "eager-graphed encoder rejects prepared learned position projections"
            )

    def _assert_model_state(self) -> None:
        self._assert_native_projection_state()
        if self._core is None or self._model_state is None:
            raise ValueError(f"{self.arm} encoder model state was not materialized")
        changed = _changed_model_state_name(
            self._model_state,
            _compiled_transition_model_state(self._core),
        )
        if changed is not None:
            raise ValueError(f"{self.arm} encoder model state changed at {changed}")

    # @spec PORT-PERF-009
    def warmup_domain(
        self,
        *,
        expected_cells: tuple[tuple[int, int], ...],
        invoke: Callable[[int, int], Any],
    ) -> None:
        """Warm and seal the complete finite exact-shape domain. A graphed arm's
        graphs are captured later, by :meth:`capture_graph_domain`."""
        if self.arm not in _STATIC_ARMS:
            raise ValueError("encoder warmup domain requires a static encoder arm")
        self._raise_if_failed()
        if self._sealed:
            raise ValueError(f"{self.arm} encoder execution is already sealed")
        if self._warmup_signatures:
            raise ValueError(f"{self.arm} encoder warmup already started")
        cells = tuple(
            (int(geometry), int(population)) for geometry, population in expected_cells
        )
        if not cells:
            raise ValueError(f"{self.arm} encoder warmup domain is empty")
        if len(set(cells)) != len(cells):
            raise ValueError(f"{self.arm} encoder warmup cells repeat")
        expected_domain = {
            (geometry, population)
            for geometry in self.warmup_geometries
            for population in self.warmup_populations
        }
        if set(cells) != expected_domain:
            missing = sorted(expected_domain - set(cells))
            unexpected = sorted(set(cells) - expected_domain)
            raise ValueError(
                f"{self.arm} encoder warmup domain differs from authority: "
                f"missing={missing}, unexpected={unexpected}"
            )
        try:
            if self._model_state is not None:
                self._assert_model_state()
            for geometry, population in cells:

                def invoke_cell(
                    geometry: int = geometry,
                    population: int = population,
                ) -> Any:
                    return invoke(geometry, population)

                self.warmup_cell(
                    geometry=geometry,
                    population=population,
                    invoke=invoke_cell,
                )
            self._seal()
        except Exception:
            self._discard()
            raise
        if self.arm in _COMPILED_ARMS:
            _log_compile_attribution(self)

    @property
    def warmed(self) -> bool:
        """Whether the domain is warmed and sealed, with a graphed arm's graphs
        possibly not captured yet (core's capture hook captures them later)."""
        if self.arm == "eager":
            return True
        return self._sealed and not self._failed

    @property
    def graphs_captured(self) -> bool:
        """Whether a graphed arm holds captured graph entries."""
        return bool(self._graph_entries)

    # @spec REG-MEM-007
    def capture_graph_domain(
        self,
        *,
        invoke: Callable[[int, int], Any],
        stream: Any = None,
        graph_pool: Any = None,
    ) -> None:
        """Capture a graphed arm's graph at every declared cell, over the
        sealed domain. ``stream`` and
        ``graph_pool`` (core's capture hook) capture on that stream into that
        pool; by default core's capture context picks the stream and the
        wrapper its global pool. A failure discards the graphs this call
        created and keeps the sealed domain, so a later call can capture again.
        """
        if self.arm not in _GRAPHED_ARMS:
            return
        self._raise_if_failed()
        cells = tuple(
            (geometry, population)
            for geometry in self.warmup_geometries
            for population in self.warmup_populations
        )
        try:
            if self.arm == "dense-graphed":
                # Initial warmup compiles the frames per geometry. After
                # sealing, staging and capture must reuse exactly that
                # compiler domain: no compile inside a capture.
                with torch._dynamo.config.patch(error_on_recompile=True):
                    self._capture_graph_domain(
                        cells=cells, invoke=invoke, stream=stream, graph_pool=graph_pool
                    )
            else:
                self._capture_graph_domain(
                    cells=cells, invoke=invoke, stream=stream, graph_pool=graph_pool
                )
        except Exception:
            self.release_graphs()
            raise
        self.capture_in_progress = None

    def release_graphs(self) -> None:
        """Drop every graph entry, its buffers and the uncaptured transitions
        over them, keeping the sealed domain: a capture core releases
        (``clear_cudagraphs``, ``shutdown``) or a failed capture call."""
        self._graph_entries.clear()
        self._pending_graph_entries.clear()
        self._uncaptured_transitions.clear()
        self._staging_cell = None
        self._capture_graph_pool = None

    def profile_uncaptured_cell(
        self,
        *,
        geometry: int,
        population: int,
        invoke: Callable[[], _Result],
    ) -> _Result:
        """Profile one cell over the uncaptured transition, before core's
        capture hook captures the graphs: the sealed domain's signature, no
        graph replay, no staging."""
        self._raise_if_failed()
        if not self.warmed:
            raise ValueError("uncaptured encoder memory profile requires a warmed domain")
        cell = (int(geometry), int(population))
        try:
            self._assert_model_state()
            before = self._invocations
            self._uncaptured_active = True
            try:
                result = self._invoke_declared_cell(cell=cell, invoke=invoke)
            finally:
                self._uncaptured_active = False
            if (
                self._invocations != before + 1
                or self._last_signature != self._warmup_signatures.get(cell)
            ):
                raise ValueError(
                    "uncaptured encoder memory profile differs from its sealed signature"
                )
            self._assert_model_state()
            return result
        except Exception:
            self._discard()
            raise

    # @spec TXG-CAP-003
    def uncaptured_transition(self, *, geometry: int, count: int) -> EncoderTransition:
        """The transition for one CHUNK count, run eagerly (no graph replay)
        over the storage of the entry a served bucket of ``count`` rows
        replays, for a capture that encloses it: the entry of capture size
        ``capture_size_for(count)``, with the bucket's rows first and masked
        rows after them, staged by the code a served padded replay runs
        (REG-MEM-031). The callable carries that size as ``capture_size``,
        refuses a bucket of any other count or signature, or any call once the
        domain is discarded, before staging, and is returned
        for the count until the graphs are released; counts that share a
        size share the entry, not the callable."""
        count = int(count)
        key = self.graph_key("cuda", (int(geometry), count))
        transition = self._uncaptured_transitions.get(key)
        if transition is not None:
            return transition
        size = capture_size_for(count, self.warmup_populations)
        entry = self._graph_entries.get(self.graph_key("cuda", (int(geometry), size)))
        if entry is None:
            raise ValueError(
                f"no captured encoder entry at geometry={geometry} size={size} "
                f"for count={count}"
            )

        def transition(
            mel: torch.Tensor,
            caches: EncoderCaches,
            out_offsets: torch.Tensor,
            out_lengths: torch.Tensor,
            out_width: int,
            prompt_index: torch.Tensor,
            mel_lengths: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # As the served path does: a discarded domain stages nothing, even
            # through a callable handed out before the discard.
            self._raise_if_failed()
            signature = _encoder_signature(
                mel,
                caches,
                out_offsets,
                out_lengths,
                out_width,
                prompt_index,
                mel_lengths,
            )
            rows = signature.mel.shape[0] if signature.mel.shape else None
            if rows != count:
                raise ValueError(
                    f"uncaptured encoder transition at count {count} received a "
                    f"bucket of {rows} rows"
                )
            if size != count:
                signature = _bucketed_encoder_signature(
                    signature, live=count, tier=size
                )
            if signature != entry.signature:
                raise ValueError(
                    "uncaptured encoder transition differs from its captured entry"
                )
            runtime = self._graph_runtime
            assert runtime is not None
            if size == count:
                return self._stage_and_call(
                    entry,
                    mel=mel,
                    caches=caches,
                    out_offsets=out_offsets,
                    out_lengths=out_lengths,
                    prompt_index=prompt_index,
                    mel_lengths=mel_lengths,
                    mode=runtime.eager_mode,
                )
            return self._stage_padded_and_call(
                entry,
                live=count,
                mel=mel,
                caches=caches,
                out_offsets=out_offsets,
                out_lengths=out_lengths,
                prompt_index=prompt_index,
                mel_lengths=mel_lengths,
                mode=runtime.eager_mode,
            )

        transition.capture_size = size  # type: ignore[attr-defined]
        self._uncaptured_transitions[key] = transition
        return transition

    def _seal(self) -> None:
        """Seal the exact signatures proven by product-owned warmup."""
        if self.arm not in _STATIC_ARMS:
            return
        self._assert_model_state()
        expected = {
            (geometry, population)
            for geometry in self.warmup_geometries
            for population in self.warmup_populations
        }
        observed = set(self._warmup_signatures)
        if observed != expected:
            missing = sorted(expected - observed)
            unexpected = sorted(observed - expected)
            raise ValueError(
                f"{self.arm} encoder warmup cells differ from authority: "
                f"missing={missing}, unexpected={unexpected}"
            )
        if self.arm in _COMPILED_ARMS:
            self._assert_compiled_frames()
        self._allowed_signatures = frozenset(self._warmup_signatures.values())
        self._sealed = True

    # @spec REG-MEM-030
    def _assert_compiled_frames(self) -> None:
        """A compiled arm's warm-up compiled exactly its frame inventory: per
        geometry one singleton frame, plus one batch-dynamic frame when the
        largest population is at least 2. Anything else (no frame because
        compilation is disabled, or a frame missing or repeated) fails, so
        the arm never runs eagerly under its compiled name."""
        dynamic = max(self.warmup_populations) >= 2
        expected = sorted(
            (geometry, singleton)
            for geometry in self.warmup_geometries
            for singleton in ((True, False) if dynamic else (True,))
        )
        compiled = sorted(
            (geometry, singleton) for geometry, singleton, _ in self._compiled_frames
        )
        if compiled != expected:

            def names(frames: list[tuple[int, bool]]) -> list[str]:
                return [
                    f"geometry {geometry} "
                    + ("singleton" if singleton else "batch-dynamic")
                    for geometry, singleton in frames
                ]

            raise ValueError(
                f"{self.arm} encoder warm-up compiled frames {names(compiled)}, "
                f"expected {names(expected)} (one singleton frame per geometry, "
                "plus one batch-dynamic frame when max_num_seqs is at least 2); "
                "torch.compile may be disabled (TORCHDYNAMO_DISABLE or "
                "TORCH_COMPILE_DISABLE), which the compiled encoder arms do not "
                "support: select encoder_execution_arm eager-graphed"
            )

    def _seed_graph_entry(
        self, entry: _EncoderGraphEntry, *, variant: str = "full"
    ) -> None:
        """Restore row/position-varying inputs for full or mixed history parity."""
        if variant not in {"full", "mixed"}:
            raise ValueError(f"unknown encoder graph parity variant {variant!r}")
        population = int(entry.mel.shape[0])
        rows = torch.arange(population, dtype=torch.int64, device=entry.mel.device)
        storage = entry.cache_storage()
        for index, tensor in enumerate((entry.mel, *storage.channel, *storage.time)):
            # This runs outside capture and never replaces compiler-visible storage.
            tensor.copy_(_seed_values(tensor.shape, index, tensor.device))
        valid = (
            torch.full_like(rows, self._history_frames)
            if variant == "full"
            else rows.remainder(self._history_frames + 1)
        )
        for tensor in storage.valid:
            tensor.copy_(valid.reshape(tensor.shape).to(tensor.dtype))
        if entry.out_width <= 0:
            raise ValueError("graphed encoder output width must be positive")
        mel_width = int(entry.mel.shape[-1])
        if variant == "full":
            entry.out_offsets.copy_(rows.remainder(2) * min(2, entry.out_width - 1))
            entry.out_lengths.copy_(entry.out_width - entry.out_offsets)
            if entry.mel_lengths is not None:
                entry.mel_lengths.fill_(mel_width)
        else:
            zero_rows = rows.remainder(2) == 0
            entry.out_offsets.copy_(torch.where(zero_rows, min(2, entry.out_width), 0))
            entry.out_lengths.copy_(torch.where(zero_rows, 0, entry.out_width))
            if entry.mel_lengths is not None:
                # Partial widths exercise the captured subsampling mask.
                entry.mel_lengths.copy_((mel_width - rows.remainder(8)).clamp(min=1))
        # Transition warmup established this authority before graph parity.
        core = self._core
        assert core is not None
        entry.prompt_index.copy_(rows.remainder(core.lid.num_prompts))
        entry.raw.zero_()
        entry.conditioned.zero_()

    def _new_graph_entry(
        self,
        *,
        cell: tuple[int, int],
        signature: EncoderSignature,
        mel: torch.Tensor,
        caches: EncoderCaches,
        out_offsets: torch.Tensor,
        out_lengths: torch.Tensor,
        out_width: int,
        prompt_index: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
    ) -> _EncoderGraphEntry:
        run_transition = self._compiled_transition
        runtime = self._graph_runtime
        if run_transition is None or runtime is None or self._vllm_config is None:
            raise ValueError("graphed encoder runtime authority is unavailable")
        # Cells of one geometry borrow leading rows of the largest staged
        # population's storage. Replays are serial and copy out before return.
        bank = self._graph_bank(cell)
        if bank is None:
            empty_like = getattr(caches, "empty_like", None)
            if not callable(empty_like):
                raise TypeError("graphed encoder caches require empty_like()")
            stable_caches = empty_like()
        else:
            narrow_rows = getattr(bank.caches, "narrow_rows", None)
            if not callable(narrow_rows):
                raise TypeError("graphed encoder caches require narrow_rows()")
            stable_caches = narrow_rows(cell[1])
        if type(stable_caches) is not type(caches):
            raise TypeError("graphed encoder cache factory changed adapter class")
        caller_storage = _cache_storage(caches)
        stable_storage = _cache_storage(stable_caches)
        caller_storage_signature = _cache_storage_signature(caller_storage)
        if _cache_storage_signature(stable_storage) != caller_storage_signature:
            raise ValueError("graphed encoder cache factory changed tensor layout")

        def stable(tensor: torch.Tensor, name: str) -> torch.Tensor:
            return (
                torch.empty_like(tensor)
                if bank is None
                else _bank_rows(getattr(bank, name), tensor)
            )

        stable_mel = stable(mel, "mel")
        stable_offsets = stable(out_offsets, "out_offsets")
        stable_lengths = stable(out_lengths, "out_lengths")
        stable_prompt = stable(prompt_index, "prompt_index")
        stable_mel_lengths = (
            None if mel_lengths is None else stable(mel_lengths, "mel_lengths")
        )
        descriptor = runtime.descriptor_factory(cell[1])

        # Discover result layouts before allocating strong graph outputs. This
        # executes the already-sealed transition on graph-owned scratch.
        provisional = _EncoderGraphEntry(
            key=cell,
            signature=signature,
            storage_signature=caller_storage_signature,
            mel=stable_mel,
            caches=stable_caches,
            out_offsets=stable_offsets,
            out_lengths=stable_lengths,
            out_width=int(out_width),
            prompt_index=stable_prompt,
            mel_lengths=stable_mel_lengths,
            raw=torch.empty(0, dtype=mel.dtype, device=mel.device),
            conditioned=torch.empty(0, dtype=mel.dtype, device=mel.device),
            descriptor=descriptor,
            wrapper=None,
        )
        self._seed_graph_entry(provisional)
        with runtime.forward_context(
            None,
            self._vllm_config,
            cudagraph_runtime_mode=runtime.eager_mode,
            batch_descriptor=descriptor,
        ):
            raw, conditioned = run_transition(
                stable_mel,
                stable_caches,
                stable_offsets,
                stable_lengths,
                int(out_width),
                stable_prompt,
                stable_mel_lengths,
            )
        if not isinstance(raw, torch.Tensor) or not isinstance(
            conditioned, torch.Tensor
        ):
            raise TypeError("graphed encoder transition returned malformed outputs")
        entry = _EncoderGraphEntry(
            key=cell,
            signature=signature,
            storage_signature=caller_storage_signature,
            mel=stable_mel,
            caches=stable_caches,
            out_offsets=stable_offsets,
            out_lengths=stable_lengths,
            out_width=int(out_width),
            prompt_index=stable_prompt,
            mel_lengths=stable_mel_lengths,
            raw=stable(raw, "raw"),
            conditioned=stable(conditioned, "conditioned"),
            descriptor=descriptor,
            wrapper=None,
        )

        def run() -> tuple[torch.Tensor, ...]:
            next_raw, next_conditioned = run_transition(
                entry.mel,
                entry.caches,
                entry.out_offsets,
                entry.out_lengths,
                entry.out_width,
                entry.prompt_index,
                entry.mel_lengths,
            )
            entry.raw.copy_(next_raw)
            entry.conditioned.copy_(next_conditioned)
            return entry.output_tuple()

        entry.wrapper = runtime.wrap(run, self._vllm_config, descriptor, mel.device)
        if self._capture_graph_pool is not None:
            # Core's capture hook: capture into the pool core passes.
            entry.wrapper.graph_pool = self._capture_graph_pool
        return entry

    # @spec REG-MEM-030
    def _graph_bank(self, cell: tuple[int, int]) -> _EncoderGraphEntry | None:
        """Return the staged largest-population entry of this cell's geometry.
        Entries are matched by their own ``(geometry, count)`` key, not the
        dictionary key, which ``graph_key`` wraps in the batch-invariant mode
        tag, so the bank is shared with the mode on or off."""
        bank = max(
            (
                entry
                for entry in self._pending_graph_entries.values()
                if entry.key[0] == cell[0]
            ),
            key=lambda entry: entry.key[1],
            default=None,
        )
        if bank is not None and bank.key[1] < cell[1]:
            raise ValueError(
                "graphed encoder staging must start at the largest population"
            )
        return bank

    def _call_graph_entry(
        self,
        entry: _EncoderGraphEntry,
        *,
        mode: Any,
    ) -> tuple[torch.Tensor, ...]:
        runtime = self._graph_runtime
        if runtime is None or self._vllm_config is None:
            raise ValueError("graphed encoder runtime authority is unavailable")
        with runtime.forward_context(
            None,
            self._vllm_config,
            cudagraph_runtime_mode=mode,
            batch_descriptor=entry.descriptor,
        ):
            output = entry.wrapper()
        expected_count = len(entry.output_tuple())
        if not isinstance(output, tuple) or len(output) != expected_count:
            raise TypeError("graphed encoder wrapper returned malformed output")
        if any(not isinstance(tensor, torch.Tensor) for tensor in output):
            raise TypeError("graphed encoder wrapper returned a non-tensor output")
        return output

    @staticmethod
    def _snapshot_graph_entry(
        output: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, ...]:
        return tuple(tensor.clone() for tensor in output)

    # @spec REG-MEM-040
    @staticmethod
    def _assert_seed_outputs_finite(
        key: tuple[int, int],
        outputs: tuple[torch.Tensor, ...],
        *,
        variant: str,
        names: tuple[str, ...],
    ) -> None:
        """Refuse a self-check whose own uncaptured run is not finite: NaN
        equals nothing, so such a run cannot confirm a graph."""
        counts = {
            name: int((~torch.isfinite(tensor)).sum().item())
            for name, tensor in zip(names, outputs, strict=True)
        }
        bad = [f"{name}: {count}" for name, count in counts.items() if count]
        if bad:
            raise RuntimeError(
                "graphed encoder self-check cannot compare: the uncaptured "
                f"transition gave non-finite values at key {key} (variant "
                f"{variant}): " + "; ".join(bad)
            )

    @staticmethod
    def _describe_graph_difference(
        name: str, left: torch.Tensor, right: torch.Tensor
    ) -> str:
        """One tensor's difference, for the refusal message only.

        The refusal rule stays ``torch.equal``; this text says where and how
        the two sides differ, including non-finite values on either side
        (``torch.equal`` treats NaN as unequal to itself)."""
        if left.shape != right.shape or left.dtype != right.dtype:
            return (
                f"{name}: shape/dtype {tuple(left.shape)}/{left.dtype} against "
                f"{tuple(right.shape)}/{right.dtype}"
            )
        if not (left.is_floating_point() or left.is_complex()):
            differing = int((left != right).sum().item())
            return f"{name}: {differing} of {left.numel()} elements differ"
        lnf = ~torch.isfinite(left)
        rnf = ~torch.isfinite(right)
        both_nan = torch.isnan(left) & torch.isnan(right)
        differing = int(((left != right) & ~both_nan).sum().item())
        finite = ~(lnf | rnf)
        if bool(finite.any().item()):
            delta = (left[finite].double() - right[finite].double()).abs()
            largest = float(delta.max().item())
        else:
            largest = float("nan")
        return (
            f"{name}: {differing} of {left.numel()} elements differ (NaN equal "
            f"to NaN), largest finite abs difference {largest:.3e}, non-finite "
            f"uncaptured {int(lnf.sum().item())}, graph {int(rnf.sum().item())}"
        )

    @classmethod
    def _assert_graph_equal(
        cls,
        key: tuple[int, int],
        expected: tuple[torch.Tensor, ...],
        actual: tuple[torch.Tensor, ...],
        *,
        variant: str = "",
        comparison: str = "",
        names: tuple[str, ...] | None = None,
    ) -> None:
        if len(expected) != len(actual):
            raise RuntimeError(
                "graphed encoder capture/replay differs from uncaptured transition at "
                f"key {key}: {len(actual)} outputs against {len(expected)}"
            )
        labels = (
            names
            if names is not None and len(names) == len(expected)
            else tuple(f"output[{i}]" for i in range(len(expected)))
        )
        details = [
            cls._describe_graph_difference(label, left, right)
            for label, left, right in zip(labels, expected, actual, strict=True)
            if not torch.equal(left, right)
        ]
        if details:
            where = ", ".join(
                part
                for part in (
                    f"variant {variant}" if variant else "",
                    f"{comparison} against uncaptured" if comparison else "",
                )
                if part
            )
            raise RuntimeError(
                "graphed encoder capture/replay differs from uncaptured transition at "
                f"key {key}"
                + (f" ({where})" if where else "")
                + ": "
                + "; ".join(details)
            )

    def _capture_graph_entry(self, entry: _EncoderGraphEntry) -> None:
        runtime = self._graph_runtime
        if runtime is None:
            raise ValueError("graphed encoder runtime authority is unavailable")
        for variant in ("full", "mixed"):
            self._seed_graph_entry(entry, variant=variant)
            eager = self._snapshot_graph_entry(
                self._call_graph_entry(entry, mode=runtime.eager_mode)
            )
            self._assert_seed_outputs_finite(
                entry.key, eager, variant=variant, names=entry.output_names()
            )
            self._seed_graph_entry(entry, variant=variant)
            # Capture records work without executing it. Subsequent variants
            # reuse the same graph with changed contents and control values.
            if variant == "full":
                self._call_graph_entry(entry, mode=runtime.graph_mode)
                self._seed_graph_entry(entry, variant=variant)
            captured = self._snapshot_graph_entry(
                self._call_graph_entry(entry, mode=runtime.graph_mode)
            )
            self._assert_graph_equal(
                entry.key,
                eager,
                captured,
                variant=variant,
                comparison="captured",
                names=entry.output_names(),
            )
            self._seed_graph_entry(entry, variant=variant)
            replayed = self._snapshot_graph_entry(
                self._call_graph_entry(entry, mode=runtime.graph_mode)
            )
            self._assert_graph_equal(
                entry.key,
                eager,
                replayed,
                variant=variant,
                comparison="replayed",
                names=entry.output_names(),
            )

    def _record_memory_diagnostic(
        self, device: torch.device, *, stage: str, key: tuple[int, int] | None = None
    ) -> None:
        """Keep diagnostics best-effort, including after an allocator failure."""
        try:
            snapshot = _cuda_memory_snapshot(device, stage=stage, key=key)
        except Exception as error:
            snapshot = {"stage": stage, "diagnostic_error": str(error)}
            if key is not None:
                snapshot["key"] = list(key)
        if snapshot is not None:
            self._memory_diagnostics.append(snapshot)

    def _capture_graph_domain(
        self,
        *,
        cells: tuple[tuple[int, int], ...],
        invoke: Callable[[int, int], Any],
        stream: Any = None,
        graph_pool: Any = None,
    ) -> None:
        if self.arm not in _GRAPHED_ARMS or not self._sealed:
            raise ValueError("encoder graph capture requires a sealed static domain")
        if self._graph_entries or self._pending_graph_entries:
            raise ValueError("graphed encoder capture was repeated")
        self._capture_graph_pool = graph_pool
        # Largest populations first: they own each geometry's storage bank,
        # and capture into the shared graph pool proceeds from the largest.
        cells = tuple(
            sorted(
                cells,
                key=lambda cell: cell[1],
                reverse=True,
            )
        )
        runtime = self._graph_runtime
        device = self._runner_device
        if runtime is None or device is None:
            raise ValueError("graphed encoder runtime device is unavailable")
        stage = "staging"
        cell: tuple[int, int] | None = None
        try:
            self._record_memory_diagnostic(device, stage="before-staging")
            for cell in cells:
                self.capture_in_progress = cell
                self._staging_cell = cell
                staging_cell = cell
                try:

                    def invoke_cell(cell: tuple[int, int] = staging_cell) -> Any:
                        return invoke(cell[0], cell[1])

                    self._invoke_declared_cell(
                        cell=cell,
                        invoke=invoke_cell,
                    )
                finally:
                    self._staging_cell = None
                if self.graph_key("cuda", cell) not in self._pending_graph_entries:
                    raise ValueError(
                        f"encoder graph staging cell {cell} did not execute"
                    )
            self._record_memory_diagnostic(device, stage="after-staging")
            self._assert_model_state()

            stage = "capture"
            cell = None
            # @spec REG-MEM-007: capture through core's graph-capture context,
            # on the stream core's capture hook passes when it passes one.
            with torch.inference_mode(), runtime.capture_scope(device, stream):
                for cell in cells:
                    self.capture_in_progress = cell
                    entry = self._pending_graph_entries[self.graph_key("cuda", cell)]
                    self._capture_graph_entry(entry)
                    self._record_memory_diagnostic(
                        device, stage="after-capture", key=cell
                    )
                cell = None
                runtime.sync(device)
            self._assert_model_state()
            self._graph_entries = dict(self._pending_graph_entries)
            self._pending_graph_entries.clear()
            self._capture_graph_pool = None
            self._record_memory_diagnostic(device, stage="after-all-captures")
        except Exception:
            # Neither the allocator probe nor a logging handler may replace the
            # causal startup exception. capture_graph_domain releases the
            # partial graphs; a failed preparation discards the authority.
            try:
                self._record_memory_diagnostic(
                    device, stage=f"failure-{stage}", key=cell
                )
                logger.error(
                    "graphed encoder startup failed: memory_diagnostics=%s",
                    json.dumps(self._memory_diagnostics),
                )
            except Exception:
                pass
            raise

    def _stage_graph_entry(
        self,
        *,
        cell: tuple[int, int],
        signature: EncoderSignature,
        mel: torch.Tensor,
        caches: EncoderCaches,
        out_offsets: torch.Tensor,
        out_lengths: torch.Tensor,
        out_width: int,
        prompt_index: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
    ) -> None:
        if self.graph_key("cuda", cell) in self._pending_graph_entries:
            raise ValueError(f"encoder graph staging cell {cell} was repeated")
        expected_signature = self._warmup_signatures.get(cell)
        if expected_signature is None or signature != expected_signature:
            raise ValueError(
                "encoder graph staging signature differs from transition warmup"
            )
        self._pending_graph_entries[self.graph_key("cuda", cell)] = (
            self._new_graph_entry(
                cell=cell,
                signature=signature,
                mel=mel,
                caches=caches,
                out_offsets=out_offsets,
                out_lengths=out_lengths,
                out_width=out_width,
                prompt_index=prompt_index,
                mel_lengths=mel_lengths,
            )
        )

    def _replay_graph_entry(
        self,
        *,
        signature: EncoderSignature,
        mel: torch.Tensor,
        caches: EncoderCaches,
        out_offsets: torch.Tensor,
        out_lengths: torch.Tensor,
        prompt_index: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        matches = [
            entry
            for entry in self._graph_entries.values()
            if entry.signature == signature
        ]
        if not matches:
            raise ValueError("graphed encoder signature was not captured")
        if len(matches) != 1:
            raise ValueError("graphed encoder signature maps to multiple graph keys")
        entry = matches[0]
        # The cache adapter class and storage signature are checked by
        # _stage_and_call, before any staging.

        # The finalized model is immutable through this execution domain's
        # lifetime, as in compiled-static. Reconfiguration requires a fresh
        # worker; serving does not traverse all model tensors on every replay.

        # All validation precedes staging, so an unknown key/signature cannot
        # mutate caller or graph scratch. The graph mutates only entry storage.
        runtime = self._graph_runtime
        if runtime is None:
            raise ValueError("graphed encoder runtime authority is unavailable")
        return self._stage_and_call(
            entry,
            mel=mel,
            caches=caches,
            out_offsets=out_offsets,
            out_lengths=out_lengths,
            prompt_index=prompt_index,
            mel_lengths=mel_lengths,
            mode=runtime.graph_mode,
        )

    def _stage_and_call(
        self,
        entry: _EncoderGraphEntry,
        *,
        mel: torch.Tensor,
        caches: EncoderCaches,
        out_offsets: torch.Tensor,
        out_lengths: torch.Tensor,
        prompt_index: torch.Tensor,
        mel_lengths: torch.Tensor | None,
        mode: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage the caller's inputs into ``entry``'s storage, run its wrapper
        in ``mode`` (the graph mode replays; the eager mode runs the uncaptured
        transition over the same storage) and stage the caches back out."""
        if type(caches) is not type(entry.caches):
            raise TypeError("graphed encoder cache adapter class changed")
        caller_storage = _cache_storage(caches)
        if _cache_storage_signature(caller_storage) != entry.storage_signature:
            raise ValueError("graphed encoder cache storage signature changed")
        with phase("port.encode.stage_in"):
            entry.mel.copy_(mel)
            _copy_cache_storage_(entry.cache_storage(), caller_storage)
            entry.out_offsets.copy_(out_offsets)
            entry.out_lengths.copy_(out_lengths)
            entry.prompt_index.copy_(prompt_index)
            if entry.mel_lengths is not None and mel_lengths is not None:
                entry.mel_lengths.copy_(mel_lengths)
        with phase("port.encode.replay"):
            self._call_graph_entry(entry, mode=mode)
        with phase("port.encode.stage_out"):
            _copy_cache_storage_(caller_storage, entry.cache_storage())
            return entry.raw.clone(), entry.conditioned.clone()

    # @spec REG-MEM-032, REG-MEM-034
    def _replay_padded_graph_entry(
        self,
        *,
        signature: EncoderSignature,
        live: int,
        tier: int,
        mel: torch.Tensor,
        caches: EncoderCaches,
        out_offsets: torch.Tensor,
        out_lengths: torch.Tensor,
        prompt_index: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replay the entry of capture size ``tier`` for a validated bucket of
        ``live`` rows: the bucket's rows in rows ``0..live-1``, masked rows
        after them; only the bucket's rows leave the entry. A replay failure
        propagates and keeps the domain, as the exact path's does."""
        normalized = _bucketed_encoder_signature(signature, live=live, tier=tier)
        matches = [
            entry
            for entry in self._graph_entries.values()
            if entry.signature == normalized
        ]
        if len(matches) != 1:
            raise ValueError("padded encoder signature has no unique captured graph")
        entry = matches[0]
        if entry.key[1] != tier:
            raise ValueError(
                f"padded encoder graph has capture size {entry.key[1]}, "
                f"expected {tier} for a bucket of {live} rows"
            )
        runtime = self._graph_runtime
        if runtime is None:
            raise ValueError("graphed encoder runtime authority is unavailable")
        return self._stage_padded_and_call(
            entry,
            live=live,
            mel=mel,
            caches=caches,
            out_offsets=out_offsets,
            out_lengths=out_lengths,
            prompt_index=prompt_index,
            mel_lengths=mel_lengths,
            mode=runtime.graph_mode,
        )

    # @spec REG-MEM-031
    def _stage_padded_and_call(
        self,
        entry: _EncoderGraphEntry,
        *,
        live: int,
        mel: torch.Tensor,
        caches: EncoderCaches,
        out_offsets: torch.Tensor,
        out_lengths: torch.Tensor,
        prompt_index: torch.Tensor,
        mel_lengths: torch.Tensor | None,
        mode: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage a validated bucket of ``live`` rows into ``entry``'s storage,
        rows ``0..live-1``, with masked rows after them; run the entry's
        wrapper in ``mode`` (the graph mode replays, the served padded path;
        the eager mode runs the uncaptured transition over the same storage, a
        transaction-graph chunk cell's nested encoder); and copy back and
        return only the bucket's rows. A failure propagates and keeps the
        domain, as the exact path's does."""
        tier = entry.key[1]
        if type(caches) is not type(entry.caches):
            raise TypeError(
                "padded encoder cache adapter differs from its captured graph"
            )
        caller_storage = _cache_storage(caches)
        if (
            _bucketed_cache_storage_signature(caller_storage, live=live, tier=tier)
            != entry.storage_signature
        ):
            raise ValueError(
                "padded encoder cache storage differs from its captured graph"
            )
        graph_storage = entry.cache_storage()
        copies = tuple(
            (destination, source)
            for destination_family, source_family in zip(
                graph_storage, caller_storage, strict=True
            )
            for destination, source in zip(
                destination_family, source_family, strict=True
            )
        )
        controls = [
            (entry.mel, mel),
            (entry.out_offsets, out_offsets),
            (entry.out_lengths, out_lengths),
            (entry.prompt_index, prompt_index),
        ]
        with phase("port.encode.stage_in"):
            # Masked rows: zero mel, caches (valid 0), output offsets and
            # lengths and prompt index, written on every replay so no row
            # depends on an earlier step; any finite value would do, since
            # the graph has no value-dependent control flow and every encoder
            # operation is row-local.
            for destination, source in (*controls, *copies):
                destination[live:].zero_()
                destination[:live].copy_(source)
            if entry.mel_lengths is not None and mel_lengths is not None:
                # A masked row reads the full mel width, as the full seed does.
                entry.mel_lengths[live:].fill_(int(entry.mel.shape[-1]))
                entry.mel_lengths[:live].copy_(mel_lengths)
        with phase("port.encode.replay"):
            self._call_graph_entry(entry, mode=mode)
        with phase("port.encode.stage_out"):
            for source, destination in copies:
                destination[:live].copy_(source[:live])
            return entry.raw[:live].clone(), entry.conditioned[:live].clone()

    def ready_receipt(self) -> dict[str, Any]:
        """Return the machine-readable resolved-arm readiness receipt."""
        receipt: dict[str, Any] = {
            "arm": self.arm,
            "ready": self.ready,
            "warmup_cells": [
                [geometry, population]
                for geometry, population in sorted(self._warmup_signatures)
            ],
            "warmup_geometries": list(self.warmup_geometries),
            "warmup_populations": list(self.warmup_populations),
        }
        if self.arm in _GRAPHED_ARMS:
            receipt["captured_keys"] = [
                list(key) for key in sorted(self._graph_entries)
            ]
        if self.arm in _GRAPHED_ARMS:
            receipt["encoder_capture_sizes"] = self.capture_sizes_mode
            receipt["capture_sizes"] = list(self.warmup_populations)
        if self._memory_diagnostics:
            receipt["memory_diagnostics"] = list(self._memory_diagnostics)
        if (
            self._core is not None
            and getattr(self._core.policy, "encoder_compute_override", None) == "fp16"
        ):
            receipt["precision_policy"] = self._core.policy.identifier
            receipt["precision_policy_hash"] = self._core.policy.content_hash
        return self._batch_invariant_mode.readiness_receipt(receipt)


def execute_encoder_transition(
    core: NemotronASRCore,
    mel: torch.Tensor,
    caches: EncoderCaches,
    out_offsets: torch.Tensor,
    out_lengths: torch.Tensor,
    out_width: int,
    prompt_index: torch.Tensor,
    mel_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the exact cache-aware encoder and conditioning transition.

    ``mel_lengths`` selects the length-masked subsampling for rows whose
    valid mel width is shorter than the padded input (partial finals).
    """
    policy = getattr(core, "policy", FP32_BRINGUP)
    encoder_fp16 = policy.encoder_compute_override == "fp16"
    encoded = stream_step(
        core.encoder,
        mel,
        cast(StreamingCaches, caches),
        out_offsets=out_offsets,
        out_lengths=out_lengths,
        out_width=out_width,
        preserve_conv_cache_precision=encoder_fp16,
        sdpa_attention=encoder_fp16,
        mel_lengths=mel_lengths,
    )
    if encoder_fp16:
        encoded = encoded.to(policy.dtype_for("activations"))
    conditioned = core.lid(encoded, prompt_index=prompt_index)
    frame = torch.arange(out_width, device=mel.device).view(1, -1, 1)
    conditioned = torch.where(
        frame < out_lengths.view(-1, 1, 1),
        conditioned,
        conditioned.new_zeros(()),
    )
    return encoded, conditioned


#: The range of the self-check inputs over the rows of a population. A range
#: that grows with the population overflows the FP16 encoder: with rows 0.1
#: apart, 256 rows gave finite outputs and 320 rows did not.
_SEED_ROW_SPAN = 3.2


# @spec REG-MEM-040
def _seed_values(
    shape: torch.Size, index: int, device: torch.device | str
) -> torch.Tensor:
    """The self-check's values for input ``index``: below 4 at any row count for
    a card of up to 34 encoder layers, and different by input, by row and by
    position within a row. Near rows differ in the phase of the position
    pattern, so that they stay apart at FP16 when the row step is small."""
    population = int(shape[0])
    rows = torch.arange(population, device=device)
    positions = torch.arange(shape[1:].numel(), device=device)
    phase = positions.reshape(1, *shape[1:]) + 13 * rows.reshape(
        population, *(1,) * (len(shape) - 1)
    )
    return (
        0.01 * (index + 1)
        + rows.reshape(population, *(1,) * (len(shape) - 1))
        * (_SEED_ROW_SPAN / population)
        + phase.remainder(97) * 0.001
    )


def _compile_reading(read: Callable[[], Any]) -> str:
    """One attribution reading on one line, or ``"unavailable"`` where this
    torch lacks it."""
    try:
        value = read()
    except Exception:
        return "unavailable"
    text = value if isinstance(value, str) else repr(value)
    return " | ".join(part.strip() for part in text.splitlines() if part.strip())


def _cache_counters(group: str) -> Any:
    """The cache hit and miss entries of one ``torch._dynamo.utils.counters``
    group."""
    from torch._dynamo.utils import counters

    return {
        name: count
        for name, count in counters[group].items()
        if "hit" in name or "miss" in name
    }


def _log_compile_attribution(execution: ResolvedEncoderExecution) -> None:
    """One INFO line, once a compiled arm's warm-up has compiled and sealed
    its frames, attributing the cold compile time. Only compiled arms call
    it; each reading falls back to ``"unavailable"``."""
    try:
        frames = [
            {
                "geometry": geometry,
                "frame": "singleton" if singleton else "batch-dynamic",
                "seconds": round(seconds, 3),
            }
            for geometry, singleton, seconds in execution._compiled_frames
        ]
        logger.info(
            "Nemotron compiled encoder (%s) compile attribution: frames=%s; "
            "compile_times=%s; inductor cache=%s; aot_autograd cache=%s; "
            "generated_kernel_count=%s; compile_threads=%s",
            execution.arm,
            frames,
            _compile_reading(
                lambda: torch._dynamo.utils.compile_times(repr="str")
            ),
            _compile_reading(lambda: _cache_counters("inductor")),
            _compile_reading(lambda: _cache_counters("aot_autograd")),
            _compile_reading(lambda: torch._inductor.metrics.generated_kernel_count),
            _compile_reading(lambda: torch._inductor.config.compile_threads),
        )
    except Exception:
        # Diagnostics never fail startup.
        logger.info("Nemotron compiled encoder compile attribution unavailable")


# @spec PORT-PERF-009, PORT-PERF-010, PORT-PERF-011, PORT-PREC-029
def build_encoder_execution(
    core: NemotronASRCore,
    hf_config: Any,
    *,
    maximum_population: int,
    warmup_geometries: tuple[int, ...],
    vllm_config: Any | None = None,
    graph_runtime: GraphRuntime | None = None,
) -> ResolvedEncoderExecution:
    """Resolve the analysis-only encoder execution arm at startup.

    ``eager`` is the compatibility baseline when the field is absent.
    ``compiled-static`` uses a full graph and deliberately has no eager
    fallback: a graph break or compilation failure invalidates that arm.
    With batch-invariant mode on or off, the compile marks only population
    axes dynamic and permits exactly one singleton frame per geometry plus,
    when ``maximum_population`` is at least 2, one bounded dynamic frame (2
    to ``maximum_population`` rows); a further variant fails, and sealing
    fails on any other inventory. Warm-up compiles the frames, before any
    capture.
    ``dense-graphed`` retains that compiler domain and then explicitly captures
    each geometry/size transition through the platform graph seam.
    ``eager-graphed`` captures the uncompiled transition, including its native
    learned position projections. Both graphed arms capture at the encoder
    capture sizes ``encoder_capture_sizes`` selects (``"vllm"``, the default,
    or ``"exact"``), and a served bucket of ``n`` rows replays the smallest
    size that holds it with masked pad rows; ``compiled-static`` warms every
    count from 1 to ``maximum_population``.
    """
    if (
        isinstance(maximum_population, bool)
        or not isinstance(maximum_population, int)
        or maximum_population <= 0
    ):
        raise ValueError("maximum encoder population must be positive")
    geometries = tuple(int(geometry) for geometry in warmup_geometries)
    if not geometries:
        raise ValueError("encoder warmup geometries must not be empty")
    if any(geometry < 0 for geometry in geometries) or len(set(geometries)) != len(
        geometries
    ):
        raise ValueError("encoder warmup geometries must be unique nonnegative ids")
    arm = getattr(hf_config, "encoder_execution_arm", None) or "eager"
    if arm not in {"eager", *_STATIC_ARMS}:
        raise ValueError(
            f"unknown encoder_execution_arm {arm!r} "
            "(known: ['compiled-static', 'dense-graphed', 'eager', 'eager-graphed'])"
        )
    # @spec REG-VAL-009: every arm refuses what the configuration hook
    # refuses, so a configuration built without the hook fails here.
    capture_errors = capture_size_errors(hf_config)
    if capture_errors:
        raise ValueError("; ".join(capture_errors))

    def transition(
        mel: torch.Tensor,
        caches: EncoderCaches,
        out_offsets: torch.Tensor,
        out_lengths: torch.Tensor,
        out_width: int,
        prompt_index: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if mel_lengths is None:
            return execute_encoder_transition(
                core,
                mel,
                caches,
                out_offsets,
                out_lengths,
                out_width,
                prompt_index,
            )
        return execute_encoder_transition(
            core,
            mel,
            caches,
            out_offsets,
            out_lengths,
            out_width,
            prompt_index,
            mel_lengths,
        )

    if arm == "eager":
        policy = getattr(core, "policy", FP32_BRINGUP)
        return ResolvedEncoderExecution(
            arm=arm,
            transition=transition,
            _batch_invariant_mode=execution_mode(core),
            _core=core if policy.encoder_compute_override == "fp16" else None,
        )
    if arm in _GRAPHED_ARMS and vllm_config is None:
        raise ValueError("graphed encoder execution requires vllm_config")
    if arm in _GRAPHED_ARMS:
        num_prompts = getattr(core.lid, "num_prompts", None)
        if (
            isinstance(num_prompts, bool)
            or not isinstance(num_prompts, int)
            or num_prompts <= 0
        ):
            raise ValueError(
                "graphed encoder requires a positive integer lid.num_prompts"
            )
    history_frames = int(hf_config.att_context_left)
    if history_frames < 0:
        raise ValueError("encoder attention history must be nonnegative")
    geometry_shapes = tuple(
        encoder_geometry_shape(core, geometry) for geometry in geometries
    )
    geometry_shape_by_id = dict(zip(geometries, geometry_shapes, strict=True))
    t_cap = max(shape.out_width + history_frames for shape in geometry_shapes)
    # @spec REG-MEM-030: the graphed arms warm, stage and capture at the
    # encoder capture sizes.
    capture_sizes_mode = served_mode(hf_config) if arm in _GRAPHED_ARMS else "exact"
    populations = encoder_capture_sizes(maximum_population, capture_sizes_mode)
    run_transition = transition
    if arm in _COMPILED_ARMS:
        # Batch-invariant mode on or off, the compiled arms compile per
        # geometry a singleton frame and, when ``maximum_population`` is at
        # least 2, one frame whose population axes are dynamic from 2 to
        # ``maximum_population``. A graphed arm captures every encoder
        # capture size from those frames.
        batch_invariant = execution_mode(core).enabled
        from torch._dynamo.backends.registry import lookup_backend
        from torch._dynamo.eval_frame import _debug_get_cache_entry_list
        from torch.compiler import config as compiler_config

        region_budget = 2 * len(geometries)
        frame_counts: dict[tuple[int, bool], int] = {}
        compiling_class: tuple[int, bool] | None = None
        inductor = lookup_backend("inductor")

        def counted_backend(graph: Any, inputs: Any, **kwargs: Any) -> Any:
            if compiling_class is None or execution._sealed:
                raise RuntimeError(
                    "encoder compiler frame requested outside warmup"
                )
            if frame_counts.get(compiling_class, 0):
                raise RuntimeError(
                    "extra encoder compiler variant for geometry/class "
                    f"{compiling_class}"
                )
            # Callable backends receive options directly; unlike the
            # named Inductor backend they do not get its config wrapper.
            options = kwargs.pop("options", {})
            # AOT/FX cache hits can import guards from a narrower marked
            # range (e.g. B<=64 into a B<=128 region). Preserve caching,
            # but bind artifacts to this region's population bounds.
            cache_tag = (
                f"{compiler_config.cache_key_tag}"
                f"|{population_tag}:2:{maximum_population}"
            )
            with (
                torch._inductor.config.patch(options),
                compiler_config.patch(cache_key_tag=cache_tag),
            ):
                result = inductor(graph, inputs, **kwargs)
            frame_counts[compiling_class] = 1
            return result

        if batch_invariant:
            population_tag = "nemotron-bi-population"
            # PORT-PREC-026: retain eager ATen pointwise semantics between
            # the opaque reductions/GEMMs. Cast emulation alone can elide
            # the mel FP32->FP16->FP32 round trip; fused SiLU/GLU, division
            # and residuals can also change eager rounding. Selective
            # decomposition plus ATen lowering keeps those boundaries in
            # the full compiled graph, including its dynamic B frame.
            # Outer CUDA capture still records the launches. This trades
            # pointwise fusion/storage savings for exact eager numerics.
            compile_options = {
                "triton.cudagraphs": False,
                "selective_decompose": True,
                "fallback_by_default": True,
            }
        else:
            # Outside batch-invariant mode Inductor keeps its default
            # fusion; the startup check compares each captured graph with
            # the compiled frame it captures (_capture_graph_entry).
            population_tag = "nemotron-population"
            compile_options = {"triton.cudagraphs": False}
        compiled = torch.compile(
            transition,
            backend=counted_backend,
            fullgraph=True,
            dynamic=False,
            options=compile_options,
        )

        def dynamic_transition(
            mel: torch.Tensor,
            caches: EncoderCaches,
            out_offsets: torch.Tensor,
            out_lengths: torch.Tensor,
            out_width: int,
            prompt_index: torch.Tensor,
            mel_lengths: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal compiling_class
            # This guard also covers fresh graph-owned scratch, bypassing
            # the public admission wrapper during staging and capture.
            if mel.shape[0] >= 2:
                axes = [
                    (tensor, 0)
                    for tensor in (mel, out_offsets, out_lengths, prompt_index)
                ]
                if mel_lengths is not None:
                    axes.append((mel_lengths, 0))
                if isinstance(caches.channel, torch.Tensor):
                    axes.extend(
                        ((caches.channel, 1), (caches.time, 1), (caches.valid, 0))
                    )
                else:
                    axes.extend(
                        (tensor, 0)
                        for family in _cache_storage(caches)
                        for tensor in family
                    )
                for tensor, axis in axes:
                    torch._dynamo.mark_dynamic(
                        tensor, axis, min=2, max=maximum_population
                    )
            with _COMPILER_BUDGET_LOCK:
                previous_class = compiling_class
                cell = execution._active_cell
                compiling_class = (
                    None if cell is None else (cell[0], mel.shape[0] == 1)
                )
                try:
                    # Entries of other bindings in this process share the
                    # code object's limit; this binding's own frames do not
                    # widen it.
                    entries = len(_debug_get_cache_entry_list(transition)) - sum(
                        frame_counts.values()
                    )
                    with (
                        _compiler_specialization_budget(
                            region_budget, exact=True, entries_taken=max(entries, 0)
                        ),
                        torch._dynamo.config.patch(error_on_recompile=True)
                        if execution._sealed
                        else nullcontext(),
                    ):
                        frames_before = sum(frame_counts.values())
                        started = time.perf_counter()
                        result = compiled(
                            mel,
                            caches,
                            out_offsets,
                            out_lengths,
                            out_width,
                            prompt_index,
                            mel_lengths,
                        )
                        if (
                            compiling_class is not None
                            and sum(frame_counts.values()) > frames_before
                        ):
                            execution._compiled_frames.append(
                                (
                                    compiling_class[0],
                                    compiling_class[1],
                                    time.perf_counter() - started,
                                )
                            )
                        return result
                finally:
                    compiling_class = previous_class

        run_transition = dynamic_transition
    execution = ResolvedEncoderExecution(
        arm=arm,
        transition=transition,
        _batch_invariant_mode=execution_mode(core),
        warmup_geometries=geometries,
        warmup_populations=populations,
        capture_sizes_mode=capture_sizes_mode,
        t_cap=t_cap,
        _history_frames=history_frames,
        _geometry_shapes=geometry_shape_by_id,
        _core=core,
        _compiled_transition=run_transition,
        _vllm_config=vllm_config,
        _graph_runtime=(
            graph_runtime or platform_graph_runtime() if arm in _GRAPHED_ARMS else None
        ),
    )

    def guarded_transition(
        mel: torch.Tensor,
        caches: EncoderCaches,
        out_offsets: torch.Tensor,
        out_lengths: torch.Tensor,
        out_width: int,
        prompt_index: torch.Tensor,
        mel_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        execution._raise_if_failed()
        if not execution._sealed and execution._active_cell is None:
            raise ValueError(
                f"{arm} encoder pre-seal invocation lacks declared cell authority"
            )
        signature = _encoder_signature(
            mel,
            caches,
            out_offsets,
            out_lengths,
            out_width,
            prompt_index,
            mel_lengths,
        )
        population = signature.mel.shape[0]
        active_cell = execution._active_cell
        staging_cell = execution._staging_cell
        if active_cell is not None and population != active_cell[1]:
            raise ValueError(f"{arm} encoder population differs from declared cell")
        if staging_cell is not None and active_cell != staging_cell:
            raise ValueError(
                "encoder graph staging cell differs from active transition cell"
            )
        served_graph_call = (
            execution._sealed
            and execution.arm in _GRAPHED_ARMS
            and active_cell is None
            and staging_cell is None
        )
        replay_tier = population
        replay_signature = signature
        if served_graph_call:
            # A served bucket replays the smallest capture size that holds it
            # (REG-MEM-031). A bucket below that size is a live prefix of it:
            # normalize before the signature gate, which stays strict for
            # every startup, profile, capture and exact-size invocation.
            replay_tier = capture_size_for(population, execution.warmup_populations)
            if replay_tier != population:
                replay_signature = _bucketed_encoder_signature(
                    signature, live=population, tier=replay_tier
                )
        elif population not in execution.warmup_populations:
            raise ValueError(f"{arm} encoder population {population} was not declared")
        required = int(out_width) + execution._history_frames
        if required > execution.t_cap:
            raise ValueError(
                "encoder.pos_enc.pe capacity is smaller than the transition window: "
                f"required={required}, declared={execution.t_cap}"
            )
        if int(caches.left_context) != execution._history_frames:
            raise ValueError(
                "encoder transition history differs from declared resident history"
            )
        if active_cell is not None:
            geometry = active_cell[0]
            declared_shape = execution._geometry_shapes[geometry]
            if (
                int(mel.shape[-1]) != declared_shape.mel_width
                or int(out_width) != declared_shape.out_width
            ):
                raise ValueError(
                    "encoder transition shape differs from declared geometry "
                    f"{geometry}: mel_width={int(mel.shape[-1])}, "
                    f"out_width={int(out_width)}, "
                    f"declared_mel_width={declared_shape.mel_width}, "
                    f"declared_out_width={declared_shape.out_width}"
                )
        if execution._sealed and replay_signature not in execution._allowed_signatures:
            raise ValueError(f"{arm} encoder signature was not warmed")
        if execution._sealed:
            if execution.arm in _GRAPHED_ARMS:
                staging_cell = execution._staging_cell
                if staging_cell is not None:
                    execution._stage_graph_entry(
                        cell=staging_cell,
                        signature=signature,
                        mel=mel,
                        caches=caches,
                        out_offsets=out_offsets,
                        out_lengths=out_lengths,
                        out_width=out_width,
                        prompt_index=prompt_index,
                        mel_lengths=mel_lengths,
                    )
                    result = run_transition(
                        mel,
                        caches,
                        out_offsets,
                        out_lengths,
                        out_width,
                        prompt_index,
                        mel_lengths,
                    )
                elif execution._uncaptured_active:
                    # The profiling step under core's capture hook (REG-MEM-016):
                    # the sealed uncaptured transition, before any capture.
                    result = run_transition(
                        mel,
                        caches,
                        out_offsets,
                        out_lengths,
                        out_width,
                        prompt_index,
                        mel_lengths,
                    )
                else:
                    if replay_tier != population:
                        result = execution._replay_padded_graph_entry(
                            signature=signature,
                            live=population,
                            tier=replay_tier,
                            mel=mel,
                            caches=caches,
                            out_offsets=out_offsets,
                            out_lengths=out_lengths,
                            prompt_index=prompt_index,
                            mel_lengths=mel_lengths,
                        )
                    else:
                        result = execution._replay_graph_entry(
                            signature=signature,
                            mel=mel,
                            caches=caches,
                            out_offsets=out_offsets,
                            out_lengths=out_lengths,
                            prompt_index=prompt_index,
                            mel_lengths=mel_lengths,
                        )
            else:
                result = run_transition(
                    mel,
                    caches,
                    out_offsets,
                    out_lengths,
                    out_width,
                    prompt_index,
                    mel_lengths,
                )
        else:
            if active_cell is None:
                raise ValueError(
                    f"{arm} encoder pre-seal invocation lacks declared cell authority"
                )
            if population != active_cell[1]:
                raise ValueError(f"{arm} encoder population differs from declared cell")
            execution._materialize_preprofile_state(out_width)
            if execution._runner_device is None:
                raise ValueError(f"{arm} encoder runner device is unavailable")
            _validate_transition_tensor_contract(
                mel,
                caches,
                out_offsets,
                out_lengths,
                prompt_index,
                mel_lengths,
                runner_device=execution._runner_device,
                channel_dtype=execution._core.policy.dtype_for("attention_cache"),
                time_dtype=execution._core.policy.dtype_for("conv_state"),
            )
            # A compiled arm's frames are counted and budgeted inside
            # ``dynamic_transition``.
            result = run_transition(
                mel,
                caches,
                out_offsets,
                out_lengths,
                out_width,
                prompt_index,
                mel_lengths,
            )
        execution._invocations += 1
        execution._last_signature = signature
        return result

    execution.transition = guarded_transition
    return execution


__all__ = [
    "EncoderCaches",
    "EncoderGeometryShape",
    "EncoderTransition",
    "ResolvedEncoderExecution",
    "build_encoder_execution",
    "encoder_geometry_shape",
    "execute_encoder_transition",
]
