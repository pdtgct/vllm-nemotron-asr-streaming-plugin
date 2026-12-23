# SPDX-License-Identifier: Apache-2.0
"""Transaction graphs on CUDA: the model and model state with
``transaction_graph_populations`` on, taken through core's capture lifecycle
in-process, and driven by scheduled real steps (``gpu`` tests).

``build_option_on`` builds the runnable synthetic card's model on CUDA under
the hook configuration (no ``--enforce-eager``, ``cudagraph_mode`` NONE,
compilation off, the default segment arms), with the option set from
configuration on, so core's and the plugin's configuration hooks see it. The
environment's ``core`` (``support.txgcap_harness.TxgCoreOrder``, a
``support.core_order.CoreOrder`` whose bindings set core's state-group layout
accessor) takes it through core's startup order with ``graph_capture``'s
stream and core's graph pools; ``build_option_on`` runs that startup unless
``startup=False``. The configuration is synchronous scheduling with
``cudagraph_mode`` and compilation mode NONE, one of the startups
transaction graphs accept (TXG-CFG-018), under the KV-cache sizing ``sizing``
(``txg_api.Sizing``), core's default, the extensible KV cache, unless a test
names another: a test sets a fixed block count or budget only where its spec
names one. Under the extensible KV cache the startup runs no profiling
capture and follows ``post_warmup`` with core's extension
(``TxgCoreOrder.extend``); under a fixed block count the override is the
state pools' block count, at least the admission limit plus one.

``GpuEnv.compare`` installs a spy on the binding's ``execute`` (see
``support.txg_api``): every covered step is also run as the option-off
transaction on a copy of the pools taken before ``execute``, writing a private
output ring slot, and each covered step's output ring slot rows (labels,
values, number sampled, failure flags and statuses of every scheduled row) and
every page are compared bit for bit (TXG-EQ-001, TXG-QUAL-003's procedure at
the test tier).

``Driver`` schedules streams explicitly, step by step, as core's input-driven
streams do: every live stream receives one unit per step as a new request with
the stream's request ID, and a stream whose last unit was delivered is
reported finished by the next step.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from support import model_harness as h
from support import txg_api as api
from support import txg_transaction as tx
from support.txg_api import Sizing
from support.txgcap_harness import TxgCoreOrder, kv_cache_sizing

KEY = api.KEY


# ---------------------------------------------------------------------------
# Comparison of covered steps with the option-off transaction


@dataclasses.dataclass
class StepRecord:
    """One call of the binding's ``execute``: the step's plan and inputs,
    whether a cell covered it, and, for a covered step, the rows of the output
    ring slot the cell wrote (``outcome``)."""

    plan: Any
    input_ids: torch.Tensor
    inputs_embeds: torch.Tensor
    covered: bool
    outcome: tx.Outcome | None = None
    #: The index of the output ring slot the step was given.
    slot_index: int | None = None
    problems: list[str] = dataclasses.field(default_factory=list)
    error: BaseException | None = None

    @property
    def status(self) -> torch.Tensor | None:
        return None if self.outcome is None else self.outcome.status


def option_off(
    core, input_ids, inputs_embeds, plan, pools: tx.Pools, kwargs
) -> tx.Outcome:
    """The graphs-off transaction over ``plan`` on ``pools`` (a copy taken
    before ``execute``), in place, writing a private output ring slot whose
    rows ``0..P-1`` the outcome reports (``TransactionEnv.run`` for a step
    that is not composed)."""
    from vllm_nemotron_asr_streaming.nemotron_asr import advance

    population = len(plan.request_ids)
    slot = tx.output_slot(population, int(kwargs["row_bound"]), input_ids.device)
    own = {k: v for k, v in kwargs.items() if k not in tx.STEP_OWNED}
    with torch.inference_mode():
        advance.advance_model_rows(
            core,
            input_ids.clone(),
            inputs_embeds.clone(),
            plan,
            **pools.kwargs(),
            **own,
            output=slot,
            staging=None,
        )
    outputs = {
        name: getattr(slot, name)[:population].detach().clone() for name in tx.OUTPUTS
    }
    return tx.Outcome(**outputs, pools=pools)


# ---------------------------------------------------------------------------
# The environment


class GpuEnv:
    """An option-on (or, from ``option_off``, option-off) model and model
    state on CUDA, its runner and its ``CoreOrder`` (``core``)."""

    device = torch.device("cuda")

    def __init__(
        self,
        *,
        vllm_config,
        model,
        state,
        runner,
        lookahead: int,
        n: int,
        capacity: int,
        max_num_seqs: int | None = None,
        events: h.Events | None = None,
        advance: h.AdvanceSpy | None = None,
        sizing: str = Sizing.EXTENSIBLE,
    ) -> None:
        self.vllm_config = vllm_config
        self.sizing = sizing
        self.model = model
        self.state = state
        self.runner = runner
        self.lookahead = lookahead
        self.geometry = api.GEOMETRY_BY_LOOKAHEAD[lookahead]
        self.n = n
        self.capacity = capacity
        self.max_num_seqs = max_num_seqs
        self.events = events if events is not None else h.Events()
        self.advance = advance
        self.config = model.config
        # A harness-structure check builds an environment without a runner.
        self.core = (
            None
            if runner is None
            else TxgCoreOrder(runner, device="cuda", capacity=capacity, spy=False)
        )
        self.records: list[StepRecord] = []
        self._patches = pytest.MonkeyPatch()

    @property
    def bindings(self) -> Any:
        """The serving pool (``None`` before startup binds one)."""
        return self.core.serving_bindings

    def option_off(self) -> GpuEnv:
        """``B_hook``: the same configuration and model with the option absent,
        a new model state, runner and ``CoreOrder`` (not started)."""
        setattr(self.vllm_config.model_config.hf_config, KEY, [])
        state = h.build_model_state(self.vllm_config, self.model)
        return GpuEnv(
            vllm_config=self.vllm_config,
            model=self.model,
            state=state,
            runner=h.Runner(self.vllm_config, self.model, state),
            lookahead=self.lookahead,
            n=self.n,
            capacity=self.capacity,
            max_num_seqs=self.max_num_seqs,
            events=self.events,
            advance=self.advance,
            sizing=self.sizing,
        )

    def shutdown(self) -> None:
        self._patches.undo()
        with contextlib.suppress(Exception):
            self.state.shutdown()

    # -- the binding ---------------------------------------------------------

    @property
    def binding(self) -> Any:
        binding = api.binding_of(self.model)
        assert binding is not None, "transaction graphs are on but no binding exists"
        return binding

    def counters(self) -> dict:
        reading = api.counters(self.model)
        return dict(reading.get("counters", {}))

    def pools(self) -> tx.Pools:
        return tx.pools_of(self._last_kwargs)

    def compare(
        self, *, mutate=None, events: list | None = None, observe=None
    ) -> list[StepRecord]:
        """Spy on ``execute``: record every call; compare each covered step
        with the option-off transaction on a pool copy. ``mutate(kwargs,
        plan)`` may return replacement ``(kwargs, plan)`` for ``execute``;
        ``events`` is the log that gets ``("execute", stream)`` at every call
        (the stream is the current stream when ``execute`` begins).

        A covered step's output ring slot, the one the cell wrote, is compared
        row by row over every scheduled row (labels, values, number sampled,
        failure flag and status) with the private slot the option-off
        transaction wrote, and every page with the option-off transaction's
        copy of the pools. ``observe(plan)`` is called for a covered step right
        after the real binding execution and before the option-off transaction
        runs (which runs through the same sealed encoder and overwrites its
        output buffers)."""
        binding = self.binding
        real = binding.execute

        def spy(core, input_ids, inputs_embeds, plan, *, output, **kwargs):
            if mutate is not None:
                kwargs, plan = mutate(dict(kwargs), plan)
            if events is not None:
                events.append(("execute", torch.cuda.current_stream()))
            self._last_kwargs = kwargs
            before = tx.pools_of(kwargs).clone()
            record = StepRecord(
                plan=plan,
                input_ids=input_ids.clone(),
                inputs_embeds=inputs_embeds.clone(),
                covered=False,
                slot_index=int(output.index),
            )
            self.records.append(record)
            try:
                out = real(
                    core, input_ids, inputs_embeds, plan, output=output, **kwargs
                )
            except BaseException as exc:
                record.error = exc
                raise
            record.covered = bool(out)
            if not out:
                if before.differences(tx.pools_of(kwargs)):
                    record.problems.append("a declined step changed resident pages")
                return out
            population = len(plan.request_ids)
            if observe is not None:
                observe(plan)
            mine = tx.Outcome(
                **{
                    name: getattr(output, name)[:population].detach().clone()
                    for name in tx.OUTPUTS
                },
                pools=tx.pools_of(kwargs),
            )
            off = option_off(core, input_ids, inputs_embeds, plan, before, kwargs)
            record.outcome = mine
            for name in tx.OUTPUTS:
                if not tx.same_bits(getattr(mine, name), getattr(off, name)):
                    record.problems.append(
                        f"output {name} differs from the option-off transaction"
                    )
            differing = mine.pools.differences(off.pools)
            if differing:
                record.problems.append(f"pages differ in {differing}")
            return out

        self._patches.setattr(binding, "execute", spy)
        return self.records

    def spy_replays(self, events: list) -> None:
        """Log ``("replay", key, stream)`` for every cell replay."""
        for key, cell in self.binding.cells.items():
            graph = cell.graph
            if graph is None:
                continue
            real = graph.replay

            def replay(__real=real, __key=key):
                events.append(("replay", __key, torch.cuda.current_stream()))
                return __real()

            self._patches.setattr(graph, "replay", replay)

    # -- weights ---------------------------------------------------------------

    @contextlib.contextmanager
    def silent(self) -> Iterator[None]:
        """Make blank dominate every joint decision (in place, so every
        captured graph keeps its addresses): every chunk is silent."""
        final = self.model.core.joint.joint_net[-1]
        blank = int(self.model.core.blank_id)
        original = final.bias[blank].detach().clone()
        with torch.no_grad():
            final.bias[blank] += 1.0e4
        try:
            yield
        finally:
            with torch.no_grad():
                final.bias[blank].copy_(original)


def build_option_on(
    tmp_path: Path,
    *,
    lookahead: int = 0,
    n: int = 4,
    max_num_seqs: int | None = None,
    max_num_batched_tokens: int = 64,
    max_num_active_seqs: int | None = None,
    populations: Sequence[int] | None = None,
    capacity: int | None = None,
    sizing: str = Sizing.EXTENSIBLE,
    blocks: int | None = None,
    budget: int | None = None,
    startup: bool = True,
    profile: bool | None = None,
    verify: bool = True,
    overrides: dict[str, Any] | None = None,
    monkeypatch: Any = None,
    async_scheduling: bool = False,
) -> GpuEnv:
    """See the module docstring. ``max_num_seqs`` defaults to ``n``
    (``N = P_max``); ``max_num_active_seqs`` sets the admission limit
    (``--max-num-active-seqs``; unset, it is ``max_num_seqs``). The weights
    are seeded, so every environment of a test has the same model.
    ``capacity`` is the page count of every serving state pool the core
    order binds (the reservation capacity under the extensible KV cache);
    under :attr:`Sizing.BLOCK_COUNT` the override is ``blocks``, ``capacity``
    unless given, and :attr:`Sizing.BUDGET` takes ``budget``. The sizing's
    engine arguments are passed as the configuration is built
    (``model_harness.build_vllm_config``), so core's and the plugin's
    configuration hooks see it; the built configuration must select it.
    ``startup`` runs ``core.startup(profiling=profile, verify=verify)``:
    ``profile`` ``None`` runs the profiling capture exactly when core's
    estimate runs under the sizing. ``async_scheduling`` sets core's
    asynchronous scheduling before the model state is built, so the output
    ring has ``B = max_concurrent_batches = 2`` slots and the staging rings
    ``B + 1`` buffer sets."""
    patches = monkeypatch or pytest.MonkeyPatch()
    events = h.Events()
    advance = h.AdvanceSpy(events).install(patches)
    max_num_seqs = max_num_seqs or n
    capacity = capacity or max_num_seqs + 4
    assert capacity >= max_num_seqs + 1, "the pools hold the admission limit plus one"
    if sizing == Sizing.BLOCK_COUNT and blocks is None:
        blocks = capacity
    card = h.write_runnable_card(tmp_path / "card")
    vllm_config = h.build_vllm_config(
        card,
        right_context=lookahead,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        overrides={
            "encoder_execution_arm": "eager-graphed",
            "decode_dispatch_arm": "dense-graphed",
            KEY: list(populations or [n]),
            **(overrides or {}),
        },
        device="cuda",
        enforce_eager=False,
        sizing=sizing,
        blocks=blocks if sizing == Sizing.BLOCK_COUNT else None,
        budget=budget,
    )
    built = kv_cache_sizing(vllm_config)
    assert built == sizing, f"core resolved the KV-cache sizing {built!r}, not {sizing}"
    if max_num_active_seqs is not None:
        scheduler = vllm_config.scheduler_config
        try:
            scheduler.max_num_active_seqs = max_num_active_seqs
        except Exception:  # noqa: BLE001 - validated dataclass
            object.__setattr__(scheduler, "max_num_active_seqs", max_num_active_seqs)
    if async_scheduling:
        vllm_config.scheduler_config.async_scheduling = True
        assert vllm_config.max_concurrent_batches >= 2
    torch.manual_seed(0)
    model = h.build_model(vllm_config)
    state = h.build_model_state(vllm_config, model)
    env = GpuEnv(
        vllm_config=vllm_config,
        model=model,
        state=state,
        runner=h.Runner(vllm_config, model, state),
        lookahead=lookahead,
        n=n,
        capacity=capacity,
        max_num_seqs=max_num_seqs,
        events=events,
        advance=advance,
        sizing=sizing,
    )
    if monkeypatch is None:
        env._patches = patches
    if startup:
        env.core.startup(profiling=profile, verify=verify)
    return env


#: The plugin package's directory, as a frame's file name contains it.
PLUGIN_PACKAGE = os.sep + "vllm_nemotron_asr_streaming" + os.sep


def spy_stream_creation(monkeypatch) -> list[str]:
    """Replace ``torch.cuda.Stream`` so that each new device stream the model
    creates is recorded (by the creating plugin file) in the returned list.

    Not recorded: a ``Stream(stream_id=…)`` wrapper of an existing stream,
    which ``torch.cuda.current_stream`` builds on every call (and
    ``torch.cuda.graph`` on every capture), and a stream created with no frame
    of the plugin's package on the stack (core's capture context creates the
    capture stream it passes to the hook; a test creates its own). The
    replacement returns plain ``torch.cuda.Stream`` objects."""
    created: list[str] = []
    real = torch.cuda.Stream

    class Recording(real):
        def __new__(cls, *args, **kwargs):
            if "stream_id" not in kwargs:
                frame = sys._getframe(1)
                while frame is not None:
                    if PLUGIN_PACKAGE in frame.f_code.co_filename:
                        created.append(frame.f_code.co_filename)
                        break
                    frame = frame.f_back
            return real.__new__(real, *args, **kwargs)

    monkeypatch.setattr(torch.cuda, "Stream", Recording)
    return created


def memcpy_counts(profile) -> dict[str, int]:
    """Memcpy events of a ``torch.profiler`` run by direction."""
    counts = {"HtoD": 0, "DtoH": 0, "DtoD": 0}
    for event in profile.events():
        name = event.name
        for direction in counts:
            if "Memcpy" in name and direction in name:
                counts[direction] += 1
    return counts


# ---------------------------------------------------------------------------
# Scheduling


def envelope(config, **fields: Any) -> torch.Tensor:
    """One stream unit's carrier row (``txg_transaction.stream_envelope``)."""
    del config
    return tx.stream_envelope(**fields)


def foreign_unit(env: GpuEnv, req_id: str):
    """A first unit at another geometry than the server's: its row fails at
    planning (a bound non-CHUNK row with its planned-rejection bit set)."""
    row = envelope(
        env.config,
        geometry=0 if env.geometry != 0 else 1,
        lookahead=env.lookahead,
        sequence=0,
    )
    return h.new_request(
        req_id,
        int(env.config.audio_chunk_token_id),
        audio=row,
        identifier=f"uuid-{req_id}",
    )


@dataclasses.dataclass
class Stream:
    req_id: str
    units: list[dict]
    prompt: int = 0
    #: The endpoint policy's window ``T`` in frames (``None``: no policy).
    endpoint_window: int | None = None
    label_confidence: bool = False
    delivered: int = 0
    done: bool = False


class Driver:
    """Explicit scheduling of input-driven streams over a ``GpuEnv``: every
    live stream receives its next unit as a new request with its request ID in
    each step, one per stream per step, the final tail last; the step after a
    stream's last unit reports it finished."""

    def __init__(self, env: GpuEnv) -> None:
        self.env = env
        self.streams: dict[str, Stream] = {}
        self.handles: dict[str, tuple[int, int]] = {}
        self._generation: dict[int, int] = {}
        self._free = list(range(env.capacity - 1, 0, -1))
        self.step_seq = 0
        self.finished: list[str] = []
        self._transient: list[str] = []

    def _slot(self, req_id: str) -> tuple[int, int]:
        if req_id not in self.handles:
            slot = self._free.pop()
            generation = self._generation.get(slot, 0) + 1
            self._generation[slot] = generation
            self.handles[req_id] = (slot, generation)
        return self.handles[req_id]

    def add_stream(
        self,
        req_id: str,
        units: list[dict],
        prompt: int = 0,
        *,
        endpoint_window: int | None = None,
        label_confidence: bool = False,
    ) -> Stream:
        """A stream of ``units`` (each a keyword dict of
        ``txg_transaction.stream_envelope``: ``samples``, ``final``,
        ``oversize``, ...). ``endpoint_window`` gives every unit's request
        the window endpoint policy of that many frames; ``label_confidence`` opts the
        stream's labels into the confidence column."""
        self.streams[req_id] = Stream(
            req_id, list(units), prompt, endpoint_window, label_confidence
        )
        return self.streams[req_id]

    def _new_unit(self, s: Stream):
        from support import txgcap_harness as t

        unit = s.units[s.delivered]
        row = envelope(
            self.env.config,
            geometry=self.env.geometry,
            lookahead=self.env.lookahead,
            sequence=s.delivered,
            prompt=s.prompt,
            **unit,
        )
        request = h.new_request(
            s.req_id,
            int(self.env.config.audio_chunk_token_id),
            audio=row,
            identifier=f"uuid-{s.req_id}-{s.delivered}",
        )
        if s.endpoint_window is not None:
            request = t.with_endpoint_policy(request, window_frames=s.endpoint_window)
        if s.label_confidence:
            extra = dict(request.sampling_params.extra_args or {})
            extra["label_confidence"] = True
            request = h.with_extra_args(request, extra)
        s.delivered += 1
        return request

    def step(self, only: Sequence[str] | None = None, extra_new: Sequence[Any] = ()):
        """One step over every live stream (or only those in ``only``).
        ``extra_new`` are further new requests (a unit another test builds by
        hand, such as a planning failure); each is reported finished by the
        next step."""
        new, finished = list(extra_new), list(self._transient)
        self._transient = [r.req_id for r in extra_new]
        for s in self.streams.values():
            if s.done or (only is not None and s.req_id not in only):
                continue
            if s.delivered < len(s.units):
                new.append(self._new_unit(s))
            else:
                s.done = True
                finished.append(s.req_id)
        for r in new:
            self._slot(r.req_id)
        for r in self._transient:
            self._slot(r)
        handles = {r.req_id: self.handles[r.req_id] for r in new}
        self.step_seq += 1
        output = h.scheduler_output(
            new=tuple(new),
            finished=tuple(finished),
            handles=handles,
            step_seq=self.step_seq,
        )
        for r in finished:
            slot = self.handles.pop(r, None)
            if slot is not None:
                self._free.append(slot[0])
            self.finished.append(r)
        if not new and not finished:
            return None
        # A step that schedules nothing but reports finished requests still
        # runs, as core's cleanup-only step: the model state releases the
        # requests whose slots the next step may reissue.
        before = len(self.env.runner.commit_log)
        result = self.env.runner.real_step(output)
        if len(self.env.runner.commit_log) > before:
            # A request the step failed is finished with an error by core: it
            # is not scheduled again and its slot is released next step.
            for r in self.env.runner.commit_log[-1][1]:
                item = self.streams.get(r)
                if item is not None and not item.done:
                    item.done = True
                    self._transient.append(r)
        return result

    def run(self, steps: int, **kwargs) -> None:
        for _ in range(steps):
            if all(s.done for s in self.streams.values()):
                return
            self.step(**kwargs)


# ---------------------------------------------------------------------------
# Step cases (TXG-EQ-004, TXG-EQ-005)


def step_cases(record: StepRecord, env: GpuEnv) -> set[str]:
    """The exactness cases a compared covered step exercises. A row is a live
    CHUNK row (bound CHUNK, not failed at planning) or a row that failed at
    planning."""
    if not record.covered or record.outcome is None:
        return set()
    plan = record.plan
    count = len(plan.request_ids)
    planned = plan.planned_rejection.tolist() if plan.planned_rejection.numel() else []
    planned = planned or [False] * count
    live = [bool(c) and not f for c, f in zip(plan.is_chunk.tolist(), planned)]
    fresh = [not b for b in plan.has_initial_states_p.tolist()]
    header = record.inputs_embeds[:, : tx.HEADER_SLOTS].cpu()
    final = [bool(header[i, tx.H_FINAL]) for i in range(count)]
    samples = [int(header[i, tx.H_SAMPLES]) for i in range(count)]
    labels = record.outcome.labels.cpu()
    sampled = record.outcome.num_sampled.cpu().tolist()
    eou = int(env.config.eou_token_id)
    policy = plan.endpoint_window.tolist() if plan.endpoint_window.numel() else []
    policy = policy or [0] * count
    confidence = (
        plan.label_confidence.tolist() if plan.label_confidence.numel() else []
    ) or [False] * count
    rows = range(count)
    cases = set()

    def any_(pred):
        return any(pred(i) for i in rows)

    if any_(lambda i: live[i] and fresh[i]):
        cases.add("fresh first unit")
    if any_(lambda i: live[i] and fresh[i]) and any_(
        lambda i: live[i] and not fresh[i]
    ):
        cases.add("fresh first unit among continuing rows")
    if any_(lambda i: live[i] and not fresh[i] and not final[i]):
        cases.add("continuing unit")
    if any_(lambda i: live[i] and final[i] and samples[i] > 0):
        cases.add("final tail with samples")
    if any_(lambda i: live[i] and final[i] and samples[i] == 0):
        cases.add("empty final tail")
    if any_(lambda i: planned[i]) and any_(lambda i: live[i]):
        cases.add("planning-failed row beside CHUNK rows")
    if any_(
        lambda i: live[i] and policy[i] > 0 and eou in labels[i, : sampled[i]].tolist()
    ):
        cases.add("endpoint-policy row firing EOU")
    if any_(lambda i: live[i] and confidence[i]):
        cases.add("label-confidence row")
    # 160 ms cases (TXG-EQ-005)
    if any_(lambda i: live[i] and fresh[i] and final[i]):
        cases.add("one-chunk session")
    if any_(lambda i: live[i] and not fresh[i] and final[i]) and any_(
        lambda i: live[i] and not fresh[i] and not final[i]
    ):
        cases.add("final tail among regular continuing rows")
    if any_(
        lambda i: live[i] and final[i] and samples[i] >= tx.chunk_samples(env.lookahead)
    ):
        cases.add("oversized final tail")
    return cases
