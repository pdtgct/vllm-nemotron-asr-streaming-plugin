# SPDX-License-Identifier: Apache-2.0
"""Installed engines in fresh child processes, for the installed-engine checks
(``test_qualification_engine``, ``test_observability_gpu``,
``tests/registration/test_startup_gpu``).

Two things keep these checks out of the pytest process:

* ``AsyncLLM`` always runs its engine core in another process in the stage 1
  build, whatever ``VLLM_ENABLE_V1_MULTIPROCESSING`` says, so a check that
  must see the worker's log records, patch core or read the worker cannot use
  it. ``LLMEngine`` with ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` builds the
  engine core and its uniprocess worker in the calling process (mode
  ``"llm"``). A check of the multiprocess path itself uses ``AsyncLLM``
  (mode ``"async"``).
* Each engine asks core for a fixed fraction of the device's total memory,
  which core refuses when less is free. While the tier runs, the pytest
  process holds device memory of its own (its CUDA context, the caching
  allocator's segments, library workspaces, session-scoped fixtures), so the
  memory an engine finds free would depend on which in-process CUDA tests
  ran before it. A check therefore names its engine runs with the marker
  ``installed_engine(name, ...)``; the tier's conftest starts every selected
  run, one at a time, when collection finishes and before any test runs
  (:func:`prestart`), and the test reads the cached reply (:func:`reply`),
  starting the run itself only when nothing started it.

The child reads a JSON request and writes a JSON reply:

* request: ``mode``; ``settings`` (``AsyncEngineArgs`` keywords); ``patch``
  (``None``; ``"suppress-profiling"``: core's graph-memory estimate,
  ``GPUModelRunner.profile_cudagraph_memory``, returns 0 without running the
  profiling capture; or ``"record-add-request"``: the model state's
  ``add_request`` records each request ID it receives, which the reply
  returns as ``reads["add_requests"]``; or ``"profiling-kv-cache-ref"``: the
  state layer takes a ``StorageWeakRef`` of the storage of the first KV cache
  core binds to it (the profiling KV cache under core's graph-memory
  estimate), and the reply's ``reads["profiling_kv_cache_expired"]`` records,
  at each later ``bind_kv_cache``, whether that reference had expired; or
  ``"inject-failed-requests"``: the model state records the worker's request
  IDs as ``reads["added"]``, those core retired through ``remove_request``
  as ``reads["retired"]`` and each real step's rows as
  ``reads["step_rows"]``, and its ``take_failed_requests`` adds, on every
  real step after a request retired, the first retired ID, and, once, on the
  first real step that holds a request whose ID starts with
  ``inject["live"]`` beside another, that request's ID; ``reads["injected"]``
  records both; the patches need mode ``"llm"``, where the worker runs in
  the child); ``reads`` (names in :data:`READS`, each run on the worker
  through ``collective_rpc``); ``phases`` (mode ``"llm"``: after the reads,
  complete-file requests run phase by phase, each phase's requests added
  together and stepped until none is unfinished; a request is ``{"id",
  "seconds", "seed"}``, seeded noise at 16 kHz through the model's file
  prompt; ``reads["finished"]`` lists ``[request ID, finish reason]`` per
  terminal output); ``streams`` (mode ``"async"``: after the reads, phase
  by phase, each phase's streams run concurrently; a stream is ``{"id",
  "audio", "geometry"}`` (and optionally ``"repeat"``, the file played that
  many times end to end), a 16 kHz file packed as a whole file at that
  Parakeet Unified geometry index and fed as one input-driven stream
  (``served_clients.stream_units``), or ``{"id", "audio", "realtime":
  true}``, fed on core's realtime path (``served_clients.transcribe_stream``);
  ``reads["streams"]`` holds each stream's result by ID; a stream with a
  ``"failure"`` entry ``{"changed_call", "geometry", "calls"}`` sends only its
  first ``calls`` units, the unit ``changed_call`` (counting from 1) carrying
  the header of another admitted geometry, every unit queued at once; after
  its phase (it is expected to end in core's ``GenerationError``, which is
  caught for this stream only and recorded as ``"failed"``) the driver reads
  the worker's step history
  (``parakeet_graph_history``, installed by the request's ``reads``) and
  evaluates the stream (:func:`_check_failure_stream`), repeating the stream
  as ``<id>.2`` and ``<id>.3`` while the order of calls 2 and 3 is not shown;
  ``reads["failure_sequence"]`` holds the attempts); ``after_reads``
  (mode ``"async"``: names run after the streams; in mode ``"async"`` a
  name of ``reads`` or ``after_reads`` not in :data:`READS` is a method of
  the engine's worker extension, ``settings["worker_extension_cls"]``,
  called by name; every result is the list of the workers' results);
  ``inject`` (see the patch); ``env`` (environment variables the child sets
  before it imports vLLM).
* reply: ``ok``; ``error`` (every message in the failure's chain, its types
  and its formatted traceback) when the engine did not start or a phase
  raised; ``reads``; ``records`` (every record the
  ``vllm_nemotron_asr_streaming`` loggers emitted at WARNING or above in the
  child, as ``[levelname, message]``).
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

PLUGIN_LOGGER = "vllm_nemotron_asr_streaming"
TESTS = Path(__file__).resolve().parents[1]
MARKER = "installed_engine"


def _record(worker: Any) -> Any:
    from support import txg_api

    return txg_api.counters(worker)["capture_record"]


def _estimate(worker: Any) -> Any:
    return [
        int(getattr(worker, "cudagraph_memory_estimate", 0)),
        int(getattr(worker, "available_kv_cache_memory_bytes", 0)),
    ]


#: What the child can read on the worker: a function of the worker, or
#: ``"module:function"``, imported in the child and sent itself. ``counters``
#: is the plugin's own reader, ``transaction_graph_counters`` (TXG-OBS-008).
READS: dict[str, Callable[[Any], Any] | str] = {
    "record": _record,
    "estimate": _estimate,
    "counters": (
        "vllm_nemotron_asr_streaming.nemotron_asr.transaction_graph"
        ":transaction_graph_counters"
    ),
}


def _reader(name: str) -> Callable[[Any], Any]:
    """The function :data:`READS` names for ``name``."""
    read = READS[name]
    if isinstance(read, str):
        module, _, function = read.partition(":")
        return getattr(importlib.import_module(module), function)
    return read


def _insecure_serialization() -> bool:
    """Core's reading of ``VLLM_ALLOW_INSECURE_SERIALIZATION``
    (``bool(int(...))``, ``vllm/envs.py``); a value core cannot parse is off
    here, where core would refuse to start."""
    try:
        return bool(int(os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION", "0")))
    except ValueError:
        return False


def _target(name: str) -> Callable[[Any], Any] | str:
    """A read of :data:`READS`, or else a worker method of the engine's
    worker extension, called by name. A read of :data:`READS` is a function,
    which core's serializer refuses unless insecure serialization is on
    (``VLLM_ALLOW_INSECURE_SERIALIZATION``): without it the name is refused
    here, with the remedy, rather than at the engine."""
    if name not in READS:
        return name
    if not _insecure_serialization():
        raise ValueError(
            f"{name!r} is a function read, and core refuses to send a function to "
            "the worker under its default serialization: expose it as a method "
            "of the worker extension, or set VLLM_ALLOW_INSECURE_SERIALIZATION "
            "in the request's env"
        )
    return _reader(name)


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.items: list[list[str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.items.append([record.levelname, record.getMessage()])


def _plain(value: Any) -> Any:
    """``value`` as JSON: mapping keys as strings, sequences as lists, other
    leaves as themselves or their ``repr``."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def _chain(error: BaseException) -> list[BaseException]:
    seen: list[BaseException] = []
    current: BaseException | None = error
    while current is not None and current not in seen:
        seen.append(current)
        current = current.__cause__ or current.__context__
    return seen


def _start_llm(request: dict[str, Any], reply: dict[str, Any]) -> Any:
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    engine = LLMEngine.from_engine_args(AsyncEngineArgs(**request["settings"]))
    reply["ok"] = True
    for name in request.get("reads", ()):
        reply["reads"][name] = engine.collective_rpc(_reader(name))[0]
    _run_phases(engine, request.get("phases") or (), reply)
    return engine.engine_core.shutdown


def _file_prompt(model_config: Any, spec: dict[str, Any]) -> Any:
    """The model's prompt for a complete file of ``spec["seconds"]`` of
    seeded noise at 16 kHz (``build_file_prompt``, as the transcription
    route builds it)."""
    from types import SimpleNamespace

    import numpy as np

    from vllm_nemotron_asr_streaming.transcription import build_file_prompt

    rng = np.random.default_rng(int(spec.get("seed", 0)))
    samples = rng.standard_normal(int(float(spec["seconds"]) * 16000)) * 0.01
    return build_file_prompt(
        SimpleNamespace(
            task_type="transcribe",
            request_prompt="",
            hotwords=None,
            to_language=None,
            model_config=model_config,
            extra_args=None,
            language=None,
            audio=samples.astype(np.float32),
        )
    )


def _run_phases(engine: Any, phases: Any, reply: dict[str, Any]) -> None:
    """See ``phases`` in the module docstring."""
    if not phases:
        return
    from vllm.sampling_params import SamplingParams

    model_config = engine.vllm_config.model_config
    # core's transcription route: max_model_len minus the one-token prompt
    params = SamplingParams(temperature=0.0, max_tokens=model_config.max_model_len - 1)
    finished: list[list[Any]] = []
    reply["reads"]["finished"] = finished
    names: dict[str, str] = {}

    def name_of(request_id: str) -> str:
        # The output's ID is the one given, or the engine's (which starts
        # with it); either way the request's own name is recorded.
        if request_id in names:
            return names[request_id]
        given = [n for n in names.values() if request_id.startswith(n)]
        return given[0] if given else request_id

    for phase in phases:
        for spec in phase:
            used = engine.add_request(
                spec["id"], _file_prompt(model_config, spec), params
            )
            names[str(used or spec["id"])] = spec["id"]
            names[spec["id"]] = spec["id"]
        while engine.has_unfinished_requests():
            for output in engine.step():
                if output.finished:
                    reason = output.outputs[0].finish_reason
                    finished.append([name_of(str(output.request_id)), reason])


def _start_async(request: dict[str, Any], reply: dict[str, Any]) -> Any:
    import asyncio

    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    async def run() -> None:
        llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**request["settings"]))
        try:
            reply["ok"] = True
            for name in request.get("reads", ()):
                reply["reads"][name] = await llm.collective_rpc(_target(name))
            await _run_streams(llm, request.get("streams") or (), reply)
            for name in request.get("after_reads", ()):
                reply["reads"][name] = await llm.collective_rpc(_target(name))
        finally:
            llm.shutdown()

    asyncio.run(run())
    return None


async def _run_streams(llm: Any, phases: Any, reply: dict[str, Any]) -> None:
    """See ``streams`` in the module docstring."""
    if not phases:
        return
    import asyncio

    import numpy as np
    import soundfile

    from support import served_clients

    hf_config = llm.model_config.hf_config
    results: dict[str, Any] = {}
    reply["reads"]["streams"] = results

    def samples_of(spec: dict[str, Any]) -> np.ndarray:
        audio, rate = soundfile.read(spec["audio"], dtype="float32")
        if rate != 16000:
            raise ValueError(f"{spec['audio']} is at {rate} Hz, not 16000")
        # ``repeat``: the file played that many times end to end
        return np.tile(np.asarray(audio, dtype=np.float32), int(spec.get("repeat", 1)))

    async def run(spec: dict[str, Any]) -> Any:
        samples = samples_of(spec)
        if spec.get("realtime"):
            from vllm_nemotron_asr_streaming.parakeet_unified.serving_model import (
                ParakeetUnifiedForRNNT,
            )

            done = await served_clients.transcribe_stream(
                llm, samples, model_cls=ParakeetUnifiedForRNNT
            )
            return {
                "text": done.text,
                "token_ids": done.token_ids,
                "finish_reason": done.finish_reason,
            }
        from vllm_nemotron_asr_streaming.parakeet_unified.buffered import Geometry
        from vllm_nemotron_asr_streaming.parakeet_unified.packer import (
            ParakeetPacker,
        )
        from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
            GEOMETRY_TABLE,
        )

        index = int(spec["geometry"])
        packer = ParakeetPacker(
            geometry=Geometry(*GEOMETRY_TABLE[index]),
            geometry_index=index,
            carrier_token_id=int(hf_config.audio_chunk_token_id),
        )
        units = packer.pack_file(samples)
        if not spec.get("failure"):
            return await served_clients.stream_units(llm, units, spec["id"])
        # The failure stream is expected to fail: core turns the model's
        # failure into a ``GenerationError`` raised from the stream, which
        # must not end the other streams of the phase. Any other error is a
        # real one and propagates.
        from vllm.exceptions import GenerationError

        units = failure_units(units, spec["failure"])
        try:
            return await served_clients.stream_units(llm, units, spec["id"])
        except GenerationError as error:
            return {
                "reports": [],
                "finish_reason": "error",
                "terminal": [],
                "failed": f"{type(error).__name__}: {error}",
            }

    for phase in phases:
        outcomes = await asyncio.gather(*(run(spec) for spec in phase))
        for spec, outcome in zip(phase, outcomes, strict=True):
            results[spec["id"]] = outcome
        for spec in phase:
            if spec.get("failure"):
                await _check_failure_stream(llm, spec, run, results, reply)


#: The most times the failure stream is sent to show its order.
FAILURE_ATTEMPTS = 3


def failure_units(units: list[Any], failure: dict[str, Any]) -> list[Any]:
    """The failure stream's units: the first ``failure["calls"]`` of the
    file's, the unit ``failure["changed_call"]`` (from 1) with the header's
    geometry index replaced by ``failure["geometry"]``. The host screens the
    header against the geometry table only, so the call is admitted and the
    device's stamp check fails it."""
    from types import SimpleNamespace

    import numpy as np

    calls, changed = int(failure["calls"]), int(failure["changed_call"])
    if len(units) < calls:
        raise ValueError(
            f"the failure stream needs {calls} units, the file packs {len(units)}"
        )
    out = []
    for number, unit in enumerate(units[:calls], start=1):
        if number == changed:
            prompt = dict(unit.prompt)
            data = dict(prompt["multi_modal_data"])
            row = data["audio"]
            row = row.clone() if hasattr(row, "clone") else np.array(row)
            row[2] = int(failure["geometry"])
            data["audio"] = row
            prompt["multi_modal_data"] = data
            unit = SimpleNamespace(prompt=prompt)
        out.append(unit)
    return out


async def _check_failure_stream(
    llm: Any,
    spec: dict[str, Any],
    run: Callable[[dict[str, Any]], Any],
    results: dict[str, Any],
    reply: dict[str, Any],
) -> None:
    """Evaluate the failure stream ``spec`` on the worker's step history, and
    send it again (under ``<id>.<attempt>``) while its order is not shown, at
    most :data:`FAILURE_ATTEMPTS` times in all. A wrong status, a wrapped
    history or a wrong call count ends the attempts at once."""
    from support.parakeet_graph_checks import evaluate_failure_stream

    attempts: list[dict[str, Any]] = []
    current = spec
    for attempt in range(1, FAILURE_ATTEMPTS + 1):
        if attempt > 1:
            current = {**spec, "id": f"{spec['id']}.{attempt}"}
            results[current["id"]] = await run(current)
        histories = await llm.collective_rpc("parakeet_graph_history")
        verdict = evaluate_failure_stream(histories[0], current["id"])
        outcome = results[current["id"]]
        failed = bool(outcome.get("failed")) or outcome.get("finish_reason") == "error"
        if not failed:
            verdict["problems"].append(
                f"{current['id']} did not end in the expected failure: "
                f"{outcome.get('finish_reason')!r}"
            )
        attempts.append({"id": current["id"], **verdict})
        if verdict["problems"] or verdict["order_shown"]:
            break
    last = attempts[-1]
    reply["reads"]["failure_sequence"] = {
        "attempts": attempts,
        "shown": bool(last["order_shown"]) and not last["problems"],
        "problems": list(last["problems"]),
    }


def _record_add_request(reply: dict[str, Any]) -> None:
    """Record every request ID the model state's ``add_request`` receives in
    ``reply["reads"]["add_requests"]`` (the worker runs in this process)."""
    from vllm_nemotron_asr_streaming.nemotron_asr.model_state_v2 import (
        NemotronASRModelState,
    )

    received: list[str] = []
    reply["reads"]["add_requests"] = received
    original = NemotronASRModelState.add_request

    def add_request(self: Any, req_index: int, new_req_data: Any) -> None:
        received.append(str(new_req_data.req_id))
        original(self, req_index, new_req_data)

    NemotronASRModelState.add_request = add_request


def _profiling_kv_cache_ref(reply: dict[str, Any]) -> None:
    """See ``"profiling-kv-cache-ref"`` in the module docstring
    (REG-STATE-019)."""
    from torch.multiprocessing.reductions import StorageWeakRef

    from vllm_nemotron_asr_streaming.nemotron_asr.state_layer import (
        NemotronStateLayer,
    )

    refs: list[Any] = []
    expired: list[bool] = []
    reply["reads"]["profiling_kv_cache_expired"] = expired
    original = NemotronStateLayer.bind_kv_cache

    def bind_kv_cache(self: Any, kv_cache: Any) -> None:
        # core's teardown of the profiling KV cache ran gc.collect already
        if refs:
            expired.append(bool(refs[0].expired()))
        else:
            refs.append(StorageWeakRef(kv_cache.untyped_storage()))
        original(self, kv_cache)

    NemotronStateLayer.bind_kv_cache = bind_kv_cache


def _inject_failed_requests(reply: dict[str, Any], request: dict[str, Any]) -> None:
    """See ``"inject-failed-requests"`` in the module docstring
    (REG-MS-005)."""
    from vllm_nemotron_asr_streaming.nemotron_asr.model_state_v2 import (
        NemotronASRModelState,
    )

    live = (request.get("inject") or {}).get("live")
    added: list[str] = []
    retired: list[str] = []
    steps: list[list[str]] = []
    injected: dict[str, list[Any]] = {"retired": [], "live": []}
    reply["reads"].update(
        added=added, retired=retired, step_rows=steps, injected=injected
    )
    current: dict[str, Any] = {"rows": None}
    cls = NemotronASRModelState
    add, remove = cls.add_request, cls.remove_request
    prepare, take = cls.prepare_inputs, cls.take_failed_requests

    def add_request(self: Any, req_index: int, new_req_data: Any) -> None:
        added.append(str(new_req_data.req_id))
        add(self, req_index, new_req_data)

    def remove_request(self: Any, req_id: str) -> None:
        # core also removes a new request before it adds it: not a retirement
        if req_id in added and req_id not in retired:
            retired.append(req_id)
        remove(self, req_id)

    def prepare_inputs(self: Any, input_batch: Any, req_states: Any) -> Any:
        rows = [str(r) for r in input_batch.req_ids]
        real = bool(rows) and all(r in added and r not in retired for r in rows)
        current["rows"] = rows if real else None
        if real:
            steps.append(rows)
        return prepare(self, input_batch, req_states)

    def take_failed_requests(self: Any) -> Any:
        result = take(self)
        rows, current["rows"] = current["rows"], None
        if rows is None:
            return result
        failed = set(result or ())
        if retired:
            failed.add(retired[0])
            injected["retired"].append(retired[0])
        victims = [r for r in rows if live and r.startswith(live)]
        if victims and len(rows) > 1 and not injected["live"]:
            failed.add(victims[0])
            injected["live"].append({"id": victims[0], "step": rows})
        return failed or result

    cls.add_request = add_request
    cls.remove_request = remove_request
    cls.prepare_inputs = prepare_inputs
    cls.take_failed_requests = take_failed_requests


def _child(request_path: str, reply_path: str) -> int:
    request = json.loads(Path(request_path).read_text())
    os.environ.update(request.get("env") or {})
    if request.get("mode", "llm") == "llm":
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    records = _Records()
    plugin_logger = logging.getLogger(PLUGIN_LOGGER)
    plugin_logger.addHandler(records)
    if plugin_logger.getEffectiveLevel() > logging.WARNING:
        plugin_logger.setLevel(logging.WARNING)
    reply: dict[str, Any] = {"ok": False, "reads": {}}
    stop = None
    try:
        from vllm_nemotron_asr_streaming import register

        register()
        if request.get("patch") == "suppress-profiling":
            from vllm.v1.worker.gpu import model_runner

            model_runner.GPUModelRunner.profile_cudagraph_memory = lambda self: 0
        if request.get("patch") == "record-add-request":
            _record_add_request(reply)
        if request.get("patch") == "profiling-kv-cache-ref":
            _profiling_kv_cache_ref(reply)
        if request.get("patch") == "inject-failed-requests":
            _inject_failed_requests(reply, request)
        start = _start_llm if request.get("mode", "llm") == "llm" else _start_async
        try:
            stop = start(request, reply)
        except Exception as error:  # noqa: BLE001 - reported to the parent
            chain = _chain(error)
            reply["ok"] = False
            reply["error"] = {
                "messages": [str(item) for item in chain],
                "types": [type(item).__name__ for item in chain],
                "traceback": traceback.format_exc(),
            }
    finally:
        reply["records"] = records.items
        Path(reply_path).write_text(json.dumps(_plain(reply)))
        if stop is not None:
            stop()
    return 0


def run_engine(
    directory: Path,
    request: dict[str, Any],
    *,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    """Start one engine for ``request`` (see the module docstring) in a child
    process and return its reply. The pytest process first releases its
    allocator's cached blocks, so the child's engine sees what the device
    has free."""
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    directory.mkdir(parents=True, exist_ok=True)
    index = len(list(directory.glob("engine-request-*.json")))
    request_path = directory / f"engine-request-{index}.json"
    reply_path = directory / f"engine-reply-{index}.json"
    log = directory / f"engine-{index}.log"
    request_path.write_text(json.dumps(request))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(TESTS), *filter(None, [env.get("PYTHONPATH")])]
    )
    with log.open("w") as output:
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "support.engine_child",
                str(request_path),
                str(reply_path),
            ],
            env=env,
            cwd=str(TESTS),
            stdout=output,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    if not reply_path.exists():
        tail = log.read_text()[-4000:]
        raise AssertionError(
            f"the engine child wrote no reply (exit {done.returncode}):\n{tail}"
        )
    if done.returncode != 0:
        # The child writes its reply before it stops the engine, so a failed
        # shutdown or a crash shows only in its exit status. An expected
        # startup refusal is a reply with ``ok`` false and exit status 0.
        tail = log.read_text()[-4000:]
        raise AssertionError(
            f"the engine child exited with status {done.returncode} after "
            f"writing its reply:\n{tail}"
        )
    result = json.loads(reply_path.read_text())
    result["returncode"] = done.returncode
    result["log"] = str(log)
    return result


#: Replies of the runs :func:`prestart` started, by run name.
_REPLIES: dict[str, dict[str, Any]] = {}
#: Failures of the runs :func:`prestart` started, by run name.
_FAILURES: dict[str, Exception] = {}


def prestart(runs: Iterable[tuple[str, Callable[[], dict[str, Any]]]]) -> None:
    """Start each ``(name, request factory)`` run once, one at a time, and
    keep its reply for :func:`reply`. A factory that fails or skips starts
    nothing; the test reports that when it calls the factory itself. A run
    that fails (a timeout, no reply, a nonzero exit status) is kept as that
    run's failure, which :func:`reply` raises, so only the tests that read
    the run fail and the session continues."""
    import pytest

    directory = Path(tempfile.mkdtemp(prefix="installed-engines-"))
    for name, make in runs:
        if name in _REPLIES or name in _FAILURES:
            continue
        try:
            request = make()
        except (Exception, pytest.skip.Exception):
            continue
        try:
            _REPLIES[name] = run_engine(directory, request)
        except Exception as error:  # noqa: BLE001 - raised by reply()
            _FAILURES[name] = error


def reply(name: str, make: Callable[[], dict[str, Any]], directory: Path) -> dict:
    """The reply of run ``name``: started at collection's end, or now. Raises
    if the run started at collection's end failed."""
    if name in _FAILURES:
        raise AssertionError(
            f"engine run {name!r}, started before the tests, failed"
        ) from _FAILURES[name]
    if name not in _REPLIES:
        _REPLIES[name] = run_engine(directory, make())
    return _REPLIES[name]


if __name__ == "__main__":
    sys.exit(_child(sys.argv[1], sys.argv[2]))
