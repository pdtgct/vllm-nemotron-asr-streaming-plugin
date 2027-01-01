# SPDX-License-Identifier: Apache-2.0
"""Session factory over the target core's persistent-state stream.

A session is one ``generate(input_generator, sampling_params, caller_id)``
task on an engine client that admits persistent-state streams. Core admits the
stream before it first reads the input generator, so that read is the
session's admission. The task belongs to the factory's session table from
before it starts until it has ended, or until the factory is torn down; how it
ended decides whether the stream's slot has retired (the session design,
Factory ownership, Retirement). The factory and its leases satisfy the
``SessionFactory`` and ``SessionLease`` protocols structurally; this package
never imports a frontend.

Importing this module imports vLLM, which ``vllm_nemotron_asr_streaming.session``
does not do until a factory is created.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import numpy as np
from vllm.engine.protocol import StreamingInput
from vllm.exceptions import (
    EngineFaultedError,
    GenerationError,
    MaxQueuedTokensError,
    QueueOverflowError,
    RetryableRequestError,
    VLLMValidationError,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine.exceptions import (
    EngineDeadError,
    EngineGenerateError,
    StreamAdmissionError,
)

from vllm_nemotron_asr_streaming.identity import ARCHITECTURE
from vllm_nemotron_asr_streaming.locales import default_locale
from vllm_nemotron_asr_streaming.lookahead import geometry_index, served_lookahead

from .errors import SessionFailed, SessionRefused
from .options import (
    parse_default_stop_history,
    resolve_window,
    stream_extra_args,
)
from .packer import Packer, Unit, wall_clock_ms
from .segments import (
    PUNCT_RUN_KEEP,
    FileTranscript,
    ReportRejected,
    Segmenter,
    SegmentReport,
    UnitFrames,
    join_finals,
)
from .timebase import FrameGeometry, TimeBase
from .vocabulary import Vocabulary

logger = logging.getLogger(__name__)

#: The per-label value columns the session reads from ``token_values``.
VALUE_COLUMNS = ("confidence", "frame")

#: Units ``transcribe_file`` packs and queues per ``feed``: a file is packed a
#: piece at a time, so the rows queued at once stay bounded however long the
#: file is (SESS-FILE-002); core's input credits bound its own read-ahead.
FILE_FEED_UNITS = 32
#: The served configuration's attribute that sets the server's default
#: ``stop_history`` in milliseconds, or ``"disabled"`` (``--hf-overrides``).
DEFAULT_STOP_HISTORY_KEY = "endpoint_stop_history_ms"

OPEN, FLUSHED, FAILED, ABORTED, RELEASED = (
    "open",
    "flushed",
    "failed",
    "aborted",
    "released",
)
#: Calls allowed per state. ``finish`` in ``released`` and ``release`` in
#: ``released`` return without effect; ``finish`` in ``aborted`` awaits the
#: cancelled task's end.
ALLOWED: dict[str, frozenset[str]] = {
    OPEN: frozenset({"feed", "update_locale", "flush", "abort"}),
    FLUSHED: frozenset({"finish", "release"}),
    FAILED: frozenset({"abort", "finish", "release"}),
    ABORTED: frozenset({"release", "finish"}),
    RELEASED: frozenset({"release", "finish"}),
}

PENDING, ACCEPTED, REFUSED = "pending", "accepted", "refused"

#: What core answers a stream's admission with once the engine is shutting
#: down. It reaches the task as the cause of an ``EngineGenerateError``.
ENGINE_SHUTDOWN_MESSAGE = "Server shutting down"
#: Request errors: core refused an input (SESS-ENG-009).
REQUEST_ERRORS = (VLLMValidationError, GenerationError)


class RetirementUnestablishedError(Exception):
    """The cleanup fault recorded when a session's ``generate()`` task ended
    without evidence that its stream retired, and its own exception is a
    cancellation or reached a caller (SESS-OWN-012)."""


def _refusal_reason(error: BaseException | None) -> str | None:
    """The ``SessionRefused`` reason of an error the task raised before the
    first read, or ``None`` when the error is not a refusal of the stream
    (SESS-OPEN-004)."""
    if isinstance(error, StreamAdmissionError):
        return error.reason
    if isinstance(error, (QueueOverflowError, MaxQueuedTokensError)):
        return "capacity"
    if isinstance(error, RetryableRequestError) or (
        isinstance(error, EngineGenerateError) and _is_shutdown_answer(error.__cause__)
    ):
        return "engine_shutting_down"
    return None


def _is_shutdown_answer(cause: BaseException | None) -> bool:
    """Whether ``cause`` is the exception core's client builds from the
    engine's shutdown answer: a plain ``Exception`` whose only argument is that
    message. It compares only a ``str``, and formats nothing, because an
    exception raised here would end the task's accounting before its fault is
    recorded."""
    if type(cause) is not Exception or len(cause.args) != 1:
        return False
    message = cause.args[0]
    return type(message) is str and message == ENGINE_SHUTDOWN_MESSAGE


def _check_samples(samples: Any) -> None:
    if (
        not isinstance(samples, np.ndarray)
        or samples.dtype != np.float32
        or samples.ndim != 1
        or not np.isfinite(samples).all()
    ):
        raise ValueError("samples must be a finite one-dimensional float32 array")


def _accept_all(count: int) -> None:
    """``transcribe_file`` accepts all of the file's audio."""
    del count


# @spec SESS-ENG-001, SESS-ENG-013
def _sampling_params(extra_args: dict[str, Any] | None = None) -> SamplingParams:
    # No ``max_tokens``: an input-driven stream ignores it, and each row's
    # count is bounded by the model's row bound.
    return SamplingParams(
        n=1,
        temperature=0,
        output_kind=RequestOutputKind.DELTA,
        skip_special_tokens=True,
        # The session decodes each segment from its own labels (SESS-TXT-001),
        # so core builds the token-only detokenizer for the stream.
        detokenize=False,
        extra_args=extra_args,
    )


# @spec SESS-OWN-007
def _retrieve(task: asyncio.Future) -> None:
    """Done-callback: retrieve a task's exception so it is never reported
    as unretrieved."""
    if not task.cancelled():
        task.exception()


# @spec SESS-FAC-005
class SessionLease:
    """One session: the lease a frontend holds, and the factory's record."""

    def __init__(
        self,
        factory: StreamingSessionFactory,
        caller_id: str,
        packer: Packer,
        locale: str,
        segmenter: Segmenter,
        timebase: TimeBase,
        extra_args: dict[str, Any] | None = None,
    ) -> None:
        self._factory = factory
        self.caller_id = caller_id
        #: Admission state of the factory's record (SESS-OWN-001).
        self.admission = PENDING
        self.state = OPEN
        self.failure: str | None = None
        self.task: asyncio.Task | None = None
        #: The task's coroutine ran (a task cancelled first never starts).
        self.started = False
        self.cleanup_task: asyncio.Task | None = None
        self.locale = locale
        self._packer = packer
        self._loop = asyncio.get_running_loop()
        #: Resolved at the input generator's first read or the task's end.
        self._ready: asyncio.Future[None] = self._loop.create_future()
        self._units: asyncio.Queue[Unit | None] = asyncio.Queue()
        self._busy = False
        #: A feed or flush is running.
        self._active = False
        self._open_waiting = False
        self._returned = False
        self._first_read = False
        self._input_exhausted = False
        #: The session requested the task's cancellation (SESS-LEASE-009).
        self._cancel_requested = False
        self._segmenter = segmenter
        self._timebase = timebase
        self._extra_args = extra_args
        #: The units yielded or queued whose completion reports have not
        #: arrived, in order, each with its frame counts and its outcome:
        #: ``None`` when its report was applied, else the lease's reason.
        self._outstanding: collections.deque[
            tuple[UnitFrames, asyncio.Future[str | None]]
        ] = collections.deque()
        #: Reports built from completion reports, not yet returned.
        self._reports: list[SegmentReport] = []
        self._finished = False
        #: The terminal output was observed after the input generator ended.
        self._finished_after_close = False
        self._finish_reason: str | None = None
        #: What ``generate()`` raised, and that exception's context, as the
        #: task's own coroutine read them.
        self._end_error: BaseException | None = None
        self._end_context: BaseException | None = None
        #: The lease took the task's end as its failure, or a call reported it.
        self._end_taken = False
        #: The task's exception was waiting for a running ``open``, ``feed`` or
        #: ``flush`` to raise it when the task ended; the call settles it
        #: (SESS-OWN-009).
        self._delivery_pending = False
        self._delivery_established = True
        #: ``teardown_all`` cancelled the task (SESS-OWN-011).
        self._shutdown_cancelled = False
        self._reported: set[str] = set()
        self._fault: BaseException | None = None

    # ------------------------------------------------------------ the task

    # @spec SESS-ENG-002, SESS-ENG-008, SESS-OWN-001
    async def _inputs(self) -> AsyncIterator[StreamingInput]:
        """The input generator: its first read is the admission; then each
        unit as soon as it is queued, without waiting for an earlier unit's
        outcome (core's credits bound how far ahead it is read). It runs in
        core's input task, so it touches no factory state."""
        if not self._first_read:
            self._first_read = True
            self.admission = ACCEPTED
            if not self._ready.done():
                self._ready.set_result(None)
        while True:
            unit = await self._units.get()
            if unit is None:
                self._input_exhausted = True
                return
            yield StreamingInput(prompt=unit.prompt)

    # @spec SESS-ENG-010, SESS-OWN-012
    async def _run(self) -> None:
        """The ``generate()`` task. It reads its own end: what ``generate()``
        raised and that exception's context, which an awaiter of the task
        does not see for a cancellation."""
        self.started = True
        try:
            async with contextlib.aclosing(
                self._factory._engine.generate(
                    self._inputs(), _sampling_params(self._extra_args), self.caller_id
                )
            ) as stream:
                async for output in stream:
                    self._on_output(output)
        except BaseException as error:
            self._end_error = error
            self._end_context = error.__context__
            if not self._first_read and _refusal_reason(error) is not None:
                self.admission = REFUSED
                self._factory._drop(self)
            raise
        finally:
            # Synchronously with the end: no other coroutine runs between the
            # coroutine's end and this decision, so an ``open`` cannot see
            # the factory's admission before the retirement is decided.
            self._on_end()

    # @spec SESS-ENG-003, SESS-TXT-001, SESS-TXT-003, SESS-TXT-004
    def _on_output(self, output: Any) -> None:
        """Handle one engine output without awaiting."""
        completion = output.outputs[0] if output.outputs else None
        if output.finished:
            self._finished = True
            self._finished_after_close = self._input_exhausted
            self._finish_reason = completion.finish_reason if completion else None
            return
        if self.state != OPEN:
            return
        if completion is None or completion.finish_reason != "stop":
            # Every output before the terminal one is a completion report.
            self._reject(
                "an output that is not a completion report: finish reason "
                f"{None if completion is None else completion.finish_reason!r}"
            )
            return
        self._take_report(completion)

    # @spec SESS-ENG-003, SESS-SEG-004, SESS-TXT-001, SESS-TXT-004
    def _take_report(self, completion: Any) -> None:
        """Apply a completion report to the oldest outstanding unit."""
        if not self._outstanding:
            self._reject("a completion report with no unit outstanding")
            return
        frames, outcome = self._outstanding.popleft()
        ids = completion.token_ids
        values = getattr(completion, "token_values", None)
        rows = None if values is None else len(values)
        try:
            if (rows is None and ids) or (rows is not None and rows != len(ids)):
                raise ReportRejected(
                    "abnormal_end",
                    f"an output has {len(ids)} tokens and "
                    f"{'no' if rows is None else rows} token_values rows",
                )
            if values is None:
                values = np.empty((0, len(VALUE_COLUMNS)), np.float32)
            self._reports.extend(self._segmenter.take(ids, values, frames))
        except ReportRejected as error:
            outcome.set_result(error.reason)
            self._reject(str(error), error.reason)
            return
        outcome.set_result(None)

    def _reject(self, why: str, reason: str = "abnormal_end") -> None:
        """Fail the lease, and every outstanding unit, with ``reason``."""
        logger.warning("session %s: %s", self.caller_id, why)
        self._fail_and_cancel(reason)

    # @spec SESS-EXP-001, SESS-OWN-012
    def _on_end(self) -> None:
        """The task's coroutine has ended (called from its own ``finally``)."""
        if (
            self.state == OPEN
            and self._returned
            and not self._active
            and not self._cancel_requested
        ):
            # The engine ended the stream while the lease was idle.
            self._fail(self._idle_reason())
            self._end_taken = True
        self._factory._on_generation_end(self)

    def _on_task_done(self, task: asyncio.Task) -> None:
        _retrieve(task)
        if self.cleanup_task is not None and self.cleanup_task.done():
            self._factory._drop(self)
        if not self._ready.done():
            self._ready.set_result(None)

    # ----------------------------------------------------- reading the end

    def _idle_reason(self) -> str:
        """SESS-EXP-001's reason for the task's end."""
        error = self._end_error
        if error is None:
            return "expired" if self._finish_reason == "abort" else "abnormal_end"
        if isinstance(error, EngineDeadError):
            return "engine_dead"
        return "abnormal_end"

    # @spec SESS-ENG-009, SESS-FLUSH-003
    def _unit_end_reason(self) -> str:
        """The reason for a task end while a unit is outstanding."""
        error = self._end_error
        if isinstance(error, EngineDeadError):
            return "engine_dead"
        if isinstance(error, REQUEST_ERRORS):
            return "rejected_input"
        return "abnormal_end"

    # @spec SESS-OWN-012
    def _retirement_established(self) -> bool:
        """Whether the task's end is evidence that core retired the stream."""
        if not self.started or self._finished:
            return True
        error = self._end_error
        if error is None:
            return False
        if not self._first_read and (
            isinstance(error, EngineFaultedError) or _refusal_reason(error) is not None
        ):
            return True
        if isinstance(error, (EngineDeadError, *REQUEST_ERRORS)):
            return True
        if isinstance(error, EngineGenerateError):
            return self._first_read
        if isinstance(error, asyncio.CancelledError):
            return self._end_context is None
        return False

    def _awaiting_delivery(self) -> bool:
        """A running ``open``, ``feed`` or ``flush`` will report the task's
        end when it resumes."""
        return self._open_waiting or (self._active and not self._cancel_requested)

    # @spec SESS-OWN-009, SESS-OWN-012
    def _settle(self, delivered: bool) -> None:
        """The waiting call has finished: it raised the task's exception
        (``delivered``) or it was cancelled, closed or returned without
        raising it. Records the fault the end owes (once)."""
        if not self._delivery_pending:
            return
        self._delivery_pending = False
        self._factory._settle_end(self, self._delivery_established, delivered)

    # ------------------------------------------------------------- failure

    # @spec SESS-LEASE-004, SESS-LEASE-005
    def _fail(self, reason: str) -> None:
        if self.state == OPEN:
            self.state = FAILED
            self.failure = reason
        self._fail_outstanding(self.failure or reason)

    # @spec SESS-ENG-012
    def _fail_outstanding(self, reason: str) -> None:
        """Fail every unit whose report has not arrived with ``reason``."""
        while self._outstanding:
            _, outcome = self._outstanding.popleft()
            if not outcome.done():
                outcome.set_result(reason)

    # @spec SESS-LEASE-008, SESS-LEASE-009
    def _request_cancel(self) -> None:
        """Request the task's cancellation, once: the session's only path for
        it (``abort``, a cancelled ``open``, a lease failure, a failed
        ``transcribe_file``); ``teardown`` and
        ``teardown_all`` cancel the task directly."""
        task = self.task
        if task is not None and not task.done() and not self._cancel_requested:
            self._cancel_requested = True
            task.cancel()

    def _fail_and_cancel(self, reason: str) -> None:
        self._fail(reason)
        self._request_cancel()

    def _failure(self, reason: str | None = None) -> SessionFailed:
        """The ``SessionFailed`` a call raises, noted as reported."""
        reason = reason or self.failure or "abnormal_end"
        self._reported.add(reason)
        return SessionFailed(reason)

    def _take_unit_end(self) -> SessionFailed:
        """The task ended while a unit was outstanding (SESS-ENG-009)."""
        self._end_taken = True
        self._fail(self._unit_end_reason())
        return self._failure()

    # -------------------------------------------------------- call checking

    @contextlib.contextmanager
    # @spec SESS-LEASE-001, SESS-LEASE-002, SESS-LEASE-003, SESS-LEASE-006
    # @spec SESS-LEASE-007
    def _call(self, name: str) -> Iterator[None]:
        """Serialization, closed factory, then state (SESS-LEASE-006)."""
        if self._busy:
            raise RuntimeError(f"a call is already running on session {self.caller_id}")
        if self._factory.closed:
            raise SessionFailed("cancelled", "the session factory is closed")
        if name not in ALLOWED[self.state]:
            if self.state == FAILED:
                raise self._failure()
            raise SessionFailed("state", f"{name} is not allowed in state {self.state}")
        self._busy = True
        converted = False
        try:
            try:
                yield
            except asyncio.CancelledError:
                raise
            except Exception:
                if not self._factory.closed:
                    raise
                converted = True
                raise SessionFailed("cancelled", "the session factory is closed")
            if self._factory.closed:
                # The call was waiting when the factory closed (SESS-OWN-006).
                converted = True
                raise SessionFailed("cancelled", "the session factory is closed")
        finally:
            self._busy = False
            self._settle(self._end_taken and not converted)

    @contextlib.contextmanager
    # @spec SESS-LEASE-004, SESS-LEASE-008
    def _io(self) -> Iterator[None]:
        """A feed or flush: a cancellation breaks the lease and requests the
        task's cancellation."""
        self._active = True
        try:
            yield
        except asyncio.CancelledError:
            self._fail_and_cancel("cancelled")
            raise
        finally:
            self._active = False
            task = self.task
            assert task is not None
            if task.done() and self.state == OPEN and not self._cancel_requested:
                self._fail(self._idle_reason())
                self._end_taken = True

    # --------------------------------------------------------- unit sending

    # @spec SESS-ENG-002, SESS-ENG-003, SESS-ENG-008, SESS-ENG-009
    async def _send(
        self, units: list[tuple[Unit, UnitFrames]], *, close: bool = False
    ) -> None:
        """Queue ``units`` at once (and, with ``close``, the end of the input
        generator after them), then await their outcomes in order; nothing is
        resent. A lease that fails meanwhile raises, whatever outcomes
        arrived first."""
        task = self.task
        assert task is not None
        if task.done():
            raise self._take_unit_end()
        outcomes = []
        for unit, frames in units:
            outcome: asyncio.Future[str | None] = self._loop.create_future()
            self._outstanding.append((frames, outcome))
            outcomes.append(outcome)
            self._units.put_nowait(unit)
        if close:
            # Exhausting the input generator is the close (SESS-ENG-008).
            self._units.put_nowait(None)
        for outcome in outcomes:
            if not outcome.done():
                await asyncio.wait({outcome, task}, return_when=asyncio.FIRST_COMPLETED)
            if self.state != OPEN:
                raise self._failure()
            if not outcome.done():
                raise self._take_unit_end()
            failure = outcome.result()
            if failure is not None:
                raise self._failure(failure)
        if not close and task.done():
            # The stream ended while the input was open, after the units'
            # reports: the feed fails instead of returning them (SESS-EXP-001).
            if self.state == OPEN:
                self._fail(self._idle_reason())
                self._end_taken = True
            raise self._failure()

    # ----------------------------------------------------------- lease API

    def _regular_frames(self, real_samples: int, *, padded: bool) -> UnitFrames:
        n_u = self._timebase.regular()
        b = self._timebase.padded_frames(real_samples) if padded else None
        return UnitFrames(n_u=n_u, real_samples=real_samples, padded_b=b)

    def _take_reports(self) -> list[SegmentReport]:
        reports, self._reports = self._reports, []
        return reports

    # @spec SESS-IN-001, SESS-IN-002, SESS-IN-003, SESS-IN-004
    # @spec SESS-EP-003, SESS-SEG-001, SESS-SEG-002, SESS-SEG-007
    async def feed(
        self,
        samples: np.ndarray,
        *,
        on_accepted: Callable[[int], Any],
        force_segment: bool = False,
    ) -> list[SegmentReport]:
        with self._call("feed"):
            _check_samples(samples)
            # The caller accepts the audio first: if it raises, nothing was
            # packed or sent and the lease is unchanged (SESS-IN-003).
            on_accepted(len(samples))
            with self._io():
                size = self._packer.unit_samples
                units = [
                    (unit, self._regular_frames(size, padded=False))
                    for unit in self._packer.append(samples)
                ]
                if force_segment:
                    # A forced end of utterance: the remainder, padded with
                    # zeros to one ordinary unit, then the forced boundary.
                    remainder = self._packer.buffered
                    padded = self._packer.pad()
                    if padded is not None:
                        units.append(
                            (padded, self._regular_frames(remainder, padded=True))
                        )
                await self._send(units)
                reports = self._take_reports()
                if force_segment:
                    reports.append(self._segmenter.force())
                return reports

    # @spec SESS-LOC-001, SESS-LOC-002, SESS-LOC-003
    async def update_locale(self, locale: str) -> None:
        with self._call("update_locale"):
            row = self._factory._locale_table.get(locale)
            if row is None:
                raise SessionRefused("locale", f"locale {locale!r} is not served")
            self._packer.set_locale_row(row)
            self.locale = locale

    # @spec SESS-FLUSH-001, SESS-FLUSH-002, SESS-FLUSH-003, SESS-SEG-008
    async def flush(self) -> SegmentReport:
        with self._call("flush"), self._io():
            valid = self._packer.buffered
            tail = self._packer.close()
            frames = UnitFrames(
                n_u=self._timebase.final_tail(valid),
                real_samples=valid,
                final_tail=True,
            )
            # The final tail is the stream's last input; the close follows it
            # at once (SESS-FLUSH-001).
            await self._send([(tail, frames)], close=True)
            self._take_reports()
            task = self.task
            assert task is not None
            await asyncio.wait({task})
            if (
                self.state == OPEN
                and self._end_error is None
                and self._finished
                and self._finished_after_close
                and self._finish_reason == "stop"
            ):
                self.state = FLUSHED
                return self._segmenter.terminal()
            self._end_taken = True
            self._fail(
                "abnormal_end" if self._end_error is None else self._unit_end_reason()
            )
            raise self._failure()

    # @spec SESS-FIN-001, SESS-LEASE-010
    async def finish(self) -> None:
        with self._call("finish"):
            if self.state == RELEASED:
                return
            # In ``aborted`` the cancelled task may still be ending. The wait
            # retrieves the task's exception without raising it, and
            # cancelling it does not cancel the task.
            assert self.task is not None
            await asyncio.wait({self.task})

    # @spec SESS-ABORT-001, SESS-ABORT-002, SESS-LEASE-009, SESS-LEASE-010
    async def abort(self) -> None:
        with self._call("abort"):
            assert self.task is not None
            self._request_cancel()
            # The cancellation stands even if this call is cancelled while it
            # waits, so the lease is aborted before the wait and ``release``
            # stays allowed; ``release`` keeps the session owned until the
            # task has ended.
            self.state = ABORTED
            self._fail_outstanding("cancelled")
            await asyncio.wait({self.task})

    # @spec SESS-REL-001, SESS-REL-002, SESS-REL-003, SESS-LEASE-010
    async def release(self) -> None:
        with self._call("release"):
            if self.state == RELEASED:
                return
            task = self.task
            assert task is not None
            if not task.done():
                try:
                    await asyncio.wait({task})
                except asyncio.CancelledError:
                    self._factory._start_cleanup(self)
                    raise
            self._factory._drop(self)
            self.state = RELEASED
            if (
                isinstance(self._end_error, EngineDeadError)
                and "engine_dead" not in self._reported
                and self._fault is None
            ):
                raise self._failure("engine_dead")

    # @spec SESS-TEAR-001, SESS-LEASE-009
    def teardown(self) -> None:
        task = self.task
        if task is not None and not task.done():
            task.cancel()


class StreamingSessionFactory:
    """Opens sessions on an engine client and owns them until their
    ``generate()`` tasks have ended."""

    supports_endpointing = True
    supports_word_time_offsets = True
    supports_punctuation_cleanup = True
    supports_transcribe_file = True

    # @spec SESS-FAC-004, SESS-OWN-001, SESS-GEOM-001, SESS-GEOM-002
    # @spec SESS-FAC-009, SESS-TOK-001
    def __init__(
        self,
        engine_client: Any,
        hf_config: Any,
        *,
        vocabulary: Vocabulary,
        value_columns: tuple[str, ...] = VALUE_COLUMNS,
        default_stop_history_ms: int | None | str = None,
        punct_run_keep: str = PUNCT_RUN_KEEP,
    ) -> None:
        self._engine = engine_client
        self._vocabulary = vocabulary
        #: Strip inserts a bare ``▁`` separator, so it needs one in the
        #: vocabulary (SESS-SEG-015).
        self.supports_strip_punctuation: bool = vocabulary.space_id is not None
        missing = [name for name in VALUE_COLUMNS if name not in value_columns]
        if missing:
            raise TypeError(
                "the served model declares no token_values column "
                f"{', '.join(map(repr, missing))}; it declares {value_columns!r}"
            )
        self._confidence_column = value_columns.index("confidence")
        self._frame_column = value_columns.index("frame")
        self._eou_token_id: int = int(hf_config.eou_token_id)
        self._punct_run_keep = punct_run_keep
        self._locale_table: dict[str, int] = dict(hf_config.prompt_dictionary)
        self._carrier_token_id: int = hf_config.audio_chunk_token_id
        # The server's geometry, read once: every session packs at it.
        self._right_context: int = served_lookahead(hf_config)
        self._geometry_index: int = geometry_index(self._right_context)
        self._frames = _frame_geometry(self._right_context)
        if vocabulary.blank != int(hf_config.blank_token_id):
            raise TypeError(
                f"the session vocabulary has {vocabulary.blank} labels; the "
                f"served blank_token_id is {hf_config.blank_token_id}"
            )
        #: The server's detector window ``T`` in frames, from its
        #: ``stop_history``, or ``None``: endpointing disabled unless a
        #: stream sets one.
        self.default_window_frames: int | None = parse_default_stop_history(
            default_stop_history_ms
            if default_stop_history_ms is not None
            else getattr(hf_config, DEFAULT_STOP_HISTORY_KEY, None),
            frame_ms=self._frames.frame_ms,
        )
        self.locales: frozenset[str] = frozenset(self._locale_table)
        self.default_locale: str | None = default_locale(self._locale_table)
        self.sessions: dict[str, SessionLease] = {}
        self.closed = False
        #: An unestablished retirement closed admission (SESS-OWN-012).
        self._admission_closed = False
        self._cleanup_tasks: set[asyncio.Task] = set()
        self._faults: list[BaseException] = []

    # @spec SESS-FAC-006, SESS-OPEN-001, SESS-OPEN-002, SESS-OPEN-003
    # @spec SESS-OPEN-004, SESS-OPEN-005, SESS-OPEN-006, SESS-OPEN-008
    # @spec SESS-OWN-006, SESS-OWN-012, SESS-OPEN-009, SESS-EP-002
    async def open(
        self,
        *,
        locale: str,
        endpointing: Any = None,
        word_time_offsets: bool = False,
        punctuation_cleanup: bool = False,
        strip_punctuation: bool = False,
        leading_space: bool = True,
    ) -> SessionLease:
        # Python binds the arguments before this body runs: a call with any
        # other argument, or without ``locale``, raises ``TypeError`` first.
        if self.closed:
            raise SessionFailed("cancelled", "the session factory is closed")
        if self._admission_closed:
            raise SessionRefused(
                "retirement_failed",
                "a stream's retirement was not established; the factory "
                "opens no session until it is torn down",
            )
        if locale not in self._locale_table:
            raise SessionRefused("locale", f"locale {locale!r} is not served")
        lease = self._make_lease(
            locale=locale,
            endpointing=endpointing,
            word_time_offsets=word_time_offsets,
            punctuation_cleanup=punctuation_cleanup,
            strip_punctuation=strip_punctuation,
            leading_space=leading_space,
        )
        caller_id = lease.caller_id
        self.sessions[caller_id] = lease
        task = asyncio.ensure_future(lease._run())
        lease.task = task
        task.add_done_callback(lease._on_task_done)
        lease._open_waiting = True
        try:
            await asyncio.wait({lease._ready})
        except asyncio.CancelledError:
            lease._open_waiting = False
            lease._request_cancel()
            if self.closed or not lease.started:
                self._drop(lease)
            else:
                self._start_cleanup(lease)
            lease._settle(False)
            raise
        lease._open_waiting = False
        if self.closed:
            # The factory closed while this open waited (SESS-OWN-006).
            self._drop(lease)
            lease._settle(False)
            raise SessionFailed("cancelled", "the session factory is closed")
        if not task.done():
            lease._returned = True
            return lease
        self._drop(lease)
        lease._end_taken = True
        lease._settle(True)
        if lease._first_read:
            # Core admitted the stream and then ended it (SESS-EXP-001).
            raise lease._failure(lease._idle_reason())
        error = lease._end_error
        refusal = _refusal_reason(error)
        if refusal is not None:
            raise SessionRefused(refusal, str(error)) from error
        reason = "engine_dead" if isinstance(error, EngineDeadError) else "abnormal_end"
        raise SessionFailed(reason, f"the stream ended before admission: {reason}")

    def _segmenter(
        self,
        *,
        word_time_offsets: bool,
        punctuation_cleanup: bool,
        strip_punctuation: bool,
        leading_space: bool,
    ) -> Segmenter:
        return Segmenter(
            self._vocabulary,
            eou_id=self._eou_token_id,
            frame_ms=self._frames.frame_ms,
            frame_samples=self._frames.frame_samples,
            words=bool(word_time_offsets),
            cleanup=bool(punctuation_cleanup),
            strip=bool(strip_punctuation),
            leading_space=bool(leading_space),
            run_keep=self._punct_run_keep,
            confidence_column=self._confidence_column,
            frame_column=self._frame_column,
        )

    def _make_lease(
        self,
        *,
        locale: str,
        endpointing: Any,
        word_time_offsets: bool,
        punctuation_cleanup: bool,
        strip_punctuation: bool,
        leading_space: bool,
    ) -> SessionLease:
        """A new lease for ``open``: its packer, segmenter and time base. Any
        refusal here leaves the factory unchanged."""
        window = resolve_window(
            endpointing,
            default_frames=self.default_window_frames,
            frame_ms=self._frames.frame_ms,
        )
        words = bool(word_time_offsets)
        segmenter = self._segmenter(
            word_time_offsets=words,
            punctuation_cleanup=punctuation_cleanup,
            strip_punctuation=strip_punctuation,
            leading_space=leading_space,
        )
        return SessionLease(
            self,
            str(uuid.uuid4()),
            Packer(
                right_context=self._right_context,
                geometry_index=self._geometry_index,
                locale_row=self._locale_table[locale],
                carrier_token_id=self._carrier_token_id,
                clock_ms=wall_clock_ms,
            ),
            locale,
            segmenter,
            TimeBase(self._frames),
            stream_extra_args(window=window, word_time_offsets=words),
        )

    # @spec SESS-FILE-001, SESS-FILE-002, SESS-FILE-003, SESS-FILE-004
    async def transcribe_file(
        self,
        samples: np.ndarray,
        *,
        locale: str,
        endpointing: Any = None,
        word_time_offsets: bool = False,
        punctuation_cleanup: bool = False,
        strip_punctuation: bool = False,
    ) -> FileTranscript:
        """Transcribe a complete file as one stream, unpaced: its units, then
        the final tail, through the same lease calls as a realtime stream.
        The stream keeps leading spaces, so its finals concatenate into the
        transcript."""
        _check_samples(samples)
        lease = await self.open(
            locale=locale,
            endpointing=endpointing,
            word_time_offsets=word_time_offsets,
            punctuation_cleanup=punctuation_cleanup,
            strip_punctuation=strip_punctuation,
        )
        finals: list[SegmentReport] = []
        try:
            step = lease._packer.unit_samples * FILE_FEED_UNITS
            for start in range(0, len(samples), step):
                reports = await lease.feed(
                    samples[start : start + step], on_accepted=_accept_all
                )
                finals.extend(r for r in reports if r.reason is not None and r.text)
            # The final tail is sent whatever the file's length.
            terminal = await lease.flush()
        except BaseException:
            # The factory owns the stream until its task ends; the caller
            # gets the exception now (SESS-FILE-004). The cancellation is
            # requested once: a lease failure may have requested it already,
            # and a second one could interrupt the abort ``generate()`` is
            # sending.
            lease._request_cancel()
            self._start_cleanup(lease)
            raise
        if terminal.text:
            finals.append(terminal)
        await lease.release()
        words = (
            tuple(w for r in finals for w in (r.words or ()))
            if word_time_offsets
            else None
        )
        return FileTranscript(
            finals=tuple(finals),
            text=join_finals(finals),
            words=words,
            processed_samples=len(samples),
        )

    def _drop(self, lease: SessionLease) -> None:
        if self.sessions.get(lease.caller_id) is lease:
            del self.sessions[lease.caller_id]

    # @spec SESS-OWN-002, SESS-OWN-003, SESS-REL-003
    def _start_cleanup(self, lease: SessionLease) -> None:
        """The owner is gone: one tracked task owns the session until its
        ``generate()`` task ends."""
        if self.closed:
            # No cleanup after the close: ``teardown_all`` returned the tasks
            # it owns, and a cancelled ``release`` leaves the record in place
            # (SESS-OWN-006).
            return
        task = lease.task
        if task is None or task.done():
            self._drop(lease)
            return
        if lease.cleanup_task is not None:
            return
        cleanup = asyncio.ensure_future(self._cleanup(lease, task))
        lease.cleanup_task = cleanup
        self._cleanup_tasks.add(cleanup)
        cleanup.add_done_callback(self._cleanup_tasks.discard)
        cleanup.add_done_callback(_retrieve)
        cleanup.add_done_callback(lambda done: self._on_cleanup_end(lease, done))

    # @spec SESS-OWN-003, SESS-LEASE-010
    async def _cleanup(self, lease: SessionLease, task: asyncio.Task) -> None:
        # No deadline of its own and no cancellation: the owner's ``abort``
        # or ``teardown``, the cancelled ``open``, the lease's failure or a
        # failed ``transcribe_file`` already requested the task's
        # cancellation, or the stream is ending.
        await asyncio.wait({task})
        self._drop(lease)

    # @spec SESS-OWN-010, SESS-OWN-011
    def _on_cleanup_end(self, lease: SessionLease, cleanup: asyncio.Task) -> None:
        if cleanup.cancelled():
            return
        error = cleanup.exception()
        if error is None:
            return
        if error is not lease._fault:
            self._record_fault(lease, error, "a cleanup task ended with an error")
        # The record goes once the generate() task has ended (SESS-OWN-002).
        if lease.task is None or lease.task.done():
            self._drop(lease)

    def _record_fault(
        self, lease: SessionLease, error: BaseException, what: str
    ) -> None:
        """Log ``error`` and keep it for the next ``drain``."""
        if lease._fault is None:
            lease._fault = error
        logger.warning(
            "session %s: %s: %r", lease.caller_id, what, error, exc_info=error
        )
        self._faults.append(error)

    # @spec SESS-OWN-009, SESS-OWN-011, SESS-OWN-012
    def _on_generation_end(self, lease: SessionLease) -> None:
        """Decide the session's retirement from how its task ended, at the
        end itself, and close admission when it is not established. The one
        cleanup fault the end owes is recorded now, or by the waiting call
        that settles it. Ends ``teardown_all`` caused, admission refusals
        before the first read, and tasks that never started, record
        nothing."""
        if not lease.started or lease._shutdown_cancelled:
            return
        error = lease._end_error
        if not lease._first_read and _refusal_reason(error) is not None:
            # A refusal is the opener's, never a cleanup fault, whether or not
            # ``open`` raises it (SESS-OWN-011); it establishes retirement.
            return
        given = (
            error
            if error is not None and not isinstance(error, asyncio.CancelledError)
            else None
        )
        established = lease._retirement_established()
        if not established:
            self._admission_closed = True
        if given is not None and lease._awaiting_delivery():
            lease._delivery_pending = True
            lease._delivery_established = established
            return
        self._settle_end(lease, established, lease._end_taken)

    def _settle_end(
        self,
        lease: SessionLease,
        established: bool,
        delivered: bool,
    ) -> None:
        """Record the fault a task end owes, at most one. ``delivered``: a
        caller received the task's exception (a call raised it, or the lease
        took it as its failure reason)."""
        error = lease._end_error
        undelivered = (
            error
            if error is not None
            and not isinstance(error, asyncio.CancelledError)
            and not delivered
            else None
        )
        if not established:
            fault = (
                undelivered
                if undelivered is not None
                else RetirementUnestablishedError(
                    f"session {lease.caller_id}: the generate() task ended "
                    "without evidence of retirement; the stream's abort may "
                    "not have been sent"
                )
            )
            self._record_fault(lease, fault, "retirement not established")
        elif undelivered is not None:
            # Whenever no caller receives an established, non-cancellation
            # exception and ``teardown_all`` did not cause the end
            # (SESS-OWN-009); that cause was filtered at the end itself.
            self._record_fault(
                lease, undelivered, "the generate() task ended with an error"
            )

    # @spec SESS-OWN-004
    async def drain(self, deadline: float) -> list[BaseException]:
        pending = [t for t in self._cleanup_tasks if not t.done()]
        if pending:
            await asyncio.wait(pending, timeout=max(0.0, deadline - time.monotonic()))
        faults, self._faults = self._faults, []
        return faults

    # @spec SESS-OWN-005, SESS-OWN-006, SESS-OWN-007
    def teardown_all(self) -> set[asyncio.Task]:
        self.closed = True
        tasks = set(self._cleanup_tasks)
        for lease in self.sessions.values():
            if lease.task is not None:
                tasks.add(lease.task)
        leases = {
            lease.task: lease
            for lease in self.sessions.values()
            if lease.task is not None
        }
        for task in tasks:
            if task.cancel() and task in leases:
                leases[task]._shutdown_cancelled = True
            if task.done():
                _retrieve(task)
            else:
                task.add_done_callback(_retrieve)
        return tasks


def _frame_geometry(right_context: int) -> FrameGeometry:
    """The served model's front end, read from the model package."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import PRE_ENCODE_DROP
    from vllm_nemotron_asr_streaming.nemotron_asr.manifests import (
        pre_encode_prefix_frames,
    )

    from .packer import FRAME_SAMPLES

    geometry = FrameGeometry(
        right_context=right_context,
        prefix_frames=pre_encode_prefix_frames(right_context),
        pre_encode_drop=PRE_ENCODE_DROP,
    )
    if geometry.frame_samples != FRAME_SAMPLES:
        raise TypeError(
            f"the encoder frame spans {geometry.frame_samples} samples; the "
            f"packer's frame is {FRAME_SAMPLES}"
        )
    return geometry


# @spec SESS-TOK-001
def _vocabulary(model_config: Any) -> Vocabulary:
    """The served tokenizer, read and checked once (SESS-TOK-001)."""
    from vllm.tokenizers import cached_tokenizer_from_config

    tokenizer = cached_tokenizer_from_config(model_config)
    return Vocabulary.from_tokenizer(
        tokenizer, blank=int(model_config.hf_config.blank_token_id)
    )


# @spec SESS-FAC-002, SESS-FAC-003
def create_session_factory(engine_client: Any, model_config: Any):
    """The factory for the served model, or ``None`` for any other
    architecture or for none (checked before anything else)."""
    architectures = getattr(model_config, "architectures", None) or (None,)
    architecture = getattr(model_config, "architecture", None) or architectures[0]
    if architecture != ARCHITECTURE:
        return None
    return build_session_factory(StreamingSessionFactory, engine_client, model_config)


# @spec SESS-FAC-003, SESS-FAC-010
def build_session_factory(
    factory_cls: Any, engine_client: Any, model_config: Any
) -> Any:
    """``factory_cls`` constructed for the served model after the engine and
    model checks. Public for another plugin's entry point, which names its own
    factory class (a subclass of ``StreamingSessionFactory``)."""
    if not callable(getattr(engine_client, "generate", None)):
        raise TypeError("the engine client has no callable generate()")
    if getattr(engine_client, "persistent_state", None) is not True:
        raise TypeError(
            "the engine client's persistent_state is not True: it does not "
            "admit persistent-state streams"
        )
    names = getattr(model_config, "token_value_names", None)
    if not names:
        raise TypeError(
            "the served model declares no token_values columns; the session "
            f"needs {VALUE_COLUMNS!r} (a core with token_values is required)"
        )
    return factory_cls(
        engine_client,
        model_config.hf_config,
        vocabulary=_vocabulary(model_config),
        value_columns=tuple(names),
    )
