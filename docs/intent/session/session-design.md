---
parent: high-level-design
prefix: SESS
---

# Session

## Context and Design Philosophy

A session is one live audio stream on one RFC 1 state slot. This component gives protocol
frontends a session API (open, feed, flush, abort, release) over the target core's persistent-state
stream: `AsyncLLM.generate` given an input generator, which core admits before it reads any input. It owns the packer that turns 16 kHz audio into the model's input units, and the projection
from the engine's labels to segment reports: utterance finals, words and their times. The same packer serves core's native `/v1/realtime`
through the model's `buffer_realtime_audio` hook and the chunk prompts of core's transcription
route (the `transcription` design), so every path segments audio identically. Every session,
every core realtime stream and every file runs at the server's one geometry, fixed at startup;
neither a frontend nor a session chooses it.

Guiding principles:
- **No unowned engine work.** Every task that talks to the engine belongs to the factory's session
  table from before it starts until it has ended (Retirement decides whether its slot has
  retired), or until the factory is torn down.
- **A final is never revised.** A segment closes at a model boundary, a forced end of utterance
  or the stream's normal close; any other end of a stream fails the session, and an open segment's
  text is never returned as final.
- **Ordered read-ahead within a feed.** A `feed` sends every unit it completes without waiting for
  earlier outcomes, up to core's credits, and core reports each input's completion in order, so
  the k-th completion report is the outcome of the k-th unit sent.

## Discovery and construction

Frontends find the factory through the entry-point group `vllm_riva_frontend.session_factories`,
name `nemotron_asr_streaming`, value
`vllm_nemotron_asr_streaming.session:create_session_factory`. Neither package imports the other;
the protocol is structural.

`create_session_factory(engine_client, model_config)`:
- returns `None` when the served architecture is not `Nemotron3_5AsrStreamingForRNNT`, before any
  other check;
- raises an error naming the missing item when the engine client has no `generate` or does not
  admit persistent-state streams (its `persistent_state` attribute is not `True`; `AsyncLLM` sets
  it from the model configuration's `has_persistent_state`). The frontend calls every installed
  constructor at startup and fails its whole startup on a raise, so the factory raises only when
  no session could run;
- otherwise returns a `SessionFactory`. `locales` is the set of the model's locale table keys,
  and `default_locale` the locale for a stream whose client names none: `auto` when the table has
  it, else the table's only locale, else `None` (the client must name one). The factory reads the
  server's geometry (Server geometry) when it is built and packs every session at it. It publishes
  no cadence attribute: there is no `served_cadences` and no `default_cadence`.

`session.factory.build_session_factory(factory_cls, engine_client, model_config)` holds the engine
and model checks and the construction. It is public, so another plugin's entry point can check its
own architecture and then build its own subclass of `StreamingSessionFactory` with the same checks.

## Protocol

```python
class SessionFactory(Protocol):
    locales: frozenset[str]
    default_locale: str | None

    supports_endpointing: bool              # True
    supports_word_time_offsets: bool        # True
    supports_punctuation_cleanup: bool      # True
    supports_strip_punctuation: bool        # True: the vocabulary has a bare ▁
    supports_transcribe_file: bool          # True (File transcription)

    async def open(
        self,
        *,
        locale: str,
        endpointing: EndpointingOptions | None = None,
        word_time_offsets: bool = False,
        punctuation_cleanup: bool = False,
        strip_punctuation: bool = False,
        leading_space: bool = True,
    ) -> SessionLease: ...
    async def transcribe_file(
        self,
        samples: np.ndarray,
        *,
        locale: str,
        endpointing: EndpointingOptions | None = None,
        word_time_offsets: bool = False,
        punctuation_cleanup: bool = False,
        strip_punctuation: bool = False,
    ) -> FileTranscript: ...
    async def drain(self, deadline: float) -> list[BaseException]: ...
    def teardown_all(self) -> set[asyncio.Task]: ...


class SessionLease(Protocol):
    async def feed(
        self,
        samples: np.ndarray,
        *,
        on_accepted: PieceAccepted,
        force_segment: bool = False,
    ) -> list[SegmentReport]: ...
    async def update_locale(self, locale: str) -> None: ...
    async def flush(self) -> SegmentReport: ...
    async def finish(self) -> None: ...
    async def abort(self) -> None: ...
    async def release(self) -> None: ...
    def teardown(self) -> None: ...


@dataclass(frozen=True)
class SegmentReport:
    generation: int                 # 0-based segment index in the stream
    text: str                       # decoding of the segment's kept labels; leading space per leading_space
    reason: Literal["model", "forced", "terminal"] | None   # None: the segment is open
    processed_samples: int          # the sample origin O: real samples of completed units
    words: tuple[WordTiming, ...] | None = None   # closed reports, when requested


@dataclass(frozen=True)
class WordTiming:
    word: str
    start_ms: int
    end_ms: int
    confidence: float
```

This is the session protocol of the notes utterance finals design
(`docs/workstreams/state-of-the-art-engine/models/async-streams/utterance-finals-split-design-2026-12-13.md`,
3.3), which owns the frontend mapping. `EndpointingOptions` restates Riva's `EndpointingConfig`
in milliseconds and fractions; a frontend may pass any object with its six attributes.

The bound method `open` takes six keyword-only arguments: `locale`, with no default, and the
stream options `endpointing`, `word_time_offsets`, `punctuation_cleanup`, `strip_punctuation` and
`leading_space`. Python binds
the arguments before the method's body runs, so a call that passes any other argument, such as
`cadence`, or omits `locale` raises `TypeError` before every check the body makes, the
closed-factory check included: it calls no engine method, inserts no session record and starts no
task. The behaviour of `open` below, and its closed-factory rule, apply to calls whose arguments
bind.

`samples` is a one-dimensional `float32` array of 16 kHz mono audio; other shapes or dtypes and
non-finite values raise `ValueError` and leave the lease unchanged, as does an exception from `on_accepted`, which `feed` propagates; an empty array is accepted (`on_accepted(0)`) and sends nothing. A valid
`feed` calls `on_accepted` exactly once with the samples' count and, once it returns, appends them all and sends every unit
they complete in order, and returns only after the last of those units' outcomes; it returns the
segment reports those outcomes caused, in unit order (Segments), then the forced report when
`force_segment` is set. `flush` returns the terminal report of the open segment.

**Time bounds.** Calls take no deadline argument; the caller bounds them by cancellation (for
example `asyncio.timeout`). Cancelling `feed` or `flush` while units may be in
flight leaves the session's position unknown, so the lease becomes **broken**: every later call
except `abort`, `release`, `finish` and `teardown` raises `SessionFailed(reason="cancelled")`.

## Lease states

| State | Entered by | Allowed calls |
| --- | --- | --- |
| `open` | `open` returns | `feed`, `update_locale`, `flush`, `abort`, `teardown` |
| `flushed` | `flush` succeeds | `finish`, `release`, `teardown` |
| `failed` | any failure, or a cancelled call | `abort`, `finish`, `release`, `teardown` |
| `aborted` | `abort` is called, even if that call is then cancelled | `finish`, `release`, `teardown` |
| `released` | `release` ends (returns, raises `engine_dead`, or raises `cancelled` after waiting while the factory closed) | `teardown` |

A lease call checks, in order:
1. **Serialization.** A call made while another call on the same lease is running raises
   `RuntimeError` (a caller bug) and changes nothing. `teardown()` is exempt: it is synchronous and
   may be called at any time, including during another call.
2. **Closed factory.** After `teardown_all()`, every call other than `teardown()` raises
   `SessionFailed(reason="cancelled")`, and so does a call that was waiting when `teardown_all()` ran,
   when it resumes, unless its caller cancelled it (it then propagates `CancelledError`).
3. **State.** A call not allowed in the current state raises `SessionFailed`: in `failed`, with the
   reason of the failure that put the lease there (for example `cancelled` or `expired`); in any
   other state, with `reason="state"`. Two calls are accepted outside the table and return without effect: `finish`
   and `release` in `released`. Where `finish` is allowed it awaits the end of the `generate()` task,
   which in `aborted` may still be ending after its cancellation.

The cleanup calls `abort`, `finish`, `release` and `teardown` never raise a failure already
raised to a caller of the lease. `finish` returns `None` once the task has ended, retrieving and not
re-raising the task's exception.

## Engine binding

Each session is one persistent-state stream: `generate(input_generator, sampling_params,
caller_id)` running as a factory-owned task. Core admits the stream
before it reads the input generator, and raises `StreamAdmissionError` from the task, before any
output, when it refuses.

- **Caller ID.** A fresh `uuid4` per session, never reused. Core keys the stream on an internal ID
  it derives from the caller ID, so the caller ID is only the stream's external name.
- **Sampling.** `n=1`, `temperature=0`, delta output, special tokens skipped, `detokenize=False`
  (Transcript projection), the stream's `extra_args` (Endpointing, Words), and no stop strings
  or stop token IDs, the same on every input (PSTATE-DECL-028, notes persistent-state specs, fixes
  them at admission). The session sets no `max_tokens`: core applies no token limit to an input-driven stream
  (PSTATE-DECL-027), and the model's row bound governs each row. Core refuses a stream whose
  parameters set, among others, `n > 1`, another output kind, stop strings, penalties, `bad_words`
  or `prompt_logprobs`. The model emits only labels and, under an endpoint policy, the EOU token;
  it emits no EOS and no stop token, so core's per-token stop test never ends a session's stream
  (PSTATE-END-008).
- **Inputs.** The input generator yields one `StreamingInput` (prompt only, no per-input sampling
  parameters) per packed unit, in order, as soon as the unit is packed. Core reads the generator
  only while it holds a free credit of `max_pending_stream_inputs` (`vllm/config/scheduler.py:290`,
  default 8), and releases a credit when the consumer receives that input's completion report
  (PSTATE-HIST-006), so core bounds how far the session reads ahead. Rows not yet read stay in the
  session's queue, so a session holds at most the units of one `feed` beyond core's credits; the
  producer bounds that by the size of the pieces it feeds, and the factory sets no cap of its own
  on a `feed`. Exhausting the generator is the close. The generator runs in core's input task, which may end it after the session has
  ended in two ways: by cancelling the task, which raises `CancelledError` where the generator
  awaits its queue's `get()`, or by closing the generator, which raises `GeneratorExit` at its
  `yield` (the target core closes a streaming input generator when the stream ends, including while it
  waits for a credit; HLD Approach, section 3). On either exception the generator touches no factory state, and no `finally`
  block of it does. A unit test cancels the input task while the generator awaits `get()`, and
  closes the generator while it is suspended at `yield`, and checks that the factory's state is
  unchanged.
- **Task shape.** The task iterates `generate()` under `contextlib.aclosing` and handles each
  output without awaiting, so every cancellation of the task lands inside `generate()` and the task
  ends only after the generator's cancellation handler has run.
- **Outcome of a unit.** Core publishes one completion report per applied input, in order
  (PSTATE-REPORT-001 to PSTATE-REPORT-005): an output with `finished=False` whose completion has
  finish reason `FinishReason.INPUT_COMPLETE`, public string `"stop"`
  (`vllm/v1/engine/__init__.py:91-96`), carrying the labels that input's row emitted, possibly
  none. The k-th report of a stream is the outcome of the k-th unit the session yielded. A
  non-finished output with any other finish reason, or with none, fails the lease with `abnormal_end`. A normal
  close ends with one terminal output, `finished=True`, finish reason `"stop"`, with no tokens
  (PSTATE-END-007; `vllm/v1/engine/output_processor.py:129-141`). Core ends a stream early by
  raising from `generate()` or by a terminal output with finish reason `error`, `abort` or
  `length` (Lease calls). Nothing is resent.
- **Per-unit accounting.** When the session queues a unit, it appends a future for that unit to an
  ordered deque. Each completion report pops the head future and resolves it once the session has
  applied the report to the segments (Segments). When the stream ends, or the lease fails, every
  pending future fails with the lease's reason; reports that arrived first have already resolved
  theirs and keep their effect on the segments.

## Lease calls

| Call | Behaviour |
| --- | --- |
| `open(locale, ...)` | Check, in order: the closed factory (`failed`, `cancelled`), the factory's own closed admission (`refused`, `retirement_failed`; Unestablished retirement), the locale: refuse one not in `locales` (`refused`, `locale`), then the endpointing options (`refused`, `endpointing`, naming the Riva field; Endpointing). None of these checks calls the engine, inserts a record or starts a task. Mint the caller ID, insert the session record, start the `generate()` task. Admission is signalled by the input generator's first read, which core makes only after it has admitted the stream. Return the lease on that signal. If the task has ended by the time `open` resumes after that signal (core admitted the stream and then ended it), `open` raises the lease's failure (Engine aborts while idle) and removes the record. If the task ends before the signal: `StreamAdmissionError` → `refused` with its `reason`; `QueueOverflowError` or `MaxQueuedTokensError` (core's request-queue limits, which `generate()` checks before admission) → `refused` with `capacity`; core's shutdown refusal (Error contract) → `refused` with `engine_shutting_down`; `EngineDeadError` → `failed` (`engine_dead`); another exception (among them `EngineFaultedError`, which core raises at admission while it awaits fault-tolerance recovery) or a normal end → `failed` (`abnormal_end`); in each of these cases `open` removes the record. |
| cancellation of `open` | Cancel the `generate()` task and hand the session to the factory's cleanup (below), which owns it until the task has ended. The record is removed at once only if the task never started. Once `open` has returned the lease, the caller owns cleanup. |
| stream end while a unit is outstanding | If the `generate()` task ends while `feed` or `flush` awaits a unit's outcome, the lease fails with `engine_dead` for `EngineDeadError`; with `rejected_input` for `VLLMValidationError` or `RetryableRequestError`, which is how core reports an input it refused (PSTATE-END-013, PSTATE-END-014, PSTATE-FAIL-016); with `abnormal_end` for any other `GenerationError`, among them the codes `model_failure` (the model failed a row) and `row_bound_exceeded` (a row over the bound); otherwise with `abnormal_end` (a terminal output with finish reason `error`, `abort` or `length`, another exception, or any end before the unit's completion report). Reports that arrived before the end keep their outcomes; every unit still outstanding fails with the lease's reason. |
| `feed(samples, on_accepted, force_segment)` | Call `on_accepted(len(samples))`; if it returns, append to the packer. Queue every unit the samples complete, in order, each with its future (Engine binding, Per-unit accounting), then await the futures in order. Return the segment reports they caused, in unit order; with no complete unit and no `force_segment`, return `[]` at once. With `force_segment`, then send the padded remainder, if any, and append the forced report (Segments). |
| `update_locale(locale)` | Refuse a locale not in `locales` (`refused`, `locale`), leaving the lease open with its current locale; otherwise every unit packed after the call, including one built from samples already buffered and the final tail, uses the new locale. |
| `flush()` | Pack and queue the final-tail unit with its future, end the input generator after it, then await the final tail's completion report and the stream's end. Success only for a normal close: the final tail's report, then a terminal output with `finished=True`, finish reason `"stop"` and no tokens, observed after our close; returns the terminal report of the open segment. Any other end fails the lease: a refused final tail (`rejected_input`, as above); an `error`, `abort` or `length` finish, a non-retryable `GenerationError`, or any other end (`abnormal_end`); a dead engine (`engine_dead`); cancellation (`cancelled`). |
| `finish()` | Await the `generate()` task's single end. |
| `abort()` | Request the task's cancellation (Ending the stream), move the lease to `aborted`, and await the task, bounded by the caller. The lease is `aborted` before the wait, so a caller whose bound cancels `abort` can still call `release`, which keeps the session owned until the task ends. |
| `release()` | Await the end of the `generate()` task (Retirement), bounded by the caller, then remove the record and move the lease to `released`. If the task ended with `EngineDeadError` that has not been raised to a caller or recorded as a cleanup fault, `release` raises it as `SessionFailed` with `engine_dead`, a fault the frontend escalates; otherwise `release` returns. A cancellation before the task has ended hands the session to the factory's cleanup. |
| `teardown()` | Cancel the `generate()` task, even if its cancellation was already requested; no awaits and no direct engine calls. |

**Ending the stream.** A session ends its stream by cancelling the `generate()` task, whose
cancellation handler sends core the stream's abort and then re-raises. The session requests that
cancellation at most once: when `abort` is called, when a cancelled `open` gives the session up,
or when the lease fails while the task is still running (a cancelled `feed` or `flush`, the
transcript limit, a non-finished output other than a completion report), keeping the failure's
reason. A later
`abort` on a lease whose cancellation was already requested only awaits the task. Only
`teardown()` and `teardown_all()` cancel again, and a cancellation delivered while the handler
runs can interrupt the abort it sends (Retirement). Every wait on the task (`abort`, `finish`,
`release`, a cleanup task) is cancellation-safe: cancelling the waiter does not cancel the task.

**Engine aborts while idle.** Core ends a held stream with an `abort` finish when the engine is
paused in abort mode (`pause_generation`'s default mode), when core shuts down (its default
shutdown aborts every held stream), or when an operator aborts the request. Core has no deadline of its own for
a stream that is never fed or waits idle between inputs: such a stream stays admitted, and counts against core's
active limit, until its owner flushes or aborts it, so the frontend's own idle bounds are what end
it. When the `generate()` task ends with an `abort` finish while the lease is `open`, the session
has no unit outstanding (every queued unit has its completion report), no `flush` is in progress, and the session has not requested the task's
cancellation, the lease fails with `expired` (the engine ended an idle stream), and the next call
raises it. An idle end by
`EngineDeadError` fails it with `engine_dead`, and any other idle end with `abnormal_end`.

## Factory ownership

- **Session table.** One record per session, keyed by caller ID, inserted before `generate()`
  starts. Its admission state is `pending` until the outcome is known, then `accepted` (the input
  generator's first read) or `refused` (the task ended with `StreamAdmissionError`,
  `QueueOverflowError`, `MaxQueuedTokensError` or core's shutdown refusal (Error contract) before
  that read). A task that is cancelled, or ends with another exception, before either signal leaves the state `pending`: core may already
  have admitted the stream, and the task's cancellation handler aborts it.
- **Retirement.** Core frees a stream's slot, removing it from the counts its admission check
  reads, before it publishes the stream's terminal output; it frees an aborted stream when it
  handles the abort; and it handles one engine client's messages in order, so a later admission
  from the same engine client never counts a stream whose abort that client sent first. Core
  offers no retirement signal, so the factory decides a session's retirement from how its
  `generate()` task ended. Once `AsyncLLM.generate` holds the stream's output collector, every
  exception handler but the dead engine's awaits the stream's abort before it re-raises; admission
  also sends the abort when its admission call raises; a refusal or validation failure before
  admission needs none. The factory relies on that send: it
  cannot observe whether the send completed, and after `generate()` returns, the plugin has no way
  to name the stream to core (core keys it on an internal ID the output processor has dropped).
  Retirement is established only on evidence:
  - the task observed a finished output (core freed the slot before publishing it);
  - the task never started, or ended before its input generator was first read with a refusal
    (`StreamAdmissionError`, `QueueOverflowError`, `MaxQueuedTokensError`, or core's shutdown
    refusal, which the engine answers without handling the admission) or with
    `EngineFaultedError`, which core's admission check raises before core or the output processor
    registers the stream: core never held the stream;
  - the task ended with `EngineDeadError`, wherever that arose (the engine is gone);
  - the task ended with a request error (`VLLMValidationError` or `GenerationError`, each with its
    subclasses), which `generate()` raises before admission, when no stream is registered, or
    after its own abort returned;
  - the task ended with `EngineGenerateError` after its input generator was first read: once the
    stream is registered, `generate()` raises it only after its own abort returned;
  - the task ended with a `CancelledError` that carries no other exception as its context (the
    cancellation handler re-raised it after its abort returned).

  Every other end leaves retirement unestablished: among them an exception from an abort that
  raised, `EngineGenerateError` before the first read other than core's shutdown refusal (raised
  when admission's call or its abort failed), a `CancelledError` whose context is another exception (a cancellation interrupted an abort), and
  any end not listed. A send that fails without the factory seeing it leaves the stream held in
  core with no deadline (Future roadmap 3).
- **Unestablished retirement.** When a task end does not establish retirement, the factory records
  one cleanup fault for it and closes its own admission at once: every later `open` raises
  `SessionRefused` with reason `retirement_failed` before any engine call, until the factory is
  torn down. The fault is the task's exception when it is not a `CancelledError` and no caller
  receives it, and otherwise a separate error stating that the stream's abort may not have been
  sent. Recording that fault does not change the result of a call running when the task ended:
  `open`, `feed` and `flush` report their session's failure, `abort` returns normally, `finish`
  retrieves the task's exception without raising it, and `release` raises only an unreported
  `EngineDeadError` (the `release` row), except a call that raises `cancelled` because the factory
  closed while it waited (Lease states, closed-factory check). The frontend answers any retained fault by shutting down (it
  escalates every fault `drain` returns). Cancellations by `teardown_all()` close the factory, so
  the ends they cause record no fault.
- **Ownership until the task ends.** The factory keeps a record until its `generate()` task has
  ended; a `refused` record is removed at once, because its task has already ended.
- **Cleanup tasks.** A session whose owner is gone (a cancelled `open`, a `release`
  cancelled before the task ended) gets one tracked cleanup task that awaits the `generate()`
  task's end, with no deadline of its own, and then removes the record. Cleanup tasks run until
  they finish or the factory is torn down. A cleanup task never cancels the `generate()` task: the
  owner's `abort` or `teardown`, the cancelled `open` or the lease's failure (Ending the stream)
  already requested it, or the stream is ending.
- **Cleanup faults.** A cleanup fault is an exception no caller can receive, logged and kept until
  one `drain` returns it, even after its session record is removed. There are three kinds:
  1. A `generate()` task ending with an exception other than `CancelledError` that establishes
     retirement and that no caller receives, when `teardown_all()` did not cause the end. No caller
     receives it when, for example, the task ended after its session was handed to a cleanup task
     or after a cancellation the session requested (`abort`, a cancelled call, or a lease
     failure), or the call waiting for that end returned, was cancelled or
     raised another result. A call converted to `cancelled` by the closed factory does not deliver
     the exception. An `abort` awaiting such an end returns normally.
  2. A task end that does not establish retirement (Unestablished retirement).
  3. An exception of a cleanup task itself.

  A task end yields at most one fault, whichever kind applies. An admission refusal (it ends the
  task before the first read, whether or not `open` raises it), a generation failure raised to a
  lease caller, and the ends of tasks `teardown_all` cancels are not faults. This matches the
  frontend's fault contract, which the seam conformance suite (SESS-FAC-007) checks.
- **`drain(deadline)`** awaits the cleanup tasks until `deadline`, an absolute time on
  `time.monotonic()`, and returns the cleanup faults recorded since the previous `drain`, clearing
  them; tasks still running stay owned by the factory.
- **`teardown_all()`** is terminal: it sets `closed` synchronously, cancels every task it owns and
  returns them. After it, `open` raises (`failed`, `cancelled`), as does an `open` that was waiting for admission (it removes its record first), cancellation paths start no cleanup
  task (a pending `open` cancels and drops its record; a cancelled `release` leaves it in place), and lease calls other than `teardown()` raise. Every
  cancelled task carries a done-callback that retrieves its exception.

## Error contract

Exceptions raised by `open` or a lease carry two attributes the frontend reads with `getattr`:
- `session_error = "refused"`, with `reason` one of `capacity`, `active_limit`, `engine_paused`,
  `engine_shutting_down`, `locale`, `retirement_failed` (the factory closed its admission,
  Unestablished retirement), or another reason `StreamAdmissionError` carries;
- `session_error = "failed"`, with `reason` one of `rejected_input`, `abnormal_end`, `expired`,
  `engine_dead`, `cancelled`, `output_capacity`, `input_capacity`, `state`. No path of this
  plugin raises `input_capacity`, because a stream has no input limit (Packer, Limits); the reason
  stays in the set because the frontend maps it.

Core's `StreamAdmissionError` names `engine_paused` (the engine is paused or asleep) and
`active_limit` (core's active streams have reached `--max-num-active-seqs`). The factory passes
its `reason` through unchanged, so a reason a later core adds reaches the frontend, which projects
an unknown reason as an internal error. The plugin defines `SessionRefused` and `SessionFailed`
carrying the two attributes. Other exceptions (`ValueError` for bad audio, `RuntimeError` for
concurrent calls, `TypeError` for an `open` call with an argument that does not bind to its signature) carry
neither and indicate a caller bug.

Once the server is shutting down, core refuses a new stream, and no work has started on it, so the
client can send it again to another replica. `open` reports this as `refused` with reason
`engine_shutting_down`. In the release core the engine rejects the admission call, which
`generate()` raises as an `EngineGenerateError` caused by a plain `Exception` whose only argument is
`Server shutting down`. Core gives this no type of its own, so the factory matches the exception's
type and argument, and a test runs core's own rejection to pin them. It formats no exception's text,
because one whose text cannot be read would otherwise escape the accounting of Factory ownership.
The factory also accepts `RetryableRequestError`, which `check_admission` would raise at shutdown
with vllm-project/vllm#78534; no path of the release core raises it before the first read. In both
cases the engine never held the stream, so the refusal establishes retirement. An accepted stream is
not affected: these errors are read as refusals only before the first input is read.

## Packer

The packer turns a stream of samples into units of the model's envelope. One packer belongs to one
session (or one core realtime stream) and is fixed to the server's geometry. The packer itself
takes the geometry as a parameter, so it is defined and tested for all five implemented
geometries.

**Envelope.** Each unit is a prompt of exactly one token, the stream chunk-carrier token
(`blank + 2`), plus one audio row of width 17,927: a 7-value header
`[version=3, valid_samples, geometry_id, final_tail, prompt_index, reserved, admission_ms_mod]`
followed by samples, zero-padded. The packer writes 0 in `reserved`, and the model reads it
nowhere. Every header value is an integer below 2^24 so it is exact in float32. The prompt gives
its audio item a unique multimodal identifier (`multi_modal_uuids`, a new `uuid4` per unit), so
two units with identical content, such as consecutive silent chunks, never share an identifier.
Core keys its encoder cache by identifier, and a reused identifier whose embedding count differs
from the cached entry's ends the stream (PSTATE-END-014); when the plugin's processor-cache
setting leaves an item without one, core generates a per-render identifier
(`vllm/renderers/base.py:939-967`), and the explicit identifier keeps identity independent of
that setting.

**Segmentation.** For geometry `g` with right context `r`, a regular unit carries exactly
`s_g = 1280 × (r + 1)` samples (1,280 at 80 ms, 8,960 at 560 ms, 17,920 at 1120 ms).
The packer stamps no sequence: the model counts each stream's applied inputs itself (the
`registration` design, Input-driven streams), and core delivers a stream's inputs in order, one
per step (PSTATE-INPUT-007). The final tail is the one unit with `final_tail = 1`; it
carries the remaining samples, strictly fewer than `s_g` and possibly zero, and is always the last
unit.

**Fields.** The row is `float32`. `valid_samples` is the number of samples the unit carries;
`final_tail` is 1 for the final tail and 0 for every other unit. `geometry_id` is the geometry's
index in the implemented order: right context 0, 1, 3, 6 and 13 (80, 160, 320, 560 and 1120 ms)
have indices 0 to 4. `prompt_index` is the
locale's row in the locale table, as of when the unit is packed. `admission_ms_mod` is the
wall-clock time, in epoch milliseconds modulo 2^24, at which the unit became complete (its last
sample was appended, or `flush` was called for the final tail). The model
reconstructs each unit's deadline from it, which is valid while a unit is used within 2^24 ms
(about 4.6 hours) of being stamped.

**Limits.** A stream has no input limit. The header holds no count, and the model's count of a
stream's applied inputs is an `int64`, which at 80 ms per unit lasts about 2.3 × 10^10 years.
`admission_ms_mod` wraps every 2^24 ms by design.

**Producers.** Three callers drive the one packer: the session factory, `pack_realtime` for core's
`/v1/realtime`, and, in the proposed core-route design, `get_generation_prompt` for the chunk
prompts of core's transcription route (the `transcription` design, Chunk prompts), which would build
one unit per chunk with a fresh packer and close it on the final chunk. In v0.2.0rc2
`get_generation_prompt` refuses every file, and `transcribe_file` is the factory's file producer.

## Server geometry

A server serves exactly one of the five implemented geometries, fixed at startup (the HLD's
Constraint "One geometry per server, chosen at startup"). `registration` resolves it: the
checkpoint's default lookahead unless `num_lookahead_tokens` in `--hf-overrides` selects another.
This component calls it the *server's geometry*: one right context `r` and its geometry index.

- **One definition.** `served_lookahead(hf_config)` in `vllm_nemotron_asr_streaming.lookahead`
  (`registration`, REG-LA-001) returns the server's lookahead, its right context `r`; the geometry
  index comes from the implemented table (SESS-PACK-005) as `geometry_index(r)`. The session
  factory, `buffer_realtime_audio`, the model's geometry check (below) and `transcription`'s
  `get_generation_prompt` all obtain it through that function (REG-LA-009), so no reader can
  disagree with another on the field or its fallback.
- **One lookahead for the server's lifetime.** The configuration is fixed once startup ends, so
  every session the factory opens, every core realtime stream and every file on core's
  transcription route runs at the same lookahead for as long as the server process lives.
  No lease call, request field or frontend call selects or changes it; `update_locale` changes
  only the locale. A frontend that ingests a file through sessions, and a client that uploads the
  same file to core's transcription route, therefore get the same lookahead, which the HLD's
  equivalence goal requires.
- **No discovery.** The factory publishes no cadence, and a frontend neither passes one nor reads
  one. The frontend sends samples in pieces of any size; the packer alone segments them.

**Geometry check in the model.** The model state fails, at planning, the row of any unit whose
`geometry_id` is not the server's geometry index, whether it is a stream's first unit or a later
one. It fails the row through the row-failure path before the step's CHUNK bucket forms: the
model state returns the request from `take_failed_requests`, a fault known on the host when the
step is issued (PSTATE-FAIL-010), and the row commits no state and emits nothing. Core ends the
stream with a `GenerationError` of code `model_failure`, which a session reports as
`abnormal_end`. No plugin path can send such a unit, because every producer packs at the server's
geometry; the check protects direct clients of the engine. This plan-time row failure is the
HLD constraint's rule for a row at another geometry; it is not a stream-admission refusal, which
`open` reports as `SessionRefused` with the reason core's `StreamAdmissionError` carries. The transaction's
device geometry status remains a cross-check behind it.

**Row status in the model.** No row status is recoverable. A row whose transaction rejects it,
with transaction graphs on or off, reports failure through its sampler's per-row failure flag
(PSTATE-FAIL-009) and marks the stream's page failed, so no later row of the stream, one launched
before the host learns of the failure included, commits state or emits tokens (PSTATE-FAIL-005;
the `registration` design, Row failure). The step and its other rows continue. Core ends the
stream with `GenerationError` code `model_failure`, and a row over the row bound with code
`row_bound_exceeded` (PSTATE-FAIL-014); the session maps both to `abnormal_end` (SESS-ENG-009 for
a unit outstanding, SESS-EXP-001 for an idle lease). An input that core refuses is a different
path: core ends the stream with `VLLMValidationError` or `RetryableRequestError`, and the session
reports `rejected_input` (Lease calls).

## Compatibility with frontends

The structural protocol has no version negotiation, so this plugin is released only together
with a counterpart `vllm-riva-frontend` release that opens sessions by locale only, and the two
are qualified as a pair. This factory meets a mismatched frontend as follows:
- A frontend that reads `served_cadences` when it discovers or starts the factory finds no such
  attribute and fails its own startup; `vllm-riva-frontend` v0.4.0b1 does this.
- A frontend that bypasses that discovery and calls `open` with a `cadence` gets `TypeError` from
  argument binding (Protocol), so it opens no session.

**Counterpart pin and conformance run.** This repository's test dependencies are the one place
that pins the counterpart release, as two direct references at the same `vllm-riva-frontend`
release tag: the frontend itself and its `vllm-riva-frontend-dev` distribution (the repository's
`dev/` subdirectory), which carries the seam conformance suite
(`vllm_riva_frontend_dev.seam_conformance`) and its adapter types, and which no deployment
installs. The README's compatibility line repeats the tag. This repository's conftest registers
the suite for pytest assertion rewriting before it is imported; a test module imports the suite's
tests and defines the fixture `seam`, an adapter built from `vllm_riva_frontend_dev`'s types over
the factory that `create_session_factory` returns for `Nemotron3_5AsrStreamingForRNNT`, built on
this repository's engine double. Each suite test carries its own `asyncio` mark. The tier 1 record
names the tag and the command it ran. A run in which either distribution is missing, `seam` is not
defined, or the suite's tests are skipped does not meet tier 1. The suite's parts that need a real
engine client on the stage 2 build (the GPU lane) are not tier 1; they belong to tier 2. The engine
double models the target core's persistent-state stream as this design states it (Engine binding,
Retirement), so a tier 1 pass shows the factory meets the frontend's obligations against that model;
tier 2 checks the model against the real core.

**What the counterpart release states.** Tier 1 (SESS-FAC-007) is met only at a counterpart
release whose seam conformance suite and factory obligations state this design's ownership:
- `release` returns only once the generation task has ended; there is no holding task, and
  `release` after a completed `abort` returns without suspending;
- a session's retirement is held by keeping its generation task awaiting the engine's abort
  (`slow_engine_abort`) and failed by making that handler raise (`fail_engine_abort`); there is no
  retirement wait separate from the generation task, and no fault kind for one;
- `release` suspends only while the generation task is running, so a cancelled `release` hands
  the session over only then, and only while the factory is open (SESS-OWN-006);
- a lease that fails while its stream is open has its generation task cancelled at the failure;
- the retained faults include a generation task's exception that no caller receives, and a fault
  stating that a stream's abort may not have been sent when the task's end does not establish
  retirement; a factory with such an end refuses every later `open` with `retirement_failed`,
  which the frontend maps as it maps `engine_paused`;
- `expired` means the engine ended an idle stream (a pause in abort mode, core's shutdown or an
  operator abort), not an engine deadline.

The counterpart release is `vllm-riva-frontend` v0.5.0rc2 (`1f7a89a`), whose suite
states the above and the utterance finals protocol; the pin and the README's compatibility line
name it. Its suite has the same tests as v0.5.0rc1's (`6cd0a5c`): v0.5.0rc2 changes how the
frontend's gRPC route answers audio messages, not the session protocol. Ordered read-ahead within a feed
leaves the protocol unchanged, but an unchanged signature does not establish compatibility, so
the pair is requalified on this design: tier 1's seam conformance suite with nothing skipped, and
a stage 2 round on `Recognize` and `StreamingRecognize`. Tier 1 has passed for each release from
v0.2.0rc1 to v0.2.0rc4, for v0.2.0rc4 with v0.5.0rc2. The stage 2 round is incomplete: the v0.2.0rc2 A40 round
replayed `StreamingRecognize` and the Riva Realtime WebSocket, with v0.5.0rc1, but not `Recognize`. The frontend maps both `rejected_input`
and `abnormal_end` to `internal` (its ING-ERR-013), so a failed row reaches its clients as it did
before. The suite of v0.4.0b3 holds and fails a retirement
wait apart from the generation task, which the target core offers no way to arrange, so v0.4.0b3 is
not a counterpart release. The suite of v0.4.0b4 states the pre-finals protocol (`feed` returns
strings), so v0.4.0b4 is not one either.

## Core `/v1/realtime`

The model's `buffer_realtime_audio(audio_stream, input_stream, model_config)` hook runs the packer at
the server's geometry, with the locale `auto` when the locale table has it, else its only
locale; a multi-locale table without `auto` makes the hook raise `ValueError` naming the locales.
It yields one prompt per unit and the final tail when `audio_stream` ends. The model class sets
`realtime_feeds_output_tokens = False`, so core puts no output on `input_stream`
(PSTATE-DECL-032, PSTATE-DECL-033; `vllm/entrypoints/speech_to_text/realtime/connection.py:200-224`),
and the hook does not read it. Core admits this
route's stream as a persistent-state stream, as it does a session's, and an input it refuses ends
the stream; that is core's contract for this route. When `generate()` raises for such a stream,
for an admission refusal, a failed row, a row over the bound or a refused input, the route sends
one `error` event with code `processing_error` and no `transcription.done` (PSTATE-DECL-036).

## File transcription

`transcribe_file(samples, *, locale, endpointing=None, word_time_offsets=False,
punctuation_cleanup=False, strip_punctuation=False)` transcribes a complete file as one
input-driven stream. It is the file path on every core in v0.2.0rc4, until core's transcription route can split a file at exact sample
positions: core's route chunks a file with its own splitter and calls the model's
`get_generation_prompt` once per chunk, and that hook cannot tell which chunk is the last, so the
route cannot send a final tail. The model therefore refuses core's `/v1/audio/transcriptions`,
and the frontend serves files through this call when the factory declares
`supports_transcribe_file`.

The call checks the samples as `feed` does, opens a session with the given options, feeds the
file unpaced in pieces of `FILE_FEED_UNITS` (32) units, flushes, and releases the session. The
pieces bound the rows the session packs and queues at once, whatever the file's length; core's
input credits bound its read-ahead. Each `feed` returns after its piece's reports, so the
stream's input queue empties once per piece. The final tail is always sent, so a file whose length is a
multiple of the unit still flushes the encoder's lookahead. Open reports are dropped; the result
keeps the closed reports with text (`finals`), their texts concatenated (`join_finals`; the call
opens its stream with `leading_space=True`, so each final after the first with text carries its own
leading space), their words in stream time, and the file's length in samples. When a `feed` or the `flush`
raises, including through the cancellation of the call, the call requests the `generate()`
task's cancellation once (a lease failure may have requested it already, and a second request
could interrupt the abort `generate()` is sending), hands the session to the factory's cleanup
and re-raises without waiting. The cleanup removes the session's record when the task ends; the
stream's retirement is core's, through the abort `generate()` sends, and a task end without
evidence of that retirement is a cleanup fault (Factory ownership).

A file decodes one unit per engine step, about `duration / chunk` steps (some 540 at 560 ms for
300 s of audio) plus one round trip per piece, so its latency grows with its length, and its steps share the engine with
realtime streams, whose final latency they can raise. A file's transcript's equality with the
transcript of the same audio streamed in real time, or with an offline transcript, is measured,
not guaranteed.

## Transcript projection

The session builds every report from the labels the engine returns. The stream opens with
`SamplingParams.detokenize=False`, so core builds the token-only detokenizer and carries no text;
each completion report's `token_ids` are labels and control tokens, and the core field
`token_values` (`float32`, one row per token, columns named by the model's
`token_value_names`) gives each label's `confidence` and `frame`, the index within its unit of the
encoder frame whose step emitted it. A control token's row is `(0.0, -1)`. The factory requires
both columns (SESS-FAC-009), so the session needs a core with `token_values`.

A segment's text is the served tokenizer's decoding of its kept text labels; spacing is the
tokenizer's (a space before a `▁`-initial mark stays in the text; words drop it). The leading
space follows the stream's `leading_space` option, `True` by default: a report keeps the U+0020
of its first label's `▁`, except while the stream has returned no closed report with text, so the
stream's first final and its interims begin without it and the finals concatenate into the
stream's transcript (SESS-SEG-012). With `False` every report loses all its leading spaces, and the
finals no longer concatenate. A later segment that begins with a continuation piece, a Han
character or a piece left by C-LEAD has no leading space. With `punctuation_cleanup` the
whitespace rules below apply first: W2's carry gives such a segment one leading space, and W3
removes the leading space before a CJK first word. The session
reads the tokenizer once at startup and classes each label (SESS-TOK-001): special (locale tags,
`<unk>`), `▁`, punctuation (NeMo's model set: every Unicode P character except the apostrophe) or
content, with CJK pieces marked. A tokenizer with byte-fallback pieces is refused, since one label
would not decode alone. Each segment holds at most 1 MiB of text and 1,048,576 labels
(`output_capacity`).

## Segments

**Time base.** The session keeps the stream's sample origin `O`, which is the reports'
`processed_samples`, and places a label at stream frame `floor(O / s) + frame` (`s` = 1,280). The
session alone counts real audio: `O` starts at 0 and advances by each unit's real samples: `n_u · s`
after a regular unpadded unit, `n_u` being the unit's encoder frame count, the `m` real samples of
a padded unit, never its padding, and the final tail's valid samples, so the terminal report's
`processed_samples` is all the real audio. A label kept from a padded unit has
`frame < b = ceil(m / s)`, so after any number of forced EOUs a word time lags its position in the
real audio by less than one frame and never leads it. A label's time is its frame's start,
`frame · s` into the unit, whatever sample its frame's evidence ends at, so `b` does not depend on
the encoder's frame phase. `n_u` follows the model's front end at the server's geometry (the
`registration` design, Frontend geometry): every regular unit, the stream's first included,
commits `C = 8(r + 1)` feature frames, and three causal stride-2 convolutions over the geometry's
`P`-frame prefix and the unit's frames, less the pre-encode drop of 2, give `r + 1` encoder frames
per regular unit; the final tail of `v` valid samples commits `floor(v / 160)` frames and keeps
every encoder frame they yield. `token_values.frame` is the unit-local index of the decoded frame,
so unit `k`'s frame `i` of an unpadded stream is the model's stream frame `k(r + 1) + i`. The
factory reads the front-end constants from the model package.

**Boundaries.** An EOU token (`blank + 3`) in an unpadded unit closes a non-empty segment with
`reason="model"`; an empty segment (no text, or whitespace only) drops the boundary and keeps its
labels. A forced EOU (`feed(..., force_segment=True)`) pads the `m > 0` buffered samples with zeros
to one ordinary unit, keeps that unit's labels with `frame < b`, ignores its EOU token, and closes
the segment with `reason="forced"`; nothing reaches the engine but an ordinary unit, and no model
state is reset. `flush` closes the open segment with `reason="terminal"`. An empty forced or
terminal report has text `""` and still advances `generation`. The frontend sends nothing for an
empty forced report; it maps an empty terminal report as the utterance finals design's 3.6
requires (Realtime still sends its terminal completion). A `feed` that fails raises
its failure and returns no report, so a `model` final that an earlier unit of the same `feed`
closed is not delivered; the lease, and its stream, fail as a whole.

**Reports.** After every unit but the final tail, `feed` returns an open report whenever the open
segment's text is not whitespace only, whether or not it changed, so `processed_samples` advances on
every interim; a closed report follows the unit that closes the segment. An interim's text may
differ from the previous interim's in any character (lowercasing under strip, a later mark under
`PUNCT_RUN_KEEP = last`); a final is never revised. `flush` returns exactly one terminal report,
whose text may be empty.

**Strip.** With `strip_punctuation` (Riva's `enable_automatic_punctuation` false), the session
removes every punctuation label as it arrives, before cleanup and words, and lowercases each
report's text and each word with `str.lower`. A removed `▁`-initial mark leaves a pending
separator, unless a `▁` label already ends the kept text; when the segment's next kept text label
does not begin with `▁`, the session stores a `▁` label before it, with that label's frame and no
confidence, so a word boundary survives, no space doubles and no time moves. A boundary clears the
separator.

**Cleanup (provisional, pending T6).** With `punctuation_cleanup`, no report begins with
punctuation (C-LEAD), and a run, a mark and the marks and `▁` labels directly after it up to the
next content label, keeps one mark (C-RUN, the first unless `PUNCT_RUN_KEEP` says last) and all its
`▁` labels, within the open segment only, so `, ▁ ¿ cómo` reads `, cómo` and a final is never
revised. C-LEAD also removes every `▁` label before the last removed leading mark, so
`? ▁ <es-US> ▁ ¿ P or` reads `Por`; a `▁` after it stays (`, ▁ no` reads ` no` after the first
final). The targets are provisional (Deferred 1).

**Whitespace (utterance finals design revision 12.2, A15).** With `punctuation_cleanup` the
session builds each report's text in a fixed order (SESS-SEG-017): no run of two spaces, no final ending with a space, and no leading space before a CJK
first word. W1 collapses every run of U+0020 to one, before the first final loses its leading
space, so `▁ <en-US> ▁Hello` reads `Hello`. W2 drops a closed report's trailing `▁` labels from its
text; when it drops any on a non-terminal close, it sets a carry, one flag per stream, and every
report of the next segments with text begins with one U+0020 until a segment closes with text:
`▁costs ▁`, a boundary, then `2 0` gives `costs` and ` 20`, and its interims ` 2`, ` 20`. The
first-final rule, `leading_space=False` and W3 win over the carry. W3 removes the leading space
before a Han, Hiragana or Katakana first word. The rules change text only; words, times and
confidence are those of the labels, and an open report keeps its trailing space. With cleanup off
the text keeps the tokenizer's spacing. A mark belongs to the segment open when its label arrives,
and the session writes no mark that no label carries. With cleanup on, a mark that arrives after
its sentence's end of utterance opens the next segment, where C-LEAD removes it, so a final
can lack its closing mark
([manual](../../manual.md#transcript-text-rules)).

## Words

With `word_time_offsets`, closed reports carry words. The session first applies NeMo's frame move
to the segment's labels with special-token labels present (a run of `▁`, marks and special tokens
takes the frame before it, or the stream's last non-`▁` text frame, or 0), then discards special
tokens and groups: a `▁`-initial label starts a word, a mark joins the current or previous word,
and a CJK label is its own word. A word's times are its first and last label's frame times `d`
(80 ms), with no shift or clip; its confidence is the mean of the confidences its labels carry (a
strip separator carries none), clamped to
`[1.17549435e-38, 1.0]`. A stream that requests words also asks the model for label confidences
(`extra_args["label_confidence"]`).

## Endpointing

The model's endpoint detector runs only when a request carries an endpoint policy in its sampling
`extra_args` (`registration`, REG-STATE-020). The session binds
`{"mode": "window", "window_frames": T}` on every stream, with `T` the detector window in frames,
from the stream's `stop_history` or, when it sets none or 0, the server default: 800 ms unless the
served configuration's `endpoint_stop_history_ms` names another value below 5160 ms, or
`"disabled"`. `T = max(1, floor((stop_history + d / 2) / d))`, the nearest whole frame with halves
rounded up: 100 ms gives 1, 800 ms 10 and 4500 ms 56. The model's detector holds at most 64 frames,
so a `stop_history` from 5160 ms refuses the `open` with `unsupported_capability`, and a negative
one with `invalid_config_field`, both with reason `endpointing` and the Riva field
(SESS-OPEN-009). The other five `EndpointingConfig` fields are accepted and ignored whatever
their value; the blank fraction is the model's constant 0.98.
`buffer_realtime_audio` and the file prompt set no policy, so core `/v1/realtime` runs with endpointing disabled, as core's transcription route would in the proposed core-route design.

**Forced EOU (Pete, 2026-12-13).** A Riva `StreamingRecognizeRequest` carries `force_eou`
(`"true"`) in its `runtime_config` (`nvidia-riva/common`), and the public Riva realtime client
sends it with an audio append (`nvidia-riva/python-clients`). It reaches the session as
`force_segment`, and becomes at most one padded ordinary unit (Segments): no EOU token, no header
field, no model state reset. NeMo's public cache-aware streaming pipeline treats an end of
utterance the same way: it ends the utterance's text and keeps the encoder caches and decoder
state.

## Implementation notes

- **Ownership until the task ends.** Cancelling a real `generate()` awaits sending the engine's
  abort in its cancellation handler, so a cancelled task can still be running; the record stays
  owned until the task has ended, which is when the factory decides the session's retirement
  (Retirement).
- **Reading a task's end.** The task's own coroutine catches what `generate()` raises, records
  the exception and its context for the retirement decision, and re-raises it, so the decision does
  not depend on how asyncio passes a cancelled task's error to an awaiter.
- **Close before success.** `flush` accepts a terminal output as success only when it is observed
  after the input generator is exhausted; a terminal output that arrives earlier is an abnormal
  end.
- **Layout.** The session package imports neither vLLM nor the model at import time; the packer
  and `pack_realtime` are pure NumPy, so one implementation serves the factory and core realtime.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
|----------|--------|------------------------|-----------|
| Engine path | `AsyncLLM.generate` with an input generator, which core admits as a persistent-state stream | Direct `engine_core` calls | The generate path goes through the output processor, admits the stream before reading input, and aborts it when its task is cancelled |
| Retirement | Taken only from evidence in how the `generate()` task ended; any other end closes the factory's admission | A utility round trip to core after the task ends, as a barrier; a retirement call added to core | The task's end already orders retirement before every later `open` through the same engine client; a barrier adds a round trip, up to one step, to every `release` for a guarantee only several API server processes need (Future roadmap 1); a new core call is outside the plugin |
| Inputs in flight | Read ahead within one `feed`, bounded by core's credits, with one future per unit resolved in report order | One unit in flight; read ahead across feeds | Core reports each input's completion in order, so the k-th report is the k-th unit's outcome with no matching; one unit in flight adds a round trip per unit to a feed that completes several. Read-ahead across feeds needs a frontend protocol change (Future roadmap 4) |
| Refused input | Fail the lease with `rejected_input` | Reopen a stream and replay the session's audio | Core ends the stream when it refuses an input, so the session's state is gone and nothing can continue it; a replay would re-decode audio the client has already been answered for |
| Failed row | `abnormal_end` for a non-retryable `GenerationError` | `rejected_input`, as for a refused input | A failed row is the model's fault, not a refusal of the client's input, and the persistent-state design reports it as a server error |
| Sequence in the envelope | None: slot 5 reserved, written 0; envelope version 3 | Stamp a sequence per producer; remove the slot | A producer that renders one chunk at a time cannot know the count, and the model counts applied inputs itself; removing the slot would move `admission_ms_mod` and every header reader for 4 bytes of a 71,708-byte row |
| Input identity | A unique `uuid4` multimodal identifier per unit, from every producer | Core's per-render identifier | Identical units are possible once the header holds no sequence; explicit identifiers keep identity independent of the processor-cache setting |
| Queue-limit refusals | `QueueOverflowError` and `MaxQueuedTokensError` at admission → `refused`, `capacity` | Report them as `abnormal_end` | Both mean the engine is busy, which the frontend's `capacity` refusal already reports to clients as a retryable condition |
| Unit timestamp | When the unit became complete | Session admission time | The model derives each unit's deadline from it; a fixed time makes later units look ever more overdue |
| Cancelled calls | Lease becomes broken | Try to resynchronize | A cancelled call may leave a unit in flight with unknown outcome |
| Orphan cleanup faults | Recorded and returned by `drain` | A fault callback given to the factory; logging only | `drain` is already the frontend's shutdown step, and its result reaches the frontend without a new registration path |
| Idle abort | `expired`, whatever its cause | A reason per cause (pause, shutdown, operator abort) | Core does not tell the client why it aborted a stream; each cause means the engine ended a stream that was waiting for audio |
| Text | The session decodes each segment from its own labels (`detokenize=False`) | Core's detokenized delta text | One owner for a label, its text, its frame and its confidence; core's carried decode state does not split at a segment boundary |
| Forced EOU | Pad the remainder to one ordinary unit and keep labels on frames before `b` | Close at the last unit boundary and carry the remainder | A final must cover all audio sent when the client forced it; padding needs no engine or model change |
| Final tail | One explicit final-tail unit, its own input, then close | A flush control token or row | The model finalizes from the final-tail unit; the close is a lifecycle signal that needs no row (PSTATE-END-006) |
| Sampling limit | No `max_tokens` | `max_tokens` equal to the row bound | Core applies no token limit to an input-driven stream; the row bound is the model's declaration |
| Packer ownership | One implementation shared by the factory and `buffer_realtime_audio` | Separate packers | Two packers could segment the same audio differently |
| Caller IDs | Fresh `uuid4` per session | Caller-chosen, reused IDs | Core aborts every stream under an external ID when asked to abort that ID, so a reused ID could name two streams |
| Cadence at `open` | None: `open(*, locale)`, every session at the server's geometry | `open(*, cadence, locale)` refusing a cadence the server does not serve; an optional `cadence` accepted only when it names the server's geometry | The server serves one geometry fixed at startup, so a per-stream cadence chooses nothing; an optional, checked argument keeps a protocol surface no caller needs and keeps frontends coded to pass it |
| Geometry discovery | The factory publishes no cadence | A singleton `served_cadences`; a `default_cadence` for the frontend to read | No frontend decision depends on the geometry: the packer, not the frontend, segments audio. A published value invites frontends to branch on server configuration |
| Geometry source | `lookahead.served_lookahead`, which returns the right context, with the index from the implemented table, called by the factory, the realtime hook, the model's check and the file prompt (REG-LA-009) | Each caller reads the configuration itself | Separate readers can disagree on the field or its fallback, and the equivalence goal needs files and streams at the same lookahead |
| Release coupling | Plugin and frontend release as a pair; the test dependencies pin the counterpart's release tag, and tier 1 runs its installed seam conformance suite | Version negotiation in the protocol; a shim accepting both `open` signatures | Negotiation adds a protocol surface and a matrix of release pairs to test for one argument; a shim keeps the cadence argument alive |

## Open Questions & Future Decisions

### Deferred
1. **Cleanup targets.** C-LEAD, C-RUN and `PUNCT_RUN_KEEP` are provisional until the black-box
   NIM run (T6) settles them (Future roadmap 5).
2. **Counterpart frontend release.** The pin names `vllm-riva-frontend` v0.5.0rc2, whose seam
   conformance suite states the utterance finals protocol (`feed` returns utterance results), so
   tier 1 (SESS-FAC-007) is met only with both distributions installed at the pinned commit. The
   earlier release v0.4.0b4 states the pre-finals protocol and does not meet it.

## References

- Core's persistent-state contract, the notes persistent-state specs: every PSTATE ID in this
  design resolves in notes `docs/intent/persistent-state/persistent-state-specs-input-driven.md`,
  except PSTATE-HIST-006, which resolves in `docs/intent/persistent-state/persistent-state-specs.md`.
- Core's persistent-state stream, at the target core (`pdtgct/vllm` `013bfd77ce`):
  `vllm/v1/engine/async_llm.py` (`generate`, `_admit_state_stream`, credits, its cancellation
  handler), `vllm/v1/engine/output_processor.py` (completion reports and the close), `vllm/v1/engine/core.py` and
  `vllm/v1/core/sched/scheduler.py` (admission refusal, freeing before the terminal output),
  `vllm/v1/engine/exceptions.py` (`StreamAdmissionError`) and `vllm/exceptions.py` (request and
  queue-limit errors).
- Core realtime: `SupportsRealtime.buffer_realtime_audio` in
  `vllm/model_executor/models/interfaces.py`; `vllm/entrypoints/speech_to_text/realtime/`.
- Envelope and geometries: `nemotron_asr/advance.py`, `nemotron_asr/manifests.py`; unit timestamps:
  `nemotron_asr/advance.py` (`admission_ms_mod` in the envelope header), `nemotron_asr/plan.py`;
  endpointing:
  `nemotron_asr/endpointing.py`; front-end constants: `nemotron_asr/manifests.py`
  (`pre_encode_prefix_frames`), `nemotron_asr/advance.py` (`PRE_ENCODE_DROP`).
- NeMo (public, `NVIDIA-NeMo/Speech`): the frame move
  (`pipeline_utils.update_punctuation_and_language_tokens_timestamps`), word grouping
  (`timestamp_utils`), and the punctuation set (`tokenizer_utils`).

## Future roadmap

Each item names what is deferred, the trigger that reopens it and the shape of the change. The
deferred utterance finals are under Open Questions & Future Decisions.

1. **Retirement across engine clients.** Retirement is ordered only within one engine client
   (Factory ownership, Retirement): with several API server processes, a `release` in one does not
   order core's free before another's admission, which is refused with `active_limit` if core
   handles it before the first process's abort. Trigger: a deployment serves the frontend from more
   than one API server process and measures such refusals, or core adds a retirement signal. Shape:
   after the task's end, `release` awaits a utility round trip to core, which returns only after
   core has handled the abort, or core's retirement signal; the lease protocol is unchanged.
2. **Engine stream deadlines.** The target core has no deadline for a stream that is never fed or
   idle between inputs. Trigger: core adds such deadlines. Shape: their aborts reach the session as the
   idle `abort` finish it already reports as `expired`; the design names the deadlines.
3. **A retirement core confirms.** The factory's retirement rests on `generate()` sending the
   stream's abort, which it cannot observe (Factory ownership, Retirement). Trigger: core offers a
   retirement signal, an abort the client can address to a stream after `generate()` returns, or
   a deadline for held streams; or a stage 2 run finds a stream held after its session ended (the
   KV cache usage gauge above 0 once every session has ended). Shape: `release` and the cleanup task
   await that signal, or the factory aborts by the addressable name on every end without a
   finished output; the lease protocol is unchanged.
4. **Read-ahead across feeds.** A `feed` returns only after its own units' outcomes, so a frontend
   that feeds small pieces sends at most one piece's units ahead. Trigger: a stage 2 measurement
   shows time to first transcript, when a session falls behind, dominated by `feed` round trips.
   Shape: a frontend protocol release in which `feed` returns once its units are queued and the
   lease delivers snapshots as they resolve.
5. **Cleanup and two-pass end of utterance.** Cleanup is a per-stream option, off by default and
   provisional; `early_stop_*` are accepted and ignored. Trigger: the black-box NIM run (T6) of
   the utterance finals design, and the NIM shown to act on `stop_history_eou` for this model.
   Shape: cleanup rules and `PUNCT_RUN_KEEP` set to the measured behaviour; the two-pass fields
   mapped into the endpoint policy.
6. **File transcription on core's route.** Files are served through `transcribe_file`, one
   input-driven stream per file, because core's transcription route cannot split a file at exact
   sample positions or mark its final tail. Trigger: core's route gains an exact-sample split
   that sends a file's units and final tail as one input-driven stream. Shape: the model stops
   refusing core's route, frontends send files there, and `transcribe_file` is retired.
7. **A window above 64 frames.** The model's detector holds 64 frames, so a `stop_history` from
   5160 ms is refused. Trigger: a client needs a longer window, or the NIM is shown to serve one.
   Shape: the model's second 64-bit mask word; the session's limit rises with it.
