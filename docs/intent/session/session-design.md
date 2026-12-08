---
parent: high-level-design
prefix: SESS
---

# Session

## Context and Design Philosophy

A session is one live audio stream on one RFC 1 state slot. This component gives protocol
frontends a session API (open, feed, flush, abort, release) over the target core's persistent-state
stream: `AsyncLLM.generate` given an input generator, which core admits before it reads any input. It owns the packer that turns 16 kHz audio into the model's input units, and the projection
from the engine's outputs to transcript text. The same packer serves core's native `/v1/realtime`
through the model's `buffer_realtime_audio` hook, so every streaming path segments audio
identically. Every session, every core realtime stream and every whole file runs at the server's
one geometry, fixed at startup; neither a frontend nor a session chooses it.

Guiding principles:
- **No unowned engine work.** Every task that talks to the engine belongs to the factory's session
  table from before it starts until it has ended (Retirement decides whether its slot has
  retired), or until the factory is torn down.
- **A transcript is final only after a normal close.** Any other end of a stream fails the session;
  a truncated transcript is never returned as final.
- **One input in flight per session.** Concurrency comes from many sessions, not from pipelining
  one, which makes each output belong to the one unit in flight.

## Discovery and construction

Frontends find the factory through the entry-point group `vllm_riva_frontend.session_factories`,
name `nemotron_asr_streaming`, value
`vllm_nemotron_asr_streaming.session:create_session_factory`. Neither package imports the other;
the protocol is structural.

`create_session_factory(engine_client, model_config)`:
- returns `None` when the served architecture is not `Nemotron3_5AsrStreamingForRNNT`;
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

## Protocol

```python
class SessionFactory(Protocol):
    locales: frozenset[str]
    default_locale: str | None

    async def open(self, *, locale: str) -> SessionLease: ...
    async def drain(self, deadline: float) -> list[BaseException]: ...
    def teardown_all(self) -> set[asyncio.Task]: ...


class SessionLease(Protocol):
    async def feed(
        self, samples: np.ndarray, *, on_accepted: PieceAccepted
    ) -> list[str]: ...
    async def update_locale(self, locale: str) -> None: ...
    async def flush(self) -> str: ...
    async def finish(self) -> None: ...
    async def abort(self) -> None: ...
    async def release(self) -> None: ...
    def teardown(self) -> None: ...
```

The bound method `open` takes one keyword-only argument, `locale`, with no default. Python binds
the arguments before the method's body runs, so a call that passes any other argument, such as
`cadence`, or omits `locale` raises `TypeError` before every check the body makes, the
closed-factory check included: it calls no engine method, inserts no session record and starts no
task. The behaviour of `open` below, and its closed-factory rule, apply to calls whose arguments
bind.

`samples` is a one-dimensional `float32` array of 16 kHz mono audio; other shapes or dtypes and
non-finite values raise `ValueError` and leave the lease unchanged, as does an exception from `on_accepted`, which `feed` propagates; an empty array is accepted (`on_accepted(0)`) and sends nothing. A valid
`feed` calls `on_accepted` exactly once with the samples' count and, once it returns, appends them all and sends every unit
they complete in order, and returns only after the last of those units' outcomes; it returns the
cumulative transcript strings, one per unit whose text changed. `flush` returns the final
cumulative transcript.

**Time bounds.** Calls take no deadline argument; the caller bounds them by cancellation (for
example `asyncio.timeout`). Cancelling `feed` or `flush` while a unit may be in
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
- **Sampling.** `n=1`, `temperature=0`, `max_tokens = realtime_max_tokens` (the largest per-unit
  emission bound over all geometries: frames per chunk × symbols per frame + 2 for the EOU and park
  tokens, 142 for the implemented geometries), delta output, special tokens skipped, and no stop
  strings or stop token IDs. Core refuses a stream whose parameters set, among others, `n > 1`,
  another output kind, stop strings, penalties, `bad_words` or `prompt_logprobs`. The park token is
  the configuration's EOS token. Core parks a stream only on EOS with no stop reason (the model
  declares only `eos` resumable); an emitted non-EOS token in `stop_token_ids` sets a stop reason and ends the
  stream, so the session sets none. The stream ends on any turn end other than a park, so a smaller
  token bound would end the session.
- **Inputs.** The input generator yields one `StreamingInput` (prompt only, no per-input sampling
  parameters) per packed unit, and only after the previous unit's outcome has arrived. Core may
  read the generator ahead of its outputs (up to its `max_pending_stream_inputs` credits); the
  session's generator holds each read until it has a unit, so at most one unit is in flight.
  Exhausting the generator is the close. The generator runs in core's input task, which core may
  resume with `CancelledError` after the session has ended, so on that path it touches no factory
  state.
- **Task shape.** The task iterates `generate()` under `contextlib.aclosing` and handles each
  output without awaiting, so every cancellation of the task lands inside `generate()` and the task
  ends only after the generator's cancellation handler has run.
- **Outcome of a unit.** Core marks the end of each input's turn: an output with `finished=False`
  whose completion has a finish reason. A unit's outcome is that turn end: finish reason `stop`
  (the park, whose token carries no text) parks the unit; any other finish reason fails the lease
  with `abnormal_end`. A later input that core refuses ends the stream,
  either by raising a request error from `generate()` (`VLLMValidationError`, `GenerationError`
  or its subclass `RetryableRequestError`, all from `vllm.exceptions`) or by a terminal output
  (`finished=True`) with finish reason `error`, `abort` or `length`. Nothing is resent.

## Lease calls

| Call | Behaviour |
| --- | --- |
| `open(locale)` | Check, in order: the closed factory (`failed`, `cancelled`), the factory's own closed admission (`refused`, `retirement_failed`; Unestablished retirement), then the locale: refuse one not in `locales` (`refused`, `locale`). None of these checks calls the engine, inserts a record or starts a task. Mint the caller ID, insert the session record, start the `generate()` task. Admission is signalled by the input generator's first read, which core makes only after it has admitted the stream. Return the lease on that signal. If the task has ended by the time `open` resumes after that signal (core admitted the stream and then ended it), `open` raises the lease's failure (Engine aborts while idle) and removes the record. If the task ends before the signal: `StreamAdmissionError` → `refused` with its `reason`; `QueueOverflowError` or `MaxQueuedTokensError` (core's request-queue limits, which `generate()` checks before admission) → `refused` with `capacity`; `EngineDeadError` → `failed` (`engine_dead`); another exception (among them `EngineFaultedError`, which core raises at admission while it awaits fault-tolerance recovery) or a normal end → `failed` (`abnormal_end`); in each of these cases `open` removes the record. |
| cancellation of `open` | Cancel the `generate()` task and hand the session to the factory's cleanup (below), which owns it until the task has ended. The record is removed at once only if the task never started. Once `open` has returned the lease, the caller owns cleanup. |
| stream end while a unit is outstanding | If the `generate()` task ends while `feed` or `flush` awaits a unit's outcome, the lease fails with `engine_dead` for `EngineDeadError`; with `rejected_input` for a request error (`VLLMValidationError`, `GenerationError` or `RetryableRequestError`), which is how core reports an input it refused; otherwise with `abnormal_end` (a terminal output with finish reason `error`, `abort` or `length`, another exception, or any end without the unit's turn end). |
| `feed(samples, on_accepted)` | Call `on_accepted(len(samples))`; if it returns, append to the packer. For each complete unit: send it, await its outcome, project it. Return the cumulative transcript after each unit whose text changed; with no complete unit, return `[]` at once. |
| `update_locale(locale)` | Refuse a locale not in `locales` (`refused`, `locale`), leaving the lease open with its current locale; otherwise every unit packed after the call, including one built from samples already buffered and the final tail, uses the new locale. |
| `flush()` | Pack and send the final-tail unit, await its outcome, end the input generator, and await the stream's end. Success only for a normal close: `finished=True`, finish reason `stop`, observed after our close; returns the final cumulative transcript. Any other end fails the lease: a refused final tail (`rejected_input`, as above); an `error`, `abort` or `length` finish, or any other end (`abnormal_end`); a dead engine (`engine_dead`); cancellation (`cancelled`). |
| `finish()` | Await the `generate()` task's single end. |
| `abort()` | Request the task's cancellation (Ending the stream), move the lease to `aborted`, and await the task, bounded by the caller. The lease is `aborted` before the wait, so a caller whose bound cancels `abort` can still call `release`, which keeps the session owned until the task ends. |
| `release()` | Await the end of the `generate()` task (Retirement), bounded by the caller, then remove the record and move the lease to `released`. If the task ended with `EngineDeadError` that has not been raised to a caller or recorded as a cleanup fault, `release` raises it as `SessionFailed` with `engine_dead`, a fault the frontend escalates; otherwise `release` returns. A cancellation before the task has ended hands the session to the factory's cleanup. |
| `teardown()` | Cancel the `generate()` task, even if its cancellation was already requested; no awaits and no direct engine calls. |

**Ending the stream.** A session ends its stream by cancelling the `generate()` task, whose
cancellation handler sends core the stream's abort and then re-raises. The session requests that
cancellation at most once: when `abort` is called, when a cancelled `open` gives the session up,
or when the lease fails while the task is still running (a cancelled `feed` or `flush`, a
transcript or input limit, a turn end other than a park), keeping the failure's reason. A later
`abort` on a lease whose cancellation was already requested only awaits the task. Only
`teardown()` and `teardown_all()` cancel again, and a cancellation delivered while the handler
runs can interrupt the abort it sends (Retirement). Every wait on the task (`abort`, `finish`,
`release`, a cleanup task) is cancellation-safe: cancelling the waiter does not cancel the task.

**Engine aborts while idle.** Core ends a held stream with an `abort` finish when the engine is
paused in abort mode (`pause_generation`'s default mode), when core shuts down (its default
shutdown aborts every held stream), or when an operator aborts the request. Core has no deadline of its own for
a stream that is never fed or parked idle: such a stream stays admitted, and counts against core's
active limit, until its owner flushes or aborts it, so the frontend's own idle bounds are what end
it. When the `generate()` task ends with an `abort` finish while the lease is `open`, the session
has no unit outstanding, no `flush` is in progress, and the session has not requested the task's
cancellation, the lease fails with `expired` (the engine ended an idle stream), and the next call
raises it. An idle end by
`EngineDeadError` fails it with `engine_dead`, and any other idle end with `abnormal_end`.

## Factory ownership

- **Session table.** One record per session, keyed by caller ID, inserted before `generate()`
  starts. Its admission state is `pending` until the outcome is known, then `accepted` (the input
  generator's first read) or `refused` (the task ended with `StreamAdmissionError`,
  `QueueOverflowError` or `MaxQueuedTokensError` before that read). A task that is cancelled, or
  ends with another exception, before either signal leaves the state `pending`: core may already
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
    (`StreamAdmissionError`, `QueueOverflowError`, `MaxQueuedTokensError`) or with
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
  raised, `EngineGenerateError` before the first read (raised when admission's abort failed), a
  `CancelledError` whose context is another exception (a cancellation interrupted an abort), and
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
  `locale`, `retirement_failed` (the factory closed its admission, Unestablished retirement), or
  another reason `StreamAdmissionError` carries;
- `session_error = "failed"`, with `reason` one of `rejected_input`, `abnormal_end`, `expired`,
  `engine_dead`, `cancelled`, `output_capacity`, `input_capacity`, `state`.

Core's `StreamAdmissionError` names `engine_paused` (the engine is paused or asleep) and
`active_limit` (core's active streams have reached `--max-num-active-seqs`). The factory passes
its `reason` through unchanged, so a reason a later core adds reaches the frontend, which projects
an unknown reason as an internal error. The plugin defines `SessionRefused` and `SessionFailed`
carrying the two attributes. Other exceptions (`ValueError` for bad audio, `RuntimeError` for
concurrent calls, `TypeError` for an `open` call with an argument other than `locale`) carry
neither and indicate a caller bug.

## Packer

The packer turns a stream of samples into units of the model's envelope. One packer belongs to one
session (or one core realtime stream) and is fixed to the server's geometry. The packer itself
takes the geometry as a parameter, so it is defined and tested for all five implemented
geometries.

**Envelope.** Each unit is a prompt of exactly one token, the stream chunk-carrier token
(`blank + 2`), plus one audio row of width 17,927: a 7-value header
`[version=2, valid_samples, geometry_id, final_tail, prompt_index, chunk_sequence,
admission_ms_mod]` followed by samples, zero-padded. Every header value is an integer below 2^24 so
it is exact in float32.

**Segmentation.** For geometry `g` with right context `r`, a regular unit carries exactly
`s_g = 1280 × (r + 1)` samples (1,280 at 80 ms, 8,960 at 560 ms, 17,920 at 1120 ms).
`chunk_sequence` counts units from 0. The final tail is the one unit with `final_tail = 1`; it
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

**Limits.** A unit whose `chunk_sequence` would reach 2^24 is not emitted: the packer raises its
capacity error rather than wrap (about 15.5 days at 80 ms). The session maps it to
`SessionFailed(reason="input_capacity")`; on core `/v1/realtime` the error ends the stream.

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
  every session the factory opens, every core realtime stream and every whole-file request on
  core's transcription route runs at the same lookahead for as long as the server process lives.
  No lease call, request field or frontend call selects or changes it; `update_locale` changes
  only the locale. A frontend that ingests a file through sessions, and a client that uploads the
  same file to core's transcription route, therefore get the same lookahead, which the HLD's
  equivalence goal requires.
- **No discovery.** The factory publishes no cadence, and a frontend neither passes one nor reads
  one. The frontend sends samples in pieces of any size; the packer alone segments them.

**Geometry check in the model.** The model state fails, at planning, the row of any unit whose
`geometry_id` is not the server's geometry index, whether it is a stream's first unit or a later
one. It fails the row through the row-failure path (the `transaction-graph` design, Option and
configuration) before the step's CHUNK bucket forms: the row stays at its scheduled position as
a non-CHUNK row that the transaction rejects, and its request fails in `postprocess_state`. A
failed row ends the request with finish reason `error`, which a session reports as
`abnormal_end`. Neither plugin path can send such a unit, because both pack at the server's
geometry; the check protects direct clients of the engine. This plan-time row failure is the
HLD constraint's rule for a row at another geometry; it is not a stream-admission refusal, which
`open` reports as `SessionRefused` with the reason core's `StreamAdmissionError` carries. The transaction's
device geometry status remains a cross-check behind it.

**Row status in the model.** No row status is recoverable. When a scheduled stream row's
collected status resolves to any nonzero value, with transaction graphs on or off, the model
state's `postprocess_state` fails that request alone, recording it for the model state's
`take_failed_requests` (the `registration` design, Row failure), and the step and its other rows
continue. The request ends with finish reason `error`, which the session maps to `abnormal_end`
(SESS-ENG-009 for a unit outstanding, SESS-EXP-001 for an idle lease).
An input that core refuses is a different path: core ends the stream, and the session reports
`rejected_input` (Lease calls).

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

The counterpart release is `vllm-riva-frontend` v0.4.0b4, whose suite states the above; the pin
and the README's compatibility line name it. The suite of v0.4.0b3 holds and fails a retirement
wait apart from the generation task, which the target core offers no way to arrange, so v0.4.0b3 is
not a counterpart release.

## Core `/v1/realtime`

The model's `buffer_realtime_audio(audio_stream, input_stream, model_config)` hook runs the packer at
the server's geometry, with the locale `auto` when the locale table has it, else its only
locale; a multi-locale table without `auto` makes the hook raise `ValueError` naming the locales.
It yields one prompt per unit and the final tail when `audio_stream` ends. Core puts every output's
token IDs on `input_stream`; the model needs no generated-token context, so the hook drains that
queue without using it, keeping it from growing for the life of the connection. Core admits this
route's stream as a persistent-state stream, as it does a session's, and an input it refuses ends
the stream; that is core's contract for this route.

## Transcript projection

The session reads the engine's delta outputs:
- **Text.** Core detokenizes with special tokens skipped; the session appends each output's delta
  text to the current transcript, so word-piece spacing is handled by core's detokenizer.
- **End of unit.** A unit ends at its turn end (Engine binding, Outcome of a unit); the park token
  carries no text.

The cumulative transcript is held in a bounded transcript (default retained limit 1 MiB of UTF-8
per session); exceeding it fails the lease with `output_capacity`.

## Endpointing

The model's endpoint detector runs only when a request carries an endpoint policy, which the model
reads from the request's sampling `extra_args` (`registration`, REG-STATE-020). Neither the session
nor `buffer_realtime_audio` nor the file prompt sets one, so every stream and file they serve runs
with endpointing disabled and no EOU token is emitted; only a direct engine client sets a policy. Binding a policy is
deferred until per-utterance finals are designed with the frontend, since a policy without a way to
report segments to the frontend changes nothing it can use. Segment boundaries from EOU tokens are
part of that later design.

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
| Inputs in flight | One per session | Pipelining several | Each output belongs to the one unit in flight, so outcomes need no matching; throughput comes from concurrent sessions |
| Refused input | Fail the lease with `rejected_input` | Reopen a stream and replay the session's audio | Core ends the stream when it refuses an input, so the session's state is gone and nothing can continue it; a replay would re-decode audio the client has already been answered for |
| Queue-limit refusals | `QueueOverflowError` and `MaxQueuedTokensError` at admission → `refused`, `capacity` | Report them as `abnormal_end` | Both mean the engine is busy, which the frontend's `capacity` refusal already reports to clients as a retryable condition |
| Unit timestamp | When the unit became complete | Session admission time | The model derives each unit's deadline from it; a fixed time makes later units look ever more overdue |
| Cancelled calls | Lease becomes broken | Try to resynchronize | A cancelled call may leave a unit in flight with unknown outcome |
| Orphan cleanup faults | Recorded and returned by `drain` | A fault callback given to the factory; logging only | `drain` is already the frontend's shutdown step, and its result reaches the frontend without a new registration path |
| Idle abort | `expired`, whatever its cause | A reason per cause (pause, shutdown, operator abort) | Core does not tell the client why it aborted a stream; each cause means the engine ended a stream that was waiting for audio |
| Text | Core's detokenized delta text | Detokenizing label IDs in the session | Core already detokenizes incrementally and handles word-piece spacing |
| Final tail | One explicit final-tail unit, then close | A flush control token | The model finalizes from the final-tail unit and the close |
| Packer ownership | One implementation shared by the factory and `buffer_realtime_audio` | Separate packers | Two packers could segment the same audio differently |
| Caller IDs | Fresh `uuid4` per session | Caller-chosen, reused IDs | Core aborts every stream under an external ID when asked to abort that ID, so a reused ID could name two streams |
| Cadence at `open` | None: `open(*, locale)`, every session at the server's geometry | `open(*, cadence, locale)` refusing a cadence the server does not serve; an optional `cadence` accepted only when it names the server's geometry | The server serves one geometry fixed at startup, so a per-stream cadence chooses nothing; an optional, checked argument keeps a protocol surface no caller needs and keeps frontends coded to pass it |
| Geometry discovery | The factory publishes no cadence | A singleton `served_cadences`; a `default_cadence` for the frontend to read | No frontend decision depends on the geometry: the packer, not the frontend, segments audio. A published value invites frontends to branch on server configuration |
| Geometry source | `lookahead.served_lookahead`, which returns the right context, with the index from the implemented table, called by the factory, the realtime hook, the model's check and the file prompt (REG-LA-009) | Each caller reads the configuration itself | Separate readers can disagree on the field or its fallback, and the equivalence goal needs files and streams at the same lookahead |
| Release coupling | Plugin and frontend release as a pair; the test dependencies pin the counterpart's release tag, and tier 1 runs its installed seam conformance suite | Version negotiation in the protocol; a shim accepting both `open` signatures | Negotiation adds a protocol surface and a matrix of release pairs to test for one argument; a shim keeps the cadence argument alive |

## Open Questions & Future Decisions

### Deferred
1. **Utterance finals.** The session sets no endpoint policy and defines no way for the lease to
   report segment completions. Both are settled together with the frontend,
   since either alone gives the frontend nothing it can use for per-utterance finals.

## References

- Core's persistent-state stream, at the target core (`pdtgct/vllm` `9503e3b878`):
  `vllm/v1/engine/async_llm.py` (`generate`, `_admit_state_stream`, its cancellation handler),
  `vllm/v1/engine/output_processor.py` (the turn end), `vllm/v1/engine/core.py` and
  `vllm/v1/core/sched/scheduler.py` (admission refusal, freeing before the terminal output),
  `vllm/v1/engine/exceptions.py` (`StreamAdmissionError`) and `vllm/exceptions.py` (request and
  queue-limit errors).
- Core realtime: `SupportsRealtime.buffer_realtime_audio` in
  `vllm/model_executor/models/interfaces.py`; `vllm/entrypoints/speech_to_text/realtime/`.
- Envelope and geometries: `nemotron_asr/advance.py`, `nemotron_asr/manifests.py`; unit timestamps:
  `nemotron_asr/accepted_audio.py`, `nemotron_asr/plan.py`; transcript bound:
  `nemotron_asr/transcript.py`; endpointing: `nemotron_asr/endpointing.py`.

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
   parked idle. Trigger: core adds such deadlines. Shape: their aborts reach the session as the
   idle `abort` finish it already reports as `expired`; the design names the deadlines.
3. **A retirement core confirms.** The factory's retirement rests on `generate()` sending the
   stream's abort, which it cannot observe (Factory ownership, Retirement). Trigger: core offers a
   retirement signal, an abort the client can address to a stream after `generate()` returns, or
   a deadline for held streams; or a stage 2 run finds a stream held after its session ended (the
   KV cache usage gauge above 0 once every session has ended). Shape: `release` and the cleanup task
   await that signal, or the factory aborts by the addressable name on every end without a
   finished output; the lease protocol is unchanged.
