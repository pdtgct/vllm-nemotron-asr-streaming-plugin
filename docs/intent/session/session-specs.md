# Session specs

Design: [session-design.md](session-design.md). Prefix `SESS`.

A session is one live audio stream served through the plugin's `SessionFactory` on one
persistent-state stream of the target core (`pdtgct/vllm` at `9503e3b878`); a lease is the handle
`open` returns for it. Tests of the factory groups drive it through the repository's engine
double, which models that core's persistent-state stream as the session design states it; tier 2
checks the factory against the real core.

## Discovery and construction

- [x] **SESS-FAC-001**: The distribution shall expose an entry point in the group `vllm_riva_frontend.session_factories`, named `nemotron_asr_streaming`, with the value `vllm_nemotron_asr_streaming.session:create_session_factory`.
- [x] **SESS-FAC-002**: When the served architecture is not `Nemotron3_5AsrStreamingForRNNT`, `create_session_factory(engine_client, model_config)` shall return `None`.
- [ ] **SESS-FAC-003**: If the engine client given to `create_session_factory` for `Nemotron3_5AsrStreamingForRNNT` has no callable `generate`, or its `persistent_state` attribute is not `True`, then `create_session_factory` shall raise an error naming the missing item; otherwise it shall return a session factory and start no task.
- [ ] **SESS-FAC-004**: The session factory's `locales` shall be exactly the keys of the served locale table, and its `default_locale` shall be `auto` when the table has it, else the table's only locale, else `None`.
- [ ] **SESS-FAC-005**: The plugin shall not import the frontend package, and the session factory and lease shall satisfy the protocol in the session design (§Protocol) structurally.
- [ ] **SESS-FAC-006**: The bound method `open` of the session factory that `create_session_factory` returns shall be a coroutine function whose signature, excluding `self`, has exactly one parameter, the keyword-only `locale` with no default; and the factory shall expose no cadence attribute: neither `served_cadences` nor `default_cadence`.
- [ ] **SESS-FAC-007**: Tier 1 CPU conformance shall execute the seam conformance suite `vllm_riva_frontend_dev.seam_conformance` from the `vllm-riva-frontend-dev` distribution installed, together with `vllm-riva-frontend`, from direct references at the one release tag that this repository's test dependencies pin, through a test module of this repository that imports the suite's tests and defines the fixture `seam` as an adapter, built from `vllm_riva_frontend_dev`'s adapter types, over the non-`None` factory that `create_session_factory` returns for `Nemotron3_5AsrStreamingForRNNT` on the repository's engine double, with the suite registered for pytest assertion rewriting before it is imported; every CPU test of that suite shall pass. The tier 1 record shall name the pinned tag and the command that ran the suite, and a run in which either distribution is missing, `seam` is not defined, or the suite's tests are skipped shall not meet tier 1. The suite's tests that need a real engine client on the stage 2 build are outside tier 1.

## Audio input to `feed`

- [x] **SESS-IN-001**: If the samples given to `feed` are not a one-dimensional `float32` array, or contain a non-finite value, then `feed` shall raise `ValueError` and leave the lease's state and buffered audio unchanged.
- [x] **SESS-IN-002**: When `feed` is given an empty array on an open lease, it shall call `on_accepted(0)`, send nothing to the engine and return `[]`.
- [x] **SESS-IN-003**: When `feed` is given valid samples on an open lease, it shall call `on_accepted(len(samples))` exactly once and, only if that call returns, append all of them to the session's packer and send every unit they complete, in order, before returning; if `on_accepted` raises, `feed` shall propagate that exception and leave the lease unchanged.
- [x] **SESS-IN-004**: When `feed` returns, it shall have received the outcome of every unit it sent, and shall return, in order, the session's cumulative transcript after each of those units whose outcome changed the transcript text (`[]` when it completed no unit, without awaiting the engine).

## Lease states and call discipline

- [x] **SESS-LEASE-001**: The lease shall allow, in state `open`: `feed`, `update_locale`, `flush`, `abort`, `teardown`; in `flushed`: `finish`, `release`, `teardown`; in `failed`: `abort`, `finish`, `release`, `teardown`; in `aborted`: `finish`, `release`, `teardown`; in `released`: `teardown`.
- [ ] **SESS-LEASE-002**: If a lease call is not allowed in the lease's current state, then it shall raise `SessionFailed` with, in state `failed`, the reason of the failure that put the lease there, and in any other state `reason="state"`; except that `finish` and `release` in `released` shall return without effect.
- [x] **SESS-LEASE-003**: If a lease call other than `teardown` is made while another call on the same lease is still running, then the second call shall raise `RuntimeError` without changing the lease's state; `teardown` shall be accepted at any time.
- [x] **SESS-LEASE-004**: If `feed` or `flush` is cancelled, then the lease shall enter `failed` with reason `cancelled`.
- [x] **SESS-LEASE-005**: When any session failure occurs on an open lease (a failed unit, an end of the stream while a unit is outstanding, an abnormal end, an idle abort, a dead engine, a transcript or input limit), the lease shall enter `failed` with that failure's reason, and the call that observed it, or the next call other than `abort`, `finish`, `release` and `teardown` if none was running, shall raise the corresponding `SessionFailed`.
- [x] **SESS-LEASE-006**: A lease call shall apply its checks in this order: serialization (SESS-LEASE-003), closed factory (SESS-OWN-006), state (SESS-LEASE-002).
- [ ] **SESS-LEASE-007**: The cleanup calls `abort`, `finish`, `release` and `teardown` shall not raise a failure already raised to a caller of the lease.
- [ ] **SESS-LEASE-008**: When a lease enters `failed` while its `generate()` task is still running and the session has not yet requested the task's cancellation, the session shall request it once, keeping the failure's reason.
- [ ] **SESS-LEASE-009**: The session shall request a `generate()` task's cancellation at most once (from `abort`, a cancelled `open` or SESS-LEASE-008); only `teardown` (SESS-TEAR-001) and `teardown_all` (SESS-OWN-005) shall cancel the task again.
- [ ] **SESS-LEASE-010**: Cancelling `abort`, `finish`, `release` or a factory cleanup task while it awaits the `generate()` task shall not cancel the `generate()` task.

## Opening a session

- [ ] **SESS-OPEN-001**: If `open` is called with arguments that bind to its signature (SESS-FAC-006) on a factory that is not closed and has not closed its admission (SESS-OWN-012), with a locale not in `locales`, then it shall raise `SessionRefused(reason="locale")` before any engine call; `open` shall check the closed factory (SESS-OWN-006) first, then the closed admission (SESS-OWN-012), then the locale, and none of these checks shall call the engine, insert a session record or start a task.
- [ ] **SESS-OPEN-002**: When `open` is called with arguments that bind to its signature (SESS-FAC-006) on a factory that is not closed and has not closed its admission (SESS-OWN-012), with a locale in `locales`, it shall mint a fresh `uuid4` caller ID, insert the session record in the factory's session table, and only then start the task running `generate(input_generator, sampling_params, caller_id)`, whose units the session packs at the server's geometry (SESS-GEOM-001).
- [ ] **SESS-OPEN-008**: If `open` is called with any argument other than the keyword `locale`, including `cadence`, or without `locale`, then, whether or not the factory is closed, it shall raise `TypeError` from argument binding, before any check in its body, without calling the engine, inserting a session record or starting a task.
- [ ] **SESS-OPEN-003**: When the input generator of a session's `generate()` task is first read, `open` shall return the lease in state `open`, unless the task has ended by the time `open` resumes, in which case `open` shall remove the session record and raise the `SessionFailed` of SESS-EXP-001 for that end.
- [ ] **SESS-OPEN-004**: If the `generate()` task raises, before its input generator is first read, `StreamAdmissionError`, then `open` shall raise `SessionRefused` with that error's `reason` unchanged; and if it raises `QueueOverflowError` or `MaxQueuedTokensError` before that read, then `open` shall raise `SessionRefused(reason="capacity")`.
- [ ] **SESS-OPEN-005**: If the `generate()` task raises `EngineDeadError` before its input generator is first read, then `open` shall remove the session record and raise `SessionFailed(reason="engine_dead")`; if it raises any exception other than `EngineDeadError` and those of SESS-OPEN-004, or ends normally, before that read, then `open` shall remove the session record and raise `SessionFailed(reason="abnormal_end")`.
- [x] **SESS-OPEN-006**: If `open` is cancelled before it returns, then it shall cancel the session's `generate()` task; if the task never started, it shall remove the session record and start no cleanup task, and otherwise it shall hand the session to exactly one factory cleanup task (SESS-OWN-003).

## Server geometry

The server's geometry is the one lookahead `registration` resolves at startup: the checkpoint's
default lookahead unless `num_lookahead_tokens` in `--hf-overrides` selects another.

- [ ] **SESS-GEOM-001**: For a served configuration `config`, every unit a session packs and every unit `buffer_realtime_audio` packs shall carry the right context `r = served_lookahead(config)` and `geometry_id = geometry_index(r)`, every whole-file prompt's `file_header` shall carry that same geometry index, and the model's geometry check (SESS-MODEL-001, SESS-MODEL-002) shall compare against it; the call sites that obtain `r` are those of REG-LA-009.
- [ ] **SESS-GEOM-002**: For the life of a server process, every session the factory opens, every core `/v1/realtime` stream and every whole-file request on core's transcription route shall run at the server's geometry; no lease call (including `update_locale`), request field or frontend call shall select or change it.

## Engine binding

- [ ] **SESS-ENG-001**: The session's sampling parameters shall be `n=1`, `temperature=0`, `max_tokens=realtime_max_tokens` (142 for the implemented geometries), delta output kind, and `skip_special_tokens=True`, with no stop strings and no stop token IDs.
- [ ] **SESS-ENG-002**: The session's input generator shall yield one `StreamingInput` per packed unit, carrying the unit's prompt and no sampling parameters, and shall not yield a unit until the previous unit's outcome (SESS-ENG-003) has arrived, however early the engine reads the generator.
- [ ] **SESS-ENG-003**: The session shall take a unit's outcome to be the first engine output after the unit was yielded that is not finished (`finished=False`) and whose completion has a finish reason (the end of the unit's turn); a finish reason of `stop` shall park the unit, and any other finish reason shall fail the lease with `abnormal_end`.
- [ ] **SESS-ENG-008**: The session shall never resend a unit; ending the input generator shall be the session's only way to close the stream.
- [ ] **SESS-ENG-009**: If the `generate()` task ends while `feed` or `flush` awaits a unit's outcome, then the lease shall fail with `engine_dead` for `EngineDeadError`; with `rejected_input` for `VLLMValidationError` or `GenerationError` (including `RetryableRequestError`); and otherwise with `abnormal_end` (a finished output with finish reason `error`, `abort` or `length`, any other exception, or any end without the unit's turn end).
- [ ] **SESS-ENG-010**: The session's `generate()` task shall iterate the async generator that `generate()` returns under `contextlib.aclosing` and shall handle each output without awaiting, so that the task does not end before that generator has finished or been closed.

## Locale

- [x] **SESS-LOC-001**: If `update_locale` is given a locale not in `locales`, then it shall raise `SessionRefused(reason="locale")` and leave the lease open with its current locale.
- [x] **SESS-LOC-002**: When `update_locale` succeeds, every unit packed after the call, including units built from samples already buffered and the final tail, shall carry the new locale's row as `prompt_index`.
- [x] **SESS-LOC-003**: `update_locale` shall return `None`.

## Flush, finish, abort, release, teardown

- [x] **SESS-FLUSH-001**: When `flush` is called on an open lease, it shall pack and send the final-tail unit, await its outcome, end the input generator, and await the end of the stream.
- [x] **SESS-FLUSH-002**: When the stream ends with `finished=True` and finish reason `stop` after the session ended its input generator, `flush` shall move the lease to `flushed` and return the final cumulative transcript.
- [ ] **SESS-FLUSH-003**: If the stream ends any other way during `flush`, then the lease shall fail: a refused final tail with `rejected_input` (SESS-ENG-009); an `error`, `abort` or `length` finish, or any other end, with `abnormal_end`; a dead engine with `engine_dead`.
- [x] **SESS-FIN-001**: When `finish` is called, it shall await the end of the session's `generate()` task and return `None`, retrieving and not re-raising any exception the task ended with.
- [ ] **SESS-ABORT-001**: When `abort` is called, it shall request the session's `generate()` task's cancellation unless that was already requested (SESS-LEASE-009), move the lease to `aborted`, and await the task's end, returning `None` without re-raising any exception the task ended with (an unreported `EngineDeadError` is raised later by `release`, SESS-REL-002).
- [ ] **SESS-ABORT-002**: If `abort` is cancelled before the `generate()` task ends, the lease shall still be in `aborted`, so that `release` is allowed; the task's cancellation stands, the session stays owned by the factory until the task has ended, `release` awaits that end (SESS-REL-001, SESS-REL-003), and `finish` in `aborted` awaits it (SESS-FIN-001).
- [ ] **SESS-REL-001**: When `release` is called, it shall await the end of the session's `generate()` task, then remove the session record and move the lease to `released`; when the task has already ended, it shall do so without suspending.
- [ ] **SESS-REL-002**: If the session's `generate()` task ended with `EngineDeadError` that was neither raised to a caller nor recorded as a cleanup fault, then `release` shall remove the session record, move the lease to `released` and raise `SessionFailed(reason="engine_dead")`; otherwise `release` shall raise no failure of the task.
- [ ] **SESS-REL-003**: If `release` is cancelled before the `generate()` task has ended, then it shall hand the session to the factory's cleanup (SESS-OWN-003).
- [x] **SESS-TEAR-001**: When `teardown` is called, it shall cancel the session's `generate()` task without awaiting anything and without calling the engine directly.
- [ ] **SESS-EXP-001**: When a session's `generate()` task ends while the lease is `open`, the session has no unit outstanding, no `flush` is in progress and the session has not requested the task's cancellation, the lease shall enter `failed` with reason `expired` for an `abort` finish (the engine ended an idle stream: a pause in abort mode, core's shutdown, or an operator abort), `engine_dead` for `EngineDeadError`, and `abnormal_end` for any other exception, an `error` or `length` finish or any other end.

## Factory ownership

- [ ] **SESS-OWN-001**: The factory shall keep one session record per session, keyed by caller ID, with admission state `pending` until the input generator's first read (`accepted`) or a refusal of SESS-OPEN-004 from the task (`refused`); a task cancelled or failed before either shall leave the state `pending`.
- [ ] **SESS-OWN-002**: The factory shall remove a session record only once its `generate()` task has ended; a `refused` record, and the record of a task that never started (SESS-OPEN-006), shall be removed at once.
- [ ] **SESS-OWN-012**: The factory shall take a session's retirement as established only when its `generate()` task observed a finished output; never started; ended, before its input generator was first read, with a refusal of SESS-OPEN-004 or with `EngineFaultedError`; ended with `EngineDeadError`; ended with `VLLMValidationError` or `GenerationError`, each including its subclasses; ended with `EngineGenerateError` after its input generator was first read; or ended with a `CancelledError` that has no other exception as its context. When the task ended any other way, other than an end that `teardown_all` caused, the factory shall record one cleanup fault for that end (the task's exception when it is not a `CancelledError` and no caller receives it, that is no `open` or lease call raised it and the lease did not take it as its failure reason; otherwise a separate error stating that the stream's abort may not have been sent), shall record no second fault for that end, and shall then refuse every `open` with `SessionRefused(reason="retirement_failed")` (SESS-OPEN-001) until `teardown_all`; recording that fault shall not change the result any other requirement prescribes for a call running when the task ended (among them SESS-OPEN-003, SESS-OPEN-005, SESS-ENG-009, SESS-FLUSH-003, SESS-ABORT-001, SESS-FIN-001 and SESS-REL-002).
- [ ] **SESS-OWN-009**: When a session's `generate()` task ends with an exception that establishes retirement (SESS-OWN-012) and is neither a `CancelledError` nor a refusal SESS-OWN-011 excludes, no caller receives that exception (no `open` or lease call raised it and the lease did not take it as its failure reason), and `teardown_all()` did not cause the end, the factory shall log the exception and record it as a cleanup fault, retained after the session record is removed until one `drain` returns it; an `abort` awaiting the task shall return normally. No caller receives the exception, for example, when the task ended after the session was handed to a cleanup task or after a cancellation the session requested (`abort`, a cancelled call, or a lease failure), or when the `open` or lease call waiting for that end returned, was cancelled, or raised another result (including `cancelled` under SESS-OWN-006).
- [ ] **SESS-OWN-010**: When a factory cleanup task itself ends with an exception other than `CancelledError`, the factory shall log the exception and record it as exactly one cleanup fault, retained after the session record is removed until one `drain` returns it; an exception that a `generate()` task raised and its cleanup task then re-raised shall be one fault, not two.
- [ ] **SESS-OWN-011**: The factory shall not record as a cleanup fault a refusal of SESS-OPEN-004 that ended the task before its input generator was first read, whether or not `open` raised it as `SessionRefused`, a generation failure that a lease call reports as a lease reason or raises as `SessionFailed`, or the cancellation of a task that `teardown_all` cancels; the separate retirement error of SESS-OWN-012 is not a generation failure.
- [ ] **SESS-OWN-003**: When a session's owner is gone (a cancelled `open`, a cancelled `release`) and the factory is not closed (SESS-OWN-006), the factory shall start exactly one tracked cleanup task for it, which awaits the end of the session's `generate()` task with no deadline of its own, cancels no task, and then removes the record.
- [x] **SESS-OWN-004**: When `drain(deadline)` is called with an absolute `time.monotonic()` deadline, the factory shall await its cleanup tasks until they finish or the deadline passes, keep ownership of any still running, and return the cleanup faults recorded since the previous `drain`, clearing them.
- [x] **SESS-OWN-005**: When `teardown_all()` is called, the factory shall mark itself closed before returning, cancel every task it owns, and return the set of those tasks.
- [ ] **SESS-OWN-006**: While the factory is closed, an `open` call whose arguments bind to its signature (SESS-FAC-006) shall raise `SessionFailed(reason="cancelled")`, every lease call other than `teardown` shall raise `SessionFailed(reason="cancelled")`, and no call cancelled while the factory is closed shall start a cleanup task (SESS-OWN-003): a cancelled pending `open` cancels its task and removes its record, and a cancelled `release` leaves the record in place. An `open` or a lease call other than `teardown` that is waiting when the factory closes shall, when it resumes, raise `SessionFailed(reason="cancelled")`, unless its caller cancelled it, in which case it shall propagate `CancelledError` under the cancellation rules of that call; such an `open` shall first remove its session record. This result takes precedence over the result any other requirement prescribes for that call; a waiting `release` still removes the session record and moves the lease to `released` before raising.
- [x] **SESS-OWN-007**: Every task the factory cancels shall carry a done-callback that retrieves the task's exception.

## Error contract

- [ ] **SESS-ERR-001**: `SessionRefused` shall carry `session_error = "refused"` and `reason`: `locale`, `capacity`, `retirement_failed` (SESS-OWN-012), or the reason of core's `StreamAdmissionError` (`engine_paused`, `active_limit`).
- [x] **SESS-ERR-002**: `SessionFailed` shall carry `session_error = "failed"` and `reason`, one of `rejected_input`, `abnormal_end`, `expired`, `engine_dead`, `cancelled`, `output_capacity`, `input_capacity`, `state`.
- [ ] **SESS-ERR-003**: Exceptions from `open` or a lease other than `SessionRefused` and `SessionFailed` (`ValueError` for bad audio, `RuntimeError` for concurrent calls, `TypeError` for an `open` call with an argument other than `locale`) shall carry neither `session_error` nor `reason`.

## Packer

These specs apply both to the session factory and to core `/v1/realtime` (SESS-RT), which use one
packer implementation.

- [x] **SESS-PACK-001**: Each unit the packer emits shall be a prompt of exactly one token, the stream chunk-carrier token (`blank + 2`), plus one `float32` audio row of width 17,927 holding the 7-value header `[version=2, valid_samples, geometry_id, final_tail, prompt_index, chunk_sequence, admission_ms_mod]` followed by the unit's samples, zero-padded, where `valid_samples` is the number of samples the unit carries and `final_tail` is 0 for every unit except the final tail.
- [x] **SESS-PACK-002**: For a packer fixed to geometry `g` with right context `r`, every unit other than the final tail shall carry exactly `1280 × (r + 1)` samples, and the samples of consecutive units shall be consecutive in the input audio.
- [x] **SESS-PACK-003**: The packer shall set `chunk_sequence` to 0 for its first unit and increase it by 1 for each later unit.
- [x] **SESS-PACK-004**: When the stream is closed (`flush` on a session, or the end of `audio_stream` on core `/v1/realtime`), the packer shall emit exactly one final-tail unit with `final_tail = 1` carrying the remaining samples (fewer than `1280 × (r + 1)`, possibly zero), and shall emit no unit after it.
- [x] **SESS-PACK-005**: The packer shall set `geometry_id` to the geometry's index in the implemented order (right context 0, 1, 3, 6, 13, that is 80, 160, 320, 560, 1120 ms, ↔ index 0 to 4) and `prompt_index` to the current locale's row in the locale table at the time the unit is packed.
- [x] **SESS-PACK-006**: The packer shall set `admission_ms_mod` to the wall-clock time, in epoch milliseconds modulo 2^24, at which the unit became complete (its last sample was appended, or the stream was closed, for the final tail).
- [x] **SESS-PACK-007**: Every header value the packer writes shall be a non-negative integer below 2^24.
- [x] **SESS-PACK-008**: If a unit would need a `chunk_sequence` of 2^24 or more, then the packer shall raise its capacity error instead of emitting the unit; the session factory shall report it as `SessionFailed(reason="input_capacity")`, and on core `/v1/realtime` `buffer_realtime_audio` shall let the error propagate (ending the stream as failed, never with a normal close).

## Geometry check in the model

- [ ] **SESS-MODEL-001**: If a unit after a stream's first carries a `geometry_id` other than the server's geometry index (SESS-GEOM-001), then the model state shall fail that row alone at planning, through the row-failure path (TXG-COV-010, TXG-FAIL-008), before the step's CHUNK bucket forms, ending the request with finish reason `error`; the outputs of the stream's earlier units are unaffected.
- [ ] **SESS-MODEL-002**: If a stream's first unit carries a `geometry_id` other than the server's geometry index (SESS-GEOM-001), then the model state shall fail that row at planning, through the row-failure path (TXG-COV-010, TXG-FAIL-008), before the step's CHUNK bucket forms, ending the request with finish reason `error` (reachable only by direct engine clients; the session factory and `buffer_realtime_audio` pack every unit at the server's geometry).
- [ ] **SESS-MODEL-003**: When a scheduled stream row's collected status resolves to a nonzero value of any status class, with transaction graphs on or off, the model state's `postprocess_state` shall fail that request alone by recording it for the model state's `take_failed_requests` (REG-MS-003, REG-MS-004), and shall not fail the step or any other row; the request ends with finish reason `error`, which a session reports as `abnormal_end` (SESS-ENG-009, SESS-EXP-001).

## Core `/v1/realtime`

- [ ] **SESS-RT-001**: The model's `buffer_realtime_audio(audio_stream, input_stream, model_config)` shall pack the audio from `audio_stream` with the session packer at the server's geometry (SESS-GEOM-001) and yield one prompt per unit, followed by the final-tail unit when `audio_stream` ends.
- [x] **SESS-RT-002**: The model's `buffer_realtime_audio` shall use the same default locale as SESS-FAC-004's `default_locale`; if that is `None`, then it shall raise `ValueError` naming the locales.
- [x] **SESS-RT-003**: The model's `buffer_realtime_audio` shall drain `input_stream` for the life of the connection without using its contents.

## Transcript projection

- [x] **SESS-TXT-001**: The session shall build its cumulative transcript by appending the delta text of each engine output, as detokenized by core with special tokens skipped.
- [ ] **SESS-TXT-003**: The session shall add no text for the park token; a unit shall end at its turn end (SESS-ENG-003).
- [x] **SESS-TXT-004**: If the session's cumulative transcript would exceed its retained limit (default 1 MiB of UTF-8), then the lease shall fail with `output_capacity`.

## Endpointing

- [x] **SESS-EP-001**: Neither the session factory nor `buffer_realtime_audio` shall set an endpoint policy on the requests they create, so every stream they serve runs with the model's endpointing disabled.
- [D] **SESS-EP-002**: Where per-utterance finals are designed with the frontend, the session shall bind an endpoint policy on core, close a transcript segment at each EOU token (`blank + 3`), and report segment completions to the frontend.

## Future roadmap

The session design's Future roadmap gives each deferred item with its trigger and shape: retirement
across engine clients and engine stream deadlines. SESS-EP-002 is the obligation of the deferred
utterance finals (the session design, Open Questions & Future Decisions), whose trigger is their
design with the frontend.
