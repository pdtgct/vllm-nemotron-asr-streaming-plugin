---
parent: high-level-design
prefix: FILE
---

# Transcription

Release scope: this design describes the core-route path, which is not active in v0.2.0rc1
to v0.2.0rc3. In those releases the model refuses core's `POST /v1/audio/transcriptions` on every
core (`get_generation_prompt` raises `FILE_TRANSCRIPTION_UNSUPPORTED` for every request), and
`vllm-riva-frontend` serves files, `Recognize` included, through the session factory's
`transcribe_file`. Lifting the refusal needs core's exact-sample split and a plugin release that
uses it.

## Context and Design Philosophy

Core vLLM serves complete-file transcription (`POST /v1/audio/transcriptions`, and the frontend's
file route and gRPC `Recognize`, which call the same service) for models implementing
`SupportsTranscription`. For an input-driven model, core's route transcribes a file through one
admitted persistent-state stream: the route is the stream's client and the file's chunk prompts are
its inputs (PSTATE-INPUT-029, notes persistent-state specs). This component supplies what the route asks of the model: the
chunk size, the refusals, the locale and one prompt per chunk.

Guiding principles:
- **A file is a stream.** The model sees a file as it sees a live stream: single-channel 16 kHz
  PCM in order, one packer unit per input, at the server's one geometry fixed at startup, with the
  same final tail and numerics. Its transcript therefore equals the transcript of a session fed
  the same samples under the matched conditions of HLD Goals, numerical condition included
  (Equivalence with streams). No row kind, buffer, token or prompt field is specific to files.
- **Refuse before admission.** Every refusal the model makes of a client-controllable request
  field depends only on request fields, so core's route raises it from the first chunk's prompt,
  before it admits the stream, and the client gets HTTP 400 with no slot taken.
- **Core's limits are core's.** Core's route reads and decodes the whole upload under its own
  limits; the model adds no file limit of its own. Longer audio takes the stream path, which has
  no length bound.

## Interface

The model class declares `SupportsTranscription` with:
- `supports_transcription_only = False` (the model also serves `realtime`);
- `supports_segment_timestamp = False`, `supports_diarized_transcription = False` and
  `supports_explicit_language_detection = False`;
- `supported_languages`: a static class table of the two-letter languages of the supported
  checkpoint's locale table that core's language map (Whisper's `LANGUAGES`) contains. Core refuses
  the class at definition time if the table names any other code, and refuses a request language
  outside its map before the model sees it; a code in the map but not in the table passes core with
  a warning (`vllm/model_executor/models/interfaces.py:1516-1528`) and the model refuses it
  (Language). The checkpoint's other languages (for example Norwegian Bokmål `nb`, Zulu `zu`, and
  the three-letter `nah`) are reachable only by exact locale with no `language`;
- `get_speech_to_text_config(model_config, task_type)`: in the core-route design, `sample_rate =
  16000` and `stream_chunk_samples = 1280 × (r + 1)` (v0.2.0rc2 returns no `stream_chunk_samples`,
  which the release core's `SpeechToTextConfig` lacks), where `r` is the server's lookahead from
  `served_lookahead` (Chunk prompts), and it sets `max_audio_clip_s = None` and
  `min_energy_split_window_size = None` explicitly, because core's defaults are 30 s and 1,600
  (`vllm/config/speech_to_text.py:70`, `:81`) and the route refuses `stream_chunk_samples` while
  `max_audio_clip_s` is not `None`. A startup test checks that exact combination;
- `get_generation_prompt(stt_params)`: refuses unsupported requests (Request guards), maps the
  language (Language) and builds the chunk's prompt (Chunk prompts).

`get_generation_prompt` raises `ValueError`, which core's handler returns as HTTP 400
(`vllm/entrypoints/serve/exception_handling/register.py:36`), for: a task other than
transcription, a text prompt, hotwords, a target language, an unmappable language, beam search,
any client completion limit and an `endpoint_policy` key in `vllm_xargs`. Core itself refuses `verbose_json` and `diarized_json` for this
model (`vllm/entrypoints/speech_to_text/base/serving.py:647-678`), since it declares neither
segment timestamps nor diarization.

## Core's route contract

The model relies on core's speech-to-text route as the persistent-state design states it, in notes
`docs/intent/persistent-state/` (PSTATE-INPUT-029 to PSTATE-INPUT-031, with the route change for
exact-sample chunks). That design owns the route; this section lists only what the model depends
on:
- **One stream per file.** The route calls `AsyncLLM.generate` once per file with `DELTA` output
  and an async generator of chunk prompts, sends no plain request for the file and no
  language-detection request, and renders every chunk prompt with the language
  `validate_language` returns (PSTATE-INPUT-029).
- **Exact-sample split.** With `stream_chunk_samples` set, the route decodes the upload to mono
  16 kHz float32 and splits it into chunks of exactly that many samples, with no energy search and
  no overlap, in order, and always ends with one chunk shorter than that, possibly empty. A model
  that is not input-driven and sets the field, or that sets it while `max_audio_clip_s` is not
  `None`, is refused when the route is built.
- **`SpeechToTextParams.is_final`.** False on every chunk but the last, true on the last. The
  route carries no chunk index: chunks arrive in order.
- **On-demand rendering.** The route renders chunk 0's prompt before it calls `generate`, so a
  refusal from `get_generation_prompt` answers 400 before admission. It renders each later chunk
  as `AsyncLLM` reads the generator, within `max_pending_stream_inputs` credits
  (`vllm/config/scheduler.py:290`, default 8). A later chunk whose rendering raises ends the
  stream after the inputs already sent (PSTATE-END-013).
- **`max_completion_tokens` reaches the model.** The route forwards the request's
  `max_completion_tokens` into `SpeechToTextParams` for transcription and translation. Its
  default stays `None` (`vllm/entrypoints/speech_to_text/transcription/protocol.py:182`).
- **Input iterator close.** When a stream ends, by completion, error, cancellation or client
  disconnect, core closes the chunk generator it reads, so the decoded audio is released without
  waiting for garbage collection.
- **Error statuses.** An exception before the response starts answers with its own status: 400
  for `VLLMValidationError`, 503 for `RetryableRequestError` and `StreamAdmissionError`, 500 for
  any other `GenerationError`. With `stream`, an exception after the response starts is an error
  frame under HTTP 200 (PSTATE-INPUT-030).

Core at `013bfd77ce` alone does not carry the exact-sample split, `is_final`, the
forwarded field or the iterator close: its route renders every chunk prompt before it sends the first
(`serving.py:414-434`), splits only by `max_audio_clip_s` at low-energy points
(`serving.py:304-321`), and `build_stt_params` passes no `max_completion_tokens`
(`transcription/protocol.py:195-212`), and neither `_with_credits`
(`vllm/v1/engine/async_llm.py:115-127`) nor the input task's `finally` closes the iterator it reads. In the core-route design, the plugin
requires a core with the route change: its engine probe would check that `SpeechToTextConfig` has
`stream_chunk_samples`, which the class's forbidden extra fields would otherwise refuse. The
release core lacks that field, and no release implements the check.

## Chunk prompts

Let the server's lookahead be `r`, with `s = 1280 × (r + 1)` samples per regular unit (1,280 at
80 ms, 5,120 at 320 ms, 17,920 at 1120 ms). Core's route delivers a file of `N` samples as
`C = floor(N / s)` chunks of `s` samples with `is_final` false, then one chunk of `T = N − C × s`
samples (`0 ≤ T < s`) with `is_final` true.

`get_generation_prompt` builds each chunk's prompt with the session packer (the `session`
design, Packer), at the server's geometry and the request's locale row:
- **Regular chunk** (`is_final` false): the packer appends the `s` samples and yields one regular
  unit.
- **Final chunk** (`is_final` true): the packer appends the `T` samples and closes, yielding the
  final-tail unit (`final_tail = 1`), possibly with no samples. This unit is the file's close
  unit. Its envelope row has the full fixed width, with `valid_samples` 0 when `T = 0`, so the
  renderer never receives a zero-length audio item; a file whose length is an exact multiple of
  `s` closes this way, and a test runs one through the real renderer. An empty upload is a
  different case: core's decoder accepts or refuses it before any chunk exists.

So a file's inputs are exactly the units a session yields when fed the same samples and flushed,
in the same order: one unit per input, the final tail its own input. The prompt is the stream
chunk-carrier token with the unit's envelope row as its one audio item, the same prompt a session
or core's `/v1/realtime` sends. The packer stamps no sequence: the model counts each stream's
applied inputs itself (the `registration` design, Input-driven streams), so a fresh packer per
chunk yields the right rows. Each prompt carries a unique multimodal identifier
(`multi_modal_uuids`, a new `uuid4` per unit), as every producer's units do (the `session` design,
Packer).

A chunk of the wrong size (a regular chunk of other than `s` samples, or a final chunk of `s` or
more) is a breach of core's contract, not a client error; `get_generation_prompt` raises
`ValueError` naming the sizes. On chunk 0 that is a 400 before admission; on a later chunk core
ends the stream (PSTATE-END-013).

`get_generation_prompt` takes the geometry from `served_lookahead` in
`vllm_nemotron_asr_streaming.lookahead`, the one function the session factory,
`buffer_realtime_audio`, the model's geometry check and `get_speech_to_text_config` also use
(the `session` design's SESS-GEOM-001; the `registration` design's REG-LA-009), so a file's units
and every session's units carry the same right context and geometry index. The request has no
cadence field, and the model reads no cadence from `vllm_xargs`: a server warms and captures for
its one geometry only (HLD Constraints).

## Request guards

**Where a refusal can live.** The model sees a file request at three points, and only the first
refuses it cleanly:
- **`get_generation_prompt` on chunk 0** runs in core's route before `generate`, so a
  `ValueError` there is HTTP 400, the engine never sees the request, and no slot is taken.
- **The model state** sees the engine's sampling parameters but runs inside the engine step, after
  admission. A fault found there fails the stream, which the route reports as HTTP 500, or as an
  error frame under HTTP 200 with `stream`: a server error, not a refusal of the client's option.
- **Logits-processor `validate_params`** sees only `SamplingParams`, needs the operator to list
  the processor, and cannot tell a file from a stream.

What reaches the model, by core request field:
- **Beam search.** Core refuses it itself for an input-driven model before it builds any prompt,
  "use_beam_search is not supported for this model" with `param="use_beam_search"`
  (`serving.py:630-636`), and with `stream` earlier still (`serving.py:624-628`). The model's own
  guard stays, in its place in the order below, for a caller that builds `SpeechToTextParams`
  directly.
- **`max_completion_tokens`.** Refused whatever its value, 0 and negative values included. It is
  a text-decoding option: a token count here counts labels, not words, so a client cannot choose a
  meaningful value, and the field is not part of the audio-transcription API this route mimics.
  Core ignores `max_tokens` for an input-driven stream (PSTATE-DECL-027), so the refusal reports
  an option the model does not honour rather than one that would truncate a transcript. The
  message uses vLLM's usual form, `<field> is not supported for this model`, which leaves other
  models free to support the field.
- **Sampling-shaping fields** (`temperature`, `top_p`, `top_k`, `min_p`, `seed`,
  `watermarking`): not refused. Every label comes from the model's own greedy decode, returned
  through its sampler, so they cannot change the transcript.
- **Penalties.** Core refuses a non-default `presence_penalty`, `frequency_penalty` or
  `repetition_penalty` for every stream with `VLLMValidationError` naming the field
  (`vllm/v1/engine/async_llm.py:923-946`), which the route answers with 400 before admission
  (PSTATE-ADMIT-026). The model adds no guard for them.
- **`endpoint_policy` in `vllm_xargs`.** Refused whatever its value, with "endpoint_policy is not
  supported for this model". Core copies `vllm_xargs` into `SpeechToTextParams.extra_args`
  (`transcription/protocol.py:211`) and into the stream's `SamplingParams.extra_args` (`:284`),
  where the model state reads an endpoint policy at `add_request` (the `registration` design,
  REG-STATE-020). A file runs with endpointing disabled (Engine interaction): a well-formed policy
  would put EOU tokens into the file's transcript, and a malformed one would fail the admitted
  stream with HTTP 500. Refusing the key in `get_generation_prompt` answers 400 before admission.
- **`vllm_xargs`:** only `locale` (Language) and `endpoint_policy` (above) are read; other keys
  are ignored.
- **File size and length:** the model imposes none (Length and memory).

Semantics of the guards:
- "Present" means a non-`None` value. A missing attribute and `None` mean absent; `0`, a negative
  number and a generous value are all present and refused. `use_beam_search` is present when true.
- Both set: beam search is reported first.
- Order inside `get_generation_prompt`: task, text prompt, hotwords and target language, beam
  search, completion limit, `endpoint_policy`, language, then the chunk prompt. A translation request with beam
  search is therefore refused as a wrong task, if core's own beam-search refusal has not answered
  first.
- Each guard reads only request fields, never the chunk's samples or `is_final`, so every chunk
  of a request passes or fails the same guards and chunk 0 decides. A refusal answers HTTP 400 as
  JSON, with or without `stream`, before admission, and leaves no slot or other state attributable
  to the request.
- Core makes other refusals before it calls `get_generation_prompt`, with its own messages, also
  as 400. For example: an oversized upload, an invalid `language` or `to_language`
  (`serving.py:386-391`), audio over the decode limits or invalid audio, beam search, and the
  response formats above.
- Scope: the transcription and translation routes, which share core's base serving and
  `SpeechToTextParams`; the translation route's requests are refused as a wrong task anyway.

Core's `/v1/realtime` never calls `get_generation_prompt` and is unaffected.

## Language

Core's `validate_language` accepts any code in the class table (and other known codes with a
warning), so `get_generation_prompt` makes the binding decision against the served configuration,
`stt_params.model_config.hf_config`, which holds the locale table (`prompt_dictionary`) and the
optional `language_locales` mapping:
- **Exact locale.** A request may name a locale of the table in `vllm_xargs` as `{"locale": "en-GB"}`
  (core passes `vllm_xargs` to the model as `stt_params.extra_args`). It takes precedence over
  language mapping; an unknown locale is refused, and a `language` also given must be that
  locale's language. This is how a frontend whose clients name locales (Riva `Recognize`) keeps the
  client's locale.
- A locale's language is the lowercase letters before the first `-` or uppercase letter, when there are two or three of them; `auto` has none (`en-US`, `enGB` and `en` are `en`; `haw-US` is `haw`). The
  table has aliases: several locale names may share a row.
- A language that is itself a locale of the table (`en`, `de`) maps to that locale; the card's own
  processor accepts bare codes the same way.
- Otherwise, a language whose locales all use one row maps to that row (the prompt carries only the
  row, so which alias names it does not matter).
- Otherwise (its locales use several rows, as `zh-CN` and `zh-TW` do) the language maps to the locale
  named for it in `language_locales`, given as `--hf-overrides '{"language_locales": {"zh": "zh-CN"}}'`;
  core applies it to the served configuration, and post-override validation checks every entry
  (see the `registration` design). Without an entry, that language is refused, and startup logs the
  unmapped languages.
- A language with no locale is refused.
- No language: the `auto` locale when the table has it, else the table's only locale, else the
  request is refused.

Every chunk of a request resolves the same locale row, because the resolution reads only request
fields and the served configuration.

## Length and memory

The model holds one state slot per stream, and a stream has no length bound: the model counts
applied inputs in an `int64` counter (the `registration` design, Input-driven streams), and no
token count limits an input-driven stream (PSTATE-DECL-027, PSTATE-INPUT-026). A file on core's
route is bounded only by core's route, which reads and decodes the whole upload first:

| Limit | Default | Source |
| --- | --- | --- |
| Upload size (`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`) | 25 MiB | `vllm/envs.py:82` |
| Decoded duration (`VLLM_MAX_AUDIO_DECODE_DURATION_S`) | 600 s | `vllm/envs.py:83` |
| Decoded bytes (`VLLM_MAX_AUDIO_DECODE_BYTES`) | 256 MiB | `vllm/envs.py:84` |

These are the operator's settings of core's route, documented in the README and the user manual as
core's limits, not the plugin's. Audio longer than they allow takes the stream path (a session
lease, or core's `/v1/realtime`), which has none.

Memory per file in flight on core's route:

| Item | Bound | Owner |
| --- | --- | --- |
| Upload bytes | at most 25 MiB, held by the handler until a non-streaming response returns | core's route |
| Decoded float32 audio | 64,000 B/s, at most 38.4 MB at 600 s, held until the stream ends; decoding can briefly hold up to 256 MiB | core's route |
| Chunk views | one view of the decoded array per chunk, metadata only, no copy of samples | core's route |
| Prepared inputs | rendered chunk prompts not yet applied, at most `max_pending_stream_inputs` (default 8) envelope rows of 71,708 B, about 574 KB | the plugin's prompts, bounded by core's credits |
| Device | one state slot, no buffer of the file | the model |

A file advances one input per step, as a stream does (PSTATE-INPUT-007): at 320 ms, a 293 s file
is 916 inputs.

## Admission and capacity

A file is one stream. It holds one active slot from admission to close and counts against core's
`--max-num-active-seqs` like any stream. When core refuses admission with `active_limit`, the
route answers HTTP 503 before the response starts, with or without `stream` (PSTATE-INPUT-030,
`StreamAdmissionError`, `vllm/v1/engine/exceptions.py:14-16`); the model adds no retry and no
file gate. A burst of files can therefore take active slots from realtime sessions: the operator
sizes `--max-num-active-seqs`, and a frontend may gate files (the frontend's
`max_concurrent_files`).

## Completion

A file's transcript is complete only when its stream ends normally: one completion report per
input, in order, then the close's terminal output, finish reason `"stop"` with no tokens
(PSTATE-END-007). Each completion report is a non-finished output whose finish reason is
`FinishReason.INPUT_COMPLETE`, public string `"stop"` (`vllm/v1/engine/__init__.py:91-96`); its
tokens are the labels its row emitted, possibly none. Without `stream`, the route concatenates the
reports' text in order; with `stream`, it sends each non-empty delta as an event. Labels are the
only tokens a row emits, so the text holds no control token.

A row failure ends the stream with `GenerationError`: `model_failure` for a row the model failed,
`row_bound_exceeded` for a row over the bound, both HTTP 500 before the response starts and an
error frame after it (PSTATE-INPUT-030). An abort ends it as core's route reports an abort. The
model returns no partial transcript as complete.

## Equivalence with streams

A file's **label sequence** is the sequence of label IDs its completion reports carry, in order.
For a file that ends normally, it equals the label sequence of a session fed the same 16 kHz
samples at the same geometry and locale (with no `update_locale`) and then flushed successfully,
with the same precision settings and endpointing disabled on both, on the same server
configuration, under one of two numerical conditions: `VLLM_BATCH_INVARIANT=1` on both runs, or
both runs placing each unit in steps of the same composition. Both see the same units in the same
order (Chunk prompts). PSTATE-DECL-022 gives state isolation: no other stream's state enters a
row's result. It does not make a row's numerics independent of its step, because outside
batch-invariant mode the encoder's kernels can choose differently by batch size (the
`registration` design, Encoder capture sizes), which can change a near-tie.

Tier 3 checks this under matched conditions: the route's decode and resample yield exactly the
samples the stream client sends, the conditioning (locale row and language) is the same, the
server configuration is the same, and one of the two numerical conditions holds; the record names
which.

**Parity with the offline plugin.** The public offline plugin
`Sohaib-Ahmed21/vllm-nemotron-asr-plugin` transcribes complete audio on the same route:

| | Offline plugin | This model |
| --- | --- | --- |
| Route, decode, limits | core's route and decoder | the same code path |
| Response formats | `json`, `text`, `stream` | the same |
| Language | the request's, else `auto` | the same, plus `vllm_xargs.locale` |
| Refusals (400) | translation, text prompt, hotwords, target language | the same, plus beam search (from core) and `max_completion_tokens` |
| Length | the offline plugin's encoder-frame bound | core's limits |
| Accuracy | complete-audio decode | equal to this model's stream (FILE-EQ-001); at 320 ms equal to the offline plugin's transcript on the tier 3 clips it accepts (FILE-EQ-003) |

File wall time is reported against the offline plugin and judged on net effect, not gated.

## Control tokens

| Token | ID | Role |
| --- | --- | --- |
| blank (never emitted) | blank | |
| EOS | blank + 1 | the configuration's EOS; no row emits it |
| stream chunk carrier | blank + 2 | the one token of every input's prompt |
| EOU | blank + 3 | emitted only under an endpoint policy |
| reserved | blank + 4 | not scheduled or emitted |
| reserved | blank + 5 | not scheduled or emitted |

`vocab_size = blank + 6`, the model's logit width (the `registration` design, Card parser). The
tokenizer mode marks all of them special.

## Engine interaction

- **Step cost.** A file's input is a CHUNK row like a stream's, and joins the step's one CHUNK
  bucket in step position order. The encoder's segment graphs, the decoder's tiers, the
  transaction-graph cells and the profiled step memory need no file-specific entries.
- **Endpointing.** Disabled: the chunk prompts set no endpoint policy.

## Implementation notes

- **Where malformed units are refused.** The model state checks each unit's header against its
  row and the served configuration: seven checks at planning, which fail only that row through the
  row-failure path (PSTATE-FAIL-010), and two on the device, which give the row a nonzero status.
  REG-INPUT-009 lists the nine checks and their channels; a chunk prompt the plugin builds passes
  all nine.
- **One geometry function.** `get_speech_to_text_config`, `get_generation_prompt` and the model
  state's header check take the server's geometry from `served_lookahead`; no second geometry
  helper exists.
- **One packer.** `get_generation_prompt` calls the session packer and adds nothing to its rows,
  so a chunk prompt and a session unit of the same samples and locale differ only in
  `admission_ms_mod`, the time each became complete.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
|----------|--------|------------------------|-----------|
| How a file reaches the model | One admitted stream per file on core's route, one input per chunk (Pete, 2026-12-12) | A whole-file request walked on its own slot with a host buffer; a separate plugin endpoint | A file is a stream: one row kind and one path keep file and stream transcripts equal by construction and hold no whole-file item in the model; a plugin endpoint would duplicate core's route |
| Chunk size | `stream_chunk_samples = s`, the server's regular unit | `max_audio_clip_s` in whole seconds; one chunk per file | A whole-second clip at low-energy points is not a whole number of units, so the packer would carry samples across inputs; one chunk per file needs a whole-file input |
| Final chunk | The close unit, `final_tail = 1`, possibly empty, signalled by `is_final` | A separate flush input; a chunk index | The final tail is a unit like any other; core knows the chunk count, and in-order delivery makes an index unnecessary |
| Prompt rendering | Chunk 0 before admission, later chunks on demand within core's credits | Render every chunk before sending | Refusals answer 400 before a slot is taken, and the memory of prepared prompts is bounded by the credits rather than by the file; upload bytes, decoded audio and chunk metadata remain bounded by core's route limits (Length and memory) |
| Sequence of a file's units | Counted by the model per stream | Stamped by the producer | A fresh packer per chunk cannot know the count; the model's count is the number of inputs it applied |
| Input identity | A unique `uuid4` multimodal identifier per unit | Core's per-render identifier | Two units can have identical content (silent chunks); explicit identifiers keep identity independent of the multimodal cache settings |
| Beam search | Core's refusal, with the model's guard kept | Rely on core alone | The guard costs nothing and covers callers that build `SpeechToTextParams` directly |
| `endpoint_policy` in `vllm_xargs` | Refused in `get_generation_prompt` with "endpoint_policy is not supported for this model", before admission | Ignore it; apply it to the file | Core copies `vllm_xargs` into the request's `extra_args`, where the model state reads a stream's endpoint policy, so an unrefused key would reach the model and fail the request after admission; a file's transcript has no segments to end |
| Completion limit | Refused whatever its value | Compare with a bound; ignore it | A label count is not a meaningful client limit, and silently ignoring a client option hides that it has no effect |
| File limits | Core's route limits, documented as core's | A plugin file cap | The model holds no whole-file state; longer audio takes the stream path, which has no bound |
| Files at `active_limit` | HTTP 503 before the response starts (Pete, 2026-12-10) | Queue the file; a plugin file gate | `active_limit` is a capacity refusal; queuing belongs to a frontend gate |
| Regional languages | Explicit `language_locales` mapping, and an exact locale in `vllm_xargs` | Picking a default region | A guessed region changes transcripts silently; a client that names a locale must get that locale |
| Retired token IDs | Kept reserved, with `vocab_size` as the card gives it | Remove them and shrink the vocabulary | The logit width and the card translation stay as they are, and the IDs carry no behaviour |

## Open Questions & Future Decisions

### Open
None.

## References

- Core, the target core (HLD Constraints, Engine), whose state layer is `pdtgct/vllm` `013bfd77ce`: `SupportsTranscription`, `validate_language`
  (`vllm/model_executor/models/interfaces.py`); `SpeechToTextConfig`, `SpeechToTextParams`
  (`vllm/config/speech_to_text.py`); core's route (`vllm/entrypoints/speech_to_text/base/serving.py`);
  audio limits (`vllm/envs.py`); credits (`vllm/config/scheduler.py`).
- Core's route contract, the notes persistent-state specs: notes
  `docs/intent/persistent-state/persistent-state-specs-input-driven.md` (PSTATE-INPUT-029 to
  PSTATE-INPUT-031, PSTATE-END-007, PSTATE-END-013), where every PSTATE ID in this design resolves.
- Packer and envelope: `session/packer.py`; geometry: `lookahead.py`; prompt:
  `transcription.py`.

## Future roadmap

- **Other codecs and full Riva file support.** Trigger: a user need beyond what core's decoder
  reads. Shape: an opt-in layer, such as the frontend plugin, that maps encodings to core's
  decoder; the main plugin does not depend on it.
- **Multichannel files.** Trigger: a multichannel client. Shape: the frontend demuxes channels
  into separate streams, one lease each; core's route keeps its downmix.
- **Riva file route over session leases.** Trigger: this plugin's release. Shape: a frontend
  release in which `/plugins/riva/v1/audio/transcriptions` and `Recognize` decode PCM and feed a
  session lease, bounded by the frontend's body handling rather than core's route limits.
