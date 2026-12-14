# Transcription specs

Design: [transcription-design.md](transcription-design.md). Prefix `FILE`.

Release scope: in v0.2.0rc1 and v0.2.0rc2 the model refuses core's transcription route on every
core. Its `get_generation_prompt` raises `ValueError(FILE_TRANSCRIPTION_UNSUPPORTED)` for every
request, before any check below, and the frontend serves files through the session factory's
`transcribe_file` instead. The requirements in this file are the core-route design that would lift
the refusal once core splits a file at exact sample positions. `build_file_prompt` in
`vllm_nemotron_asr_streaming/transcription.py` implements the refusals, language selection and
prompt of the requirements below, and `tests/transcription` tests it directly, but
`get_generation_prompt` does not call it in these releases, so every requirement that names
`get_generation_prompt` stays unchecked.

A file request is core's complete-file transcription request (`POST /v1/audio/transcriptions`, or
the frontend's `Recognize` through the same service) for this model. Core's route transcribes each
file through one admitted input-driven stream, whose inputs are the file's chunk prompts
(PSTATE-INPUT-029 to PSTATE-INPUT-031, notes persistent-state specs). The route's exact-sample
split, `is_final`, on-demand rendering, forwarded completion limit and generator close are
PSTATE-INPUT-034 to PSTATE-INPUT-038 and PSTATE-INPUT-040 (notes persistent-state specs). Every
PSTATE ID in this file resolves in the notes repository's
`docs/intent/persistent-state/persistent-state-specs-input-driven.md`. The translation route
shares the same base serving and `SpeechToTextParams`; its requests reach `get_generation_prompt`
too and are covered where stated. Let the server's lookahead be `r` and `s = 1280 × (r + 1)` the
samples of one regular unit; a file of `N` samples arrives as `floor(N / s)` regular chunks of `s`
samples with `is_final` false, then one final chunk of `N − floor(N / s) × s` samples, possibly
none, with `is_final` true.

## Interface

- [x] **FILE-IF-001**: The model class shall implement `SupportsTranscription` with `supports_transcription_only = False`, `supports_segment_timestamp = False`, `supports_diarized_transcription = False` and `supports_explicit_language_detection = False`.
- [x] **FILE-IF-002**: The model class's `supported_languages` shall be a static mapping whose keys are exactly the two-letter languages of the supported checkpoint's locale table that core's language map (Whisper's `LANGUAGES`) contains.
- [ ] **FILE-IF-003**: The model's `get_speech_to_text_config` shall return `sample_rate = 16000` and `stream_chunk_samples = 1280 × (r + 1)`, with `r` from `served_lookahead` on the served configuration, and shall set `max_audio_clip_s = None` and `min_energy_split_window_size = None` explicitly; a startup test shall check that core's transcription route accepts that combination for the model at the server's geometry.
- [ ] **FILE-IF-004**: If a file request's task is not transcription, or it carries a text prompt, hotwords or a target language, then `get_generation_prompt` shall raise `ValueError` naming the unsupported field.

## Core's route

- [ ] **FILE-ROUTE-001**: A file shall reach the model only as the chunk prompts of one stream on core's transcription route; the plugin shall define no file endpoint, no file request kind and no file-specific row, buffer, token or prompt field.
- [ ] **FILE-ROUTE-002**: The plugin's engine probe shall refuse at `register()` a core whose `SpeechToTextConfig` has no `stream_chunk_samples` field (REG-002, registration specs), and on the target core with the plugin installed, `tests/transcription/test_core_route.py` shall check each property of core's transcription route that the model relies on with its own named test: `test_exact_sample_split` (PSTATE-INPUT-034, PSTATE-INPUT-035, notes persistent-state specs) sends files of `2s + 7` and `3s` samples and checks that `get_generation_prompt` receives chunks of `s, s, 7` and `s, s, s, 0` samples, in order; `test_is_final_flags` (PSTATE-INPUT-036) checks, on the same files, that `is_final` is false on every chunk but the last and true on the last; `test_on_demand_rendering` (PSTATE-INPUT-037) checks that a refusal of chunk 0 answers HTTP 400 before admission with `stream`, and that during a file of more than `max_pending_stream_inputs + 2` chunks the chunk prompts rendered and not yet reported never exceed `max_pending_stream_inputs`; `test_completion_limit_forwarded` (PSTATE-INPUT-038) checks that a request with `max_completion_tokens` set receives FILE-GRD-002's refusal; and `test_chunk_generator_closed` (PSTATE-INPUT-040) checks, with Python's garbage collector disabled, that a weak reference to the decoded array behind the chunks `get_generation_prompt` receives has expired once a streamed file's client disconnects mid-file and once a file's stream ends normally.

## Chunk prompts

- [ ] **FILE-CHUNK-001**: When `get_generation_prompt` receives a regular chunk (`is_final` false) of `s = 1280 × (r + 1)` samples, with `r` the server's lookahead from `served_lookahead`, it shall append the samples to a fresh session packer (SESS-PACK-011) at the server's geometry and the request's locale row, and return a prompt whose one token is the stream chunk carrier (`blank + 2`) and whose one audio item is the regular unit's envelope row.
- [ ] **FILE-CHUNK-002**: When `get_generation_prompt` receives the final chunk (`is_final` true) of fewer than `s = 1280 × (r + 1)` samples, possibly none, with `r` the server's lookahead from `served_lookahead`, it shall append the samples to a fresh session packer and close it, and return a prompt whose one audio item is the final-tail unit's envelope row (`final_tail = 1`), at the full fixed row width with `valid_samples` equal to the chunk's sample count, 0 included; a test shall send a file whose sample count is an exact multiple of `s` through the real renderer and check that its last input is an empty final tail.
- [ ] **FILE-CHUNK-003**: If `get_generation_prompt` receives a regular chunk (`is_final` false) of other than `s = 1280 × (r + 1)` samples, with `r` the server's lookahead from `served_lookahead`, or a final chunk (`is_final` true) of `s` samples or more, then it shall raise `ValueError` naming the chunk's sample count and `s`.
- [ ] **FILE-CHUNK-004**: `get_generation_prompt` shall add nothing to the packer's rows, so that a chunk prompt and a session unit of the same samples and locale differ only in `admission_ms_mod`, and a file's inputs shall be, in order, the units a session yields when fed the file's samples and flushed.
- [ ] **FILE-CHUNK-005**: `get_generation_prompt` shall give each chunk prompt's audio item a unique multimodal identifier (`multi_modal_uuids`, a new `uuid4` per prompt), so that two chunks with identical samples never share an identifier.
- [ ] **FILE-CHUNK-006**: `get_generation_prompt` shall take the server's geometry only from `served_lookahead` (REG-LA-009, SESS-GEOM-001), and shall read no cadence from the request or its `vllm_xargs`.

## Request guards

Beam search and a completion limit are text-decoding options. They do not apply to audio
transcription with this model, which decodes by a fixed transducer rule, not by searching or
sampling text, and whose token count counts labels, not words. A file request that sets them is
refused with vLLM's usual message, `<field> is not supported for this model`, which leaves other
models free to support the field.

Core hands `get_generation_prompt` a `SpeechToTextParams`. At `013bfd77ce` its fields are
`audio`, `stt_config`, `model_config`, `language`, `hotwords`, `task_type`, `request_prompt`,
`to_language` and `extra_args` (`vllm/config/speech_to_text.py:16-54`); `extra_args` is the
request's `vllm_xargs` on the transcription route (`transcription/protocol.py:211`) and absent on
the translation route. Core's route change forwards `max_completion_tokens` (int or `None`,
default `None`), copied from the request (PSTATE-INPUT-038). Core's
`SpeechToTextParams` has no `use_beam_search` field; the model reads one only from parameters
that a caller builds directly, and reads every guard field with a missing attribute taken as
absent (FILE-GRD-005).

A guard field is *present* when its value is not `None` (and, for `use_beam_search`, true).

- [ ] **FILE-GRD-001**: If a file request's `use_beam_search` is true, whatever its `n`, then `get_generation_prompt` shall raise `ValueError` whose message begins with `use_beam_search is not supported for this model`.
- [ ] **FILE-GRD-002**: If a file request's `max_completion_tokens` is present (not `None`), including `0`, a negative number and any generous value, then `get_generation_prompt` shall raise `ValueError` whose message begins with `max_completion_tokens is not supported for this model`.
- [ ] **FILE-GRD-003**: When `use_beam_search` is false and `max_completion_tokens` is `None`, `get_generation_prompt` shall not refuse the request on those fields.
- [ ] **FILE-GRD-004**: When more than one refusal applies, `get_generation_prompt` shall evaluate them in this order and raise the first: FILE-IF-004, FILE-GRD-001, FILE-GRD-002, FILE-GRD-011, then the language refusals (FILE-LANG); it shall do so before it builds the chunk prompt.
- [ ] **FILE-GRD-005**: Where the `SpeechToTextParams` it receives has no `use_beam_search` or `max_completion_tokens` attribute, `get_generation_prompt` shall treat the missing field as false or `None` (FILE-GRD-003 then applies).
- [ ] **FILE-GRD-006**: The model shall impose no limit on a file's length or size and shall not refuse a file on its duration or sample count; the only bounds on a file on core's transcription route shall be core's route limits (`VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`, `VLLM_MAX_AUDIO_DECODE_DURATION_S`, `VLLM_MAX_AUDIO_DECODE_BYTES`), which are the operator's settings of core.
- [ ] **FILE-GRD-007**: `get_generation_prompt` shall not refuse a file request for its sampling-shaping fields (`temperature`, `top_p`, `top_k`, `min_p`, `seed`, `watermarking`), and those fields shall not change the labels a file's stream emits.
- [ ] **FILE-GRD-008**: Every request-field refusal listed here, namely FILE-IF-004, FILE-GRD-001, FILE-GRD-002, FILE-GRD-011 and the refusals of FILE-LANG, shall depend only on request fields and the served configuration, never on a chunk's samples or `is_final`, so that core's transcription route raises it while rendering chunk 0 (PSTATE-INPUT-037) and the client receives HTTP 400 in a JSON error body, with or without `stream`, before core admits the stream, with no state slot or other state attributable to the request. A malformed-chunk refusal (FILE-CHUNK-003) is not a request-field refusal: it depends on a chunk's sample count and `is_final`, so on chunk 0 it answers HTTP 400 before admission, and on a later chunk, which core renders after admitting the stream, it ends the stream as PSTATE-END-013 states for an exception of the input iterator, and the route ends the transcription as PSTATE-INPUT-037 and PSTATE-INPUT-030 state. Where core refuses a request itself before it calls `get_generation_prompt` (for example an oversized upload, an invalid language, over-limit or invalid audio, beam search, an unsupported response format), the model's message prefixes need not apply.
- [ ] **FILE-GRD-009**: The model shall add no guard for `presence_penalty`, `frequency_penalty` or `repetition_penalty`; on core's transcription route a non-default value shall reach the client as HTTP 400 before admission through core's own refusal (PSTATE-ADMIT-026).
- [ ] **FILE-GRD-010**: `get_generation_prompt` shall read only the `locale` key (FILE-LANG-005, FILE-LANG-006) and the `endpoint_policy` key (FILE-GRD-011) of a file request's `extra_args` (core's `vllm_xargs`) and shall ignore every other key.
- [ ] **FILE-GRD-011**: If a file request's `extra_args` (core's `vllm_xargs`) has the key `endpoint_policy`, whatever its value, then `get_generation_prompt` shall raise `ValueError` whose message begins with `endpoint_policy is not supported for this model`, in FILE-GRD-004's order, before core admits the stream; core's transcription route copies `vllm_xargs` into both `SpeechToTextParams.extra_args` (`vllm/entrypoints/speech_to_text/transcription/protocol.py:211` at `013bfd77ce`) and the stream's `SamplingParams.extra_args` (`:284`), from which the model state reads an endpoint policy at `add_request` (REG-STATE-020, registration specs), so without this refusal a well-formed policy would enable endpointing on a file (against FILE-ENG-002) and a malformed one would fail the admitted stream with HTTP 500.

## Language

- [ ] **FILE-LANG-001**: When a file request names a language that is itself a key of the served locale table (for example `en`), `get_generation_prompt` shall use that locale.
- [ ] **FILE-LANG-002**: When a file request names a language that is not a key of the served locale table, `get_generation_prompt` shall consider the locales whose language (the lowercase letters before the first `-` or uppercase letter, when there are two or three of them; `auto` has none) it is: if they all use one row, it shall use that row; otherwise it shall use the row of the locale that `language_locales` gives for the language, and if there is no entry, then it shall raise `ValueError` naming the language and the `language_locales` override.
- [ ] **FILE-LANG-003**: If a file request names a language that has no locale in the served locale table, then `get_generation_prompt` shall raise `ValueError` naming the language.
- [ ] **FILE-LANG-004**: When a file request names no language and no exact locale, `get_generation_prompt` shall use the locale `auto` if the served locale table has it, else the table's only locale; if neither exists, then it shall raise `ValueError`.
- [ ] **FILE-LANG-005**: When a file request's `extra_args` (core's `vllm_xargs`) has `locale` naming a key of the served locale table, `get_generation_prompt` shall use that locale, ahead of FILE-LANG-001 to FILE-LANG-004.
- [ ] **FILE-LANG-006**: If a file request's `extra_args` `locale` is not a key of the served locale table, or the request also names a language that is not that locale's language (as FILE-LANG-002 defines it), then `get_generation_prompt` shall raise `ValueError` naming both.

## Admission, completion and memory

- [ ] **FILE-ADM-001**: When core's transcription route ends a file's transcription with an exception of core's HTTP 503 class, which `create_error_response` maps to status 503 (`vllm/entrypoints/serve/exception_handling/error_response.py:39-42`, `:60-66` at `013bfd77ce`): a `StreamAdmissionError` refusing the file's stream at admission with reason `active_limit` or `engine_paused` (PSTATE-ADMIT-026), core's request-queue limits `QueueOverflowError` and `MaxQueuedTokensError`, which `generate()` raises before admission, or a `RetryableRequestError` (PSTATE-INPUT-030), then the client shall receive HTTP 503 if the response has not started, which for an admission refusal holds with or without `stream` (PSTATE-INPUT-031), and an error frame whose `code` is 503 under HTTP 200 if it has (with `stream`); the model shall add no retry, no file gate and no handling of its own for any of them.
- [ ] **FILE-COMP-001**: When a file's stream ends normally (one completion report per input, in order, then the close's terminal output with finish reason `"stop"` and no tokens, PSTATE-END-007), the file's transcript shall be the reports' label text in input order, and the text shall hold no control token. Without `stream`, core's transcription route shall return one response holding their concatenation. With `stream`, it shall send one event per completion report whose delta text is not empty, in input order, then one event for the close's terminal output carrying `finish_reason` `"stop"` and an empty delta, then the usage event when the request asks for usage, and then `data: [DONE]` (`vllm/entrypoints/speech_to_text/base/serving.py:1001-1072`, `:1087` at `013bfd77ce`; PSTATE-INPUT-029); no event before the last shall carry a `finish_reason`.
- [ ] **FILE-COMP-002**: When a file's stream ends with a `GenerationError` of code `model_failure` or `row_bound_exceeded` (PSTATE-INPUT-030), core's transcription route shall answer HTTP 500 with no transcript if the response has not started, and, with `stream`, if it has started, keep HTTP 200 and send after the events already sent one error frame whose `code` is 500, then `data: [DONE]`, and no event with a `finish_reason`; the plugin shall add no handling of its own for that end, and neither core's route nor the plugin shall present the text of the reports before the failure as a complete transcript.
- [ ] **FILE-MEM-001**: For a file on core's transcription route, the plugin shall hold no buffer of the file's samples beyond the chunk prompts core has rendered and not yet applied (at most `max_pending_stream_inputs` envelope rows), and the model shall hold on the device one state slot and no buffer of the file.

## Equivalence

- [ ] **FILE-EQ-001**: For a file whose stream ends normally, its label sequence (the label IDs its completion reports carry, in order) shall equal the label sequence of a session fed the same 16 kHz samples at the same geometry and locale, with no `update_locale`, and then flushed successfully, with the same precision settings and endpointing disabled on both, on the same server configuration, under either numerical condition: `VLLM_BATCH_INVARIANT=1` on both runs, or both runs placing each unit in steps of the same composition.
- [ ] **FILE-EQ-002**: The tier 3 record of FILE-EQ-001 shall state that the route's decode and resample yielded exactly the samples the stream client sent, that the locale row and language were the same, that the server configuration was the same, and which numerical condition held.
- [ ] **FILE-EQ-003**: At 320 ms, the lookahead that matches the offline plugin `Sohaib-Ahmed21/vllm-nemotron-asr-plugin` (its effective lookahead 3), the whole-file transcript on core's transcription route of every tier 3 public clip (20 s to over 400 s) within the offline plugin's supported length shall equal the offline plugin's transcript of the same clip by exact string equality; the tier 3 record in `docs/evidence.md` shall state that result, name each clip the offline plugin refuses, and report file wall time against the offline plugin without a gate.
- [ ] **FILE-EQ-004**: Tier 4 (mixed load) shall be met only by a run in which, at 320 ms on one server, after a warm-up pass, the server alternates stream-only passes (A) and mixed passes (B); a block is one A pass and one B pass; each pass is 32 concurrent paced `/v1/realtime` sessions over the same 200 utterances; and each B pass keeps one file request on core's transcription route in flight from 10 s into the pass. The run shall pass only when the 95% upper bound of pooled p95(B) / pooled p95(A), where p95 is the sessions' p95 final latency pooled over the run's A or B passes, computed by paired-block bootstrap (blocks resampled with each block's A and B passes kept together), is at most 1.10 over at least 10 complete blocks, and each of the 200 utterances' final transcript in every B pass equals its final transcript in every A pass of the run. The transcript comparison is internal to the run, on the one server, against no baseline or reference build; it shows that file load does not change streaming transcripts. Outside batch-invariant mode it presumes, as the registration design's GPU tier does at float32, that transcripts do not change with batch composition, and a mismatch fails the run. The record in `docs/evidence.md` shall keep every attempt and its failure reason. An application or server failure (a failed or aborted session that the server caused) shall prevent qualification. A block may be replaced only for an invalidation named before the run and independently attributable to infrastructure or the harness (for example a pod loss or a client crash), and at most twice in a run. An unexplained failure, or fewer than 10 complete blocks, shall leave tier 4 inconclusive, never a pass. The claim shall be judged on net effect, run with the default segment arms for each runner configuration claimed, and met and claimed separately with transaction graphs off and with transaction graphs on, each under this rule.

## Tokens

- [ ] **FILE-TOK-001**: The served tokenizer shall mark `blank + 1` to `blank + 5` special; `blank + 1` shall be the only EOS or stop token a file's stream carries, and no row of a file shall emit it, the stream chunk carrier or a reserved ID (`blank + 4`, `blank + 5`).

## Engine interaction

- [ ] **FILE-ENG-001**: Each input of a file shall run as one CHUNK row that applies exactly one unit, and core shall apply one input of the file per step, in order.
- [ ] **FILE-ENG-002**: File requests shall run with the model's endpointing disabled: no chunk prompt shall set an endpoint policy.
- [ ] **FILE-ENG-003**: A file's CHUNK row shall join the step's one CHUNK bucket in step position order beside the step's other CHUNK rows, and the encoder's segment graphs, the decoder's tiers, the transaction-graph cells and the profiled step memory shall have no file-specific entry.
- [ ] **FILE-ENG-007**: Every chunk prompt that `get_generation_prompt` builds for core's transcription route shall pass every envelope header check of REG-INPUT-009 (registration specs) at the server's geometry and served locale table.

## Future roadmap

The deferred behaviour of this segment, with each item's trigger and shape, is the transcription design's Future roadmap: other codecs and full Riva file support, multichannel files, and the Riva file route over session leases. No spec of this segment is deferred.
