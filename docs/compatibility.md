# Compatibility

This document states how the plugin's output and served APIs compare with four reference
systems: NeMo Speech, NVIDIA NIM ASR with its Riva API, Hugging Face Transformers, and the OpenAI
audio API. It is a living record. Each row carries one status:

| Status | Meaning |
| --- | --- |
| Measured | An [evidence](evidence.md) record shows it; the row links that record |
| Released | Served by v0.2.0rc3 and specified by the [manual](manual.md), the [session design](intent/session/session-design.md) or the frontend's documentation; the comparison with the reference system is not recorded beyond what the row states |
| Supported | Served by the plugin or by core and covered by the [manual](manual.md); the row compares no reference behaviour |
| Differs | Measured to differ from the reference; the row states how |
| Known gap | Measured; the plugin makes no guarantee there, and the row states what was measured |
| Refused | The plugin or core rejects the request by name |
| Not supported | Not served; no refusal is promised |
| Not measured | This plugin records no comparison |

The offline plugin, [`Sohaib-Ahmed21/vllm-nemotron-asr-plugin`](https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin),
serves the same card for complete files. This document is organized so that its sections can merge
with that plugin's compatibility notes ([Merging with the offline plugin's notes](#merging-with-the-offline-plugins-notes)).

## Contents

- [Reference systems](#reference-systems)
- [Model output: NeMo Speech and Hugging Face Transformers](#model-output-nemo-speech-and-hugging-face-transformers)
- [NIM ASR and the Riva API](#nim-asr-and-the-riva-api)
- [OpenAI audio API](#openai-audio-api)
- [Merging with the offline plugin's notes](#merging-with-the-offline-plugins-notes)
- [Future roadmap](#future-roadmap)

## Reference systems

| System | What it is the reference for | Where the plugin meets it |
| --- | --- | --- |
| [NeMo Speech](https://github.com/NVIDIA-NeMo/Speech) | Model output: labels, cache-aware streaming, end-of-utterance rule, confidence | The model inside the plugin |
| NVIDIA NIM ASR and the [Riva API](https://github.com/nvidia-riva/common) | Served behaviour around the model: utterance finals, word times, word confidence, interim results | The plugin's session factory, served by [`vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend) |
| Hugging Face Transformers | The card's complete-file model class, `Nemotron3_5AsrForRNNT` | Indirectly, through the offline plugin ([below](#model-output-nemo-speech-and-hugging-face-transformers)) |
| OpenAI audio API | `POST /v1/audio/transcriptions` request and response shape | vLLM core's `/v1/realtime`, which this plugin serves without a frontend. No core route serves files for v0.2.0rc3: the model refuses core's `POST /v1/audio/transcriptions` on every core, and files go through a frontend ([below](#openai-audio-api)) |

## Model output: NeMo Speech and Hugging Face Transformers

| Behaviour | Status | Detail |
| --- | --- | --- |
| Whole-file and streamed transcripts are equal | Measured | On plugin `964867d` (historical, before input-driven cores): at 80, 160, 320, 560 and 1120 ms, on eight public AMI clips (20.16 to 427.84 s), each file's transcript equals the final transcript of a `/v1/realtime` session streaming the same audio ([evidence](evidence.md#tier-3-with-the-offline-plugin-on-plugin-964867d)). On `v0.2.0rc2` with the release core at 320 ms, through the frontend's file route, five of the eight are equal, one differs in whitespace and two lack a punctuation mark at an utterance boundary ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)) |
| Transcripts equal the offline plugin's | Measured | On plugin `964867d` (historical, before input-driven cores): at lookahead 3 (320 ms), all seven clips within the offline plugin's 399.93 s limit are equal; at lookahead 6 and 13 likewise. At lookahead 0 (80 ms), five of seven are equal ([evidence](evidence.md#tier-3-with-the-offline-plugin-on-plugin-964867d)) |
| Transcripts equal Transformers | Not measured | The offline plugin's test suite includes a Transformers parity test ([its README, Tests](https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin#tests)). This plugin has no direct comparison with Transformers |
| Labels equal NeMo's streaming inference | Measured | 200 LibriSpeech test-clean utterances, each streamed alone on one A40, compared with NeMo's cache-aware streaming inference pipeline at 80, 160, 320, 560 and 1120 ms. With cuDNN in IEEE FP32 (plugin `83a24c9`, `eager-graphed` encoder), label ids, end-of-utterance labels and frames were equal on 200 of 200 at every chunk size. Under PyTorch's default cuDNN TF32, which v0.2.0rc2 serves (`dense-graphed` encoder), label ids were equal on 199 of 200 at 80 ms and 200 of 200 at the other chunk sizes; ids and frames were equal on 196, 198, 197, 199 and 197, and every other frame was within one frame ([evidence](evidence.md#labels-against-nemos-cache-aware-inference-pipeline)) |
| Word error rate compared with NeMo's pipeline | Differs | On those 200 utterances streamed alone, plugin WER against the LibriSpeech references was 3.06, 2.74, 2.76, 2.59 and 2.57 % at 80 to 1120 ms, and the NeMo pipeline's was 3.52, 3.39, 3.45, 3.26 and 2.96 %. With cuDNN in IEEE FP32 the label ids are equal, so the difference comes from how each side builds text from labels; under TF32 the plugin's WER was the same. The WER in [Default encoder arm on an A40](evidence.md#default-encoder-arm-on-an-a40) (3.24 to 2.57 %) comes from a different build serving 31 paced lanes ([evidence](evidence.md#labels-against-nemos-cache-aware-inference-pipeline)) |
| Front end (log-mel features) | Measured | The plugin computes features as NeMo's streaming inference pipeline does; on CPU under PyTorch 2.14 and 2.15 its features equal that pipeline's bit for bit at all five chunk sizes ([evidence](evidence.md#labels-against-nemos-cache-aware-inference-pipeline)) |
| Batch composition | Known gap | cuDNN convolutions and RNNs run in TF32, PyTorch's default. On one A40, two passes over the same 200 utterances in one server reported every label in the same input for 196 to 199 of 200 at 80, 160 and 320 ms and 200 of 200 at 560 and 1120 ms, with every transcript text equal. In a separate 320 ms round (8 utterances and files up to 60 s, at concurrency 63 and alone), labels were equal on 75 of 80 rows and the same label's confidence differed by up to 4.5e-3; with `VLLM_BATCH_INVARIANT=1` those 80 rows were bitwise equal ([evidence](evidence.md#cudnn-fp32-precision-and-repeatability-on-an-a40), [manual](manual.md#limits-and-the-support-boundary)) |
| Both plugins installed together | Supported | This plugin registers `Nemotron3_5AsrStreamingForRNNT` and never writes the card's `Nemotron3_5AsrForRNNT` key ([manual](manual.md#what-the-plugin-is)) |
| Lookahead | Supported | Server-wide: a server serves one lookahead, and clients cannot select one ([manual](manual.md#limits-and-the-support-boundary)) |
| Per-label confidence | Measured | Against NeMo's pipeline on the 200 utterances above, streamed alone with cuDNN in IEEE FP32 (plugin `83a24c9`), the largest difference on an equal label was 5.04e-5 to 5.92e-4 across chunk sizes; under the TF32 default, which v0.2.0rc2 serves, no bound holds, and the largest difference measured against the pipeline was 0.37 to 0.60 ([evidence](evidence.md#labels-against-nemos-cache-aware-inference-pipeline)). The measure is NeMo's entropy confidence: Tsallis entropy, alpha 0.5, exponential normalization, computed in fp32 over the whole output distribution including blank. These are the settings of NeMo's cache-aware streaming inference configuration ([`cache_aware_rnnt.yaml`](https://github.com/NVIDIA-NeMo/Speech/blob/34ab25ab6b8f204c93ca89a0517b5c14d40a6a42/examples/asr/conf/asr_streaming_inference/cache_aware_rnnt.yaml#L106-L113)). NeMo's library defaults differ (alpha 0.33, word aggregation by minimum); the plugin follows the streaming configuration |
| Word confidence | Released | The mean of the word's label confidences, the streaming configuration's `aggregation: mean` |
| Word times | Released | Each label carries the encoder frame that emitted it. A word's start and end are its first and last label's frame times 80 ms, the encoder frame duration. Before grouping words, the session moves the frames of punctuation and special-token labels as NeMo's word timestamps do; times are never clipped |
| End of utterance | Measured | The plugin's reading of the Riva API's `EndpointingConfig` window: `stop_history` is converted to `T` encoder frames of 80 ms. At the end of each regular unit, an utterance ends when at least 98 % of the last `T` frames emitted no counted label, at least `T` frames passed since the last end the model emitted (or the stream's start), and a counted label arrived since then; the final-tail unit never ends one. Punctuation labels other than opening marks are not counted. The Riva API's proto comment states the condition as a fraction of non-blank output and gives no value; the blank-fraction reading and 0.98 come from the NIM 1.5.1 black-box run (2026-12-13). Only an end the model emits resets the window. At lookahead 1 (160 ms), on 63 runs whose finals separate windowing and transcript policies, the server's finals split as the NIM's did on 43 ([evidence](evidence.md#v020rc2-on-an-a40), [manual](manual.md#limits-and-the-support-boundary)) |
| Encoder and decoder state at an utterance boundary | Released | Kept, as in NeMo's streaming pipeline; an utterance boundary resets neither |

## NIM ASR and the Riva API

`vllm-riva-frontend` serves the Riva API in the same process as vLLM core and calls this plugin's
session factory for streams. Rows compare with the NIM 1.5.1 black-box run (2026-12-13) of
`nvcr.io/nim/nvidia/nemotron-asr-streaming:1.5.1` (INT8, lookahead 1) unless the row says
otherwise.

| Feature | Status | Detail |
| --- | --- | --- |
| gRPC `Recognize` | Measured (historical path) | On plugin `5f1ca15` (historical, before input-driven cores), when `Recognize` ran through core's transcription service, transcripts equal core's whole-file route at matched `en-US` settings on eight AMI clips ([evidence](evidence.md#tier-1-and-the-stage-2-recognize-round-on-plugin-5f1ca15)). `Recognize` now runs through the session factory's `transcribe_file`. On the release core, tiers 3 and 4 measured `transcribe_file` through the frontend's HTTP file route ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)); no GPU round has sent gRPC `Recognize` through it |
| gRPC `StreamingRecognize`, final transcript | Measured | On the release core, the v0.2.0rc2 round replayed the Speech NIM 1.5.1 probes over gRPC `StreamingRecognize` at 160 ms, 143 runs ending OK ([evidence](evidence.md#v020rc2-on-an-a40)); historically, the `5f1ca15` record above, eight paced sessions |
| `Recognize` with endpointing | Refused | The frontend refuses any non-zero `endpointing_config` field. The 2026-12-13 NIM run did not send `Recognize` with endpointing, so the NIM's behaviour there is unmeasured |
| Interim cadence | Released | One interim per unit (160 ms at lookahead 1) once an utterance has text, changed or not, as the NIM sends |
| Leading space on later finals | Released | Finals after a stream's first begin with a space, except before a Han, Hiragana or Katakana first word, so finals concatenate into the stream transcript, as the NIM sends. A per-stream session option, `leading_space`, default on |
| Session factory conformance | Measured | Seam conformance suite of frontend `v0.5.0rc1`: 94 passed on plugin `v0.2.0rc1` and again on `v0.2.0rc2` and `v0.2.0rc3` with the release core, none skipped or failed ([evidence](evidence.md#tier-1-on-plugin-v020rc1-with-frontend-v050rc1); [evidence](evidence.md#v020rc3-on-an-a40); [evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)) |
| Locale | Supported | `en-US` and the card's other locales select rows of the card's locale table; the locale changes transcripts |
| Utterance finals (`is_final` per utterance) | Released | Model-derived (see End of utterance above) or forced by the client. A forced end pads the remaining audio to a full unit and keeps only labels emitted before the end of the real audio. An empty forced utterance sends no final. Every stream ends with one terminal final, empty when no text remains, as the NIM does. Finals are never revised |
| Word time offsets (`WordInfo.start_time`, `end_time`) | Released | From label frames (see Word times above). The words, joined, equal the transcript with whitespace removed. After a forced end the NIM's times run one frame (80 ms) later; the plugin keeps real-audio time |
| Word confidence (`WordInfo.confidence`) | Released | Sent on finals only, when the client requests word time offsets |
| Alternative-level `confidence` | Released | 1.0 on a non-empty final and on interim results, 0.0 on an empty final, as the NIM sends |
| Word data on interim results | Released | None, as the NIM sends |
| `stability` on interim results | Released | Unset (0.0 on the wire), as the NIM sends |
| Punctuation cleanup | Released | On `StreamingRecognize` and the Realtime WebSocket, the frontend turns it on. It removes leading punctuation and collapses a run of punctuation labels, including a run separated by a space, within one utterance. With `enable_automatic_punctuation` false (the proto default), marks are removed and text is lowercased, as the NIM does |
| Text rules on finals and interims | Measured | No report begins with punctuation; a run of marks separated only by spaces keeps one; no text holds two consecutive spaces; no final ends with a space; no leading space precedes a Han, Hiragana or Katakana first word. Against NIM 1.5.1 recordings at lookahead 1: fed the NeMo reference's labels, the session produced the NIM's finals on 102 of 102 gated runs, after substituting words where NeMo and the NIM transcribe differently (30 runs byte-equal without substitution); on all 128 served runs whose labels equal the NeMo reference's, the server's finals equalled the session's raw (unsubstituted) finals byte for byte ([evidence](evidence.md#v020rc2-on-an-a40), [manual](manual.md#transcript-differences-from-the-speech-nim)) |
| Sentence marks | Differs | The NIM ends a final that closes 8 or more frames after its last word with a mark (129 of 133 such finals). The model emits a sentence's closing mark with the next word or at the end of the audio, so a plugin final often lacks the closing mark the NIM's has. The plugin writes no mark that no label carries ([manual](manual.md#transcript-differences-from-the-speech-nim)) |
| Letter case | Differs | The NIM capitalises some words that the model does not, such as the word after a forced end of utterance ([manual](manual.md#transcript-differences-from-the-speech-nim)) |
| Forced end inside a word | Differs | The NIM drops the content up to the next word boundary; the plugin keeps every label before the forced boundary ([manual](manual.md#transcript-differences-from-the-speech-nim)) |
| Inverse text normalisation (`verbatim_transcripts=false`) | Differs | The NIM normalises (for example `$20`); the frontend accepts the field and the transcript does not change ([manual](manual.md#transcript-differences-from-the-speech-nim)) |
| Endpointing parameters | Released | `stop_history` is rounded to the nearest 80 ms frame, halves up; from 5160 ms (more than 64 frames) it is refused. A negative or fractional value is refused. `stop_threshold`, `start_history`, `start_threshold`, `stop_history_eou` and `stop_threshold_eou` are accepted and ignored, as the NIM does |
| Riva Realtime WebSocket (`/plugins/riva/v1/realtime?intent=transcription`) | Measured | At lookahead 1, 155 probes recorded from the NIM 1.5.1 replayed through the frontend all ended OK with the expected response structure, and the WebSocket and gRPC routes gave equal results on 140 of 140 runs ([evidence](evidence.md#v020rc2-on-an-a40)). The tier rounds do not cover this route |
| Realtime `commit` | Released | The NIM transcribes only after the first `input_audio_buffer.commit`; the frontend holds audio until then, up to a configurable bound. Per-utterance `completed` events, then one cumulative `completed` with `is_last_result` |

## OpenAI audio API

The plugin serves vLLM core's `/v1/realtime` directly, with no frontend
([manual, Clients](manual.md#clients)). The model refuses core's `POST /v1/audio/transcriptions`
on every core in v0.2.0rc1 to v0.2.0rc3. The rows marked historical describe that route under plugin
releases before v0.2.0rc1, on cores before input-driven streams.

| Feature | Status | Detail |
| --- | --- | --- |
| `POST /v1/audio/transcriptions`, `json` response | Historical (before v0.2.0rc1) | `model`, `file` and optional `language`, which maps to a locale of the card's table. `vllm_xargs={"locale": "en-GB"}` names an exact locale |
| `language` with several locales, such as `zh` | Historical (before v0.2.0rc1): refused | Unless `language_locales` in `--hf-overrides` names its locale |
| `response_format=verbose_json`, `timestamp_granularities` | Historical (before v0.2.0rc1): refused | By core: no segment or word timestamps on this route |
| Translation, `prompt`, hotwords, target language | Historical (before v0.2.0rc1): refused | HTTP 400 |
| `use_beam_search`, `max_completion_tokens` | Historical (before v0.2.0rc1): refused | On a core with vllm#67151; without it, the guards are inactive ([manual, Limits](manual.md#limits-and-the-support-boundary)) |
| Confidence in `logprobs` or `avg_logprob` | Not supported | A logprob is the log probability of the emitted token. The plugin never sends its entropy confidence in a logprob field |
| `/v1/realtime` (vLLM's realtime protocol) | Supported | Client-delimited input: `input_audio_buffer.commit` starts the stream and `commit` with `"final": true` ends it. The server sends `transcription.delta` and one `transcription.done`, or, when generation fails, one `error` event with code `processing_error` and no `transcription.done` ([manual](manual.md#core-v1realtime)) |
| File transcription on core's route | Refused | The model refuses core's `POST /v1/audio/transcriptions` on every core: its `get_generation_prompt` raises for every file request. Lifting the refusal needs core's exact-sample split and a plugin release that uses it. The frontend serves files instead. `vllm-riva-frontend` serves `Recognize` and `POST /plugins/riva/v1/audio/transcriptions` by streaming the whole file through the session factory. A file decodes one unit per engine step, so its latency grows with its length, and it adds steps that can raise the final latency of concurrent streams; numbers are pending. On that path `verbose_json` reports `avg_logprob` 0.0, `temperature` 0.0, empty `tokens` and null `no_speech_prob`, and `seek` is the segment start in whole seconds, as core sends |
| Per-utterance finals, word times and confidence on `/v1/realtime` | Not supported | Core's route carries none of these fields; the Riva API above carries them |

## Merging with the offline plugin's notes

The offline plugin's README states its scope in two lists, Supported Configuration and Limitations.
Each item maps to a section here:

| Offline plugin item | Section here |
| --- | --- |
| Complete-audio transcription; `/v1/audio/transcriptions` | [OpenAI audio API](#openai-audio-api) |
| Transformers parity (tests) | [Model output](#model-output-nemo-speech-and-hugging-face-transformers) |
| Native cache-aware realtime streaming (unsupported there) | [Model output](#model-output-nemo-speech-and-hugging-face-transformers), [NIM ASR and the Riva API](#nim-asr-and-the-riva-api) |
| Confidence scoring (unsupported there) | Per-label and word confidence rows |
| Beam search, translation, prompts, hotwords (unsupported there) | Refused rows in [OpenAI audio API](#openai-audio-api) |

A merged document keeps one table per reference system and adds a column for each plugin.

## Future roadmap

| Deferred item | Trigger | Shape |
| --- | --- | --- |
| Later NIM release | NVIDIA publishes a NIM after 1.5.1 for this model | Rerun the black-box comparison and update the Measured and Differs rows |
| Measured rows for released behaviour | An A40 round measures a Released row against the NIM | Move the row to Measured or Differs with its evidence link |
| Direct Transformers comparison | A Transformers release serves this card's streaming model, or a complete-file comparison is wanted for this plugin | One fp32 run on the public AMI clips, recorded in [evidence](evidence.md) |
| Merge with the offline plugin's notes | Both maintainers agree on a home for the document | One table per reference system, one column per plugin |
| Inverse text normalisation | Inverse text normalisation is put in scope after v0.2.0rc2 | The stack applies NeMo text processing when `verbatim_transcripts` is false; the row moves to Measured |
| Bitwise batch invariance by default | A served-latency measurement of `VLLM_BATCH_INVARIANT=1` | Record its cost and decide whether to recommend it |
| CPU serving with the compiled encoder | CPU becomes a supported target. Today, on CPU the default `dense-graphed` encoder fails at warm-up once a batch reaches PyTorch's NNPACK batch threshold, which the plugin's CPU tests avoid (`_no_nnpack` in `tests/registration/test_execution_memory.py`); GPUs do not use NNPACK | A supported encoder arm or batch cap on CPU, with a CPU warm-up test |
