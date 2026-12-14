# Compatibility

This document states how the plugin's output and served APIs compare with four reference
systems: NeMo Speech, NVIDIA NIM ASR with its Riva API, Hugging Face Transformers, and the OpenAI
audio API. It is a living record. Each row carries one status:

| Status | Meaning |
| --- | --- |
| Measured | An [evidence](evidence.md) record shows it; the row links that record |
| In the port | Designed and implemented on the input-driven port (`feat/input-driven-port-20261212` and its branches); not released and not yet measured end to end |
| Supported | Served by the released plugin or by core, and covered by the [manual](manual.md) |
| Target | The intended behaviour, taken from public NVIDIA documentation; a black-box NIM run must confirm it before the plugin claims parity |
| Refused | The plugin or core rejects the request by name |
| Not supported | Not served; no refusal is promised |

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
| OpenAI audio API | `POST /v1/audio/transcriptions` request and response shape | vLLM core's routes, which this plugin serves without a frontend |

## Model output: NeMo Speech and Hugging Face Transformers

| Behaviour | Status | Detail |
| --- | --- | --- |
| Whole-file and streamed transcripts are equal | Measured | At 80, 160, 320, 560 and 1120 ms, on eight public AMI clips (20.16 to 427.84 s), each file's transcript equals the final transcript of a `/v1/realtime` session streaming the same audio ([evidence](evidence.md#tier-3-with-the-offline-plugin-on-plugin-964867d)) |
| Transcripts equal the offline plugin's | Measured | At lookahead 3 (320 ms), all seven clips within the offline plugin's 399.93 s limit are equal; at lookahead 6 and 13 likewise. At lookahead 0 (80 ms), five of seven are equal ([evidence](evidence.md#tier-3-with-the-offline-plugin-on-plugin-964867d)) |
| Transcripts equal Transformers | Not measured by this plugin | The offline plugin's test suite includes a Transformers parity test ([its README, Tests](https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin#tests)). This plugin has no direct comparison with Transformers |
| Both plugins installed together | Supported | This plugin registers `Nemotron3_5AsrStreamingForRNNT` and never writes the card's `Nemotron3_5AsrForRNNT` key ([manual](manual.md#what-the-plugin-is)) |
| Lookahead | Supported, server-wide | A server serves one lookahead; clients cannot select one ([manual](manual.md#limits-and-the-support-boundary)) |
| Per-label confidence | In the port | NeMo's entropy confidence: Tsallis entropy, alpha 0.5, exponential normalization, computed in fp32 over the whole output distribution including blank. These are the settings of NeMo's cache-aware streaming inference configuration ([`cache_aware_rnnt.yaml`](https://github.com/NVIDIA-NeMo/Speech/blob/34ab25ab6b8f204c93ca89a0517b5c14d40a6a42/examples/asr/conf/asr_streaming_inference/cache_aware_rnnt.yaml#L106-L113)). NeMo's library defaults differ (alpha 0.33, word aggregation by minimum); the plugin follows the streaming configuration |
| Word confidence | In the port | The mean of the word's label confidences, the streaming configuration's `aggregation: mean` |
| Word times | In the port | Each label carries the encoder frame that emitted it. A word's start and end are its first and last label's frame times 80 ms, the encoder frame duration. Times are never shifted or clipped after the model step |
| End of utterance | In the port | The window rule of the Riva API's `EndpointingConfig`: an utterance ends when the trailing `stop_history` window holds at least 98% blank frames and a label arrived since the last end. The window resets at each end. It matched the NIM's utterance boundaries in 42 of the 63 test streams where candidate rules disagree, in the NIM 1.5.1 black-box run (2026-12-13) |
| Encoder and decoder state at an utterance boundary | In the port | Kept, as in NeMo's streaming pipeline; an utterance boundary resets neither |

## NIM ASR and the Riva API

`vllm-riva-frontend` serves the Riva API in the same process as vLLM core and calls this plugin's
session factory for streams. Rows marked In the port follow the NIM 1.5.1 black-box run (2026-12-13) of
`nvcr.io/nim/nvidia/nemotron-asr-streaming:1.5.1` (INT8, lookahead 1) unless the row says
otherwise. Rows marked Target await a later run.

| Feature | Status | Detail |
| --- | --- | --- |
| gRPC `Recognize` | Measured | Transcripts equal core's whole-file route at matched `en-US` settings on eight AMI clips ([evidence](evidence.md#tier-1-and-the-stage-2-recognize-round-on-plugin-5f1ca15)) |
| gRPC `StreamingRecognize`, final transcript | Measured | Same record; eight paced sessions |
| `Recognize` with endpointing | Differs | On input-driven cores the frontend serves `Recognize` through the streaming path and refuses any non-zero `endpointing_config` field. The 2026-12-13 NIM run did not send `Recognize` with endpointing, so the NIM's behaviour there is unmeasured |
| Interim cadence | In the port | One interim per 160 ms unit once an utterance has text, changed or not, as the NIM sends |
| Leading space on later finals | In the port | Finals after a stream's first begin with a space, so finals concatenate into the stream transcript, as the NIM sends. A per-stream session option, `leading_space`, default on |
| Session factory conformance | Measured | Frontend seam conformance suite `v0.4.0b4`, 76 passed ([evidence](evidence.md#tier-1-and-the-stage-2-recognize-round-on-plugin-5f1ca15)) |
| Locale | Supported | `en-US` and the card's other locales select rows of the card's locale table; the locale changes transcripts |
| Utterance finals (`is_final` per utterance) | In the port | Model-derived (see End of utterance above) or forced by the client. A forced end pads the remaining audio to a full unit and keeps only labels emitted before the end of the real audio. An empty forced utterance sends no final. Every stream ends with one terminal final, empty when no text remains, as the NIM does. Finals are never revised |
| Word time offsets (`WordInfo.start_time`, `end_time`) | In the port | From label frames (see Word times above). The words, joined, equal the transcript with whitespace removed. 98% of word starts and 99% of ends fall within one frame of the NIM's. After a forced end the NIM's times run one frame (80 ms) later; the plugin keeps real-audio time |
| Word confidence (`WordInfo.confidence`) | In the port | Sent on finals only, when the client requests word time offsets |
| Alternative-level `confidence` | In the port | 1.0 on a non-empty final and on interim results, 0.0 on an empty final, as the NIM sends |
| Word data on interim results | In the port | None, as the NIM sends |
| `stability` on interim results | In the port | Unset (0.0 on the wire), as the NIM sends |
| Punctuation cleanup | In the port | The frontend turns it on. It removes leading punctuation and collapses a run of punctuation labels, including a run separated by a space, within one utterance. With `enable_automatic_punctuation` false (the proto default), marks are removed and text is lowercased, as the NIM does |
| Whitespace before a punctuation mark | Target | Transcript text keeps the tokenizer's spacing; words drop the space. The 2026-12-13 run emitted no such pattern |
| Endpointing parameters | In the port | `stop_history` is rounded to the nearest 80 ms frame, halves up; from 5160 ms (more than 64 frames) it is refused. A negative or fractional value is refused. `stop_threshold`, `start_history`, `start_threshold`, `stop_history_eou` and `stop_threshold_eou` are accepted and ignored, as the NIM does |
| Riva Realtime WebSocket (`/plugins/riva/v1/realtime?intent=transcription`) | Not measured | Follows the NIM Realtime reference only. No stage 2 record exists ([manual](manual.md#limits-and-the-support-boundary)) |
| Realtime `commit` | In the port | The NIM transcribes only after the first `input_audio_buffer.commit`; the frontend holds audio until then (30 s bound). Per-utterance `completed` events, then one cumulative `completed` with `is_last_result` |

## OpenAI audio API

The plugin serves vLLM core's OpenAI-compatible routes directly, with no frontend
([manual, Clients](manual.md#clients)).

| Feature | Status | Detail |
| --- | --- | --- |
| `POST /v1/audio/transcriptions`, `json` response | Supported | `model`, `file` and optional `language`, which maps to a locale of the card's table. `vllm_xargs={"locale": "en-GB"}` names an exact locale |
| `language` with several locales, such as `zh` | Refused | Unless `language_locales` in `--hf-overrides` names its locale |
| `response_format=verbose_json`, `timestamp_granularities` | Refused by core | No segment or word timestamps on this route |
| Translation, `prompt`, hotwords, target language | Refused | HTTP 400 |
| `use_beam_search`, `max_completion_tokens` | Refused on a core with vllm#67151 | Without it, the guards are inactive ([manual, Limits](manual.md#limits-and-the-support-boundary)) |
| `logprobs`, `avg_logprob` | Not a confidence | A logprob is the log probability of the emitted token. The plugin never sends its entropy confidence in a logprob field |
| `/v1/realtime` (vLLM's realtime protocol) | Supported | Client-delimited input: `input_audio_buffer.commit` starts the stream and `commit` with `"final": true` ends it. The server sends `transcription.delta` and one `transcription.done` ([manual](manual.md#core-v1realtime)) |
| File transcription on input-driven cores | Refused on core's route; served by the frontend | On a core with input-driven streams, core's `POST /v1/audio/transcriptions` refuses this model until core can split a file at exact sample boundaries. `vllm-riva-frontend` serves `Recognize` and `POST /plugins/riva/v1/audio/transcriptions` by streaming the whole file through the session factory. A file decodes one unit per engine step, so its latency grows with its length, and it adds steps that can raise the final latency of concurrent streams; numbers are pending. On that path `verbose_json` reports `avg_logprob` 0.0, `temperature` 0.0, empty `tokens` and null `no_speech_prob`, and `seek` is the segment start in whole seconds, as core sends |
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
| Black-box NIM run | The NIM image is served on a GPU next to this plugin | Replace each Target row with Measured or a change of behaviour, citing the run's record in [evidence](evidence.md) |
| Measured rows for the port | The input-driven port is released and its A40 round passes | Move In the port rows to Measured with their evidence links |
| Direct Transformers comparison | A Transformers release serves this card's streaming model, or a complete-file comparison is wanted for this plugin | One fp32 run on the public AMI clips, recorded in [evidence](evidence.md) |
| Merge with the offline plugin's notes | Both maintainers agree on a home for the document | One table per reference system, one column per plugin |
| Riva Realtime WebSocket | A stage 2 round covers the route | A Measured row with its record |
