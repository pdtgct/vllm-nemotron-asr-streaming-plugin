# vllm-nemotron-asr-streaming

An out-of-tree vLLM plugin for cache-aware streaming Nemotron ASR. One `vllm serve` process serves
the published
[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
card, unmodified, and transcribes live audio streams and audio files.

Thanks to Sohaib Ahmad, who added offline transcription of this model to vLLM: a client uploads a
finished audio file and receives its transcript. Both
[vllm#59827](https://github.com/vllm-project/vllm/pull/59827), merged upstream, and the plugin
[`Sohaib-Ahmed21/vllm-nemotron-asr-plugin`](https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin)
serve it on `/v1/audio/transcriptions`. For offline transcription on released vLLM, start with that
plugin. It is also this project's independent reference for file transcripts
([how the two plugins relate](#relation-to-complete-audio-transcription-in-vllm)).

This plugin adds live streaming: a client sends audio while it is being recorded and receives text
before the recording ends. With the
[`vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend) plugin installed, the same server
also accepts NVIDIA Riva clients and transcribes files while it serves live streams.

| Audio | Endpoint | Protocol | Needs `vllm-riva-frontend` |
| --- | --- | --- | --- |
| Live | `/v1/realtime` | WebSocket, vLLM's realtime protocol | no |
| Live | `/plugins/riva/v1/realtime` | WebSocket, Riva Realtime | yes |
| Live | `StreamingRecognize` | gRPC, Riva, on the frontend's gRPC port | yes |
| File | `/plugins/riva/v1/audio/transcriptions` | HTTP `POST`, in the format of vLLM's `/v1/audio/transcriptions` | yes |
| File | `Recognize` | gRPC, Riva, on the frontend's gRPC port | yes |

This plugin refuses files on vLLM's own `/v1/audio/transcriptions`; send them to one of the two file
endpoints above.

The model keeps its encoder caches and RNN-T decoder state in one page of a state group that the
engine allocates per request. A stream's state persists between engine steps for as long as the
client sends audio. No released vLLM provides the interfaces the plugin needs. The plugin runs on
the release core described below, a build of RFC 1's state layer with input-driven streams. On a
build without the state layer or vllm#67583's model-state hooks, `register()` fails with a message
that names what is missing. `register()` does not refuse the earlier stage 1 and stage 2 builds,
which have both but no input-driven streams, by name, and v0.2.0rc4 is not supported on them.

## Relation to complete-audio transcription in vLLM

Sohaib Ahmad's [vllm#59827](https://github.com/vllm-project/vllm/pull/59827), "[Model] Add Nemotron
3.5 ASR transcription support", merged on 2026-10-05. It adds complete-audio transcription, that is,
offline transcription of a whole file, for this checkpoint on `/v1/audio/transcriptions`, and its
description puts native cache-aware realtime streaming out of scope. He also publishes the
out-of-tree plugin
[`Sohaib-Ahmed21/vllm-nemotron-asr-plugin`](https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin)
for complete-audio transcription on released vLLM.

This plugin adds streaming. The engine manages each streaming session's state from chunk to chunk.
Complete files go through a frontend, which streams each file through the same stateful path
([What you can serve](#what-you-can-serve)).

The Hub card names the architecture `Nemotron3_5AsrForRNNT`, which is the offline plugin's key. This
plugin registers `Nemotron3_5AsrStreamingForRNNT` and never writes the card's key, so you can install
both plugins together. The [high-level design](docs/high-level-design.md) compares the two.

## A second model on the same design

[`vllm-parakeet-unified-plugin`](https://github.com/pdtgct/vllm-parakeet-unified-plugin) serves NVIDIA's
English [`nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b)
on the same vLLM build and frontend. It is a separate package that depends on this one and reuses
its RNN-T decoder, state layer and session code. The two models keep different state:

| | Nemotron 3.5 ASR streaming (this plugin) | Parakeet Unified |
| --- | --- | --- |
| Streaming method | cache-aware: the encoder processes each chunk once | buffered: the encoder runs again over a window of recent audio for each chunk |
| State kept for each stream | encoder attention and convolution caches, RNN-T decoder state | the audio window, RNN-T decoder state |
| End of utterance | endpointing, one final per utterance | none, one final when the stream ends |
| Start here | [quick start](docs/quickstart.md) | [quick start](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/quickstart.md) |

## Contribution in progress

Three RFCs propose the interfaces this plugin needs to vLLM. All three RFCs are open and under
review. vllm#65546 is merged upstream at `33d6db79bc`; every other pull request listed is open and
not merged.

| RFC | Proposal | Pull requests |
| --- | --- | --- |
| RFC 1, [vllm#65543](https://github.com/vllm-project/vllm/issues/65543) | persistent state as a state layer | the state-layer implementation, `pdtgct/vllm` branch `pstate-impl-20261122`; [#67583](https://github.com/vllm-project/vllm/pull/67583) (model-state hooks); the drafts the state layer replaces, [vllm#67374](https://github.com/vllm-project/vllm/pull/67374) and [#67375](https://github.com/vllm-project/vllm/pull/67375), which this plugin does not support. Speech-to-text fixes [#67144](https://github.com/vllm-project/vllm/pull/67144) and [#67151](https://github.com/vllm-project/vllm/pull/67151), in neither stage 1 nor stage 2; the model refuses core's transcription route on every core, so they do not affect this release |
| RFC 2, [vllm#65545](https://github.com/vllm-project/vllm/issues/65545) | endpoint plugin lifecycle | [vllm#65546](https://github.com/vllm-project/vllm/pull/65546), [#67294](https://github.com/vllm-project/vllm/pull/67294) |
| RFC 3, [vllm-omni#9848](https://github.com/vllm-project/vllm-omni/issues/9848) | vLLM-Omni on Model Runner V2 | [vllm#65549](https://github.com/vllm-project/vllm/pull/65549), [vllm-omni#9849](https://github.com/vllm-project/vllm-omni/pull/9849) |

The builds below, the release core, stage 1 and stage 2, are defined on `pdtgct/vllm`. None
includes RFC 3.

## Builds

**The current release.** Plugin v0.2.0rc4 runs on the release core, `pdtgct/vllm` branch `stage2-d4-token-values-20261214` at
`fab1cba8362a36f888c1fccd2c4e9f6c5b881782`. That core is RFC 1 persistent state, plus
input-driven streams (D4), plus `token_values`
([vllm#74077](https://github.com/vllm-project/vllm/pull/74077)), plus RFC 2. It is built on the
same upstream commit, `842f74fa8dff2c6792bd68b021c92d8fbf2b93bc`, as the builds below, so it
installs over the same precompiled wheel. The release pairs with
`vllm-riva-frontend` v0.5.0rc2 (commit `1f7a89a87dddef521c83a50e36fd95c755414109`). The previous
release, v0.2.0rc3, and v0.2.0rc2 before it were released with frontend v0.5.0rc1 on the same core.
v0.1.0b2 paired with
frontend v0.4.0b3 and ran on the state-pool build. The stage 1 and stage 2 builds below are the earlier
builds that most recorded measurements ran on; the evidence document marks each record with its
build. One A40 round ran v0.2.0rc2's code on the release core
([evidence](docs/evidence.md#v020rc2-on-an-a40)), and a later A40 round ran the acceptance tiers there:
tier 1 is achieved, tiers 2 and 5 are partly achieved, tier 3 is not met and tier 4 is
inconclusive ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).
Three A40 rounds on 2026-12-23 and 2026-12-24 (UTC) ran
v0.2.0rc3's package code or, in the first, that code before one startup-check change ([evidence](docs/evidence.md#v020rc3-on-an-a40)):
they compared the FP16 encoder with FP32 and tested isolation, recovery and starts, and ran no GPU acceptance
tier. Three later A40 rounds ran builds with the FP16 encoder state that v0.2.0rc4 stores by default
([evidence](docs/evidence.md#fp16-encoder-state-on-an-a40)), again with no acceptance tier. v0.2.0rc4's package code
also served three short clips through frontend v0.5.0rc2 on an A40, a check that the pair works and not an acceptance tier ([evidence](docs/evidence.md#v020rc4-with-frontend-v050rc2)).
Earlier pre-release plugin builds also ran on it: `5b582ed` for the default encoder arm
([evidence](docs/evidence.md#default-encoder-arm-on-an-a40)) and the cuDNN precision round
([evidence](docs/evidence.md#cudnn-fp32-precision-and-repeatability-on-an-a40)), and `83a24c9` for the
IEEE FP32 label and confidence comparison
([evidence](docs/evidence.md#labels-against-nemos-cache-aware-inference-pipeline)).

Stage 1 and stage 2 are the earlier build targets. Stage 1 is `pdtgct/vllm` at `9503e3b878`
(branch `pstate-impl-20261122`) alone, called the target core: RFC 1's state layer with
vllm#67583's model-state hooks and the state-group layout accessor
`ModelState.state_group_layouts`, without input-driven streams. Stage 2 adds RFC 2 to it. Neither
carries input-driven streams, so v0.2.0rc4 is not supported on stage 1 or stage 2; `register()`
does not refuse them by name
([manual, Mismatched vLLM builds](docs/manual.md#mismatched-vllm-builds)). Most records in the
evidence document were measured on them with earlier plugin revisions.

Stage 2 adds a frontend. It is stage 1 plus RFC 2 (#65546 and #67294, the endpoint plugin
lifecycle) and a frontend endpoint plugin. The stage 2 build is `pdtgct/vllm` at `bd06e77e05`
(branch `stage2-build-20261208`): stage 1 plus vllm#65546 as merged upstream (`33d6db79bc`) and
vllm#67294's own changes, without #67294's `/health_generate` changes, which need upstream code
newer than the base. It installs over the same precompiled wheel as stage 1 and carries neither
vllm#67144 nor #67151.

The session factory, through which a frontend serves streams, runs each session as one
`AsyncLLM.generate` task with an input generator on core's input-driven stream. It
is paired with `vllm-riva-frontend` v0.5.0rc2 (`1f7a89a`), the current compatibility pin, which
keeps the session protocol of v0.5.0rc1 (`6cd0a5c`). Tier 1 passed for v0.2.0rc4 with v0.5.0rc2 on the
release core, with nothing skipped ([evidence](docs/evidence.md#v020rc4-with-frontend-v050rc2)). Before that, tier 1, the CPU run of the frontend's seam conformance suite, qualified the factory
for plugin v0.2.0rc1 with v0.5.0rc1
([evidence](docs/evidence.md#tier-1-on-plugin-v020rc1-with-frontend-v050rc1)), and tier 1 passed
again for v0.2.0rc2 with v0.5.0rc1 on the release core, with nothing skipped
([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). Tier 1 passed again for v0.2.0rc3 with v0.5.0rc1 on that core
([evidence](docs/evidence.md#v020rc3-on-an-a40)). Two A40 rounds ran v0.2.0rc2 with v0.5.0rc1: the first replayed recorded requests
([evidence](docs/evidence.md#v020rc2-on-an-a40)), the second ran the GPU tiers
([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). The
qualification before these, a tier 1 run against v0.4.0b4 and an A40 stage 2 round, both of
2026-12-08, for plugin `5f1ca15` on the stage 2 build, is historical, as are its GPU rounds
([evidence](docs/evidence.md#tier-1-and-the-stage-2-recognize-round-on-plugin-5f1ca15)).

Through the frontend, the historical round exercised gRPC `StreamingRecognize`, which uses the
factory, and gRPC `Recognize`, which then ran through the frontend's file path to core's
transcription service. `Recognize` now runs through the session factory's `transcribe_file`. The
v0.2.0rc2 round replayed a recorded set of requests over gRPC `StreamingRecognize` (143 runs) and
the Riva Realtime WebSocket (155 runs) at 160 ms, each run ending OK
([evidence](docs/evidence.md#v020rc2-on-an-a40)). The tiers round exercised the frontend's file route
and mixed concurrent traffic (streams beside a file request) at 320 ms
([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). gRPC `Recognize` through `transcribe_file` and shutdown with open streams have
no stage 2 record.

The [user manual](docs/manual.md#builds-and-compatibility) gives the stage 1 and stage 2 commits and how to
install them.

## What you can serve

Without a frontend, core's own routes serve the model: live streams on `/v1/realtime`. The model
refuses core's `POST /v1/audio/transcriptions` on every core; a frontend's file routes serve
complete files
([manual, Limits](docs/manual.md#limits-and-the-support-boundary)).

The [`vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend) plugin serves Riva gRPC
`StreamingRecognize` and `Recognize`, the Riva Realtime WebSocket, and a file route,
`POST /plugins/riva/v1/audio/transcriptions`, in the same `vllm serve` process, so Riva clients can
send both streaming audio and whole files. On the release core, its streaming routes and its file
routes use this plugin's session factory, the file routes through `transcribe_file`.

The [user manual's Clients section](docs/manual.md#clients) documents core-route clients and stage 2 setup.
[Compatibility](docs/compatibility.md) compares the plugin with NeMo Speech, NIM ASR and the Riva API,
Hugging Face Transformers and the OpenAI audio API.

## Quick start

The [quick start](docs/quickstart.md) installs the release core and the plugin, serves the model
and checks that the server answers.

## Serve

This command serves the checkpoint's default lookahead with the default segment arms (the encoder
and decoder execution variants):

<!-- @spec REG-ENG-007 -->
```bash
vllm serve nvidia/nemotron-3.5-asr-streaming-0.6b \
    --dtype float32 \
    --config-format nemotron_asr_streaming \
    --tokenizer-mode nemotron_asr_streaming \
    --max-num-seqs 64 \
    --max-model-len 77000
```

- The command sets no runner flag and no scheduling flag. On the release core, an unset
  `--async-scheduling` means asynchronous scheduling, and an unset runner flag resolves to
  `cudagraph_mode` NONE for this model, with the same segment-graph entries as the hook
  configuration (`-cc.cudagraph_mode none -cc.mode none`, REG-ENG-012). Core then captures the
  model's graphs through vllm#67583's capture hook. `--enforce-eager` is a reference configuration,
  not a default: it runs the model's own capture path, and the
  [user manual's Serving configurations](docs/manual.md#serving-configurations) says how to select
  it.
- The encoder computes at FP16 and stores its attention and convolution state at FP16 (v0.2.0rc3
  stores that state at FP32); the rest of the model runs at FP32. No
  acceptance tier covers the FP16 encoder yet. Every tier result and figure in this README,
  including those given for "this command" or "the serve command above", was measured with the
  encoder at FP32. To serve that way, add
  `--hf-overrides '{"experimental_encoder_compute_dtype": "float32"}'`
  ([manual](docs/manual.md#encoder-precision)).
- On the release core, where this command runs the compiled `dense-graphed` encoder with chunked
  prefill off, tier 2's serving checks passed at 80, 160 and 320 ms, and tier 4 (mixed load) at
  320 ms is inconclusive with five of the ten blocks its rule needs
  ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)); the v0.2.0rc2 round ran its engine arguments at 160 ms
  ([evidence](docs/evidence.md#v020rc2-on-an-a40)). The other tier records are historical, from
  the target core (stage 1, `pdtgct/vllm` @ `9503e3b878`) with earlier plugin revisions, the
  `eager-graphed` encoder (the default before v0.2.0rc2) and chunked prefill on, which the release
  core refuses: tier 2's serving checks passed for this command (plugin `4dbbc2c`) at 80, 160, 320,
  560 and 1120 ms with `--max-num-seqs 64`, every final transcript of 200 utterances equal to that
  of the `--enforce-eager --no-async-scheduling` server of the same chunk size
  ([evidence](docs/evidence.md#second-round-split-limit-and-plain-default)). At 320 ms and 64 rows,
  at the default encoder capture sizes (plugin `3998510`), it was ready in 35.5 s, retained 962 MiB
  of segment graphs, left 40.70 GiB of available KV cache and gave the same transcripts as the
  encoder captured at every count
  ([evidence](docs/evidence.md#encoder-capture-sizes-on-the-target-core)); the `--enforce-eager`
  server, which captured every count, left 37.86 GiB and retained 2,404 MiB
  ([evidence](docs/evidence.md#segment-graph-memory-and---max-num-seqs-on-the-target-core)). On
  that core, chunked prefill on and off gave equal transcripts, and chunked prefill on left
  13.67 GiB more available KV cache memory under `--enforce-eager --no-async-scheduling`
  ([evidence](docs/evidence.md#chunked-prefill-on-and-off-on-the-target-core)) and 40.70 GiB
  against 26.55 GiB for the command as written
  ([evidence](docs/evidence.md#encoder-capture-sizes-on-the-target-core)).
- Transcripts are equal across runner modes and scheduling: asynchronous scheduling with
  `--enforce-eager` or with no runner flag matched the synchronous `--enforce-eager` server on 200
  utterances at each of the five chunk sizes on the target core
  ([evidence](docs/evidence.md#runner-mode-matrix-on-the-target-core)). No latency tier is met for
  either asynchronous form; the v0.2.0rc2 round measured the plain command's paced latency at
  160 ms outside any tier ([evidence](docs/evidence.md#v020rc2-on-an-a40)). To run the
  synchronous reference, add `--enforce-eager --no-async-scheduling`.
- The server fixes one lookahead at startup. The default is the checkpoint's: 3 (320 ms) on the
  published card. Chunked prefill is off for this model on the release core, and core refuses
  `--enable-chunked-prefill`. With chunked prefill off, core raises the token budget to at least
  `--max-model-len`. The
  [user manual's Serving configurations](docs/manual.md#serving-configurations) derives
  `--max-model-len` and core's token budget, and names the build each memory figure was measured
  on; none was measured with v0.2.0rc2's code, and only the compiled encoder's segment-graph memory
  was measured on the release core, on a pre-release build. On the release core `--max-model-len` bounds no
  stream's length, so any server, one that takes files through a frontend included, can run
  `--max-model-len 143`; that command is unmeasured on the release core
  ([user manual, Serving streams only](docs/manual.md#serving-streams-only)).
- The plugin turns vLLM's multimodal processor cache off for this model (`mm_processor_cache_gb`
  0), so `--mm-processor-cache-gb` has no effect; startup logs one INFO line saying so. The cache
  avoids processing a repeated multimodal item again, such as an image sent again in a chat, a
  purpose that does not apply to streaming audio, and for this plugin no processor or IPC reuse
  occurs. Core's default size is 4 GiB.
- The [user manual's Serving configurations](docs/manual.md#serving-configurations) explains each
  flag, other lookaheads, `--max-model-len` sizing, the memory cost of `--max-num-seqs`, the eager
  arms and the refused settings.
- Transaction graphs are opt-in. They start under this command's runner and scheduling settings at
  any of the five chunk sizes, and are measured at 80 and 160 ms only. Under these settings on one
  A40, their served transcripts equalled those of the same server without them at 32 and 64 sessions, with no fallback
  ([evidence](docs/evidence.md#the-transaction-graph-option-under-the-plain-serve-command)). Those
  runs used the `eager-graphed` encoder. With the default compiled encoder, transaction graphs are
  measured at 160 ms ([evidence](docs/evidence.md#v020rc2-on-an-a40)) and at 80 ms, where their
  served transcripts equalled those without them at 32 and 64 sessions ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). The
  [manual's Transaction graphs section](docs/manual.md#transaction-graphs-opt-in) gives their serve
  command and limits.

## Expected performance

Every result in this section was measured with the encoder at FP32, not at the FP16 default
([Encoder precision](docs/manual.md#encoder-precision)). The FP16 encoder's measurements at 160 ms are in the
[v0.2.0rc3 record](docs/evidence.md#v020rc3-on-an-a40), and those of its FP16 state in the
[FP16 encoder state record](docs/evidence.md#fp16-encoder-state-on-an-a40).

On the release core, under the serve command above, tier 2's serving checks passed at 80, 160 and
320 ms, and tier 4 (mixed load) at 320 ms is inconclusive with five of the ten blocks its rule needs
([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). With 32 paced `/v1/realtime` sessions at 320 ms on one
A40, final latency p50 was 79.0 to 83.4 ms and p95 104.9 to 108.8 ms over five passes, and TTFS p95
1,087.2 to 1,101.7 ms; one whole-file request in flight through the frontend raised the pooled p95
final latency by a factor of 1.057 (upper bound 1.069) ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). Historically, on the target core, tier 2 was met
at every chunk size for `--enforce-eager` and the hook configuration with chunked prefill off
([evidence](docs/evidence.md#tier-2-on-the-target-core)), and for the serve command above with
chunked prefill on and the `eager-graphed` encoder, tier 2's serving checks passed at every chunk
size at `--max-num-seqs 64`
([evidence](docs/evidence.md#second-round-split-limit-and-plain-default)). The v0.2.0rc2 round
measured paced latency on the release core at 160 ms outside any tier
([evidence](docs/evidence.md#v020rc2-on-an-a40)).
All figures below come from one serving run of an earlier release, `v0.1.0b2`, on the earlier state-pool build (`hook-build-20261114b`, which carried
the state pool and stream admission of vllm#67374 and #67375), on one NVIDIA A40 at FP32, at
320 ms, in the hook configuration with `--max-num-seqs 64` and the default segment arms, with
chunked prefill on, which that build's core turned on for the model
([evidence](docs/evidence.md#tier-2-on-the-state-pool-build)). They are a historical record for this
plugin; the release-core figures above are newer for latency at 320 ms. Other GPUs are unmeasured;
the v0.2.0rc2 round measured frontend traffic on the release core at 160 ms
([evidence](docs/evidence.md#v020rc2-on-an-a40)).

- Accuracy: 5,559 LibriSpeech `/v1/realtime` sessions at concurrency 32 all ended `stop`. WER was
  3.57 % on test-clean and 7.99 % on test-other. 640 test-clean sessions at concurrency 64 gave WER
  2.89 %. The server logged no preemption
  ([evidence](docs/evidence.md#tier-2-on-the-state-pool-build)).
- Final latency, from the client's final commit to `transcription.done`, with audio sent at
  real-time pace: p50 206 ms and p99 430 ms on test-clean at concurrency 32; p50 234 ms and p99
  499 ms at concurrency 64 ([evidence](docs/evidence.md#tier-2-on-the-state-pool-build)).
- Startup and memory: the server was ready 130.6 s after launch. Device memory in use peaked at
  16,445 MiB during startup, and 35.74 GiB remained for KV memory
  ([evidence](docs/evidence.md#tier-2-on-the-state-pool-build)).
- `--max-num-seqs` bounds concurrent streams and actively scheduled files. Segment-graph memory
  grows faster than linearly with it under `--enforce-eager`, where an unpublished A40 measurement put
  the capture peak at 18.3 GiB for 64 and 44.4 GiB of the card's 45 GiB for 128
  ([evidence](docs/evidence.md#unpublished-measurement-under---enforce-eager)). Under the serve
  command with the `eager-graphed` encoder (the default before v0.2.0rc2) at 320 ms on one A40 on
  the target core (historical), retained segment-graph memory grew about
  linearly, from 962 MiB at 64 rows to 6,232 MiB at 512, and the server was ready in 35.5, 45.6,
  92.2 and 183.4 s at 64, 128, 256 and 512 rows
  ([evidence](docs/evidence.md#encoder-capture-sizes-on-the-target-core)). With the encoder
  captured at every count (`encoder_capture_sizes` `"exact"`,
  [manual](docs/manual.md#encoder-capture-sizes)) it retained 1,544 to 11,170 MiB and was ready in
  76.0 to 1,938.4 s ([evidence](docs/evidence.md#second-round-split-limit-and-plain-default)). The
  startup log reports each capture's retained memory and capture time. The default compiled
  `dense-graphed` encoder adds the expected compile time: at `--max-num-seqs 64` on one A40 it was
  ready in 183 to 192 s against 15 to 23 s for `eager-graphed`
  ([evidence](docs/evidence.md#default-encoder-arm-on-an-a40)).
- Mixed load: a file decodes one unit per engine step, and its steps can raise the final latency
  of concurrent streams on the same server. On the release core at 320 ms, one 304.5 s file in
  flight through the frontend's file route raised the p95 final latency of 32 paced streams by a
  factor of 1.045 to 1.085 per block; tier 4 is inconclusive, with five of the ten blocks its rule
  needs ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). Other chunk sizes are
  unmeasured. On the
  target core (historical, core's file route) at 320 ms, with chunked prefill off, one 304.5 s file
  in flight changed the p95 final latency of 32 paced streams by a factor of 1.02 to 1.11 per
  block; tier 4 (mixed load) was not met
  ([evidence](docs/evidence.md#tier-4-at-320-ms-on-the-target-core)). On an earlier build, one
  293 s file in flight raised the p95 final latency of eight streams from 0.55 s to 3.64 s
  ([evidence](docs/evidence.md#historical-entries)).
- Transaction graphs are opt-in at every chunk size; they are measured at 80 and 160 ms only. They did not meet tier 5 on the state-pool
  build. On the target core (historical), 32 served sessions with the option on gave transcripts
  equal to the option off at 80 and at 160 ms. On the release core, under the serve command with
  the compiled encoder, their transcripts equalled the option off at 80 and 160 ms over 32 and 64
  sessions, and final latency p50 at 32 sessions was 75.2 against 113.3 ms at 80 ms and 58.2
  against 86.7 ms at 160 ms. That is tier 5's served comparison at those chunk sizes, with
  batch-invariant mode off; tier 5's other clauses and the batch-invariant mode were not run
  ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).

## Documentation

- [Quick start](docs/quickstart.md): install, serve and check a server.
- [User manual](docs/manual.md): builds, serving settings, clients, operations, troubleshooting
  and limits.
- [Evidence](docs/evidence.md): the acceptance tiers, every claim with its build and revisions,
  and the measured figures.
- [High-level design](docs/high-level-design.md), component designs and EARS specs in
  [`docs/intent/`](docs/intent/), and module names in
  [`docs/implementation-layout.md`](docs/implementation-layout.md).

## Install and test

A released vLLM does not contain the engine work this plugin needs. Before the plugin, install:

- **vLLM core with RFC 1 and RFC 2**: `pdtgct/vllm` at
  `fab1cba8362a36f888c1fccd2c4e9f6c5b881782`, the release core of [Builds](#builds). The
  [manual's Installation section](docs/manual.md#installation) gives the commands.
- **`vllm-riva-frontend` v0.5.0rc2**, commit
  `1f7a89a87dddef521c83a50e36fd95c755414109`: needed for the Riva routes and for this repository's
  session conformance tests. Core's `/v1/realtime` works without it. The
  [manual's Stage 2 section](docs/manual.md#stage-2-the-frontends-routes) gives the command.

To develop or test, install the package with its PEP 735 `test` dependency group. The group pins
`vllm-riva-frontend` and its conformance suite, `vllm-riva-frontend-dev`, at one commit of the frontend repository. The
`test` extra installs only pytest.

The pinned commit, `1f7a89a87dddef521c83a50e36fd95c755414109` (short form `1f7a89a`), is the frontend release tag
v0.5.0rc2, which opens streams by locale only and states the utterance finals protocol. The plugin–frontend protocol has no version
negotiation, so the two are released and qualified as a pair. An earlier frontend that reads the
factory's served cadences at startup, such as v0.4.0b1, fails its own startup against this plugin.
The pinned release's seam conformance suite follows the session design: the factory determines retirement from how the generation task ends; an end that does not establish retirement records a cleanup fault and closes admission.

```bash
# pip 25.1 or later
pip install -e . --group test
# or uv
uv sync --group test
```

Either command installs the two frontend distributions from the pinned commit as non-editable VCS
installs, as tier 1 requires.

Run the suite with `pytest`.

Unmarked tests need only this package. Tests marked `engine` need the release core's source tree on
`PYTHONPATH`, `gpu` tests need an installed engine on CUDA, and `card` tests need
`NEMOTRON_CARD_DIR` set to a local copy of the published card, which is never committed.

The tier 1 acceptance run executes the frontend conformance tests and the pin tests together, with
`NEMOTRON_CONFORMANCE_ACCEPTANCE=1`:

```bash
NEMOTRON_CONFORMANCE_ACCEPTANCE=1 PYTHONPATH=<release core vLLM tree> \
    python -m pytest -q -p no:cacheprovider \
    tests/session/test_frontend_conformance.py tests/session/test_conformance_pin.py
```

The run fails when either frontend distribution is an editable or local install, or came from a
commit other than the pinned one. Tier 1 is met only by a run in which no test fails, is skipped or is
expected to fail.

## Future roadmap

The [high-level design's Future roadmap](docs/high-level-design.md#future-roadmap) gives the
deferred items it carries with their trigger and shape. The items that change this README:

- **Measured figures with transaction graphs.** Expected performance cites release-core latency
  without transaction graphs and their served comparison. Trigger: tier 5 met on the release core.
  Shape: Expected performance cites that record.
- **Stage 2 routes without a record.** gRPC `Recognize` through `transcribe_file` and shutdown with
  open streams have no stage 2 record (the Riva Realtime WebSocket has one from the v0.2.0rc2
  round, and the frontend's file route and mixed concurrent traffic one from the tiers round).
  Trigger: a stage 2 round that covers them. Shape: the evidence records the round, and What you
  can serve cites it.
- **Tier 4 on the release core.** Five blocks at 320 ms gave a pooled p95 ratio of 1.057 (upper
  bound 1.069), and the rule needs ten. Trigger: a tier 4 round of at least ten blocks. Shape: the
  evidence records it, and Expected performance cites it.
- **Tier 3 on the release core.** The frontend file route's transcripts differ from the streamed
  transcripts on three of eight clips, in whitespace and punctuation at utterance boundaries.
  Trigger: a change to how `transcribe_file` joins finals, or a tier 3 rule that compares against
  the frontend's streaming transcript. Shape: the evidence records a tier 3 round, and What you
  can serve cites it.
- **`register()` refuses stage 1 and stage 2 cores by name.** Trigger: the next plugin release.
  Shape: a check in `engine_flags.CORE_CHECK_DEPENDENCIES` for `persistent_state_stream_mode`,
  with a test.
- **Latency tier for the serve command.** No latency tier is met for the plain default, which runs
  asynchronous scheduling. Trigger: a served latency run with repeats on the release core. Shape:
  Expected performance cites that record.
