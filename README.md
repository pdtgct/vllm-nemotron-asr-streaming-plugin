# vllm-nemotron-asr-streaming

An out-of-tree vLLM plugin for cache-aware streaming Nemotron ASR. One `vllm serve` process serves
the published
[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
card, unmodified, to live streams and to complete files.

The model keeps its encoder caches and RNN-T decoder state in one page of a state group that the
engine allocates per request. A stream's state persists between engine steps for as long as the
client sends audio. No released vLLM provides the interfaces the plugin needs. The plugin runs on
the RFC 1 state-layer build described below. On a build without the state layer or vllm#67583's
model-state hooks, `register()` fails with a message that names what is missing.

## Relation to complete-audio transcription in vLLM

Sohaib Ahmad's [vllm#59827](https://github.com/vllm-project/vllm/pull/59827), "[Model] Add Nemotron
3.5 ASR transcription support", merged on 2026-10-05. It adds complete-audio transcription for this
checkpoint on `/v1/audio/transcriptions`, and its description puts native cache-aware realtime
streaming out of scope. He also publishes the out-of-tree plugin
[`Sohaib-Ahmed21/vllm-nemotron-asr-plugin`](https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin)
for complete-audio transcription on released vLLM.

This plugin adds streaming. The engine manages each streaming session's state from chunk to chunk.
Complete files take the same stateful path on the same server, so the model sets no limit on a
file's length; core's `--max-model-len` still bounds it.

The Hub card names the architecture `Nemotron3_5AsrForRNNT`, which is the offline plugin's key. This
plugin registers `Nemotron3_5AsrStreamingForRNNT` and never writes the card's key, so you can install
both plugins together. The [high-level design](docs/high-level-design.md) compares the two.

## Contribution in progress

Three RFCs propose the interfaces this plugin needs to vLLM. All three RFCs are open and under
review. vllm#65546 is merged upstream at `33d6db79bc`; every other pull request listed is open and
not merged.

| RFC | Proposal | Pull requests |
| --- | --- | --- |
| RFC 1, [vllm#65543](https://github.com/vllm-project/vllm/issues/65543) | persistent state as a state layer | the state-layer implementation, `pdtgct/vllm` branch `pstate-impl-20261122`; [#67583](https://github.com/vllm-project/vllm/pull/67583) (model-state hooks); the drafts the state layer replaces, [vllm#67374](https://github.com/vllm-project/vllm/pull/67374) and [#67375](https://github.com/vllm-project/vllm/pull/67375), which this plugin does not support. Speech-to-text fixes [#67144](https://github.com/vllm-project/vllm/pull/67144) and [#67151](https://github.com/vllm-project/vllm/pull/67151), in neither build |
| RFC 2, [vllm#65545](https://github.com/vllm-project/vllm/issues/65545) | endpoint plugin lifecycle | [vllm#65546](https://github.com/vllm-project/vllm/pull/65546), [#67294](https://github.com/vllm-project/vllm/pull/67294) |
| RFC 3, [vllm-omni#9848](https://github.com/vllm-project/vllm-omni/issues/9848) | vLLM-Omni on Model Runner V2 | [vllm#65549](https://github.com/vllm-project/vllm/pull/65549), [vllm-omni#9849](https://github.com/vllm-project/vllm-omni/pull/9849) |

The builds below are defined on `pdtgct/vllm`. Neither includes RFC 3.

## Builds

**The current release.** Plugin v0.2.0rc2 pairs with `vllm-riva-frontend` v0.5.0rc1 (commit
`6cd0a5c9e22971b560363959ed207922e72bcd7b`) and runs on the release core, `pdtgct/vllm` branch `stage2-d4-token-values-20261214` at
`fab1cba8362a36f888c1fccd2c4e9f6c5b881782`. That core is RFC 1 persistent state, plus
input-driven streams (D4), plus `token_values`
([vllm#74077](https://github.com/vllm-project/vllm/pull/74077)), plus RFC 2. It is built on the
same upstream commit, `842f74fa8dff2c6792bd68b021c92d8fbf2b93bc`, as the builds below, so it
installs over the same precompiled wheel. The previous release, v0.1.0b2, paired with frontend
v0.4.0b3 and ran on the state-pool build. The stage 1 and stage 2 builds below are the earlier
builds that most recorded measurements ran on; the evidence document marks each record with its
build. One A40 round ran v0.2.0rc2's code on the release core
([evidence](docs/evidence.md#v020rc2-on-an-a40)); the acceptance tiers are not yet rerun there.
Earlier pre-release plugin builds also ran on it: `5b582ed` for the default encoder arm
([evidence](docs/evidence.md#default-encoder-arm-on-an-a40)) and the cuDNN precision round
([evidence](docs/evidence.md#cudnn-fp32-precision-and-repeatability-on-an-a40)), and `83a24c9` for the
IEEE FP32 label and confidence comparison
([evidence](docs/evidence.md#labels-against-nemos-cache-aware-inference-pipeline)).

Stage 1 serves the model alone, on core's `/v1/realtime` and `/v1/audio/transcriptions`. It is
`pdtgct/vllm` at `9503e3b878` (branch `pstate-impl-20261122`) alone, called the target core: RFC 1's state layer with vllm#67583's
model-state hooks, through which core captures the model's graphs, and the state-group layout
accessor `ModelState.state_group_layouts`, through which transaction graphs address state pages.
It carries neither vllm#67144 nor #67151, so core's transcription route has the limits of a core
without them: the request guards are inactive, and some incomplete files return partial text with
HTTP 200 ([manual, Limits](docs/manual.md#limits-and-the-support-boundary)).

Stage 2 adds a frontend. It is stage 1 plus RFC 2 (#65546 and #67294, the endpoint plugin
lifecycle) and a frontend endpoint plugin. The stage 2 build is `pdtgct/vllm` at `bd06e77e05`
(branch `stage2-build-20261208`): stage 1 plus vllm#65546 as merged upstream (`33d6db79bc`) and
vllm#67294's own changes, without #67294's `/health_generate` changes, which need upstream code
newer than the base. It installs over the same precompiled wheel as stage 1 and carries neither
vllm#67144 nor #67151.

The session factory, through which a frontend serves streams, runs each session as one
`AsyncLLM.generate` task with an input generator on the target core's persistent-state stream. It
is paired with `vllm-riva-frontend` v0.5.0rc1 (`6cd0a5c`), the current compatibility pin. Tier 1,
the CPU run of the frontend's seam conformance suite, qualified the factory for plugin v0.2.0rc1
with that frontend
([evidence](docs/evidence.md#tier-1-on-plugin-v020rc1-with-frontend-v050rc1)). Tier 1 is not
rerun for v0.2.0rc2, and no acceptance tier has run on the release core. One A40 round ran
v0.2.0rc2's code with v0.5.0rc1 ([evidence](docs/evidence.md#v020rc2-on-an-a40)). The
qualification before these, a tier 1 run against v0.4.0b4 and an A40 stage 2 round, both of
2026-12-08, for plugin `5f1ca15` on the stage 2 build, is historical, as are its GPU rounds
([evidence](docs/evidence.md#tier-1-and-the-stage-2-recognize-round-on-plugin-5f1ca15)).

Through the frontend, the historical round exercised gRPC `StreamingRecognize`, which uses the
factory, and gRPC `Recognize`, which runs through the frontend's file path to core's transcription
service. The v0.2.0rc2 round replayed the Speech NIM 1.5.1 probes over gRPC (143 runs) and the
Riva Realtime WebSocket (155 runs) at 160 ms, each run ending OK
([evidence](docs/evidence.md#v020rc2-on-an-a40)). The frontend's
file route, mixed concurrent traffic and shutdown with open streams have no stage 2 record.

The [user manual](docs/manual.md#builds-and-compatibility) gives the stage 1 and stage 2 commits and how to
install them.

## What you can serve

Without a frontend, core's own routes serve the model: live streams on `/v1/realtime`. On the
release core, core's `POST /v1/audio/transcriptions` refuses every file for this model; a
frontend's file routes serve complete files
([manual, Limits](docs/manual.md#limits-and-the-support-boundary)).

The [`vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend) plugin serves Riva gRPC
`StreamingRecognize` and `Recognize`, the Riva Realtime WebSocket, and a file route,
`POST /plugins/riva/v1/audio/transcriptions`, in the same `vllm serve` process, so Riva clients can
send both streaming audio and whole files. On stage 2, its streaming routes use this plugin's
session factory.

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

- The command sets no runner flag and no scheduling flag. On the target core, an unset
  `--async-scheduling` means asynchronous scheduling, and an unset runner flag resolves to
  `cudagraph_mode` NONE for this model, with the same segment-graph entries as the hook
  configuration (`-cc.cudagraph_mode none -cc.mode none`, REG-ENG-012). Core then captures the
  model's graphs through vllm#67583's capture hook. `--enforce-eager` is a reference configuration,
  not a default: it runs the model's own capture path, and the
  [user manual's Serving configurations](docs/manual.md#serving-configurations) says how to select
  it.
- Tier 2's serving checks pass for this command with the `eager-graphed` encoder (the default
  before v0.2.0rc2; the tiers are not yet rerun with the compiled default) on one A40 at FP32 on the
  target core (`pdtgct/vllm` @ `9503e3b878`, plugin `4dbbc2c`) at 80, 160, 320, 560 and 1120 ms with `--max-num-seqs 64`: every
  final transcript of 200 utterances equals that of the `--enforce-eager --no-async-scheduling`
  server of the same chunk size, with chunked prefill on
  ([evidence](docs/evidence.md#second-round-split-limit-and-plain-default)). At 320 ms and 64 rows,
  with the `eager-graphed` encoder (the default before v0.2.0rc2) at the default encoder capture
  sizes (plugin `3998510`), it is ready in 35.5 s, retains 962 MiB
  of segment graphs, leaves 40.70 GiB of available KV cache and gives the same transcripts as the
  encoder captured at every count
  ([evidence](docs/evidence.md#encoder-capture-sizes-on-the-target-core)); the `--enforce-eager`
  server, which captures every count, leaves 37.86 GiB and retains 2,404 MiB
  ([evidence](docs/evidence.md#segment-graph-memory-and---max-num-seqs-on-the-target-core)).
  The earlier tier 2 runs ([evidence](docs/evidence.md#tier-2-on-the-target-core)) used chunked
  prefill off. At 320 ms with `--enforce-eager --no-async-scheduling` added to this command, chunked
  prefill on and off gave the same 200 stream transcripts, the same 304.5 s and 589.6 s file
  transcripts and the same finish reasons, and chunked prefill on left 13.67 GiB more available KV
  cache memory ([evidence](docs/evidence.md#chunked-prefill-on-and-off-on-the-target-core)). On the
  command as written, the same comparison also gave equal transcripts, and chunked prefill on left
  40.70 GiB of available KV cache against 26.55 GiB
  ([evidence](docs/evidence.md#encoder-capture-sizes-on-the-target-core)).
- Transcripts are equal across runner modes and scheduling: asynchronous scheduling with
  `--enforce-eager` or with no runner flag matched the synchronous `--enforce-eager` server on 200
  utterances at each of the five chunk sizes
  ([evidence](docs/evidence.md#runner-mode-matrix-on-the-target-core)). No latency tier is met for
  either asynchronous form; the plain command's latency is unmeasured against a tier. To run the
  synchronous reference, add `--enforce-eager --no-async-scheduling`.
- The server fixes one lookahead at startup. The default is the checkpoint's: 3 (320 ms) on the
  published card. At that lookahead, `--max-model-len 77000` holds a 600 s file. Chunked prefill is
  on by default for this model, so core resolves the token budget for the entry point and device
  (2048 tokens for `vllm serve` on an A40); the
  [user manual's Serving configurations](docs/manual.md#serving-configurations) gives the token
  budget with chunked prefill on and off and the memory cost of each. A server that serves only
  streams can run `--max-model-len 143` instead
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
  80 or 160 ms. Under these settings on one A40, their served transcripts equalled those of the same
  server without them at 32 and 64 sessions, with no fallback
  ([evidence](docs/evidence.md#the-transaction-graph-option-under-the-plain-serve-command)). Those
  runs used the `eager-graphed` encoder. With the default compiled encoder, transaction graphs are
  measured at 160 ms ([evidence](docs/evidence.md#v020rc2-on-an-a40)) and not yet at 80 ms. The
  [manual's Transaction graphs section](docs/manual.md#transaction-graphs-opt-in) gives their serve
  command and limits.

## Expected performance

On the target core, tier 2 was met at every chunk size for `--enforce-eager` and the hook
configuration with chunked prefill off
([evidence](docs/evidence.md#tier-2-on-the-target-core)). For the serve command above (chunked
prefill on), tier 2's serving checks pass at every chunk size at `--max-num-seqs 64`
([evidence](docs/evidence.md#second-round-split-limit-and-plain-default)); at 320 ms its transcripts
equal those with chunked prefill off
([evidence](docs/evidence.md#chunked-prefill-on-and-off-on-the-target-core)). No latency tier is
met on the target core for any configuration, and the serve command's latency is unmeasured.
All figures below come from one serving run of the previous release, `v0.1.0b2`, on the earlier state-pool build (`hook-build-20261114b`, which carried
the state pool and stream admission of vllm#67374 and #67375), on one NVIDIA A40 at FP32, at
320 ms, in the hook configuration with `--max-num-seqs 64` and the default segment arms, with
chunked prefill on, which that build's core turned on for the model
([evidence](docs/evidence.md#tier-2-on-the-state-pool-build)). They are a historical record for this
plugin until tier 4 is met on the target core. Other GPUs, other lookaheads and stage 2 are
unmeasured.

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
  the target core, retained segment-graph memory grows about
  linearly, from 962 MiB at 64 rows to 6,232 MiB at 512, and the server is ready in 35.5, 45.6,
  92.2 and 183.4 s at 64, 128, 256 and 512 rows
  ([evidence](docs/evidence.md#encoder-capture-sizes-on-the-target-core)). With the encoder
  captured at every count (`encoder_capture_sizes` `"exact"`,
  [manual](docs/manual.md#encoder-capture-sizes)) it retained 1,544 to 11,170 MiB and was ready in
  76.0 to 1,938.4 s ([evidence](docs/evidence.md#second-round-split-limit-and-plain-default)). The
  startup log reports each capture's retained memory and capture time. The default compiled
  `dense-graphed` encoder adds the expected compile time: at `--max-num-seqs 64` on one A40 it was
  ready in 183 to 192 s against 15 to 23 s for `eager-graphed`
  ([evidence](docs/evidence.md#default-encoder-arm-on-an-a40)).
- Mixed load: whole files slow concurrent streams on the same server. On the target core at
  320 ms, with chunked prefill off, one 304.5 s file in flight changed the p95 final latency of 32
  paced streams by a factor of 1.02 to 1.11 per block; tier 4 (mixed load) is not met
  ([evidence](docs/evidence.md#tier-4-at-320-ms-on-the-target-core)). On an earlier build, one
  293 s file in flight raised the p95 final latency of eight streams from 0.55 s to 3.64 s
  ([evidence](docs/evidence.md#historical-entries)). Until tier 4 is met, serve file traffic from a
  separate server, or keep files short.
- Transaction graphs, at 80 or 160 ms, are opt-in. They did not meet tier 5 on the state-pool
  build. On the target core, 32 served sessions with the option on gave transcripts equal to the
  option off at 80 and at 160 ms; tier 5 has not been run there
  ([evidence](docs/evidence.md#runner-mode-matrix-on-the-target-core)).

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

Install the package with its PEP 735 `test` dependency group. The group pins `vllm-riva-frontend`
and its conformance suite, `vllm-riva-frontend-dev`, at one commit of the frontend repository. The
`test` extra installs only pytest.

The pinned commit, `6cd0a5c9e22971b560363959ed207922e72bcd7b` (short form `6cd0a5c`), is the frontend release tag
v0.5.0rc1, which opens streams by locale only and states the utterance finals protocol. The plugin–frontend protocol has no version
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

Unmarked tests need only this package. Tests marked `engine` need the stage 1 vLLM build on
`PYTHONPATH`, `gpu` tests need an installed engine on CUDA, and `card` tests need
`NEMOTRON_CARD_DIR` set to a local copy of the published card, which is never committed.

The tier 1 acceptance run executes the frontend conformance tests and the pin tests together, with
`NEMOTRON_CONFORMANCE_ACCEPTANCE=1`:

```bash
NEMOTRON_CONFORMANCE_ACCEPTANCE=1 PYTHONPATH=<stage 1 vLLM tree> \
    python -m pytest -q -p no:cacheprovider \
    tests/session/test_frontend_conformance.py tests/session/test_conformance_pin.py
```

The run fails when either frontend distribution is an editable or local install, or came from a
commit other than the pinned one. Tier 1 is met only by a run in which no test fails, is skipped or is
expected to fail.

## Future roadmap

The [high-level design's Future roadmap](docs/high-level-design.md#future-roadmap) gives the
deferred items it carries with their trigger and shape. The items that change this README:

- **Measured figures on the target core.** Expected performance cites only the state-pool build.
  Trigger: tiers 4 and 5 met on the target core. Shape: Expected performance cites those
  records.
- **Stage 2 routes without a record.** The frontend's file route, mixed concurrent traffic and
  shutdown with open streams have no stage 2 record (the Riva Realtime WebSocket has one from the
  v0.2.0rc2 round). Trigger: a stage
  2 round that covers them. Shape: the evidence records the round, and What you can serve cites it.
- **Frontend streaming on stage 2 with input-driven streams.** Tier 4 on the stage 2 build is
  deferred. Trigger: D4 (input-driven streams) lands. Shape: the evidence records a tier 4 run on
  a recorded stage 2 commit, and What you can serve cites it.
- **Chunked prefill on and off for the serve command as written.** The file and stream comparison
  of REG-ENG-035 ran with `--enforce-eager --no-async-scheduling`. Trigger: a run of the plain
  command with chunked prefill unset and with `--no-enable-chunked-prefill`. Shape: the evidence
  records it and Serve cites it.
- **Latency tier for the serve command.** No latency tier is met for the plain default, which runs
  asynchronous scheduling. Trigger: a served latency run with repeats on the target core. Shape:
  Expected performance cites that record.
