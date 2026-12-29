# User manual

This manual covers `vllm-nemotron-asr-streaming` v0.2.0rc4, which pairs with
`vllm-riva-frontend` v0.5.0rc2 and runs on the release core, `pdtgct/vllm` branch
`stage2-d4-token-values-20261214` at
`fab1cba8362a36f888c1fccd2c4e9f6c5b881782` (RFC 1 persistent state, input-driven streams (D4),
`token_values` ([vllm#74077](https://github.com/vllm-project/vllm/pull/74077)) and RFC 2). For the
shortest path to a running server, use the [quick start](quickstart.md). The measurements this manual
cites were taken on the builds named where each is cited: mostly earlier builds, the stage 1 build,
RFC 1's state layer (`pdtgct/vllm` at `9503e3b878`, called the target core below), the stage 2
build `bd06e77e05` and the state-pool build. One A40 round ran v0.2.0rc2's code on the release core
([evidence](evidence.md#v020rc2-on-an-a40)), and a later A40 round ran the acceptance tiers there:
tier 1 is achieved, tiers 2 and 5 are partly achieved, tier 3 is not met and tier 4 is
inconclusive ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).
Three A40 rounds on 2026-12-23 and 2026-12-24 (UTC) ran
v0.2.0rc3's package code or, in the first, that code before one startup-check change ([evidence](evidence.md#v020rc3-on-an-a40)):
they compared the FP16 encoder with FP32 and tested isolation, recovery and starts, and ran no GPU acceptance
tier. Three later A40 rounds ran builds with the FP16 encoder state that v0.2.0rc4 stores by default
([evidence](evidence.md#fp16-encoder-state-on-an-a40)), again with no acceptance tier. v0.2.0rc4's own record is
[v0.2.0rc4 with frontend `v0.5.0rc2`](evidence.md#v020rc4-with-frontend-v050rc2).
Earlier pre-release plugin builds also ran on it: `5b582ed` for the default encoder arm
([evidence](evidence.md#default-encoder-arm-on-an-a40)) and the cuDNN precision round
([evidence](evidence.md#cudnn-fp32-precision-and-repeatability-on-an-a40)), and `83a24c9` for the
IEEE FP32 label and confidence comparison
([evidence](evidence.md#labels-against-nemos-cache-aware-inference-pipeline)).

On the release core, for v0.2.0rc2 with frontend v0.5.0rc1, tier 1 is achieved. Under the
README's serve command, with the encoder at FP32 (the default then), tier 2's serving checks passed
at 80, 160 and 320 ms (560 and 1120 ms and
the synchronous runs were not run); tier 3 is not met at 320 ms (the frontend file route's
transcripts differ from the streamed ones in whitespace and punctuation at utterance boundaries
on three of eight clips); tier 4 (mixed load) at 320 ms is inconclusive, with five of the ten
blocks its rule needs; and tier 5's served comparison passed at 80 and 160 ms with batch-invariant
mode off ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). The other tier records below are historical: they ran on
the target core, stage 1 (`9503e3b878`), which v0.2.0rc4 does not support, with earlier plugin
revisions. There, tier 2 (the installed-engine cycle) was met at all five chunk sizes for
`--enforce-eager` and the hook configuration, both with `--no-async-scheduling` and chunked prefill
off ([evidence](evidence.md#tier-2-on-the-target-core)). Tier 2's serving checks passed at all five
chunk sizes for the serve command (no runner flag, asynchronous scheduling, chunked prefill on,
which the release core refuses) at `--max-num-seqs 64` with the `eager-graphed` encoder, the
default before v0.2.0rc2 ([evidence](evidence.md#second-round-split-limit-and-plain-default)).
Tier 2 was also met for batch invariance (`VLLM_BATCH_INVARIANT=1`, `--async-scheduling`, no
runner flag). The hook configuration, no
runner flag and asynchronous scheduling with or without `--enforce-eager` gave served transcripts
equal to `--enforce-eager --no-async-scheduling` at every chunk size, and under batch invariance a
session's transcript did not depend on how many sessions shared its batches
([evidence](evidence.md#runner-mode-matrix-on-the-target-core)). These tier results were measured
with the `eager-graphed` encoder. The compiled default's transcripts equalled `eager-graphed`'s at
every chunk size with cuDNN in IEEE FP32 on pre-release plugin `5b582ed`; under PyTorch's TF32 default, which v0.2.0rc2 serves, the two arms were compared at 160 ms only, with label sequences equal on 400 of 400 streams ([evidence](evidence.md#default-encoder-arm-on-an-a40)). With the compiled
default, the tiers ran on the release core as summarized above
([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). An earlier release, `v0.1.0b2`, ran
on the earlier state-pool build (`hook-build-20261114b`), where it partly met tier 2 (the installed-engine
cycle) at 320 ms in the hook configuration and did not meet tier 5 (transaction graphs), on one
NVIDIA A40 at FP32. Those runs are a historical record for this plugin. The [evidence document](evidence.md) defines the tiers and lists the revisions of
each run. A command in this manual has been run as written only if the evidence document records
it.

## Contents

- [What the plugin is](#what-the-plugin-is)
- [Builds and compatibility](#builds-and-compatibility)
- [Installation](#installation)
- [Serving configurations](#serving-configurations)
- [Clients](#clients)
- [Operations](#operations)
- [Troubleshooting](#troubleshooting)
- [Limits and the support boundary](#limits-and-the-support-boundary)
- [Testing the plugin](#testing-the-plugin)
- [Evidence](#evidence)
- [Future roadmap](#future-roadmap)

## What the plugin is

`vllm-nemotron-asr-streaming` is an out-of-tree vLLM plugin. It serves the published
[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
card, unmodified, to cache-aware streaming sessions and to complete-file transcription. The model
keeps its encoder caches and decoder state in one page of its state group, which core allocates
per request, keeps while a stream waits for its next input and frees when the request ends. The
same model serves:

- live streams, on core's `/v1/realtime`;
- complete files, through a frontend's file routes; core's `POST /v1/audio/transcriptions`
  refuses every file on every core ([Limits](#limits-and-the-support-boundary)).

A frontend's streaming routes use the session factory (Riva gRPC `StreamingRecognize` uses it).
Tier 1 (CPU) qualified it for v0.2.0rc1 with v0.5.0rc1 and passed again
with that frontend for v0.2.0rc2 and v0.2.0rc3, and with v0.5.0rc2 for v0.2.0rc4
([evidence](evidence.md#v020rc4-with-frontend-v050rc2)), on the release core; no A40 round ran v0.2.0rc3 with v0.5.0rc1; two A40 rounds ran v0.2.0rc2 with v0.5.0rc1
([evidence](evidence.md#v020rc2-on-an-a40); [evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)); the A40 stage 2 round of 2026-12-08
is historical.
[The session factory](#the-session-factory) states the coverage.

The distribution `vllm-nemotron-asr-streaming` (import package `vllm_nemotron_asr_streaming`) has
two entry points:

| Entry-point group | Name | Target |
| --- | --- | --- |
| `vllm.general_plugins` | `nemotron_asr_streaming` | `vllm_nemotron_asr_streaming:register` |
| `vllm_riva_frontend.session_factories` | `nemotron_asr_streaming` | `vllm_nemotron_asr_streaming.session:create_session_factory` |

`register()` checks that the installed vLLM carries the state layer the model uses: the six
model-state hooks of vllm#67583 and `take_failed_requests` on `ModelState`, the `recomputable`
parameter of `MambaManager.layer_config`, the `PERSISTENT_STATE` member of
`MambaAttentionBackendEnum` and `SupportsPersistentState`. It then registers the following, without
importing the model or touching a device:

- the architecture `Nemotron3_5AsrStreamingForRNNT` (a lazy reference) and its
  model-configuration hook;
- the config format `nemotron_asr_streaming`, which translates the Hub card;
- the tokenizer mode `nemotron_asr_streaming` and the renderer of the same name, which make the
  control tokens special and the park token the EOS.

The card names the architecture `Nemotron3_5AsrForRNNT`, which is the offline plugin's key. This
plugin never writes that key or its configuration hook, so both plugins can be installed in one
environment. When `VLLM_PLUGINS` is an allowlist, include `nemotron_asr_streaming`. The
configuration hook refuses a core whose `ModelState` lacks any of #67583's model-state hooks,
and names each missing hook.

Frontends load the session factory through the second entry point
([The session factory](#the-session-factory)).

The [Parakeet Unified plugin](https://github.com/pdtgct/vllm-parakeet-unified-plugin) depends on this
package and has its own two entry points, both named `parakeet_unified`. A server of that model does
not need `nemotron_asr_streaming` in `VLLM_PLUGINS`. This manual covers the Nemotron model only.

## Builds and compatibility

### The builds

No released vLLM provides the interfaces the plugin needs. The plugin targets RFC 1's state layer
on a fork branch of upstream vLLM `main`, which carries changes that upstream has not merged
([README, Builds](../README.md#builds)):

| Build | `pdtgct/vllm` branch | Commit | Carries |
| --- | --- | --- | --- |
| The release core (v0.2.0rc2 to v0.2.0rc4) | `stage2-d4-token-values-20261214` | `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` | RFC 1 persistent state, input-driven streams (D4), `token_values` ([vllm#74077](https://github.com/vllm-project/vllm/pull/74077)) and RFC 2, on upstream `main` at `842f74fa8dff2c6792bd68b021c92d8fbf2b93bc` |
| Stage 1 (the target core) | `pstate-impl-20261122` | `9503e3b878f3b0c8e2ce4a308721971bbd524a91` | RFC 1's state layer, vllm#67583's model-state hooks and the state-group layout accessor `ModelState.state_group_layouts`, on upstream `main` at `842f74fa8dff2c6792bd68b021c92d8fbf2b93bc` |
| Stage 2 | `stage2-build-20261208` | `bd06e77e058fc7baf019087e119d9a5b37551423` | stage 1 plus RFC 2 (#65546 as merged upstream, `33d6db79bc`, and #67294's own changes, its head `59a263c92b` against its main parent, without its `/health_generate` changes, which need upstream code newer than the base) and a frontend endpoint plugin |

The release core, not stage 1 or stage 2, is the build that plugin v0.2.0rc4 runs on; it carries
a single-use encoder cache manager that input-driven streams need. The two earlier builds are the
ones most recorded measurements ran on. No build in the table includes RFC 3 (vLLM-Omni on Model
Runner V2). Plugin v0.1.0b2 ran on an older build, the state-pool build, which carried the state pool
of vllm#67374 and the stream admission of vllm#67375. Both are closed; RFC 1's state layer replaces
them.

RFC 1's state layer keeps each request's state in one page of a non-recomputable state group:
core allocates the page when it first schedules the request, never preempts the request, keeps
the page while a stream waits for its next input, admits a stream when `AsyncLLM.generate` opens
it, and folds each later input into the same request. vllm#67583's hooks let core capture the
model's own graphs. The accessor gives transaction graphs the state pages' addresses.

Stage 1 carries neither vllm#67144 nor #67151. The model refuses core's transcription route on
every core, so their limits do not apply to this release
([Limits](#limits-and-the-support-boundary)). Stage 1 changes no compiled code, so it installs over vLLM's precompiled wheel of its upstream base. Stage 2 installs over the same wheel
(`842f74fa8d`, `cu132`) and carries neither vllm#67144 nor #67151. The frontend's streaming routes
use the session factory. Tier 1 (CPU) qualified it for v0.2.0rc1 with v0.5.0rc1 and passed again
with that frontend for v0.2.0rc2 and v0.2.0rc3, and with v0.5.0rc2 for v0.2.0rc4
([evidence](evidence.md#v020rc4-with-frontend-v050rc2)), on the release core; no A40 round ran v0.2.0rc3 with v0.5.0rc1; two A40 rounds ran v0.2.0rc2 with v0.5.0rc1; the A40 stage 2
round of 2026-12-08 is historical ([The session factory](#the-session-factory)).

### The session factory

The session factory serves a frontend's streams. It runs each session as one `AsyncLLM.generate`
task given an input generator, and core admits the stream before the task reads its first input.
A refused open raises `SessionRefused` with core's `StreamAdmissionError` reason (`engine_paused`
or `active_limit`), with `capacity` for a queue limit, or with `engine_shutting_down` when core
refuses the stream because the server is shutting down. A later input that core refuses ends the
stream and fails the session with `rejected_input`. Core offers no retirement signal, so the factory
takes a session's slot as retired only on evidence in how the `generate` task ended. On any other
end it records a cleanup fault, which the next `drain` returns, and refuses every later open with
`retirement_failed`.

The factory is paired with `vllm-riva-frontend` v0.5.0rc2, whose seam conformance suite follows
the session design (the factory determines retirement from how the generation task ends; an end that
does not establish retirement records a cleanup fault and closes admission) and states the utterance
finals protocol, both as v0.5.0rc1 (`6cd0a5c`) does. It is the current compatibility pin
(`1f7a89a`). Tier 1 passed for v0.2.0rc4 with it on the release core, with nothing skipped
([evidence](evidence.md#v020rc4-with-frontend-v050rc2)). The factory was first qualified for the
pair `v0.2.0rc1` with `v0.5.0rc1` by tier 1 on CPU, with nothing skipped
([evidence](evidence.md#tier-1-on-plugin-v020rc1-with-frontend-v050rc1)), and tier 1 passed again
for v0.2.0rc2 with `v0.5.0rc1` on the release core, with nothing skipped
([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). Tier 1 passed again for v0.2.0rc3 with `v0.5.0rc1` on that core
([evidence](evidence.md#v020rc3-on-an-a40)). Two A40
rounds ran v0.2.0rc2 with `v0.5.0rc1`: one replayed recorded requests
([evidence](evidence.md#v020rc2-on-an-a40)), the other ran the GPU tiers ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). The historical
qualification record is a tier 1 run against v0.4.0b4 and an A40 stage 2 round, both of
2026-12-08, for plugin `5f1ca15`
([evidence](evidence.md#tier-1-and-the-stage-2-recognize-round-on-plugin-5f1ca15);
[session design, Compatibility with frontends](intent/session/session-design.md#compatibility-with-frontends)).

gRPC `StreamingRecognize` uses the factory. In the historical round, gRPC `Recognize` ran through
the frontend's file path to core's transcription service; it now runs through the session
factory's `transcribe_file` ([Limits](#limits-and-the-support-boundary)). The historical round
exercised gRPC `Recognize` and `StreamingRecognize` only. The v0.2.0rc2 round on an A40 replayed
a recorded set of requests over gRPC `StreamingRecognize` (143 runs) and the Riva Realtime
WebSocket (155 runs) at 160 ms, every run ending OK, response structure passing on each, and the
two routes agreeing on 140 of 140 ([evidence](evidence.md#v020rc2-on-an-a40)). The tiers round
exercised the frontend's file route and mixed concurrent traffic at 320 ms ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). gRPC
`Recognize` through `transcribe_file` and shutdown with open streams have no stage 2 record.

The factory's `open` takes a locale only. The plugin and the frontend are released and qualified
as a pair, because their protocol has no version negotiation
([README, Quick start](../README.md#quick-start)). The released pair plugin
`v0.1.0b2` with frontend `v0.4.0b3` ran on the state-pool build; plugin `v0.2.0rc2` and
`v0.2.0rc3` were released with frontend `v0.5.0rc1`; the current pair is plugin `v0.2.0rc4` with frontend
`v0.5.0rc2`, which keeps `v0.5.0rc1`'s session protocol. The last pair qualified on GPU was plugin
`5f1ca15` with frontend `v0.4.0b4`. A frontend that reads the
factory's served cadences at startup, such as `v0.4.0b1`, fails its own startup against this
plugin.

### Mismatched vLLM builds

| vLLM | Result |
| --- | --- |
| A released vLLM, the state-pool build (`hook-build-20261114b`), or another build without RFC 1's state layer or vllm#67583's hooks | `register()` raises `RuntimeError`: `vllm-nemotron-asr-streaming requires a vLLM build with RFC 1's state layer and vllm#67583's model-state hooks; this build lacks ...`, naming each missing item |
| A state-layer build without the state-group layout accessor | the model serves; transaction graphs are refused, naming `ModelState.state_group_layouts` |
| Stage 1 (`9503e3b878`) or stage 2 (`bd06e77e05`) | not supported by v0.2.0rc4: neither carries input-driven streams. `register()` does not refuse these cores by name, so a failure there need not name the missing mode ([Future roadmap](#future-roadmap)). Earlier plugin revisions served them |

## Installation

Use a fresh virtual environment, with Python 3.11 or 3.12. The plugin declares Python
`>=3.11`.

1. Install the release core. `setup.py` reads `VLLM_PRECOMPILED_WHEEL_COMMIT` and
   `VLLM_PRECOMPILED_WHEEL_VARIANT`. The commit must be the full 40-character hash of the upstream
   base in the table above. The A40 rounds ran the variant `cu132` with this commit. No record executes
   these installation commands verbatim.

   ```bash
   git clone --branch stage2-d4-token-values-20261214 --single-branch https://github.com/pdtgct/vllm.git
   cd vllm
   git checkout fab1cba8362a36f888c1fccd2c4e9f6c5b881782
   VLLM_USE_PRECOMPILED=1 \
   VLLM_PRECOMPILED_WHEEL_COMMIT=842f74fa8dff2c6792bd68b021c92d8fbf2b93bc \
   VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 \
       pip install -e .
   cd ..
   ```

2. Install the plugin at the release tag `v0.2.0rc4`, never from `main`. The earlier release
   `v0.1.0b2` needs the state-pool build and does not run on the release core. The A40 stage 2
   round of 2026-12-08 ran the earlier plugin commit `5f1ca15d28b71a159aeef795b9703dca90e4437e`
   (branch `feat/core-graphs-20261123`). The v0.2.0rc2 A40 round ran plugin `5daf67c`, whose
   package code equals the `v0.2.0rc2` tag's. The last two A40 rounds before v0.2.0rc3 ran plugin
   `b6934ba`, whose package code equals the `v0.2.0rc3` tag's, except for comments in one file.
   v0.2.0rc4's package code equals that of plugin `2336add`.

   ```bash
   pip install "git+https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin.git@v0.2.0rc4"
   # or uv
   uv pip install "git+https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin.git@v0.2.0rc4"
   ```

   Do not install `vllm-riva-frontend-dev` into a serving environment. It is the frontend's
   conformance suite, which only this plugin's tests use.

If `VLLM_PLUGINS` is set, it is an allowlist: include `nemotron_asr_streaming`.

## Serving configurations

This section explains each flag of the [README's serve command](../README.md#serve) and groups the
other serving settings by the decision each one makes:

```bash
vllm serve nvidia/nemotron-3.5-asr-streaming-0.6b \
    --dtype float32 \
    --config-format nemotron_asr_streaming \
    --tokenizer-mode nemotron_asr_streaming \
    --max-num-seqs 64 \
    --max-model-len 77000
```

The command sets no runner flag and no scheduling flag. On the release core, where chunked prefill
is off and the encoder is the compiled `dense-graphed`, tier 2's serving checks passed for it at
80, 160 and 320 ms, and tier 4 at 320 ms is inconclusive with five of the ten blocks its rule needs
([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)); the v0.2.0rc2 round ran its engine arguments at 160 ms
([evidence](evidence.md#v020rc2-on-an-a40)). On the target core (stage 1, `9503e3b878`, historical),
tier 2's serving checks passed for it on one A40 at FP32 at every chunk size at
`--max-num-seqs 64`, with chunked prefill on and the `eager-graphed` encoder: every final
transcript of 200 utterances equaled that of the `--enforce-eager --no-async-scheduling` server of
the same chunk size ([evidence](evidence.md#second-round-split-limit-and-plain-default)). The earlier tier 2
record for `--enforce-eager` and the hook configuration was measured with chunked prefill off,
before the plugin declared chunked-prefill support
([evidence](evidence.md#tier-2-on-the-target-core)). At 320 ms on one A40, chunked prefill on and
off, with `--enforce-eager --no-async-scheduling` added to the command, gave the same transcripts and
finish reasons for 200 streams and for a 304.5 s and a 589.6 s file
([evidence](evidence.md#chunked-prefill-on-and-off-on-the-target-core)); see
[Chunked prefill and the token budget](#chunked-prefill-and-the-token-budget). No latency tier is
met for this command: tier 4 (mixed load) at 320 ms on the release core is inconclusive with five
of the ten blocks its rule needs ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). The v0.2.0rc2 round measured its paced latency at 160 ms outside any tier
([evidence](evidence.md#v020rc2-on-an-a40)).

`--config-format nemotron_asr_streaming` and `--tokenizer-mode nemotron_asr_streaming` are required.
They select the plugin's translation of the Hub card and its tokenizer mode. Core resolves no
prefix caching for this model, so the command omits `--no-enable-prefix-caching`; passing it is
harmless.

### Scheduling

The plugin accepts asynchronous scheduling, with transaction graphs on or off. On the release
core, core runs an input-driven stream one input per step, in order, and issues a step before it
has processed the outputs of earlier steps. The model never waits on the host for a step's result:
each row reports its labels and its failure on the device, into output-ring slots that the step
selects by its index, and a row that fails on the device marks its stream's page so that a later
row of the stream, one already launched included, commits nothing. A failure found while planning
a step sets a host flag and reaches core through `take_failed_requests`, with no page mark (the
[`registration` design](intent/registration/registration-design.md)). On the target core
(historical), asynchronous scheduling with no runner flag or with `--enforce-eager` gave served
transcripts equal to `--enforce-eager --no-async-scheduling` at every chunk size
([evidence](evidence.md#runner-mode-matrix-on-the-target-core)). The serve command leaves the option
unset, which means asynchronous scheduling on the release core, as the v0.2.0rc2 round ran it; no latency tier has
been met with asynchronous scheduling (tier 4 at 320 ms on the release core is inconclusive,
[evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). Add `--no-async-scheduling` to run synchronously, as the reference
configuration does. With transaction graphs on, asynchronous scheduling gave served transcripts
equal to the same server's with them off at 80 and 160 ms
([Transaction graphs](#transaction-graphs-opt-in)).

### Runner configuration

The outer model runner must capture no graphs and compile nothing. Two runner configurations do
that:

| | Hook configuration | `--enforce-eager` |
| --- | --- | --- |
| Flags | no `--enforce-eager`; no runner flag (the serve command) or `-cc.cudagraph_mode none -cc.mode none`; a CUDA platform | `--enforce-eager` |
| Who captures the segment graphs | core, through #67583's capture hook | the model, on core's first memory-profiling step |
| Graph memory charged by | core's graph-memory estimate | the profiled budget |
| Transaction graphs | accepted (opt-in) | refused |
| Eager arms | refused (no graph to capture) | accepted |
| Measured | historical, on the target core, with the `eager-graphed` encoder (the default before v0.2.0rc2): tier 2 met at every chunk size with `--max-num-seqs 64`, and transcripts equal `--enforce-eager`'s; on the release core, the v0.2.0rc2 round at 160 ms, outside any tier, and the tiers round's serving checks at 80, 160 and 320 ms (tier 2 partly achieved; [evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)) | historical, on the target core: tier 2 met at every chunk size with `--max-num-seqs 64` |

The hook configuration requires at least one graph that the hook captures: a graphed encoder
(`eager-graphed` or the compiled `dense-graphed`), the `dense-graphed` decoder or transaction
graphs. The default segment arms include two of
these. Startup refuses a command that gives neither configuration, and the message names each unmet
condition and its remedy ([Troubleshooting](#troubleshooting)).

The serve command above runs the hook configuration: on the release core an unset runner flag
resolves to `cudagraph_mode` NONE for this model, with the same segment-graph entries as
`-cc.cudagraph_mode none -cc.mode none` (REG-ENG-012), with transaction graphs on or off. To run
the reference configuration, add `--enforce-eager` (with `--no-async-scheduling`
for the synchronous reference). Use `--enforce-eager` for the eager arms, or on a platform other
than CUDA.

### Lookahead selection

The lookahead, `num_lookahead_tokens`, fixes the chunk duration, and this manual names each
lookahead by that duration: lookahead 3 is 320 ms. A server serves one lookahead, fixed
at startup. Clients cannot choose it per request: every stream and every whole file runs at the
server's lookahead.

- The default is the lookahead that the checkpoint's model configuration sets. The published card
  sets 3 (320 ms); another checkpoint can set another default.
- `num_lookahead_tokens` in `--hf-overrides` selects another lookahead. The implemented values are:

  | `num_lookahead_tokens` | Chunk duration | Declared by the published card |
  | --- | --- | --- |
  | 0 | 80 ms | yes |
  | 1 | 160 ms | no; the server accepts it and logs a WARNING |
  | 3 | 320 ms | yes (the card's default) |
  | 6 | 560 ms | yes |
  | 13 | 1120 ms | yes |

  To select 0 (80 ms), 1 (160 ms), 6 (560 ms) or 13 (1120 ms), set `num_lookahead_tokens` in
  `--hf-overrides`, for example `--hf-overrides '{"num_lookahead_tokens": 13}'`.
- `supported_num_lookahead_tokens` is refused. Remove it and select the lookahead with
  `num_lookahead_tokens`.

A larger lookahead gives the encoder more right context per chunk, so two lookaheads can give
different transcripts for the same audio. On the target core (historical), tier 2 was met at all
five lookaheads ([evidence](evidence.md#tier-2-on-the-target-core)); the earlier state-pool
measurement covered only 320 ms. On the release core, the v0.2.0rc2 round's frontend replay and
transaction-graph comparison ran at 160 ms only; its label comparisons against NeMo ran at all
five lookaheads, and its paced latency at 160 and 560 ms. The later tiers round ran tier 2's
serving checks at 80, 160 and 320 ms and transaction graphs at 80 and 160 ms ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).

### Sizing `--max-model-len`

On the release core, `--max-model-len` does not bound the length of a stream, and a file that a
frontend streams through `transcribe_file` is a stream. The model declares
`persistent_state_reads_positions = False`, so core checks each input against
`--max-model-len` as one frontier token, the input's token and one sampled token, whatever the
stream's length (`vllm/v1/core/sched/input_driven.py`, `_input_end`, at `fab1cba836`). The plugin
refuses a `--max-model-len` below 143, the context that holds one stream unit
([Serving streams only](#serving-streams-only)). With chunked prefill off, core raises the token
budget to at least `--max-model-len`, and sizes its per-token buffers from that budget
([Chunked prefill and the token budget](#chunked-prefill-and-the-token-budget)), so a
`--max-model-len` above 143 costs memory on the release core and serves no longer audio. The
README's serve command keeps `--max-model-len 77000`, at which the v0.2.0rc2 round's
transaction-graph servers ran ([evidence](evidence.md#v020rc2-on-an-a40)). A serve command at 143 is not yet
measured on the release core.

The derivation below sized `--max-model-len` for files on core's transcription route, under plugin
releases before v0.2.0rc1 on cores before input-driven streams, where core stopped a request when it
reached `--max-model-len` tokens. It is historical:

- a file of `N` samples at 16 kHz emits at most `1 + (floor(N / s) + 1) × Q + 1` tokens, with
  `s = 1280 × (r + 1)` samples per chunk and `Q = 10 × (r + 1) + 1`;
- a 600 s file, core's default decode limit, needs at most:

  | Lookahead | 0 | 1 | 3 | 6 | 13 |
  | --- | --- | --- | --- | --- | --- |
  | Tokens for 600 s | 82,513 | 78,773 | 76,918 | 76,114 | 75,578 |

#### Serving streams only

A server that serves only `/v1/realtime` streams can run `--max-model-len 143`, the smallest value
that holds one stream unit: the frontier token, the unit's input token and the row bound of 141
labels, which counts the optional EOU; the model emits no park token. Its token budget is core's default of 2048 with chunked prefill on or
off. On one A40, the `--enforce-eager` stream-only servers at `--max-model-len 144` (the floor
then) at 80, 320 and 1120 ms on core
`9503e3b878`, measured with chunked prefill off, matched the startup-memory figures and all 200
transcripts of the corresponding servers on core `cbf13fed4a`, which ran with chunked prefill on at
the manual's full context lengths
([evidence](evidence.md#stream-only-servers-at---max-model-len-144)). On the release core
`--max-model-len` bounds no stream's length, so a server that takes files through a frontend's
`transcribe_file` can also run 143 ([Sizing `--max-model-len`](#sizing---max-model-len)). The
stream-only measurements ran under `--enforce-eager` at 144; the serve command at
`--max-model-len 143` is unmeasured. Change only the last flag of the serve command:

```bash
vllm serve nvidia/nemotron-3.5-asr-streaming-0.6b \
    --dtype float32 \
    --config-format nemotron_asr_streaming \
    --tokenizer-mode nemotron_asr_streaming \
    --max-num-seqs 64 \
    --max-model-len 143
```

### Chunked prefill and the token budget

Chunked prefill is off for this model on the release core, and core refuses
`--enable-chunked-prefill` with its own message. The model does not declare
`persistent_state_chunked_prefill`, so core reports chunked prefill unsupported for it, leaves it
off by default and refuses an explicit `--enable-chunked-prefill` for this model with
"enable_chunked_prefill is not supported for this model". With chunked prefill off, core raises an unset `--max-num-batched-tokens` to at least
`--max-model-len` and rejects an explicit budget below it: the README's serve command, at `--max-model-len 77000`, runs with a
77,000-token budget, and core sizes its per-token buffers from it (below). This budget and its
memory cost are not yet re-measured on the release core.

The rest of this section was measured on core `9503e3b878` with earlier plugin revisions
(`4dbbc2c` and its successors before the input-driven port), which declared
`persistent_state_chunked_prefill` and so ran with chunked prefill on by default. There, an unset `--max-num-batched-tokens` keeps the budget
core's `EngineArgs` resolves for the entry point, device and performance mode, capped at
`max_num_seqs × max_model_len`, instead of rising to `--max-model-len`
(`vllm/engine/arg_utils.py:3178-3251` at `9503e3b878`). For `vllm serve` on an A40 that budget is
2048 tokens.

With chunked prefill on, a `--max-num-seqs` above the token budget needs an explicit
`--max-num-batched-tokens` of at least `--max-num-seqs`: core refuses a budget below
`max_num_seqs` (`vllm/config/scheduler.py:416-421` at `9503e3b878`). A step of this model
schedules one token per request, so a budget of `--max-num-seqs` tokens holds every step.

Turning chunked prefill off (`--no-enable-chunked-prefill`) applies core's rules for a model without
chunked prefill. Core raises an unset `--max-num-batched-tokens` to at least `--max-model-len`,
and rejects an explicit budget below it (`vllm/engine/arg_utils.py:3217-3226` and
`vllm/config/scheduler.py:402-414` at `9503e3b878`). Core sizes its per-token buffers from the
budget with chunked prefill on or off: the `inputs_embeds` buffer
(`vllm/v1/worker/gpu/mm/encoder_runner.py:60-62`) and the encoder cache budget
(`vllm/config/scheduler.py:390-392`, both at `9503e3b878`). With chunked prefill off, those
buffers therefore grow with `--max-model-len`.

Core logs a warning when chunked prefill is turned off for a model that supports it: disabling it
may crash the engine or produce incorrect outputs (`vllm/engine/arg_utils.py:3081-3090` at
`9503e3b878`). The warning does not apply to this model. Every input of this model holds one token,
which core schedules whole with chunked prefill on or off.

With chunked prefill off, the budget follows `--max-model-len`, so core's per-token buffers grow
with a whole-file server's context length. At 320 ms on one A40 at FP32, core `9503e3b878` with chunked prefill off
and a 77,000-token budget reported 13.67 GiB less available KV cache memory under
`--enforce-eager`, and 14.19 GiB less with no runner flag, than core `cbf13fed4a` with chunked
prefill on and a 2048-token budget ([evidence](evidence.md#stream-only-servers-at---max-model-len-144)).
These figures are available memory, not the memory of the allocated KV blocks. About 5.0 GiB of that
difference is core's `inputs_embeds` buffer, which takes 5.14 GiB at 77,000 tokens with chunked
prefill off and 0.14 GiB at 2048 tokens with chunked prefill on: core sizes it as the token budget
times the model's hidden size, and this model's hidden size is the carrier width 17,927 (a 7-value
header plus the 17,920 samples of the largest chunk, 1120 ms), whatever chunk size the server runs.
With chunked prefill on, as those revisions ran, the buffer followed the 2048-token budget, not
`--max-model-len`.

At 320 ms on one A40 at FP32, core `9503e3b878` and plugin `4dbbc2c` running the serve command with
`--enforce-eager --no-async-scheduling` added reported 37.86 GiB of available KV cache memory with chunked prefill on and a 2048-token budget,
and 24.19 GiB with chunked prefill off and a 77,000-token budget; the encoder cache budget was
2048 and 77,000 tokens
([evidence](evidence.md#chunked-prefill-on-and-off-on-the-target-core)).

Every measurement on core `9503e3b878` in this manual with a plugin revision before `4dbbc2c` was
taken with chunked prefill off, because those revisions did not declare
`persistent_state_chunked_prefill`. The
measurements on the state-pool build and on core `cbf13fed4a` were taken with chunked prefill on,
which those cores turned on for the model by default.

### `--max-num-seqs` and graph memory

`--max-num-seqs` sets the number of requests the runner holds at once, and so bounds concurrent
streams and actively scheduled files; `--max-num-active-seqs`, when set, lowers the number core
admits. Each running request holds one state page, and core refuses to start when the KV cache
holds fewer pages than requests that can be active. `--max-num-seqs` also sets the size of the
segment graphs. Both graphed encoders, the default `dense-graphed` and `eager-graphed`, are
captured at their capture sizes up to `max_num_seqs` ([Encoder capture sizes](#encoder-capture-sizes)).
Under the serve command with the `eager-graphed` encoder (the default before v0.2.0rc2) at the
default capture sizes, retained memory grows about linearly (962,
1,756, 3,346 and 6,232 MiB at 64, 128, 256 and 512 rows at 320 ms, one A40, chunked prefill on), and
startup takes 35.5, 45.6, 92.2 and 183.4 s
([evidence](evidence.md#encoder-capture-sizes-on-the-target-core)). With one encoder graph per
CHUNK count, the behaviour of `encoder_capture_sizes` `"exact"`, it retained 1,544, 2,924, 5,690
and 11,170 MiB (chunked prefill on) and was ready in 76, 172, 535 and 1,938 s, about quadratic growth
([evidence](evidence.md#second-round-split-limit-and-plain-default)). The other figures in this
section were measured with one encoder graph per count. Under `--enforce-eager`, segment-graph
memory grows faster than linearly with `--max-num-seqs`, because core's split limit applies in the
profiling step where the model captures.

At 512 rows with chunked prefill on, device memory in use after ready (31,315 MiB) is below the startup peak (44,631 MiB).
The peak is transient, in the persistent-state profile execution. After the captures the extensible
KV cache keeps the warmup peak, 7.91 GiB at 512 rows with chunked prefill on, free for transient activations, plus a margin
of three quarters of it, and sizes the KV cache from the rest
([evidence](evidence.md#encoder-capture-sizes-on-the-target-core)).

The table gives two memory figures. Retained memory is what the captured graphs hold for the life
of the server. The capture peak is the device memory in use during capture, weights included.
Capture fails when the peak does not fit, even when the retained memory would.

Figures at 320 ms on one A40. The hook configuration row was measured with release `v0.1.0b2` on
the earlier state-pool build, whose core ran the model with chunked prefill on. The
`--enforce-eager` rows come from an unpublished measurement that recorded neither its build nor
its chunked-prefill setting
([evidence](evidence.md#tier-2-on-the-state-pool-build)):

| Runner configuration | `--max-num-seqs` | Retained | Capture peak (device memory in use) | Startup | Status |
| --- | --- | --- | --- | --- | --- |
| Hook configuration | 64 | 1,544 MiB (profiling capture), 716 MiB (serving capture) | 16,445 MiB (`nvidia-smi`, on the memory-profiling step) | ready 130.6 s after launch | tier 2 serving run, state-pool build, chunked prefill on |
| `--enforce-eager` | 32 | about 1.1 GiB | 7.0 GiB | about 41 s | unpublished measurement, chunked prefill not recorded |
| `--enforce-eager` | 64 | about 2.3 GiB | 18.3 GiB | about 78 s | unpublished measurement, chunked prefill not recorded |
| `--enforce-eager` | 128 | about 17.4 GiB | 44.4 GiB of 45 GiB | about 182 s | unpublished measurement, chunked prefill not recorded |

In the hook configuration run on the persistent state pool, with chunked prefill on, 35.74 GiB was
available for KV memory, and the KV budget admitted 65 requests. That figure is not a current
result: the persistent state pool reserves `max_num_seqs + 1` state pages by default, so 65 is its
fixed page count at `--max-num-seqs 64`, not a stream capacity of the target core. The largest
sampled step held 38 rows; no 64-row step was observed. Under `--enforce-eager` at 64 rows, 160 ms
retained 1.8 GiB and 80 ms retained 1.6 GiB (unpublished measurement; chunked prefill not
recorded).
On the target core, tier 2 recorded the retained segment-graph memory at every lookahead in both
configurations with chunked prefill off ([evidence](evidence.md#tier-2-on-the-target-core)): under
`--enforce-eager` it grows from 1,636 MiB at 80 ms to 5,882 MiB at 1120 ms.

If a segment-graph capture cannot allocate, startup fails and reports the capture's figures. The
remedies are a smaller `--max-num-seqs`, or the eager arms with `--enforce-eager`.

### Encoder capture sizes

The graphed encoder captures one graph per size of a list that `encoder_capture_sizes` in
`--hf-overrides` selects:

- `"vllm"`, the default: 1, 2, 4, the multiples of 8 below 256 and the multiples of 16 from 256,
  each below `--max-num-seqs`, then `--max-num-seqs` itself, the pattern of core's default CUDA
  graph capture sizes. At `--max-num-seqs` 64, 128, 256 and 512 the list has 11, 19, 35 and 51
  sizes. A step's CHUNK rows replay the graph of the smallest size that holds them; the idle rows
  are masked and reach no state page or output. Transcripts equal the eager arm's. With
  `eager-graphed`, the encoder's outputs equal the eager arm's bit for bit only under
  `VLLM_BATCH_INVARIANT=1`; the compiled default's graphs equal its compiled frames, which are not
  bitwise equal to the eager arm.
- `"exact"`: one graph at every count from 1 to `--max-num-seqs`; with `eager-graphed`, each is
  bitwise equal to the eager arm at the step's own count. Startup takes longer, about quadratically
  in `--max-num-seqs`: with `eager-graphed` at 320 ms on one A40, 76.0 s at 64 rows and 1,938.4 s at 512, against 35.5 s and 183.4 s with `"vllm"`, with
  the same transcripts ([evidence](evidence.md#encoder-capture-sizes-on-the-target-core)).

```bash
--hf-overrides '{"encoder_capture_sizes": "exact"}'
```

Transaction graphs run with either value. Any other value, and the retired key
`encoder_population_bucketing`, are refused.

### The eager arms

A segment arm is one execution variant of the encoder (`encoder_execution_arm`) or the RNN-T
decoder (`decode_dispatch_arm`). The default arms are the compiled `dense-graphed` encoder
([The compiled encoder](#the-compiled-encoder)), captured at its capture sizes
([Encoder capture sizes](#encoder-capture-sizes)), and the `dense-graphed` decoder,
captured at padded population tiers. Card translation declares both. Their graphs, the segment graphs, are captured for the
server's one lookahead only. The eager arms capture nothing. The tests use them as the reference for the graphed arms:

```bash
--hf-overrides '{"encoder_execution_arm": "eager", "decode_dispatch_arm": "dense-eager"}'
```

The overrides `encoder_execution_arm` `eager` and `decode_dispatch_arm` `dense-eager` select the
eager arms. Because they capture nothing, they need `--enforce-eager`. With the eager arms, startup
took about 25 s in the unpublished A40 measurement at 320 ms. To combine the eager arms with
another lookahead, put all the keys in one `--hf-overrides` object.

### The compiled encoder

The default encoder, `dense-graphed`, compiles the encoder transition with `torch.compile` and
captures it at the encoder capture sizes, as the `eager-graphed` encoder captures the uncompiled
transition. It runs under the serve command above, with no runner flag, and under
`--enforce-eager`. To run the uncompiled transition instead:

```bash
--hf-overrides '{"encoder_execution_arm": "eager-graphed"}'
```

At startup, before core profiles memory, it compiles a singleton frame and one batch-dynamic frame
for the server's lookahead: one for a single row and one for every row count from 2 to
`--max-num-seqs` (with `--max-num-seqs 1`, the singleton frame alone). It then captures every
encoder capture size from those frames, and checks each captured graph against the frame it
captures. No step compiles; a startup that would compile a further frame, or that runs with
`torch.compile` disabled, fails. On one A40 with `--max-num-seqs 64`, startup took 183 to 192 s
with it and 15 to 23 s with `eager-graphed`, and it retained 108 to 356 MiB more segment-graph
memory at 80 to 560 ms and 130 MiB less at 1120 ms (core `fab1cba836`, pre-release plugin
`5b582ed`, cuDNN IEEE FP32, chunked prefill off), which a fixed `--kv-cache-memory-bytes` must
leave room for. Its transcripts equalled `eager-graphed`'s at every chunk size from 80 to 1120 ms,
and its p95 and p99 latencies were no higher beyond run-to-run variation, measured with cuDNN in IEEE FP32 on pre-release plugin `5b582ed`; under PyTorch's TF32 default, which v0.2.0rc2 serves, the two arms were compared at 160 ms only, with label sequences equal on 400 of 400 streams and
`dense-graphed` latency lower at every percentile ([evidence](evidence.md#default-encoder-arm-on-an-a40)). The difference, about 190 s of startup
against about 20 s, is the expected compile time. Transaction graphs accept it; that pairing is
measured at 160 ms ([evidence](evidence.md#v020rc2-on-an-a40)) and at 80 ms
([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).

`chunk_bucket_graph_populations` is retired: a non-empty value is refused, naming transaction
graphs ([Transaction graphs (opt-in)](#transaction-graphs-opt-in)) as the replacement.

### Encoder precision

The encoder computes at FP16, and its attention and convolution state is stored at FP16. v0.2.0rc3
stores that state at FP32.
The rest of the model, all other stored state and `--dtype` stay at FP32. To compute the encoder and
store its state at FP32, as v0.2.0rc2 does by default, add this to the serve command:

```bash
--hf-overrides '{"experimental_encoder_compute_dtype": "float32"}'
```

To keep the FP16 encoder and store its state at FP32, as v0.2.0rc3 does by default, set the state's
precision alone:

```bash
--hf-overrides '{"experimental_encoder_state_dtype": "float32"}'
```

A server takes one `--hf-overrides` object, so merge the keys with any others. A `null`
value selects the default, and values other than `"float16"` and `"float32"` are refused, as is FP16
state with an FP32 encoder. The server logs both settings at startup, on a line that begins
`Encoder precision for`.

- The FP16 encoder converts this state to FP16 whenever it reads it. FP16 state is rounded once, when
  it is written; the compiled encoder can write unrounded values to FP32 state, which are rounded
  when a later chunk reads them. In a two-layer test on an A40 the compiled encoder's outputs were equal with
  either ([evidence](evidence.md#fp16-encoder-state-on-an-a40)).
- A state page takes 3,161,992 bytes instead of 6,307,720, so the same KV cache budget holds about
  twice as many streams' state.
- The FP16 encoder's outputs are not bit-identical to the FP32 encoder's, so a transcript can differ.
- With `VLLM_BATCH_INVARIANT=1` the default is FP32 for both, where the plugin's batch-invariance
  records were made.
- The results in the [evidence document](evidence.md) for v0.2.0rc2 and earlier are at FP32, and no
  acceptance tier covers the FP16 encoder yet. The FP16 encoder's accuracy and latency against FP32 are
  in the [v0.2.0rc3 record](evidence.md#v020rc3-on-an-a40), measured with its state stored at FP32.

### Decoder options (experimental, opt-in)

Two options change how the `dense-graphed` decoder runs its label trips. For each encoder frame the
decoder runs up to 10 trips, and most frames emit at most one label. Both options are off by default,
and startup refuses a configuration that sets both or gives either a value other than `true` or `false`.

- `experimental_decode_gate`: the device skips the trips after one in which no row emitted. The
  outputs are bit-identical to the default decode's. It needs PyTorch 2.14 or later (CUDA graph
  conditional nodes).
- `experimental_decode_compile`: `torch.compile` fuses each trip's kernels. The labels are equal to
  the default decode's, and the confidences and decoder state agree to rounding. In measurements at
  160 ms it added about 130 to 150 s of graph capture at startup.

```bash
--hf-overrides '{"experimental_decode_gate": true}'
```

Neither option has an effect with another `decode_dispatch_arm` or under `VLLM_BATCH_INVARIANT=1`.
With transaction graphs, the gate needs more capture memory at 160 ms: 5,912 MiB against 4,006 MiB for
128 row counts in one A40 measurement with chunked prefill off. The FP32 encoder, the gate and 256
transaction graphs together leave an A40 too little memory for 256 sessions at 160 ms: core refuses to start
with "The KV cache holds <n> requests of state that can't be recomputed". Keep the FP16 encoder, or leave the
gate off ([evidence](evidence.md#v020rc3-on-an-a40)). Do not profile a gated server with Nsight Systems'
`--cuda-graph-trace=node`: servers traced that way stopped with an illegal memory access. The cause is
not known. The fault has not occurred without that trace.

These options have exploratory measurements only and meet no acceptance tier. In one A40 round at
160 ms with 128 sessions, the gate's mean final p50 was 34.25 ms against 45.1 ms without it. The compiled
decode's gain in one round was not repeated beyond the threshold in the next.

### `--kv-cache-memory-bytes`

With the extensible KV cache off (`--no-enable-extensible-kv-cache`), core profiles memory and
sizes the KV cache, whose one group holds the state pages, from the remaining budget. The model
prepares its execution memory on core's memory-profiling step, so the budget includes that memory.
In the hook configuration, core's graph-memory estimate there also charges the profiling capture.

A fixed `--kv-cache-memory-bytes` changes this. Core takes the budget as given and charges neither
the model's execution memory nor the segment graphs (nor transaction graphs). Leave room for the
segment graphs and the execution memory. In the hook configuration, the startup log then carries a
WARNING with the uncharged bytes. The same WARNING appears when core's graph-memory estimate is
disabled (`VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0`) with the extensible KV cache off. Under the
extensible KV cache, core's default on CUDA, core sizes the KV cache from the memory left after
the capture, whatever the budget or estimate setting, and the startup log reports the same bytes
as measured in an INFO line.

### The multimodal processor cache

The plugin sets vLLM's multimodal processor cache to size 0 for this model on every configuration
it accepts, so `--mm-processor-cache-gb` has no effect; startup logs one INFO line that says so and
names any nonzero size it replaced. The cache avoids processing a repeated multimodal item again,
such as an image sent again in a chat. That purpose does not apply to streaming audio, and for this
plugin no processor or IPC reuse occurs. With the cache off and prefix caching off, core supplies a
per-request identifier for each audio item that has no explicit `multi_modal_uuids` entry, instead
of hashing its audio content; an explicit identifier stays unchanged. Core cannot tell an explicit
`--mm-processor-cache-gb` from its default, so the plugin replaces any value, as core does for
encoder-decoder models.

### Refused settings

The persistent-state model needs no prefix caching and a single device. Startup fails and names
each refused setting. The refused settings are:

- prefix caching set explicitly on;
- native burst (`experimental_native_burst`), which the state layer does not support;
- a non-empty `--masked-token-ids`, which the model's sampler cannot apply, since it reads no
  logits;
- speculative decoding, KV transfer, dual-batch overlap, sleep mode, the CuMem allocator,
  hierarchical sparse attention, fault tolerance or elastic expert parallelism;
- any of `tensor_parallel_size`, `pipeline_parallel_size`, `data_parallel_size`,
  `decode_context_parallel_size` or `prefill_context_parallel_size` other than 1;
- an outer runner that is in neither runner configuration;
- `supported_num_lookahead_tokens`, or a `num_lookahead_tokens` that is not 0, 1, 3, 6 or 13;
- a generation configuration with an EOS other than the park token, or a token limit
  (`max_tokens`) from the checkpoint's generation configuration or `--override-generation-config`;
  pass `--generation-config vllm`;
- with transaction graphs on, the conditions of
  [Transaction graphs](#transaction-graphs-opt-in) (segment arms, populations and block count).

### Transaction graphs (opt-in)

Transaction graphs replay a streaming step's device body and its scatters from CUDA graphs. The
option is `transaction_graph_populations`, off by default. Core captures the graphs, called cells,
through #67583's capture hook into its own graph pool. A step's live CHUNK rows replay the cell
captured at exactly their count `K`, which writes the step's output ring slot; the step's rows that
failed at planning take the rejected-row output inside the same cell. A step whose rows all failed
at planning runs no cell. A step that no cell covers runs wholly without transaction graphs, as the
option-off transaction, and is counted. Every covered step's outputs and resident
state must equal the option-off transaction's bit for bit. A chunk cell runs the encoder at the
capture size, and the decoder at the tier, that the option-off transaction uses for `K` CHUNK
rows, so the equality holds with either `encoder_capture_sizes` value.

The option is opt-in and has met no tier. Release `v0.1.0b2` did not meet tier 5, the
transaction-graph acceptance tier, on the state-pool build: the step rule and `U_api` failed at
80 ms and at 160 ms. Full tier 5 qualification remains outstanding; on the target core (historical), 32 served sessions with the
option on gave transcripts equal to the option off at 80 and at 160 ms
([evidence](evidence.md#runner-mode-matrix-on-the-target-core)). The
[evidence document](evidence.md#transaction-graphs-tier-5) gives the measured figures and what
passed and failed.

#### Serve command

<!-- @spec TXG-DOC-001 -->
```bash
vllm serve nvidia/nemotron-3.5-asr-streaming-0.6b \
    --dtype float32 \
    --config-format nemotron_asr_streaming \
    --tokenizer-mode nemotron_asr_streaming \
    --max-num-seqs 64 \
    --num-gpu-blocks-override 65 \
    --max-model-len 78773 \
    --hf-overrides '{"num_lookahead_tokens": 1, "transaction_graph_populations": [63]}'
```

The command runs the hook configuration (no `--enforce-eager`) at 160 ms (lookahead 1), with the
card's segment arms, the compiled `dense-graphed` encoder and the `dense-graphed` decoder, at the
default encoder capture sizes ([Encoder capture sizes](#encoder-capture-sizes)) and native burst
off. `--max-model-len 78773` sized a 600 s file at 160 ms under the historical file route; on the
release core it does not bound a file's length ([Sizing `--max-model-len`](#sizing---max-model-len)).
For 80 ms, set `num_lookahead_tokens` to 0 and `--max-model-len` to 82513. With the card's
`dense-graphed` encoder and chunked prefill off, on the release core, this command's engine
arguments at 80 ms captured 63 cells (1,404 MiB in
the serving capture, 428 MiB of it transaction graphs), replayed every step of 31 paced sessions
with no fallback, gave the same text and end-of-utterance positions as without the option on 200
of 200 streams, and lowered final latency p50 / p95 from 104.2 / 150.2 ms to 81.2 / 111.7 ms
([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).

The command sets no runner flag and no scheduling flag, as the README's serve command does: core
resolves asynchronous scheduling and reduces its default runner mode to NONE for this model.
Transaction graphs accept either graphed encoder, the card's default `dense-graphed` or
`eager-graphed`, with the `dense-graphed` decoder. With the `dense-graphed` encoder at 160 ms, on
one A40 at `--max-num-seqs 64` with 31 paced sessions, transcripts equalled those of the same
server without transaction graphs on 200 of 200 utterances, no step fell back, and final latency
p50 / p95 / p99 was 57.0 / 75.4 / 81.3 ms against 79.4 / 108.0 / 124.0 ms
([evidence](evidence.md#v020rc2-on-an-a40)). The other measurements in this section ran with the
`eager-graphed` encoder. The option accepts every scheduling setting and every runner mode the hook
configuration accepts, so `--no-async-scheduling` and `-cc.cudagraph_mode none -cc.mode none` are
optional. Earlier releases required those flags with transaction graphs on. On the stage 1 build
(core `9503e3b878`, plugin `695a7ce`), one A40 ran this command's flags with the `eager-graphed`
encoder, without
`--num-gpu-blocks-override`, so under core's default KV-cache sizing, at 80 and 160 ms: the served
transcripts at 32 and 64 sessions equalled those of the same command without the option, no step
fell back, and core resolved asynchronous scheduling. Under a profiled budget at 80 ms the
profiling capture ran over 64 pages
([evidence](evidence.md#the-transaction-graph-option-under-the-plain-serve-command)). The other
results below ran with `-cc.cudagraph_mode none -cc.mode none --no-async-scheduling`.

The option starts under every KV-cache sizing core offers: core's default, the extensible KV
cache; a profiled budget with `--no-enable-extensible-kv-cache`; a fixed
`--num-gpu-blocks-override`; and a fixed `--kv-cache-memory-bytes`. Every capture addresses only
block 0 of the state pages, the one page core backs at every capture, and the cells reach each
held page by its block ID when they replay. The command fixes the block count:
`--num-gpu-blocks-override 65` holds the null block and one page for each of the 64 requests that
`--max-num-seqs 64` lets be active. On the stage 1 build (core `9503e3b878`), an installed-engine
check on an A40 at 80 and 160 ms, with graph population 8 and an admission limit of 8
(`--max-num-seqs 8`), shows that under the extensible KV cache, a profiled budget and a fixed
override, one stream and each test file served alone produce transcripts equal to the same
server's with transaction graphs off
([evidence](evidence.md#block-0-capture-under-every-kv-cache-sizing)); no KV-cache sizing carries
a tier 5 claim on that build (below).

The state pages must number at least the admission limit plus one (`--max-num-active-seqs`, or
`--max-num-seqs` when it is unset). Core refuses fewer when it builds its scheduler, after the
captures, so the plugin refuses an override below that count at startup; to run a smaller
override, lower the admission limit with it. Under a fixed or profiled budget the plugin refuses
a smaller page count when the serving capture first reads the state pages, before it captures any
cell. Under the extensible KV cache the final count is known only after the capture, and core's
scheduler refuses a count that is too small ([Troubleshooting](#troubleshooting)). Under the
override, core still runs its graph-memory estimate, over a profiling KV cache of 65 blocks, and
under a profiled budget with the extensible KV cache off, over a profiling KV cache of
`min(max_num_seqs, max_cudagraph_capture_size)` blocks under the command's reduced runner mode
(64 here), or one block under `-cc.cudagraph_mode none`. The cells capture over block 0 of it in
every case.
A fixed `--kv-cache-memory-bytes` runs no estimate, and under core's default sizing core sizes
the KV cache after the captures, from the memory they leave
([Memory and the startup log](#memory-and-the-startup-log)).

`transaction_graph_populations` lists distinct step populations. Each is an integer from 1 to
`min(max_num_seqs, max_num_batched_tokens)` and at most core's admission limit
(`--max-num-active-seqs`, or `--max-num-seqs` when it is unset): core never runs a step with more
rows than that limit, so a larger entry would capture cells that never replay, and startup
refuses it. The largest entry, `N`, fixes the cell inventory: one cell at every count from 1 to
`N`, `N` cells in all. The other entries change no capture,
so `[63]` and `[1, 31, 63]` capture the same cells. An absent key or an empty list turns the option
off. Any other malformed value is refused.

On the state-pool build, before input-driven streams, the tier 5 run on one A40 verified that
`N` = 63 and `--max-num-seqs 64` fit at 80 ms and at 160 ms: the `N = 63` engines captured 126
cells per capture (a chunk and an echo cell per count) and served the
tier 5 `Q` and `M` workloads with no fallback. No block count or `N` has been verified on the target
core.

Tier 5 chooses `N` as the smallest count of at least 63 that fits and for which steps with `K ≤ N`
make up at least 99 % of served steps. On the state-pool build at `N` = 63, steps with `K ≤ N` and
`E ≤ N` made up 100 % at 80 ms and 99.84 % at 160 ms. Input-driven streams have not been
qualified at tier 5. The
[evidence document](evidence.md#the-k-e-histogram-and-the-choice-of-n) gives the `(K, E)`
histogram.

The same rule below 63 carries no tier 5 claim. On the same build, with chunked prefill on, it gave
a deployment `N` of 44 at 80 ms (99.10 %; serving capture 832 MiB call total, 268 MiB transaction
total) and of 36 at 160 ms (99.07 %; 794 and 180 MiB).

#### Memory and the startup log

A fixed `--kv-cache-memory-bytes` must leave room for the transaction graphs and the segment
graphs. Core does not charge them under a fixed budget, and the startup log reports the uncharged
bytes in a WARNING. Under core's default KV-cache sizing, the extensible KV cache, core runs no
estimate: it sizes the KV cache after the captures, from the device memory they leave, and the
startup log reports the graph totals as measured in an INFO line, a budget that a startup plan
sets there included. A fixed or profiled budget that holds fewer state pages than the admission
limit plus one fails startup when the serving capture first reads the state pages, before it
captures any cell; the remedies are a larger `--kv-cache-memory-bytes`, a larger
`--num-gpu-blocks-override`, under a profiled budget a larger `--gpu-memory-utilization`, or a
lower admission limit, never a smaller budget. Under `--num-gpu-blocks-override`, and under a
profiled budget with the extensible KV cache off, core's graph-memory estimate charges the
profiling capture, and startup fails if the serving capture retains more than the profiling
capture. Some of the profiling capture's memory is not returned when its graphs are released, and
the serving capture's figure leaves it out. The serving capture's log line reports that memory and
the sum, and startup logs a WARNING if the sum is more than the profiling capture retained.

Each capture logs one INFO line with the cells, `N`, the call and transaction totals, the transient
peak and the capture time. Post-warmup verification logs one INFO line when it passes. Shutdown
logs one INFO line with replays, covered steps and fallbacks by reason. Startup captures the `N`
cells twice when core's graph-memory estimate runs, in addition to the segment graphs' two
captures, and once otherwise. On the A40 with the state-pool build,
each capture took about 70 to 74 s. If startup exceeds `VLLM_ENGINE_READY_TIMEOUT_S` (default
600 s), raise it ([Operations](#engine-ready-timeout)).

#### Limits

- One geometry (lookahead and chunk duration) per server, fixed at startup. Transaction graphs
  capture at that geometry, whichever of 80, 160, 320, 560 and 1120 ms it is (TXG-CFG-021). They
  are measured at 80 and 160 ms only; 320, 560 and 1120 ms have no qualification record yet
  ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).
- `N` is bounded by `max_num_seqs`, by `max_num_batched_tokens` and by core's admission limit
  (`--max-num-active-seqs`). A fixed block count or budget, when set, must hold at least the
  admission limit plus one state pages.
- Startup with a refused setting is refused, naming each unmet condition and its remedy
  ([Troubleshooting](#troubleshooting)). Scheduling and the runner mode are not conditions of the
  option.
- Steps with more than `N` CHUNK rows (`chunk-uncovered`) run without transaction graphs and are
  counted.
- A step whose structural inputs differ from its cells' (`signature`) also runs without transaction
  graphs and is counted. On plugin-packed input, a nonzero `signature` count is a defect. A step
  whose rows carry endpoint policies, whatever their windows, replays its cells like any other step:
  each row's policy is a per-row input of the cell.
- A step that holds a row of more than one token (`multi-token`) runs without transaction graphs and
  is counted; that row's request fails. Only a direct engine client sends such a row.
- `transaction_graph_counters` reads the counters, including the `(K, E)` histogram. Under a
  multiprocess engine it runs on the worker through `AsyncLLM.collective_rpc`, which needs
  `VLLM_ALLOW_INSECURE_SERIALIZATION=1` in the engine's environment to send a function.
- `--enforce-eager` with `transaction_graph_populations` is refused, because core runs no capture
  hook under `--enforce-eager`.
- Native burst is refused on the state layer, with or without transaction graphs.
- Segment arms other than a graphed encoder (`dense-graphed` or `eager-graphed`) and the
  `dense-graphed` decoder are refused. The compiled `dense-graphed` encoder with transaction graphs
  is measured at 80 and 160 ms ([evidence](evidence.md#v020rc2-on-an-a40); [evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).
- On a core whose `ModelState` lacks the state-group layout accessor `state_group_layouts`, the
  option is refused.
- No frontend serving with the option is qualified: the stage 2 round ran with the option off.
  The server needs a frontend release that opens streams by locale only.
- Tier 4 (mixed load) must be claimed separately with the option on. It has not been run with the
  option on, on any build.

## Clients

The examples use a 16 kHz mono 16-bit PCM WAV file, `sample.wav`. To convert another file:

```bash
ffmpeg -i input.mp3 -ar 16000 -ac 1 -c:a pcm_s16le sample.wav
```

Clients name the model as the server serves it: `nvidia/nemotron-3.5-asr-streaming-0.6b`, or the
first name given to `--served-model-name`. The client examples below have not been run as written
against the release core; the v0.2.0rc2 round drove `/v1/realtime` with the harness's own client.

### Core `/v1/realtime`

Core's realtime WebSocket is at `ws://<host>:8000/v1/realtime`. vLLM's example
client
[`openai_realtime_client.py`](https://github.com/pdtgct/vllm/blob/fab1cba8362a36f888c1fccd2c4e9f6c5b881782/examples/speech_to_text/realtime/openai_realtime_client.py),
at the release core's commit, uses this event sequence:

1. The server sends `session.created`.
2. The client sends `session.update` with `"model"` set to the served model name.
3. The client sends `input_audio_buffer.commit` to start the stream.
4. The client sends `input_audio_buffer.append` events, each carrying base64 PCM16 audio at 16 kHz
   in `"audio"`.
5. The client sends `input_audio_buffer.commit` with `"final": true` to end the input.
6. The server sends `transcription.delta` events with text in `"delta"`, then one
   `transcription.done` with the whole transcript in `"text"`. A generation failure arrives instead as one
   `error` event with code `processing_error`, with no `transcription.done` for that transcription.

On this route the model runs at the server's lookahead. It uses the locale `auto` when the card's
locale table has it, and otherwise the table's only locale. Core's behaviour on this route
matters in three ways:

- Core sends `session.created` when it accepts the connection, before it admits the stream. It
  admits the stream when the first `input_audio_buffer.commit` starts generation. A server that
  cannot admit it (reason `active_limit`, at core's admission limit, or `engine_paused`) answers
  that commit with an `error` event (`"type": "error"`) whose `code` is `processing_error` and
  whose message, in `error`, names the reason. A
  server at its admission limit therefore does not refuse a client at connection.
- An input that core refuses ends the stream with an error. When the model fails a stream's row
  (for example a unit at another lookahead, or a malformed unit from a client that bypasses the
  plugin's packer), core ends that request alone with finish reason `error`; the server's other
  streams continue.
- Core sends `transcription.done` when the engine's output for the stream ends normally, a stream
  stopped at a length cap included. When generation raises instead (an input that core refuses,
  or a model-row failure such as `model_failure` or `row_bound_exceeded`), core sends one `error`
  event with code `processing_error` and the exception's sanitized message, after the deltas
  already sent, and no `transcription.done`. Treat that `error` event as the end of the current
  transcription; a client that waits for `transcription.done` after it waits forever.

You can run vLLM's example against the server directly. It imports from `vllm`, so run it in the
vLLM environment, from the directory that holds the `vllm` checkout of the installation step:

```bash
python vllm/examples/speech_to_text/realtime/openai_realtime_client.py --model nvidia/nemotron-3.5-asr-streaming-0.6b --audio_path sample.wav
```

The example reads the file through vLLM's `load_audio`, which needs the packages of vLLM's `audio`
extra, such as `soundfile` or `av` (FFmpeg). Without them, use the client below.

The following client is adapted from that example. It reads the WAV file with the standard library
and sends audio at real-time pace, as a live source does:

```python
import asyncio
import base64
import json
import wave

import websockets

MODEL = "nvidia/nemotron-3.5-asr-streaming-0.6b"
CHUNK_BYTES = 3200  # 100 ms of 16 kHz 16-bit mono audio


async def main() -> None:
    with wave.open("sample.wav", "rb") as wav:
        assert wav.getframerate() == 16000 and wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        pcm = wav.readframes(wav.getnframes())

    async with websockets.connect("ws://localhost:8000/v1/realtime") as ws:
        created = json.loads(await ws.recv())
        assert created["type"] == "session.created", created
        await ws.send(json.dumps({"type": "session.update", "model": MODEL}))
        await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        async def send_audio() -> None:
            for start in range(0, len(pcm), CHUNK_BYTES):
                chunk = base64.b64encode(pcm[start : start + CHUNK_BYTES]).decode()
                await ws.send(
                    json.dumps({"type": "input_audio_buffer.append", "audio": chunk})
                )
                await asyncio.sleep(0.1)
            await ws.send(json.dumps({"type": "input_audio_buffer.commit", "final": True}))

        sender = asyncio.create_task(send_audio())
        while True:
            event = json.loads(await ws.recv())
            if event["type"] == "transcription.delta":
                print(event["delta"], end="", flush=True)
            elif event["type"] == "transcription.done":
                print(f"\nFinal: {event['text']}")
                break
            elif event["type"] == "error":
                print(f"\nError: {event['error']}")
                break
        await sender


asyncio.run(main())
```

Install its one dependency with `pip install websockets`.

### Core `/v1/audio/transcriptions`

Core's file route is `POST /v1/audio/transcriptions`. The model refuses it on every core
([Limits](#limits-and-the-support-boundary)); send files to a frontend's file routes instead. The
examples below are for plugin releases before v0.2.0rc1, whose model served this route on cores
before input-driven streams. With `curl`:

```bash
curl -s localhost:8000/v1/audio/transcriptions \
    -F model=nvidia/nemotron-3.5-asr-streaming-0.6b \
    -F file=@sample.wav \
    -F language=en
```

With the OpenAI Python client (`pip install openai`):

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

with open("sample.wav", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="nvidia/nemotron-3.5-asr-streaming-0.6b",
        file=audio,
        language="en",
    )
print(result.text)
```

`language` is optional. Without it, the model uses the `auto` locale when the card's locale table
has it, otherwise the table's only locale; if neither exists, it refuses the request. With
`language`, the model maps the language to a locale of the table.

A language whose locales use several rows of the table, such as `zh`, is refused unless
`language_locales` in `--hf-overrides` names its locale, for example
`{"language_locales": {"zh": "zh-CN"}}`. Startup logs a WARNING for each such language. A request
may also name an exact locale in `vllm_xargs` as `{"locale": "en-GB"}`.

Under those releases, the file ran at the server's lookahead. The model refused with HTTP 400 a
task other than transcription, a text prompt, hotwords, a target language and an unmappable
language. It refused beam search (`use_beam_search`) and any client completion limit
(`max_completion_tokens`) only on a core that carried vllm#67151
([Limits](#limits-and-the-support-boundary)). Core refused `verbose_json` and timestamps for this
model.

### Stage 2: the frontend's routes

The [`vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend) plugin serves Riva gRPC
`StreamingRecognize` and `Recognize`, the Riva Realtime WebSocket and a file route,
`POST /plugins/riva/v1/audio/transcriptions`, in the same process as core's routes
([frontend `docs/deployment.md`](https://github.com/pdtgct/vllm-riva-frontend/blob/v0.5.0rc2/docs/deployment.md)).
Its streaming routes use this plugin's session factory. The release core carries RFC 2, so it
serves the frontend's routes; the earlier stage 2 build is `bd06e77e05`
([The builds](#the-builds)).

Install the release core and the plugin as [Installation](#installation) gives them. Install the
frontend's runtime distribution at the commit of release `v0.5.0rc2` (`1f7a89a`), never
`vllm-riva-frontend-dev`:

```bash
pip install "git+https://github.com/pdtgct/vllm-riva-frontend.git@1f7a89a87dddef521c83a50e36fd95c755414109"
```

The following command is historical: it uses the serving configuration of the A40 stage 2 round of 2026-12-08, run on the earlier stage 2 build with frontend `v0.4.0b4`, the plain
serve command at 320 ms plus the frontend's settings, with default provenance metadata
(`deployment_image` and `pin` at their defaults):

```bash
VLLM_PLUGINS=riva_frontend,nemotron_asr_streaming \
vllm serve nvidia/nemotron-3.5-asr-streaming-0.6b --served-model-name nemotron-asr --port 8000 \
    --dtype float32 \
    --config-format nemotron_asr_streaming \
    --tokenizer-mode nemotron_asr_streaming \
    --max-num-seqs 64 \
    --max-model-len 77000 \
    --shutdown-timeout 60 --endpoint-plugin-drain-timeout 50 \
    --additional-config '{"riva_frontend": {"grpc_bind": "0.0.0.0:50051"}}'
```

The round also set `deployment_image` and `pin` under `riva_frontend` in `--additional-config`,
served the card's snapshot path, and set `VLLM_ENGINE_READY_TIMEOUT_S=1800`; the [round record](evidence.md#tier-1-and-the-stage-2-recognize-round-on-plugin-5f1ca15) names the
harness commit that holds its exact command. The command sets neither `--enforce-eager` nor
`--no-async-scheduling`. The frontend's deployment guide at v0.4.0b4, the version the round used, shows
`--enforce-eager --no-async-scheduling --no-enable-prefix-caching`; those flags are not this
plugin's serve command, and the frontend repository owns that guide. The guide describes the
frontend's routes, its drain on shutdown and its security settings. The v0.2.0rc2 round ran the
frontend on the release core with frontend v0.5.0rc1 at 160 ms (`num_lookahead_tokens` 1 in
`--hf-overrides`); its record names the harness commit that holds that command
([evidence](evidence.md#v020rc2-on-an-a40)).

The 2026-12-08 round established equivalence at matched `en-US` settings. Core's route with
`language=en` and `vllm_xargs={"locale": "en-US"}` was the baseline for `Recognize`, which sent the
locale `en-US` and then ran through core's transcription service. The `en-US` and no-language
whole-file transcripts matched on 1 of 8 clips; the no-language file route used the default
locale.

#### Transcript text rules

The frontend opens its streams with `punctuation_cleanup=True`. The session then applies these
text rules: no report begins with punctuation, a run of marks with only
spaces between them keeps one, no text holds a run of two spaces, no final ends with a space (the
space moves to the start of the next final), and no leading space comes before a Han, Hiragana or
Katakana first word. The session builds text only from the model's labels, which follow the NeMo
reference. A client that expects post-processed text must allow for the following:

- **Sentence marks.** The model emits a sentence's closing mark with what follows it: the next
  word or the end of the audio. A mark belongs to the segment that is open when it arrives, and a
  mark that opens a segment is removed, so a final that ends at a pause often has no closing mark.
  The session writes no mark that no label carries.
- **Letter case.** The session keeps the model's letter case, or lowercases the text when it
  strips punctuation. It does not capitalise the first word of a final, including the word after a forced end of utterance.
- **Forced end of utterance inside a word.** The session keeps every label before the forced
  boundary, so a final can end inside a word, and resets no model state.
- **Inverse text normalisation.** None. The frontend accepts `verbatim_transcripts=false` and the
  transcript does not change.

## Operations

### Startup log lines

The plugin logs these lines at startup, among core's own lines. The package places its loggers
under vLLM's `vllm` logger, so vLLM's default logging configuration shows them and
`VLLM_LOGGING_LEVEL` sets their level. Each record retains the plugin module's logger name; the
configured formatter determines whether that name appears in the output. A custom configuration in
`VLLM_LOGGING_CONFIG_PATH` that leaves `disable_existing_loggers` true disables the plugin's
loggers that exist when it is applied, but not loggers created afterward, so which plugin lines it
suppresses depends on import order. To avoid that, set `disable_existing_loggers` to false or name
the `vllm_nemotron_asr_streaming` logger; a level, handler or `propagate` setting the configuration
gives that logger stays in effect. With
`VLLM_CONFIGURE_LOGGING=0`, vLLM installs no handler, and the application's own logging
configuration decides where the plugin's lines go.

| Level | Message begins | When |
| --- | --- | --- |
| INFO | `Starting Nemotron persistent-state profile execution with <n> rows` | the model's profile execution on core's memory-profiling step |
| INFO | `Nemotron segment graphs: <runner> runner, <capture>; encoder_execution_arm ..., decode_dispatch_arm ...; encoder_capture_sizes ... (<n> sizes, largest <m>); geometry ... (lookahead ...); max_num_seqs ...; retained ..., capture time ... s` | each segment-graph capture |
| INFO | `Nemotron graphed arms run eagerly on <device>, a platform or device without static graphs` | graphed arms requested on a device that cannot capture graphs |
| WARNING | `Serving lookahead <r> (<ms>), a geometry the checkpoint does not declare` | lookahead 1 on the published card |
| INFO | `Multimodal processor cache off for Nemotron3_5AsrStreamingForRNNT (mm_processor_cache_gb 0[; replaced <size>]): ...` | every accepted configuration; `; replaced <size>` appears when the size was not 0 |
| WARNING | `Nemotron segment graphs were not charged to the budget` | the hook configuration with the extensible KV cache off and either a fixed budget or core's estimate disabled; under the extensible KV cache an INFO line reports the same figures as measured, because core sizes the KV cache from the memory left after the capture |
| WARNING | `Complete-file requests for language <code> cannot be mapped to a prompt row` | each language that needs a `language_locales` entry; the message names core's file route, which refuses every file in this release |
| INFO | `Nemotron transaction graphs (...): the <capture> capture captured <n> cells ...` | each transaction-graph capture, with the call and transaction totals, the transient peak and the capture time |
| INFO | `Nemotron transaction graphs (...): post-warmup verification passed for <n> cells ...` | after warmup, with transaction graphs on |

In the hook configuration with core's graph-memory estimate running, each segment-graph capture
runs twice: a profiling capture, which the estimate charges, and a serving capture. Under core's
default KV-cache sizing and under a fixed budget it runs once, as the serving capture. At shutdown with transaction graphs on, the
plugin logs one INFO line with replays, covered steps and fallbacks by reason.

### Readiness checks

| Check | Ready when |
| --- | --- |
| `curl -sf localhost:8000/health` | HTTP 200 |
| `curl -s localhost:8000/v1/models` | lists the served model |

The release core carries RFC 2, which adds a `/ready` route; the target core has none. `/health` stays unauthenticated under
`--api-key`, so use it for a liveness probe that cannot send a token.

Startup takes about 3 minutes at `--max-num-seqs 64` with the default compiled encoder (under a minute with `eager-graphed`), because the encoder compiles, core profiles memory and the model captures its graphs.
[`--max-num-seqs` and graph memory](#--max-num-seqs-and-graph-memory) gives measured startup times.

### Core's audio file caps

Core's upload and decode caps are operator settings, not the model's:

| Variable | Default |
| --- | --- |
| `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` | 25 |
| `VLLM_MAX_AUDIO_DECODE_DURATION_S` | 600 s |
| `VLLM_MAX_AUDIO_DECODE_BYTES` | 256 MiB |

Raise them for long files. Under the historical core file route, `--max-model-len` had to rise with
the duration; on the release core it bounds no stream's length. A frontend checks its own
file limits against these at startup; its deployment guide states the rules.

### Engine ready timeout

`VLLM_ENGINE_READY_TIMEOUT_S` (default 600 s) bounds how long the API server waits for the engine to
become ready. Graph capture counts against it. With transaction graphs on, startup captures `N`
cells twice when core's graph-memory estimate runs, in addition to the segment graphs' two
captures, and once otherwise; on the state-pool build the tier 5
servers were ready 179 to 221 s after launch. If startup exceeds the timeout, raise it.

### Host CPU clocks

The API server's main thread and the engine's Python threads are each busy for only part of a
160 ms chunk period. Under a demand-driven cpufreq governor such as `schedutil`, a CPU that runs
a thread in short bursts can stay at a low clock, and the thread then takes longer for the same
work. On the measured hosts (below) this raised final latency at 64 and 128 streams. Hold the
clocks with the host's own mechanism, set by the operator for the whole server:

1. **The `performance` governor**, where the operator controls the host. With it, cpufreq selects
   the highest frequency within `scaling_max_freq` on each policy
   ([cpufreq](https://www.kernel.org/doc/html/latest/admin-guide/pm/cpufreq.html)). Set it on
   the CPUs that the API server and the engine run on, for example
   `cpupower frequency-set -g performance`, or write `performance` to each policy's
   `scaling_governor` in sysfs. Check it with
   `cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`.
2. **A utilization clamp minimum on the server's cgroup**, where the host keeps `schedutil`. Write
   a percentage to `cpu.uclamp.min` of the cgroup v2 group that holds the vLLM server's processes,
   for example `echo 100 > <group>/cpu.uclamp.min` (`max` is also accepted). The value applies
   to every process in the group, including processes started later, and a task inherits it when its own minimum
   is lower ([cgroup v2](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html#cpu-interface-files),
   [utilization clamping](https://www.kernel.org/doc/html/latest/scheduler/sched-util-clamp.html#cgroup-interface)).
   A utilization clamp changes the frequency only under the `schedutil` governor. It needs a kernel
   with utilization clamping for task groups, a non-root group with the `cpu` controller enabled, and a
   `kernel.sched_util_clamp_min` sysctl that is not below the requested value. Read the
   file back to confirm it, and read `scaling_cur_freq` under load to confirm that the clock rose.

Neither mechanism is set by the plugin or by vLLM. Both raise the host's power draw while the
server is idle. Apply them only to the server's CPUs or cgroup, not to the whole host. A
utilization clamp minimum can also raise the clock of other tasks that share a CPU with a clamped
task; the measurements below recorded no such cost, but did not test for it.

**Where the operator cannot control the clocks**, as on a rented container without access to the
governor or the cgroup, run the mp executor (`--distributed-executor-backend mp`) and pin every
thread of the EngineCore process to one CPU on the GPU's NUMA node (`taskset -a -pc <cpu>
<EngineCore pid>`). Under mp the worker's main thread was busy most of the time and ran at
3,178 to 3,381 MHz without a floor in the clock round. This leaves the API server's thread at its demand-driven
clock, which the measurements below show still costs latency.

What the measurements show, and their limits:

- G160 clock round (`pdtgct/nemotron-omni-port` `experiments/2026-12-24-g160-clock-a40/`, PR 257),
  2026-12-23. One A40 pod on an Intel Xeon Gold 6342 host with `schedutil` and `intel_cpufreq`.
  One API server, the Riva gRPC frontend and NVIDIA's C++ streaming client, with FP16 encoder
  compute and state. It measured p50 of the client's per-chunk latency, mean of two servers:
  - With the mp executor and the pin, a floor on the API server's threads lowered p50 from 90.1
    to 52.7 ms at 64 streams and from 98.1 to 81.6 ms at 128.
  - In-process and unpinned, floors on both the API server's and the engine's threads lowered it
    from 109.5 to 50.5 ms and from 132.6 to 83.9 ms. With both floors on, mp with the EngineCore
    pin against in-process showed no change beyond the round's bound at 64 and 128 streams; mp
    without the pin was slower than in-process at 64 streams (53.4 against 50.5 ms, bound 2.5 ms)
    and showed no change at 128. Equal requested floors are not equal achieved clocks.
  - Accuracy was unchanged.
- The round set the floor per thread with `sched_setattr`. The governor and the cgroup file
  recommended above were not measured. Both request the same top frequency, but the measured
  numbers come from the per-thread floor.
- The pin and an API server floor also met the hill-climb gate at 256 sessions on the realtime
  WebSocket route (HC-60, HC-61 and HC-63 in `pdtgct/vllm-omni-notes`
  `docs/topics/hill-climb-findings.md`). Each of those results is from one pod type.
- A requested floor does not guarantee the achieved clock. Thermal and power limits still apply,
  and hyperthread siblings share a core's clock. Other hosts, other CPU vendors, `intel_pstate` in
  active mode and virtual machines whose host sets the clock are not measured.

## Troubleshooting

The plugin collects configuration refusals and raises them together as one `ValueError`, so one
failed start names every problem. The message begins with one of these prefixes:

- `Nemotron3_5AsrStreamingForRNNT configuration refused: `: the served model configuration;
- `Nemotron3_5AsrStreamingForRNNT refuses this engine configuration: `: the engine settings;
- `the Nemotron streaming model state refuses this engine configuration: `: the engine settings,
  checked again when the model state is built.

| Message fragment | Meaning | Remedy |
| --- | --- | --- |
| `requires a vLLM build with RFC 1's state layer and vllm#67583's model-state hooks; this build lacks ...` (raised by `register()`) | the installed vLLM is not the release core: a released vLLM, the state-pool build, or another build without the state layer | install the build of [Builds and compatibility](#builds-and-compatibility) |
| `the installed vLLM lacks adapter dependencies of vllm-nemotron-asr-streaming: ...` | a vLLM interface the model adapter imports is missing | the same |
| `the installed vLLM's ModelState lacks the model-state hooks ...; the plugin requires vllm#67583's model-state hooks` | a build without #67583 | the same |
| `enforce_eager is off, so the hook configuration is required; unmet: ...` | no `--enforce-eager`, and the hook configuration is incomplete; the message lists each unmet condition | add `--enforce-eager`, or the missing `-cc.cudagraph_mode none` / `-cc.mode none` |
| `no graph core's capture hook captures is selected` | the hook configuration with only eager arms | add `--enforce-eager` |
| `encoder_capture_sizes ... is not supported for this model` | an unknown value | set `encoder_capture_sizes` `"vllm"` or `"exact"` |
| `chunk_bucket_graph_populations is not supported for this model` | the retired key with a non-empty value | remove it; transaction graphs (`transaction_graph_populations`) replace CHUNK-bucket graphs |
| `experimental_decode_gate ... is not supported for this model` (or `experimental_decode_compile`) | the value is not a boolean, for example `"false"` in quotes | set the option to `true` or `false` |
| `experimental_encoder_compute_dtype ... is not supported for this model` (or `experimental_encoder_state_dtype`) | a value other than `"float16"` or `"float32"` | set one of the two, or remove the key |
| `experimental_encoder_state_dtype 'float16' needs the FP16 encoder` | FP16 state with an encoder that computes at FP32, set or by `VLLM_BATCH_INVARIANT=1` | remove the key, or set `experimental_encoder_compute_dtype` to `"float16"` |
| `experimental_decode_compile and experimental_decode_gate cannot both be set` | both are on | remove one of them |
| `encoder_population_bucketing is not supported for this model` | the retired key | remove it; `encoder_capture_sizes` selects the sizes |
| `prefix caching must be False` | set explicitly on | remove the setting |
| `experimental_native_burst` ... not supported on the state layer | native burst set | remove `experimental_native_burst` |
| `masked_token_ids is not supported for this model` | `--masked-token-ids` set to a non-empty list; the model's sampler reads no logits, so a mask core fills into them would change nothing | remove `--masked-token-ids` |
| `The KV cache holds <n> requests of state that can't be recomputed, fewer than the <m> that can be active` (core's message) | the KV cache holds fewer state pages than requests that can be active | lower `--max-num-seqs` or `--max-num-active-seqs`, or raise `--num-gpu-blocks-override` or the budget |
| `speculative decoding must be off`, `KV transfer must be off`, `sleep mode must be off`, `CuMem must be off`, and similar | a [refused setting](#refused-settings) | remove the setting |
| `<name> must be 1` | a parallel size other than 1 | serve on one device |
| `supported_num_lookahead_tokens ... is refused` | a server serves one lookahead | remove it; use `num_lookahead_tokens` |
| `num_lookahead_tokens ... is not an implemented right context (one of 0, 1, 3, 6, 13)` | an unimplemented lookahead | use one of the listed values |
| `the server's lookahead is not set` | the checkpoint sets no default lookahead | set `num_lookahead_tokens` in `--hf-overrides` |
| `max_model_len <n> is below 143` | too small for one stream unit | raise `--max-model-len` ([sizing](#sizing---max-model-len)) |
| `the default sampling parameters set max_tokens` | a token limit from the generation configuration | pass `--generation-config vllm` and remove any token-limit `--override-generation-config` |
| `the generation configuration has eos_token_id ...` | an EOS other than the park token | pass `--generation-config <dir>` whose `generation_config.json` has no other EOS |
| `language_locales entry ...` | an entry that names no locale of the table, or a locale of another language | correct the entry |
| `Nemotron segment-graph capture failed (...)` | a segment-graph capture could not allocate; the message names the graph, the memory retained so far, the budget setting and remedies | a smaller `--max-num-seqs`; the eager arms with `--enforce-eager`; with a fixed budget, a smaller `--kv-cache-memory-bytes`; in the serving capture, a lower `--gpu-memory-utilization` |
| `the serving capture retains more graph memory than the profiling capture core charged to the budget` | the hook configuration's serving capture exceeded its charge | the remedies the message lists |
| WARNING `the process holds more graph memory than the profiling capture core charged to the budget` | the serving capture plus the memory kept from the profiling capture exceeded the charge; startup continues | the remedies the message lists |
| `transaction_graph_populations is refused under --enforce-eager` | core runs no capture hook there | remove `--enforce-eager` (hook configuration) or remove the key |
| `dense-graphed encoder warm-up compiled frames ... expected ...` | `torch.compile` disabled (`TORCHDYNAMO_DISABLE` or `TORCH_COMPILE_DISABLE`) with the default compiled encoder | enable `torch.compile`, or set `encoder_execution_arm` `eager-graphed` in `--hf-overrides` |
| `transaction_graph_populations needs a graphed encoder and the dense-graphed decoder` | an eager or `compiled-static` encoder, or a decoder other than `dense-graphed`, with transaction graphs | remove the arm override |
| `transaction_graph_populations cannot be combined with experimental_native_burst` | both are set | remove `experimental_native_burst`, which the state layer refuses in any case |
| `transaction_graph_populations ... is refused: ...` | a malformed population list (not an int, duplicate, out of range) | correct the list |

With transaction graphs on, these conditions are also refused. Each refusal names
`transaction_graph_populations`, the condition, the rejected value and the remedy:

| Condition | Meaning | Remedy |
| --- | --- | --- |
| state layer | the core's `ModelState` lacks the state-group layout accessor `state_group_layouts` | remove `transaction_graph_populations`, or install the release core |
| block count | `--num-gpu-blocks-override` minus 1 is below core's admission limit or a population; core would refuse it only after both captures | `--num-gpu-blocks-override` of at least the admission limit plus one, or a lower admission limit with the largest population at most it |
| admission limit | a population above core's admission limit (`--max-num-active-seqs`, or `--max-num-seqs` when it is unset) | a largest population of at most the limit, or a larger `--max-num-active-seqs` (at most `--max-num-seqs`) or none |

Under core's default KV-cache sizing, a state page count below the admission limit plus one is
refused by core's scheduler after the captures with "Lower max_num_seqs or enlarge the cache",
even when `--max-num-active-seqs` sets the limit. The startup log's measured graph-memory line,
logged before it, gives the graph totals. The remedies are a lower admission limit, a smaller
largest population, a larger `--gpu-memory-utilization`, or transaction graphs off.

If startup times out during graph capture, raise `VLLM_ENGINE_READY_TIMEOUT_S`.

A request that the model fails during serving does not stop the server. The model reports the
request through core's failed-request channel (`take_failed_requests`), and core ends that request
alone with finish reason `error`; every other request continues. Causes include a unit at another
lookahead, a malformed unit or file item, and a prompt or input of more than one token, all of
which only a client that bypasses the plugin's packer and processor can send.

## Limits and the support boundary

- FP32 cuDNN convolutions and RNNs follow PyTorch's default precision, which is TF32 on Ampere and
  newer GPUs; the plugin does not set it. Outside batch-invariant mode, the input in which a label
  is reported can then depend on which other streams share a step: on one A40, with the compiled
  `dense-graphed` encoder, two passes over the same 200 utterances in one server reported every
  label in the same input for 196 to 199 of 200 utterances at 80, 160 and 320 ms, and for all 200
  at 560 and 1120 ms (with `eager-graphed`, 199 at 160 ms; other chunk sizes not measured), with
  every transcript text equal
  ([evidence](evidence.md#cudnn-fp32-precision-and-repeatability-on-an-a40)). Label confidences
  have no bound across batch compositions in this mode: in one measurement (8 utterances and files
  up to 60 s served together at concurrency 63 and alone, 320 ms, `eager-graphed` encoder), the
  same label in the same frame
  differed by up to 4.5e-3. Against NeMo's cache-aware inference pipeline, one stream at a time
  with the `dense-graphed` encoder, the largest confidence difference was 0.37 to 0.60 across the
  five chunk sizes
  ([evidence](evidence.md#labels-against-nemos-cache-aware-inference-pipeline)). For bitwise batch
  invariance, serve with `VLLM_BATCH_INVARIANT=1`. In an earlier measurement its segment graphs
  retained 436 to 534 MiB more at 80 and 320 ms
  ([evidence](evidence.md#encoder-capture-sizes-on-the-target-core)); its latency cost is not yet
  recorded.
- A server serves one lookahead. Clients cannot select one; serve each lookahead from its own
  server.
- The server runs on one device. Every parallel size must be 1.
- Core's `/v1/realtime` serves streams directly, with no frontend. Core sends `session.created`
  before it admits the stream, so a server that cannot admit it (reason `active_limit`, at core's
  admission limit, or `engine_paused`) refuses a stream only after the client's first commit, as an
  `error` event with code `processing_error` whose message names the reason. An input that core
  refuses, or a model-row failure, ends the stream with one `error` event (code
  `processing_error`) and no `transcription.done`; a stream whose output ends normally, a length
  cap included, ends with `transcription.done`.
- The historical stage 2 round of the session factory (plugin `5f1ca15`, v0.4.0b4) ran at 320 ms with the plain serve command, and its
  qualification states no stage 2 latency figure. The round exercised gRPC `Recognize` and
  `StreamingRecognize` only. The Riva Realtime WebSocket has a stage 2 record from the v0.2.0rc2
  round at 160 ms (155 runs ending OK; [evidence](evidence.md#v020rc2-on-an-a40)), and the
  frontend's file route and mixed concurrent traffic one from the tiers round at 320 ms
  ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). gRPC `Recognize` through `transcribe_file` and shutdown with open streams
  have no stage 2 record.
- A direct engine client's prompt or streaming input of more than one token fails its request;
  every unit the plugin packs is one token.
- Core's `/v1/audio/transcriptions` refuses file transcription for this model on every core. The
  model serves a stream as an input-driven stream of one unit per input, and core's transcription
  route cannot split a file into units at exact sample positions or mark its final tail, so the
  model's `get_generation_prompt` refuses every file request. The route answers each with the
  error "file transcription is not supported for this model on this vLLM build: it requires the
  transcription route's exact-sample split", and a direct engine client's file request fails with
  `model_failure`. Lifting the refusal needs core's exact-sample split and a plugin release that
  uses it ([Future roadmap](#future-roadmap)).
- The frontend serves complete files through the stream-packed path instead: its Riva `Recognize` and
  `POST /plugins/riva/v1/audio/transcriptions` routes call the session factory's
  `transcribe_file`, which sends the decoded file, unpaced, as one input-driven stream of the
  model's units and a final tail, and joins the stream's finals into one transcript. Word offsets
  come from the finals' words, in stream time. A file transcript's equality with the transcript
  of the same audio streamed in real time, or with an offline transcript, is not guaranteed. On
  the release core at 320 ms, five of eight AMI clips (20 to 428 s) gave the same transcript
  through the frontend's file route as through `/v1/realtime`; one differed in whitespace and two
  lacked a punctuation mark at an utterance boundary that the stream had, every word equal, so
  tier 3 is not met ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)); the equality records on core's file route
  are historical ([compatibility, Model output](compatibility.md#model-output-nemo-speech-and-hugging-face-transformers)).
- A file decodes one unit per engine step, about `duration / chunk` steps (some 540 steps for
  300 s of audio at 560 ms), so its latency grows with its length. Its steps share the engine with
  realtime streams and can raise their final latency. On the release core at 320 ms, a 304.5 s
  file through the frontend's file route took 26.4 to 33.0 s beside 32 paced streams, and it
  raised their pooled p95 final latency by a factor of 1.057 (upper bound 1.069); tier 4 is
  inconclusive there, with five of the ten blocks its rule needs ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). Not yet measured: a file's RTFx alone, and mixed load at other chunk sizes.
- Under plugin releases before v0.2.0rc1, on cores before input-driven streams, core's
  `/v1/audio/transcriptions` served files directly, with no frontend. These items describe that
  historical route:
  - Requests queued in core hold their decoded audio in the API server with no bound.
    `--max-num-seqs` bounds only the files actively scheduled. If clients are not trusted, put a cap
    in front of the server.
  - The model refused `use_beam_search` and `max_completion_tokens` as options that do not apply to
    audio transcription. It read them from the `SpeechToTextParams` fields that vllm#67151 adds.
  - On a core without vllm#67151, the request guards are inactive. A client's
    `max_completion_tokens` ends the file early with `length`, and beam search can issue up to
    `n × max_model_len` engine requests per upload (one per beam per pass). Do not expose the route
    to untrusted clients on such a core.
  - On a core without vllm#67144, a file ending in `error` or `abort` returns partial text with
    HTTP 200. On a core without vllm#67151, so does a file ending in a server-caused `length`.
  - The target core and the stage 2 build carried neither vllm#67144 nor vllm#67151, so every
    limit in the three items above applied to them.
- Whole-file requests slowed concurrent streams on the same server on the historical core route.
  On the release core at 320 ms, through the frontend's file route, one file in flight raised
  the pooled p95 final latency of 32 streams by a factor of 1.057, and tier 4 is inconclusive with
  five of the ten blocks its rule needs ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)); the records below are historical.
  On the target core at 320 ms, with chunked prefill off, one 304.5 s file in flight changed the
  p95 final latency of 32 paced streams by a factor of 1.02 to 1.11 per block, and tier 4 (mixed
  load) was not met
  ([evidence](evidence.md#tier-4-at-320-ms-on-the-target-core)). On an earlier build, with one
  293 s file in flight, the p95 final latency of eight concurrent streams rose from 0.55 s to
  3.64 s ([evidence, historical entries](evidence.md#historical-entries)). Until tier 4 is met,
  serve file traffic from a separate server, or keep files short.
- A stream runs with endpointing disabled, and the model emits no end-of-utterance (EOU) token,
  unless its request carries an endpoint policy in its sampling parameters:
  `extra_args={"endpoint_policy": {"mode": "window", "window_frames": T}}`, with `T` an integer
  from 1 to 64. No `endpoint_policy` key, or `{"mode": "disabled"}`, disables endpointing; any other
  value (`None`, another mode, a missing or extra key, a `T` that is a `bool`, not an integer or
  outside 1 to 64) fails that request alone. Core's `/v1/realtime` route passes no `extra_args`, so it always
  runs with endpointing disabled.
  - **Window rule.** The public Riva ASR proto (`riva/proto/riva_asr.proto` in the public
    `nvidia-riva/common` repository) defines, for `EndpointingConfig`, a window of `stop_history`
    milliseconds and a fraction `stop_threshold`; its comment states the end-of-utterance condition
    as that fraction of the window's acoustic-model output having non-blank tokens, says the decoder
    is then reset, and gives no value for either field. This detector reads the condition as a blank
    fraction and uses 0.98: both the reading and the value are this plugin's choice, made for
    compatibility.
    On firing this plugin resets only the detector's window state (`hist`, `seen`, `has_label`),
    never the decoder or encoder state; the final-tail rule is also this plugin's choice. A Riva
    `stop_history` in milliseconds maps to the nearest whole 80 ms
    encoder frame, halves rounded up: `T = max(1, (stop_history_ms + 40) // 80)`, so 100 ms gives
    1, 800 ms gives 10 and 4500 ms gives 56; from 5160 ms `T` exceeds 64 and is not supported. The
    model computes `K = (98 * T + 99) // 100`, the smallest integer of at least 0.98 `T`, on the
    host at admission; `K` is not a request field. At the end of each regular unit the model emits
    the EOU token after the unit's labels when a counted label arrived since the stream's last EOU,
    at least `T` encoder frames passed since that EOU (or the stream's start), and at least `K` of
    the last `T` frames emitted no counted label. Up to `T = 49` (3920 ms) the whole window must be
    blank; from `T = 50` one frame with a counted label is tolerated. A counted label is any
    non-blank output except a punctuation label without an opening mark, so a sentence mark after
    the last word does not hold off the EOU: the EOU fires `T` blank frames after the last counted
    label, and a mark that arrives after it opens the next segment. `▁` labels, special-token labels
    and opening marks (`¿`, `¡`, or a Unicode Ps or Pi character) count. The punctuation set is
    NeMo's: every punctuation character of a non-special piece without a leading `▁`, minus the
    apostrophe; the model reads it from the served tokenizer's `tokenizer.json` when it starts and
    logs the table's digest.
  - **Resets.** An EOU the model emits resets the window, so the next EOU waits for `T` frames
    after it. A forced EOU resets nothing: the model has no forced path, and the unit that a
    session pads to complete a forced segment is an ordinary unit whose frames enter the window. A
    final-tail unit never fires. The model decides once per unit, so a pause that ends inside a unit
    is missed.
- Native burst (`experimental_native_burst`) is refused on the state layer.
- The plugin was measured only on one NVIDIA A40 at FP32 with CUDA. On a device without static graphs, the graphed arms run eagerly and log one INFO line.

## Testing the plugin

The [README's Development and testing section](../README.md#development-and-testing) gives the test markers, the
install and test commands, and the tier 1 acceptance run. That run tests frontend distributions
installed from the pinned commit.

## Evidence

The [evidence document](evidence.md) lists every acceptance claim with its tier, build and
revisions, and the measured figures. It marks earlier results historical. It records the runs on the
release core, `fab1cba836`, and the earlier runs on the target core, `pdtgct/vllm` `9503e3b878`. The raw evidence for release `v0.1.0b2` on the state-pool build is in
`pdtgct/nemotron-omni-port`:

- `experiments/2026-11-15-plugin-tier2-hook-build/`: tier 2;
- `experiments/2026-11-15-plugin-h1-txg-tier5-a/` and `experiments/2026-11-15-plugin-h1-txg-tier5-b/`:
  tier 5 for transaction graphs.

The design is in [`docs/high-level-design.md`](high-level-design.md) and [`docs/intent/`](intent/).

## Future roadmap

Each item names a limit this manual states, the trigger that lifts it and what changes here. The
[high-level design's Future roadmap](high-level-design.md#future-roadmap) owns the design of the items it carries; the
[session design](intent/session/session-design.md#compatibility-with-frontends) owns the factory's qualification.

- **A latency tier for the serve command.** The serve command leaves scheduling at core's
  default, asynchronous, and no latency tier is met with it; tier 4 at 320 ms on the release core
  is inconclusive with five of the ten blocks its rule needs ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). Trigger: a served latency run with repeats at another chunk size
  (`registration`, REG-ENG-007, REG-ENG-014). Change: Serving configurations cites that record.
- **Tier 4 on the release core.** Five blocks at 320 ms gave a pooled p95 ratio of 1.057 (upper
  bound 1.069), and the rule needs ten. Trigger: a tier 4 round of at least ten blocks. Change:
  Limits cites that record.
- **File and stream equality on `transcribe_file`.** Tier 3 is not met through the frontend's file
  route. Trigger: a change to how `transcribe_file` joins finals, or a tier 3 rule that compares
  against the frontend's streaming transcript. Change: Limits cites the new record.
- **`register()` refuses stage 1 and stage 2 by name.** Stage 1 and stage 2 carry no
  input-driven streams, and `register()` does not refuse them by name. Trigger: the next plugin
  release. Change: Mismatched vLLM builds names the refusal; `engine_flags.CORE_CHECK_DEPENDENCIES`
  gains a check of `persistent_state_stream_mode`, with a test.
- **Frontend client examples.** Clients gives no example for the frontend's routes. Trigger: a run
  of the stage 2 client examples. Change: Clients gains an example for each route that run covers.
- **Stage 2 routes without a record.** gRPC `Recognize` through `transcribe_file` and shutdown with
  open streams have no stage 2 record (the Riva Realtime WebSocket has one from the v0.2.0rc2
  round, and the frontend's file route and mixed concurrent traffic one from the tiers round).
  Trigger: a stage
  2 round that covers them. Change: Limits drops the statement and cites the round.
- **File transcription on core's route.** The model refuses core's route on every core, and the
  frontend serves files through the session's streaming path. Trigger: core route change for exact-sample split
  (the transcription route splits a file into units at exact sample positions and sends them,
  with a final tail, as one input-driven stream). Change: Limits and the support boundary drops
  the refusal and the interim file path; the model stops refusing core's route, and the frontend
  sends files there instead of through `transcribe_file`.
- **Inverse text normalisation.** `verbatim_transcripts=false` changes no transcript. Trigger:
  inverse text normalisation is put in scope after v0.2.0rc2. Change: the stack applies NeMo text
  processing to each final's text when the field asks for it, with a rule that maps word strings
  and times to the normalised text, and Transcript text rules drops the item.
