# vllm-nemotron-asr-streaming

An out-of-tree vLLM plugin for cache-aware streaming Nemotron ASR. One `vllm serve` process serves
the published
[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
card, unmodified. It transcribes live audio streams: a client sends audio as it is recorded and can
receive text before the recording ends. With the
[`vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend) plugin installed and enabled, the
same server also accepts NVIDIA Riva clients and transcribes finished audio files (offline
transcription) alongside live streams.

| Audio | Endpoint | Protocol | Needs `vllm-riva-frontend` |
| --- | --- | --- | --- |
| Live | `/v1/realtime` | WebSocket, vLLM's realtime protocol | no |
| Live | `/plugins/riva/v1/realtime?intent=transcription` | WebSocket, Riva Realtime | yes |
| Live | `StreamingRecognize` | gRPC, Riva, on the frontend's gRPC port | yes |
| File | `/plugins/riva/v1/audio/transcriptions` | HTTP `POST`, in the format of vLLM's `/v1/audio/transcriptions` | yes |
| File | `Recognize` | gRPC, Riva, on the frontend's gRPC port | yes |

When this plugin serves the model, vLLM's own `/v1/audio/transcriptions` refuses files. Send them to
one of the two file endpoints in the table.

Thanks to Sohaib Ahmad, who added offline transcription of this model to vLLM: a client uploads a
finished audio file and receives its transcript. Both
[vllm#59827](https://github.com/vllm-project/vllm/pull/59827), merged upstream on October 5, 2026, and
the plugin
[`Sohaib-Ahmed21/vllm-nemotron-asr-plugin`](https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin)
serve it on `/v1/audio/transcriptions`. This plugin adds live streaming. For offline transcription on
released vLLM, start with Sohaib's plugin. It is also this project's independent reference for file
transcripts ([how the two plugins relate](#relation-to-the-offline-plugin)).

The engine keeps the state of each stream (the encoder's caches and the decoder's state) in GPU
memory while the client sends audio, so each new chunk continues from the last one without
recomputing earlier audio. The decoder is an RNN-T (recurrent neural network transducer). The
[high-level design](docs/high-level-design.md) explains how the parts fit together.

## Quick start

The [quick start](docs/quickstart.md) installs the plugin, serves the model and checks that the server
answers. A released vLLM does not contain the engine work this plugin needs, so it installs a specific
build of vLLM first:

- **vLLM, the release core**: `pdtgct/vllm` at `fab1cba8362a36f888c1fccd2c4e9f6c5b881782`, which is
  upstream vLLM with the changes that RFC 1 and RFC 2 propose
  ([Upstream proposals](#upstream-proposals)).
- **This plugin**, at tag `v0.2.0rc4`.

The endpoints that need the frontend also need this package, which the quick start does not install:

- **`vllm-riva-frontend` v0.5.0rc2**, commit `1f7a89a87dddef521c83a50e36fd95c755414109`. Use this
  version: the plugin and the frontend do not negotiate a protocol version, so they are released as a
  pair. The [manual](docs/manual.md#stage-2-the-frontends-routes) gives the install command, and the
  [frontend's deployment guide](https://github.com/pdtgct/vllm-riva-frontend/blob/v0.5.0rc2/docs/deployment.md)
  gives the serve command that enables it.

## Serve

This command serves live streams on `/v1/realtime` with the default settings:

<!-- @spec REG-ENG-007 -->
```bash
vllm serve nvidia/nemotron-3.5-asr-streaming-0.6b \
    --dtype float32 \
    --config-format nemotron_asr_streaming \
    --tokenizer-mode nemotron_asr_streaming \
    --max-num-seqs 64 \
    --max-model-len 77000
```

- **Chunk size.** The server processes audio in chunks of one fixed duration, 320 ms by default. The
  option `num_lookahead_tokens` in `--hf-overrides` selects 80, 160, 560 or 1120 ms at startup
  ([manual](docs/manual.md#lookahead-selection)).
- **Precision.** The encoder computes and stores its state at FP16; the rest of the model runs at FP32.
  To run the encoder at FP32, add
  `--hf-overrides '{"experimental_encoder_compute_dtype": "float32"}'`
  ([manual](docs/manual.md#encoder-precision)).
- **Compilation and scheduling.** The command sets no flag for either. The server then compiles the
  encoder and captures the model's CUDA graphs at startup, and vLLM schedules steps asynchronously.
  `--enforce-eager` is a reference configuration for comparison, not a default
  ([manual](docs/manual.md#runner-configuration)).
- **Capacity.** `--max-num-seqs` bounds the streams and files that run at the same time. Graph memory
  and startup time grow with it ([manual](docs/manual.md#--max-num-seqs-and-graph-memory)).
- **Audio length.** `--max-model-len` does not limit the length of a stream or a file. A server can also
  run `--max-model-len 143`, which is not yet measured on the release core
  ([manual](docs/manual.md#serving-streams-only)).
- **Multimodal processor cache.** The plugin turns vLLM's multimodal processor cache off for this model,
  so `--mm-processor-cache-gb` has no effect. The cache saves work on a repeated multimodal item, such
  as an image sent again in a chat; streaming audio has none, and no processor or IPC reuse occurs
  (IPC is the transfer between the server's processes).
- **Transaction graphs (opt-in).** The option `transaction_graph_populations` in `--hf-overrides`
  replays a whole streaming step from CUDA graphs. It lowered final latency at 80 and 160 ms
  ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)) and adds startup
  time. The other chunk sizes accept it but are unmeasured
  ([manual](docs/manual.md#transaction-graphs-opt-in)).

The manual's [Serving configurations](docs/manual.md#serving-configurations) explains every flag, how to
size `--max-num-seqs`, the token budget and the settings that the plugin refuses.

## Expected performance

Each server ran on one NVIDIA A40; other GPUs are unmeasured. Unless a row says FP16, the encoder ran at
FP32, not at the FP16 default. In the latency runs, clients sent audio at the speed of speech. Final
latency is the time from the client's signal that its audio has ended to the final transcript.

| Measure | Result | Conditions |
| --- | --- | --- |
| Final latency | p50 79.0 to 83.4 ms, p95 104.9 to 108.8 ms | 32 sessions, 320 ms chunks, five passes ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)) |
| Time to first transcript | p95 1,087.2 to 1,101.7 ms | the same runs |
| Final latency beside a file | p95 higher by a factor of 1.057 (95 % upper bound 1.069) | the same load, with one 304.5 s file in progress |
| Final latency with transaction graphs | p50 74.2 to 75.2 ms against 106.6 to 113.3 ms without them at 80 ms, and 55.9 to 58.2 ms against 82.3 to 86.7 ms at 160 ms | 32 sessions, two passes with the option and two without; transcripts were equal ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)) |
| Word error rate, LibriSpeech test-clean | 3.867 % at FP16, 3.865 % at FP32 | 160 ms chunks; the FP16 encoder stored its state at FP32 ([evidence](docs/evidence.md#v020rc3-on-an-a40)) |
| Word error rate, LibriSpeech test-other | 8.588 % at FP16, 8.622 % at FP32 | the same runs |
| Startup | 183 to 192 s, against 15 to 23 s for the uncompiled encoder | `--max-num-seqs 64`, plugin `5b582ed`, before the v0.2.0rc2 tag, on the release core; the difference is compile time ([evidence](docs/evidence.md#default-encoder-arm-on-an-a40)) |
| Graph memory | 1,210 MiB retained | `--max-num-seqs 64`, 320 ms chunks ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)) |

The [evidence document](docs/evidence.md) records every measurement, with the exact build of each. It
includes the FP16 encoder's latency ([with FP32 state](docs/evidence.md#v020rc3-on-an-a40),
[with FP16 state](docs/evidence.md#fp16-encoder-state-on-an-a40)) and the figures of
[v0.1.0b2](docs/evidence.md#tier-2-on-the-state-pool-build), an earlier release on a different build.

### What is tested and what is not

The project tests releases against five acceptance tiers, which the [high-level
design](docs/high-level-design.md#success-metrics) defines. The GPU tiers last ran on v0.2.0rc2, with
the encoder at FP32:

| Tier | What it checks | Status ([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)) |
| --- | --- | --- |
| Tier 1, conformance | without a GPU, the plugin passes the frontend's conformance tests | passed, on v0.2.0rc4 too ([evidence](docs/evidence.md#v020rc4-with-frontend-v050rc2)) |
| Tier 2, serving | every stream reaches its final transcript and frees its memory | partly achieved: the serving checks passed at 80, 160 and 320 ms with `--max-num-seqs 64`; 560 and 1120 ms, and the runs with synchronous scheduling, are still to do |
| Tier 3, equivalence | a file's transcript equals the transcript of the same audio streamed | not met at 320 ms: three of eight files differ, in punctuation or spacing where an utterance or the stream ends; every word is equal |
| Tier 4, mixed load | a file in progress raises the streams' p95 final latency by at most 10 % | inconclusive at 320 ms: five of the ten measurement blocks that the rule needs were run |
| Tier 5, transaction graphs | the option changes no output and improves latency | the serving comparison passed at 80 and 160 ms; the remaining checks were not run |

No latency tier is met for the serve command, which uses asynchronous scheduling, because the tier 4
result is inconclusive
([evidence](docs/evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).

No GPU tier has run on v0.2.0rc3 or v0.2.0rc4, so none covers the FP16 encoder. v0.2.0rc4 itself has
served three short clips on an A40, through the frontend's `StreamingRecognize`
([evidence](docs/evidence.md#v020rc4-with-frontend-v050rc2)). The GPU records of the
frontend's Riva Realtime WebSocket and HTTP file endpoints are from v0.2.0rc2. Two cases have no GPU
record on any build with input-driven streams: gRPC `Recognize`, and a server that shuts down while streams are open.

## Relation to the offline plugin

Both plugins serve the same checkpoint, and you can install both together. The Hub card names the
architecture `Nemotron3_5AsrForRNNT`, which is the offline plugin's key; this plugin registers
`Nemotron3_5AsrStreamingForRNNT` and never writes the card's key.

They differ in how they process audio. vllm#59827 and the offline plugin provide complete-audio
transcription: the encoder runs once over the whole file, and the description of vllm#59827 puts native
cache-aware realtime streaming out of scope. This plugin processes audio in chunks and carries the
state from one chunk to the next. It streams a file through the same path as live audio. The
[high-level design](docs/high-level-design.md) compares the two.

## Upstream proposals

Three RFCs propose the interfaces behind this plugin to vLLM. All three RFCs are open and under review.
vllm#65546 is merged upstream at `33d6db79bc`; every other pull request listed is open and not merged.

| RFC | Proposal | Pull requests |
| --- | --- | --- |
| RFC 1, [vllm#65543](https://github.com/vllm-project/vllm/issues/65543) | state that the engine keeps for each request, and streams that take input as it arrives | [vllm#74669](https://github.com/vllm-project/vllm/pull/74669) (the state layer with input-driven streams, a draft), [vllm#67583](https://github.com/vllm-project/vllm/pull/67583) (model-state hooks) |
| RFC 2, [vllm#65545](https://github.com/vllm-project/vllm/issues/65545) | startup, readiness and shutdown of endpoint plugins, such as the frontend | [vllm#65546](https://github.com/vllm-project/vllm/pull/65546), [vllm#67294](https://github.com/vllm-project/vllm/pull/67294) |
| RFC 3, [vllm-omni#9848](https://github.com/vllm-project/vllm-omni/issues/9848) | vLLM-Omni on Model Runner V2 | [vllm#65549](https://github.com/vllm-project/vllm/pull/65549), [vllm-omni#9849](https://github.com/vllm-project/vllm-omni/pull/9849) |

The release core also carries `token_values`, proposed in
[vllm#74077](https://github.com/vllm-project/vllm/pull/74077), which returns values with each output
token. The release core does not include RFC 3.

## Related model: Parakeet Unified

[`vllm-parakeet-unified-plugin`](https://github.com/pdtgct/vllm-parakeet-unified-plugin) serves NVIDIA's
English [`nvidia/parakeet-unified-en-0.6b`](https://huggingface.co/nvidia/parakeet-unified-en-0.6b)
on the same vLLM build and frontend. It is a separate package that depends on this one and reuses
its RNN-T decoder, state layer and session code. The two models keep different state:

| | Nemotron 3.5 ASR streaming (this plugin) | Parakeet Unified |
| --- | --- | --- |
| Streaming method | cache-aware: the encoder processes each chunk once | buffered: the encoder runs again over a window of recent audio for each chunk |
| State kept for each stream | encoder attention and convolution caches, RNN-T decoder state | the audio window, RNN-T decoder state |
| End of utterance | on the Riva streaming endpoints, detected during the stream, with a final transcript for each utterance; on `/v1/realtime`, one final transcript when the stream ends | not detected; one final transcript when the stream ends |
| Start here | [quick start](docs/quickstart.md) | [quick start](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/quickstart.md) |

## Development and testing

To develop or test, install the package with its PEP 735 `test` dependency group. The group pins
`vllm-riva-frontend` and its conformance suite, `vllm-riva-frontend-dev`, at the frontend commit that
[Builds](#builds) names. The `test` extra installs only pytest.

```bash
# pip 25.1 or later
pip install -e . --group test
# or uv
uv sync --group test
```

Either command installs the two frontend distributions from the pinned commit as non-editable VCS
installs, as tier 1 requires.

Run the suite with `pytest`.

Unmarked tests need this package and the `test` group. Tests marked `engine` need the release core's
source tree on `PYTHONPATH`, `gpu` tests need an installed engine on CUDA, and `card` tests need
`NEMOTRON_CARD_DIR` set to a local copy of the published card, which is never committed.

The tier 1 acceptance run executes the frontend conformance tests together with the pin tests, which
check that the installed frontend is the pinned one, with `NEMOTRON_CONFORMANCE_ACCEPTANCE=1`:

```bash
NEMOTRON_CONFORMANCE_ACCEPTANCE=1 PYTHONPATH=<release core vLLM tree> \
    python -m pytest -q -p no:cacheprovider \
    tests/session/test_frontend_conformance.py tests/session/test_conformance_pin.py
```

The run fails when either frontend distribution is an editable or local install, or came from a
commit other than the pinned one. Tier 1 is met only by a run in which no test fails, is skipped or is
expected to fail.

## Documentation

- [Quick start](docs/quickstart.md): install, serve and check a server.
- [User manual](docs/manual.md): builds, serving settings, clients, operations, troubleshooting
  and limits.
- [Compatibility](docs/compatibility.md): the plugin compared with NeMo Speech, NIM ASR and the Riva
  API, Hugging Face Transformers and the OpenAI audio API.
- [Evidence](docs/evidence.md): the acceptance tiers, every claim with its build and revisions,
  and the measured figures.
- [High-level design](docs/high-level-design.md), component designs and EARS specs in
  [`docs/intent/`](docs/intent/), and module names in
  [`docs/implementation-layout.md`](docs/implementation-layout.md).

## Future roadmap

- **Complete the acceptance tiers**, with the FP16 encoder and the current frontend. The evidence
  document lists [what is owed](docs/evidence.md#owed).
- **Files on vLLM's own `/v1/audio/transcriptions`.** This needs a change in vLLM that splits a file at
  exact sample positions ([manual](docs/manual.md#future-roadmap)).
- **A clear refusal of older builds.** The next release's startup check will name the older vLLM builds
  that the plugin no longer supports ([Builds](#builds)).

The [manual](docs/manual.md#future-roadmap) and the
[high-level design](docs/high-level-design.md#future-roadmap) list the remaining items and what each one
waits for.

## Release notes

### Builds

The current release, v0.2.0rc4, stores the encoder's state at FP16. It runs on these builds:

| Component | Version | Commit |
| --- | --- | --- |
| vLLM, the release core | `pdtgct/vllm`, branch `stage2-d4-token-values-20261214` | `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` |
| `vllm-riva-frontend` | v0.5.0rc2, the current compatibility pin | `1f7a89a87dddef521c83a50e36fd95c755414109` |

The release core is upstream vLLM `main` at `842f74fa8dff2c6792bd68b021c92d8fbf2b93bc` with RFC 1's
state layer and input-driven streams, vllm#67583's model-state hooks, the accessor
`ModelState.state_group_layouts`, which transaction graphs need, `token_values` and RFC 2.

Earlier releases:

| Plugin | Frontend | vLLM build | Encoder by default |
| --- | --- | --- | --- |
| v0.2.0rc3 | v0.5.0rc1 | the release core | compiled, FP16 with FP32 state |
| v0.2.0rc2 | v0.5.0rc1 | the release core | compiled, FP32 |
| v0.1.0b2 | v0.4.0b3 | an earlier build with a separate state pool | uncompiled, FP32 |

The evidence document also names two earlier vLLM builds, on which most of its measurements ran: stage
1, also called the target core, and stage 2. Neither has input-driven streams, so v0.2.0rc4 is not
supported on stage 1 or stage 2; `register()`, the plugin's check at startup, does not refuse them by
name. The manual's [Builds and compatibility](docs/manual.md#builds-and-compatibility) section gives
their commits, and the frontend versions that each plugin release was tested with.