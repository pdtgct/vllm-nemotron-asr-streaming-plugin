# High-Level Design: Nemotron 3.5 ASR streaming plugin for vLLM

## Release status: v0.2.0rc2

This document is the target design. Release v0.2.0rc2 differs from it as follows; where a section
below states otherwise in the present tense, this list describes the release.

- **Build.** The release runs on the release core, `pdtgct/vllm` `fab1cba836`: RFC 1's state layer
  with input-driven streams, #67583's model-state hooks, the state-group layout accessor,
  `token_values` (vllm#74077) and RFC 2. It lacks core's speech-to-text route change for
  exact-sample chunks. In this document *the target core* names the design's build, which carries
  that route change; the README, quick start and manual use *the target core* for stage 1,
  `9503e3b878`, and *the release core* for `fab1cba836`. v0.2.0rc2 is not supported on stage 1 or
  stage 2, and `register()` does not refuse them by name (Future roadmap).
- **Files.** The model refuses core's `POST /v1/audio/transcriptions` on every core:
  `get_generation_prompt` raises `FILE_TRANSCRIPTION_UNSUPPORTED` for every request. Files reach the
  model only through a frontend, whose `Recognize` and file route call the session factory's
  `transcribe_file`. Every statement below about files on core's route (Approach, section 3, entry
  2; the Constraints on admission, completeness and file limits; the tier legs on core's route)
  describes the proposed core-route design, not the release.
- **Engine settings.** Chunked prefill is off, and core refuses `--enable-chunked-prefill` for this
  model. `--max-model-len` bounds no stream's length on the release core; the plugin refuses a value
  below 143, the context of one stream unit, while core's own floor for an input-driven stream is
  3 (Constraints). The README's serve command runs at `--max-model-len 77000`, not 3.
- **`register()`.** It checks the state layer and #67583's hooks. It checks neither
  `persistent_state_stream_mode` nor `SpeechToTextConfig.stream_chunk_samples`.
- **Acceptance.** On the release core, v0.2.0rc2 with frontend v0.5.0rc1 meets tier 1; tier 2's
  serving checks passed at 80, 160 and 320 ms; tier 3 is not met at 320 ms; tier 4 at 320 ms is
  inconclusive with five of the ten blocks its rule needs; tier 5's served comparison passed at 80
  and 160 ms with batch-invariant mode off
  (`docs/evidence.md`, "Acceptance tiers on v0.2.0rc2 and the release core"). The tier records on
  stage 1 and stage 2 are historical.

## Problem

[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
is a cache-aware streaming RNN-T: each audio chunk advances encoder caches and decoder state that
the next chunk needs. vLLM serves requests that are independent once their prompt is processed, so
it has no place to keep that state between steps. As a result the checkpoint can be served in
vLLM only as whole files, bounded by the encoder's position limit and `max_model_len`, and not as
live streams.

Two proposals to vLLM core supply the missing pieces:
- **RFC 1** ([vllm#65543](https://github.com/vllm-project/vllm/issues/65543)): persistent state
  as a standard state layer. A model declares `SupportsPersistentState` and keeps the per-request
  state its tokens cannot rebuild in a `MambaSpec` KV-cache group whose manager configuration is
  not recomputable. Core never preempts such a request and keeps its page while the stream waits
  for its next input. A model that declares the *input-driven* stream mode keeps one row per
  stream, applies each input whole in that row, and reports each input's completion; the tokens
  it emits never become input. This plugin serves on that design's implementation with
  input-driven streams, `pdtgct/vllm` at `013bfd77ce`, together with core's speech-to-text route
  change for exact-sample chunks (Approach, section 3), rebased as one branch; that build is
  *the target core* below, and the harness PIN names its commit. The target core also carries the model-state hooks of
  [vllm#67583](https://github.com/vllm-project/vllm/pull/67583): execution-memory preparation,
  post-warmup and shutdown hooks, and a model-state CUDA graph capture hook that core calls
  whatever the runner's `cudagraph_mode` is. It also carries a state-group layout accessor,
  `ModelState.state_group_layouts`, through which a model state's graphs address its state pages
  by block ID; core keeps a held page at its block ID and address until the request's terminal
  finish. The state layer replaces the state pool and stream
  admission of the draft PRs [vllm#67374](https://github.com/vllm-project/vllm/pull/67374) and
  [vllm#67375](https://github.com/vllm-project/vllm/pull/67375), which this plugin does not
  support.
- **RFC 2** ([vllm#65545](https://github.com/vllm-project/vllm/issues/65545), draft PR
  [#65546](https://github.com/vllm-project/vllm/pull/65546)): lifecycle hooks for endpoint plugins,
  so a protocol frontend such as a Riva-compatible gRPC API can run inside `vllm serve`.

This plugin is the model on top of those primitives. It lets one `vllm serve` process serve this
checkpoint as live streams and as complete files, with no model-side length limit, through every
API surface, with no model code in vLLM itself. The plugin processes streams: single-channel
16 kHz PCM, in order, of unbounded length. A file is a stream.

## Approach

### 1. One stateful model serving every surface

The plugin registers the model as a vLLM general plugin. The model keeps its encoder caches and
decoder state in one page of its RFC 1 state group, which core allocates per request, so the same
transition serves:
- live streams: core's native `/v1/realtime`, and the frontend's gRPC `StreamingRecognize` and NIM
  WebSocket through the session factory (section 2);
- complete files, through `SupportsTranscription` (Approach, section 3).

The model declares one stream mode, input-driven. Every request is a stream of packer units,
one unit per input, each applied whole in one row, in order; each input's completion report
carries the labels its row emitted, at most the model's row bound, and a normal close ends with
one terminal output with no tokens. There is no file-specific row, no park token and no per-step
commit wait: a row's failure is read on the device by the stream's later rows, and each step's
outputs go to its own slot of the model's output ring, so asynchronous scheduling needs no host wait (the `registration`
design, Input-driven streams).

### 2. A session factory for protocol frontends

Frontends built as RFC 2 endpoint plugins do not import this package. They discover a session
factory through the entry-point group `vllm_riva_frontend.session_factories` and use it through a
structural protocol: open a session at a locale (the server's geometry fixes the cadence), feed audio, flush for the final
transcript, abort, and release once the slot has retired. A `feed` sends every unit it completes
without waiting for earlier outcomes, within core's credits, and resolves one future per unit in
report order, within the same structural protocol. The factory owns every engine-facing
task it starts, so a frontend's drain and stop can reason about them. The reference consumer is
[`pdtgct/vllm-riva-frontend`](https://github.com/pdtgct/vllm-riva-frontend).

A session is one persistent-state stream of the target core: `AsyncLLM.generate` given an input
generator, which core admits before it reads any input and refuses with `StreamAdmissionError`. A
refused later input ends the stream and fails the session. Core offers no retirement signal, so
the factory decides a session's retirement from how its `generate()` task ended: core frees a
stream before it publishes the stream's terminal output, `generate()` awaits the stream's abort
on every other end of a held stream but a dead engine's, and core handles a client's abort before
that client's later admissions. The factory cannot observe that abort send, so it takes a slot as
retired only on the outcomes the `session` design lists (Factory ownership, Retirement); on any
other end it records a cleanup fault and refuses further sessions.

### 3. One packer for audio, three entries for files

Inputs reach the model as its own envelope: one carrier placeholder token plus one audio row
holding cadence-segmented 16 kHz float32 samples and their metadata. One packer builds that
envelope for every producer: the session factory, the model's `buffer_realtime_audio` hook for
core's `/v1/realtime`, and the chunk prompts of core's transcription route, so no two paths
segment audio differently. The final tail is its own unit and its own input. The model counts
each stream's applied inputs on the device, so no producer stamps a sequence, and each unit
carries a unique multimodal identifier.

Three entries reach the plugin, two of them HTTP file routes (Pete, 2026-12-12). In v0.2.0rc1
and v0.2.0rc2, entries 1 and 3 serve files, and entry 2 is the proposed core-route design: the
model refuses core's route on every core (`get_generation_prompt` raises
`FILE_TRANSCRIPTION_UNSUPPORTED` for every request) until core splits a file at exact sample
positions and a plugin release uses that split:
1. **The stream path.** A client, or a frontend, sends a file's PCM in pieces over `/v1/realtime`
   or a session lease. Length is unbounded. Core's credits bound the prepared inputs not yet
   applied, and the producer's piece size bounds the units one `feed` queues beyond them.
2. **Core's `/v1/audio/transcriptions` (proposed; refused in this release).** Core's route reads and decodes the whole upload, splits
   the decoded samples into chunks of exactly the server's unit size (`stream_chunk_samples`),
   marks only the last chunk `is_final`, possibly empty, and sends the chunks in order as one
   admitted stream, rendering each chunk's prompt on demand. The model's `get_generation_prompt`
   builds one packer unit per chunk, the final chunk as the close unit. Core's route limits apply:
   25 MiB per upload, 600 s and 256 MiB decoded (`vllm/envs.py:82-84`), documented as core's. The
   route change (the exact-sample split, `is_final`, on-demand rendering, the forwarded
   `max_completion_tokens` and the deterministic close of each streaming input iterator) is core's, owned by RFC 1's persistent-state design; the plugin relies
   on it as the `transcription` design states.
3. **The Riva frontend's `/plugins/riva/v1/audio/transcriptions` and `Recognize`.** The frontend
   is a separate endpoint plugin. Since v0.5.0rc1 these decode the file and stream it through the
   session factory's `transcribe_file`: one input-driven stream of the model's units, unpaced, and
   a final tail, with the stream's finals joined into one transcript. Earlier frontend releases
   called core's transcription service and inherited its limits.

The plugin adds no HTTP endpoint and no file-specific handling: no per-route file cap, no
whole-file read and no file row kind. A file holds one active slot from admission to close, like a
stream, and core's `active_limit` refusal answers HTTP 503 before the response starts (Pete,
2026-12-10). The plugin consumes PCM only; core's route decodes what its loader decodes, and
multichannel audio is demuxed above the plugin, two channels being two streams.

### 4. Opt-in graphs of the whole step

By default the encoder and decoder replay their own segment graphs (section 5), and the rest of a
step runs eagerly. With the opt-in `transaction_graph_populations` option the model also replays
the rest of the step from CUDA graphs captured through #67583's model-state capture hook, for the
server's one geometry only, any of the five. The `transaction-graph` design, whose specifications
carry the prefix `TXG`, owns the option: its cells, the step chain, its staging, the capture
lifecycle, fallback and its refusals. A covered step writes its outputs and status into the
`registration` design's output ring, which that design defines, allocates and releases with the
option on or off. A covered step's
outputs and resident state equal the option-off step's bit for bit; the Tenets call this
requirement TXG's mandatory bitwise equivalence. Success Metrics, tier 5, gives the acceptance.

### 5. Graphed segments by default

By default the model runs the compiled `dense-graphed` encoder and the `dense-graphed` RNN-T
decoder, both captured at padded row counts. Until v0.2.0rc2 the default encoder was
`eager-graphed`, the fastest arm measured on the earlier in-tree copy of this model; the compiled
encoder replaced it after an A40 round
([evidence](evidence.md#default-encoder-arm-on-an-a40)). The `eager-graphed` encoder captures the
uncompiled encoder transition, and the compiled encoder captures its compiled frames, at 1, 2, 4, the
multiples of 8 below 256 and the multiples of 16 from 256, each below `max_num_seqs`, and at
`max_num_seqs` itself: the pattern of core's default CUDA graph capture sizes
(`_set_cudagraph_sizes` in `vllm/config/vllm.py`), truncated at `max_num_seqs`. For
`max_num_seqs` up to 512 at core's default token budget and performance mode it equals core's
own list truncated there; the plugin computes it itself, because core's list is empty in every
runner configuration the plugin accepts. A CHUNK bucket of `n` rows replays the graph of the
smallest captured size at least `n`; the idle rows are masked rows in the graph's own storage
and reach no state page and no output. The decoder is captured at powers of two and
`max_num_seqs`. The encoder's first pointwise convolution runs with batch and frames folded into
one axis (`_stream_conv` in `vllm_nemotron_asr_streaming/nemotron_asr/encoder.py`) in every arm.

Each `eager-graphed` graph equals the eager transition at its own row count bit for bit, and each
compiled-encoder graph equals the compiled frame it captures; startup checks both. The compiled
frames are not bitwise equal to the eager transition; the compiled encoder's transcripts equal
`eager-graphed`'s on the A40 round above. Padding changes the batch dimension of the encoder's matrix products, and outside
batch-invariant mode their results depend on it: on the earlier copy, padded and unpadded eager
encoder outputs differed by at most 4.29e-6, with every final transcript equal. The
`eager-graphed` encoder is therefore transcript-equal to the eager arm; the compiled default rests
on measurement instead: its transcripts equalled `eager-graphed`'s at every chunk size on the A40
round above with cuDNN in IEEE FP32 (pre-release plugin `5b582ed`), and under PyTorch's TF32
default, which v0.2.0rc2 serves, the arms were compared at 160 ms only, with label sequences equal
on 400 of 400 streams. Both meet the decoder's standard: equal decisions, not bitwise equal state. Under batch-invariant mode the earlier copy's
`eager-graphed` arm was bitwise invariant from 2 to 128 rows, padded or not, and the plugin checks
padded against unpadded rows bit for bit there. `encoder_capture_sizes` `"exact"` in
`--hf-overrides` selects one graph at every CHUNK count from 1 to `max_num_seqs`, with `eager-graphed` bitwise equal
to the eager arm at each step's own count (a compiled-encoder graph equals its compiled frame), at a
startup cost quadratic in `max_num_seqs` with a
larger coefficient. Transaction graphs run with either list and pad as the segment graphs do, so a
covered step still equals the option-off step bit for bit (section 4; Tenets). In a light A40 check of
this plugin under `--enforce-eager` at 320 ms and 64 rows, the graphed arms' transcripts equalled the eager arms' on 200
utterances, and median final latency fell from about 416 to 163 ms; the acceptance tiers qualify
the arms. The figures in
this section and in Key Design Decisions come from unpublished project measurements; the tier 2
and tier 5 results published with the plugin replace them.

The cost is graph memory and startup time. The encoder is captured once per listed size; startup
work grows with the sum of the listed sizes, still quadratically in `max_num_seqs` but with a
coefficient about twelve times smaller than exact counts' at 512 rows, and retained memory about
linearly with `max_num_seqs`. Under `--enforce-eager` the graphs' memory grows faster than linearly. The figures that follow were
measured with one encoder graph per CHUNK count, the behaviour of `"exact"`. On an A40 at the 320 ms geometry under `--enforce-eager`, the `eager-graphed` encoder and
`dense-graphed` decoder (the default arms then) retained about 1.1, 2.3 and 17.4 GiB of graph memory at `max_num_seqs` 32, 64 and 128, of which
the decoder's tiers were about 0.17 GiB at 64. During capture the device's memory in use, weights
included, peaked at 7.0, 18.3 and 44.4 GiB of the card's 45 GiB, so 128 leaves no headroom. Startup took about 41, 78 and 182 s,
against about 25 s for the eager arms. At 64 rows the 160 ms and 80 ms geometries retained 1.8
and 1.6 GiB. Under the hook configuration (the README's serve command), the retained memory at 320 ms
was 1,544 MiB at 64 rows and 2,924 MiB at 128, and startup took 76 and 172 s
([evidence](evidence.md#second-round-split-limit-and-plain-default)). Graphs are captured only for the server's one geometry (Constraints). The README's
serve command therefore sets `--max-num-seqs` to a value that a tier 2 measurement verified to
fit the A40 at the default geometry in the command's own configuration (64: the plain default's
serving checks, which retained 1,544 MiB at 320 ms with exact counts); a value from an unpublished measurement
qualifies neither runner configuration (the `registration` design). The model logs the segment graphs' retained memory and capture
time, `max_num_seqs` and the geometry when it captures them: under `--enforce-eager`, on the
profiling dummy step, before core plans capacity; under the hook configuration with the
extensible KV cache on, whatever the budget or estimate setting, at the one serving capture,
before core sizes the KV cache from the memory left after the captures; under the hook
configuration with the extensible KV cache off and core's graph-memory estimate running, at the
profiling capture before core plans capacity and at the serving capture after it; and under the
hook configuration with the extensible KV cache off and either a fixed budget or the estimate
disabled, at the serving capture after core plans capacity. A capture that cannot
allocate fails startup with the model's message, naming those figures and a complete remedy: a
smaller `max_num_seqs`, or the overrides that select the eager arms together with the runner
setting they need (`--enforce-eager`, with transaction graphs off). A later capacity failure is core's
own, and the logged line is its diagnosis. The `registration` design may project the total from
the first captured sizes and fail before capturing the rest. The eager arms (`eager` encoder, `dense-eager` decoder) remain selectable through
`--hf-overrides` and are the reference that the graphed arms are tested against. The compiled
`dense-graphed` encoder is selectable the same way and runs under the README's serve command as
well as under `--enforce-eager`: at startup it compiles the encoder transition as a singleton
frame and, when `--max-num-seqs` is at least 2, one batch-dynamic frame, and captures the same
sizes from them.

## Target Users

- **Operators** running speech recognition on vLLM who need live streaming with low latency and
  many concurrent sessions per GPU, and complete-file transcription of long recordings, from one
  server and one set of weights.
- **Frontend authors** building protocol adapters (Riva gRPC, NIM WebSocket) as RFC 2 endpoint
  plugins, who need a session API with explicit lifecycle and failure semantics.
- **vLLM reviewers** assessing RFC 1 and RFC 2, for whom this plugin is the end-to-end consumer
  that exercises both.

## Goals

- A stock streaming client, talking to `vllm serve` with only installed plugins, receives interim
  and final transcripts for a live stream.
- Whole-file transcription equals the streaming transcript of the same audio under matched
  conditions: the same decoded samples, language conditioning, lookahead, endpoint policy,
  numerical settings and server configuration, and one of two numerical conditions, vLLM's
  batch-invariant mode (`VLLM_BATCH_INVARIANT=1`) on both runs or both runs placing each unit in
  steps of the same composition. Outside batch-invariant mode the encoder's kernels can choose
  differently by batch size, which can change a near-tie.
- A stream has no length limit; a file on core's route is bounded only by core's route limits,
  and longer audio takes the stream path.
- With one whole-file request in flight beside concurrent streams, the streams' p95 final latency
  stays within 10 % of the same run without it (tier 4).
- With transaction graphs on, step outputs and resident state equal the option-off step's bit for
  bit, transcripts are equal, and served final latency and time to first transcript are judged on
  net effect (Success Metrics, tier 5).
- Transaction graphs become the default configuration. They ship opt-in until the default-on gate
  in the `transaction-graph` design passes and Pete approves the change; every design choice keeps
  that path open (cells at the server's geometry, no configuration that only an opt-in feature tolerates),
  and the option starts under the default serve command's settings (Approach, section 4), whose
  served qualification precedes the option becoming the default.
  Once the option is on by default, `--enforce-eager` turns it off with a log line; an explicit
  request for it under `--enforce-eager` is refused.
- The default configuration runs graphed segments (Approach, section 5). Tiers 1 to 4 are
  qualified with the default segment arms, for each runner configuration claimed; tier 5 adds
  transaction graphs to them.
- With vLLM's batch-invariant mode on (`VLLM_BATCH_INVARIANT=1`) and transaction graphs off, a
  stream's final transcript does not depend on how many other streams share its steps (the
  `registration` design, REG-ENG-015). Outside that mode the FP32 kernels are not batch-invariant,
  so two runs under load can differ on a near-tie.
- Every acceptance claim in this repository is recorded in `docs/evidence.md` and names the tier it has met (Success Metrics); every figure the README summarizes names its tier, build and GPU or links that record.

## Non-Goals

- Running on released vLLM. The plugin needs RFC 1's state layer; until it is released, the
  supported engines are the stage 1 and stage 2 builds (Constraints).
- A second decoding algorithm. There is no full-context or non-streaming decoder; complete files
  use the streaming transition.
- Translation, diarization, word timestamps or beam search.
- Owning the frontend's protocol code. Protocol adapters live in frontend packages; this plugin
  provides the model and the session factory.
- Changing the offline plugin
  ([`Sohaib-Ahmed21/vllm-nemotron-asr-plugin`](https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin))
  or its architecture key.
- A second stream mode. The model declares the input-driven mode only; the turn mode's rollback is
  a release pair (Constraints).
- File-specific handling: a plugin file endpoint, a per-route file cap, codecs other than PCM, or
  multichannel audio in the plugin.
- Serving more than one geometry from one engine.

## Tenets

The tenets are ordered: where two lean opposite ways on one decision, the earlier one prevails.

- **Streams before files.** When whole-file work and live streams compete for step time or
  memory, lean toward stream latency. This is a lean, not a reservation guarantee.
- **Bounded startup before batch-size bitwise equality.** Outside batch-invariant mode, bounded
  startup takes precedence over bitwise equality across encoder batch sizes; this never weakens
  TXG's mandatory bitwise equivalence.

## System Design

```mermaid
flowchart LR
  subgraph serve["vllm serve (stage 1 build; frontend parts need the stage 2 build)"]
    direction LR
    FE["Frontend endpoint plugin, stage 2<br/>(e.g. vllm-riva-frontend)"]
    CORE_RT["core /v1/realtime"]
    CORE_TX["core /v1/audio/transcriptions"]
    subgraph plugin["this plugin"]
      SF["session factory"]
      PK["packer"]
      M["model: Nemotron3_5AsrStreamingForRNNT<br/>SupportsRealtime + SupportsTranscription"]
    end
    ENG["AsyncLLM + RFC 1 state layer<br/>(the target core)"]
  end
  FE -- "entry point group<br/>vllm_riva_frontend.session_factories" --> SF
  FE -- "Recognize: file" --> CORE_TX
  SF --> PK
  CORE_RT -- "buffer_realtime_audio" --> PK
  CORE_TX -- "get_generation_prompt<br/>one unit per chunk" --> PK
  SF -- "AsyncLLM.generate:<br/>input-driven stream" --> ENG
  CORE_RT -- "one stream" --> ENG
  CORE_TX -- "one stream per file" --> ENG
  ENG --> M
```

Components, each a leaf design under `docs/intent/`:

| Component | Owns |
| --- | --- |
| `registration` | the `vllm.general_plugins` entry point, the architecture key, the config parser (`--config-format nemotron_asr_streaming`) and post-override validation, engine-flag refusals, the model's `SupportsPersistentState` declaration (input-driven mode, row bound) and state layer, the sequence rule, the output ring and failure channels, the model state's request bookkeeping, the enumerated model-adapter dependencies |
| `session` | the session factory and lease over core's input-driven stream, ordered read-ahead within a feed, the packer and its use by `buffer_realtime_audio` and the chunk prompts, transcript projection, the error contract |
| `transcription` | `SupportsTranscription` and the refusal of core's file route in this release; for the proposed core-route design, the speech-to-text configuration (`stream_chunk_samples`), the request guards and locale rules (`build_file_prompt`), one packer unit per chunk prompt, and the contract it relies on from core's route |
| `transaction-graph` | the opt-in `transaction_graph_populations` option and its configuration checks, its cells at the server's geometry and the step chain they replay, capture and release through #67583's model-state capture hook, counted option-off fallback, post-warmup verification, failure containment, graph-memory guards, and its counters and capture record |

`transaction-graph` uses the other components. None of them depends on it, except that
`registration` calls its configuration checks and its capture-hook entry points. `registration`
accepts both runner configurations of Constraints and routes the model's own graph capture by
configuration: under `--enforce-eager`, on the first profiling dummy step; under the hook
configuration, in the capture hook. It owns the output ring and the sequence rule that the
captured step writes and reads, sets the default segment arms when it translates the card, and
resolves the server's one geometry at startup. Every row is a unit row of one kind, whatever its
producer, so files need nothing of `transaction-graph`.

The acoustic internals under `vllm_nemotron_asr_streaming/nemotron_asr/` (encoder, RNN-T decoder,
the unit transition with its final tail, precision policy) are documented by their module
docstrings; the leaf designs cite them where they depend on them.

### Constraints

- **Engine.** The plugin requires the model API of the release core (`fab1cba836`): RFC 1's
  state layer with input-driven streams (`013bfd77ce`), #67583's model-state hooks, the
  state-group layout accessor, `token_values` (vllm#74077) and RFC 2, rebased as one branch. The
  release core does not carry core's speech-to-text route change for exact-sample chunks
  (Approach, section 3), so the model refuses core's file route on it. The harness PIN names the
  commit each round ran. It supports no other RFC 1 head: neither
  the state pool and stream admission of #67374 and #67375 nor the earlier single draft #65544.
  The model declares `SupportsPersistentState` with `persistent_state_stream_mode =
  "input_driven"` and one state group of `mamba_type` `PERSISTENT_STATE`, and reports failed rows
  through its sampler's failure flags and the model state's `take_failed_requests` (the
  `registration` design). The release core serves the model alone on core's `/v1/realtime`, and
  serves a frontend endpoint plugin such as `vllm-riva-frontend`, whose routes run through the
  session factory (Approach, section 2). The earlier build targets, stage 1 (the target core,
  `9503e3b878`) and stage 2 (stage 1 plus RFC 2, `bd06e77e05`), carry no input-driven streams,
  and v0.2.0rc2 does not support them.

  The plugin refuses to start on a core without #67583's model-state hooks or the state layer,
  naming what is missing. It does not yet refuse a core without the input-driven mode by name
  (Future roadmap). It refuses transaction graphs on a core whose `ModelState` lacks the state-group layout accessor.
  `docs/evidence.md` records the commits each acceptance tier was actually met on, and claims only
  the tiers met; a tier met on another core or in the turn mode is a historical record until it is
  met again on the target core. Python `>=3.11`.
- **Rollback.** The input-driven mode is fixed per model class, so the rollback is a release pair:
  the last turn-mode plugin `86cc01f` on core `9503e3b878` with frontend `b625886` (v0.4.0b4), tagged as a
  release before this design's port merges. The release that carries this design is plugin v0.2.0rc2
  with frontend v0.5.0rc1 on core `fab1cba8362a36f888c1fccd2c4e9f6c5b881782`. Release tags are Pete's.
- **Engine settings.** The resolved engine settings must be no prefix caching, no chunked prefill
  and a runner that captures no CUDA graph over the model's forward and compiles none of the
  model, and the plugin refuses to start otherwise. Asynchronous scheduling is accepted with
  transaction graphs on or off: each step writes its outputs into its own slot of the model's
  output ring, and a failed row's mark in the stream's page stops the stream's later rows on the
  device, so the model never waits for a step's result on the host. The forward plans each step
  on the host and replays the model's own graphs, which a runner graph of core's cannot record, so
  the model owns every graph it runs. Two configurations give such a runner:
  - `--enforce-eager`. Core then runs none of the three graph-capture hooks (it still calls
    `prepare_execution_memory`, `post_warmup` and `shutdown`), and the
    model captures its own encoder and decoder graphs on the first profiling dummy step.
    Transaction graphs are refused in this configuration.
  - The hook configuration: `enforce_eager` off, on CUDA. The model state reports to core that
    the model supports no runner graphs, so core resolves every `cudagraph_mode` it can reduce to
    NONE; the plugin accepts each mode that resolves so and each compilation mode that compiles
    nothing in the model, and refuses the rest with a remedy (the `registration` design, Runner
    configurations), with transaction graphs on or off. A serve command without runner options
    selects this configuration.
    Every graph the model runs, segment graphs and transaction graphs alike, is then captured in
    `capture_cudagraphs`, and none on the profiling dummy step. This configuration is accepted
    only when it selects at least one graph that the hook captures; the `registration` design
    names which selections those are. The hook is the capture path for every graph optimization the
    model adopts: a graphed arm refused under the hook configuration is refused only until its hook
    capture is specified and measured, and no design forecloses hook capture of a graph. With segment graphs alone it
    is an accepted configuration, and acceptance tiers 1 and 2 are claimed for it only once they
    have been met on it. Likewise a tier met only with the eager segment arms is a historical record
    for the default configuration until it is met again with the graphed arms.

  Prefix caching, which core resolves off for a model that declares persistent state, is accepted
  unset; the `registration` design states the rule for each setting. Chunked prefill stays off:
  core applies each input of an input-driven model whole in one row, refuses
  `persistent_state_chunked_prefill` for it and refuses an explicit `--enable-chunked-prefill`.
  `max_model_len` has a floor of 3 (the frontier token, the input and the token core reserves for
  sampling); no token count limits an input-driven stream, so the length does not grow with file
  duration.
- **Model-owned execution memory.** The model's long-lived working memory outside any graph, the
  peak transient memory of its execution and, under `--enforce-eager`, its captured segment graphs
  must be in place or exercised before core's memory profiling measures the budget that the KV
  cache, whose one group is the model's state group, must fit; graphs captured through the hook
  follow the next two constraints. Core binds the state pages to the model's state layer only
  after it allocates them. The model declines core's synthetic warmup requests, which its state
  cannot serve, so the profiling run is the only startup step that runs the model's transaction
  (the `registration` design, Engine settings). #67583 divides this between two hooks, and the
  model keeps them apart:
  long-lived working memory outside any graph is allocated in `prepare_execution_memory`, which
  every profiled budget counts; graphs captured through `capture_cudagraphs` are counted by core's
  graph-memory estimate, which runs only with a profiled budget, the estimate enabled and the
  extensible KV cache off, or, under the extensible KV cache, by core's reading of free memory
  after the captures, from which it sizes the KV cache, whatever the budget or estimate setting;
  with the extensible KV cache off and either a fixed budget or the estimate disabled, core counts
  them nowhere.
  Under `--enforce-eager` the `registration` design settles where the model captures its own
  graphs, using only the permitted model-adapter dependencies.
- **The hook's capture lifecycle.** With the graph-memory estimate running, core first captures
  over a minimal profiling KV cache, whose state group holds at most `max_num_seqs` pages, or the
  `--num-gpu-blocks-override` block count when that is set, then
  releases that capture through `clear_cudagraphs` and plans the state pages, then binds the
  serving state pages and captures again. The model's profiling capture therefore captures the same graphs as
  its serving capture, or graphs with at least their memory. When `clear_cudagraphs` returns, the
  plugin's objects hold the profiling state pages only through the references that core installed and
  clears in its teardown of the profiling KV cache (the state layer's `kv_cache` and the model
  state's `_state_group_layouts`), so after that teardown no object of the plugin keeps those pages
  allocated (the `registration` design, REG-STATE-018). Under the extensible KV cache core runs
  no estimate and captures once, over the serving KV cache while it has backed only its minimum
  blocks; it then runs `post_warmup`, reads the free memory and extends the cache, rebinding the
  state layer's views over the same pages with the final page count, while the state-group layout
  keeps its page count, base and strides until release, so the graphs stay valid with no
  recapture. With the extensible KV cache off and either a fixed budget or the estimate disabled,
  core captures once, after it plans the state pages. Core locks the workspace after the serving
  capture, so all workspace-backed memory is sized by the time that capture returns.
- **Graph memory is charged before capacity is fixed when core estimates it.** The default
  segment graphs retain about 2.3 GiB at 64 rows and 17.4 GiB at 128 at the 320 ms geometry
  under `--enforce-eager`, and
  capture's transient use is far larger (Approach, section 5). Transaction graphs retain more, and
  their memory is reported and judged on net effect, with no fixed ceiling (tier 5). Every
  graph the model captures through the hook must therefore be in core's graph-memory estimate
  before the state pages are planned whenever core runs that estimate, and a serving capture that
  retains more than its profiling capture fails startup. Under `--enforce-eager` the segment
  graphs are captured on the profiling dummy step, inside the profiled budget (Model-owned
  execution memory), and this constraint does not apply to them.
  Core charges hook-captured graph memory in one of two ways: through its estimate, before it
  plans the state pages, or, under the extensible KV cache, through its reading of free memory
  after the captures, before it sizes the KV cache. When it does neither (the extensible KV cache
  off and either a budget fixed through `--kv-cache-memory-bytes` or a startup plan, or the
  estimate disabled or unavailable), core subtracts no graph memory from the budget, so the budget
  must leave room; the model then logs that its graphs were not charged and the graph memory the
  serving capture retained. Under the extensible KV cache the model logs the same figures as
  measured, a startup plan's budget there included. A serving capture that cannot allocate fails
  startup with a message naming the option or segment arm, the graph whose capture failed (its
  cell, or its geometry, count or tier), the graph memory captured so far, and the KV-cache
  sizing. The plugin refuses the CuMem allocator and sleep mode (`registration`'s REG-ENG-003).
- **Engine surface.** Session operations use only `AsyncLLM` / `EngineClient` public and
  RFC-proposed calls, never `engine_core` or scheduler internals; the factory also reads the served
  tokenizer once with `vllm.tokenizers.cached_tokenizer_from_config` (SESS-TOK-001). The model adapter's own
  dependencies (model-state interface, the state layer's `MambaSpec` and manager configuration,
  scheduler output types) are an enumerated, permitted set kept in the `registration` design.
- **One geometry per server, chosen at startup.** The implementation has five geometries (80, 160,
  320, 560 and 1120 ms; right context 0, 1, 3, 6 and 13 frames), all tested, sharing one state
  layout. The checkpoint's card declares lookaheads 0, 3, 6 and 13; the server also accepts the
  implemented 160 ms geometry (lookahead 1), which the card does not declare. A server serves
  exactly one of the five, fixed at startup, as a model loaded in Hugging Face Transformers is
  fixed by its `num_lookahead_tokens`. The default is the checkpoint's own default lookahead
  (`default_num_lookahead_tokens` in the card's encoder configuration: 3, which is 320 ms), and
  `num_lookahead_tokens` in `--hf-overrides` selects another. The model warms execution and captures graphs for
  that geometry only. Every stream, a file on core's route included, runs at it: the model state
  fails, at planning, any row that carries another. The session factory's `open` takes only a locale, every session
  runs at that geometry, and a frontend neither passes nor reads a cadence. The plugin
  is released together with a `vllm-riva-frontend` release that opens streams by locale only;
  v0.4.0b1 reads the factory's served cadences when it starts and passes a cadence to `open`, so
  it fails startup against this plugin. Transaction graphs capture for the server's geometry,
  any of the five, with every scheduling setting and runner mode the hook configuration accepts.
  The retired native-burst option is refused.
- **Admission on stage 1.** Core admits a state stream when `AsyncLLM.generate` opens it, before it
  reads any input, and refuses one with `StreamAdmissionError` (reasons `active_limit`, at core's
  admission limit, and `engine_paused`). A file on core's transcription route is one stream: at
  `active_limit` the route answers HTTP 503 before the response starts. Core's `/v1/realtime` sends `session.created` when it
  accepts the WebSocket and opens the stream only when the client's first commit starts
  generation. On stage 1 a server at its admission limit therefore does not refuse a client at
  connection: the client receives `session.created`, and the refusal arrives after its first
  commit as an `error` event (`type` `error`, `code` `processing_error`) whose message names the
  reason. This is a limit of
  core's route on stage 1, which the user manual states (`registration`, REG-DOC-003).
- **Completeness.** The model and the session factory treat a transcript as complete only after a
  normal close: one completion report per input, in order, the final tail's last, then the close's
  terminal output, finish reason `"stop"` with no tokens. A session that ends any other way fails.
  Core's routes report other endings themselves: core's transcription route answers a failure
  before its response starts with the exception's status (400 for a refused option, 503 for an
  admission refusal or a retryable error) and, with `stream`, a failure after the response starts
  with an error frame under HTTP 200; `/v1/realtime` sends one `error` event with code
  `processing_error` and no final transcript.
- **No file-specific limits.** The model imposes no file-size or length limit. Core's
  transcription route reads and decodes the whole upload under core's limits (25 MiB, 600 s,
  256 MiB decoded), which belong to the operator and which the README states as core's. The model
  refuses beam search and any client completion limit as options that do not apply to audio
  transcription, on the first chunk, before admission; core also refuses beam search itself for an
  input-driven model. The model refuses to start under a foreign generation-config EOS. A burst of
  files can take active slots from realtime sessions: the operator sizes `--max-num-active-seqs`,
  and a frontend may gate files.
- **One server for streams and files.** The README documents one serve command for streams and
  files alike, at `--max-model-len 3` (Pete, 2026-12-12); the `registration` design derives the
  value and core's token budget from the command's own flags. The README names the owner of
  restart and drain. The user manual states core's transcription route limits as core's.
- **Distribution.** The vendored model modules keep their SPDX headers and contributor
  attribution. The repository carries `LICENSE` (Apache-2.0) and a `NOTICE` naming the source
  repository, branch and commit of the vendored code and listing the files changed here.

## Key Design Decisions

| Decision | Choice | Alternatives considered and why not |
| --- | --- | --- |
| Where model source evolves | This repository. The model was vendored from `pdtgct/vllm` branch `rfc1-5212-vllm` @ `43c0bed5bf`, recorded in `NOTICE`; all later model changes land here, and that branch's copy is superseded | Keep the core branch as source and carry a downstream patch set: every change made twice, on a branch outside any proposal. No vendored copy: needs a vLLM build carrying the model in-tree, which RFC 1 and RFC 2 do not propose |
| Architecture key | `Nemotron3_5AsrStreamingForRNNT`, selected through a registered config parser; the Hub card's `Nemotron3_5AsrForRNNT` stays the offline plugin's key | Register the card's key: zero-configuration serving, but it would override the offline plugin when both are installed and remove whole-file service from released-vLLM users. Consolidation onto one key is planned with the offline plugin's author (below) |
| Relationship to the offline plugin | Independent package now; planned merge with the offline plugin into one package under the card's key, choosing the implementation at startup by whether the engine provides the RFC 1 primitive | Replace the offline implementation outright: breaks released-vLLM users until RFC 1 ships. Keep two packages permanently: users must choose between two packages for one model |
| Complete files | Streams only: a file is a stream of packer units on its own active slot. Three entries reach the plugin: the stream path, core's transcription route with an exact-sample split and in-order `is_final`, and the Riva frontend's routes, which move to a session lease as frontend work (Pete, 2026-12-12) | A file row kind walked in bounded steps with a request-owned host buffer: a second row kind in every transaction and graph cell, and file-specific state. A plugin file endpoint: an HTTP route the plugin would own beside core's. A full-file forward pass: stalls the batch and is bounded by encoder positions. Delegating files to the offline plugin: a second implementation on the same server and the same ~400 s bound |
| Core API | Only the model API of the target core (Constraints, Engine): RFC 1's state layer with input-driven streams, #67583's hooks, the state-group layout accessor and core's route change; the plugin adapts to it | Keep the turn mode beside the input-driven mode: two paths for one model and every acceptance tier twice, while the release pair already gives a rollback. Stay on the state pool and stream admission of #67374 and #67375: RFC 1 proposes the state layer in their place. Make #67583 optional and detect it at startup: two core APIs to detect and test |
| Session factory on the target core | On core's input-driven stream: a session is one `AsyncLLM.generate` task, refusals pass core's reason through, a refused input fails the session, each unit's outcome is its completion report, and retirement is decided from how the task ended | Keep the factory on vllm#67375's stream-admission calls (`stream_admission`, `wait_stream_retired`): no proposal carries them |
| Frontend coupling | Structural protocol plus an entry-point group owned by the frontend; neither package imports the other | A shared interface package: a third release to coordinate for a small protocol |
| Whole-step graph replay | A `transaction-graph` component in this repository, designed against #67583's model-state capture hook; an unpublished whole-transaction prototype on an earlier in-tree copy of the model is its measured evidence base, not its source | Import the prototype's modules from a vLLM build: they are in no core proposal, and core would carry model code. Transplant the prototype's patches: they target an in-tree copy of the model that has diverged from this one, and they carry a model-owned memory admission that the hook makes unnecessary |
| Graph-memory accounting | Core's own accounting, through the capture hook: its graph-memory estimate (the profiling capture over core's minimal profiling KV cache, then the serving capture into core's graph pool) when it runs, or, under the extensible KV cache, its reading of free memory after the serving capture, from which it sizes the KV cache | A model-owned admission inventory and graph pool, retained through the profiling window and checked against the serving capture: core's estimate, or its reading after capture, already measures the same graphs before it sizes the state pages, and the inventory needs its own fit rule and release check. Extrapolating from one captured cell: unsound, because cells do not share memory predictably |
| Served geometry | One per server, any of the five implemented geometries, fixed at startup; the checkpoint's default lookahead unless `num_lookahead_tokens` overrides it | A served set with a cadence chosen per stream: every geometry is warmed and captured, multiplying graph memory and startup time (the `eager-graphed` encoder's and `dense-graphed` decoder's segment graphs, the default arms then, retained about 2.3 GiB at 64 rows at 320 ms, and capture takes about a minute), and a model loaded in Hugging Face Transformers already fixes its lookahead the same way. Only the card's four lookaheads: drops the tested 160 ms geometry. A fixed plugin default such as 160 ms: overrides what the checkpoint declares |
| Transaction graphs by geometry | The server's one geometry, any of the five; cells keyed by the encoder capture size at that geometry (the `transaction-graph` design) | Only the 80 and 160 ms geometries: the published checkpoint's default is 320 ms, so the option would be off for a default server |
| Transaction graphs on the target core | Offered under the serve command's scheduling and runner settings, under every KV-cache sizing, with each step's outputs in its own output ring slot (the `registration` design, Input-driven streams) | Require synchronous scheduling: the output ring keeps in-flight steps apart, so asynchronous scheduling needs no restriction. Require an explicit block count or budget: core's capture rule makes the default sizing safe |
| Transaction-graph acceptance | Served final latency and time to first transcript, graphs on against graphs off at 32 and 64 sessions, judged on net effect, with the exactness, fallback, memory, refusal and TLA+ clauses of tier 5 (Pete, 2026-12-12) | A step-time rule with a 5 ms threshold and a calibrated per-stream step cost: it can pass while served latency, which a user sees, worsens. Clauses for echo cells, feed-to-park admission demand, label drain, the end step, split steps and other-row counts: input-driven streams have only CHUNK rows, so these clauses have nothing to test. A clause limiting graphs to the 80 and 160 ms geometries: graphs capture at any of the five |
| Default segment execution | The compiled `dense-graphed` encoder at the capture-size grid, padded, and the `dense-graphed` decoder at padded tiers. From v0.2.0rc2 the compiled encoder replaces `eager-graphed`: on an A40 at every chunk size from 80 to 1120 ms, with cuDNN in IEEE FP32 on pre-release plugin `5b582ed`, transcripts were equal and p95 and p99 latencies no higher beyond run-to-run variation; under PyTorch's TF32 default, which v0.2.0rc2 serves, the arms were compared at 160 ms only (label sequences equal on 400 of 400 streams); at the cost of a startup of about 3 minutes, most of it compilation ([evidence](evidence.md#default-encoder-arm-on-an-a40)). The graphed pair was the fastest measured, with equal transcripts (in this plugin on A40 at 320 ms and 64 rows, median final latency about 416 → 163 ms and p95 789 → 243 ms in one light run; on the in-tree copy, on A100 at 160 ms and 64 streams under overload, encoder graphs with the batch-folded convolution cut regular service time about 52 %, without per-component attribution; the decoder graphs cut median final latency 58 % on A100 with 4 streams at 160 ms and the eager encoder, and 2 to 5 times on A40 with 32 streams at 560 and 1120 ms); bounded by `max_num_seqs`, which the serve command sets | The eager arms: the slowest measured pair, kept as the reference. The `eager-graphed` encoder: the default before v0.2.0rc2; no startup compilation, but final p95 and p99 latency higher at every chunk size on the target core, some differences within run-to-run variation (the 160 ms final p99 difference came from a pause in the measuring driver). An earlier serving result for the compiled encoder, on an older core, was mixed (median response time rose). The `compact-eager` decoder: beaten by `dense-graphed` |
| Encoder capture sizes | Core's default grid pattern below `max_num_seqs`, plus `max_num_seqs`; a bucket pads to the next size; transcript-equal outside batch-invariant mode, bitwise inside it with `eager-graphed` (a compiled-encoder graph equals its compiled frame); exact counts selectable; measured on an A40 at 320 ms: with the `eager-graphed` encoder, ready 35.5 s at 64 rows and 183.4 s at 512, with the same transcripts as exact counts | Every count from 1 to `max_num_seqs`: bitwise per step with `eager-graphed`, but startup measured 76 s at 64 rows and 1,938 s at 512 on an A40 at 320 ms. Powers of two: 10 graphs at 512, but a 257-row bucket replays 512 rows. A capture cap with split replays or eager above it: bounds memory, but adds replays or an eager serving path per step, and leaves transaction-graph cells above the cap without encoder storage. The grid is arm-independent, so the compiled `dense-graphed` encoder's capture through core's hook uses it with fewer compiled shapes |
| Graph memory that core neither estimates nor measures | Allowed: with the extensible KV cache off and either a fixed budget or the estimate disabled, the budget must leave room, the model logs the uncharged graph memory, and an allocation failure in the serving capture fails startup with the figures; under the extensible KV cache, which measures after the captures, the model logs the graph memory as measured | Refuse the option under a fixed budget: a default-on option would then break every deployment that fixes its budget |

### Same model, two implementations

This plugin and the offline plugin serve the same checkpoint and weights; neither has a
full-context variant. The encoder is block-causal, which is why equal transcripts are the
*acceptance target* for a whole-file pass and a stream at the same lookahead under the matched
conditions in Goals. Across the two implementations (preprocessing, tail handling, numerical
execution), whole-file transcripts are equal at lookaheads 3, 6 and 13 on seven public AMI clips
of 20 s to 293 s; at lookahead 0, two of the seven differ away from the file end
([evidence](evidence.md#tier-3-with-the-offline-plugin-on-plugin-964867d)). The offline
plugin's vLLM fp32 output equalled the Transformers fp32 reference on the clips measured so far
(public AMI clips of 20 s to 134 s, one 10.9 s LibriSpeech clip, and a 293 s AMI concatenation
at `--max-model-len 5000`), which
makes it a useful independent reference at a matched lookahead within its supported length. The
implementations differ:

| | Offline plugin | This plugin (target design; installed-engine validation pending) |
| --- | --- | --- |
| Engine | released vLLM; Transformers modules | the stage 1 build (stage 2 for frontends), defined in Constraints; native vLLM implementation |
| Execution | one encoder pass over the whole file, per-request RNN-T decoder state; no live audio continuation | encoder caches and decoder state carried in a state page from chunk to chunk |
| Live streaming (`/v1/realtime`, frontends) | no | designed for it |
| Whole-file length | encoder frames ≤ min(5000, `max_model_len`): files above about 164 s are refused at the default `max_model_len` of 2048, above about 400 s at 5000 | no model limit; a file is a stream, bounded on core's route by core's upload and decode limits |
| Lookahead | accepted by the model per request; its transcription API sets only the language, so the processor default applies | the server's one geometry, fixed at startup, for streams and files alike |
| Engine settings | Model Runner V2, `--enforce-eager`, TP = PP = 1; no quantization or speculative decoding | no prefix caching, no chunked prefill, a runner that captures no graph over the forward under any accepted `cudagraph_mode`; asynchronous scheduling accepted with transaction graphs on or off (Constraints) |

## Success Metrics

Acceptance is tiered; a claim names the tier it has met and the build (stage 1 or stage 2) it was
met on. Stage 1 can meet every tier on core's routes. The CPU conformance suite for the session
factory needs only the frontend and its `vllm-riva-frontend-dev` test distribution installed at
the pinned release tag; it runs the factory against an engine double that models core's
input-driven stream. Only legs served through a frontend (`Recognize`, a frontend's streaming
endpoint) need stage 2.

1. **CPU conformance.** Unit and contract tests, including the frontend's conformance suite run
   against this plugin's real factory with nothing skipped, pass without a GPU.
2. **Installed-engine cycle.** On the target build with the plugin installed: plugin load →
   stream started → audio → final transcript → state page freed, for one and for concurrent
   sessions, at each of the five chunk sizes. The state pages are freed when core's
   `vllm:kv_cache_usage_perc` gauge, read from the server's `/metrics` endpoint after every
   session of the run has ended, is 0, as it is before the first session. On stage 1 the stream
   is a `/v1/realtime` session; on stage 2 it is also a frontend session through the factory. The
   run follows the persistent-state design's PSTATE-ACC-009 (five synchronous runs precede the
   asynchronous arm, with its tolerance branch outside batch-invariant mode) and PSTATE-ACC-015
   (the asynchronous arm under the build's default settings, naming `cudagraph_mode` NONE in place
   of core's outer capture). In the default configuration the startup log reports the segment
   graphs' retained memory and capture time; both are measured at each geometry before that
   geometry is claimed.
3. **Equivalence.** On public clips from 20 s to over 400 s, whole-file transcripts (core's
   transcription route and `Recognize`) equal the streaming transcript under the matched
   conditions of Goals, and at a matched lookahead equal the offline plugin's within its supported
   length.
4. **Mixed load** (Pete, 2026-12-12). At 320 ms, one server alternates stream-only (A) and mixed
   (B) passes after a warm-up pass. A block is one A pass and one B pass, each 32 concurrent paced
   `/v1/realtime` sessions over the same 200 utterances; B keeps one file request in flight from
   10 s. The tier passes when the 95% upper bound of pooled p95(B) / pooled p95(A), by
   paired-block bootstrap (blocks resampled with A and B kept together), is at most 1.10 over at
   least 10 complete blocks. Every attempt and its failure reason are kept. An application or
   server failure (a failed or aborted session the server caused) prevents qualification. A block
   may be replaced only for an invalidation named before the run and independently attributable
   to infrastructure or the harness (for example, a pod loss or a client crash), at most twice. An
   unexplained failure, or fewer than 10 complete blocks, leaves tier 4 inconclusive, never a
   pass. Each utterance's final transcript in every B pass equals its final transcript in every A
   pass of the run: the comparison is internal to the run, against no baseline or reference build,
   and shows that file load does not change streaming transcripts. The claim is judged on net
   effect. Tier 4 is met, and
   claimed, separately with transaction graphs off and with them on, each under this rule.
5. **Transaction graphs** (opt-in; Pete, 2026-12-12). At each qualified geometry, graphs on
   against graphs off on the same server configuration under the plain asynchronous command, at
   32 and 64 sessions: transcripts equal, 0 fallbacks, and final latency p50/p90 and time to first
   transcript judged on net effect against same-configuration spread, with ready time, graph
   memory and KV blocks reported. A numerical mode is a precision policy and a batch-invariance
   setting. Tier 5 has two: FP32 (`--dtype float32`, `experimental_encoder_compute_dtype` unset or
   `float32`) with batch-invariant mode off, and FP32 with it on (`VLLM_BATCH_INVARIANT=1`). The
   encoder-only FP16 policy (`experimental_encoder_compute_dtype` `float16`) is an unqualified
   experiment that no tier 5 claim covers, and so is its variant that also stores the encoder's
   attention and convolution state at FP16 (`experimental_encoder_state_dtype` `float16`, valid
   only with the FP16 encoder; it holds the same values as the FP32 page in half the bytes), and
   so is the option that stores each layer's projected attention window in a ring in place of
   its normed inputs (`experimental_encoder_window_state` `projections`, valid with either
   state dtype; it holds the same window values, so the page grows by one head and the key
   plane per layer, and it needs `att_context_left` at least the widest step's valid frames;
   `experimental_encoder_window_layout` `shift`, valid only with it, keeps the planes in
   logical order and advances them by the inputs form's per-row gather instead of a ring: the
   page has the same bytes, its head entry is a spare that is never written).
   A claim names its mode. In each of the two modes:
   1. step outputs and resident state equal bit for bit for the same row plan on the
      qualification workload;
   2. the same on a mixed workload with files in flight on core's route;
   3. steps no cell covers run with their expected fallbacks;
   4. graph memory and installed-engine checks pass under the three engine configurations;
   5. the refusal list refuses each of its configurations;
   6. the TLA+ models of the asynchronous chain check without violations.

   Clauses 1 to 3 apply to steps made only of CHUNK rows.

   The `transaction-graph` design states each clause's procedure, its engine configurations
   and its refusal list. A geometry is qualified one at a time: tier 5 in full at 320 ms; the
   served comparison at 80 and 160 ms, with their other clauses at their own qualification; and
   transcript checks with graphs on at 560 and 1120 ms.

On input-driven streams (the release core), tier 1 is met, tier 2's serving checks passed at 80,
160 and 320 ms, tier 3 is not met at 320 ms, tier 4 at 320 ms is inconclusive with five of the ten
blocks its rule needs, and tier 5's served comparison passed at 80 and 160 ms at 32 and 64
sessions (`docs/evidence.md`, "Acceptance tiers on v0.2.0rc2 and the release core"); qualification
at 512 streams remains outstanding.

Falsification signals: any whole-file transcript that differs from streaming under matched
conditions; any session factory session or core transcription request reported complete without
its normal close; a slot that outlives its request's release; a stream input applied out of
order, twice or not at all; with transaction graphs on, any covered step whose outputs or resident
state differ from the option-off step's, or, where core ran its graph-memory estimate, any serving
capture of transaction graphs with no profiling capture before it or one that retained more graph
memory than that profiling capture.

## References

- RFC 1: [vllm#65543](https://github.com/vllm-project/vllm/issues/65543); the state-layer implementation with input-driven streams, `pdtgct/vllm` at `013bfd77ce` (the input-driven admission length in `vllm/v1/core/sched/input_driven.py`, the delivery of later inputs in `vllm/v1/worker/gpu/model_runner.py`, core's route limits in `vllm/envs.py`; `SupportsPersistentState` in `vllm/model_executor/models/interfaces.py`, the state-group check `verify_persistent_state_groups` in `vllm/v1/core/kv_cache_utils.py`, `ModelState.take_failed_requests` and `ModelState.state_group_layouts` in `vllm/v1/worker/gpu/model_states/interface.py`, the profiling KV cache in `vllm/v1/worker/gpu/cudagraph_utils.py`); [#67583](https://github.com/vllm-project/vllm/pull/67583) (model-state hooks and graph capture); drafts the state layer replaces: [#67374](https://github.com/vllm-project/vllm/pull/67374) (state pool), [#67375](https://github.com/vllm-project/vllm/pull/67375) (stream admission), [#65544](https://github.com/vllm-project/vllm/pull/65544)
- Speech-to-text core PRs: [#67144](https://github.com/vllm-project/vllm/pull/67144) (fail `error` and `abort` endings), [#67151](https://github.com/vllm-project/vllm/pull/67151) (request fields)
- The turn-mode rollback release pair: plugin `86cc01f`, core `pdtgct/vllm` `9503e3b878`, frontend `b625886`
- RFC 2: [vllm#65545](https://github.com/vllm-project/vllm/issues/65545), PRs [#65546](https://github.com/vllm-project/vllm/pull/65546) and [#67294](https://github.com/vllm-project/vllm/pull/67294) (readiness and draining)
- Model card: [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
- Offline plugin: [Sohaib-Ahmed21/vllm-nemotron-asr-plugin](https://github.com/Sohaib-Ahmed21/vllm-nemotron-asr-plugin); its vLLM PR [vllm#59827](https://github.com/vllm-project/vllm/pull/59827)
- Frontend: [pdtgct/vllm-riva-frontend](https://github.com/pdtgct/vllm-riva-frontend)
- Feature request: [vllm#47455](https://github.com/vllm-project/vllm/issues/47455)

### Credits

- Sohaib Ahmad's [vllm#59827](https://github.com/vllm-project/vllm/pull/59827) and offline plugin
  serve this checkpoint's complete-audio transcription in vLLM; the offline plugin is this plugin's
  independent reference for whole-file transcripts (Same model, two implementations).
- The state layer builds on vLLM's `MambaSpec` state groups and hybrid KV-cache manager, and the
  live-stream path on vLLM's streaming input and Realtime API (`/v1/realtime`).
- The checkpoint, its card and its tokenizer are NVIDIA's
  ([model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)).

## Future roadmap

- **Runner-captured graphs.** Core capturing graphs over the model's forward, piecewise through
  breakable CUDA graphs or full. Trigger and shape: the `registration` design, Future roadmap
  items 5 to 7.
- **One size list for every padded graph.** The decoder's tiers on the encoder's grid. Trigger: a
  measurement shows the decoder's power-of-two padding costing latency. Shape: the decoder calls
  the encoder's size function.
- **Encoder capture cap.** A largest captured size below `max_num_seqs`, with split replays or the
  uncaptured transition above it. Trigger: a deployment whose graphs at its `max_num_seqs` do not
  fit. Shape: buckets above the cap replay the largest graph over several row slices, or run the
  uncaptured transition; the transaction-graph cells' nesting is specified with it.
- **Latency tier for the plain default.** The README's serve command leaves scheduling at core's
  default, asynchronous, and no latency tier is met for it or for any other configuration on the
  target core; on the release core tier 4 at 320 ms is inconclusive with five of the ten blocks
  its rule needs. In same-pod pairs with transaction graphs off on 2026-11-30, the final latency
  median under asynchronous scheduling was 16.6 times (80 ms) and 8.5 times (160 ms) that under
  synchronous scheduling; the pairs also differed in the runner and compilation modes and a
  read-only worker extension, and the cause is not measured (`docs/evidence.md`, The
  transaction-graph option under the plain serve command). Trigger: an unprofiled served latency
  run with repeats on the target core. Shape: the run is recorded in `docs/evidence.md` and the
  README's Expected performance cites it; the `registration` design's Future roadmap item 9 holds
  the scheduling comparison.
- **M2, core FULL_DECODE_ONLY.** One launch per step. Trigger: the transaction-graph chain
  qualified at a geometry. Shape: the model state reports `UNIFORM_SINGLE_TOKEN_DECODE` with
  capture-capable `prepare_dummy_inputs` and `prepare_attn`.
- **M3 to M6, toward megakernels.** Fused glue kernels; RNN-T greedy decode as one kernel; a
  persistent decoder kernel, then a step megakernel. Trigger for
  each: the measured kernel count or device-time share after the step before.
- **Transaction graphs default-on per geometry.** Trigger: that geometry qualified under tier 5
  and Pete's approval. Shape: a default change under LID light.
- **Frontend channel demux.** Trigger: a multichannel client. Shape: the frontend splits channels
  into separate streams, one lease each; today it refuses non-mono audio.
- **Read-ahead across feeds.** Trigger: A40 time to first transcript when a session falls behind.
  Shape: a frontend release of the session protocol (the `session` design, Future roadmap).
- **`register()` refuses cores without input-driven streams by name.** Trigger: the next plugin
  release. Shape: a check of `persistent_state_stream_mode` in
  `engine_flags.CORE_CHECK_DEPENDENCIES`, with a test, so stage 1 and stage 2 cores fail at
  `register()` with a message naming the missing mode.
- **Core's file route for this model.** Trigger: core splits a file at exact sample positions
  (the `transcription` design). Shape: a plugin release whose `get_generation_prompt` builds
  chunk prompts instead of refusing, with `register()` checking `stream_chunk_samples`.
- **Other codecs and full Riva file support.** Trigger: a user need beyond PCM. Shape: an opt-in
  layer, such as the frontend plugin, that maps encodings to core's decoder; the main plugin does
  not depend on it.
- **Latency parity with NVIDIA's NIM.** No measurement compares this plugin's streaming latency
  with an NVIDIA NIM serving the same checkpoint. Trigger: tier 4 met on stage 1, with transaction
  graphs off and on, and a NIM that serves this checkpoint available for a side-by-side run. Shape:
  the same paced LibriSpeech streams against both servers on one GPU, comparing final latency and
  time to the first transcript, recorded in `docs/evidence.md` with both builds.
