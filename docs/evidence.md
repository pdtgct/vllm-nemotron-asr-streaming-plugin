# Evidence

This document records every acceptance claim for `vllm-nemotron-asr-streaming`. An acceptance
claim states that a build met one tier of the acceptance criteria. Each claim names the tier, the
build and the source revisions. Claims from earlier builds are marked historical.

The [high-level design](high-level-design.md) (Success Metrics) defines the five tiers:

1. CPU conformance: unit and contract tests, including the frontend's conformance suite, pass
   without a GPU.
2. Installed-engine cycle: on the target build, a stream runs from plugin load to final transcript
   and slot retirement, for one session and for concurrent sessions.
3. Equivalence: on public clips from 20 s to over 400 s, whole-file transcripts equal the streaming
   transcript.
4. Mixed load: the latency goal holds in unprofiled serving measurements.
5. Transaction graphs: the opt-in option meets its exactness, speed and memory criteria, separately
   at 80 ms and at 160 ms, on the A40 at FP32, on the build the release supports (the release core
   for v0.2.0rc2 to v0.2.0rc4; the records below that ran on stage 1 are historical).

The raw evidence is in the project's private harness repository `pdtgct/nemotron-omni-port`,
under the experiment directories named below. The [README](../README.md#expected-performance) summarizes the
figures, and the [user manual](manual.md) explains the settings they depend on.

Before 2026-11-29 the README's serve command carried `--enforce-eager --no-async-scheduling`. Records
below that say "the README's serve command" or "the README's configuration" mean that command, as
the record states; the README's current serve command sets neither flag.

## Contents

- [Builds](#builds)
- [Tier 2 on the state-pool build](#tier-2-on-the-state-pool-build)
- [Unpublished measurement under `--enforce-eager`](#unpublished-measurement-under---enforce-eager)
- [Served accuracy on the target core](#served-accuracy-on-the-target-core)
- [Light round on the parent of the target core](#light-round-on-the-parent-of-the-target-core)
- [Block-0 capture under every KV-cache sizing](#block-0-capture-under-every-kv-cache-sizing)
- [Stream-only servers at `--max-model-len 144`](#stream-only-servers-at---max-model-len-144)
- [Runner-mode matrix on the target core](#runner-mode-matrix-on-the-target-core)
- [Tier 2 on the target core](#tier-2-on-the-target-core)
- [Chunked prefill on and off on the target core](#chunked-prefill-on-and-off-on-the-target-core)
- [Tier 4 at 320 ms on the target core](#tier-4-at-320-ms-on-the-target-core)
- [Segment-graph memory and `--max-num-seqs` on the target core](#segment-graph-memory-and---max-num-seqs-on-the-target-core)
- [Encoder capture sizes on the target core](#encoder-capture-sizes-on-the-target-core)
- [Padded encoder in transaction-graph cells](#padded-encoder-in-transaction-graph-cells)
- [The transaction-graph option under the plain serve command](#the-transaction-graph-option-under-the-plain-serve-command)
- [Transaction graphs, tier 5](#transaction-graphs-tier-5)
- [Tiers 1 to 4 on plugin `61ffe98`](#tiers-1-to-4-on-plugin-61ffe98)
- [Tier 3 at 160, 560 and 1120 ms on plugin `7f77fab`](#tier-3-at-160-560-and-1120-ms-on-plugin-7f77fab)
- [Tier 3 with the offline plugin on plugin `964867d`](#tier-3-with-the-offline-plugin-on-plugin-964867d)
- [Tier 1 on plugin `v0.2.0rc1` with frontend `v0.5.0rc1`](#tier-1-on-plugin-v020rc1-with-frontend-v050rc1)
- [Tier 1 and the stage 2 `Recognize` round on plugin `5f1ca15`](#tier-1-and-the-stage-2-recognize-round-on-plugin-5f1ca15)
- [cuDNN FP32 precision and repeatability on an A40](#cudnn-fp32-precision-and-repeatability-on-an-a40)
- [Default encoder arm on an A40](#default-encoder-arm-on-an-a40)
- [v0.2.0rc2 on an A40](#v020rc2-on-an-a40)
- [Labels against NeMo's cache-aware inference pipeline](#labels-against-nemos-cache-aware-inference-pipeline)
- [Acceptance tiers on v0.2.0rc2 and the release core](#acceptance-tiers-on-v020rc2-and-the-release-core)
- [v0.2.0rc3 on an A40](#v020rc3-on-an-a40)
- [FP16 encoder state on an A40](#fp16-encoder-state-on-an-a40)
- [v0.2.0rc4 with frontend `v0.5.0rc2`](#v020rc4-with-frontend-v050rc2)
- [Owed](#owed)
- [Historical entries](#historical-entries)
- [Future roadmap](#future-roadmap)

## Builds

- Release core (v0.2.0rc2 to v0.2.0rc4): `pdtgct/vllm` `stage2-d4-token-values-20261214` @
  `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` (`fab1cba836`): RFC 1 persistent state with
  input-driven streams (D4), `token_values` (vllm#74077) and RFC 2, over the precompiled wheel of
  upstream `842f74fa8d` (cu132). Chunked prefill is off for this model and core refuses
  `--enable-chunked-prefill`. Its GPU records are
  [v0.2.0rc2 on an A40](#v020rc2-on-an-a40), which ran v0.2.0rc2's code, and pre-release plugin
  builds `5b582ed` and `83a24c9`, recorded in
  [cuDNN FP32 precision and repeatability on an A40](#cudnn-fp32-precision-and-repeatability-on-an-a40),
  [Default encoder arm on an A40](#default-encoder-arm-on-an-a40) and
  [Labels against NeMo's cache-aware inference pipeline](#labels-against-nemos-cache-aware-inference-pipeline)
  (whose TF32 leg ran v0.2.0rc2's code). Its acceptance records are
  [Acceptance tiers on v0.2.0rc2 and the release core](#acceptance-tiers-on-v020rc2-and-the-release-core):
  tier 1 achieved, tiers 2 and 5 partly achieved, tier 3 not met and tier 4 inconclusive. v0.2.0rc3's records are
  in [v0.2.0rc3 on an A40](#v020rc3-on-an-a40), and v0.2.0rc4's in
  [v0.2.0rc4 with frontend `v0.5.0rc2`](#v020rc4-with-frontend-v050rc2).
- Stage 2 (historical): `pdtgct/vllm` `stage2-build-20261208` @ `bd06e77e058fc7baf019087e119d9a5b37551423`
  (`bd06e77e05`), stage 1 (`9503e3b878`) plus RFC 2 applied without moving the upstream base:
  vllm#65546 as merged upstream (`33d6db79bc`) and vllm#67294's own changes (its head `59a263c92b`
  against its main parent). It leaves out #67294's `/health_generate` changes, which need upstream
  code newer than the base. It installs over the same precompiled wheel as stage 1 (`842f74fa8d`,
  cu132) and carries neither vllm#67144 nor #67151. The session factory was qualified on it for
  plugin `5f1ca15` (historical;
  [Tier 1 and the stage 2 `Recognize` round](#tier-1-and-the-stage-2-recognize-round-on-plugin-5f1ca15)).
- Stage 1 (target core, historical): `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, the persistent-state
  layer with the #67583 model-state hooks. Tier 2 was met on it with chunked prefill off
  ([Tier 2 on the target core](#tier-2-on-the-target-core)); with chunked prefill on, the README
  command's default from plugin `4dbbc2c` until the input-driven port, tier 2 was met at 320 ms for `--enforce-eager --no-async-scheduling` and
  tier 3's core-route file and stream equivalence leg at 320 and 80 ms
  ([Tiers 1 to 4 on plugin `61ffe98`](#tiers-1-to-4-on-plugin-61ffe98)) and at 160, 560 and
  1120 ms ([Tier 3 at 160, 560 and 1120 ms](#tier-3-at-160-560-and-1120-ms-on-plugin-7f77fab)), and
  again at all five with the offline comparison at lookahead 3
  ([Tier 3 with the offline plugin](#tier-3-with-the-offline-plugin-on-plugin-964867d)). The served
  accuracy round below ran on its ancestor `cbf13fed4a`; the light round below ran on `de0b0bccdb`,
  the parent of `cbf13fed4a`, which differs only in core's persistent-state detokenizer. Plugin
  revisions before `4dbbc2c` did not declare `persistent_state_chunked_prefill`, so this core kept
  chunked prefill off for the model, raised the unset token budget to at least `--max-model-len`
  and refused an explicit `enable_chunked_prefill`. From plugin `4dbbc2c` until the input-driven
  port, core turned chunked prefill on by default for the model; each record below states the
  configuration it measured.
  Cores `cbf13fed4a` and `de0b0bccdb` predate that refusal and ran the model with chunked prefill
  on.
- State-pool build (historical; the baseline for retiring the state pool, with plugin `v0.1.0b2`):
  `pdtgct/vllm` `hook-build-20261114b` @ `9c40a6ffd66ce4019ebcc6a0efac126bdbb4f6ee`
  (with #67583), precompiled wheel `191e5d5df2` (cu132), one NVIDIA A40 at FP32, card revision
  `ea30d66d`, frontend v0.4.0b3. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-15-plugin-tier2-hook-build/`, `experiments/2026-11-15-plugin-h1-txg-tier5-a/`
  and `experiments/2026-11-15-plugin-h1-txg-tier5-b/`. Its core predates the chunked-prefill refusal
  of `9503e3b878` and ran the model with chunked prefill on: the tier 5 calibration record
  (`experiments/2026-11-15-plugin-h1-txg-tier5-a/RESULT.md`) reports `max_num_batched_tokens` 2048.
- Stage 2 was not measured on the state-pool build; frontend v0.4.0b3 passed CI on CPU only.

## Tier 2 on the state-pool build

- Partly achieved (state-pool build `9c40a6ffd6`, plugin `8166d85`, hook configuration, default
  segment arms, transaction graphs off), tier 2 (installed-engine cycle) at 320 ms: with
  `--max-num-seqs 64` and `--max-model-len 77000`, 5,559 LibriSpeech `/v1/realtime` sessions at
  concurrency 32 all ended `stop`, with WER 3.57 % on test-clean and 7.99 % on test-other. One final,
  for `2414-128291-0020` (test-other, 1.25 s, a known empty final), was empty, and the WER counts it
  as deletions. 640 test-clean sessions at concurrency 64 all reached a final transcript (WER
  2.89 %). The server logged no preemption and no error. GPU tier at plugin `adfb24b`: 173 of 175
  tests passed, 2 skipped, 0 failed.

The serving run's command was the README's serve command with `--enforce-eager` replaced by
`-cc.cudagraph_mode none -cc.mode none` (the hook configuration), at the checkpoint's default
lookahead, 3 (320 ms), with the default segment arms. The client sent audio at real-time pace.
Figures from the same run (state-pool build `9c40a6ffd6`, plugin `8166d85`, one A40):

| Figure | Value |
|---|---|
| `vllm serve` ready after launch | 130.6 s |
| Segment graphs retained, profiling capture | 1,544 MiB, captured in 42.6 s |
| Segment graphs retained, serving capture | 716 MiB, captured in 41.4 s |
| Core's graph pool | 0.70 GiB, against its 1.57 GiB estimate |
| Device memory in use (`nvidia-smi`), peak | 16,445 MiB, on the memory-profiling step |
| Available KV memory | 35.74 GiB. The persistent state pool (vllm#67374) reserves `max_num_seqs + 1` state pages by default, so the 65 requests its KV budget admitted at 77,000 tokens are that fixed page count, not a measured stream capacity; not a current result |
| Final latency, concurrency 32, p50 / p99 | 206 / 430 ms (test-clean), 198 / 417 ms (test-other) |
| Final latency, concurrency 64, p50 / p99 | 234 / 499 ms (first 640 test-clean utterances) |

Final latency runs from the client's final commit to `transcription.done`. With
`--max-num-seqs 64`, the server started, both segment-graph captures fit, and 64 concurrent sessions
completed. The largest sampled step held 38 rows. Paced arrivals spread the chunks, so no 64-row
step was observed. On the state-pool build, tier 2 figures under `--enforce-eager` and at
lookaheads other than 320 ms remain unmeasured; the target core's are in
[Tier 2 on the target core](#tier-2-on-the-target-core).

## Unpublished measurement under `--enforce-eager`

These figures carry no acceptance tier. They come from an unpublished A40 measurement at 320 ms
under `--enforce-eager`, the runner configuration of the README's serve command. They supplied that
command's former interim `--max-num-seqs 64`, which the target core's tier 2 record now verifies.

| `--max-num-seqs` | Segment graphs retained | Device memory in use during capture, weights included | Startup |
|---|---|---|---|
| 32 | about 1.1 GiB | 7.0 GiB | about 41 s |
| 64 | about 2.3 GiB | 18.3 GiB | about 78 s |
| 128 | about 17.4 GiB | 44.4 GiB of the card's 45 GiB | about 182 s |

With the eager arms, startup took about 25 s. At 64 rows, 160 ms retained 1.8 GiB and 80 ms
retained 1.6 GiB.

The target core reproduces the 128-row growth; the evidence supports core's allocator split limit as its cause
([Segment-graph memory and `--max-num-seqs` on the target core](#segment-graph-memory-and---max-num-seqs-on-the-target-core)).

## Served accuracy on the target core

No tier is met by this round. It records served word-error rate on stage 1.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `cbf13fed4a`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `0951319`; card revision `ea30d66d`; one NVIDIA
  A40 at FP32; 2026-11-26. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-26-plugin-wer-cbf13fed4a/`.
- 200 paced LibriSpeech test-clean utterances at 32 sessions on `/v1/realtime`, 0 failed in every
  run. Word-error rate under `--enforce-eager`:

  | Chunk size (ms) | 80 | 160 | 320 | 560 | 1120 |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | WER (%) | 3.15 | 2.63 | 2.55 | 2.70 | 2.44 |

- At 320 ms with no runner flag, WER is 2.55% and all 200 transcripts equal those under
  `--enforce-eager`.
- One unprofiled run per setting with no repeats: no latency claim rests on this round.

## Light round on the parent of the target core

No tier is met by this round. It ran on `de0b0bccdb`, the parent of stage 1, which differs only in
core's persistent-state detokenizer, and records measurements that the owed tiers build on.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `de0b0bccdb`, with precompiled wheel `842f74fa8d`
  (cu132), torch 2.14.0+cu132; plugin `feat/core-graphs-20261123` @ `2a55139`; card revision
  `ea30d66d`; one NVIDIA A40 at FP32; 2026-11-26. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-25-plugin-core-graphs-a40/`.
- Served transcripts, 200 paced LibriSpeech test-clean utterances at 32 sessions on `/v1/realtime`,
  compared by utterance id, are equal in every comparison:
  - the hook configuration (`-cc.cudagraph_mode none -cc.mode none`) and no runner flag, each
    against `--enforce-eager`, at 80, 160, 320, 560 and 1120 ms;
  - asynchronous scheduling, with and without `--enforce-eager`, against synchronous
    `--enforce-eager` at 160 and 320 ms;
  - under `VLLM_BATCH_INVARIANT=1`, 8 sessions and 1 session (20 utterances) against 32 sessions at
    320 ms;
  - transaction graphs on (`transaction_graph_populations=[63]`) against off at 80 and 160 ms under
    the restricted startup (`--num-gpu-blocks-override 65`, NONE/NONE, synchronous scheduling).
- The state-layer memory check (REG-STATE-019) passed in both arms.
- Served accuracy is not valid on this build. Word-error rate is 47 to 100%, rising as the chunk
  size falls, in every arm alike: finals lose the space before a word that starts a turn. The cause
  is in core's detokenizer for persistent-state streams, which starts each turn's decoding from the
  turn's prompt; the fix belongs to core. No accuracy, latency or block-count figure is claimed.
- Plugin GPU tests: registration 8 of 8 after one test correction; transcription 26 passed, 10
  failed; transaction graphs 113 passed, 3 failed (the exhaustive and random-plan equivalence cases
  were not run). Every failure is in the tests' own setup: the ten transcription tests build their
  stream reference through the session factory, which is not available on stage 1; the three
  transaction-graph tests start an engine without the restricted startup, or pass a Python function
  to a multiprocess engine.

## Block-0 capture under every KV-cache sizing

No tier is met by this round. It records the GPU checks of transaction graphs whose capture rows
sit on block 0, with the encoder captured at every CHUNK count, the behaviour of
`encoder_capture_sizes` `"exact"`, under each KV-cache sizing core offers, on stage 1.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `21b5981`, with the test-support fixes and the
  capture record's plain torch version that `37115a1` and `3a0a046` carry; one NVIDIA A40 at FP32;
  2026-11-27. Evidence: `pdtgct/nemotron-omni-port` `experiments/2026-11-27-plugin-followup-b-a40/`
  and `experiments/2026-11-27-plugin-hlc-a40/`.
- TXG-QUAL-028 at 80 and 160 ms, under the extensible KV cache, a profiled budget with
  `--no-enable-extensible-kv-cache` and a fixed `--num-gpu-blocks-override`: one stream served alone
  and each of TXG-QUAL-004's files transcribed alone replayed cells with no fallback of reason
  `signature` and produced transcripts equal to `B_hook`'s under the same sizing.
- TXG-QUAL-029: the exactness runs under the extensible KV cache, `Q` and `M` and the fallback steps,
  compared equal, with every committed page outside the detached copy unchanged, inside the
  preregistered headroom.
- TXG-QUAL-022 (the uncharged-memory WARNING under a fixed `--kv-cache-memory-bytes`), TXG-CAP-018
  and TXG-EQ-003 on CUDA, the other transaction-graph GPU tests except TXG-EQ-002's exhaustive and
  random-plan cases, which the round did not run (two of these tests passed only on rerun, after
  plugin fixes `37115a1` and `3a0a046`), REG-ENG-032's and REG-STATE-019's arms with transaction
  graphs on, and the transcription GPU tests (36 passed, 2 skipped) passed.
- Served transcripts at 32 sessions with transaction graphs on under the default sizing were not
  measured in this round; no served throughput, latency or tier 5 claim rests on it.

## Stream-only servers at `--max-model-len 144`

No tier is met by this round. A server that serves only streams runs at `--max-model-len 144`, the
smallest context that holds one stream unit, and so keeps core's default token budget of 2048. Every
server of this round ran on `9503e3b878` with chunked prefill off (Builds).

- Build: as [Block-0 capture under every KV-cache sizing](#block-0-capture-under-every-kv-cache-sizing),
  at plugin `21b5981`. Evidence: `experiments/2026-11-27-plugin-followup-b-a40/`.
- Baseline: the servers of [Served accuracy on the target core](#served-accuracy-on-the-target-core)
  (core `cbf13fed4a`, plugin `0951319`, chunked prefill on, a token budget of 2048, the manual's
  `--max-model-len`).
- 200 paced LibriSpeech test-clean utterances at 32 sessions on `/v1/realtime` under
  `--enforce-eager`: word-error rate 3.15% at 80 ms, 2.55% at 320 ms and 2.44% at 1120 ms, every
  transcript equal to the baseline server's, and every request finished
  with `stop`, none length-capped. At 320 ms with no runner flag, all 200 transcripts equal those
  under `--enforce-eager`.
- The startup memory figures match the baseline's: the same available KV cache memory, block count,
  encoder cache and graph memory. Initialization times differ. With chunked prefill off, at
  `--max-model-len 77000` core raises the token budget to the context length, which takes about
  14 GiB of available KV cache memory on the A40 (`experiments/2026-11-26-plugin-budget-9503e3b878/`).
  With chunked prefill on, the default on that core for the plugin revisions that declared it, the
  budget did not follow `--max-model-len`; the release core refuses chunked prefill for this model
  ([Chunked prefill on and off on the target core](#chunked-prefill-on-and-off-on-the-target-core)).
- One unprofiled run per setting with no repeats: no latency claim rests on this round.

## Runner-mode matrix on the target core

This round meets tier 2 on stage 1 for the batch-invariant configuration below
(`VLLM_BATCH_INVARIANT=1`, `--async-scheduling`, no runner flag, transaction graphs off), at all
five chunk sizes, with chunked prefill off (Builds). It also measures REG-ENG-013, REG-ENG-014 and
REG-ENG-015 at every chunk size, and transaction graphs on against off at core's default KV-cache
sizing.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `f64c83a`; card revision `ea30d66d`; one NVIDIA
  A40 at FP32; 2026-11-27. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-27-plugin-matrix-9503e3b878/`.
- Every server: the manual's `--max-model-len`, `--max-num-seqs 64`, the default segment arms, and
  200 paced LibriSpeech test-clean utterances at 32 sessions on `/v1/realtime`, compared by utterance
  id.
- REG-ENG-013 and REG-ENG-014: at 80, 160, 320, 560 and 1120 ms, the hook configuration
  (`-cc.cudagraph_mode none -cc.mode none`) and no runner flag, each with `--no-async-scheduling`,
  and `--async-scheduling` with no runner flag and with `--enforce-eager`, each give 200 of 200
  final transcripts equal to `--enforce-eager --no-async-scheduling`.
- REG-ENG-015: under `VLLM_BATCH_INVARIANT=1` with `--async-scheduling` and no runner flag, at each
  chunk size, 8 sessions give the same 200 transcripts as 32 sessions, and 1 session the same first
  20. These servers' segment graphs retain 15,986 to 17,692 MiB, against 1,358 to 2,344 MiB
  without the variable, and their KV cache holds 210 to 439 blocks.
- Transaction graphs (`transaction_graph_populations=[63]`), with the encoder captured at every
  CHUNK count, the behaviour of `encoder_capture_sizes` `"exact"`, under the restricted startup and
  core's default KV-cache sizing, against the same flags without them (`B_hook`): 200 of 200
  transcripts equal at 80 and at 160 ms. Each serving capture took 126 cells and passed its
  post-warm-up check. The fallback counts were not logged. `B_hook` equals `--enforce-eager` at both chunk sizes.
- Word-error rate: 3.15 % at 80 ms, 2.63 % at 160 ms, 2.55 % at 320 ms, 2.70 % at 560 ms and 2.44 %
  at 1120 ms in every server without `VLLM_BATCH_INVARIANT=1`.
- Tier 2's checks pass at 32 sessions in every server: each request finished with `stop`, none
  length-capped, and `vllm:kv_cache_usage_perc` read 0 before the first pass and after every pass.
  Only the batch-invariant servers ran a one-session pass, which also read 0; their startup logs
  report the segment graphs' retained memory and capture time. This meets tier 2 for the
  batch-invariant configuration. This round ran no one-session pass in the serve command's
  configuration; [Tier 2 on the target core](#tier-2-on-the-target-core) supplies it.
- TXG-EQ-002's exhaustive and random-plan CUDA cases passed (20 tests), first run on this core.
- One unprofiled run per server, with no repeats: no latency claim rests on this round.

## Tier 2 on the target core

Achieved, tier 2 (installed-engine cycle), on stage 1 (core `9503e3b878`, plugin `f64c83a`) at 80,
160, 320, 560 and 1120 ms, in the
README's configuration (`--enforce-eager --no-async-scheduling`) and in the hook configuration
(`-cc.cudagraph_mode none -cc.mode none --no-async-scheduling`), with transaction graphs off and
chunked prefill off: plugin `f64c83a` did not declare `persistent_state_chunked_prefill`, so core
kept chunked prefill off and raised the token budget to the manual's `--max-model-len` (Builds).
The README's serve command, then `--enforce-eager --no-async-scheduling` (the command until
2026-11-29), was unchanged after it, but core on `9503e3b878` then resolved chunked prefill on for
the plugin revisions that declared it; at 320 ms
that configuration gave the same transcripts as chunked prefill off
([Chunked prefill on and off on the target core](#chunked-prefill-on-and-off-on-the-target-core)),
and tier 2 was not rerun with it.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `f64c83a`; card revision `ea30d66d`; one NVIDIA
  A40 at FP32; 2026-11-27. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-27-plugin-tier2-9503e3b878/`.
- Every server: `--max-num-seqs 64`, the manual's `--max-model-len`, the default segment arms, and
  two passes on `/v1/realtime`: 32 sessions over 200 paced LibriSpeech test-clean utterances, then
  1 session over the first 20.
- In every server and pass, each utterance finalized with a non-empty transcript and each request
  finished with `stop`, none length-capped; `vllm:kv_cache_usage_perc` read 0 before the first pass
  and after each pass.
- The startup log reports the segment graphs' retained memory and capture time. Under
  `--enforce-eager`, where the model captures them on the profiling step: 1,636 MiB at 80 ms,
  1,804 MiB at 160 ms, 2,404 MiB at 320 ms, 3,034 MiB at 560 ms and 5,882 MiB at 1120 ms. In the
  hook configuration, the serving capture: 1,358, 1,408, 1,544, 1,820 and 2,344 MiB. Capture times
  were 34 to 56 s.
- Not claimed by this record: tier 2 with asynchronous scheduling or with no runner flag (not run in
  this round; the matrix round meets tier 2 for the batch-invariant configuration, which uses
  asynchronous scheduling); 64 concurrent sessions (the runs held 32); `--max-num-seqs` values other
  than 64; GPUs other than the A40.
- Information: each server's one-session transcripts equal its 32-session transcripts of the same
  20 utterances, the hook configuration's transcripts equal the README configuration's, and the
  word-error rate at 32 sessions is the matrix round's (3.15 % at 80 ms to 2.44 % at 1120 ms).
- One unprofiled run per server, with no repeats: no latency claim rests on this round.

## Chunked prefill on and off on the target core

No tier is met by this round. It meets REG-ENG-035 and REG-ENG-034 on stage 1 (core `9503e3b878`,
plugin `4dbbc2c`) at 320 ms in the README's configuration (`--enforce-eager --no-async-scheduling`),
with transaction graphs off. The serve command with chunked prefill unset (on, because the plugin declares
`persistent_state_chunked_prefill`) and the same command with `--no-enable-chunked-prefill` gave
equal final transcripts and finish reasons for 200 streams and for two whole files.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `4dbbc2c`; card revision `ea30d66d`; one NVIDIA
  A40 at FP32; 2026-11-29. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-29-plugin-chunked-prefill-9503e3b878/`.
- Servers: `320-ES-cpu` (chunked prefill unset) and `320-ES-cpoff` (`--no-enable-chunked-prefill`),
  each at `--max-model-len 77000` and `--max-num-seqs 64`. Each served one paced pass of 32
  `/v1/realtime` sessions over the first 200 LibriSpeech test-clean utterances, then, with no
  stream running, two files sent one at a time to `/v1/audio/transcriptions`: 41 test-other
  utterances concatenated to 304.5 s, and 96 test-other utterances concatenated to 589.6 s (the
  most that fit within core's 600 s `VLLM_MAX_AUDIO_DECODE_DURATION_S`).

| Server | Chunked prefill (core's log) | Token budget | Encoder cache budget | Available KV cache memory | KV blocks |
| --- | --- | ---: | ---: | ---: | ---: |
| `320-ES-cpu` | on | 2048 | 2048 tokens | 37.86 GiB | 6,170 (36.29 GiB) |
| `320-ES-cpoff` | off | 77,000 | 77,000 tokens | 24.19 GiB | 2,742 (16.13 GiB) |

- The 200 stream transcripts are equal across the two servers; every utterance finalized `ok`, and
  core's finish counts were 200 `stop` on each server. Finish reasons were compared as these
  per-server counts, not per request. WER was 2.55 % on both, equal to the PR 6 build's 320 ms
  figure on the same utterances.
- Both files returned HTTP 200 with finish reason `stop` on both servers, with equal transcripts
  (748 and 1,474 words); each took 39.9 to 40.0 s (304.5 s file) and 77.1 to 77.3 s (589.6 s file).
- The KV cache usage gauge read 0 before and after the stream pass; no request was length-capped,
  and neither server log holds an `ERROR` line or a traceback.
- With chunked prefill off, core logged its warning that disabling chunked prefill may give
  incorrect outputs; the transcripts above are equal regardless.
- REG-ENG-034: the plugin's CUDA test that core resolves the README's serve command passed
  (3 passed).
- Not claimed by this record: tier 2 with chunked prefill on (one 32-session pass, no one-session
  pass), other chunk sizes, the hook configuration, and latency (one unprofiled pass per server).

## Tier 4 at 320 ms on the target core

Not met, tier 4 (mixed load), on stage 1 (core `9503e3b878`, plugin `f64c83a`) at 320 ms, in the
README's configuration (`--enforce-eager --no-async-scheduling`) and in the hook configuration
(`-cc.cudagraph_mode none -cc.mode none --no-async-scheduling`), with transaction graphs off and
chunked prefill off. With one whole-file request in flight beside 32 paced streams, the streams'
p95 final latency stayed within 10 % of the same server's run without the file in every block in
the README's configuration, but that server's three baselines spread by more than 10 %, so its
result is inconclusive; the hook configuration exceeded the bound in one block.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `f64c83a` (chunked prefill off, Builds); card
  revision `ea30d66d`; one NVIDIA A40 at FP32; 2026-11-29. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-28-plugin-tier4-9503e3b878/` (prepared at `312af37`, inputs frozen at
  `cf381d7`, results recorded at `e7edb30`).
- Servers: `320-ES` (`--enforce-eager --no-async-scheduling`) and `320-HS` (the hook configuration,
  `--no-async-scheduling`), each at `--max-model-len 77000` and `--max-num-seqs 64`, unprofiled.
- Procedure per server: one warm-up pass, then three blocks of a pass without the file (A) and a
  pass with it (B). Every pass is 32 paced `/v1/realtime` sessions over the first 200 LibriSpeech
  test-clean utterances. In a B pass the client keeps one request to `/v1/audio/transcriptions` in
  flight from 10 s after the first session opens. The file is 41 LibriSpeech test-other utterances
  concatenated to 304.5 s.
- Pass rule: p95(B) ≤ 1.10 × p95(A) in each block; the result is inconclusive when the three A
  passes' p95 spread (max / min) exceeds 1.10.

| Server | p95 A per block (ms) | p95 B / p95 A per block | Verdict |
| --- | --- | --- | --- |
| `320-ES` | 229.1, 221.0, 258.3 | 1.048, 1.074, 1.058 | inconclusive: A spread 1.169 |
| `320-HS` | 267.0, 269.6, 276.6 | 1.058, 1.110, 1.023 | not met in block 2 |

- In every block of both servers, the B pass's 200 final transcripts equal the A pass's.
- Every pass finished 200 of 200 sessions with finish reason `stop`, with no preemption, `error` or
  `length`. p95 TTFS was 1,337 to 1,359 ms in every pass, with and without the file.
- Each B pass held one file request, which finished after the last session ended: 69.3 to 76.7 s,
  HTTP 200, word-error rate 4.41 % against the concatenated references.
- Startup, with chunked prefill off: both servers logged a 77,000-token encoder cache (5.14 GiB),
  and available KV cache memory was 24.19 GiB (`320-ES`) and 26.54 GiB (`320-HS`).
- The one earlier tier 4 measurement, on integration build `c7cf80ac45` with eight gRPC streams,
  moved p95 final latency from 0.548 s to 3.638 s with one 293 s file in flight
  ([Historical entries](#historical-entries)).
- One round per server. The A spread shows run-to-run variation of the same size as the bound, so
  a tier 4 claim needs more repeats per server or a lower-variance baseline.

## Segment-graph memory and `--max-num-seqs` on the target core

The second round's tier 2 serving checks passed for the plain default serve command at every
chunk size, on the target core with the `eager-graphed` encoder and chunked prefill on (historical);
this section claims no other tier. The first round measures how the segment graphs' retained memory grows with
`--max-num-seqs` under `--enforce-eager`. The second round changed the cause of that growth alone,
which confirms it, and it measured the plain default (no runner flag, `--async-scheduling`) at
64 to 512 rows.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `4dbbc2c` (chunked prefill on); card revision
  `ea30d66d`; one NVIDIA A40 at FP32; 2026-11-29. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-29-plugin-graph-memory-9503e3b878/` (prepared at `39c33da`, inputs frozen at
  `60ad710`, results recorded at `39f851a`).
- Servers: the README's serve command at 320 ms (`--enforce-eager --no-async-scheduling`,
  `--max-model-len 77000`) with `--max-num-seqs` 32, 64, 128 and 256, and the hook configuration
  (`-cc.cudagraph_mode none -cc.mode none --no-async-scheduling`) at 128. A harness probe logged the
  CUDA caching allocator's state per memory pool at each capture stage. A server at 64 rows without
  the probe retained the same memory and reported the same available KV cache and block count.

| Runner | `--max-num-seqs` | Ready (s) | Segment graphs retained (MiB) | Capture (s) | Available KV cache (GiB) | KV blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--enforce-eager` | 32 | 60.4 | 1,102 | 15.4 | 39.91 | 6,559 |
| `--enforce-eager` | 64 | 73.7 | 2,404 | 37.2 | 37.86 | 6,170 |
| `--enforce-eager` | 128 | 178.1 | 17,704 | 121.0 | 21.32 | 3,156 |
| `--enforce-eager` | 256 | not ready: out of memory capturing the encoder graph at 84 rows | - | - | - | - |
| hook configuration | 128 | 171.9 | 2,924 | 114.4 | 39.74 | 5,946 |

- Transcripts: each served pass (32 paced `/v1/realtime` sessions over the first 200 LibriSpeech
  test-clean utterances) gave 200 of 200 finals equal to the 64-row server's, at 32 and 128 rows and
  in the hook configuration; WER 2.55 % each; every request finished with `stop`.
- Staging allocated 194, 389, 778 and 1,553 MiB at 32, 64, 128 and 256 rows, close to the encoder's
  shared staging bank of 6,361,720 B per row at 320 ms (194.1, 388.3, 776.6 and 1,553.2 MiB).
- The graph pool is shared across captures, and most captures add nothing to it. Under
  `--enforce-eager` at 128 rows, the captures at 86, 85, 84 and 83 rows each add 3.09 to 3.31 GiB to
  the graph pool, predominantly as new 22 MiB segments (591 of the pool's 628 segments at the end, all free); the
  capture at 95 rows adds 3.69 GiB to the default pool only. At 256 rows, the captures at 214 to 223
  rows add 2.06 to 2.40 GiB each to the graph pool. The hook configuration's graph pool holds
  0.57 GiB at 128 rows. The decoder graphs add 24 to 30 MiB to the graph pool under
  `--enforce-eager` and nothing in the hook configuration.
- Cause, confirmed by intervention in the second round below: under `--enforce-eager` the plugin stages and
  captures its segment graphs in core's first profiling step (REG-MEM-018 keeps capture out of
  `prepare_execution_memory`). Core runs that step with the caching allocator's `max_split_size_mb`
  at 21 (`vllm/v1/worker/gpu_worker.py:230`, `:458-484` and `:792` at `9503e3b878`), and the run's
  history snapshot records that setting. Under it, the allocator gives a request below 21 MiB no
  cached block of 21 MiB or more, and it rounds a new request between 20 and 21 MiB up to a 22 MiB
  segment. Once no smaller cached block fits, each such request therefore takes a new segment. At
  320 ms an attention window of (56 + 6) × 1024 FP32 values per row, 253,952 B, falls between 20 and
  21 MiB at 83 to 86 rows, the captures that add the 22 MiB segments. Core's capture hook runs after
  that scope, so the hook configuration's staging and capture do not run under the limit. Under
  `--enforce-eager`, staging at 128 rows raised the default pool's reserved memory by 41.3 GiB
  (staging allocated 0.76 GiB); the first capture released most of it.
- Capture time grew with the number of captures under `--enforce-eager`: 15.4, 37.2 and 121.0 s for
  32, 64 and 128 captures. At 128 rows a capture took 0.95 s on average under `--enforce-eager` and
  0.89 s in the hook configuration.

### Second round: split limit and plain default

- Build: as above, `pdtgct/vllm` @ `9503e3b878`, wheel `842f74fa8d` (cu132), plugin @ `4dbbc2c`, card
  revision `ea30d66d`, one NVIDIA A40 at FP32, 2026-11-29. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-29-plugin-split-default-9503e3b878/` on branch `exp/plugin-core-graphs-a40-20261125`
  (prepared `784becf`, inputs frozen `348a6a2`, results `84227ae`).
- The cause is confirmed by intervention. Two `--enforce-eager --no-async-scheduling` servers at 320 ms
  and 128 rows changed core's split limit inside the profiling step only (weight loading kept 21 MiB):

| Split limit in the profiling step | Segment graphs retained (MiB) | Available KV cache (GiB) | KV blocks |
| --- | ---: | ---: | ---: |
| 21 MiB (core's, first round) | 17,704 | 21.32 | 3,156 |
| none | 3,000 | 35.77 | 5,623 |
| 23 MiB | 18,890 | 20.17 | 2,959 |

  With the limit off, no capture adds the repeated 22 MiB graph-pool bands, and the retained memory is within 76 MiB of the
  hook configuration's 2,924 MiB. At 23 MiB, the bands at 83 to 86 rows disappear and move to 91 to 94
  rows, where each capture adds 144 segments of 24 MiB (3,456 MiB), as the rounding rule predicts
  (253,952 B per row falls between 22 and 23 MiB at those rows). The available KV cache without the limit,
  35.77 GiB, is 3.97 GiB below the hook configuration's 39.74 GiB; this gap is unexplained. Inferred, not
  tested: without the limit the default pool fragments more during the profiling step, which raises the
  peak that core sizes the KV cache from.
- The plain default at 320 ms (no runner flag, `--async-scheduling`, chunked prefill on), by
  `--max-num-seqs`:

| `--max-num-seqs` | Ready (s) | Segment graphs retained (MiB) | Capture (s) | Available KV cache (GiB) | KV blocks |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 76.0 | 1,544 | 36.9 | 40.73 | 6,441 |
| 128 | 172.2 | 2,924 | 114.1 | 39.74 | 5,946 |
| 256 | 534.7 | 5,690 | 402.2 | 37.82 | 4,911 |
| 512 | 1,938.4 | 11,170 | 1,507.6 | 33.90 | 2,837 |

  Retained memory is approximately linear in rows over these measurements, about 22 MiB per row. Capture time
  is consistent with quadratic growth: it rises 3.09, 3.52 and 3.75 times per doubling, and so is the eager
  staging before the captures: staging and
  capture took 12.6 and 23.8 s at 64 rows, 39.4 and 74.1 s at 128, 139.7 and 261.8 s at 256, and 534.8
  and 971.8 s at 512 (about 35 % staging). The 512-row server needed no `--max-num-batched-tokens`
  (default budget 2048 with chunked prefill on). The 512-row figure is one measurement, and its
  startup took 32.3 min on an extended ready timeout of 2,400 s.
- Tier 2 at every chunk size, plain default at 64 rows (passes 32:200 and 1:20):

| Chunk (ms) | Ready (s) | Segment graphs retained (MiB) | Capture (s) | Available KV cache (GiB) | WER, 32:200 (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 67.9 | 1,358 | 32.0 | 40.84 | 3.15 |
| 160 | 65.8 | 1,408 | 31.5 | 40.81 | 2.63 |
| 320 | 76.0 | 1,544 | 36.9 | 40.73 | 2.55 |
| 560 | 81.0 | 1,820 | 41.8 | 40.60 | 2.70 |
| 1120 | 96.3 | 2,344 | 54.4 | 40.36 | 2.44 |

  Every server's 32:200 finals equal the matrix round's `--enforce-eager --no-async-scheduling` server of
  the same chunk size (200 of 200), and every 1:20 equals its own 32:200 on the same 20 utterances (20 of
  20); WER matches the matrix round at every chunk size (+0.00 pp). The 320 ms servers at 128, 256 and
  512 rows equal the 64-row server (200 of 200). No request finished `abort`, `error` or `length`, and
  `vllm:kv_cache_usage_perc` read 0 before the first pass and after every pass.
- Limits: one A40, one execution of each planned pass, no latency comparison, and chunk sizes other than 320 ms only at
  64 rows. A JSONDecodeError traceback in several server logs comes from vLLM's usage-report thread
  (`usage_lib.py`, `cpuinfo`), not from the model.

## Encoder capture sizes on the target core

With `encoder_capture_sizes` absent (`"vllm"`), the README's serve command gave the same final
transcripts as the encoder captured at every count at all five chunk sizes with 64 rows, and at
320 ms with 128, 256 and 512 rows. Across those comparisons the every-count server took 1.75 to
10.57 times as long to become ready. A second round ran both servers of the seven remaining
pairs on one pod with this build and met REG-ENG-036
([One-build comparison](#one-build-comparison)). This section claims no tier.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `3998510`; card revision `ea30d66d`; one NVIDIA A40
  at FP32; 2026-11-30. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-30-plugin-capture-sizes-txg-9503e3b878/` on branch
  `exp/plugin-core-graphs-a40-20261125` (prepared and inputs frozen `0988eac`, results `388cc72`).
- Servers: the README's serve command (no runner flag, `--async-scheduling`, chunked prefill on).
  Unless stated otherwise, each streaming pass is 32 paced `/v1/realtime` sessions over the first
  200 LibriSpeech test-clean utterances. The `"exact"` side of each comparison is the
  [second round](#second-round-split-limit-and-plain-default)'s server of the same chunk size and
  row count (plugin `4dbbc2c`, one encoder graph per count, the behaviour of `"exact"`), except
  `320-X-n64`, which sets `"exact"` on this build.

| `--max-num-seqs` | Capture sizes | Ready (s) | Segment capture (s) | Segment graphs retained (MiB) | Available KV cache (GiB) | KV blocks | Every count: ready (s), retained (MiB), KV blocks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 64 | 11 | 35.5 | 6.2 | 962 | 40.70 | 6,533 | 76.0, 1,544, 6,441; this build 73.0, 1,544, 6,441 |
| 128 | 19 | 45.6 | 15.9 | 1,756 | 39.75 | 6,141 | 172.2, 2,924, 5,946 |
| 256 | 35 | 92.2 | 51.9 | 3,346 | 37.81 | 5,297 | 534.7, 5,690, 4,911 |
| 512 | 51 | 183.4 | 119.6 | 6,232 | 33.91 | 3,659 | 1,938.4, 11,170, 2,837 |

  At 320 ms. Retained memory grows about 12 MiB per added row, against about 22 MiB with every count.

| Chunk (ms), 64 rows | Ready (s) | Segment capture (s) | Segment graphs retained (MiB) | Available KV cache (GiB) | Every count: ready (s), retained (MiB) |
| ---: | ---: | ---: | ---: | ---: | --- |
| 80 | 33.4 | 4.9 | 738 | 40.82 | 67.9, 1,358 |
| 160 | 37.6 | 5.5 | 810 | 40.80 | 65.8, 1,408 |
| 320 | 35.5 | 6.2 | 962 | 40.70 | 76.0, 1,544 |
| 560 | 38.5 | 7.7 | 1,248 | 40.61 | 81.0, 1,820 |
| 1120 | 40.5 | 9.8 | 1,780 | 40.36 | 96.3, 2,344 |

- Transcripts: every default-size server's finals equal its `"exact"` counterpart's, 200 of 200, at
  each chunk size and at 128, 256 and 512 rows; `320-X-n64` equals the second round's 64-row server,
  200 of 200. WER is unchanged at every chunk size. No request finished `abort`, `error` or `length`,
  and `vllm:kv_cache_usage_perc` read 0 before the first pass and after every pass.
- Memory after ready at 512 rows, 31,315 MiB, is below the startup peak, 44,631 MiB. The peak is
  transient: the sampled peak falls roughly 47 s into startup (estimated from the 200 ms sampling
  interval), during the persistent-state profile execution at 1 to 512 rows, and device memory in use falls to about 3 GiB before core reports 33.91 GiB available.
  After the captures, the extensible KV cache keeps the warmup peak (7.91 GiB) free for transient
  activations, plus a margin of max(1 GiB, 0.75 × peak) = 5.93 GiB
  (`vllm/v1/worker/extensible_kv_cache.py:64-65` and `:620-625` at `9503e3b878`), and fills the
  rest of the 35.36 GiB free: 21.52 GiB, 3,659 blocks. The same rule gives the block counts at 64,
  128 and 256 rows, where the warmup peak is 1.15, 2.10 and 4.04 GiB. Which allocation sets the
  warmup peak is not measured.
- REG-ENG-035's workload repeated for the README's command as written (REG-ENG-035 itself names
  `--enforce-eager --no-async-scheduling`): chunked prefill unset (token budget 2048) and
  `--no-enable-chunked-prefill` (77000) gave equal transcripts for the 200 streams and for the
  300 s and 600 s files, each request finishing `stop`; chunked prefill on left 40.70 GiB of
  available KV cache against 26.55 GiB.
- Batch invariance under `VLLM_BATCH_INVARIANT=1` at 80 and 320 ms (REG-ENG-015 at two of five
  chunk sizes): 8 sessions give the same 200 transcripts as 32, and 1 session the same first 20; each
  pass equals the [runner-mode matrix](#runner-mode-matrix-on-the-target-core)'s batch-invariant
  server of the same chunk size. At 80 and 320 ms the segment graphs retain 1,174 and 1,496 MiB,
  436 and 534 MiB more than without the variable, against 15,986 and 16,314 MiB on 2026-11-27; the
  KV cache holds 6,513 and 6,427 blocks, against 210 and 439. Besides the shared encoder bank under
  the variable (REG-MEM-030) and the default capture sizes, resolved chunked prefill changed from off
  to on between the rounds; this round does not isolate their contributions.
- Limits: one A40, one execution of each pass, no latency comparison. In this first round, with
  transaction graphs off, this build ran `"exact"` only at 320 ms and 64 rows, and the other
  `"exact"` servers ran plugin `4dbbc2c` on the same core; the second round below closes that gap.

### One-build comparison

REG-ENG-036 is met: on one A40 and one build, every `"exact"` server gave the same final
transcripts as the default-size server of the same chunk size and row count, 200 of 200, at 80,
160, 560 and 1120 ms with 64 rows and at 320 ms with 128, 256 and 512 rows. The 320 ms pair at
64 rows is in the first round above, on one pod with this build. For that first-round pair,
default / exact: startup 35.5 / 73.0 s; segment capture 6.2 / 36.0 s; retained segment graphs
962 / 1,544 MiB; available KV cache 40.70 / 40.73 GiB.

- Build: as above (plugin `3998510`, core `9503e3b878`), one NVIDIA A40 at FP32, 2026-11-30.
  Evidence: `pdtgct/nemotron-omni-port` `experiments/2026-11-30-plugin-exact-one-build-9503e3b878/`
  (prepared and inputs frozen `6552105`, results `cfe968a`).
- Servers: the README's serve command, one pass of 32 paced `/v1/realtime` sessions over the first
  200 LibriSpeech test-clean utterances, both servers of each pair on one pod.

| Chunk (ms), rows | Ready (s), default / exact | Segment capture (s) | Segment graphs retained (MiB) | Available KV cache (GiB) | KV blocks |
| --- | --- | --- | --- | --- | --- |
| 80, 64 | 52.7 / 66.9 | 5.4 / 31.3 | 738 / 1,358 | 40.82 / 40.84 | 6,590 / 6,491 |
| 160, 64 | 32.4 / 68.9 | 5.3 / 32.0 | 810 / 1,408 | 40.80 / 40.81 | 6,574 / 6,477 |
| 560, 64 | 36.5 / 79.1 | 7.4 / 42.0 | 1,248 / 1,820 | 40.61 / 40.60 | 6,469 / 6,374 |
| 1120, 64 | 37.5 / 95.2 | 10.1 / 54.0 | 1,780 / 2,344 | 40.36 / 40.36 | 6,320 / 6,225 |
| 320, 128 | 50.7 / 172.2 | 17.1 / 116.0 | 1,756 / 2,924 | 39.75 / 39.74 | 6,141 / 5,946 |
| 320, 256 | 93.2 / 546.8 | 52.5 / 407.5 | 3,346 / 5,690 | 37.81 / 37.82 | 5,297 / 4,911 |
| 320, 512 | 189.4 / 1,998.7 | 122.4 / 1,536.4 | 6,232 / 11,170 | 33.91 / 33.90 | 3,659 / 2,837 |

- Every server passed tier 2's serving checks: 200 of 200 finalized `ok`,
  `vllm:kv_cache_usage_perc` 0 before and after the pass, every request finishing `stop`. WER equals
  the matrix round's at every chunk size.
- Each default-size server equals the first round's server of the same chunk size and rows, and
  each `"exact"` server equals the [second round](#second-round-split-limit-and-plain-default)'s
  server of the same chunk size and rows (200 of 200 each).
- The 80 ms default-size server, the round's first, became ready in 52.7 s against 33.4 s in the
  first round; the round does not attribute the difference.

## Padded encoder in transaction-graph cells

With the encoder at the default capture sizes, transaction graphs at 80 and 160 ms gave the same
final transcripts as `B_hook` and fell back on no step. This section claims no tier; tier 5 is
not rerun.

- Build and evidence: as in [Encoder capture sizes on the target core](#encoder-capture-sizes-on-the-target-core).
- GPU tests on the pod: the encoder-padding, startup and geometry tests (3, 6 and 20 passed); the
  transaction-graph tests at the default sizes (54 passed), at `N` = 25 (3 passed) and at
  `"exact"` (3 passed); TXG-EQ-002's CUDA pass at the default sizes, 25 passed. These cover
  TXG-CELL-007: each chunk cell at count `K` runs the encoder entry of size `S(K)`, the entry the
  option-off transaction replays.
- Served (TXG-QUAL-028's command, transaction graphs on against `B_hook`, `N` = 63, 64 rows, 32
  sessions over the first 200 utterances); the counters were read through core's
  `/collective_rpc` before shutdown:

| | 80 ms | 160 ms |
| --- | --- | --- |
| Finals equal to `B_hook`'s | 200 of 200 | 200 of 200 |
| Captured cells; fallbacks | 126; none | 126; none |
| Chunk replays / echo replays / steps | 2,058 / 1,949 / 2,213 | 2,267 / 2,518 / 2,892 |
| Largest chunk count replayed | 31 | 32 |
| Ready, on (`B_hook`) | 60.8 s (32.6 s) | 64.8 s (34.5 s) |
| Transaction-graph capture; memory | 31.3 s; 2,454 MiB | 34.7 s; 2,714 MiB |
| KV blocks, on (`B_hook`) | 6,182 (6,590) | 6,124 (6,574) |

- With `encoder_capture_sizes` `"exact"` at 80 ms the option captured the same 126 cells, fell back
  on no step and was ready in 89.2 s (transaction-graph capture 54.8 s, 2,410 MiB).
- On 2026-11-27 ([Runner-mode matrix on the target core](#runner-mode-matrix-on-the-target-core),
  plugin `f64c83a`, every count captured), the same commands were ready in 92.2 s (80 ms) and
  96.3 s (160 ms), the transaction-graph capture at 160 ms took 60.9 s, and the KV cache held 2,233
  and 2,372 blocks; those servers kept 11.04 and 10.54 GiB free for transient activations, against
  1.04 and 1.06 GiB here (figures from that round's server logs). This round does not attribute the differences.

## The transaction-graph option under the plain serve command

No tier is met by this round; tier 5 for transaction graphs remains unmet
([Transaction graphs, tier 5](#transaction-graphs-tier-5), [Owed](#owed)). Under the plain serve
command, which sets no runner flag and no scheduling flag, core resolved asynchronous scheduling
and reduced its default runner mode to NONE (TXG-CFG-018). With transaction graphs on, the served
transcripts equalled `B_hook`'s at 80 and 160 ms, no step fell back, and the call-order check
(REG-MS-007) never fired.

- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `695a7ce`; one NVIDIA A40 at FP32; 2026-12-01.
  Evidence: `pdtgct/nemotron-omni-port` `experiments/2026-12-01-plugin-txg-plain-695a7ce/` on
  branch `exp/plugin-core-graphs-a40-20261125` (results `574e8bf`).
- Servers: the manual's transaction-graph serve command without `--num-gpu-blocks-override`, so
  under core's default KV-cache sizing (the extensible KV cache), with `--max-num-seqs 64`,
  `transaction_graph_populations` `[63]`, the default segment arms at the default encoder capture
  sizes and `--max-model-len` 82,513 at 80 ms and 78,773 at 160 ms. `B_hook` is the same command
  without the option. Both servers of each pair carried the same read-only worker extension, which
  read the served counters and the capture record, so the option was the only difference. Each pair
  served three paced `/v1/realtime` passes over the first 200 LibriSpeech test-clean utterances, at
  32, 32 and 64 sessions. A profiled pair at 80 ms (`--no-enable-extensible-kv-cache`) served one
  pass at 32 sessions.
- Transcripts: the option-on server equalled `B_hook` in all 7 comparisons, 200 of 200 each: each
  of the three passes at 80 and at 160 ms, and the profiled pair. The word-error rate was 3.15 % at
  80 ms and 2.63 % at 160 ms on both arms, equal to the
  [runner-mode matrix](#runner-mode-matrix-on-the-target-core)'s. Every request finished `stop`, no
  request was preempted, and `vllm:kv_cache_usage_perc` read 0 at every idle reading. This is a
  served stream comparison, not TXG-QUAL-008: that spec's `Q` and `M` workloads and its two
  preregistered `B_hook` startups did not run.
- Counters: each option-on server captured 126 cells and logged no fallback of any reason,
  `signature` and `multi-token` included. Chunk replays, cumulative over the three passes: 7,060 at
  80 ms and 6,032 at 160 ms; the largest chunk count replayed: 51 and 56. The profiled option-on
  server, one pass: 2,683 chunk replays, largest chunk count 31.
- Scheduling and process constants: the capture record of every option-on server reads
  `async_scheduling` resolved `True`. The process constants read after the last pass equal those
  recorded at the capture, so TXG-CAP-016's check found no change. The serve logs hold no REG-MS-007
  call-order error, no changed process constant, no failed post-warmup verification, no latch, no
  `EngineDeadError` and no traceback.
- GPU tests on the pod passed with no skip, in three tiers:
  - `tests/transaction_graph/test_qualification_engine.py` without the tests of TXG-QUAL-028 and
    TXG-QUAL-029 (8 deselected, by plan): 41 passed. They cover TXG-QUAL-023's refusals; configuration
    acceptance (core's `create_engine_config`, no engine started) under every scheduling setting and
    every runner mode the hook configuration accepts, with PIECEWISE under breakable graphs refused
    (TXG-CFG-018); engine startup under every KV-cache sizing;
    TXG-QUAL-021 and TXG-QUAL-022; the qualification adapter's checks of TXG-QUAL-007 (fallback
    steps) and TXG-QUAL-024 (the latch, and recovery in a fresh harness environment within the same pytest process;
    recovery of a served engine in a fresh process stays owed); and one `U_api` leg per
    arm (TXG-QUAL-016's per-leg checks).
  - `tests/registration/test_startup_gpu.py`, `tests/session/test_geometry_check_gpu.py` and
    `tests/transaction_graph/test_observability_gpu.py`, run as one tier: 37 passed. They cover
    REG-ENG-032's and REG-STATE-019's arms, the geometry check and the multiprocess counter reader
    (TXG-OBS-008). Their transaction-graph arms use the plain startup; the registration tests'
    option-off hook and profiled arms keep the explicit NONE modes and synchronous scheduling, and the
    geometry check's option-off arm runs eagerly with synchronous scheduling.
  - TXG-QUAL-028's test in `tests/transaction_graph/test_qualification_engine.py`: 6 passed.
    Block-0 capture under the extensible KV cache, a profiled budget (a profiling KV cache of 8
    blocks at `max_num_seqs` 8) and a fixed block count, at 80 and 160 ms, each equal to `B_hook`.

Startup and memory, one server per arm:

| Server | Ready (s) | Available KV (GiB) | KV blocks | Transaction-graph capture (s) | Transaction-graph MiB (total / transient) |
| --- | ---: | ---: | ---: | ---: | --- |
| 80-TON | 66.9 | 40.82 | 6,182 | 34.8 | 2,454 / 2,104 |
| 80-TOFF | 35.5 | 40.82 | 6,590 | - | - |
| 160-TON | 66.9 | 40.80 | 6,124 | 36.2 | 2,714 / 2,144 |
| 160-TOFF | 38.5 | 40.80 | 6,574 | - | - |
| 80-TON-P | 112.6 | 34.08 | - | 40.2 (profiling) + 34.0 | 2,454 then 426 / 2,104 |
| 80-TOFF-P | 44.6 | 36.48 | - | - | - |

- Under the extensible KV cache no profiling capture runs. Under the profiled budget the profiling
  capture ran over 64 pages, core's `min(max_num_seqs, max_cudagraph_capture_size)` (TXG-LIFE-004).
- Under the extensible KV cache the option adds 31.4 s (80 ms) and 28.4 s (160 ms) of startup and
  costs 408 and 450 KV blocks (6 to 7 %) at 64 rows; under the profiled budget it adds 68.0 s. The
  KV block counts equal those of the restricted startup on 2026-11-30
  ([Padded encoder in transaction-graph cells](#padded-encoder-in-transaction-graph-cells)).
- Latency, exploratory: one server per arm gives no same-configuration spread, so no difference
  here counts as an effect. Final latency p50 (nearest rank) at 32 sessions, second pass: at 80 ms,
  2,017 ms on against 5,050 ms off; at 160 ms, 111 ms on against 1,164 ms off. At 64 sessions:
  5,458 against 8,337 ms at 80 ms, and 1,220 against 2,889 ms at 160 ms. TTFS p50 was 43 to 220 ms
  lower with the option on.
- Not covered by this round: TXG-QUAL-024's served half (a fault after a cell launch in a served
  split step under asynchronous scheduling with a second step queued, and `EngineDeadError` at the
  client); the `U_api` gain (TXG-QUAL-016's five brackets and TXG-QUAL-017); TXG-QUAL-029's
  exactness runs; TXG-QUAL-008 in full; TXG-QUAL-019's and TXG-QUAL-020's figures; the manual's
  fixed block count (`--num-gpu-blocks-override 65`); and 320 ms, which the option refuses (the
  [user manual's Limits](manual.md#limits)).

Scheduling and final latency, outside the round's question: asynchronous scheduling coincided with
much higher final latency at 80 and 160 ms. That final latencies of seconds mean the server falls
behind the paced audio is an inference. The 2026-11-30 round
([Encoder capture sizes on the target core](#encoder-capture-sizes-on-the-target-core), plugin
`3998510`, one pod, 32 sessions, first pass, one server each) ran the same model, `--max-num-seqs`,
`--max-model-len` and lookahead under synchronous and asynchronous scheduling. Its option-off
pairs differ in scheduling, in the explicit NONE runner and compilation modes of the synchronous
servers (the asynchronous servers set no runner flag; with no runner flag the logs show the runner
mode resolving to NONE and a construction-time compilation mode of `VLLM_COMPILE`, and do not log
the final compilation mode separately) and in a read-only worker
extension. The option-on asynchronous rows come from this round: another pod, plugin `695a7ce` and
another reader. Medians average observations 100 and 101; p90 is nearest rank, observation 180 of
200.

| Chunk | Option | Synchronous, final median / p90 (ms) | Asynchronous, final median / p90 (ms) |
| --- | --- | --- | --- |
| 80 ms | off | 282.25 / 719.4 (`80-TOFF-V`, 11-30) | 4,673.90 / 10,586.8 (`80-V`, 11-30) |
| 80 ms | on | 82.55 / 128.6 (`80-TON-V`, 11-30) | 2,250.85 / 5,398.3 (`80-TON` p1, this round) |
| 160 ms | off | 104.85 / 213.1 (`160-TOFF-V`, 11-30) | 891.45 / 2,208.7 (`160-V`, 11-30) |
| 160 ms | on | 86.35 / 163.1 (`160-TON-V`, 11-30) | 124.75 / 278.6 (`160-TON` p1, this round) |

- In the same-pod option-off pairs, the asynchronous final median is 16.6 times the synchronous at
  80 ms (4,391.65 ms more) and 8.5 times at 160 ms (786.60 ms more). For scale, the largest
  same-configuration final p50 spread the harness records is 366.2 ms (320 ms, 64 sessions,
  `experiments/2026-12-01-plugin-compiled-default-a084e54/`; its p90 spread was 1,111.2 ms), at
  another chunk size and session count, so it bounds nothing here.
- The cause is not measured. That scheduling causes the difference is an inference; the
  [`registration` design's Future roadmap item 9](intent/registration/registration-design.md#future-roadmap)
  states the candidate mechanism as a hypothesis and the round that would test it.

## Transaction graphs, tier 5

- Not met (state-pool build `9c40a6ffd6`; transaction level, body check and the revised TXG-QUAL-008 at
  plugin `adfb24b`, forced fallbacks and step rule at plugin `a19621e`, the first served runs,
  inventory and `U_api` at plugin `8166d85`), tier 5 for transaction graphs at 80 ms and at 160 ms:
  the step rule and `U_api` fail at both lookaheads, and the body check fails at population 1.

The tier 5 run used one NVIDIA A40 at FP32, the state-pool build `hook-build-20261114b`
(`pdtgct/vllm` @ `9c40a6ffd66ce4019ebcc6a0efac126bdbb4f6ee`), card revision `ea30d66d`, `N = 63`
and `--max-num-seqs 64`, at 80 ms and at 160 ms. Three plugin revisions ran its parts:

- `adfb24b`, whose production code equals release `v0.1.0b2`'s: the transaction-level checks, the capture
  figures, the body check and the revised served comparison of TXG-QUAL-008.
- `8166d85`: the first served runs, the inventory and `U_api`. This revision predates the change in
  `adfb24b` to how fresh rows take their zero initial state.
- `a19621e`, with `8166d85`'s production code: the forced fallbacks and the step rule.

Tier 5 is not met at either lookahead.

- Passed: the inventory (TXG-QUAL-025); every transaction-level step compared bit for bit at both
  lookaheads (TXG-QUAL-003); `Q` and `M` at 80 ms and at 160 ms (TXG-QUAL-002 to -006); forced
  fallbacks (TXG-QUAL-007); the revised served comparison (TXG-QUAL-008) at both lookaheads; the
  capture figures (TXG-QUAL-019).
- Failed: the step rule (TXG-QUAL-010 to -014), both groups at both lookaheads; `U_api`
  (TXG-QUAL-016, -017) at both lookaheads; the retired option-off step-time check (historical; Body check below)
  at population 1, one block per lookahead. The first served `M` run at 80 ms (plugin `8166d85`)
  failed its original file criterion, equality with one `B_hook` run (123 of 124 files);
  TXG-QUAL-008 as revised replaced that criterion (see the note after the served-run table).
- Not run: tier 4 with the option on, on any build.

`N` = 63 and `--max-num-seqs 64` are the values the tier 5 run verified to fit at 80 ms and at
160 ms: the `N = 63` engines captured 126 cells per capture, the persistent state pool reserved its fixed
`max_num_seqs + 1` = 65 state pages (not a current result), and
the engines served the tier 5 `Q` and `M` workloads with no fallback. The inventory runs, at `N` =
64, served 512 streams at concurrency 64 in steps of up to 64 rows.

#### Step rule

`Δ` = min(median OFF1, median OFF2) − median ON, in ms, per block of 21 counted steps per leg; a
composition is material when `Δ ≥ max(5 ms, |median OFF1 − median OFF2|)` in both blocks
(TXG-QUAL-013). A group passes only when every one of its compositions is material.

| Group | P | (K, E) | 80 ms Δ, block 1 / 2 | Material | 160 ms Δ, block 1 / 2 | Material |
|---|---|---|---|---|---|---|
| one kind | 1 | (1, 0) | 6.85 / 6.72 | yes | 6.82 / 6.83 | yes |
| one kind | 31 | (31, 0) | 5.66 / 6.11 | yes | 6.00 / 5.89 | yes |
| one kind | 63 | (63, 0) | 4.38 / 4.30 | no | 4.28 / 4.26 | no |
| split | 31 | (27, 4) | 5.47 / 5.32 | yes | 5.04 / 4.92 | no |
| split | 31 | (16, 15) | 4.78 / 4.72 | no | 4.64 / 5.03 | no |
| split | 63 | (55, 8) | 3.75 / 6.42 | no | 4.10 / 3.58 | no |
| split | 63 | (32, 31) | 5.07 / 5.00 | yes | 5.25 / 5.01 | yes |

Echo-only steps, reported and not gated, gained 4.42 to 4.89 ms. U(1), the (1, 0) composition's
block 1 median (TXG-CAL-001): 15.06 ms on and 21.97 ms off at 80 ms, 17.46 ms on and 24.29 ms off at
160 ms.

#### Body check

Body check (the retired option-off step-time check, whose spec was deleted; this record is
historical): the option-off step time of
this release (`adfb24b`) against plugin `4cc1381`, both under `--enforce-eager` with transaction
graphs off, in two blocks of legs OLD1, NEW, OLD2 per population. Medians of 21 counted steps (ms);
a block passes when NEW − min(OLD1, OLD2) ≤ max(1 ms, |OLD1 − OLD2|). These are engine step times,
not served latencies.

| ms | P | Block 1: OLD1 / NEW / OLD2 | Block 2: OLD1 / NEW / OLD2 | NEW − mean(OLD), block 1 / 2 |
|---|---|---|---|---|
| 80 | 1 | 29.59 / 26.20 / 30.41 | 25.80 / 26.85 / 25.08 (**fail**) | −3.80 / +1.41 |
| 80 | 31 | 48.18 / 47.95 / 48.98 | 48.35 / 48.55 / 47.74 | −0.62 / +0.51 |
| 80 | 63 | 73.37 / 72.79 / 72.43 | 72.78 / 73.28 / 73.19 | −0.12 / +0.29 |
| 160 | 1 | 26.17 / 28.68 / 27.79 (**fail**) | 26.23 / 25.85 / 27.30 | +1.69 / −0.92 |
| 160 | 31 | 50.82 / 50.69 / 51.15 | 51.14 / 51.67 / 51.54 | −0.29 / +0.33 |
| 160 | 63 | 78.72 / 78.66 / 79.12 | 78.50 / 78.34 / 78.76 | −0.25 / −0.29 |

The check is not met: at population 1 one block per lookahead fails (80 ms: NEW − min(OLD) 1.77 ms
against a bound of 1.00 ms; 160 ms: 2.50 ms against 1.62 ms), while in the other block of the same
lookahead NEW is faster than both OLD legs. At populations 31 and 63 every block passes. In an
ungated bridge block (option off, `--enforce-eager` legs around one leg in the hook
configuration), the hook configuration was within the eager legs' drift at 160 ms and 0.7 ms (P 1)
and 0.9 ms (P 63) above it at 80 ms.

#### `U_api`

`U_api` (TXG-QUAL-016, -017; plugin `8166d85`), five brackets of OFF1, ON, OFF2 per lookahead at
`N = 63`: not met at either lookahead. The per-bracket rule failed in three brackets at 80 ms and in
two at 160 ms; over the brackets, the counted median was 28.49 ms on and 37.45 ms off at 80 ms, and
30.59 ms on and 38.68 ms off at 160 ms.

#### Exactness and served runs

| Exactness and served runs | 80 ms | 160 ms |
|---|---|---|
| Transaction-level `Q` (concurrency 1, 32 and 63, 2,000 steps each) and `M`, plugin `adfb24b`: steps covered and equal to the option-off transaction in outputs, status, progress, queue counts and every page | 8,151 of 8,151 (`M` 2,151); 0 fallbacks | 8,158 of 8,158 (`M` 2,158); 0 fallbacks |
| `B_hook` replay of that run's schedule: requests with equal label tokens | 2,036 of 2,036 | 1,700 of 1,700 |
| Forced fallbacks (`K` > `N`, `E` > `N`, two signature mismatches; plugin `a19621e`): each counted once, outputs equal to the option-off transaction's | pass | pass |
| Served `Q` (plugin `8166d85`), 512 streams at concurrency 63: transcripts equal to `B_hook`'s | 512 of 512; 2,251 steps, all replayed | 512 of 512; 1,978 steps, all replayed |
| Served `M` (plugin `8166d85`), 48 stream slots and 15 file slots, 512 streams and 124 files: transcripts equal to `B_hook`'s | streams 512 of 512, files 123 of 124; 2,221 steps, all replayed | streams 512 of 512, files 124 of 124; 2,494 steps, all replayed |

The 80 ms file `1284-1180-0011` differs from the `B_hook` run by one comma ("I am, my dear, and all
strangers …" against "I am, my dear and all strangers …"). A second, nonqualifying `B_hook` run
differed from the first on that file and equalled the option-on run on all 124 files. This points
to `B_hook`'s own run-to-run variation under wall-clock pacing. Revised TXG-QUAL-008 comparison (two
`B_hook` runs, and each file alone; plugin `adfb24b`): pass at both lookaheads. Every request
completed, the option-on engine replayed every step with no fallback, and every file sent alone to an
idle server equalled both `B_hook` runs (124 of 124). Under load the option-on transcripts equalled
both `B_hook` runs on every stream and file at 160 ms and on all but `1284-1180-0011` at 80 ms, where
the option-on run kept the comma and both `B_hook` runs dropped it; alone, all three dropped it.

#### Graph memory and capture time

The table gives graph memory on the A40 at `N = 63`, per capture, in MiB unless stated. The call
total covers the whole capture call: segment graphs, cells and, in the profiling capture, a 64 MiB
margin. The captures ran at plugin `adfb24b` on the state-pool build `9c40a6ffd6`. Available KV memory
and ready time come from the served runs at plugin `8166d85`, whose profiling transaction totals
were 2,462 MiB (80 ms) and 2,702 MiB (160 ms).

| | 80 ms | 160 ms |
|---|---|---|
| Profiling capture: call / transaction total (chunk / echo) | 3,832 / 2,410 (2,144 / 266) | 4,148 / 2,676 (2,410 / 266) |
| Serving capture: call / transaction total (chunk / echo) | 986 / 422 (422 / 0) | 1,042 / 428 (428 / 0) |
| Transient peak, each capture | 2,104 | 2,154 |
| Capture time, each capture | 69.5 s and 70.6 s | 73.1 s and 74.0 s |
| Available KV memory, option on (`B_hook`) | 33.63 GiB (36.03 GiB) | 33.31 GiB (35.95 GiB) |
| `vllm serve` ready after launch (`B_hook`) | 220.8 s (100.6 s) | 179.4 s (110.4 s) |

#### The `(K, E)` histogram and the choice of `N`

The `(K, E)` histogram from which `N` was chosen comes from the served `Q` run on an `N` = 64 engine
(512 streams at concurrency 64). The three 160 ms steps outside `N` = 63 are (64, 0); an `N` = 63
engine runs them without transaction graphs (`chunk-uncovered`).

| | 80 ms | 160 ms |
|---|---|---|
| Served steps (split / one-kind CHUNK / echo only) | 2,654 (2,262 / 270 / 122) | 1,927 (1,554 / 182 / 191) |
| Largest `K` / `E` | 60 / 33 | 64 / 40 |
| Fraction covered at `N` = 32 / 40 / 48 / 63 | 0.8873 / 0.9717 / 0.9962 / 1.0000 | 0.9725 / 0.9974 / 0.9979 / 0.9984 |

Tier 5 chooses `N` as the smallest count of at least 63 that fits and for which steps with `K ≤ N`
and `E ≤ N` make up at least 99 % of served steps. At `N` = 63 they make up 100 % at 80 ms and
99.84 % at 160 ms. The same rule below 63 carries no tier 5 claim. It gives a deployment `N` of 44 at 80 ms
(99.10 %; serving capture 832 MiB call total, 268 MiB transaction total) and of 36 at 160 ms
(99.07 %; 794 and 180 MiB).

## Tiers 1 to 4 on plugin `61ffe98`

Recorded 2026-12-06 on stage 1 (core `9503e3b878`, plugin `61ffe98`). The GPU tiers ran with chunked
prefill on (core resolves it on for this model; the servers set no chunked-prefill flag) and
transaction graphs off.

- **Achieved, tier 1 (CPU conformance), on macOS without a GPU**, with core `9503e3b878` from its
  source tree on `PYTHONPATH`: the full suite reported 3,349 passed, 265 skipped, 2 xfailed and none
  failed. The frontend's seam conformance suite and its pin checks, rerun with
  `NEMOTRON_CONFORMANCE_ACCEPTANCE=1` (the only flag that changes them), reported 62 passed: both
  installed distributions record a VCS install at the pinned frontend commit `125ac19`. Plugin
  `61ffe98` changes only a test from `b5dfe7e`: it gives the chunked-prefill construction test a CPU
  device when core resolves no platform. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-12-06-plugin-tiers-61ffe98/cpu-tier1/` (the suite's summary line, and the
  acceptance-lane run's invocation, per-test results and the installed `direct_url.json` records).
- **Partly achieved, tier 3 (equivalence): the core-route file and stream equivalence leg, at 320 ms
  and at 80 ms**, under the
  README's serve command (no runner flag, no scheduling flag, so core resolves asynchronous
  scheduling on). For each of eight public AMI clips of 20.16 to 427.84 s, the whole-file
  transcript from core's transcription route equals the final transcript of a `/v1/realtime`
  session streaming the same audio on the same server, by exact string equality. Every file
  request returned HTTP 200 with finish reason `stop`, and every session finished. Not met by
  this record: the comparison with the offline plugin at a matched lookahead, and the `Recognize`
  leg (stage 2). Chunk sizes 160, 560 and 1120 ms ran in a later round
  ([Tier 3 at 160, 560 and 1120 ms](#tier-3-at-160-560-and-1120-ms-on-plugin-7f77fab)).
- **Achieved, tier 2 (installed-engine cycle), at 320 ms, for `--enforce-eager
  --no-async-scheduling` with chunked prefill on**: the procedure of
  [Tier 2 on the target core](#tier-2-on-the-target-core) (32 sessions over 200 paced utterances,
  then one session over the first 20). Every utterance finalized with a non-empty transcript,
  no request finished with `length`, and `vllm:kv_cache_usage_perc` read 0 before the first pass
  and after each pass. Both passes' transcripts equal the README command's server on the same
  utterances. The README command's servers at 320 ms (12 passes) and 80 ms (one pass) met the same
  serving checks.
- **Not met, tier 4 (mixed load), at 320 ms under the README's serve command: inconclusive.** The
  procedure of [Tier 4 at 320 ms on the target core](#tier-4-at-320-ms-on-the-target-core) with
  five blocks instead of three. The five passes without the file gave p95 final latency of 366.7
  to 457.9 ms, a spread (max / min) of 1.249, above the rule's 1.10; p95 with the file over p95
  without it was 0.991, 1.133, 1.156, 0.941 and 1.002 per block. In every block the pass with the
  file gave the same 200 transcripts as the pass without it, no request was preempted, and the
  file request finished after the streams ended (86.7 to 89.3 s, HTTP 200, word-error rate
  4.41 %). Information, computed after the round and not the round's rule: pooled over the five
  blocks (1,000 sessions each way), p95 with the file over p95 without it is 1.017, and a
  bootstrap over the five blocks gives a 95 % interval of 0.963 to 1.107.
- **Served latency with repeats, 320 ms, README's serve command, 32 paced sessions:** across the
  five passes without the file, final latency p50 244.0 to 299.6 ms and p95 366.7 to 457.9 ms;
  TTFS p50 769.8 to 787.0 ms and p95 1,368.8 to 1,394.7 ms. One server on one pod.
- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `61ffe98`; one NVIDIA A40 at FP32; 2026-12-06.
  Evidence: `pdtgct/nemotron-omni-port` `experiments/2026-12-06-plugin-tiers-61ffe98/` (prepared
  at `4577b01`, inputs frozen at `b095c52`, results recorded at `a400180`).
- Servers: `--max-num-seqs 64` and the manual's `--max-model-len` (77,000 at 320 ms, 82,513 at
  80 ms), unprofiled. The clips are the AMI excerpts of the harness's committed recipe, cut and
  concatenated as the README of the evidence directory lists, each checked against a pinned
  SHA-256.

## Tier 3 at 160, 560 and 1120 ms on plugin `7f77fab`

- **Partly achieved, tier 3 (equivalence): the core-route file and stream equivalence leg, at 160,
  560 and 1120 ms**, under the README's serve command, by the procedure and rule of
  [Tiers 1 to 4 on plugin `61ffe98`](#tiers-1-to-4-on-plugin-61ffe98) on the same eight AMI clips
  (20.16 to 427.84 s). On each of the three servers, every clip's whole-file transcript equals the
  final transcript of a `/v1/realtime` session streaming the same audio, by exact string equality;
  every file request returned HTTP 200 with finish reason `stop`, every session finished, and
  `vllm:kv_cache_usage_perc` read 0 before and after the pass. With the 2026-12-06 record, the leg
  is met at all five chunk sizes. Not met by this record: the comparison with the offline plugin
  at a matched lookahead, and the `Recognize` leg (stage 2).
- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `7f77fab`, whose code equals `61ffe98` (it changes
  only this file); one NVIDIA A40 at FP32; 2026-12-07 UTC. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-12-06-plugin-tier3-7f77fab/` (prepared at `d3582b8`, inputs frozen at
  `f19e907`, results recorded at `4cb8b16`).
- Servers: `--max-num-seqs 64` and the manual's `--max-model-len` (78,773 at 160 ms, 77,000 at 560
  and 1120 ms), unprofiled; no runner or scheduling flag, and each engine configuration line shows
  chunked prefill on and `enforce_eager=False`. The
  160 ms server logged the WARNING that lookahead 1 is a geometry the checkpoint does not declare.

## Tier 3 with the offline plugin on plugin `964867d`

- **Partly achieved, tier 3 (equivalence): the core-route file and stream equivalence leg at all
  five chunk sizes, and the comparison with the offline plugin at lookahead 3 (320 ms)**, under the
  README's serve command, on the eight AMI clips of the records above (20.16 to 427.84 s). At 80,
  160, 320, 560 and 1120 ms, every clip's whole-file transcript equals the final transcript of a
  `/v1/realtime` session streaming the same audio, by exact string equality; every file request
  returned HTTP 200 with finish reason `stop`, every session finished, and
  `vllm:kv_cache_usage_perc` read 0 before and after each pass. The offline plugin
  (`nemotron-asr-plugin` 0.1.0 at `6773370847`, vLLM 0.33.0, Transformers 5.20.2), serving the
  checkpoint at its printed effective lookahead 3, returns the same transcript as our 320 ms server
  for all seven clips within its 399.93 s limit; it rejects the 427.84 s clip with HTTP 400. Not met
  by this record: the `Recognize` leg (stage 2).
- Change since `7f77fab`: a stream or file whose length in 160-sample frames is a multiple of the
  cadence now keeps its last encoder frame, as NeMo's cache-aware buffer walk does. On `7f77fab`
  three of the seven clips differed from the offline plugin at lookahead 3, each at its end (a final
  period, or three words).
- Other lookaheads (information, not a claim): at lookahead 6 (560 ms) and 13 (1120 ms) all seven
  clips equal the offline plugin's. At lookahead 0 (80 ms) five of seven are equal; the 49.28 s
  clip differs mid-file (`be. This thing` against `be this thing`) and the 293.44 s clip at its
  start, as on `7f77fab`.
- Build: `pdtgct/vllm` `pstate-impl-20261122` @ `9503e3b878`, with precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `964867d`; one NVIDIA A40 at FP32; 2026-12-07 UTC.
  One server at a time on one pod, one pass each. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-12-07-plugin-final-tail/` (prepared at `9056013`, inputs frozen at `f149669`,
  results recorded at `7a91662`).
- Servers: `--max-num-seqs 64` and the manual's `--max-model-len` per chunk size, unprofiled; each
  engine configuration line shows chunked prefill on and `enforce_eager=False`. The offline server
  runs eager at FP32 with `--max-num-seqs 4`; its wall times carry no latency claim.

## Tier 1 on plugin `v0.2.0rc1` with frontend `v0.5.0rc1`

Recorded 2026-12-14, before the `v0.2.0rc1` tag. The test dependency group pins
`vllm-riva-frontend` and `vllm-riva-frontend-dev` at `6cd0a5c9e22971b560363959ed207922e72bcd7b`, the
commit of frontend release tag `v0.5.0rc1`, whose seam conformance suite states the utterance finals
protocol.

- **Achieved, tier 1 (CPU conformance, SESS-FAC-007), on plugin `v0.2.0rc1`** (tree `3bd2372` plus
  the documentation and test fixes of the release review that followed it, which change no plugin
  code), with the v0.2.0rc1 release core (stage 2 plus D4 and `token_values`), `pdtgct/vllm`
  `19abffca4fda2491040886167d8d3e03f100d191`, from its source tree on `PYTHONPATH`, on macOS arm64
  with Python 3.12.10, against non-editable VCS installs of both frontend distributions at the pinned
  commit (`uv pip install --no-deps --target`, from the GitHub URLs of the pin; both report version
  `0.5.0rc1`). The acceptance command (`NEMOTRON_CONFORMANCE_ACCEPTANCE=1`,
  `NEMOTRON_SEAM_SUITE_SRC` at the installed distributions,
  `tests/session/test_frontend_conformance.py` and `tests/session/test_conformance_pin.py`) reported
  94 passed (86 in `test_frontend_conformance.py`, 8 in `test_conformance_pin.py`), with none skipped,
  failed or expected to fail. `tests/session` alone reported 1,866 passed, 32 skipped under the same
  environment. The full suite was not rerun for this record. The GPU rounds of the earlier sections
  stay historical for this release.
- This record covers no GPU round (tier 2 to tier 5) of `v0.2.0rc1` on the v0.2.0rc1 release core. No
  stage 2 round of the pair `v0.2.0rc1` with `v0.5.0rc1` is recorded.

## Tier 1 and the stage 2 `Recognize` round on plugin `5f1ca15`

Recorded 2026-12-08, historical (the pair qualified here is plugin `5f1ca15` with `v0.4.0b4`): it
ran plugin `5f1ca15` with frontend `v0.4.0b4` on the stage 2 build `bd06e77e05`. Tier 1 for
v0.2.0rc1 with frontend `v0.5.0rc1` is the CPU record above; the GPU round of v0.2.0rc2's code
with that frontend is [v0.2.0rc2 on an A40](#v020rc2-on-an-a40). The test
dependency group then pinned `vllm-riva-frontend` and
`vllm-riva-frontend-dev` at `b62588698939afbcc2d237083aabf9047d78a0c6`, the commit of frontend
release tag `v0.4.0b4`; v0.2.0rc1 pins `v0.5.0rc1` (`6cd0a5c9e22971b560363959ed207922e72bcd7b`). The `v0.4.0b4` seam conformance suite follows the session design: the factory determines retirement from how the generation task ends; an end that does not establish retirement records a cleanup fault and closes admission. The plugin's conftest does not skip the
suite.

- **Achieved, tier 1 (CPU conformance, SESS-FAC-007), on plugin `5f1ca15`**, with core
  `9503e3b878` from its source tree on `PYTHONPATH`, on macOS arm64 with Python 3.11.5, against
  non-editable VCS installs of both frontend distributions at the pinned commit. The acceptance
  command (`NEMOTRON_CONFORMANCE_ACCEPTANCE=1`, `tests/session/test_frontend_conformance.py` and
  `tests/session/test_conformance_pin.py`) reported 76 passed (68 in
  `test_frontend_conformance.py`, 8 in `test_conformance_pin.py`), with none skipped, failed or
  expected to fail. `tests/session` and `tests/registration` reported 2,450 passed, 45 skipped. The
  full suite was not rerun. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-12-08-plugin-tier1-5f1ca15/cpu-tier1/` (harness commit `c032c99`).
- **Achieved, tier 3 (equivalence): the `Recognize` leg, on stage 2**, at 320 ms with the
  README's plain serve command plus the frontend's settings: `VLLM_PLUGINS=riva_frontend,nemotron_asr_streaming`,
  `--shutdown-timeout 60 --endpoint-plugin-drain-timeout 50` and `--additional-config` with
  `riva_frontend` and `grpc_bind` `0.0.0.0:50051` (fp32, `--max-num-seqs 64`,
  `--max-model-len 77000`, no `--enforce-eager`, no `--no-async-scheduling`). On the eight public
  AMI clips of the records above (20.16 to 427.84 s), gRPC `Recognize` (one request per clip) and
  eight paced gRPC `StreamingRecognize` sessions returned transcripts equal to core's whole-file
  transcription route sent with `language=en` and `vllm_xargs={"locale": "en-US"}`, the locale
  that the Riva clients' `en-US` selects. Eight paced `/v1/realtime` sessions equaled the
  no-language whole-file transcripts. The plugin's retirement and cleanup fault log lines counted
  0, an open after all passes succeeded, every finish reason was `stop` and no request was
  preempted. The locale changes transcripts. This round establishes equivalence at matched `en-US`
  settings. The `en-US` and no-language whole-file transcripts matched on 1 of 8 clips. An earlier
  run of the same round that compared different locales is not valid.
- With the tier 1 run, this round completes the session factory's qualification as the plugin's
  docs define it: a tier 1 run against the frontend release after `v0.4.0b3` and an A40 stage 2
  round. gRPC `StreamingRecognize` used the factory; gRPC `Recognize` then ran, on that build,
  through the frontend's file path to core's transcription service (it now runs through the
  session factory's `transcribe_file`). This round exercised gRPC `Recognize` and `StreamingRecognize` only; it recorded nothing for
  the Riva Realtime WebSocket, the frontend's file route, mixed concurrent traffic or shutdown with
  open streams. The Realtime WebSocket's stage 2 record is
  [v0.2.0rc2 on an A40](#v020rc2-on-an-a40).
- Not met by this record: tier 4 on stage 2 (`bd06e77e05`). Tier 4 was deferred until input-driven
  streams landed; they have, in the release core, where five blocks left tier 4 inconclusive
  ([Acceptance tiers on v0.2.0rc2 and the release core](#acceptance-tiers-on-v020rc2-and-the-release-core)).
  The record claims no stage 2 latency figure.
- Build: `pdtgct/vllm` `stage2-build-20261208` @ `bd06e77e05`, precompiled wheel `842f74fa8d`
  (cu132); plugin `feat/core-graphs-20261123` @ `5f1ca15`; frontend `v0.4.0b4` (runtime
  distribution only); one NVIDIA A40 at FP32; round `20261208T120630Z`. Evidence:
  `pdtgct/nemotron-omni-port` `experiments/2026-12-08-plugin-stage2-recognize/` (harness commit
  `7369821`).
- Frontend documentation: the frontend's `docs/deployment.md` at `v0.4.0b4` shows
  `--enforce-eager --no-async-scheduling --no-enable-prefix-caching`. The plugin's serve command
  is the README's plain serve command, with no runner or scheduling flags, and the frontend repository owns that guide.

## cuDNN FP32 precision and repeatability on an A40

Recorded 2026-12-14. One A40 (Secure Cloud) ran a pre-release plugin build (`5b582ed`, which set
cuDNN FP32 precision from a configuration value that v0.2.0rc2 does not ship) on core
`fab1cba8362a36f888c1fccd2c4e9f6c5b881782`, float32, under the README serve command with
`--max-num-seqs 64`, without `VLLM_BATCH_INVARIANT`. Each server played the 200-utterance
LibriSpeech test-clean set twice through 31 paced lanes, so the two passes ran the same inputs in
different batch compositions.

- **With cuDNN convolutions and RNNs in TF32 (PyTorch's default, which the plugin keeps).** Pass 1
  and pass 2 reported every label in the same input for 196 of 200 utterances at 80 ms, 199 at
  160 ms, 198 at 320 ms and 200 at 560 and 1120 ms (compiled encoder; 199 at 160 ms with
  `eager-graphed`). Every transcript text was equal in every server.
- **With cuDNN convolutions and RNNs in IEEE FP32.** All 200 were equal at every chunk size, and
  median GPU time per step was about 4 to 9 % higher at 160 to 1120 ms.
- **Label confidences.** A second A40 round ran another pre-release build with cuDNN in IEEE FP32
  (plugin `83a24c9`, same core, `eager-graphed` encoder) and compared each utterance served among
  31 and among 63 sessions with the same utterance served alone. Every label id, frame and
  end-of-utterance label was equal on 200 of 200 at every chunk size. The largest confidence difference on an equal label was 4.87e-5 / 5.31e-5
  (31 / 63 sessions) at 80 ms, 7.41e-5 / 4.30e-5 at 160 ms, 2.46e-4 / 2.47e-4 at 320 ms, 7.50e-5 /
  6.62e-5 at 560 ms and 1.02e-4 / 3.19e-4 at 1120 ms. An earlier A40 round (plugin `9b35673`,
  core `dae15daae7a8e0190042cc8b937323d0eaa62add`, `eager-graphed` encoder) served 8 utterances and
  files up to 60 s in five request variants at 320 ms, together at concurrency 63 and alone. In
  TF32, labels were equal on 75 of 80 rows, and the same label in the same frame differed in
  confidence by up to 4.5e-3. With cuDNN in IEEE FP32, labels were equal on 80 of 80 and
  confidences differed by up to 2.1e-5. Under `VLLM_BATCH_INVARIANT=1`, every row was bitwise equal
  (80 of 80), confidences included on the 48 rows that request them.
- **Not covered.** One server per configuration and chunk size, two passes each. Bitwise batch
  invariance is checked only under `VLLM_BATCH_INVARIANT=1`: by final transcripts at 32, 8 and 1
  sessions (REG-ENG-015;
  [Runner-mode matrix on the target core](#runner-mode-matrix-on-the-target-core)), and at 320 ms
  by labels and confidences served together at concurrency 63 and alone (above).

Evidence: `pdtgct/nemotron-omni-port` branch `lab/plugin-d4-a40-20261213` at `477d5a6` (driver
`d4_driver.py`, analysis `experiments/2026-12-14-plugin-rc2-r2/analyze_r2.py`), and branch
`lab/plugin-rc2-r1-pod1-20261214` at `771e8ff` (the second round's pod scripts and NeMo references);
the rounds' packets are not yet published.

## Default encoder arm on an A40

Recorded 2026-12-14 for v0.2.0rc2. One A40 (Secure Cloud) ran plugin `5b582ed` on core
`fab1cba8362a36f888c1fccd2c4e9f6c5b881782`, float32, with cuDNN convolutions and RNNs in IEEE FP32
(set through a pre-release configuration value that v0.2.0rc2 does not ship; v0.2.0rc2 keeps
PyTorch's TF32 default), under the README serve command (`--max-num-seqs 64`, `--max-model-len 77000`, no runner flag, asynchronous
scheduling), one server per encoder arm and chunk size. Each server played the 200-utterance
LibriSpeech test-clean set twice through 31 paced lanes (400 streams, each input at its real-time
arrival, endpointing off), measured in the driver on `AsyncLLM`, without a profiler.

- **Transcripts.** `dense-graphed` and `eager-graphed` gave equal label ids per input, text and
  end-of-utterance positions on 400 of 400 streams at 80, 160, 320, 560 and 1120 ms. WER was 3.24,
  2.78, 2.70, 2.61 and 2.57 % with either arm. At 160 ms, the eager reference
  (`--enforce-eager --no-async-scheduling`, `eager` encoder) gave the same transcripts.
- **Latency.** `dense-graphed` minus `eager-graphed`, in ms (TTFS p95 / TTFS p99 / final p95 /
  final p99): 80 ms -19.9 / -3.2 / -11.7 / -20.5; 160 ms -11.3 / -15.3 / -10.1 / -173.5; 320 ms
  +0.1 / -5.6 / -7.6 / -9.7; 560 ms -2.0 / +0.3 / -7.9 / -13.8; 1120 ms +5.8 / -5.6 / -8.3 / -8.4.
  Every positive difference is below that chunk size's largest difference, for the same percentile,
  between a server's two passes, over every server at that chunk size, the servers with cuDNN TF32 included (56.3, 8.0
  and 27.5 ms for the three). At 80 to 560 ms most runs paused once while streams ran, for about 0.45 to 0.5 s (no such pause
  fell while streams ran at 1120 ms); the pause was a full
  garbage collection in the measuring driver's process, which a later driver avoids by freezing
  its startup heap. It set final p99 in both arms at 80 ms and produced the -173.5 ms difference
  at 160 ms.
- **With PyTorch's default cuDNN TF32, at 160 ms.** The two arms' label sequences were equal on
  400 of 400 streams (on 398 every label was in the same input), and `dense-graphed` was lower at
  every percentile: TTFS p95 / p99 1,371.3 / 1,674.1 against 1,385.8 / 1,679.8 ms, final p95 / p99
  104.8 / 123.4 against 116.9 / 127.4 ms. The other chunk sizes ran only `dense-graphed` with TF32.
- **Startup and memory.** Startup took 183 to 192 s with `dense-graphed` (compilation) and 15 to
  23 s with `eager-graphed`. Retained segment-graph memory, `eager-graphed` to `dense-graphed`, was
  740 to 1,096, 822 to 1,132, 994 to 1,204, 1,242 to 1,350 and 1,828 to 1,698 MiB at 80, 160,
  320, 560 and 1120 ms: higher with `dense-graphed` except at 1120 ms. Peak GPU memory during the
  run was 110 to 690 MiB lower with `dense-graphed`.
- **Not covered.** Transaction graphs were off. Latency was not measured through the realtime
  endpoint. Each server ran two passes, so the run-to-run variation may be larger than measured.

Evidence: `pdtgct/nemotron-omni-port` branch `lab/plugin-d4-a40-20261213` at `9e14833` (driver
`d4_driver.py`); the round's packet and analysis are not yet published.

## v0.2.0rc2 on an A40

Recorded 2026-12-14. One A40 (Secure Cloud) ran plugin `5daf67cc2b584b33f00cd596142ebc96b5a60b5f`
(the v0.2.0rc2 candidate's code), core `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` and frontend
`v0.5.0rc1` (`6cd0a5c9e22971b560363959ed207922e72bcd7b`), float32, with the card's segment arms
(the `dense-graphed` encoder and decoder), cuDNN FP32 at PyTorch's default (TF32), compiled with
graphs and asynchronous scheduling, no `--enforce-eager`.

- **Protocol replay through the frontend at 160 ms (lookahead 1).** One `vllm serve` with the
  plugin and the frontend replayed a recorded set of requests over gRPC `StreamingRecognize`
  (143 runs) and the Riva Realtime WebSocket (155), every run ending OK. Response structure passed
  on every run, the two routes agreed on 140 of 140, and word lists passed on every run checked
  (12 Realtime runs excluded). On 128 of 128 runs whose served labels equal the NeMo reference's,
  the server's finals equalled, byte for byte, the finals that the plugin's session gives on CPU
  for the reference's labels.
- **Transaction graphs with the `dense-graphed` encoder at 160 ms.** The D4 driver on `AsyncLLM`
  (startup heap frozen) ran the manual's command's engine arguments with `--max-model-len 77000`
  in place of 78,773 (`--max-num-seqs 64`, `--num-gpu-blocks-override 65`, populations `[63]`;
  the test set's utterances are far shorter than either bound). The engine captured 63 cells
  (profiling capture 3,180 MiB in all with a transient peak of 2,616 MiB, 31.3 s; serving
  capture 1,414 MiB in all, 434 MiB of it the transaction graphs, 29.1 s), and
  3,813 steps replayed with no fallback over one pass of 31 paced sessions on the 200-utterance
  LibriSpeech test-clean set. Transcripts and end-of-utterance positions equalled the same server
  without transaction graphs on 200 of 200 (on one stream two labels came one input later). TTFS
  p50 / p95 / p99 1,012.4 / 1,338.0 / 1,657.1 ms against 1,029.7 / 1,365.5 / 1,672.9 ms; final
  latency 57.0 / 75.4 / 81.3 ms against 79.4 / 108.0 / 124.0 ms; startup 279 s against 214 s. At
  560 ms the server refuses transaction graphs (lookahead 0 and 1 only); 80 ms was not run in this
  round and ran in the next
  ([Acceptance tiers on v0.2.0rc2 and the release core](#acceptance-tiers-on-v020rc2-and-the-release-core)).
- **Labels against NeMo's inference pipeline.** See
  [Labels against NeMo's cache-aware inference pipeline](#labels-against-nemos-cache-aware-inference-pipeline).
- **Paced latency.** Measured in the D4 driver on `AsyncLLM` (startup heap frozen), 31 paced
  sessions, two passes, transaction graphs off: TTFS p99 1,692.0 ms and final latency p50 / p95 /
  p99 86.9 / 114.0 / 128.0 ms at 160 ms; 1,800.4 ms and 100.5 / 130.7 / 139.2 ms at 560 ms. The driver recorded no generation-2 garbage collection.
- **Not covered.** One server per configuration. Transaction graphs with the `dense-graphed`
  encoder at 80 ms. gRPC `Recognize` through `transcribe_file`, the frontend's file route, mixed
  concurrent traffic and shutdown with open streams. Tiers 1 to 5 were not run in this round; the
  next round ran them
  ([Acceptance tiers on v0.2.0rc2 and the release core](#acceptance-tiers-on-v020rc2-and-the-release-core)).

Evidence: `pdtgct/nemotron-omni-port` branch `lab/plugin-rc2-final-20261214` at `d650e65`
(`experiments/2026-12-14-plugin-rc2-r2/final/`); the round's packet is not yet published.

## Labels against NeMo's cache-aware inference pipeline

Recorded 2026-12-14. The reference is public NeMo at commit
`981fd4e0d2cb2eeff6106baaa9c6918a013e9f7b`, its cache-aware RNN-T inference pipeline
(`nemo.collections.asr.inference` with `examples/asr/conf/asr_streaming_inference/cache_aware_rnnt.yaml`),
with the harness's prompt patch (`nemo_reference.install_prompt_fix`) for the reference runs, on CPU at fp32 with the en-US prompt,
one stream at a time, at the lookahead of each chunk size.

- **Front end, bitwise.** The plugin's features and encoder input (the feature buffer, its valid
  length, the pre-encode drop and the encoder's output length per step) equal the pipeline's bit
  for bit at all five chunk sizes on CPU under torch 2.14.0 and 2.15.0 (arm64), for streams that
  mix first, continuing and final rows in one batch
  (`tests/registration/test_frontend_inference_pipeline.py`, goldens captured from the unmodified
  pipeline).
- **Labels, IEEE FP32.** One A40 ran a pre-release build with cuDNN in IEEE FP32 (plugin
  `83a24c9`, core `fab1cba8362a36f888c1fccd2c4e9f6c5b881782`, `eager-graphed` encoder), each of the
  200 LibriSpeech test-clean utterances streamed alone. Label ids, end-of-utterance labels and
  frames equalled the pipeline's on 200 of 200 at 80, 160, 320, 560 and 1120 ms. The largest
  confidence difference was 5.04e-5, 1.40e-4, 3.05e-4, 8.71e-5 and 5.92e-4. The plugin's WER was
  3.06, 2.74, 2.76, 2.59 and 2.57 %; the pipeline's own text scored 3.52, 3.39, 3.45, 3.26 and
  2.96 % from the same labels, so the difference comes from how each assembles text from labels.
  These WERs come from a different configuration from those in
  [Default encoder arm on an A40](#default-encoder-arm-on-an-a40), where each utterance ran among
  31 paced sessions on an earlier build (`5b582ed`); the effect of each difference is not
  isolated.
- **Labels, v0.2.0rc2 as served (TF32).** One A40 ran plugin
  `5daf67cc2b584b33f00cd596142ebc96b5a60b5f` on the same core with the card's arms (`dense-graphed`
  encoder), each utterance streamed alone. Label ids equalled the pipeline's on 199 of 200 at 80 ms and 200 of 200 at 160, 320, 560 and
  1120 ms; ids and frames together on 196, 198, 197, 199 and 197 (each frame difference one
  frame). The one differing label sequence, at 80 ms (`121-123859-0001`), holds 128 labels
  against the pipeline's 122, among them punctuation and capitalisation the pipeline does not
  emit. WER equalled the IEEE run's at every chunk size.
- **Not covered.** CUDA bitwise equality of the front end; a bound on confidences under TF32
  (the largest difference measured against the pipeline was 0.37 to 0.60 across the five chunk
  sizes; Limits and the support boundary in the manual).

Evidence: `pdtgct/nemotron-omni-port` branch `lab/plugin-rc2-r1-pod1-20261214` at `771e8ff`
(`experiments/2026-12-14-plugin-rc2-r2/`, the reference recorder `r1_reference.py` and its
references) and branch `lab/plugin-rc2-final-20261214` at `d650e65`
(`experiments/2026-12-14-plugin-rc2-r2/final/`); the rounds' packets are not yet published.

## Acceptance tiers on v0.2.0rc2 and the release core

Recorded 2026-12-15. Tier 1 ran on macOS without a GPU. The GPU tiers ran in one round on one A40
(Secure Cloud): plugin `v0.2.0rc2` (`712fcf8a9829f9f56bc9a6859dc582f1c00a0350`), core
`fab1cba8362a36f888c1fccd2c4e9f6c5b881782` over precompiled wheel `842f74fa8d` (cu132) and frontend
`v0.5.0rc1` (`6cd0a5c9e22971b560363959ed207922e72bcd7b`), float32, with the card's segment arms (the
compiled `dense-graphed` encoder and the `dense-graphed` decoder), cuDNN at PyTorch's default,
chunked prefill off. Every server ran the README's serve command at its chunk size's lookahead: no
runner flag, no scheduling flag (core resolves asynchronous scheduling), no `--enforce-eager`,
`--max-num-seqs 64`, the manual's `--max-model-len` (82,513 at 80 ms, 78,773 at 160 ms, 77,000 at
320 ms) and core's default KV-cache sizing. Latency figures are client-observed on unprofiled
serving runs, nearest-rank percentiles. The round fixed its procedures before launch; the
verdicts below apply the tier definitions of the high-level design (Success Metrics). The round
ran five tier 4 blocks, where that definition needs at least ten.

- **Achieved, tier 1 (CPU conformance, SESS-FAC-007), on plugin `v0.2.0rc2`**
  (`712fcf8a9829f9f56bc9a6859dc582f1c00a0350`), with the release core (stage 2 plus D4 and
  `token_values`), `pdtgct/vllm` `fab1cba8362a36f888c1fccd2c4e9f6c5b881782`, from its source tree on
  `PYTHONPATH`, on macOS arm64 with Python 3.12.10, against non-editable VCS installs of both
  frontend distributions at the pinned commit `6cd0a5c` (`uv pip install --no-deps --target`; both
  `direct_url.json` records name that commit). The acceptance command
  (`NEMOTRON_CONFORMANCE_ACCEPTANCE=1`, `NEMOTRON_SEAM_SUITE_SRC` at the installed distributions,
  `tests/session/test_frontend_conformance.py` and `tests/session/test_conformance_pin.py`)
  reported 94 passed (86 and 8), with none skipped, failed or expected to fail. The full suite
  collected 4,944 tests and reported 4,618 passed, 324 skipped, 2 xfailed and none failed. It ran
  as ten parallel pytest partitions of the test files, not one process. In the first run two tests
  of `tests/transaction_graph/test_qualification_driver.py` failed because their child process
  could not import the plugin (the worktree was not on `PYTHONPATH`); with it added, that file
  reported 28 passed.

- **Partly achieved, tier 2 (installed-engine cycle): its serving checks passed at 80, 160 and
  320 ms under the README's serve command, on plugin `v0.2.0rc2` with the release core (stage 2 plus
  D4 and `token_values`), `pdtgct/vllm` `fab1cba836`.** At each chunk size one server ran 32 paced
  `/v1/realtime` sessions over 200 LibriSpeech test-clean utterances, then one session over the
  first 20. Every utterance finalized with a non-empty transcript, no finished request had finish
  reason `length`, `vllm:kv_cache_usage_perc` read 0 before the first pass and after each pass, and
  the server log had no plugin fault or `retirement_failed` line. The 80 and 160 ms servers then ran
  64, 32 and 64 sessions over the 200 utterances and passed the same checks; each later pass gave
  the first pass's transcripts. Ready after 51.8 s (80 ms), 48.7 s (160 ms) and 192.6 s (320 ms);
  the serving capture retained 1,094, 1,128 and 1,210 MiB of segment graphs in 4.3, 4.8 and 5.7 s.
  Not met by this record: 560 and 1120 ms, and the five synchronous runs that precede the
  asynchronous arm (PSTATE-ACC-009).
- **Not met, tier 3 (equivalence), at 320 ms, on plugin `v0.2.0rc2` with the release core (stage 2
  plus D4 and `token_values`), `pdtgct/vllm` `fab1cba836`, through the frontend's file route.**
  For each of eight public AMI clips of 20.16 to 427.84 s, one `POST
  /plugins/riva/v1/audio/transcriptions` request (the frontend's file route, which runs the file
  through the session factory's `transcribe_file`) returned HTTP 200, and the clip streamed as a
  `/v1/realtime` session on the same server finished. Five transcripts were equal by exact string
  equality, the 293.44 s and 427.84 s clips among them. One (30 s) differed in whitespace only: the
  stream ends with a space. Two lacked, in the file transcript, a punctuation mark that the stream
  has at the same place: `original trendy,` against `original, trendy,` (49.28 s) and
  `administrator Okay.` against `administrator.  Okay.` (89.6 s). Every word was equal. The
  streamed transcript is core's `/v1/realtime` text, in which an utterance boundary after a
  sentence end shows as two spaces; `transcribe_file` joins the utterance finals with one space,
  and both missing marks sit at such a boundary. The comparison with the frontend's own streaming
  transcript and with the offline plugin was not run.
- **Not met, tier 4 (mixed load), at 320 ms, on plugin `v0.2.0rc2` with the release core (stage 2
  plus D4 and `token_values`), `pdtgct/vllm` `fab1cba836`, under the README's serve command plus the
  frontend: inconclusive, with five complete blocks where the high-level design's rule needs at
  least ten.** After a warm-up pass, five blocks each ran 32 paced `/v1/realtime` sessions over the
  200 utterances without a file (A), then again beside one whole-file request of a 304.5 s
  LibriSpeech test-other file kept in flight from 10 s through the frontend's file route (B). Under
  the rule's statistic, pooled p95 final latency over the 1,000 B sessions over that over the 1,000
  A sessions was 1.057, and the 95 % upper bound by paired-block bootstrap (10,000 resamples) was
  1.069, below the bound of 1.10. Every B pass gave the same 200 transcripts as every A pass, and no
  session failed. Per block, p95 B over p95 A was 1.045 to 1.085, and the A passes' p95 spread was
  1.037. Without the file, final latency p50 was 79.0 to 83.4 ms and p95 104.9 to 108.8 ms; with
  it, 88.8 to 92.0 ms and 110.8 to 115.2 ms. TTFS p95 was 1,087.2 to 1,101.7 ms without the file and
  1,086.9 to 1,096.2 ms with it. Each B pass ran three file requests in turn (26.4 to 33.0 s each,
  HTTP 200, word-error rate 3.61 %); no request was preempted. Transaction graphs were off.
- **Partly achieved, tier 5 (transaction graphs): the served comparison at 80 and 160 ms, FP32
  with batch-invariant mode off, on plugin `v0.2.0rc2` with the release core (stage 2 plus D4 and
  `token_values`), `pdtgct/vllm` `fab1cba836`.** At each chunk size two servers ran the README's
  serve command with and without `transaction_graph_populations` `[63]`, with the card's
  `dense-graphed` encoder, over the five passes of the tier 2 servers above (32, 1, 64, 32 and 64
  sessions). Transcripts with transaction graphs equalled those without on every pass (820
  utterances at each chunk size), and neither server logged a fallback. Final latency p50 / p90
  with against without: at 80 ms, 75.2 / 93.0 and 74.2 / 89.8 against 113.3 / 136.5 and
  106.6 / 128.6 ms in the two passes of 32 sessions, 229.1 / 347.0 and 173.3 / 216.8 against
  250.7 / 394.4 and 217.8 / 277.0 ms in the two of 64; at 160 ms, 58.2 / 73.3 and 55.9 / 74.1
  against 86.7 / 107.7 and 82.3 / 98.8 ms at 32, 85.4 / 124.2 and 84.7 / 123.0 against 116.1 /
  151.4 and 112.5 / 166.1 ms at 64. TTFS p50 differed by at most 3.2 % either way. TTFS p90
  with transaction graphs was 10.6 % higher in one 80 ms pass of 32 sessions (1,364.3 against
  1,233.5 ms) and from 6.4 % lower to 3.7 % higher in the other passes. Ready after 238.2 s against 51.8 s (80 ms) and 215.9 s against 48.7 s
  (160 ms); KV blocks 3,685 against 3,958 and 3,734 against 4,065; the serving capture's
  transaction graphs took 1,666 MiB (80 ms) and 1,988 MiB (160 ms) by the plugin's startup line.
  Not met by this record: the batch-invariant mode, and clauses 1 to 6 of tier 5, which the
  high-level design leaves to each geometry's own qualification.
- **Transaction graphs with the `dense-graphed` encoder at 80 ms (information, the procedure of
  [v0.2.0rc2 on an A40](#v020rc2-on-an-a40)).** The D4 driver on `AsyncLLM` ran the manual's
  transaction-graph command's engine arguments at 80 ms (`--max-num-seqs 64`,
  `--num-gpu-blocks-override 65`, populations `[63]`, `--max-model-len` 82,513) and the same
  without the option, one pass of 31 paced sessions over the 200 utterances each. The engine
  captured 63 cells (profiling capture 2,822 MiB in all with a transient peak of 2,602 MiB, 25.2 s;
  serving capture 1,404 MiB in all, 428 MiB of it the transaction graphs, 26.3 s), and 3,760 cell
  replays covered 3,760 steps with no fallback. Text and end-of-utterance positions equalled the
  server without transaction graphs on 200 of 200 streams; label ids per input on 199 (on one
  stream labels came at a different input with the same text). TTFS p50 / p95 / p99 974.5 /
  1,366.1 / 1,598.5 ms against 1,005.6 / 1,398.6 / 1,631.7 ms; final latency 81.2 / 111.7 / 116.2 ms
  against 104.2 / 150.2 / 161.3 ms; GPU time per engine iteration p50 21.7 against 32.7 ms; startup
  274 s against 228 s; word-error rate 3.24 % both.
- **Not covered.** One server per configuration. gRPC `Recognize` and `StreamingRecognize`, and
  shutdown with open streams. Tier 3's comparison with the offline plugin and at chunk sizes other
  than 320 ms; tier 4 at chunk sizes other than 320 ms.

Evidence: `pdtgct/nemotron-omni-port` branch `lab/plugin-rc2-tiers-20261215` at `fcda214`
(`experiments/2026-12-15-plugin-rc2-tiers-fab1cba836/`; prepared at `c566111`, results recorded at
`c3f07d4`; tier 1's logs in `cpu-tier1/`).

## v0.2.0rc3 on an A40

Recorded 2026-12-24. No GPU acceptance tier was run on v0.2.0rc3; tier 1 ran on the CPU. Three rounds, each on one A40
(Secure Cloud), ran on core `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` over precompiled wheel `842f74fa8d` (cu132), at 160 ms
(lookahead 1), with the card's segment arms, compiled with graphs and asynchronous scheduling, chunked prefill off, and transaction
graphs on unless stated. The first ran plugin `ce9f27bc3f3215a120d97e4add86b6e09c01fd36`, the other two
`b6934bac8342810da28fe6a7c64db9adf8e591c8`. In the package, the two commits differ only in the encoder graphs' startup self-check,
and `b6934bac`'s package code equals v0.2.0rc3's, except for comments in one file. Each round fixed its rules before launch. **The first two rounds failed under
those rules; the third passed.** "The deployment options" below are the mp executor, the EngineCore process pinned to one CPU, four
API servers and the opt-in decode gate. Final latency is client-observed on core's `/v1/realtime`.

- **Achieved, tier 1 (CPU conformance, SESS-FAC-007), on plugin `7504acbc46bc7c5e1bdae3f43dbc0e3e11d1df32`**, whose package code equals
  v0.2.0rc3's, except for comments in one file, with frontend `v0.5.0rc1` (`6cd0a5c9e22971b560363959ed207922e72bcd7b`), with the release core `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` from its source tree
  on `PYTHONPATH`, on macOS arm64 with Python 3.12.10: the acceptance command reported 94 passed, none skipped or failed (run on 2026-12-24;
  no log is archived). The frontend's later commit `22be8e0fbb77aad4fdc80f983a69aa3576aaef04`
  passed the same 86 conformance tests; that run is not a tier 1 run, because the commit is not the pinned one.
- **First round, FP16 against FP32 with the default settings.**
  - *Accuracy, pass:* word-error rate 3.867 against 3.865 % on LibriSpeech test-clean, 8.588 against 8.622 % on test-other
    and 3.723 against 3.716 % on audio of 60 to 300 s. The largest upper bound of a difference was +0.015 points, against a limit of +0.30.
  - *Isolation and recovery, pass:* with 48 of the sessions disconnected and, separately, closed in flight, 0 and 1 of 144 surviving
    transcripts changed (by one word); over the admission limit 256 sessions completed and 48 were refused, and then 256 of 256 completed.
  - *128 sessions, pass:* final latency p50 162 against 323 ms, with passes on one server that differ by more than a factor of two.
  - *256 sessions, **fail**:* p50 5,097 against 4,656 ms, FP16 9.5 % slower, against a limit of 5 %. With the default settings no server kept
    up with 256 sessions, at either precision, so the passes measured overloaded servers.
  - *GPU tests, **fail**:* one test required the compiled encoder to equal the eager one bit for bit, which it does at neither precision. The
    job then reached its time limit. The self-check also refused to start an FP16 server at `--max-num-seqs 320`. Plugin PR 22 changed both.
- **Second round, plugin `b6934bac`, with the deployment options, `--max-num-seqs 256` and 256 transaction graphs unless stated.**
  - *GPU tests:* 279 passed and 1 was skipped over four jobs, all with exit code 0. The round's frozen checker marked one job as failed,
    because it read a line that followed pytest's summary. The skipped test covers REG-MS-005, which stays untested.
  - *FP16 at 256 sessions, pass:* six passes on two servers, final latency p50 51.1 to 63.1 ms and p99 120.1 to 235.8 ms.
  - *Isolation and recovery, pass,* on FP16 with those options.
  - *Start above 256 sessions, pass:* a server with `--max-num-seqs 320`, without transaction graphs, returned 600 of 600 finals (p50 228.6 ms, one pass). A server with `--max-num-seqs 512` and 512
    transaction graphs ran out of memory at startup.
  - *FP16 against FP32, **fail**, no result:* both FP32 servers refused to start. FP32, the decode gate and 256 transaction graphs left state for 99 and
    136 of the 256 sessions.
- **Third round, FP16 against FP32 at 128 sessions, pass.** Plugin `b6934bac` with the deployment options, `--max-num-seqs 128` and 128
  transaction graphs; four servers in the order FP16, FP32, FP32, FP16, three passes of 600 utterances each. The median final
  latency p50 of the servers was 33.8 and 32.7 ms with FP16 and 95.0 and 94.2 ms with FP32. The rule asked only that FP16 be no more than 5 % slower. One pod and two
  servers for each precision do not give a general figure for the difference. This round answers the
  second round's FP16 against FP32 question. It does not change that round's verdict.
- **An earlier round through the Riva frontend, 2026-12-23** (the factor round), on plugin `1f3087f`: `main` at `48534dd` plus the unmerged,
  unused FP16-state option. Frontend `22be8e0`, NVIDIA's `riva_streaming_asr_client`, one API server, `--max-num-seqs 256`, 128 transaction
  graphs and the decode gate. The figures are the client's median per-chunk response delay, in ms, which is not the final latency above.

  | Server | 1 stream | 64 streams | 128 streams |
  | --- | --- | --- | --- |
  | FP32 encoder (one server) | 28.6 | 107.8 | 271.9 |
  | FP16 encoder (mean of two servers) | 26.2 | 107.8 | 138.2 |
  | FP16, mp executor (one server) | 20.2 | 91.9 | 106.1 |
  | FP16, mp executor, EngineCore pinned to one CPU (one server) | 19.8 | 90.3 | 100.6 |

  The mp executor was lower than FP16 alone beyond the round's bound at all three loads; the pin was lower than mp alone beyond it at 128 streams only. The
  round claims nothing for FP16 against FP32: its FP32 server at 128 streams was slower than the three of the matched round of 2026-12-23 (178.7 to 209.4 ms) by more
  than the allowed 15.5 %. Word-error rate over 384 utterances was 2.758 % on every server but the
  one with the mp executor and the pin (2.769 %), within the round's tolerance. A server that combined these with other options also had 2.758 %.
- **Not covered.** Acceptance tiers 2 to 5 at FP16. Accuracy at chunk sizes other than 160 ms. A server stopped under load. FP32 with the
  deployment options at 256 sessions. The routes of frontend `v0.5.0rc1` on a GPU: the
  first round loaded `22be8e0` on one server, and the other two loaded no frontend.

Evidence: `pdtgct/nemotron-omni-port` `main`, `experiments/2026-12-24-g160-factor-a40/`,
`experiments/2026-12-23-g160-matched-a40/` (the matched round), `experiments/2026-12-24-plugin-rc3-release-a40/`,
`experiments/2026-12-24-plugin-rc3-retest-a40/` and `experiments/2026-12-24-plugin-rc3-precision-a40/`.

## FP16 encoder state on an A40

Recorded 2026-12-25. No acceptance tier was run. Builds after v0.2.0rc3, v0.2.0rc4 included, store the encoder's attention and convolution state at FP16 by
default. Three rounds, each on one A40 (Secure Cloud), ran on the release core `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` with the
default precisions unless stated.

- **GPU tests, pass**, on plugin `44d0ecf714e9ff8da140ac95883d8c2b650a54bd`: 220 registration tests, 6 padding, 31 engine (1 skipped for
  missing test support) and 47 transaction-graph tests. The padding tests passed again on `268cdf8eded37c617b93809b074c23b84da6f0ba` with
  random bits in the FP16 caches of masked rows.
- **Service, pass**, on `44d0ecf`: one server at 160 ms with the mp executor, the EngineCore process pinned to one CPU, four API servers, the
  opt-in decode gate and 256 transaction graphs returned 600 of 600 finals in each of two passes at 256 sessions, with no
  preemption, error or transaction-graph fallback. Word-error rate on the 600 LibriSpeech test-clean utterances was 3.02 and 3.03 %.
- **FP16 against FP32 storage in the compiled encoder, equal**, on `f1b5bf15af67944b6b70883a00a7345152e48dac`: with a two-layer encoder of random
  weights at 320 ms, four chunks at 1, 5, 33 and 64 rows gave equal outputs, and equal caches once the FP32 ones were rounded to FP16.
  The FP32 caches did hold unrounded values. A first version of this test expected none and failed on `268cdf8`: after one chunk at
  one row, all 6,144 new values (6 frames of width 1,024) in the first layer's attention cache were unrounded.
- **Latency, exploratory**, on earlier builds of the option at 256 sessions: with the EngineCore process pinned to one CPU, four servers
  per setting on one machine, final latency p50 was 40.7 ms with FP16 state and 44.4 ms with FP32. Without the pin there was no gain: 106.3
  against 102.1 ms, within the variation between servers.

Evidence: `experiments/2026-12-25-fp16-state-default-a40/`, `experiments/2026-12-25-fp16-state-default-2-a40/` and
`experiments/2026-12-25-fp16-state-default-3-a40/`.

## v0.2.0rc4 with frontend `v0.5.0rc2`

Recorded 2026-12-26. v0.2.0rc4's package code equals that of plugin commit
`2336addb7dde07841055fc7b5e6356fe82f726f7`. No GPU acceptance tier (tiers 2 to 5) was run on it.

- **Achieved, tier 1 (CPU conformance, SESS-FAC-007), on plugin `2336addb7dde07841055fc7b5e6356fe82f726f7`**, with the
  release core `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` from its source tree on `PYTHONPATH`, on macOS arm64 with
  Python 3.11.5, against non-editable VCS installs of both frontend distributions at the pinned commit of `v0.5.0rc2`,
  `1f7a89a87dddef521c83a50e36fd95c755414109` (both `direct_url.json` records name it). This command
  reported 94 passed (86 in `test_frontend_conformance.py`, 8 in `test_conformance_pin.py`), with none skipped, failed
  or expected to fail. No log is archived.

  ```bash
  NEMOTRON_CONFORMANCE_ACCEPTANCE=1 PYTHONPATH=<release core vLLM tree> \
    python -m pytest -q -p no:cacheprovider \
    tests/session/test_frontend_conformance.py tests/session/test_conformance_pin.py
  ```
- **The rest of the CPU suite.** On the same package code except for the last change to `create_session_factory` (it returns
  `None` for a model that names no architecture), the full suite, one process per test file, reported 4,490 passed,
  720 skipped, 2 xfailed and 2 failed. After that change `tests/session` and the README, shared-surface and
  hook-predicate tests passed. The later test of a subclass's transaction hooks
  (`tests/registration/test_execution_memory.py -k subclass_projects`) passed in both its cases. The two failures are
  `test_translation_route_refuses_before_the_engine[plain]` and `[stream]`: the environment's pydantic cannot
  import core's OpenAI protocol module. They fail in the same way at `c201f17`, the
  commit before `2336add`.
- **Served on an A40 (2026-12-26, one run, not an acceptance tier).** Plugin `2336addb7dde07841055fc7b5e6356fe82f726f7`,
  installed from its git commit, with frontend `v0.5.0rc2` and the release core, on one A40 with driver 595.112.13. The
  README's serve command with the frontend's options was ready in 156 s. Three LibriSpeech clips, 23 words in total, were
  streamed at real-time pace over Riva `StreamingRecognize`, one at a time: every stream returned its finals without an
  error, and one word differed from the reference ("counseled" for "counselled"). No latency or load was measured.
  Evidence: `pdtgct/nemotron-omni-port` branch `experiments/parakeet-split-a40-20261226` at `301f9de6`,
  `experiments/2026-12-26-parakeet-split-a40/`.

The FP16 encoder state that this release stores by default was measured on earlier builds
([FP16 encoder state on an A40](#fp16-encoder-state-on-an-a40)): the service and the GPU tests on `44d0ecf`, and the
comparison of the two storages on `f1b5bf1`. Between those two builds the package code changed in the dtype at which
the encoder capture checks itself and in the precision-policy label of the state page. After `f1b5bf1` it changed
only in the hooks and options through which another plugin's model and session classes reuse this one,
whose defaults are meant to keep this plugin's behaviour, and in the `create_session_factory` change above.

## Owed

On the release core, tier 1 is achieved, tiers 2 and 5 are partly achieved, tier 3 is not met and
tier 4 is inconclusive
([Acceptance tiers on v0.2.0rc2 and the release core](#acceptance-tiers-on-v020rc2-and-the-release-core)).
The tier results of earlier sections ran on the target core (stage 1, `9503e3b878`) or stage 2,
which v0.2.0rc4 does not support, with earlier plugin revisions; they are historical.

- Tiers 2 to 5 on v0.2.0rc4: with frontend v0.5.0rc2 (`1f7a89a`), the current compatibility pin, and
  with the FP16 encoder and its FP16 state. The tier records of v0.2.0rc2 above ran v0.5.0rc1 and FP32.
- Tier 4 at 320 ms: five more blocks (at least ten complete blocks in one run, under the
  high-level design's rule), with transaction graphs off and, separately, on.
- Tier 2 at 560 and 1120 ms, and the synchronous runs that precede the asynchronous arm.
- Tier 3 at 320 ms: the frontend file route's transcripts differ from core's `/v1/realtime`
  transcripts on three of eight clips, in whitespace at an utterance boundary and in two
  punctuation marks at such boundaries. A claim needs either equal transcripts or a comparison
  against the transcript the frontend's own streaming routes deliver (the joined utterance finals),
  fixed before the round. Tier 3 at other chunk sizes and against the offline plugin is not rerun
  on the release core.
- Tier 5 at 80 and 160 ms: the served comparison passed in FP32 with batch-invariant mode off,
  with the compiled `dense-graphed` encoder under the README's serve command; the batch-invariant
  mode, and tier 5's clauses 1 to 6 in each numerical mode (bit-equal step outputs and resident
  state on the qualification workload and on a mixed workload with files in flight, the expected
  fallbacks of uncovered steps, the graph memory and installed-engine checks, the refusal list,
  and the TLA+ models of the asynchronous chain), are not run on the release core; the high-level
  design leaves them to each geometry's own qualification. The earlier
  partial records ran on the target core and the state-pool build
  ([The transaction-graph option under the plain serve command](#the-transaction-graph-option-under-the-plain-serve-command),
  [Transaction graphs, tier 5](#transaction-graphs-tier-5)).
- Served latency with repeats on more than one server per configuration.

## Historical entries

Every entry below is historical. The state-pool entries ran on a state-pool build without #67583, at
plugin revisions before the default graphed arms and the one-lookahead server. The other entries ran
on the earlier integration build of RFC 1 (the superseded #65544 API) and RFC 2. None is a claim
about the current plugin on the target core or on stage 2.

- Historical state-pool build (without #67583): `pdtgct/vllm` `stage1-build-20261113` @ `b7e7a20c26`
  (upstream `main` `cf8fce503c` + vllm#67375 + vllm#67151), precompiled wheel `191e5d5df2` (cu132),
  one NVIDIA A40. Evidence: `pdtgct/nemotron-omni-port`
  `experiments/2026-11-13-two-stage-stage1-a40/`.
- Achieved (historical, state-pool build without #67583, plugin `5acd9d2`), tier 1 (CPU conformance):
  1203 passed, 43 skipped.
- Achieved (historical, state-pool build without #67583; serving at plugin `a850916`, GPU tier at
  `5acd9d2`, which changes only tests since), tier 2 (installed-engine cycle): the GPU tier passed
  (35 passed, 1 skipped), and 5559 LibriSpeech `/v1/realtime` sessions at concurrency 32 each
  reached a final transcript with none failed. Tiers 3 and 4 were not run on that build.

- Historical build: the merge of RFC 1 `persistent-state-primitive-v2` @ `c384f178cd` and RFC 2
  `endpoint-plugin-lifecycle` @ `6b1ce05706` on `pdtgct/vllm` (branch `rfc12-integration-v2` @
  `c7cf80ac45`).
- Achieved (historical, integration build `c7cf80ac45`, plugin revision not recorded), tier 1 (CPU
  conformance): the CPU-tier tests passed, including the request guards of the transcription route
  (run against a core `SpeechToTextParams` that carries the two fields of vllm#67151). The
  frontend-free file route was not run at tier 2 (installed engine).
- Achieved (historical, integration build `c7cf80ac45`, plugin `4e4fd6f` for the GPU tier; the
  unmodified-client runs record no plugin revision), tier 2 (installed-engine cycle), on one A40
  with the Riva frontend at `782dec8`: this repository's GPU tier passed, and unmodified Riva clients
  completed streaming, `Recognize`, Realtime WebSocket and file-route requests, for one session and
  for eight concurrent sessions.
- Partly achieved (historical, integration build `c7cf80ac45`, plugin revision not recorded), tier 3
  (equivalence), same A40: on eight public clips from 20 s to 428 s, the core transcription route
  (sent with `language`) and `Recognize` returned identical transcripts, and the whole-file
  transcript equaled a session at the 1120 ms file cadence. The comparison with the offline plugin
  has not been run on these clips.
- Not met (historical, integration build `c7cf80ac45`, plugin revision not recorded), tier 4 (mixed
  load): with one 293 s file request in flight, eight concurrent streams' p95 final latency rose
  from 0.55 s to 3.64 s, with no preemptions. Run file traffic on a separate server, or keep files
  short, until this is fixed.
- These are exploratory measurements on one GPU, not a qualification run.

## Future roadmap

Owed lists the records due on the release core now. These records wait on a trigger:

- **Tier 4 (mixed load).** On the release core at 320 ms, five blocks gave a pooled p95 ratio of
  1.057 with an upper bound of 1.069, but the rule needs ten. Trigger: a tier 4 round of at least
  ten blocks on the release core. Shape: one tier 4 entry per transaction-graph setting at 320 ms.
- **Stage 2 routes without a record.** gRPC `Recognize` through `transcribe_file` and shutdown with
  open streams have no stage 2 record (the Riva Realtime WebSocket has one from
  [v0.2.0rc2 on an A40](#v020rc2-on-an-a40), and the frontend's file route and mixed concurrent
  traffic one from
  [Acceptance tiers on v0.2.0rc2 and the release core](#acceptance-tiers-on-v020rc2-and-the-release-core)).
  Trigger: a stage
  2 round that covers them. Shape: an entry for that round on a recorded stage 2 commit.
- **Stage 2 records beyond 320 ms.** The historical stage 2 qualification round ran at 320 ms; the
  v0.2.0rc2 round replayed requests at 160 ms only. Trigger: a deployment serves
  a frontend at another chunk size, or tier 4 runs on stage 2. Shape: tier 2 and tier 3 entries for
  the frontend's routes at that chunk size, and a tier 4 entry, on a recorded stage 2 commit.
- **Latency parity with NVIDIA's NIM.** Trigger: tier 4 met on the release core with transaction graphs off
  and on, and a NIM that serves this checkpoint available. Shape: an entry comparing final latency
  and time to the first transcript on one GPU, naming both builds.
- **Transaction graphs at 320, 560 and 1120 ms.** Trigger: their cells are specified (the
  `transaction-graph` design, Deferred 5). Shape: a tier 5 entry per geometry.
- **The state-pool comparison.** Trigger: tier 2 and tier 5 met on the release core. Shape: an
  entry that compares them with the state-pool build's records above, by which RFC 1 retires the
  state pool.
- **Segment-graph memory under batch invariance.** At 80 and 320 ms with chunked prefill on, since
  the shared encoder bank and the default capture sizes, the batch-invariant servers retain 436 to 534 MiB more than the others and hold
  6,427 to 6,513 KV blocks ([Encoder capture sizes on the target core](#encoder-capture-sizes-on-the-target-core)).
  Trigger: a batch-invariant deployment needs that memory. Shape: an entry that measures which
  segment graphs grow under `VLLM_BATCH_INVARIANT=1` and by how much.
- **Warmup peak at 512 rows.** Trigger: a deployment at 512 rows needs more than 3,659 KV blocks.
  Shape: an entry that attributes the 7.91 GiB transient peak the extensible KV cache keeps free.
- **Fallback counts of served transaction-graph runs.** The served runs log fallback lines but no
  shutdown count of cell replays (the D4 driver's runs log one). Trigger: a served
  transaction-graph run whose claim needs its fallback count. Shape: the count, read from the
  server log or the plugin's counters, in that run's entry.
