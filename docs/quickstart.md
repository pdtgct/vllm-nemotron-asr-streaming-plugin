# Quick start

This page installs `vllm-nemotron-asr-streaming` v0.2.0rc4 on the release core (the versions table below), serves
[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
from one `vllm serve` process, and checks that the server answers. Without a frontend, the plugin
runs alone: core's `/v1/realtime` serves live streams directly. The model
refuses core's `POST /v1/audio/transcriptions` on every core
([manual, Limits](manual.md#limits-and-the-support-boundary)).

The plugin pairs with the Riva frontend v0.5.0rc2, whose streaming routes use this plugin's
session factory. Tier 1 (CPU) passed for this pair on the release core
([evidence](evidence.md#v020rc4-with-frontend-v050rc2)). The earlier release-core records below ran with v0.5.0rc1, which has the
same session protocol: the factory was qualified for v0.2.0rc1 with v0.5.0rc1 by tier 1
([evidence](evidence.md#tier-1-on-plugin-v020rc1-with-frontend-v050rc1)), and tier 1 passed again
for v0.2.0rc2 and v0.2.0rc3 with v0.5.0rc1 on the release core
([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core); [evidence](evidence.md#v020rc3-on-an-a40)). Two A40 rounds ran
v0.2.0rc2 with v0.5.0rc1 on the release core
([evidence](evidence.md#v020rc2-on-an-a40); [evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). The earlier qualification's GPU round is the
historical one, of plugin `5f1ca15` with v0.4.0b4 on stage 2 build `bd06e77e05` through gRPC
`StreamingRecognize`. That round also exercised gRPC `Recognize`, which then used the frontend's
file path to core's transcription service; `Recognize` now runs through the session factory's
`transcribe_file`
([manual, Builds and compatibility](manual.md#builds-and-compatibility)). This page does not
install the frontend.

The [user manual](manual.md) covers every setting, the clients, operations and troubleshooting.

## What has been measured

On the target core, tier 2's serving checks passed for this page's serve command at every chunk
size with `--max-num-seqs 64` on one A40 at FP32
([evidence](evidence.md#second-round-split-limit-and-plain-default)), with the `eager-graphed`
encoder (the default before v0.2.0rc2) and chunked prefill on; this install selects the
`dense-graphed` encoder, whose release-core records are
[Acceptance tiers on v0.2.0rc2 and the release core](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core). The historical target-core runs above, and every record in the
evidence document that names the target core, were measured on the earlier stage 1 build `9503e3b878` with
earlier development revisions of the plugin (the split-limit round, for example, ran `4dbbc2c`), not on the release build; each record in the
[evidence document](evidence.md) names its own plugin revision, and none of these GPU measurements ran
v0.2.0rc2. Two A40 rounds ran v0.2.0rc2's code on the release core
([evidence](evidence.md#v020rc2-on-an-a40); [evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)).
Three A40 rounds on 2026-12-23 and 2026-12-24 (UTC) ran
v0.2.0rc3's package code or, in the first, that code before one startup-check change ([evidence](evidence.md#v020rc3-on-an-a40)):
they compared the FP16 encoder with FP32 and tested isolation, recovery and starts, and ran no GPU acceptance
tier. Three later A40 rounds ran builds with the FP16 encoder state that v0.2.0rc4 stores by default
([evidence](evidence.md#fp16-encoder-state-on-an-a40)), again with no acceptance tier. v0.2.0rc4's own record is
[v0.2.0rc4 with frontend `v0.5.0rc2`](evidence.md#v020rc4-with-frontend-v050rc2).
Tier 1 for v0.2.0rc1 with frontend `v0.5.0rc1` is a CPU
record in the same document.
An earlier release, `v0.1.0b2`, ran on the
earlier state-pool build, where it partly met tier 2, the installed-engine acceptance tier, on one
NVIDIA A40 at FP32 at 320 ms in the hook configuration
([evidence](evidence.md#tier-2-on-the-state-pool-build)). `v0.1.0b2` requires the earlier state-pool
build and does not run on the release core. The current release, plugin `v0.2.0rc4`, requires the
release core, `pdtgct/vllm` `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` (branch
`stage2-d4-token-values-20261214`: RFC 1 persistent state, input-driven streams (D4), `token_values`
([vllm#74077](https://github.com/vllm-project/vllm/pull/74077)) and RFC 2), and no other RFC 1
build
([high-level design, Constraints](high-level-design.md#constraints)).

The install and serve commands below have not been run as written. The
[evidence document](evidence.md) records the runs that were.

## Versions

| Component | Repository | Revision |
| --- | --- | --- |
| This plugin | `pdtgct/vllm-nemotron-asr-streaming-plugin` | tag `v0.2.0rc4` (release `v0.2.0rc4`) |
| vLLM, the release core | `pdtgct/vllm`, branch `stage2-d4-token-values-20261214` | `fab1cba8362a36f888c1fccd2c4e9f6c5b881782` |
| vLLM, stage 1 (the earlier target core, where most recorded measurements ran) | `pdtgct/vllm`, branch `pstate-impl-20261122` | `9503e3b878f3b0c8e2ce4a308721971bbd524a91` |

No released vLLM provides the interfaces the plugin needs. The release core and the earlier stage 1
core are each upstream vLLM `main` at `842f74fa8dff2c6792bd68b021c92d8fbf2b93bc` with the RFC 1 and
RFC 2 changes on top. Neither changes compiled code or requirements, so each installs over the
precompiled wheel of that upstream commit.

## Requirements

- One NVIDIA GPU with a driver that supports CUDA 13.2. The release core pins torch `2.14.0`; the
  commands below select vLLM's precompiled wheel variant `cu132`, which the A40 rounds ran with
  this commit. No record executes this page's commands verbatim.
- Python 3.11 or 3.12.
- Network access to GitHub and Hugging Face.

## Install

Use a fresh virtual environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

git clone --branch stage2-d4-token-values-20261214 --single-branch https://github.com/pdtgct/vllm.git
cd vllm
git checkout fab1cba8362a36f888c1fccd2c4e9f6c5b881782
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=842f74fa8dff2c6792bd68b021c92d8fbf2b93bc \
VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 \
    pip install -e .
cd ..

pip install "git+https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin.git@v0.2.0rc4"
```

`VLLM_PRECOMPILED_WHEEL_COMMIT` must be the full 40-character commit. Do not install
`vllm-riva-frontend-dev` into a serving environment; it is the frontend's test suite.

## Serve

```bash
vllm serve nvidia/nemotron-3.5-asr-streaming-0.6b \
    --dtype float32 \
    --config-format nemotron_asr_streaming \
    --tokenizer-mode nemotron_asr_streaming \
    --max-num-seqs 64 \
    --max-model-len 77000
```

This is the README's serve command. It sets no runner flag and no scheduling flag. On the release
core, an unset runner flag resolves to the hook configuration for this model, so core captures the
model's segment graphs through vllm#67583's capture hook, and an unset `--async-scheduling` means
asynchronous scheduling. On the earlier target core `9503e3b878`, tier 2's serving checks passed
for this command with `--max-num-seqs 64` on one A40 at every chunk size, with the
`eager-graphed` encoder (the default before v0.2.0rc2) and chunked prefill on
([evidence](evidence.md#second-round-split-limit-and-plain-default)). On the release core this
command selects the `dense-graphed` encoder and chunked prefill is off; on that configuration
tier 2's serving checks passed at 80, 160 and 320 ms, and tier 4 (mixed load) at 320 ms is
inconclusive with five of the ten blocks its rule needs ([evidence](evidence.md#acceptance-tiers-on-v020rc2-and-the-release-core)). The command serves the checkpoint's default lookahead: 3 (320 ms) on the
published card.

To run the reference configuration instead, add `--enforce-eager --no-async-scheduling`. The model
then captures its own segment graphs on core's memory-profiling step
([manual, Runner configuration](manual.md#runner-configuration)).

If `VLLM_PLUGINS` is set, it must include `nemotron_asr_streaming`.

Check the server with `/health` and `/v1/models` (the release core carries RFC 2, which also adds
`/ready`):

```bash
curl -sf localhost:8000/health && echo healthy
curl -s localhost:8000/v1/models
```

`/v1/models` lists `nvidia/nemotron-3.5-asr-streaming-0.6b`. Then stream a 16 kHz mono PCM16 WAV
file to `/v1/realtime` with the release core's example client
[`openai_realtime_client.py`](https://github.com/pdtgct/vllm/blob/fab1cba8362a36f888c1fccd2c4e9f6c5b881782/examples/speech_to_text/realtime/openai_realtime_client.py).
Run it in the vLLM environment, from the directory that holds the `vllm` checkout of the
installation step:

```bash
python vllm/examples/speech_to_text/realtime/openai_realtime_client.py --model nvidia/nemotron-3.5-asr-streaming-0.6b --audio_path sample.wav
```

The example reads the file through vLLM's `load_audio`, which needs the packages of vLLM's
`audio` extra, such as `soundfile` or `av` (FFmpeg). If they are not installed, use the manual's
client ([Clients](manual.md#core-v1realtime)) instead, which needs only `websockets`.

The client prints the transcript as `transcription.delta` events arrive and the whole transcript
from `transcription.done`. The [manual's Clients section](manual.md#core-v1realtime) gives the
event sequence and a client that needs only `websockets`.

## Next

- [Serving configurations](manual.md#serving-configurations): lookahead, `--max-model-len`,
  `--max-num-seqs`, graph memory and transaction graphs.
- [Clients](manual.md#clients): realtime examples, and file transcription through a frontend.
- [Troubleshooting](manual.md#troubleshooting): what each startup refusal means.
- [Parakeet Unified quick start](https://github.com/pdtgct/vllm-parakeet-unified-plugin/blob/main/docs/quickstart.md):
  serve NVIDIA's buffered streaming model on the same vLLM build.

## Future roadmap

- **A measured quick start.** Tier 2's serving checks ran this page's serve flags on the earlier target core, and the v0.2.0rc2 round ran its engine arguments on the release core, but no record
  runs the page's install commands as written. Trigger: an evidence record of this page's install
  and serve commands. Shape: the evidence document records them, and this page links it.
- **A frontend step.** This page installs no frontend. Trigger: a measured install of the release
  core and frontend v0.5.0rc2, as the [manual's Stage 2 section](manual.md#stage-2-the-frontends-routes)
  gives it. Shape: an optional step installs the frontend and checks a streaming route.
