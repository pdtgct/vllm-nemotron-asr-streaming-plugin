# Quick start

This page installs `vllm-nemotron-asr-streaming` on the stage 1 build, the target core, serves
[`nvidia/nemotron-3.5-asr-streaming-0.6b`](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
from one `vllm serve` process, and checks that the server answers. Stage 1 runs the plugin alone:
core's `/v1/realtime` and `POST /v1/audio/transcriptions` serve requests directly.

Stage 2 adds the Riva frontend, whose streaming routes use this plugin's session factory. The
factory is qualified by tier 1 and by an A40 round on stage 2 build `bd06e77e05` through gRPC
`StreamingRecognize`. The round also exercised gRPC `Recognize`, which uses the frontend's file
path to core's transcription service
([manual, Builds and compatibility](manual.md#builds-and-compatibility)). This page does not
install the frontend.

The [user manual](manual.md) covers every setting, the clients, operations and troubleshooting.

## What has been measured

On the target core, tier 2's serving checks pass for this page's serve command at every chunk size
with `--max-num-seqs 64` on one A40 at FP32
([evidence](evidence.md#second-round-split-limit-and-plain-default)). The last release, `v0.1.0b2`, ran on the
earlier state-pool build, where it partly met tier 2, the installed-engine acceptance tier, on one
NVIDIA A40 at FP32 at 320 ms in the hook configuration
([evidence](evidence.md#tier-2-on-the-state-pool-build)). `v0.1.0b2` requires the earlier state-pool
build and does not run on the target core. The plugin at commit
`5f1ca15d28b71a159aeef795b9703dca90e4437e` (branch `feat/core-graphs-20261123`, unreleased) requires the target core and no other RFC 1
build
([high-level design, Constraints](high-level-design.md#constraints)).

The install and serve commands below have not been run as written. The
[evidence document](evidence.md) records the runs that were.

## Versions

| Component | Repository | Revision |
| --- | --- | --- |
| This plugin | `pdtgct/vllm-nemotron-asr-streaming-plugin` | `5f1ca15d28b71a159aeef795b9703dca90e4437e` (branch `feat/core-graphs-20261123`, unreleased) |
| vLLM, stage 1 (the target core) | `pdtgct/vllm`, branch `pstate-impl-20261122` | `9503e3b878f3b0c8e2ce4a308721971bbd524a91` |

No released vLLM provides the interfaces the plugin needs. The target core is upstream vLLM `main`
at `842f74fa8dff2c6792bd68b021c92d8fbf2b93bc` with RFC 1's state layer, vllm#67583's model-state
hooks and the state-group layout accessor on top. It changes no compiled code, so it installs over
the precompiled wheel of that upstream commit.

## Requirements

- One NVIDIA GPU with a driver that supports CUDA 13.2. The target core pins torch `2.14.0`; the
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

git clone --branch pstate-impl-20261122 --single-branch https://github.com/pdtgct/vllm.git
cd vllm
git checkout 9503e3b878f3b0c8e2ce4a308721971bbd524a91
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=842f74fa8dff2c6792bd68b021c92d8fbf2b93bc \
VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 \
    pip install -e .
cd ..

pip install "git+https://github.com/pdtgct/vllm-nemotron-asr-streaming-plugin.git@5f1ca15d28b71a159aeef795b9703dca90e4437e"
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

This is the README's serve command. It sets no runner flag and no scheduling flag. On the target
core, an unset runner flag resolves to the hook configuration for this model, so core captures the
model's segment graphs through vllm#67583's capture hook, and an unset `--async-scheduling` means
asynchronous scheduling. Tier 2's serving checks pass for it with `--max-num-seqs 64` on one A40 at
every chunk size ([evidence](evidence.md#second-round-split-limit-and-plain-default)); no latency
tier has qualified. The command serves the checkpoint's default lookahead: 3 (320 ms) on the
published card.

To run the reference configuration instead, add `--enforce-eager --no-async-scheduling`. The model
then captures its own segment graphs on core's memory-profiling step
([manual, Runner configuration](manual.md#runner-configuration)).

If `VLLM_PLUGINS` is set, it must include `nemotron_asr_streaming`.

Check the server. The target core has no `/ready` route; use `/health` and `/v1/models`:

```bash
curl -sf localhost:8000/health && echo healthy
curl -s localhost:8000/v1/models
```

`/v1/models` lists `nvidia/nemotron-3.5-asr-streaming-0.6b`. Then transcribe a 16 kHz mono PCM16
WAV file:

```bash
curl -s localhost:8000/v1/audio/transcriptions \
    -F model=nvidia/nemotron-3.5-asr-streaming-0.6b \
    -F file=@sample.wav
```

The response is JSON with the transcript in `text`.

## Next

- [Serving configurations](manual.md#serving-configurations): lookahead, `--max-model-len`,
  `--max-num-seqs`, graph memory and transaction graphs.
- [Clients](manual.md#clients): realtime and file transcription examples.
- [Troubleshooting](manual.md#troubleshooting): what each startup refusal means.

## Future roadmap

- **A measured quick start.** Tier 2's serving checks ran this page's serve flags on the target core, but no record
  runs the page's install commands as written. Trigger: an evidence record of this page's install
  and serve commands. Shape: the evidence document records them, and this page links it.
- **Stage 2.** This page installs no frontend. Trigger: a measured install of the stage 2 build
  and the frontend, as the [manual's Stage 2 section](manual.md#stage-2-the-frontends-routes)
  gives it. Shape: an optional step installs the stage 2 build and the frontend and checks a
  streaming route.
