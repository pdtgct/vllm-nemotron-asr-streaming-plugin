# SPDX-License-Identifier: Apache-2.0
"""A graphed Parakeet Unified engine on the CPU: the hook configuration (core
compiles and captures nothing), the model and its model state, and core's
startup order (``support.txgcap_harness.TxgCoreOrder``) over the fake CUDA
surface (``support.fake_cuda``).

The configuration is built eager on the CPU platform and then turned into the
hook configuration, as ``txgcap_harness.build_on_cpu`` does, because the
CPU platform refuses it. The hook configuration's keys are set on the built
``hf_config``. The graph driver is the stand-in (a replay calls the recorded
function) unless ``driver="fake-cuda"``, which records through the fake
``torch.cuda.CUDAGraph`` (a replay logs only)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from support import model_harness as h
from support import parakeet_harness as ph
from support.fake_cuda import FakeCuda
from support.txg_api import Sizing, sizing_settings
from support.txgcap_harness import (
    TxgCoreOrder,
    follow_state_group_layouts,
    set_cache,
    set_estimate,
    set_scheduler,
)
from vllm_nemotron_asr_streaming.parakeet_unified import graphs


def hook_configuration(vllm_config: Any) -> None:
    """The final configuration as core's hook runner leaves it: eager off,
    both modes NONE (``-cc.mode none -cc.cudagraph_mode none``)."""
    from vllm.config import CompilationMode, CUDAGraphMode

    vllm_config.model_config.enforce_eager = False
    compilation = vllm_config.compilation_config
    compilation.use_breakable_cudagraph = False
    compilation.cudagraph_mode = CUDAGraphMode.NONE
    compilation.mode = CompilationMode.NONE
    compilation.max_cudagraph_capture_size = 0


def build_graphed(
    monkeypatch: Any,
    tmp_path: Any,
    *,
    max_num_seqs: int = 4,
    keys: dict[str, Any] | None = None,
    sizing: str = Sizing.BLOCK_COUNT,
    blocks: int = 8,
    budget: int = 1 << 30,
    estimate: bool = True,
    driver: str = "stand-in",
    backend: Any = "eager",
    capacity: int = 8,
    async_scheduling: bool = False,
) -> SimpleNamespace:
    """The graphed engine. ``keys`` are hf-config keys set on the built
    configuration (``parakeet_execution_arm``, ``captured_geometries``,
    ``encoder_capture_sizes``). The compiled arm compiles with ``backend``
    (``"eager"``: Dynamo's frames, no Inductor)."""
    from vllm_nemotron_asr_streaming.nemotron_asr import model_state_v2  # noqa: F401

    directory = ph.write_parakeet_dir(tmp_path / "parakeet")
    vllm_config = ph.build_vllm_config(directory, max_num_seqs=max_num_seqs)
    # Dynamo cannot run under the fake CUDA claim (it reads CUDA's random
    # state), so the lifecycle tests run the eager-graphed arm; the compiled
    # arm's frames are tested without the claim (``test_graphs_compiled``).
    for key, value in {
        "parakeet_execution_arm": "eager-graphed",
        **(keys or {}),
    }.items():
        setattr(vllm_config.model_config.hf_config, key, value)
    hook_configuration(vllm_config)
    set_scheduler(vllm_config, async_scheduling=async_scheduling)
    settings = (
        sizing_settings(sizing, blocks=blocks)
        if sizing == Sizing.BLOCK_COUNT
        else sizing_settings(sizing, budget=budget)
        if sizing == Sizing.BUDGET
        else sizing_settings(sizing)
    )
    set_cache(vllm_config, **settings)
    set_estimate(monkeypatch, estimate)
    events = h.Events()
    fake = FakeCuda(events).install(monkeypatch)
    torch.manual_seed(0)
    model = ph.build_model(vllm_config)
    model._graphs._backend = backend
    if driver == "fake-cuda":
        model._graphs.driver = graphs.CudaGraphDriver()
    state = h.build_model_state(vllm_config, model)
    runner = follow_state_group_layouts(h.Runner(vllm_config, model, state))
    core = TxgCoreOrder(
        runner, capture_stream=fake.new_stream(name="core-capture"), capacity=capacity
    )
    return SimpleNamespace(
        vllm_config=vllm_config,
        model=model,
        state=state,
        runner=runner,
        config=model.config,
        core=core,
        fake=fake,
        events=events,
        graphs=model._graphs,
        dir=directory,
    )
