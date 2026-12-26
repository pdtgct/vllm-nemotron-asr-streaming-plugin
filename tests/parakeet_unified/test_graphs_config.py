# SPDX-License-Identifier: Apache-2.0
"""OR-9b: the graphed configuration and its capture lifecycle on the CPU.

The runner accepted and refused as the design states (G-1, section 2); the
arena, workspace and pinned buffers sized as section 3 states; the capture
order, the inventory and fit checks; the graph-memory handling (a required
profiling capture that did not run, a serving capture that exceeds its
profiling capture, and the paths where none is required). Core's startup runs
over the fake CUDA surface (``support.parakeet_graph_env``)."""

from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from support import model_harness as h  # noqa: E402
from support import parakeet_harness as ph  # noqa: E402
from support.fake_cuda import set_cuda_platform  # noqa: E402
from support.parakeet_graph_env import build_graphed, hook_configuration  # noqa: E402
from support.txg_api import Sizing  # noqa: E402

from vllm_nemotron_asr_streaming.nemotron_asr import model_state_v2  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified import graphs  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (  # noqa: E402
    GEOMETRY_TABLE,
)
from vllm_nemotron_asr_streaming.parakeet_unified.streaming_config import (  # noqa: E402
    ParakeetUnifiedStreamingConfig,
)

pytestmark = pytest.mark.engine

NARROW = GEOMETRY_TABLE.index((70, 1, 1))
WIDE = GEOMETRY_TABLE.index((70, 2, 2))
KEYS = {"captured_geometries": [NARROW, WIDE]}


def _config(tmp_path, monkeypatch, *, keys=None, cuda=True):
    """The hook configuration over the CPU platform with ``keys`` set."""
    directory = ph.write_parakeet_dir(tmp_path / "parakeet")
    vllm_config = ph.build_vllm_config(directory, max_num_seqs=4)
    for key, value in (keys or {}).items():
        setattr(vllm_config.model_config.hf_config, key, value)
    hook_configuration(vllm_config)
    set_cuda_platform(monkeypatch, cuda)
    return vllm_config


def _refusal(vllm_config) -> str:
    with pytest.raises(ValueError) as error:
        ParakeetUnifiedStreamingConfig.verify_and_update_config(vllm_config)
    return str(error.value)


# ---------------------------------------------------------------- the runner


def test_the_hook_configuration_is_accepted(tmp_path, monkeypatch):
    for keys in (
        None,
        {"parakeet_execution_arm": "compiled-graphed"},
        {"parakeet_execution_arm": "eager-graphed"},
        {"captured_geometries": [NARROW, WIDE], "encoder_capture_sizes": "exact"},
    ):
        vllm_config = _config(tmp_path / str(len(str(keys))), monkeypatch, keys=keys)
        ParakeetUnifiedStreamingConfig.verify_and_update_config(vllm_config)
        hf = vllm_config.model_config.hf_config
        from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
            serving_errors,
        )

        assert serving_errors(hf, enforce_eager=False) == []


def test_the_default_arm_is_compiled_and_the_default_geometry_is_captured(
    tmp_path, monkeypatch
):
    vllm_config = _config(tmp_path, monkeypatch)
    model = ph.build_model(vllm_config)
    default = model.config.default_geometry_index()
    assert model._graphs.arm == graphs.ARM_COMPILED
    assert model._graphs.captured == (default,)
    assert model._graphs.sizes[-1] == 4
    state = h.build_model_state(vllm_config, model)
    assert state.needs_cudagraph_capture() is True


def test_enforce_eager_builds_no_graphs(tmp_path):
    model = ph.build_model(
        ph.build_vllm_config(ph.write_parakeet_dir(tmp_path / "p"), max_num_seqs=4)
    )
    assert model._graphs.arm is None and not model._graphs.graphed


@pytest.mark.parametrize(
    "change, text",
    [
        (lambda c, v: setattr(c, "cudagraph_mode", v.FULL), "cudagraph_mode FULL"),
        (
            lambda c, v: setattr(c, "mode", v.STOCK),
            "STOCK_TORCH_COMPILE is not supported",
        ),
    ],
)
def test_core_graphs_and_compilation_are_refused(tmp_path, monkeypatch, change, text):
    from vllm.config import CompilationMode, CUDAGraphMode

    values = type(
        "V",
        (),
        {"FULL": CUDAGraphMode.FULL, "STOCK": CompilationMode.STOCK_TORCH_COMPILE},
    )
    vllm_config = _config(tmp_path, monkeypatch)
    change(vllm_config.compilation_config, values)
    assert text in _refusal(vllm_config)


def test_a_platform_without_cuda_is_refused(tmp_path, monkeypatch):
    vllm_config = _config(tmp_path, monkeypatch, cuda=False)
    assert "CUDA platform" in _refusal(vllm_config)


def test_cache_aware_graph_keys_stay_refused(tmp_path, monkeypatch):
    vllm_config = _config(
        tmp_path, monkeypatch, keys={"encoder_execution_arm": "dense-graphed"}
    )
    assert "encoder_execution_arm is not supported" in _refusal(vllm_config)


@pytest.mark.parametrize(
    "key, value, text",
    [
        ("parakeet_execution_arm", "turbo", "parakeet_execution_arm"),
        ("captured_geometries", [], "captured_geometries"),
        ("captured_geometries", [3, 3], "captured_geometries"),
        ("captured_geometries", [len(GEOMETRY_TABLE)], "captured_geometries"),
        ("captured_geometries", [True], "captured_geometries"),
        ("captured_geometries", 3, "captured_geometries"),
        ("encoder_capture_sizes", "some", "encoder_capture_sizes"),
    ],
)
def test_malformed_graph_keys_are_refused(key, value, text):
    from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (
        ParakeetUnifiedServingConfig,
        graph_errors,
    )

    config = ParakeetUnifiedServingConfig()
    setattr(config, key, value)
    errors = graph_errors(config, enforce_eager=False)
    assert errors and any(text in e for e in errors), errors


@pytest.mark.parametrize(
    "key, value",
    [
        ("parakeet_execution_arm", "eager-graphed"),
        ("captured_geometries", [WIDE]),
        ("encoder_capture_sizes", "exact"),
    ],
)
def test_graph_keys_are_refused_under_enforce_eager(tmp_path, key, value):
    with pytest.raises(ValueError, match=f"{key} has no effect under --enforce-eager"):
        ph.build_vllm_config(
            ph.write_parakeet_dir(tmp_path / "p"), overrides={key: value}
        )


# --------------------------------------------------------------- the sizes


def test_buffers_are_sized_as_the_design_states(tmp_path, monkeypatch):
    env = build_graphed(
        monkeypatch, tmp_path, keys=KEYS, async_scheduling=True, max_num_seqs=4
    )
    env.core.prepare()
    sizes = env.graphs.sizes_report()
    p, n_max, groups = 4, 4, len(GEOMETRY_TABLE)
    assert groups == 24
    assert sizes["samples"] == 33_280 and sizes["carrier"] == 33_287
    assert sizes["window"] == 122_880 and sizes["labels"] == 270
    assert env.graphs.dims.bound == 271
    assert sizes["rows"] == p and sizes["group_rows"] == n_max
    assert sizes["workspace_rows"] == p + n_max
    assert sizes["arena_values"] == 9 * p + 2 * groups * n_max
    # B + 1 pinned host copies of the arena for B batches in flight
    assert env.vllm_config.max_concurrent_batches == 2
    assert sizes["pinned_buffers"] == 3
    assert sizes["pinned_bytes"] == 3 * sizes["arena_values"] * 8
    buf = env.graphs.buf
    assert tuple(buf.window.shape) == (p + n_max, 122_880)
    assert tuple(buf.in_carrier.shape) == (n_max, 33_287)
    assert tuple(buf.out_labels.shape) == (p, 271)
    assert tuple(buf.labels.shape) == (p + n_max, 270)
    assert tuple(buf.stamps.shape) == (groups, 3)
    # the profile step ran through the group and commit functions
    assert env.model.profile_shape["geometry"] == (70, 13, 13)
    assert not buf.live.any() and not buf.in_live.any()


def test_the_synchronous_engine_has_two_pinned_copies(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.prepare()
    assert env.graphs.sizes_report()["pinned_buffers"] == 2


def test_an_arm_and_a_runner_that_disagree_are_refused(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    with pytest.raises(RuntimeError, match="graphs_by_core=False"):
        env.model.prepare_execution_memory_hook(
            torch.device("cpu"), graphs_by_core=False
        )


# ------------------------------------------------------------ the lifecycle


def _inventory(env):
    return {(g, n) for g in (NARROW, WIDE) for n in (1, 2, 4)} | {
        ("commit", n) for n in (1, 2, 4)
    }


def test_startup_captures_every_cell_and_post_warmup_verifies_them(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.startup(warmup=True)
    assert set(env.graphs._cells) == _inventory(env)
    messages = [r.getMessage() for r in caplog.records]
    assert any("profiling capture captured 9 cells" in m for m in messages)
    assert any("serving capture captured 9 cells" in m for m in messages)
    assert env.graphs.expected_cells() == _inventory(env)
    env.core.shutdown()
    assert env.graphs._cells == {} and env.graphs.buf is None


def test_cells_are_captured_largest_size_first(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    seen = []
    capture_cell = env.graphs._capture_cell

    def recording(key, *args, **kwargs):
        seen.append(key)
        return capture_cell(key, *args, **kwargs)

    env.graphs._capture_cell = recording
    env.core.startup()
    serving = seen[len(seen) // 2 :]
    assert [k[1] for k in serving] == [4, 4, 4, 2, 2, 2, 1, 1, 1]


def test_the_profiling_capture_is_released_by_clear_cudagraphs(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.prepare()
    env.core.bind_profiling()
    env.core.profiling_capture()
    assert len(env.graphs._cells) == 9
    assert env.graphs._margin is not None
    env.core.clear()
    assert env.graphs._cells == {} and env.graphs._margin is None
    assert env.graphs._profiling_figures is not None


def test_capture_order_refusals(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.startup()
    with pytest.raises(RuntimeError, match="serving capture after a serving capture"):
        env.core.serving_capture()
    with pytest.raises(RuntimeError, match="profiling capture after a serving capture"):
        env.core.profiling_capture()
    assert set(env.graphs._cells) == _inventory(env)  # refused calls captured nothing


def test_a_capture_while_the_profiling_graphs_exist_is_refused(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.prepare()
    env.core.bind_profiling()
    env.core.profiling_capture()
    with pytest.raises(RuntimeError, match="profiling capture's graphs exist"):
        env.core.serving_capture()


def test_a_failed_capture_discards_every_cell_and_ends_the_engine(
    tmp_path, monkeypatch
):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS, driver="fake-cuda")
    env.fake.fail["capture"] = 11  # a cell of the serving capture
    with pytest.raises(RuntimeError) as error:
        env.core.startup()
    message = str(error.value)
    assert "capture of the cell" in message and "--enforce-eager" in message
    assert env.graphs._cells == {} and env.graphs._serving_layout is None
    names = env.fake.names()
    assert names[-1] == "cuda.stream.synchronize" or "cuda.stream.synchronize" in names
    # the attempt counts, so a second serving capture is refused
    with pytest.raises(RuntimeError, match="after a serving capture was attempted"):
        env.core.serving_capture()


def test_a_function_that_stores_to_block_zero_fails_the_capture(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    real = graphs.group_call

    def storing(core, geometry, index, pools, buf, n, **kwargs):
        real(core, geometry, index, pools, buf, n, **kwargs)
        pools["counters"][0, 0] += 1

    monkeypatch.setattr(graphs, "group_call", storing)
    with pytest.raises(RuntimeError, match="block 0 .*changed"):
        env.core.startup()
    assert env.graphs._cells == {}


def test_a_missing_cell_fails_post_warmup(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.startup(verify=False)
    del env.graphs._cells[(WIDE, 2)]
    with pytest.raises(RuntimeError, match=rf"missing .*\({WIDE}, 2\)"):
        env.core.post_warmup()


def test_post_warmup_before_the_serving_capture_is_refused(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.prepare()
    env.core.bind_serving()
    with pytest.raises(RuntimeError, match="before core's serving capture"):
        env.core.post_warmup()


def test_pool_views_that_no_longer_fit_fail_post_warmup(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.startup(verify=False)
    env.core.rebind_views()  # another address
    with pytest.raises(RuntimeError, match="no longer fit"):
        env.core.post_warmup()


def test_pool_views_of_fewer_pages_at_the_same_address_fit(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.startup()
    pools = env.model._persistent_state_layer.component_pools
    env.graphs.check_fit(pools)
    narrower = {name: view[:-1] for name, view in pools.items()}
    env.graphs.check_fit(narrower)  # no more pages than captured: fits
    other = env.core.bindings()
    env.model._persistent_state_layer.bind_kv_cache(h.core_bindings(other).tensor)
    with pytest.raises(graphs.GraphError, match="do not fit"):
        env.graphs.check_fit(env.model._persistent_state_layer.component_pools)


# ---------------------------------------------------------- graph memory


def test_a_required_profiling_capture_that_did_not_run_refuses_the_serving_capture(
    tmp_path, monkeypatch
):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS, sizing=Sizing.PROFILED)
    assert env.core.estimate_runs()
    with pytest.raises(RuntimeError, match="although one was required"):
        env.core.startup(profiling=False)
    assert env.graphs._cells == {} and not env.graphs._serving_attempted


def test_a_serving_capture_that_exceeds_the_profiling_capture_is_refused(
    tmp_path, monkeypatch
):
    env = build_graphed(
        monkeypatch, tmp_path, keys=KEYS, sizing=Sizing.PROFILED, driver="fake-cuda"
    )
    env.core.prepare()
    env.core.bind_profiling()
    env.core.profiling_capture()
    env.core.clear()
    env.core.bind_serving()
    # each serving cell retains more than before, by more than the margin
    env.fake.capture_cost += env.fake.margin_bytes // 9 + (1 << 20)
    with pytest.raises(RuntimeError, match="retains more graph memory") as error:
        env.core.serving_capture()
    assert "excess" in str(error.value) and "--kv-cache-memory-bytes" in str(
        error.value
    )
    assert env.graphs._cells == {} and env.graphs._margin is None


def test_a_serving_capture_within_the_profiling_capture_passes(tmp_path, monkeypatch):
    env = build_graphed(
        monkeypatch, tmp_path, keys=KEYS, sizing=Sizing.PROFILED, driver="fake-cuda"
    )
    env.core.startup()
    assert len(env.graphs._cells) == 9
    assert env.graphs._profiling_figures["margin_bytes"] > 0


def test_a_fixed_budget_needs_no_profiling_capture_and_warns(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    env = build_graphed(
        monkeypatch, tmp_path, keys=KEYS, sizing=Sizing.BUDGET, driver="fake-cuda"
    )
    assert not env.core.estimate_runs()
    env.core.startup()
    assert env.graphs._profiling_figures is None
    warned = [
        r for r in caplog.records if "not charged to the budget" in r.getMessage()
    ]
    assert warned and warned[0].levelno == logging.WARNING
    assert "retains" in warned[0].getMessage()


def test_the_extensible_kv_cache_measures_and_logs_the_serving_total(
    tmp_path, monkeypatch, caplog
):
    caplog.set_level(logging.INFO)
    env = build_graphed(
        monkeypatch, tmp_path, keys=KEYS, sizing=Sizing.EXTENSIBLE, driver="fake-cuda"
    )
    env.core.startup()
    infos = [
        r.getMessage()
        for r in caplog.records
        if "core sizes the KV cache from the device memory left" in r.getMessage()
    ]
    assert infos
    # core's extension binds views of the serving pool's final page count: they
    # fit the views the cells were captured against
    env.graphs.check_fit(env.model._persistent_state_layer.component_pools)


def test_a_wake_that_recaptures_is_refused_until_restart(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    env.core.startup()
    with pytest.raises(RuntimeError, match="recapture over live state pools"):
        env.state.clear_cudagraphs()
        env.core.serving_capture()


def test_the_model_state_forwards_core_s_hooks(tmp_path, monkeypatch):
    env = build_graphed(monkeypatch, tmp_path, keys=KEYS)
    assert isinstance(env.state, model_state_v2.NemotronASRModelState)
    assert env.state.needs_cudagraph_capture() is True
    env.core.startup(warmup=True)
    env.core.shutdown()
    env.core.shutdown()  # tolerates a second shutdown
