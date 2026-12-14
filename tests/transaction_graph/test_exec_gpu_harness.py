# SPDX-License-Identifier: Apache-2.0
"""Structure of the CUDA test harness, checked on CPU.

The ``gpu`` modules run only on a CUDA device, so a missing harness method
would surface only there. These checks read those modules' source and
require every name they use on ``support.txg_gpu`` (the module, ``GpuEnv``
and ``Driver``) to exist. They test the harness, not a spec.

The harness has no file, echo, park or cached-replay machinery: core delivers
every stream unit as a new request, one per step, and the output ring slot is
the only report of a step.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from support import txg_gpu as g

GPU_MODULES = sorted(Path(__file__).parent.glob("test_*_gpu.py"))
ENV_NAMES = {"env", "same_cells"}
DRIVER_NAMES = {"d", "driver"}


def used_attributes(names: set[str]) -> set[tuple[str, str]]:
    found = set()
    for path in GPU_MODULES:
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in names
            ):
                found.add((path.name, node.attr))
    return found


def dummy_env() -> g.GpuEnv:
    model = SimpleNamespace(config=SimpleNamespace())
    return g.GpuEnv(
        vllm_config=None,
        model=model,
        state=None,
        runner=None,
        lookahead=0,
        n=2,
        capacity=6,
    )


def test_gpu_modules_exist():
    assert GPU_MODULES


def test_the_harness_has_no_removed_machinery():
    """No commit sink, file driver or park scheduling remains."""
    for name in ("RecordingSink", "ProxySink", "ProxyReservation"):
        assert not hasattr(g, name), name
    for name in ("add_file", "until_parked", "lockstep", "special", "parked"):
        assert not hasattr(g.Driver, name), name


@pytest.mark.parametrize("module", GPU_MODULES, ids=lambda p: p.name)
def test_every_module_level_harness_name_exists(module):
    for node in ast.walk(ast.parse(module.read_text())):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "g"
        ):
            assert hasattr(g, node.attr), f"{module.name}: txg_gpu.{node.attr}"


def test_every_environment_attribute_exists():
    env = dummy_env()
    for module, attr in sorted(used_attributes(ENV_NAMES)):
        assert hasattr(type(env), attr) or attr in vars(env), f"{module}: GpuEnv.{attr}"


def test_every_driver_attribute_exists():
    driver = g.Driver(dummy_env())
    for module, attr in sorted(used_attributes(DRIVER_NAMES)):
        assert hasattr(type(driver), attr) or attr in vars(driver), (
            f"{module}: Driver.{attr}"
        )


def test_methods_the_tests_call_are_methods():
    for name in (
        "compare",
        "spy_replays",
        "silent",
        "option_off",
        "shutdown",
        "counters",
    ):
        assert callable(getattr(g.GpuEnv, name, None)), name
    for name in ("step", "run", "add_stream"):
        assert callable(getattr(g.Driver, name, None)), name
