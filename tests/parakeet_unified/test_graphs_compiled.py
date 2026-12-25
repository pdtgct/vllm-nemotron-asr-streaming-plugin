# SPDX-License-Identifier: Apache-2.0
"""The compiled arm's encoder frames on the CPU: one single-row frame and one
row-dynamic frame per captured geometry, no compilation after the seal, and
outputs equal to the eager arm's. Dynamo compiles with its ``eager`` backend
here (the frames, no Inductor); Inductor runs only on the GPU."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from parakeet_unified.test_buffered_units import _model  # noqa: E402
from support import parakeet_graph_rig as R  # noqa: E402

from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified import (  # noqa: E402
    compiled_encoder as C,
)
from vllm_nemotron_asr_streaming.parakeet_unified import graphs  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (  # noqa: E402
    GEOMETRY_TABLE,
)

pytestmark = pytest.mark.engine

NARROW = GEOMETRY_TABLE.index((70, 1, 1))
WIDE = GEOMETRY_TABLE.index((70, 2, 2))
G = {i: B.Geometry(*GEOMETRY_TABLE[i]) for i in (NARROW, WIDE)}


@pytest.fixture(autouse=True)
def fresh_dynamo():
    """Dynamo caps the compilations of one code object per process; every
    test starts from an empty cache."""
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.fixture(scope="module")
def model():
    return _model()


def _rows(geometry: int, n: int, *, first: bool, seed: int) -> list[R.Row]:
    count = G[geometry].first_call_samples if first else G[geometry].chunk_samples
    gen = torch.Generator().manual_seed(seed)
    return [
        R.Row(f"r{i}", i + 1, geometry, torch.randn(count, generator=gen) * 0.1)
        for i in range(n)
    ]


def test_each_geometry_compiles_a_singleton_and_a_dynamic_frame(model):
    rig = R.Rig(
        model,
        captured=(NARROW, WIDE),
        arm=graphs.ARM_COMPILED,
        backend="eager",
    )
    assert set(rig.graphs._encoders) == {NARROW, WIDE}
    for encoder in rig.graphs._encoders.values():
        assert sorted(encoder.frames) == ["dynamic", "singleton"]
        encoder.verify()


def test_one_row_serving_needs_only_the_singleton_frame(model):
    rig = R.Rig(
        model,
        rows=1,
        sizes=(1,),
        captured=(NARROW,),
        arm=graphs.ARM_COMPILED,
        backend="eager",
    )
    (encoder,) = rig.graphs._encoders.values()
    assert encoder.frames == ["singleton"]
    encoder.verify()


def test_a_compilation_after_the_seal_raises(model):
    rig = R.Rig(
        model,
        captured=(NARROW,),
        arm=graphs.ARM_COMPILED,
        backend="eager",
    )
    (encoder,) = rig.graphs._encoders.values()
    encoder.seal()
    window = G[NARROW].window_samples
    wave = torch.zeros(2, window)
    feats, lengths = model.featurizer(wave, torch.full((2,), window))
    # Dynamo wraps the backend's refusal; the refusal's text is kept
    with pytest.raises(Exception, match="after the frames were sealed") as error:
        # two rows were never warmed: a recompilation of the dynamic frame
        encoder._dynamic(feats[:, :, :-1].contiguous(), lengths)
    assert "RecompilationError" in str(error.value)


def test_verify_names_a_missing_frame():
    encoder = object.__new__(C.CompiledEncoder)
    encoder._context = (70, 1, 1)
    encoder._max_rows = 4
    encoder.frames = ["singleton"]
    with pytest.raises(ValueError, match="expected .*dynamic.*TORCHDYNAMO_DISABLE"):
        encoder.verify()


def test_the_compiled_arm_equals_the_eager_arm(model):
    rig = R.Rig(
        model,
        captured=(NARROW, WIDE),
        arm=graphs.ARM_COMPILED,
        backend="eager",
    )
    rig.install_cells()
    for n in (1, 3):
        for geometry in (NARROW, WIDE):
            out = rig.step(_rows(geometry, n, first=True, seed=n))
            R.assert_outputs_equal(out)
    out = rig.step(_rows(NARROW, 2, first=False, seed=9))
    R.assert_outputs_equal(out)
    rig.assert_pages_equal()
