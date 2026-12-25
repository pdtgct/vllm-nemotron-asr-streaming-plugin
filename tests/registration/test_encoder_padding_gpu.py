# SPDX-License-Identifier: Apache-2.0
"""Padded encoder replay on CUDA (REG-MEM-031, REG-MEM-032, REG-MEM-034).

The model and model state are the real classes on CUDA with the runnable
card (``support.model_harness``), under ``--enforce-eager`` so the first
profiling step captures the segment graphs through core's graph runtime and
static graph wrapper. Buckets and the oracle are ``support.encoder_padding``'s.

* (a) At 320 ms and ``max_num_seqs`` 64 with the default
  ``encoder_capture_sizes``, a served bucket of 5, 9, 17, 33 or 57 rows
  replays its padded CUDA graph with live rows equal, bit for bit, to the
  same encoder arm's uncaptured transition at the padded size on the same
  rows and masked rows. ``eager-graphed`` also equals the eager transition
  bit for bit. The compiled ``dense-graphed`` encoder rounds differently
  from the eager one, so it stays within ``COMPILED_BOUND`` of it. NaN,
  +Inf, -Inf or random bits in the pad rows' floating-point inputs and caches
  leave them unchanged. The replay time of each bucket is recorded
  (``record_property``), not asserted, against the same bucket's replay at
  its own count on a server with ``encoder_capture_sizes`` ``"exact"``: the
  difference is the padding overhead.
* (b) Under ``VLLM_BATCH_INVARIANT=1``, in a fresh interpreter (core's
  batch-invariant mode patches operators process-wide), at every geometry,
  the eager transition at the padded size with masked rows gives each
  bucket's rows bitwise what the eager transition at the bucket's own size
  gives, for ``n`` in 3, 5, 9, 17, 33, 57, 100 and 257 on the sizes of
  ``max_num_seqs`` 512.
* (c) The same comparison outside batch-invariant mode: the largest absolute
  difference is recorded, not asserted.

``gpu`` tier: they collect and skip without CUDA.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
from support import encoder_padding as ep
from support import model_harness as h

from vllm_nemotron_asr_streaming.capture_sizes import (
    capture_size_for,
    encoder_capture_sizes,
)

pytestmark = [pytest.mark.gpu, pytest.mark.engine]

#: (right context, cadence) of the five geometries.
GEOMETRIES = ((0, "80ms"), (1, "160ms"), (3, "320ms"), (6, "560ms"), (13, "1120ms"))
#: The largest difference allowed between the compiled and the eager encoder,
#: as a fraction of the largest magnitude in the compared tensor. On an A40
#: (2026-12-23) the largest was 1.9e-3 at FP16 and 3.4e-4 at FP32.
COMPILED_BOUND = {"float16": 2**-7, "float32": 2**-10}
#: REG-MEM-034's bucket sizes, on the sizes of ``max_num_seqs`` 512.
INVARIANCE_ROWS = (3, 5, 9, 17, 33, 57, 100, 257)


def _ready(tmp_path, *, right_context, max_num_seqs, overrides=None):
    mode = (overrides or {}).get("encoder_capture_sizes", "vllm")
    card = h.write_runnable_card(
        tmp_path / f"card-{right_context}-{max_num_seqs}-{mode}"
    )
    vllm_config = h.build_vllm_config(
        card,
        right_context=right_context,
        max_num_seqs=max_num_seqs,
        device="cuda",
        overrides=overrides,
    )
    model = h.build_model(vllm_config)
    state = h.build_model_state(vllm_config, model)
    runner = h.Runner(vllm_config, model, state)
    runner.profile_run(core_embeds=False)
    execution = model._encoder_execution
    assert execution.ready and execution.graphs_present
    return model, execution


def _replay_ms(execution, bucket, repeats=20):
    """Median CUDA-event time of the served transition on ``bucket``."""
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        trial = ep.clone_bucket(bucket)
        start.record()
        execution.transition(**trial)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


# @spec REG-MEM-031, REG-MEM-032
@pytest.mark.parametrize("dtype", ("float16", "float32"))
@pytest.mark.parametrize("arm", ("dense-graphed", "eager-graphed"))
def test_padded_cuda_replay_equals_the_uncaptured_transition_at_the_padded_size(
    tmp_path, single_process_dist, monkeypatch, record_property, arm, dtype
):
    options = {
        "encoder_execution_arm": arm,
        "experimental_encoder_compute_dtype": dtype,
    }
    model, execution = _ready(
        tmp_path, right_context=3, max_num_seqs=64, overrides=options
    )
    geometry = execution.warmup_geometries[0]
    sizes = tuple(execution.warmup_populations)
    assert sizes == encoder_capture_sizes(64, "vllm")
    poison: dict = {"kind": None, "n": 0}
    monkeypatch.setattr(
        execution, "_call_graph_entry", ep.poisoning_call(execution, poison)
    )
    padded_ms = {}
    for n in (5, 9, 17, 33, 57):
        size = capture_size_for(n, sizes)
        assert size > n
        with torch.inference_mode():
            bucket = ep.make_bucket(execution, n, seed=n, partial=bool(n % 2))
            reference = ep.padded_reference(model.core, bucket, size)
            poison.update(kind=None, n=n)
            clean = ep.served(execution, ep.clone_bucket(bucket))
            own = ep.uncaptured(execution, geometry, ep.clone_bucket(bucket))
            ep.assert_equal(clean, own, (n, size, "uncaptured"))
            if arm == "eager-graphed":
                ep.assert_equal(clean, reference, (n, size, "eager"))
            else:
                worst = ep.max_relative_difference(clean, reference)
                record_property(f"compiled_against_eager_n{n}", worst)
                assert worst <= COMPILED_BOUND[dtype], (n, size, worst)
            for kind in ep.POISONS:
                poison["kind"] = kind
                dirty = ep.served(execution, ep.clone_bucket(bucket))
                poison["kind"] = None
                ep.assert_equal(clean, dirty, (n, size, kind))
            padded_ms[n] = _replay_ms(execution, bucket)
    # The control: each bucket at its own count on an "exact" server, with
    # the same call wrapper, so the difference is the padding overhead.
    _, exact = _ready(
        tmp_path,
        right_context=3,
        max_num_seqs=64,
        overrides={**options, "encoder_capture_sizes": "exact"},
    )
    assert tuple(exact.warmup_populations) == encoder_capture_sizes(64, "exact")
    monkeypatch.setattr(
        exact, "_call_graph_entry", ep.poisoning_call(exact, {"kind": None})
    )
    timings = {}
    for n, padded in padded_ms.items():
        with torch.inference_mode():
            exact_ms = _replay_ms(exact, ep.make_bucket(exact, n, seed=n))
        timings[n] = (padded, exact_ms)
        record_property(f"replay_ms_vllm_n{n}_size{capture_size_for(n, sizes)}", padded)
        record_property(f"replay_ms_exact_n{n}", exact_ms)
    print("replay ms (n: padded under vllm, at n under exact):", timings)


# @spec REG-VAL-012
def test_fp16_storage_against_fp32_storage_in_the_compiled_fp16_encoder(
    tmp_path, single_process_dist, record_property
):
    """The compiled FP16 encoder can write an unrounded result to an FP32
    cache, because the compiler's fusion skips the rounding, and rounds it when
    a later chunk reads it; an FP16 cache rounds it as it is written. Over four
    chunks from the same caches, the outputs under the two storages are equal,
    and so are the FP32 caches rounded to FP16 and the FP16 caches, as they
    were on an A40 (2026-12-25). The largest relative difference and the number
    of unrounded values in the FP32 caches are recorded."""
    arms = {}
    for storage in ("float32", "float16"):
        torch.manual_seed(0)
        model, execution = _ready(
            tmp_path / storage,
            right_context=3,
            max_num_seqs=64,
            overrides={
                "encoder_execution_arm": "dense-graphed",
                "experimental_encoder_compute_dtype": "float16",
                "experimental_encoder_state_dtype": storage,
            },
        )
        arms[storage] = (model, execution)
    (wide_model, wide), (narrow_model, narrow) = arms["float32"], arms["float16"]
    for a, b in zip(wide_model.parameters(), narrow_model.parameters(), strict=True):
        assert torch.equal(a, b)
    results = {}
    for n in (1, 5, 33, 64):
        with torch.inference_mode():
            buckets = [
                ep.make_bucket(e, n, seed=n, partial=bool(n % 2))
                for e in (wide, narrow)
            ]
            caches = [ep.float_caches(b["caches"].graph_storage()) for b in buckets]
            for a, b in zip(*caches, strict=True):
                assert (a.dtype, b.dtype) == (torch.float32, torch.float16)
                a.copy_(b)
            before = [t.clone() for t in caches[1]]
            generator = torch.Generator().manual_seed(n)
            differing = unrounded = 0
            worst = 0.0
            for _ in range(4):
                mel = torch.randn(buckets[0]["mel"].shape, generator=generator)
                for bucket in buckets:
                    bucket["mel"].copy_(mel)
                left = wide.transition(**buckets[0])
                right = narrow.transition(**buckets[1])
                unrounded += sum(int((t.half().float() != t).sum()) for t in caches[0])
                left = (*left, *(t.half() for t in caches[0]))
                right = (*right, *caches[1])
                differing += sum(
                    int((a != b).sum()) for a, b in zip(left, right, strict=True)
                )
                worst = max(worst, ep.max_relative_difference(left, right))
            # Every layer's attention and convolution cache is written.
            for index, (a, b) in enumerate(zip(before, caches[1], strict=True)):
                assert not torch.equal(a, b), (n, index)
        results[n] = {"differing": differing, "worst": worst, "unrounded": unrounded}
        for name, value in results[n].items():
            record_property(f"{name}_n{n}", value)
    print("FP16 against FP32 storage, by rows:", results)
    assert all(r["differing"] == 0 for r in results.values()), results


_INVARIANCE_CHILD = """
import os
os.environ["VLLM_BATCH_INVARIANT"] = {setting!r}
import tempfile
from pathlib import Path

import torch
from support import encoder_padding as ep
from support import model_harness as h
from support.distributed import single_process_distributed

from vllm_nemotron_asr_streaming.capture_sizes import (
    capture_size_for,
    encoder_capture_sizes,
)

sizes = encoder_capture_sizes(512, "vllm")
equal, worst = {{}}, {{}}
with tempfile.TemporaryDirectory() as tmp, single_process_distributed(
    Path(tmp) / "dist_init", "nccl"
):
    card = h.write_runnable_card(Path(tmp) / "card")
    for right_context, label in {geometries!r}:
        config = h.build_vllm_config(
            card, right_context=right_context, max_num_seqs=1, device="cuda"
        )
        model = h.build_model(config)
        state = h.build_model_state(config, model)
        h.Runner(config, model, state).profile_run(core_embeds=False)
        execution = model._encoder_execution
        for n in {rows!r}:
            size = capture_size_for(n, sizes)
            with torch.inference_mode():
                bucket = ep.make_bucket(execution, n, seed=n, partial=bool(n % 2))
                unpadded = ep.eager(model.core, ep.clone_bucket(bucket))
                padded = ep.padded_reference(model.core, bucket, size)
            key = f"{{label}}:{{n}}->{{size}}"
            equal[key] = all(torch.equal(a, b) for a, b in zip(unpadded, padded))
            worst[key] = ep.max_abs_difference(unpadded, padded)
emit(equal=equal, worst=worst)
"""


def _invariance(run_fresh, repo_root, setting):
    env = {
        "PYTHONPATH": os.pathsep.join(
            [
                str(Path(repo_root) / "tests"),
                str(repo_root),
                os.environ.get("PYTHONPATH", ""),
            ]
        )
    }
    return run_fresh(
        _INVARIANCE_CHILD.format(
            setting=setting, geometries=GEOMETRIES, rows=INVARIANCE_ROWS
        ),
        env=env,
        timeout=1800,
    )


# @spec REG-MEM-034
def test_padding_is_bitwise_invariant_under_batch_invariance(run_fresh, repo_root):
    out = _invariance(run_fresh, repo_root, "1")
    unequal = sorted(key for key, same in out["equal"].items() if not same)
    assert unequal == [], {key: out["worst"][key] for key in unequal}


# @spec REG-MEM-031
def test_padding_difference_outside_batch_invariance_is_recorded(
    run_fresh, repo_root, record_property
):
    """Not asserted: outside batch-invariant mode padded and unpadded rows may
    differ (the batch dimension changes kernel choice and reduction order);
    the largest absolute difference per geometry and size is recorded for
    ``docs/evidence.md``."""
    out = _invariance(run_fresh, repo_root, "0")
    for key, value in out["worst"].items():
        record_property(f"max_abs_diff_{key}", value)
    print("padded vs unpadded max |diff| outside batch invariance:", out["worst"])
