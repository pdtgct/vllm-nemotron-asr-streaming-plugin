# SPDX-License-Identifier: Apache-2.0
"""OR-14: the batched, tensor-only call against step 2's ``buffered_call``.

Streams of several lengths run together at every admitted geometry; after each
call every row's labels, counters, window, stamp and flags must equal the
oracle's, and its decoder state must agree within 1e-5. Also: device failures
mark only their own page, and a failed stream's later calls fail."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from parakeet_unified.test_buffered_units import _model  # noqa: E402

from vllm_nemotron_asr_streaming.parakeet_unified import batched as BT  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B  # noqa: E402
from vllm_nemotron_asr_streaming.parakeet_unified.serving_config import (  # noqa: E402
    GEOMETRY_TABLE,
)

F = B.SAMPLES_PER_FRAME


def _pools(cfg, blocks: int):
    """A pool of ``blocks`` pages with typed ``(blocks, *shape)`` views, as the
    state layer's ``component_pools`` gives them, and one page view per block."""
    layout = B.build_state_layout(cfg)
    pages = torch.zeros(blocks, layout.page_size_bytes, dtype=torch.uint8)
    for b in range(blocks):
        B.initialize_page(pages[b], layout)
    pools = {}
    for d in layout.descriptors:
        raw = pages[:, d.offset_bytes : d.offset_bytes + d.size_bytes]
        pools[d.name] = raw.view(d.dtype).view(blocks, *d.shape)
    single = [B.page_views(pages[b], layout) for b in range(blocks)]
    return pools, single


def _plan(geometry: B.Geometry, n_samples: int) -> list[tuple[int, bool]]:
    """``(samples, final)`` per call of a live stream of ``n_samples``: the
    packer's framing, then one final call with the held remainder."""
    packer = B.LivePacker(geometry)
    calls = [(x.numel(), False) for x in packer.push(torch.zeros(n_samples))]
    calls.append((packer.finish().numel(), True))
    return calls


def _check_row(got: dict, want: dict) -> None:
    for name in ("audio_window", "counters", "geometry", "last_label"):
        assert torch.equal(got[name], want[name]), name
    for name in ("pred_h", "pred_c"):
        torch.testing.assert_close(got[name], want[name], rtol=0, atol=1e-5)


@pytest.mark.parametrize("geometry", GEOMETRY_TABLE)
def test_batched_matches_buffered_call(geometry) -> None:
    g = B.Geometry(*geometry)
    model = _model()
    cfg = model.cfg
    # Lengths: shorter than the first call, a few calls, past the window (left
    # removal), and one ending exactly on a call boundary.
    lengths = [
        max(g.first_call_samples // 2, 1),
        g.first_call_samples + 2 * g.chunk_samples + 777,
        g.window_samples + 3 * g.chunk_samples + 5,
        g.first_call_samples + 4 * g.chunk_samples,
    ]
    gen = torch.Generator().manual_seed(sum(geometry))
    audio = [torch.randn(n, generator=gen) * 0.1 for n in lengths]
    plans = [_plan(g, n) for n in lengths]
    pools, _ = _pools(cfg, len(lengths) + 1)
    _, oracle = _pools(cfg, len(lengths) + 1)
    offsets = [0] * len(lengths)
    for step in range(max(len(p) for p in plans)):
        rows = [i for i, p in enumerate(plans) if step < len(p)]
        sizes = [plans[i][step][0] for i in rows]
        width = max(max(sizes), 1)
        samples = torch.zeros(len(rows), width)
        for k, i in enumerate(rows):
            samples[k, : sizes[k]] = audio[i][offsets[i] : offsets[i] + sizes[k]]
        slots = torch.tensor([i + 1 for i in rows])
        final = torch.tensor([plans[i][step][1] for i in rows])
        staged = BT.stage(model, g, pools, slots, samples, torch.tensor(sizes), final)
        assert not staged.status.any(), staged.status
        BT.commit(pools, staged)
        for k, i in enumerate(rows):
            record = B.buffered_call(
                model,
                g,
                oracle[i + 1],
                audio[i][offsets[i] : offsets[i] + sizes[k]],
                final=bool(final[k]),
            )
            offsets[i] += sizes[k]
            n = int(staged.num_labels[k])
            assert staged.labels[k, :n].tolist() == record.labels, (i, step)
            assert int(staged.n_decode[k]) == record.n_decode
            got = {name: view[i + 1] for name, view in pools.items()}
            _check_row(got, oracle[i + 1])


def test_a_device_failure_marks_only_its_page_and_persists() -> None:
    g = B.Geometry(70, 2, 2)
    model = _model()
    pools, _ = _pools(model.cfg, 3)
    first = torch.randn(2, g.first_call_samples) * 0.1
    staged = BT.stage(
        model,
        g,
        pools,
        torch.tensor([1, 2]),
        first,
        torch.tensor([g.first_call_samples] * 2),
        torch.tensor([False, False]),
    )
    BT.commit(pools, staged)
    before = {name: view[2].clone() for name, view in pools.items()}
    # Row 2 sends an undersized non-final input: it fails on the device.
    later = torch.randn(2, g.chunk_samples) * 0.1
    staged = BT.stage(
        model,
        g,
        pools,
        torch.tensor([1, 2]),
        later,
        torch.tensor([g.chunk_samples, g.chunk_samples - 1]),
        torch.tensor([False, False]),
    )
    assert int(staged.status[0]) == 0
    assert int(staged.status[1]) & BT.STATUS_LENGTH
    BT.commit(pools, staged)
    for name, view in pools.items():
        if name == "counters":
            want = before[name].clone()
            want[B.FLAGS] |= BT.FLAG_FAILED
            assert torch.equal(view[2], want)
        else:
            assert torch.equal(view[2], before[name]), name
    # A later, well-formed input of the failed stream also fails.
    staged = BT.stage(
        model,
        g,
        pools,
        torch.tensor([2]),
        later[:1],
        torch.tensor([g.chunk_samples]),
        torch.tensor([False]),
    )
    assert int(staged.status[0]) & BT.STATUS_STREAM_FAILED


def test_a_changed_geometry_and_input_after_the_end_fail() -> None:
    g, other = B.Geometry(70, 2, 2), B.Geometry(70, 7, 7)
    model = _model()
    pools, _ = _pools(model.cfg, 3)
    staged = BT.stage(
        model,
        g,
        pools,
        torch.tensor([1, 2]),
        torch.randn(2, g.first_call_samples) * 0.1,
        torch.tensor([g.first_call_samples, 100]),
        torch.tensor([False, True]),
    )
    BT.commit(pools, staged)
    staged = BT.stage(
        model,
        other,
        pools,
        torch.tensor([1]),
        torch.randn(1, other.chunk_samples) * 0.1,
        torch.tensor([other.chunk_samples]),
        torch.tensor([False]),
    )
    assert int(staged.status[0]) & BT.STATUS_GEOMETRY
    staged = BT.stage(
        model,
        g,
        pools,
        torch.tensor([2]),
        torch.zeros(1, 1),
        torch.tensor([0]),
        torch.tensor([True]),
    )
    assert int(staged.status[0]) & BT.STATUS_ENDED


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1e30])
def test_non_finite_audio_fails_only_its_row_and_persists(bad) -> None:
    """A NaN, an infinity or a sample so large the features overflow, in a
    row's valid audio, fails that row as non-finite whatever the decoder
    state; its page keeps everything but FLAG_FAILED, its next call fails,
    and the neighbour is unaffected."""
    g = B.Geometry(70, 2, 2)
    model = _model()
    pools, _ = _pools(model.cfg, 3)
    first = torch.randn(2, g.first_call_samples) * 0.1
    first[1, 100] = bad
    before = {name: view[2].clone() for name, view in pools.items()}
    staged = BT.stage(
        model,
        g,
        pools,
        torch.tensor([1, 2]),
        first,
        torch.tensor([g.first_call_samples] * 2),
        torch.tensor([False, False]),
    )
    assert int(staged.status[0]) == 0
    assert int(staged.status[1]) & BT.STATUS_NONFINITE
    BT.commit(pools, staged)
    for name, view in pools.items():
        assert torch.isfinite(view.float()).all(), name
        if name == "counters":
            want = before[name].clone()
            want[B.FLAGS] |= BT.FLAG_FAILED
            assert torch.equal(view[2], want)
        else:
            assert torch.equal(view[2], before[name]), name
    later = torch.randn(2, g.chunk_samples) * 0.1
    staged = BT.stage(
        model,
        g,
        pools,
        torch.tensor([1, 2]),
        later,
        torch.tensor([g.chunk_samples] * 2),
        torch.tensor([False, False]),
    )
    assert int(staged.status[0]) == 0
    assert int(staged.status[1]) & BT.STATUS_STREAM_FAILED
