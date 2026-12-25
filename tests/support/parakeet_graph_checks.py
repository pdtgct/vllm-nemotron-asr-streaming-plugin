# SPDX-License-Identifier: Apache-2.0
"""The worker-side checks of the graphed Parakeet Unified runner on CUDA, and
the host-side evaluation of what they record. ``support.parakeet_steps``
exposes them as worker-extension methods.

* :func:`replay_check` (OR-9d): test-only cells, captured in their own graph
  pool over scratch state pools, outside core's capture order and memory
  accounting. One step sequence runs eagerly over pool set A and by replay over
  pool set B, both initialized identically. It covers a group smaller than
  its cell (pad rows), a larger replay then a smaller one, a group at an
  uncaptured geometry followed by a commit replay, and new inputs at every
  step. Discrete values must be identical; floats must be bit-identical in the
  eager-graphed arm and within :data:`COMPILED_ATOL` in the compiled arm; the
  dump rows of both are zero; block 0 and every page a step does not name equal
  their snapshots before it.
* :func:`install_history` and :func:`read_history` (OR-9c): the model's host
  step path records, for every step, its ring slot and each row's request and
  admission generation, and copies the step's device row statuses into a
  bounded device buffer in stream order, before the ring slot is reused. A
  step beyond the buffer is a wrap, which fails the oracle.
* :func:`parse_history` and :func:`evaluate_failure_stream` are plain
  functions over those records."""

from __future__ import annotations

from typing import Any

#: How far a compiled-arm float may differ between the eager and replayed runs.
COMPILED_ATOL = 1e-4
#: The steps the device status history holds; a longer run wraps and fails.
HISTORY_STEPS = 4096


# ----------------------------------------------------------------- history


def install_history(model: Any) -> bool:
    """Wrap the model's step so that each real step is recorded: the host
    side (step index, ring slot, ``(request, generation)`` per row) and the
    device side (the ring slot's row statuses, copied in stream order).
    Idempotent."""
    import torch

    if getattr(model, "_history_installed", False):
        return True
    graphs = model._graphs
    device = graphs.buf.device
    with torch.inference_mode():
        status = torch.zeros(
            HISTORY_STEPS, graphs.dims.rows, dtype=torch.int32, device=device
        )
    meta: list[dict[str, Any]] = []
    state: dict[str, Any] = {"overflow": False, "profile_peak": None}
    if device.type == "cuda":
        # the profile step's incremental peak, on scratch pages, with the
        # device idle (the same measurement as the eager runner's)
        from support.parakeet_steps import PROFILE, _peak

        _peak(device, lambda: model._run_profile_call(device))
        state["profile_peak"] = int(PROFILE.pop("_last", 0))
    run_step = model._run_step

    @torch.inference_mode()
    def recording(*args: Any, **kwargs: Any) -> Any:
        projection, slot, req_ids = args[0], args[1], args[4]
        # the step's incremental allocator peak: host-side statistics, read
        # without a device synchronization, so the step order is undisturbed
        cuda = device.type == "cuda"
        if cuda:
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        result = run_step(*args, **kwargs)
        peak = torch.cuda.max_memory_allocated(device) - base if cuda else 0
        record = graphs.dispatch[-1]
        generations = projection.admission_generations
        meta.append(
            {
                "step": int(record["step"]),
                "ring_slot": record["ring_slot"],
                "rows": [[r, int(generations.get(r, 0))] for r in req_ids],
                "peak_bytes": int(peak),
            }
        )
        index = len(meta) - 1
        if index >= HISTORY_STEPS:
            state["overflow"] = True
        else:
            rows = len(req_ids)
            status[index, :rows].copy_(slot.status[:rows])
        return result

    model._run_step = recording
    model._history = (meta, status, state)
    model._history_installed = True
    return True


def read_history(model: Any) -> dict[str, Any]:
    """The recorded steps with their device statuses: see
    :func:`parse_history`."""

    meta, status, state = model._history
    _sync(status.device)
    count = min(len(meta), HISTORY_STEPS)
    history = parse_history(meta, status[:count].cpu().tolist(), state["overflow"])
    history["profile_peak_bytes"] = state["profile_peak"]
    history["step_peaks"] = [record["peak_bytes"] for record in meta]
    return history


def parse_history(
    meta: list[dict[str, Any]], statuses: list[list[int]], overflow: bool
) -> dict[str, Any]:
    """``{"overflow", "steps": [{"step", "ring_slot", "rows": [{"request",
    "generation", "status"}]}]}``: each row's status is the device history's at
    the row's position."""
    steps = []
    for index, record in enumerate(meta):
        known = index < len(statuses)
        steps.append(
            {
                "step": record["step"],
                "ring_slot": record["ring_slot"],
                "rows": [
                    {
                        "request": request,
                        "generation": generation,
                        "status": int(statuses[index][position]) if known else None,
                    }
                    for position, (request, generation) in enumerate(record["rows"])
                ],
            }
        )
    return {"overflow": bool(overflow), "steps": steps}


def evaluate_failure_stream(history: dict[str, Any], request: str) -> dict[str, Any]:
    """OR-9c's failure stream on a history. The stream's third call must be the
    failed one's successor: its rows, in step order, are call 1 (clean), call 2
    (``ROW_STATUS_GEOMETRY``) and call 3 (``ROW_STATUS_STREAM_FAILED``).
    ``problems`` lists what is wrong (a wrapped history, a status that is not
    the expected one, a wrong number of calls); ``order_shown`` is whether call
    3's step directly follows call 2's, on the other ring slot (not shown is
    not a failure of the port: the scheduler may have put another step
    between them). A request is matched by the name the client gave or by core's
    longer internal name, which is that name, a dash and a suffix."""
    from vllm_nemotron_asr_streaming.nemotron_asr.advance import (
        ROW_STATUS_STREAM_FAILED,
    )
    from vllm_nemotron_asr_streaming.nemotron_asr.frontend import (
        ROW_STATUS_GEOMETRY,
    )

    problems: list[str] = []
    if history["overflow"]:
        problems.append("the device status history wrapped")
    calls = [
        (step, row)
        for step in history["steps"]
        for row in step["rows"]
        if row["request"] == request or row["request"].startswith(request + "-")
    ]
    if len(calls) != 3:
        problems.append(f"{request} has {len(calls)} recorded calls, not 3")
        return {"problems": problems, "order_shown": False, "calls": len(calls)}
    (first, one), (second, two), (third, three) = calls
    if one["status"] != 0:
        problems.append(f"call 1 has status {one['status']}, not 0")
    if not two["status"] or not two["status"] & ROW_STATUS_GEOMETRY:
        problems.append(f"call 2 has status {two['status']}, not ROW_STATUS_GEOMETRY")
    if not three["status"] or not three["status"] & ROW_STATUS_STREAM_FAILED:
        problems.append(
            f"call 3 has status {three['status']}, not ROW_STATUS_STREAM_FAILED"
        )
    if len({one["generation"], two["generation"], three["generation"]}) != 1:
        problems.append("the calls span more than one admission generation")
    order_shown = (
        third["step"] == second["step"] + 1
        and third["ring_slot"] is not None
        and second["ring_slot"] is not None
        and third["ring_slot"] != second["ring_slot"]
    )
    return {"problems": problems, "order_shown": order_shown, "calls": 3}


# ------------------------------------------------------------------ replay


def _sync(device: Any) -> None:
    """Wait for the device (CUDA only: the CPU tests run these checks too)."""
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _same_bits(a: Any, b: Any) -> bool:
    import torch

    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def compare_tensors(
    name: str, want: Any, got: Any, *, atol: float, problems: list[str]
) -> float:
    """Discrete tensors equal; floats bit-identical when ``atol`` is 0, else
    within ``atol``. Returns the largest float difference."""
    import torch

    if want.dtype.is_floating_point:
        if not bool(torch.isfinite(want).all() and torch.isfinite(got).all()):
            problems.append(f"{name}: a value is not finite")
            return float("nan")
        if atol == 0.0:
            if not _same_bits(want, got):
                diff = float((want - got).abs().max())
                problems.append(f"{name}: floats are not bit-identical (max {diff})")
                return diff
            return 0.0
        diff = float((want.double() - got.double()).abs().max()) if want.numel() else 0
        if not diff <= atol:
            problems.append(f"{name}: floats differ by {diff} (> {atol})")
        return diff
    if not torch.equal(want, got):
        problems.append(f"{name}: values differ")
    return 0.0


def _ring_slot(rows: int, bound: int, values: int, device: Any, index: int) -> Any:
    from types import SimpleNamespace

    import torch

    return SimpleNamespace(
        index=index,
        labels=torch.zeros(rows + 1, bound, dtype=torch.int64, device=device),
        values=torch.zeros(rows + 1, bound, values, device=device),
        num_sampled=torch.zeros(rows + 1, dtype=torch.int32, device=device),
        failed=torch.zeros(rows + 1, dtype=torch.bool, device=device),
        status=torch.zeros(rows + 1, dtype=torch.int32, device=device),
    )


def _pools(cfg: Any, blocks: int, device: Any) -> dict[str, Any]:
    import torch

    from vllm_nemotron_asr_streaming.parakeet_unified import buffered as B

    layout = B.build_state_layout(cfg)
    pages = torch.zeros(blocks, layout.page_size_bytes, dtype=torch.uint8)
    for block in range(blocks):
        B.initialize_page(pages[block], layout)
    pages = pages.to(device)
    pools = {}
    for d in layout.descriptors:
        raw = pages[:, d.offset_bytes : d.offset_bytes + d.size_bytes]
        pools[d.name] = raw.view(d.dtype).view(blocks, *d.shape)
    return pools


def _step_rows(g: Any, plan: list[tuple[str, int, int, bool, int]]) -> list[Any]:
    """The step's rows from ``(request, slot, geometry, first, seed)``."""
    import torch

    from support import parakeet_graph_rig as R

    rows = []
    for request, slot, geometry, first, seed in plan:
        geo = g.geometries[geometry]
        count = geo.first_call_samples if first else geo.chunk_samples
        gen = torch.Generator().manual_seed(seed)
        rows.append(
            R.Row(request, slot, geometry, torch.randn(count, generator=gen) * 0.1)
        )
    return rows


def _run(sg: Any, pools: dict[str, Any], ring: Any, rows: list[Any], device: Any):
    import torch

    from support import parakeet_graph_rig as R

    carrier = R.carrier_rows(rows).to(device)
    row_ids = torch.full(
        (len(rows),), sg.carrier_token_id, dtype=torch.long, device=device
    )
    sg.run_step(
        pools,
        ring,
        row_ids,
        carrier,
        slots=[r.slot for r in rows],
        headers=[r.header for r in rows],
        opted=[False] * len(rows),
        requests=[(r.req, r.generation) for r in rows],
    )
    _sync(device)


def replay_check(model: Any, atol: float | None = None) -> dict[str, Any]:
    """OR-9d, run under ``torch.inference_mode()``: the serving frames were
    compiled in inference mode, and a sealed frame refuses to compile again
    for the same input in another mode. See :func:`_replay_check`."""
    import torch

    with torch.inference_mode():
        return _replay_check(model, atol)


def _replay_check(model: Any, atol: float | None) -> dict[str, Any]:
    """OR-9d. See the module docstring. Returns ``{"ok", "problems",
    "observed", "max_float_diff"}``; every scratch cell and buffer is released
    before it returns. ``atol`` replaces the design's float tolerance (0, bit
    for bit, for ``eager-graphed``; :data:`COMPILED_ATOL` for
    ``compiled-graphed``). Both sides run cells at the same padded sizes; the
    eager side runs the uncompiled encoder (the ``eager-graphed`` arm's
    functions) through the stand-in driver, the replay side the serving frames
    (the compiled ones under ``compiled-graphed``) through recorded graphs."""
    import torch

    from vllm_nemotron_asr_streaming.nemotron_asr.label_values import (
        TOKEN_VALUE_NAMES,
    )
    from vllm_nemotron_asr_streaming.parakeet_unified import graphs

    g = model._graphs
    if not g.graphed or g._cells_capture != graphs.SERVING_CAPTURE:
        raise RuntimeError("the serving graphs are not captured on this worker")
    device = g.buf.device
    dims = g.dims
    if atol is None:
        atol = 0.0 if g.arm == graphs.ARM_EAGER else COMPILED_ATOL
    default = g.captured[0]
    uncaptured = next(i for i in range(len(g.geometries)) if i not in g.captured)
    problems: list[str] = []
    observed: dict[str, Any] = {"arm": g.arm, "steps": []}
    biggest = g.sizes[-1]
    pad_rows = next((k for k in range(1, biggest) if k not in g.sizes), None)
    observed["pad_rows"] = pad_rows

    def scratch(
        arm: str | None, captured: tuple[int, ...], driver: Any, frames: bool
    ) -> Any:
        sg = graphs.ParakeetGraphs(
            model.core,
            dims=dims,
            geometries=g.geometries,
            layer=None,
            vllm_config=None,
            carrier_token_id=g.carrier_token_id,
            arm=arm,
            captured=captured,
            sizes=g.sizes if arm is not None else None,
            driver=driver,
            backend=g._backend,
        )
        # the serving frames, already compiled and sealed, are the ones used
        sg.compile_encoders = lambda _device: None
        sg.allocate(device, 2)
        if frames:
            for index in captured:
                sg._cores[index] = g._cores[index]
        return sg

    class OwnPoolDriver:
        """Records each cell in the test's own graph pool."""

        def __init__(self) -> None:
            self.pool = torch.cuda.graph_pool_handle()

        def capture(self, fn: Any, *, stream: Any, graph_pool: Any, vllm_config: Any):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool, stream=stream):
                fn()
            return graph

        def replay(self, graph: Any) -> None:
            graph.replay()

        def release(self, graph: Any) -> None:
            del graph

    def own_pool_driver() -> Any:
        if device.type == "cuda":
            return OwnPoolDriver()
        return graphs.StandInGraphDriver()

    eager = replayed = None
    try:
        blocks = dims.rows + 2
        cfg = model.core.cfg
        pools_a = _pools(cfg, blocks, device)
        pools_b = _pools(cfg, blocks, device)
        pools_c = _pools(cfg, blocks, device)
        # The eager side runs the uncompiled functions at the same padded
        # sizes through the stand-in driver (a "replay" calls the recorded
        # function); the replay side runs the serving frames. OR-9a compares
        # padded against unpadded calls.
        eager = scratch(
            graphs.ARM_EAGER, (default,), graphs.StandInGraphDriver(), frames=False
        )
        replayed = scratch(g.arm, (default,), own_pool_driver(), frames=True)
        # cells: warm up on a third set, record over sets A and B
        for pools in (pools_a, pools_b, pools_c):
            graphs.warm_scatters(pools)
        stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        for sg, pools in ((eager, pools_a), (replayed, pools_b)):
            sg.buf.idle(sg.carrier_token_id)
            sg.buf.fill_outputs()
            layout = graphs._views_layout(pools)
            for n in reversed(g.sizes):
                for key, make in (
                    ((default, n), sg._group_fn),
                    (("commit", n), None),
                ):
                    if make is None:
                        fn_c, fn_x = (
                            sg._commit_fn(n, pools_c),
                            sg._commit_fn(n, pools),
                        )
                    else:
                        fn_c, fn_x = (
                            make(default, n, pools_c),
                            make(default, n, pools),
                        )
                    for _ in range(3):
                        fn_c()
                    _sync(device)
                    graph = sg.driver.capture(
                        fn_x, stream=stream, graph_pool=None, vllm_config=None
                    )
                    sg._cells[key] = graphs.Cell(key, graph, layout)
            _sync(device)
            sg._serving_layout = layout
            sg._cells_capture = graphs.SERVING_CAPTURE
        # the sequence
        d, u = default, uncaptured
        k = pad_rows or 1
        sequence = [
            ("pad", [(f"s{i}", i, d, True, 100 + i) for i in range(1, k + 1)]),
            (
                "larger",
                [(f"s{i}", i, d, False, 200 + i) for i in range(1, k + 1)]
                + [(f"s{i}", i, d, True, 210 + i) for i in range(k + 1, dims.rows + 1)],
            ),
            ("smaller", [("s1", 1, d, False, 300)]),
            (
                "fallback",
                [("s5", dims.rows + 1, u, True, 400), ("s2", 2, d, False, 401)],
            ),
            (
                "changed",
                [(f"s{i}", i, d, False, 500 + i) for i in range(1, dims.rows)]
                + [("s5", dims.rows + 1, u, False, 510)],
            ),
        ]
        diff = 0.0
        for index, (name, plan) in enumerate(sequence):
            rows_a = _step_rows(g, plan)
            rows_b = _step_rows(g, plan)
            named = {r.slot for r in rows_a}
            before = [
                {n: p.clone() for n, p in pools.items()} for pools in (pools_a, pools_b)
            ]
            ring_a = _ring_slot(
                dims.rows, dims.bound, len(TOKEN_VALUE_NAMES), device, index % 2
            )
            ring_b = _ring_slot(
                dims.rows, dims.bound, len(TOKEN_VALUE_NAMES), device, index % 2
            )
            _run(eager, pools_a, ring_a, rows_a, device)
            _run(replayed, pools_b, ring_b, rows_b, device)
            count = len(rows_a)
            for field in ("labels", "num_sampled", "failed", "status"):
                compare_tensors(
                    f"{name}.{field}",
                    getattr(ring_a, field)[:count],
                    getattr(ring_b, field)[:count],
                    atol=0.0,
                    problems=problems,
                )
            diff = max(
                diff,
                compare_tensors(
                    f"{name}.values",
                    ring_a.values[:count],
                    ring_b.values[:count],
                    atol=atol,
                    problems=problems,
                ),
            )
            for pool_name in pools_a:
                diff = max(
                    diff,
                    compare_tensors(
                        f"{name}.pool {pool_name}",
                        pools_a[pool_name],
                        pools_b[pool_name],
                        atol=atol,
                        problems=problems,
                    ),
                )
            for label, sg, pools, snapshot in (
                ("eager", eager, pools_a, before[0]),
                ("replayed", replayed, pools_b, before[1]),
            ):
                for pool_name, pool in pools.items():
                    untouched = [b for b in range(blocks) if b not in named]
                    if not _same_bits(pool[untouched], snapshot[pool_name][untouched]):
                        problems.append(
                            f"{name}: {label} {pool_name} changed a page the step "
                            "does not name (or block 0)"
                        )
                for field_name in (
                    "live slot window counters stamp h c last_label labels "
                    "num_labels confidence frames status"
                ).split():
                    if getattr(sg.buf, field_name)[dims.rows :].any():
                        problems.append(
                            f"{name}: {label} dump rows of {field_name} are not zero"
                        )
            record = replayed.dispatch[-1]
            observed["steps"].append(
                {
                    "name": name,
                    "rows": count,
                    "groups": [
                        [x["geometry"], x["rows"], x["size"], x["replayed"]]
                        for x in record["groups"]
                    ],
                    "commit": [record["commit"], record["commit_replayed"]],
                }
            )
            if not record["commit_replayed"]:
                problems.append(f"{name}: the commit did not replay")
        steps = {s["name"]: s for s in observed["steps"]}
        if pad_rows is not None:
            group = steps["pad"]["groups"][0]
            if not (group[3] and group[2] > group[1]):
                problems.append(f"pad: the group did not replay padded: {group}")
        fallback = steps["fallback"]["groups"]
        if sorted(x[3] for x in fallback) != [False, True]:
            problems.append(f"fallback: one group should replay, one run: {fallback}")
        observed["max_float_diff"] = diff
    finally:
        for sg in (replayed, eager):
            if sg is not None:
                sg.shutdown()
        _sync(device)
    return {
        "ok": not problems,
        "problems": problems,
        "observed": observed,
        "max_float_diff": observed.get("max_float_diff"),
    }


# ------------------------------------------------------------ serving checks


def evaluate_dispatch(
    report: dict[str, Any], *, uncaptured_expected: bool = True
) -> list[str]:
    """What a graphed engine's dispatch records and counters must show after
    the OR-9c streams, as a list of problems (empty: it shows all of it):
    every expected cell exists; no step ran eagerly; every group at a captured
    geometry replayed, every group at another geometry ran eagerly, and the
    counter of uncaptured-geometry groups equals their number in the
    dispatch records (and, when ``uncaptured_expected``, is not zero); every
    commit replayed, one of them above its row count (a padded commit); both
    ring slots were used; some step held two geometries; some group of three
    rows replayed the smallest capture size above three."""
    problems: list[str] = []
    counters = report["counters"]
    records = report["dispatch"]
    captured = set(report["captured"])
    if report["cells"] != report["expected_cells"]:
        problems.append("the captured cells are not the expected cells")
    if counters["steps"] != len(records) or not records:
        problems.append(
            f"{counters['steps']} steps but {len(records)} dispatch records"
        )
    if counters["eager-steps"]:
        problems.append(f"{counters['eager-steps']} steps ran eagerly")
    groups = [g for r in records for g in r["groups"]]
    outside = [g for g in groups if g["geometry"] not in captured]
    if any(not g["replayed"] for g in groups if g["geometry"] in captured):
        problems.append("a group at a captured geometry ran eagerly")
    if any(g["replayed"] for g in outside):
        problems.append("a group at an uncaptured geometry replayed")
    if counters["uncaptured-geometry"] != len(outside):
        problems.append(
            f"uncaptured-geometry counts {counters['uncaptured-geometry']}, the "
            f"dispatch records hold {len(outside)} such groups"
        )
    if uncaptured_expected and not outside:
        problems.append("no group ran at an uncaptured geometry")
    if any(g["rows"] > g["size"] for g in groups):
        problems.append("a group holds more rows than its capture size")
    if not all(r["commit_replayed"] for r in records):
        problems.append("a commit did not replay")
    if not any(r["commit_replayed"] and r["commit"] > r["rows"] for r in records):
        problems.append("no commit replayed above its row count")
    slots = {r["ring_slot"] for r in records}
    if not {0, 1} <= slots:
        problems.append(
            f"the ring slots used are {sorted(slots, key=str)}, not 0 and 1"
        )
    if not any(len({g["geometry"] for g in r["groups"]}) > 1 for r in records):
        problems.append("no step held two geometries")
    above = [n for n in report["capture_sizes"] if n >= 3]
    if above and not any(
        g["rows"] == 3 and g["size"] == min(above) and g["replayed"] for g in groups
    ):
        problems.append("no group of three rows replayed the next capture size")
    if report["tf32"]["NVIDIA_TF32_OVERRIDE"] != "0":
        problems.append("NVIDIA_TF32_OVERRIDE is not 0 on the worker")
    return problems


def evaluate_memory(
    report: dict[str, Any], history: dict[str, Any], estimate: list[int]
) -> list[str]:
    """OR-9e on a worker's graph report, step history and core's estimate
    (``[graph memory estimate, available KV cache bytes]``): the profiling
    capture ran, and both captures were measured; the serving capture did not
    retain more than the profiling one core charged to the budget; the profile
    step's incremental peak, which core's budget covers, is not below any real
    step's."""
    problems: list[str] = []
    memory = report["memory"]
    if not memory["profiling_ran"]:
        problems.append("the profiling capture did not run")
    for key in ("profiling_call_total", "serving_total"):
        if not memory[key]:
            problems.append(f"{key} was not measured ({memory[key]!r})")
    if memory["serving_excess"] != 0:
        problems.append(f"the serving capture exceeds profiling: {memory}")
    peak = history.get("profile_peak_bytes")
    steps = history.get("step_peaks") or []
    if not peak:
        problems.append("the profile step's peak was not measured")
    elif not steps:
        problems.append("no real step's peak was measured")
    elif max(steps) > peak:
        problems.append(f"a step's peak {max(steps)} exceeds the profile step's {peak}")
    if not estimate or estimate[0] <= 0 or estimate[1] <= 0:
        problems.append(f"core's estimate {estimate} holds no graph or KV budget")
    return problems
