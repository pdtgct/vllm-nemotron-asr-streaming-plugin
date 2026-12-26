---
parent: high-level-design
prefix: TXG
---

# Transaction graph

## Context and Design Philosophy

A streaming step of this model is one model-defined transaction over resident state slots. Under
input-driven streams every row of a step is a CHUNK row that applies one input and returns every
label the input yields (the `registration` design, Model-state interface). The encoder and the
decoder already replay their own segment graphs, captured at the encoder capture sizes and the
decoder tiers (`registration`, Segment arms). The step stays bound by host dispatch around them:
the gathers, the frontend, the staging into the segment graphs' inputs, the projection of the
decoder's labels into the step's outputs and the scatters back to the pages run as eager
operations. This component captures that glue, with the segments' kernels, as one CUDA graph per
live CHUNK-row count, a **cell**, and runs each covered step as one launch with no host work
around it beyond the arena upload and two static-input copies. The cell keyed `(g, "chunk", K)`,
for the server's geometry `g` and a count `K` from 1 to `N` (Cells), records the whole streaming
transaction over exactly `K` CHUNK rows:

| Work, in order | Detail |
| --- | --- |
| prepare-to-encoder glue | gathers each row's state from its page (a fresh row's zero-initial state from the null page), reads the stream's failure mark, runs the frontend, and stages the rows into the storage of the encoder entry of size `S(K)`, with masked rows `K` to `S(K) − 1` |
| encoder segment | the encoder's kernels over that entry's storage, recorded flat in the cell |
| decoder segment | the dense decoder's kernels over the storage of the entry at tier `t(K)`, staged by the decoder's own staging and recorded flat in the cell |
| decoder-to-scatter glue | the projection and the step's per-row outputs (the label payload, `num_sampled`, the failure flag and the status) written into the step's output slot, then the predicated scatters |

The cell launches no nested graph; the segment entries `E(S(K))` and `D(t(K))` that
`registration` captures serve the graphs-off step and the cell's eager capture reference. A cell
holds no pad row. The four-launch structure the design chose on 2026-12-12, per-S cells with
`Pre(S)` and `Post(S)` graphs around the segment graphs and pad rows, is Future roadmap item
*per-S cells* (lead ruling, 2026-12-13). Sections below that still name `Pre`, `Post`, `E(S)`,
`D(t(S))` launches, inter-launch buffers or pad rows describe that item; for the landed code read
the cell at `K`, `E(S(K))` and `D(t(K))`.

The option is `transaction_graph_populations`, off by default. The cells are captured through
vllm#67583's model-state capture hook (`capture_cudagraphs`), into core's graph pool, on core's
capture stream, while core's runner captures no graph over the forward: the model state reports
`AttentionCGSupport.NEVER` and core resolves its `cudagraph_mode` to NONE (`registration`, Runner
configurations; `vllm_nemotron_asr_streaming/nemotron_asr/model_state_v2.py:411-416` at plugin
`86cc01f`). The model keeps no graph pool and no memory admission of its own. The option starts
under the plain serve command's scheduling and runner settings, asynchronous scheduling included,
at whichever of the five geometries (80, 160, 320, 560 or 1120 ms) the server resolves at startup.
One server captures cells for its one geometry only.

**Interface.** The rules of this design use the target core (HLD Constraints, Engine), the
input-driven core, through the interfaces the `registration` design lists (State-slot
access; Model-state interface): the state layer's views, which core binds through
`MambaBase.bind_kv_cache` and the layer exposes as `component_pools`, views of the bound storage
that the layer drops when core rebinds and in `clear_cudagraphs` (REG-STATE-018); the model state's
step classification (REG-MEM-001) and its record of each request's slot (REG-STATE-002); and core's
state-group layout accessor, `ModelState.state_group_layouts`
(`vllm/v1/worker/gpu/model_states/interface.py:106`), which core sets after it binds a KV cache
and before `initialize_kv_cache` and `capture_cudagraphs`, keeps unchanged until it releases that
cache, and clears on release. At every capture core guarantees memory behind block 0 only; a
capture "addresses only block id 0 or memory the model owns" and reaches a held request's page by
its block ID at replay (`interface.py:193-216`). A cell therefore addresses only block 0 at
capture and reaches each held page by the block ID the step arena carries.

The step's outputs and their transport to core are the `registration` design's output contract
(Model-state interface): the model's sampler returns each row's labels, `num_sampled` and failure
flag in `SamplerOutput` (`interface.py:359-366`), the runner zeroes on the device the count of a
row outside the row bound (`vllm/v1/worker/gpu/model_runner.py:2445-2452`), and the runner copies
the failure flags to the host on its output-copy stream after `postprocess_state` returns
(`model_runner.py:2550-2552`; `vllm/v1/worker/gpu/async_utils.py:199-213`). This component writes
those outputs inside the cell into the slot that contract assigns the step, and adds no host
transport of its own.

**Evidence.** The quantitative figures in this design are unpublished project measurements; the
tier 5 results published with the plugin replace them. A whole-transaction prototype on an earlier
in-tree copy of this model, on an A40 at 80 ms, FP32 with TF32 off, with the `eager-graphed`
encoder and `dense-graphed` decoder, captured each step as one flat graph and measured on
homogeneous continuing CHUNK steps:

| Population | Uncaptured step | Replayed step | Saving |
|-----------:|----------------:|--------------:|-------:|
| 1  | 22.6 ms | 16.2 ms | 6.4 ms |
| 31 | 46.0 ms | 40.0 ms | 6.0 ms |
| 63 | 70.8 ms | 65.6 ms | 5.2 ms |

Outputs and pages were bitwise equal to the uncaptured path. The figures show that host dispatch
around the segment graphs costs milliseconds per step; they do not predict the saving of the step
chain, which launches four graphs instead of one, at another geometry or under asynchronous
scheduling.

### Lean

**Capture the step the graphs-off path already runs.** A cell reproduces the graphs-off step's
own padding: the graphs-off step already replays a bucket of `n` CHUNK rows at the encoder entry
of size `S(n)` with rows `n` to `S(n) − 1` masked (REG-MEM-031), and the decoder at tier `t(n)`
with rows `n` to `t(n) − 1` padded. A cell keyed by `S` runs exactly that arithmetic, so coverage
comes from the capture sizes the segment graphs already use, not from new padding. *Opposite:*
key cells by exact count, which removes the dependence on the glue's row-count independence
(Equality with the graphs-off step) but needs up to `max_num_seqs` cells, or pad steps into
coarser buckets than the encoder's, which buys fewer cells with arithmetic the graphs-off path
does not run.

Bitwise equality with the graphs-off transaction of the same row plan is an acceptance
requirement for every covered step. It is not a lean, because nothing trades against it.

## Option and configuration

### The option

`transaction_graph_populations` is a key of the served configuration, given as a flat
`--hf-overrides` key (or stored by an already-translated configuration). Its value is a list of
distinct step populations that the deployment expects. An absent key or exactly an empty list is
off. Any other value turns the option on and is validated (Configuration checks) before `N` is
computed, so a malformed value such as `63` or `null` is refused, never silently off. One
function, `transaction_graphs_on`, in the module of the configuration checks, implements this
predicate; `registration`'s checks, hooks, dependency gate and memory contributors call it too.

The largest entry, `N`, fixes the cell inventory: one cell at every count from 1 to `N`
(Cells). The other entries change no capture; they
are validated and recorded in the configuration identity, so `[63]` and `[1, 31, 63]` capture the
same cells. Example (320 ms, `max_num_seqs` 64):

```json
{"transaction_graph_populations": [64]}
```

### Steps and rows

A step's **row plan** is every row the runner scheduled for model execution, at its scheduled
position, with its binding and host-produced vectors. Core lays a step's tokens on one axis: row
`i` owns the **token positions** `query_start_loc[i]` to `query_start_loc[i+1] − 1`. Row `i`'s
**step position** is its index `i` in the row plan, from 0 to `P − 1`, where the **population**
`P` is the number of rows. Every unit the plugin packs is one token (`session`, Packer), so on
plugin-packed input every step is a **one-token step**, in which row `i`'s one token position is
`i`. Only a direct engine client can schedule a **multi-token row**; planning fails it
(REG-STATE-014), and the step's other rows still read and write at their own positions.

A row that planning fails (a multi-token row, a foreign-geometry unit, or another fault its
request's own inputs cause; `registration`, Error boundary) is a **planning-failed row**. It stays
in the row plan at its position with its planned-rejection bit set, joins no CHUNK bucket, and
fails its request through `take_failed_requests`. Every other row is a CHUNK row. A step's
**CHUNK count** `K` is its number of CHUNK rows, `K ≤ P`. A step whose every row failed at planning
(`K = 0`, an **all-failed step**) runs no transaction: the model state checks the failed latch (a
latched worker raises), writes the rejected-row output for each row into the step's output slot,
and fails the requests. It replays no cell and counts no fallback. It makes no verification check,
because verification protects cell replay, which the bypass never reaches.

### Configuration checks

With the option on, the configuration must satisfy every condition below. A failure of a
transaction-graph condition is a configuration error that names `transaction_graph_populations`,
the condition, the rejected value and the remedy. The shared runner and platform conditions are
reported as `registration` states them (REG-ENG-005, REG-ENG-006). Scheduling, the runner modes
that core reduces to NONE and the geometry are not conditions of the option.

| Condition | Rule |
| --- | --- |
| Populations | A list of `int` values (not `bool`), distinct, each in `1 … min(max_num_seqs, max_num_batched_tokens)`. A limit core has not yet resolved when the configuration hook runs bounds nothing there; model-state construction applies the full bound. |
| Admission limit | Every entry is at most the number of requests core's scheduler admits into RUNNING: `max_num_active_seqs` when set, otherwise `max_num_seqs` (`vllm/v1/core/sched/scheduler.py:154-161`). A larger entry declares a population that can never run. Remedies: a largest population of at most the limit, or a larger `--max-num-active-seqs` (at most `max_num_seqs`) or none. |
| Block count | Under `num_gpu_blocks_override`, `override − 1` (the non-null pages) is at least the admission limit. Core's scheduler refuses to start when the cache holds fewer state pages than requests that can be active, with "Lower max_num_seqs or enlarge the cache." (`scheduler.py:168-179`), but core builds it after both captures. Under every other KV-cache sizing the serving capture's pool-access check makes the comparison with the layout's page count (Rules of the capture call). |
| Segment arms | The encoder arm is graphed (`dense-graphed`, the compiled arm and the default from v0.2.0rc2, or `eager-graphed`) and the decoder arm is `dense-graphed`, configured or written by card translation (REG-CARD-008). An unset key resolves to an eager arm and is refused, as is every other arm. |
| Runner | `enforce_eager` off. The hook configuration's `cudagraph_mode`, compilation-mode and platform conditions are `registration`'s (REG-ENG-005, REG-ENG-006); this function does not repeat them. |
| State layer | The running core's `ModelState` defines `state_group_layouts`. Refused on a core without it (remedy: remove `transaction_graph_populations`). |

**Geometry.** The option accepts every geometry `registration` resolves at startup
(`served_lookahead`: lookahead 0, 1, 3, 6 or 13). It captures cells for that one geometry. When
`served_lookahead` raises, `registration`'s own check reports it (REG-LA-001).

**Scheduling.** Every `async_scheduling` value is accepted. Under asynchronous scheduling the
worker launches a step while up to `max_concurrent_batches − 1` earlier steps are in flight; the
chain's fixed-address outputs are rings sized from that bound (Asynchronous scheduling).

**`--enforce-eager`.** Core runs no capture hook under `--enforce-eager`, so the option on with
`--enforce-eager` is refused, naming both. Once the option is a default at some geometry, the
default resolves to off there with one INFO line naming the reason, and an explicit value is still
refused.

**Core without the hooks.** `registration` refuses a core that lacks #67583's model-state hooks
(HLD Constraints, Engine); this component assumes them.

### Where the checks run

The checks are one function, `transaction_graph_config_errors`, in a module that imports no vLLM;
it returns the violated conditions and changes nothing. Whether the running core's `ModelState`
defines `state_group_layouts` (a property counts) is a capability that its callers determine
through `engine_flags` and pass in. `registration`'s post-override validation includes its result
in the single `ValueError` that lists every failed check (REG-VAL-003), so a misconfiguration fails
in the API server before any worker starts. The model state's construction runs it again against
the final engine configuration, because core resolves `max_num_seqs` and `max_num_batched_tokens`
after the configuration hook.

### Option-off baseline

Every comparison in this design ("the graphs-off transaction", "graphs-off run") is against
**baseline `B_hook`**: the same engine configuration with `transaction_graph_populations` absent.
For the qualification that is the README's serve command at the geometry under test: no runner
flag and no scheduling flag (asynchronous scheduling, a runner mode that core reduces to NONE, no
`--enforce-eager`), with the default segment arms captured through the hook, the same
`encoder_capture_sizes`, geometry, batching limits, dtype, device and KV-cache sizing, so the
option changes exactly one setting.

## Step chain

### Launches

A covered step of `K` CHUNK rows at the server's geometry replays one cell, the cell keyed
`(g, "chunk", K)`, `g` being the geometry index of the server's lookahead. The cell is one CUDA
graph of the whole streaming transaction over exactly `K` CHUNK rows (`advance.model_rows_body`
and its predicated scatters), captured flat: the encoder and decoder segments run inside it as
their kernels, over the storage of the entries the graphs-off step replays for `K` rows, `E(S(K))`
and `D(t(K))`, and the cell launches no nested graph. `t(K)` is the decoder tier the graphs-off
step uses for `K` rows: the smallest tier at least `K`
(`vllm_nemotron_asr_streaming/nemotron_asr/decode_graph.py:23-33`). The cell's work, in order:

- reads the step arena (Step arena) and, for each of its `K` rows, gathers the row's state by its
  block ID (a fresh row's zero-initial state from the null page), reads the failure mark on the
  row's page and runs the frontend over the `K` rows;
- stages the rows into rows `0` to `K − 1` of the storage of `E(S(K))` and rows `K` to `S(K) − 1`
  as REG-MEM-031's masked rows, by the code a served padded replay of that entry runs, and runs
  the encoder's kernels;
- stages the decoder's inputs for all `t(K)` decoder rows by the dense decoder's own staging (the
  live rows' gathered predictor state, last label and frames; for rows `K` to `t(K) − 1` zero
  lengths, zero `h` and `c` and the blank label, `decode_graph.py:534-546`), which writes the frame
  input in full, and runs the decoder's kernels;
- builds each live row's projection and outputs, writes the label payload, `num_sampled` (a count
  above the row bound for an over-bound row), the failure flag and the status of every row of the
  step into the step's output slot, writes the rejected-row output for each planning-failed row,
  and runs the predicated scatters (Failure mark).

No host work runs between the arena upload, the two static-input copies and the launch: the host
issues them on the runner stream in that order and returns. The cell has no pad row: its rows are
exactly the step's `K` CHUNK rows, and the only padding is the encoder's masked rows and the
decoder's padding rows, which the graphs-off step stages for `K` rows in the same way.

Cells keyed by encoder capture size, with a prepare-to-encoder graph and a decoder-to-scatter
graph around the segment graphs and pad rows filling the bucket to `S(K)`, are Future roadmap
item *per-S cells*.

### Step arena and static inputs

The binding owns, outside the graph pool, buffers that every cell reads or writes at fixed
addresses. `P_max` is `registration`'s largest planned step, `min(max_num_seqs,
max_num_batched_tokens)` (`registration`, Output ring); this component uses that one definition.

- **Step arena.** One device `int64` buffer holding, for up to `N` arena rows (the step's live
  CHUNK rows in ascending step position), every per-row vector the cell reads: block ID, step
  position, fresh bit, geometry, admitted and prior prompt rows, per-row cadence frames, endpoint
  fields and the label-confidence bit, then the rows' initial books; the step's output-slot index
  (Output ring); and, for the `P_max` step positions, the planned-rejection mask. The cell at `K`
  reads the first `K` arena rows. The host packs the arena into a pinned host buffer and uploads it
  with one host-to-device copy (Host arena ring).
- **Step static inputs.** `ids_static[P_max]` and `embeds_static[P_max, H]`, `H` being the carrier
  width. Before the launch, two device copies write the step's `input_ids` and `inputs_embeds`
  into their first `P` rows; the cell gathers its rows by the arena's step positions.
- **Constant row vectors.** The all-true CHUNK mask, the all-false rejection mask and the row
  index, each of `N` rows, which the cell at `K` reads in their first `K` rows.
- **Intermediates.** A cell's gathered state, failure marks and frontend results are internal
  allocations of its one graph; no graph-pool intermediate is live across a launch boundary, and
  the encoder bank and the decoder's inputs and outputs belong to the segment bindings.

The device arena and the static inputs are single. **Runner-stream
ordering invariant:** every write and read of them, by a covered step's upload, copies and launches
or by a graphs-off step's segment-graph staging, is issued on the runner stream, so each step's
accesses follow every earlier step's. A graphs-off step does not read the arena, and it writes the
shared segment entries in full before reading them (TXG-FAIL-007). Covered, fallback and
all-failed steps may therefore alternate in any order with up to `B` steps in flight. A test
alternates covered, `signature`-fallback and all-failed steps with `B` steps in flight and requires
every step's outputs and pages to equal the same steps run one at a time.

### Execute order

`execute` runs in a fixed order:

1. the failed latch (Failure containment);
2. that post-warmup verification has passed in the worker;
3. the process constants (Process constants);
4. classification from the CPU plan, including the mode reasons;
5. the prepare phase over the whole row plan, which packs the arena into the next pinned host
   buffer after waiting on that buffer's event;
6. the signature of the needed cell;
7. the cell's graph object;
8. the arena upload and the static-input copies;
9. the cell's launch;
10. the counters.

A call declined at step 4 or 6 increments its fallback counter and returns for the graphs-off
transaction. A call while the binding is latched raises at step 1 (Failure containment), leaving
the latch set and running neither path. A call before verification passed raises at step 2, naming
the lifecycle defect and running neither path, without latching the binding. An exception at step
3 or 7 latches the binding and propagates; a cell graph lost after classification at step 7 is one such case, as is a
missing graph found by post-warmup check 3. At step 4, 5, 6 or 8 an exception propagates with
resident state unchanged and the binding unlatched; from step 9 on it latches the binding and
propagates. On the target core every exception that leaves the forward or a model-state method
ends the engine (`registration`, Exceptions), so "unlatched" describes the binding, never a
surviving worker. A test raises at step 8 while earlier steps' outputs are outstanding, and checks
that the binding is unlatched at the raise and that the engine terminates with `EngineDeadError`
to its clients. All structural validation, the signature and every buffer precede the first
launch, and a covered step allocates no device memory.

### Output order

The arena lists the bucket's live rows in ascending step position, which is the order of the
graphs-off transaction's CHUNK bucket, so the frontend, encoder and decoder see the same rows in
the same order. The cell writes each live row's outputs at its step position in the output slot,
so the slot is in row order when the cell finishes. A planning-failed row's position receives the
rejected-row output and a set failure flag through an elementwise select on the arena's
planned-rejection mask over all `P_max` positions, a fixed-shape operation.

## Cells and coverage

### Cells

A cell is keyed `(g, "chunk", K)`: `g` is the geometry index of the server's lookahead (0 to 4 for
lookahead 0, 1, 3, 6 and 13, that is 80, 160, 320, 560 and 1120 ms), `"chunk"` the one cell kind,
and `K` a live CHUNK-row count. The model captures one cell at each count from 1 to `N`, whatever
the served `encoder_capture_sizes`: 64 cells at `N` 64. The cell at `K` serves every step with `K`
CHUNK rows, whatever its planning-failed rows; it writes the output ring slot its step took, and
the planning-failed rows' positions through its rejected-row select.

### Equality with the graphs-off step

**Claim.** For a one-token row plan `R` of `K` CHUNK rows and any planning-failed rows, a replay
of the cell at `K` and the graphs-off transaction `T(R)` agree bit for bit at every row: the
outputs in the output slot and every resident page of the row's slot.

**Proof sketch.**
1. The prepare phase runs once on `R` in both paths and produces the same host vectors.
2. The encoder runs over the storage of the entry of size `S(K)` with the same live rows and the
   same masked rows in both paths (REG-MEM-031), staged by the same code, so it receives identical
   tensors and runs the same kernels.
3. The decoder runs over the storage of `D(t(K))` in both paths, staged in full by the dense
   decoder's own staging, so it receives identical frames and identical other inputs: the live
   rows' state, and the padding values that staging writes.
4. The gathers, the failure-mark read, the projection, status and the label payload are row-local:
   a gather by the row's own block ID or of the null page, an elementwise operation along the row
   axis, or a reduction along a non-row axis.
5. Each predicated scatter writes a row's own page under its own status. Pages are unique across
   `R`, so the scatters touch disjoint pages.
6. The frontend runs over the same `K` rows in both paths.

The argument fails if the glue gains a cross-row operation, if the decoder tier is keyed by
anything but the CHUNK count, or if two rows could share a page; the tests below detect each. `encoder_capture_sizes` `"exact"` (`S = K`)
is a padding-free reference: its transcripts equal the `"vllm"` run's, but it is not a bitwise
control for it, because the encoder runs at another size (REG-MEM-034 governs that comparison under
batch-invariant mode).

**Tests.**
- *Cell equals graphs-off step.* At every `K` from 1 to `N`, a replay equals `T` of the same plan with block indices, row orders,
  prompts and freshness that differ from the capture rows, outputs and pages compared bit for bit.
- *Cell equals its eager reference.* At the same plans, a replay equals the same work run eagerly
  at `K` rows with the encoder and decoder segment graphs replayed by their bindings.
- *Decoder frames.* After the encoder runs in the cell at `K`, rows `0` to `K − 1` of the decoder's
  frame input hold the valid prefix and rows `K` to `t(K) − 1` hold zero, when a larger cell
  sharing the tier ran first and left those rows nonzero.
- *Live rows only.* The cell scatters only live rows: planning-failed rows leave every page as the
  cell found it, and block 0 is never written.
- *Split steps.* A step whose CHUNK rows sit beside planning-failed rows equals `T`: the cell at
  `K` writes the rejected-row output at the planning-failed rows' positions.
- *Fresh rows.* With the recycled pages of fresh rows filled with sentinel patterns (NaN, ±Inf,
  random bits) as the transaction starts, the failure mark among them set, every output and status
  equals the run with zeroed pages.

### Coverage and classification

`classify` reads the CPU row plan and returns the cell the step needs, or the reason it has none.
A scheduled step with at least one CHUNK row, not in the memory-profile mode, is **covered** when
it is a one-token step, `K ≤ N` and the cell at `K` holds a graph whose signature matches the
step. A step that is not covered runs wholly as the graphs-off transaction and is counted under
`(reason, kind, count)`, with `kind` `"chunk"` and `count` `K` for `chunk-uncovered`, `uncaptured`
and `signature`, and `None` for both otherwise:

| Reason | Meaning |
| --- | --- |
| `multi-token` | the step holds a multi-token row, which planning failed; assigned before every other reason. The cells address rows by step position, which equals the token position only in a one-token step. Only a direct engine client produces such a step |
| `chunk-uncovered` | `K > N`; reachable only with `N` below the admission limit |
| `signature` | the cell's structural inputs differ from the captured ones (named field) |
| `uncaptured`, `empty`, `memory-profile` | a needed cell with no graph, no real rows, or the profile transaction; defensive and unreachable: startup captures every cell, the model state runs no transaction for a cleanup-only or all-failed step, and the profile transaction runs on a profiling dummy step, which never calls `execute` |

`execute` counts each declined step once; the caller that then runs the graphs-off transaction
adds no count, and a dummy step is never counted. With `N` equal to the admission limit, no step
is `chunk-uncovered`. On plugin-packed input, which carries no endpoint policy and packs one token
per unit, every step that reaches transaction execution is covered, and a nonzero fallback count
there is a defect to investigate. The first `signature` fallback per field logs one WARNING naming
the field.

### Endpoint arguments

The forward gives every transaction it runs on a real step the endpoint book pool and the EOU
token ID, with the option on or off, so the transaction always runs with `endpoint_enabled` true,
as in `B_hook`. Every cell is captured that way and runs the *endpoint bookkeeping* exactly as the
graphs-off transaction does: the endpoint book of each clean CHUNK row with a policy (schema v3:
`hist`, the 64-frame blank bitmask, `seen` and `has_label`; PORT-SEG-002) follows its observed
output, and a row without a policy neither reads nor writes its book: its gather reads the null
page (block 0) and its scatter is skipped, with every shape fixed. A row's endpoint policy (`extra_args["endpoint_policy"]`, REG-STATE-020), as the
window `T` with the `K` and window mask the host computed at admission, and its `label_confidence`
bit are per-row inputs in the step arena, so a step whose rows carry policies, with a different `T`
per row, or opt into confidence replays its cell: the cell runs the decision, appends the EOU token
and writes each label's values (`registration`, Output ring) with no fallback. The model has no forced-EOU path; a row whose scheduled token is the
bare EOU token fails at planning (`registration`, Error boundary).

## Asynchronous scheduling

Core keeps at most `max_concurrent_batches` steps in flight
(`vllm/v1/engine/core.py:248-254, 888`): 1 under synchronous scheduling, and
`async_scheduling_depth` under asynchronous scheduling with pipeline parallelism 1
(`vllm/config/vllm.py:649-655`). It processes outputs in launch order. Call that bound `B`.

### Output ring

The step's outputs live in one slot of a device ring of `B` slots (PSTATE-FAIL-007): the label
payload, `num_sampled`, the failure flag and the status. An over-bound row reports its count in
`num_sampled` (`registration`, Row bound). `registration` owns
the ring: it defines each slot's contents, allocates the ring before any capture, accounts for it
and releases it (`registration`, Output ring). The ring is not one of this component's
binding-owned buffers, and no hook of this component allocates or releases it. `registration`
advances the slot counter once per real step, at `prepare_inputs`; a dummy run advances nothing
and writes nothing, because `dummy_sampler_run` returns without a sampler pass (`registration`,
Output ring). The host writes the step's slot index into the step arena; `Post(S)` reads it there
and indexes the ring with it, so the slot is device data and no cell bakes in a slot. A slot is free
at every launch, because core launches a step only while fewer than `B` are in flight and
processes outputs in launch order. Only the step that holds a slot writes it.

The outputs need a ring and not a fixed buffer, because the runner masks `num_sampled` in place
(`model_runner.py:2445-2452`) and copies the step's outputs to the host on its output-copy stream
(`async_utils.py:153-165`) while the next step's chain may already run; a fixed buffer would race
the next replay. `Post` writes the outputs directly into the slot, so the chain stays at four
launches. A test delays the output copies across steps whose rows emit different label counts and
checks every step's copied outputs.

### Host arena ring

The device arena stays single (Step arena). The pinned host side is a ring of `B + 1` buffers,
each fenced by an event recorded after its upload, as `registration`'s rule for every pinned buffer
a host-to-device copy reads requires (`registration`, Steps in flight): while the host packs the
next step, up to `B − 1` earlier steps are in flight and the current step's upload may still be
pending, so `B + 1` buffers leave one free to fill, and the host rewrites a buffer only after its
event completes. That wait is the one host wait in `execute`; it waits for an upload, never for a step's commit.

### Failure mark

A stream's failure must stop every later row of that stream, including a row launched before the
host learns of the failure (PSTATE-FAIL-005). The mark is a component of the stream's page that
`registration` names (`registration`, Failure). `Pre(S)` reads it for each live row from the row's
own block through `registration`'s fresh-row select, `where(is_fresh, 0, gathered)`, so a fresh row
on a recycled page that still carries an earlier owner's mark reads no mark. A row whose read mark
is set gets a nonzero status. `Post(S)` predicates each row's full scatter on a zero
status. For a live row with a nonzero status it writes only the failure mark into the row's page,
and never into block 0: the predicate also requires the row's block ID to differ from
`null_block_id`, which excludes pad rows and capture rows. A planning-failed row is failed on the
host: planning sets the request's planning-failed flag, which `remove_request` clears, and the
model state fails every later row of that request at planning (`registration`, Error boundary), so
the request needs no device mark.

### No commit wait

The model state prepares a step without waiting for the previous step's commit. `postprocess_state`
reads no device status and waits on no event: the step's statuses reach core through the sampler's
failure flags, which the runner copies after `postprocess_state` returns (PSTATE-FAIL-009). The
model state sets no limit of its own on the steps in flight; core's bound `B` is the only one
(`registration`, Steps in flight).

## Freshness and the null page

### Fresh rows

A fresh row is a stream's first row (`num_computed_tokens` 0). Its state starts from plan
authority: zero encoder, frontend, predictor and endpoint state, and the page's book fields
holding the blank last label, the admitted prompt and the geometry. The page holds no replay
queue, queue head or length, pending echo or expected label (`registration`, Input-driven streams, One row kind). Before the transaction, the model initializes
every fresh row's page (REG-STATE-010), whether or not the row later fails at planning or is
rejected, so that a fresh page never exposes an earlier request's state.

`Pre` reads the zero state from the null page. It computes each row's initial-state index,
`where(is_fresh, null_block_id, block)`, and gathers every zero-initial state tensor by that index,
so a fresh row reads the null page and a continuing row its own page. The book row's initial value
is not zero: `Pre` gathers it by the row's own page and selects `where(is_fresh, initial,
gathered)` as that gather's first consumer. A fresh row's outputs, status and stores therefore
never depend on its recycled page. Every scatter names the row's own page. Fresh and continuing
rows stay in one bucket, so freshness never changes the encoder's batch dimension.

### Null page

The null page is the page of block `null_block_id` (vLLM's `NULL_BLOCK_ID`, block 0) in every
component pool. Core allocates the KV cache zeroed and allocates the null block to no request, so
the null page starts as zero bytes. The model keeps it that way: structural preflight refuses the
null block ID for a real row, the row plan's CUDA-graph padding entries never enter the
transaction, a predicated scatter and the failure-mark write store only to a row's own page and
never to block 0, and capture rows, pad rows and the scatter warm-up's row name block 0 and are
rejected. No transaction, cell replay or capture therefore stores to it (TXG-MASK-007). That
read-only gather is the one access outside the rows' own pages that `registration`'s state access
rule permits (REG-STATE-003). A cell bakes the null block ID into its gathers, so the ID is part of
the cell's signature.

### Exactness obligations for masked rows

For each case below, a covered step's outputs, statuses and resident pages equal the graphs-off
transaction of the same row plan bit for bit.

- **Valid-input cases**, which plugin-packed streams and route-delivered files produce: a stream's
  first row among continuing rows; a regular chunk; a silent chunk that emits no label; a final
  tail with samples; an empty final tail (zero samples, `final_tail` set); a one-chunk stream
  (first and final in one row); and a split step, whose `K` CHUNK rows sit beside planning-failed
  rows. Qualification workloads cover them (Workloads); on input-driven streams their split steps
  take the planning-failed rows from a test-only injection (Workloads, Minimum case coverage).
- **Fault cases**, which valid input never produces: a final tail of at least one chunk's samples,
  rejected while the other rows commit; a row whose page carries the failure mark; a row after its
  stream's final tail; planning-failed rows beside CHUNK rows. The fault-injection procedure
  covers them (Qualification).

## Geometry rows

At lookahead `L`, a regular chunk is `C = 8(L + 1)` mel frames of `1280(L + 1)` samples. Each CHUNK
row's frontend target is `(c + 1) · C` for the stream's applied-input count `c`, which the
model keeps on the page (the `registration` design, sequence rule); a final tail ignores its
target, and a final tail of `1280(L + 1)` samples or more is rejected with
`ROW_STATUS_FINAL_OVERSIZE`. Every row, a stream's first (`c = 0`) included, takes the geometry's
`P`-frame mel-tail prefix (8 frames at 80 ms, 9 otherwise) and drops the configured pre-encode
outputs (the `registration` design, Frontend geometry); each row's encoder length is its own,
clamped at zero, and zero when the row produced no new frames. Decode reads at most the first
`L + 1` encoder frames. These are per-row device values
within one cell. They are the acoustic transition's behaviour with the option off; this component
states them because its cells must reproduce them at every geometry, and they add no requirement
on the transition. A row that arrives after its stream's final tail fails on the device and is
reported as a model failure (`registration`, Failure); the chain reproduces that status and stores
only the failure mark.

## Capture

### Signature

A cell's signature covers every structural input its graphs bake in: the geometry, `S`, `t(S)`,
the control token IDs, `endpoint_enabled`, the evidence-capture flag, the emission adapter's callable
identity, the identities and buffer addresses of the segment graph entries `E(S)` and `D(t(S))`,
the resident pool layouts (address, shape, strides, dtype), the null page's block ID, the carrier
width, `B`, and the layouts of the step arena, static inputs, inter-launch buffers and output ring.
For the resident pool layouts, a step's view matches the cell's entry when it *fits* that entry:
the same address, page shape (every dimension after the first), strides and dtype, and a first
dimension no larger. The extensible KV cache's growth rebinds the views over the same pages with
no more pages than the cell captured, which fit. The host computes the signature before the upload.

Callables compare by `(id(__self__), id(__func__))` for a bound method and `id` otherwise. The
segment bindings keep each graph entry for their lifetime, so an ID is stable and never reused.

### Host control flow inside `Pre` and `Post`

The glue's host control flow depends only on the cell key and the signature: `endpoint_enabled`,
`S`, `t(S)`, the geometry's lookahead and hop, the decode output widths and the evidence-capture
flag (always off on the replay path). Any further host-dependent branch joins the signature or the
cell key before its cell is captured. Per-row protocol state (first row, final tail, sample count,
fresh and live bits, the planned-rejection mask, the slot index) is device data. A host-to-device
staging copy issued while a cell's capture is active raises, because a captured copy would replay
a frozen pinned source.

### Capture procedure and the replay-cell oracle

Capturing one cell runs, on core's capture stream: an eager reference of the whole chain on `S`
capture rows that the transaction rejects (so no page is stored), with the segment graphs replayed
between the eager glue; three warm-ups of the chain; the capture of `Pre(S)` and of `Post(S)`; and
one validation replay of the four launches. The cell is published only if the replay's outputs
equal the reference's bit for bit and, in every component pool, the null page equals bit for bit
the call's snapshot of it, a host copy of block 0 taken once at the start of the call's
transaction-graph part (before the scatter warm-up). The pages are compared before the outputs.

Every capture row names block 0, the only page core guarantees backed at every capture. The
capture rows' plan passes the structural preflight in its capture-only mode, which requires every
row to name the null block ID and the live set to be empty, and waives, for those rows, exactly
three row checks: the refusal of the null block ID for a real row, of a block ID named by two rows,
and of a block ID outside the live set. A scheduled step's plan never takes that mode. A capture
row carries a zero envelope header (`ROW_STATUS_ENVELOPE`), and capture rows alternate their fresh
bit, so the self-check exercises both arms of the book select. The initial-state index's two arms
both name block 0 there, and a cell that baked a page address instead of reading the arena's block
IDs would read and write block 0 on every replay, which the self-check cannot see. Both defects are
left to the replay oracles: the *Cell equals graphs-off step* test replays each captured cell on
fresh rows whose recycled pages hold sentinel patterns, on continuing rows whose pages hold
nonzero state distinct from the null page, and on a mix; qualification compares every step, pages
included, with the graphs-off transaction.

Before the first cell of a capture call, a scatter warm-up launches, for each component pool and
each projected resident-pool view a transaction passes to the masked-scatter kernel, one row with a
rejected status that names block 0.

Cells are captured largest `S` first, so memory a larger cell's capture allocated and freed is
available to the smaller cells captured after it on the same stream and pool.

### Process constants

The batch-invariant mode, the per-operation FP32 precision settings
(`torch.backends.cuda.matmul.fp32_precision`, `torch.backends.cudnn.conv.fp32_precision`,
`torch.backends.cudnn.rnn.fp32_precision`) and `CUBLAS_WORKSPACE_CONFIG` are constant for the
binding's lifetime. `execute` compares them with their capture-time values at step 3 of Execute
order, before classification, so the check precedes every return, fallbacks included. A change is
worker-fatal: every graph was captured under the old settings, so a fallback would be as stale.
The check reads only the per-operation settings, because the legacy getters raise once a
per-operation value is set.

## Capture lifecycle on the hook

This component owns the transaction-graph part of #67583's hooks; `registration` owns the segment
graphs' part, which runs first in each capture call after this component's entry checks, and which
captures `E(S)` with the decoder handoff copy while the option is on (Cascade obligations).

**Profiling and serving cells.** The profiling capture creates *profiling cells* over the pages of
core's temporary profiling KV cache (the *profiling pools*); they exist only until
`clear_cudagraphs` and no step replays them. The serving capture creates *serving cells* over the
serving pools; they are the only cells a scheduled step replays, and only after post-warmup
verification has passed. The one replay outside a step is each capture's validation replay of
rejected capture rows, inside its own `capture_cudagraphs` call.

| Hook | Transaction-graph behaviour |
| --- | --- |
| `needs_cudagraph_capture()` | True exactly when the platform is CUDA and the configuration selects a hook-captured graph: a graphed encoder arm, the `dense-graphed` decoder, the option on, or a configuration class that declares one (REG-MEM-019). Configuration only. Under `--enforce-eager` the runner does not ask. |
| `prepare_execution_memory()` | Allocates nothing: this component's buffers belong to the captures. |
| profiling forward pass | `registration` runs its profile transaction on the profiling dummy step (REG-MEM-016); it never calls `execute`. No cell is captured or replayed. |
| core's KV-cache binding and `initialize_kv_cache` | Core binds the state layer's views and sets `state_group_layouts` before `initialize_kv_cache`, first for its profiling KV cache when its estimate runs, then for the serving KV cache. This component records nothing there; each capture call reads the layout itself. |
| `capture_cudagraphs(profile_only=True)` | Runs only when core's estimate runs (a profiled budget or a fixed block count, with the extensible KV cache off). Segment graphs, the scatter warm-up, every cell, then the charged margin (Graph memory), over block 0 of the profiling pools, into the pool core passes. |
| `clear_cudagraphs()` | Releases every cell, buffer, signature, recorded layout and the margin the profiling capture created, this component's part before the segment graphs. It keeps the capture record's host integers and tolerates nothing captured. It does not release the output ring, which `registration` owns. |
| `capture_cudagraphs(profile_only=False)` | Its entry checks run first: Ordering, A second serving capture, `registration`'s segment-graph entry check (REG-MEM-024), then whether a profiling capture was required. Then the segment graphs, the scatter warm-up and every cell over the serving pools into core's global graph pool, then the memory comparison. Records the plain-value pool layout for post-warmup verification. |
| `post_warmup()` | Post-warmup verification. Allocates no device memory and replays nothing. |
| scheduled steps | `execute` per step (Execute order). |
| dummy steps | Classified by `prepare_inputs` (REG-MEM-001); never replay and never call `execute`. |
| `shutdown()` | Releases every cell and binding-owned buffer, before the segment graphs, and logs the counter summary; `registration` releases the output ring. Tolerates a model state whose initialization did not complete. |

Under `--enforce-eager`, where the option is refused, core calls none of the capture hooks, and
the transaction-graph parts of the other hooks do nothing.

### Rules of the capture call

- **Pool access.** Cells reach the pools only through the state-group layout that
  `ModelState.state_group_layouts` returns inside the `capture_cudagraphs` call. The
  transaction-graph part starts by checking it: exactly one layout, holding exactly the state
  layer; each component tensor the layer's bound view of the same name and position; and, in the
  serving capture only, a page count of at least the admission limit plus one. A failed check is
  a failure of the pool-access phase (Capture failure messages). The call keeps no layout object
  and no tensor taken from it after it returns, only plain values (address, shape, strides, dtype
  per component, and in the serving capture the page count).
- **Segment graphs first.** A cell at `S` needs `E(S)` and `D(t(S))`, which the segment-graph part
  captured earlier in the same call; a missing entry fails the cell's phase.
- **Stream and pool.** Every capture runs on the `stream` core passes, inside
  `vllm.compilation.cudagraph_pool.capture_pool` with the `graph_pool` core passes. Each of a
  cell's two graphs is a `torch.cuda.CUDAGraph`; the model creates no stream and no pool.
- **Device work.** Before the call returns or raises, it synchronizes the capture stream.
- **Cleanup on failure.** When any failure occurs after the entry checks pass, the call measures
  what it retained so far, discards every object it created (cells, binding-owned buffers and the
  margin first, then segment graphs and their buffers), synchronizes the capture stream and
  propagates the original error with its diagnostics. The propagated error holds no reference to
  the call's tensors or graphs: the cleanup clears the local variables of the finished frames in
  its traceback and in those of its cause and context.
- **Inventory.** With the option off the call captures no cell; with the option on it captures one
  cell per encoder capture size up to `S(N)`, or raises.
- **Ordering.** A serving capture while profiling cells exist, or a profiling capture after a
  serving capture was attempted, is a lifecycle defect and raises at entry. A serving capture is
  *attempted* once a serving call has passed every entry check.
- **Workspace.** The option allocates nothing from core's workspace.

### Warm-up domains

Core enables JIT monitoring after the startup warmup. A scheduled step, replayed or graphs-off,
compiles nothing those monitors observe, for these warmed domains:
- **Masked-scatter kernel.** The plugin's Triton scatter specializes on each resident-pool
  argument's device, dtype, page size, strides, launch configuration and 16-byte alignment, not on
  the page count. The scatter warm-up launches every component pool and projected view a
  transaction passes, and each cell's eager reference launches the views its glue passes, so every
  argument a scheduled step passes was launched before monitoring starts.
- **Glue at every cell size.** Each cell's eager reference and warm-ups run the glue at `S`.
- **Segment graphs.** The encoder at each capture size and the decoder at its tiers
  (`registration`).

A test runs the reachable fallback class (`chunk-uncovered`) after startup under `jit_monitor_mode` `error` and requires no monitored
compilation.

### A second serving capture

A serving capture after a serving capture was attempted, whether or not the attempt succeeded,
raises at its entry, naming the option and stating that recapture over live pools is not
supported; the recovery is an engine restart. The binding's latch and any existing graphs stay as
they were until `shutdown`, and core treats the propagated error as worker-fatal. `registration`
refuses elastic expert parallelism and sleep mode, so the path is unreachable in a supported
configuration.

### Repeated bindings

Core binds the state layer's views again when its extensible KV cache grows, once, after
post-warmup verification and before the first request, over the same pages with the final page
count. When core binds the views after a serving capture was attempted, the state layer reports
them to the binding. Views that fit the layout the serving capture recorded change nothing: the
cells address held pages by block ID, and every block ID the scheduler assigns is below the bound
count. Views that do not fit latch the binding and are worker-fatal. The comparison uses the plain
values the serving capture recorded; the binding does not read the accessor outside a capture
call. A row's slot is checked on the host against the bound views' first dimension
(REG-STATE-003), never against the layout's page count.

## Graph memory

### Measurement

**Retained bytes** of a span are the drop in driver free memory (`torch.cuda.mem_get_info`) across
it, each reading taken after synchronizing the capture stream and releasing the allocator's unused
cached blocks. `registration` owns the one implementation of this measurement, of the charged
margin, of the required-capture predicate and of the aggregate comparison (REG-MEM-027); this
component calls it. Each capture call records:
- the **call total**: the whole `capture_cudagraphs` call, segment graphs, cells and (profiling
  capture) the margin;
- the **transaction total**: the span from the scatter warm-up to the last cell, excluding the
  margin;
- per cell, its incremental growth in capture order (diagnostic: under shared-pool reuse it
  depends on the cells captured before it);
- the call's **transient peak**: the allocator's peak reserved bytes over the call, with peak
  statistics reset at its start, less the reserved bytes at its start;
- the page count of the call's state-group layout.

The record also holds `PYTORCH_CUDA_ALLOC_CONF`, `CUBLAS_WORKSPACE_CONFIG` and the PyTorch, CUDA
and driver versions. Figures only a profiling capture produces are marked not applicable, never
zero, when none ran. Under the extensible KV cache the record also holds the final bound count, as
a field separate from the capture layout's page count.

### When core's estimate runs

Core subtracts from the budget what its profiling capture window retains. Core runs its estimate
under a profiled budget or a fixed block count with the extensible KV cache off; under the
extensible KV cache, core's default sizing, its estimate returns 0 without a profiling KV cache
(`profile_cudagraph_memory`, `vllm/v1/worker/gpu/cudagraph_utils.py:1001`). Its profiling KV cache
holds the override's block count when one is set, otherwise `min(max_num_seqs,
max_cudagraph_capture_size) or 1` blocks (`_init_minimal_kv_cache_for_profiling`,
`cudagraph_utils.py:1157`). The profiling capture runs the serving capture's procedure on the same
cells over block 0 of those pools: every capture row names block 0 and is rejected, so a cell's
allocations depend on its rows, not on the pools' page count. The profiling capture then allocates
a **charged margin** of `m` bytes, held until `clear_cudagraphs`; the drop in free memory across
that allocation is its **retained charge** `r`, which core's reading charges.

The margin covers the rounding by which a serving call can retain more than an identical
profiling call, which arises per allocator segment over the whole call. Its starting value,
64 MiB, is an empirical allowance; the first A40 measurement replaces it (Deferred 2). After the
serving capture, startup fails when the serving call total exceeds the profiling call total, which
includes `r`.

A second capture in a process reads far less than the first. On an A40 at `N = 63`, the serving call
total was about 2.7 GiB (80 ms) and 3.0 GiB (160 ms) below the profiling call total less the margin
([evidence](../../evidence.md#graph-memory-and-capture-time)). That is too much for rounding. The
likely cause is that the first capture, its eager warm-ups included, takes device memory outside
PyTorch's allocator that is not returned when its graphs are released; NVIDIA
[describes](https://forums.developer.nvidia.com/t/cuda-graph-memory-reservations/233369) this for CUDA
graphs. The serving reading leaves that memory out, so the comparison above cannot see it.

The model therefore reads free memory once more in `clear_cudagraphs`, after both graph families and
the margin are released and while the profiling KV cache still exists. The **kept** memory is the
free memory at the start of the profiling call less that reading, never below 0. The two families
share core's graph pool and one call, so it is one figure for the call, added to the serving call
total once and to neither family's own total. When `kept + serving` exceeds the profiling call total,
the model logs one WARNING with the figures and the remedies, and startup continues.

The profiling totals survive `clear_cudagraphs` as plain numbers in the capture record, beside `m`,
both raw free-memory readings around the margin, `r`, `kept`, `kept + serving` and the absorbed
rounding `kept + serving − (profiling − r)`.

Core's estimate charges what a capture retains, not its transient peak. The serving capture runs
after the state pages and KV cache are allocated, so its peak must fit beside the memory resident
at that capture.

### When core's estimate does not run

When the serving capture begins, the model decides from the worker's effective cache configuration
whether a profiling capture was required: exactly when the effective `kv_cache_memory_bytes` is
unset or 0, `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` is not 0 and the effective extensible KV
cache is off (REG-MEM-027). The capture record holds those effective values and the reason.
- **Measured absence** (the effective extensible KV cache on). Core sizes the KV cache from the
  free memory it reads after the captures and `post_warmup`, so the graphs are charged by that
  reading. The serving capture logs one INFO line saying so, with the call and transaction totals.
- **Expected absence** (not required, the extensible KV cache off). The serving capture logs one
  WARNING: the transaction graphs and segment graphs were not charged to the budget; the reason
  (the fixed budget value and whether a startup plan set it, or the estimate's setting); the call
  and transaction totals; and that the budget must leave room for them.
- **Unexpected absence** (required, but no profiling capture ran). Startup fails at the serving
  capture's entry, before any graph is captured, naming the configuration that should have run
  the estimate.

### Capture failure messages

A failure in a capture call's transaction-graph part, after the entry checks and before the
aggregate comparison, raises an error chained from the original exception. It names the option,
its value and `N`; the capture (profiling or serving); the phase that failed (pool access,
binding-buffer allocation, scatter warm-up, a cell's eager reference, warm-ups, capture or
validation replay, or the margin allocation); the failing cell (geometry label, `S`) only when the
phase belongs to a cell; the totals retained so far and the transient peak; the KV-cache sizing;
the allocator settings; and the remedy for its case:
- pool access with too few pages, in the serving capture: a block count or budget that holds at
  least the admission limit plus one state pages, or a lower admission limit with the largest
  population at most it; never a smaller budget;
- pool access that finds core's state-group layout contract broken: no configuration remedy; the
  error names the broken condition;
- profiling capture, in a later phase: a smaller largest population, a smaller `max_num_seqs`, or
  the option off;
- serving capture, fixed block count, in a later phase: a profiling-capture remedy, or a smaller
  `--num-gpu-blocks-override` that still holds at least the admission limit plus one blocks, which
  helps only when the state pages leave too little memory for the capture's transient peak;
- serving capture, fixed budget, in a later phase: a `--kv-cache-memory-bytes` smaller by at
  least the projected remainder (the mean growth of the cells captured in the call times the cells
  not yet captured, stated as an estimate, or stated as unavailable when no cell was captured), or
  a profiling-capture remedy;
- serving capture under a profiled budget or the extensible KV cache, in a later phase: a
  profiling-capture remedy, or, under a profiled budget, a lower `--gpu-memory-utilization`.

The serving-over-profiling failure names both call totals, `m`, `r`, the excess and the allocator
settings, and gives as remedies a fixed `--kv-cache-memory-bytes` that leaves room for the
reported serving total, a smaller largest population, or the option off.

### No growth after capture

Every binding-owned buffer the option uses is allocated during the serving capture. The output
ring is the one buffer the chain writes that this component does not allocate: `registration`
allocates it before any capture and accounts for it (`registration`, Output ring). From `execute` entry
through its last launch, a covered step allocates no device memory, reads no memory statistics,
and runs no device or stream synchronize, garbage collection or cache release. Its one host wait
is on a pinned host arena buffer's event (Host arena ring). Tests check that replayed steps leave
the allocator's reserved and allocated bytes unchanged.

## Post-warmup verification

`post_warmup()` runs after the serving capture and before the worker serves; an exception from it
fails startup. The model checks, in order, against the values recorded at the serving capture,
using only plain values and host state:

1. whether the state layer's currently bound views fit the recorded layout, and the pools' device
   against the encoder parameters' device;
2. the projected resident layout per transaction role (component pool, byte offset, shape,
   strides, dtype);
3. that every cell holds both graphs, that the segment entries each cell replays hold theirs, and
   the callable identities;
4. the address and size of every buffer outside the graphs that they read or write (step arena,
   static inputs, inter-launch buffers, output ring, model parameters and buffers, segment
   bindings' scratch);
5. the process constants.

A mismatch latches the binding as failed and raises. Verification replays no graph, allocates no
device memory and does not enlarge the workspace; its one allocation is a bounded host shadow page
of the state layout, over which check 2 re-runs the model's projection.

## Failure containment

**Per-row rejections are not step failures.** A rejected row has a nonzero status and a set
failure flag. Its page keeps its contents as the transaction found them, except the failure mark
that `Post` writes (Failure mark). For a fresh row those contents are the page as initialized
before the transaction. The step's other rows commit. Core fails the row's request alone from the copied failure flags (PSTATE-FAIL-009). No row
status is recoverable. Such a step neither raises nor latches. A planning-failed row is not such a
rejection: its request fails from `take_failed_requests`.

**Before the first launch**, work touches only binding-owned buffers and host bookkeeping; a
failure there propagates with resident state unchanged and does not latch the binding, except the
process-constant and graph-object failures (Execute order). Either way the propagated exception
ends the engine on the target core (`registration`, Exceptions); an unlatched binding means only
that no resident state changed. The arena and static
inputs are rewritten in full on every step, so nothing outlives the failure. A delayed device fault
that surfaces during a pre-launch copy takes the path of Delayed device faults.

**From the first launch on**, any failure latches the binding: a failed launch or a failure
between launches. The binding latches and propagates the exception. No launch is retried and no step falls
back after a launch, because `Post` may already have scattered. Core's engine loop reports the
engine dead (`EngineDeadError` to clients).

**Delayed device faults.** An asynchronous device fault surfaces at a later synchronizing call,
normally the runner's output copy of this or a later step. It propagates as worker-fatal, without
retry, fallback or attribution to a cell.

**Recovery.** The latch lives in one worker process: every later step there that schedules a row
raises "transaction graphs failed on this worker; a fresh engine is required", an all-failed step
included, because the model state checks the latch before its bypass; only a cleanup-only step
completes. An engine restart builds a new worker that captures again. Qualification tests this
path end to end.

**Output lifetime.** A step's output slot stays valid until core processes the step's output; no
later step writes it before then (Output ring).

**Invariants.** Core frees a stream's page with up to `B` of its rows in flight, initializes the
page for a new owner only in a step launched after the free, and drops the old owner's outputs
(PSTATE-PAGE-008); the runner stream orders the old rows' launches before that initialization, so
no cell sees a page change owner mid-chain. Cells may share graph-pool memory for intermediates
that do not cross a launch (Inter-launch buffers). Segment-binding scratch, the encoder bank and the
decoder's inputs are shared with the graphs-off transaction and among the cells: every call writes
the scratch it reads in full before reading it, the pad rows included (TXG-FAIL-007).

## Observability

- **Counters**, host-only and never synchronizing: captured cells; replays per cell; fallbacks per
  `(reason, K)`; the `K` histogram over every step that reaches transaction execution, covered or
  not, plus one entry at `K = 0` per all-failed step; prologue host time. With the option off the
  reader returns an empty mapping.
- **Reader.** `transaction_graph_counters(worker_or_model)` returns the counters and the capture
  record. It takes a model, runner, worker or engine core in-process, and runs on the worker
  through `AsyncLLM.collective_rpc` under a multiprocess engine (with
  `VLLM_ALLOW_INSECURE_SERIALIZATION=1` in the engine's environment). It raises if it cannot reach
  the model, so an unreachable model is never mistaken for the option being off.
- **Capture record** (per worker): the configuration identity, which names the geometry, the
  resolved `encoder_capture_sizes`, `N` and `B`; the figures and settings of Measurement for
  both captures; the effective cache values that decided whether a profiling capture was
  required; the margin's figures; and capture and verification seconds.
- **Log lines**: one INFO line per capture (cells, `N`, call and transaction totals,
  transient peak, capture time); the WARNING lines of Graph memory and of the first `signature`
  fallback; one INFO line when post-warmup verification passes; one INFO line at shutdown with
  replays and fallbacks by reason.

## Fit analysis

Startup memory under the option has two constraints: the retained memory, which reduces the KV
budget, and each capture's transient peak, which must fit beside everything resident at that
capture. The segment graphs are `B_hook`'s and are captured whether or not the option is on. The
option adds only:

| Part | Size | Status |
| --- | --- | --- |
| One graph per cell | gathers, frontend, staging, the encoder's and decoder's kernels, projection and scatters at `K` rows | unmeasured; cross-cell reuse under largest-first capture unknown |
| Output ring | `B` slots of `P_max` rows (`registration`'s contract) | owned by `registration`; allocated with the option on or off |
| Step arena, static inputs | the arena at `N` and `P_max` rows; `B + 1` pinned host buffers; `ids_static[P_max]`, `embeds_static[P_max, H]` | allocated in each capture |
| Charged margin `m` (profiling capture only) | 64 MiB starting value | design value |

A cell records the encoder's and decoder's kernels again, so graph memory grows with `N`: a flat
cell per count held about 1.96 GB for nine cells at 80 ms in the prototype. The first A40
measurement decides whether Future roadmap item per-S cells is needed.

**Measurement plan.** The first A40 run at 320 ms records, for both captures, the call and
transaction totals, per-cell growth, the transient peak, `m`, `r`, the absorbed rounding and the
capture time, at `max_num_seqs` 64 with `N` 32 and 64.

**Choosing `N`.** Tier 5 runs with `N` equal to the admission limit, so no served step is
`chunk-uncovered`. A deployment may choose a smaller `N` to save graph memory; steps above `N`
then run graphs-off and are counted. Graph memory and the KV blocks it costs are reported and
judged on net effect, with no fixed ceiling (Pete, 2026-12-12).

## Qualification

The HLD's tier 5 (Success Metrics) owns the acceptance contract (Pete, 2026-12-12); this section
gives the procedures that implement it. Tier 5 is met per geometry and per numerical mode (FP32
with batch-invariant mode off, and FP32 with it on; the HLD names both), on an A40, on the
build the release supports (the release core for v0.2.0rc2 to v0.2.0rc4; tier 5 has not run there), under the README's plain serve command at that geometry with the encoder set to FP32 (asynchronous scheduling, no
runner flag, core's default KV-cache sizing), with every comparison against `B_hook`. Geometries
qualify one at a time, in the order 320 ms (the README default), then 160 and 80 ms, then 560 and
1120 ms. A claim names the geometry, the numerical mode and the clauses it met.

Clauses (i) to (iii) apply to steps made only of CHUNK rows.

### Served comparison

At each geometry, one server with the option on and one `B_hook` server, otherwise identically
configured, each serve paced `/v1/realtime` sessions at 32 and at 64 concurrent sessions over the
same preregistered manifest. The option-on runs record zero fallbacks. Transcripts are equal.
Final latency p50 and p90 and TTFS are judged on net effect against the spread of repeated
same-configuration runs. Ready time, graph memory and KV blocks are reported for both servers.

### Workloads

- **Qualification workload `Q`.** Independently paced streams at the server's geometry, driven at
  the transaction level, 2,000 steps at each of the concurrencies 1, `⌈N/2⌉` and `N`. Clips are
  LibriSpeech test-clean utterances in a seeded permutation; each stream slot plays the next one,
  a fresh stream replacing a retired one. A stream starts at its predecessor's retirement time
  plus a delay uniform on `[0, c)`, `c` being the chunk duration, from the seeded generator, and
  offers each chunk when its audio would have arrived. The clock advances by each step's measured
  option-on duration and, when no stream holds an input, jumps to the next arrival. Each step holds
  every stream with a held input, one row per stream (PSTATE-INPUT-007).
- **Mixed workload `M`.** `N` streams in flight at the transaction level: `max(1, ⌊N/4⌋)` file
  slots and the rest `Q`'s streams. A file slot drives a file as the session factory's
  `transcribe_file` feeds it: its decoded samples split into exact chunks of the geometry's chunk samples, all
  available at once, with a last chunk shorter than a chunk and possibly empty, read ahead within
  `max_pending_stream_inputs`. Each file slot takes the next file when its file ends, until every
  file has completed and at least 2,000 steps have run. The files are, in order: one with leading
  and trailing silence, one whose length is a whole number of chunks (an empty final chunk), a
  zero-sample file, one shorter than one chunk, then test-clean utterances from the same
  permutation.
- **Minimum case coverage.** The record counts steps by case. `Q` at concurrency `N` needs every
  cell replayed, at least 200 split steps, and at least 50 steps with a fresh row among continuing
  rows. Every plugin-packed row of an input-driven stream is a CHUNK row, so `Q` and `M` take
  their split steps' planning-failed rows from a test-only planning-failure injection
  (`tests/support/planning_faults.py`): under a preregistered rule, the last row of every step
  whose index is a multiple of the injection period (6) and that holds at least two rows fails at
  planning as a fault of its own request does, that request alone fails, its stream retires and a
  fresh stream takes its slot. The rule reads only the schedule, so a `B_hook` replay of the run's
  clock injects the same rows. Only tests construct the injection; no serve option, environment
  variable or `extra_args` field reaches it, and a test checks that no plugin module names it; `M` needs at
  least 100 steps containing a file's row and at least one step of each valid-input case of
  Exactness obligations for masked rows. Fault cases are not drawn from seeds; the fault-injection
  procedure constructs them. A run lacking a required case is void: it is reported, and the next
  seed of the preregistered seed list runs; an exhausted seed list leaves qualification
  incomplete. A mismatch or fallback in a void run is still a failure.

### Transaction-level driver

The driver runs on the worker of a hook-captured process through a test-only adapter over the
serving pools, which drives the model state's step lifecycle as the input-driven core's runner does: one
`add_request` per stream at its first input; each later input delivered through
`CachedRequestData`, with no model-state call; `remove_request` at the stream's terminal finish;
then per step `prepare_inputs`, the forward on the runner stream, and `postprocess_state`, which
waits for nothing. It keeps up to `B` steps in flight, collects each step's outputs from its output
slot on a copy stream in launch order, and never waits for a step's commit before preparing the
next. The adapter assigns each stream, at its first input, the lowest free block above block 0 and
below the final committed block count, keeps it until the stream's terminal finish, and reuses it
only in a step launched after the free.

For the exactness clauses the driver runs every step both replayed on the serving pools and as
the graphs-off transaction on a detached copy of the state layer's bound views, the copy and the
reference issued on the runner stream in step order before the step, and compares the outputs,
statuses and every page the copy holds. The copy holds block 0 and one page for each request the
run can hold. A final committed block count below that extent fails the run before its first step.
Every other committed page is digested in place (SHA-256 over bounded chunks, each carrying the
view's identity and the chunk's offset) before the run's first step and after its last; a changed
digest fails the run. Under the extensible KV cache the run reserves a preregistered test-only
headroom through a `--gpu-memory-utilization` below 1.0, never a fixed budget, sized from the copy's
page count times the bytes per page plus a stated margin for core's non-torch reserve, the memory in
use at startup, the comparison's one-chunk workspace and the caching allocator's rounding. No served
figure comes from a run with that headroom.

### Clauses

- **(i) Exactness on `Q`.** Every covered step equals the graphs-off transaction of the same row
  plan bit for bit, in outputs and resident state, and the run records zero fallbacks.
- **(ii) Exactness on `M`.** The same, with files in flight.
- **(iii) Uncovered steps.** On a server with `max_num_seqs` 64 and `N` preregistered as 48
  (so `K` from 49 to 64 is uncovered), steps with `K > N`
  fall back with `chunk-uncovered`, with the expected fallback count and outputs equal
  to the graphs-off transaction's. These steps hold only CHUNK rows.
- **(iv) Memory and installed-engine checks** under three engine configurations: a fixed
  `--num-gpu-blocks-override` with core's estimate enabled (core's logged graph-memory estimate
  exceeds `B_hook`'s by at least the profiling transaction total, within the spread of two `B_hook`
  startups, and the serving call total is at most the profiling call total); the extensible KV
  cache (the serving capture over core's minimum blocks, the extension's binding accepted without
  a latch, the measured-memory INFO line, later steps replaying cells with no `signature`
  fallback); and a profiled budget with the extensible KV cache off (the profiling capture over
  block 0 of its profiling KV cache, whose block count the record holds). Each reports the
  figures of Measurement. Under a fixed budget the startup log carries the uncharged-memory
  WARNING. With the profiling capture suppressed in a configuration that requires one (When
  core's estimate runs), startup fails at the serving capture's entry.
- **(v) Refusals.** Each refusal refuses its configuration: the option under `--enforce-eager`,
  with an eager segment arm, under a runner mode the hook configuration refuses, with a population
  above the admission limit, with a `--num-gpu-blocks-override` below that limit plus one, on a
  core without #67583's hooks, and on a core without `state_group_layouts`.
- **(vi) System model.** The TLA+ models check without violations on the revision the claim names
  (System model).
Tier 4 (mixed load) is claimed separately with the option on, under the HLD's tier 4 rule.

### Release-blocking evidence outside the clauses

Clauses (i) to (iii) judge steps of CHUNK rows from valid input. The two procedures below are test
evidence for the failure rules. They add no tier 5 clause. A failure in either is a defect that
blocks release, as any failing test does. Both run at each qualified geometry on the qualification
build.

**Recovery.** A test-only fault hook raises after a covered step's cell launch returns, while another step is
outstanding under asynchronous scheduling. The binding latches and the client sees
`EngineDeadError`. A fresh engine with the same configuration then captures, passes post-warmup
verification and serves a stream whose transcript equals `B_hook`'s. Phase 4 builds the hook as
test-only code.

**Fault-injection procedure.** The transaction-level driver constructs each case directly through
the adapter, with no seed dependence. Each case other than the all-failed step runs beside
continuing CHUNK rows from `Q`'s streams. Each case runs twice: once with the faulted request's row
fresh and once continuing, except where the construction fixes one. Each step runs twice: once
with the option on, through the path its case prescribes (a cell replay, the `multi-token`
fallback, or the all-failed bypass; the Fallbacks column), and once as the graphs-off execution of
the same row plan (the graphs-off transaction, or for an all-failed step the bypass as it runs
with the option off).

The **comparison point** is the step's completion: the output slot after the runner's output copy,
the failure flags core receives, and every page the exactness copy holds after the step. Every row
outside the faulted request must be bit-equal between the two runs. The faulted request must match
the table in both runs. In the Pages column, a page "as at the step's start" is, for a continuing
row, the page as it was at the start of the step, and, for a fresh row, the page as the fresh-page
initialization (REG-STATE-010) left it, because that initializer writes a fresh row's page before
the transaction and a continuing row's page receives no write before it. Error codes are the
`GenerationError` codes core reports.

| Case | Construction | Expected report | Pages | Fallbacks |
| --- | --- | --- | --- | --- |
| Oversized final tail | a final tail of `1280(L + 1)` samples | `ROW_STATUS_FINAL_OVERSIZE`; the stream ends with `model_failure` | as at the step's start, except the failure mark set | 0; the step replays its cell |
| Failed page | a continuing stream's row fails, and its next row is already in a step in flight | the later row's failure flag set, no label committed; the stream ends with `model_failure` once | as at the start of the failing row's step, except the failure mark set | 0; both steps replay their cells |
| Fresh row fails on the device | a fresh row rejected by the transaction, such as an oversized one-chunk stream | `model_failure` | as at the step's start (the initialized page), except the failure mark set | 0; the step replays its cell |
| Row after the final tail | a continuing stream's input delivered after its final tail | `model_failure` | as at the step's start, except the failure mark set | 0; the step replays its cell |
| Planning-failed row | a foreign-geometry unit beside CHUNK rows | `model_failure`, reported once through `take_failed_requests`; its slot position holds the rejected-row output and a set failure flag | as at the step's start; no failure mark written | 0; the step replays its cell; `K` counts only the CHUNK rows |
| Multi-token row | a direct engine client schedules a two-token row beside one-token rows | `model_failure` at planning | as at the step's start; no failure mark written | 1 `multi-token` per step; the step runs graphs-off |
| All-failed step | every row of the step fails at planning; no CHUNK row accompanies it | `model_failure` for each request, reported once | as at the step's start; no failure mark written | 0; the step takes the all-failed bypass; one `K = 0` histogram entry; no cell replayed |
| Recycled marked page | a fresh row on a page whose previous owner left the failure mark set | a successful completion report with the row's labels; no failure | the page initialized, then stored by the row | 0; the step replays its cell |

**Row-bound overflow** is not constructed here. One row emits at most the row bound's 141 labels
at every geometry (`registration`, Row bound), so no input at the captured shapes exceeds it. A
unit test forces one row's label count above the bound (142 at 141) through a test-only override,
graphs-off and in a cell, and expects identical bits, the count unclamped in `num_sampled` with
the failure flag and mark set, the stream to end with `row_bound_exceeded` and core to set the
row's count to 0.

### Preregistration

Each qualification run freezes, in a dated record before its first counted sample: the scripts and
clock; the served comparison's manifest, concurrencies and repetitions; `Q`'s and `M`'s parameters
(concurrencies, seed list, clip and file manifests, offset rule, run lengths, idle-clock rule,
minimum case coverage); and the exactness runs' headroom. A change after that voids the run.

## System model

The capture lifecycle on the hook and the step chain are modelled in TLA+ and checked with TLC, in
`models/transaction-graph/`: one specification and configuration file per checked model, each with
a header stating the TLC version and what each invariant means. Every change to this lifecycle
updates the model in the same change. The models cover one worker with a small `N`, a small `B` and
bounded steps.

- **Actions:** every hook call of the Capture lifecycle table, in core's startup order, with core's
  binding of the profiling and serving KV caches' views, the state-group layout set and cleared,
  the extension's binding after `post_warmup`, and bindings whose views do not fit; the pool-access
  check, each segment-graph and cell capture and the memory comparison able to fail;
  `clear_cudagraphs` after a failed or skipped capture; a second serving capture after a
  successful and after a failed one; `shutdown` from any state. Scheduled steps: a covered step's
  four launches, each able to fail; a counted fallback; a pre-launch failure; a step before
  post-warmup verification; all-failed bypass steps on unlatched and latched workers; cleanup-only
  and dummy steps. Up to `B` steps in flight, each holding one output slot from launch until core
  processes its output, in launch order; a delayed device fault at an output copy; a stream whose
  row fails, with later rows of the stream already in flight; a stream freed with rows in flight and
  its page given to a new owner in a later step. The KV-cache sizing and whether a profiling capture
  is required are nondeterministic choices.
- **Invariants:** no replay outside a scheduled step after a passed verification, other than a
  capture's validation replay; no step replay over profiling pools; nothing derived from the
  profiling pools retained after `clear_cudagraphs`, and the layout read only inside a capture
  call; at most one serving capture; a serving capture with no profiling capture before it is
  reported as measured, as uncharged, or fails startup, as Graph memory states; a serving overrun
  fails startup; at most `B` steps in flight, every in-flight step holding a distinct slot, and a
  slot written only by its holder; a step whose first launch ran never falls back; after a stream's
  row fails, no later row of that stream commits, including a row launched before the host learns
  of the failure; no store to block 0; after a latch, no step that schedules a row completes, an
  all-failed step included; after any failure in a capture call, nothing that call created remains
  captured; after `shutdown`, nothing remains captured.
- **Liveness under fairness:** under cooperative teardown every latched or failed worker reaches
  `shutdown`; every startup whose construction succeeded and that is neither shut down nor killed
  before it serves eventually serves or fails with a reported error.

## User documents

This component owns the option's sections of the user manual (`docs/manual.md`) and of
`docs/evidence.md`. The manual gives a serve command that adds `transaction_graph_populations` in
`--hf-overrides` to the README's plain serve command at a qualified geometry, with the
`--max-num-seqs` and `N` that geometry's tier 5 run used. It states that a fixed budget must leave
room for the graphs, which the startup log reports, and that under core's default sizing the KV
cache is sized after the captures; the limits (one geometry per server; `N` bounded by
`max_num_seqs` and the admission limit; steps above `N` CHUNK rows and steps with a
multi-token row run graphs-off and are counted, while steps with an endpoint policy replay their
cells; refused under
`--enforce-eager` and with an eager segment arm); that the option is opt-in at every geometry; and
the tier each claim met, with its build and geometry. The evidence section states the measured
graph memory, transient peaks, capture time and KV blocks with the build, device, geometry and `N`.

## Permitted dependencies

The option uses these internal dependencies of the model adapter. `registration`'s table and
import-time check own the ones the option-off model also uses: `ModelState.post_warmup` (REG-010),
`capture_pool` and `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` (REG-014).
`ModelState.state_group_layouts` is the one dependency only the option has: a conditional row of
`registration`'s table (REG-018).

| Module | Names | Use by this component |
| --- | --- | --- |
| `vllm.v1.worker.gpu.model_states.interface` | `ModelState.state_group_layouts` | the pools of each capture call; conditional on the option (REG-018) |
| `vllm.v1.worker.utils` | the attributes `StateGroupLayout.layers` and `StateComponentLayout.tensor`, read without importing either class | the pool-access check (REG-018) |
| `vllm.compilation.cudagraph_pool` | `capture_pool` | captures into the pool core passes (REG-014) |
| `vllm.v1.worker.gpu.model_states.interface` | `ModelState.post_warmup` | post-warmup verification (REG-010) |
| `vllm.envs` | `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS` | whether a profiling capture is required (REG-014) |

The output ring's size, `VllmConfig.max_concurrent_batches`, is read by `registration`'s output
contract, which owns that dependency. `torch.cuda.CUDAGraph`, `torch.cuda.graph` and
`torch.cuda.mem_get_info` are PyTorch, not vLLM.

## Cascade obligations

Each sibling owner applies its own; this list does not change their documents.

- **`registration`:**
  - the output ring: `max_concurrent_batches` device slots, each holding a step's label payload,
    `num_sampled`, failure flag and status for `P_max` rows plus the scratch row
    `P_max` that pad rows write, allocated before any capture, accounted and released by
    `registration`;
  - one `P_max`, `min(max_num_seqs, max_num_batched_tokens)`;
  - a slot counter advanced once per real step at `prepare_inputs`; `dummy_sampler_run` returns
    `True` and writes nothing;
  - the sampler returning views of the step's slot that exclude the scratch row;
  - a pad row's input position equal to the first live CHUNK row's step position, and its output
    position equal to the scratch row `P_max`, as separate fields (Step arena);
  - one fixed forward-return buffer of shape `[max_num_batched_tokens, 1]`, returned on every
    path, and a `compute_sample_logits` override returning a fixed logits buffer of shape
    `[P_max, vocab_size]` with no host read; row outputs stay in the slot;
  - a ring of `B + 1` pinned buffers, each reused only after an event behind its copy, for every
    pinned buffer a host-to-device copy reads;
  - the failure mark as a named page component, read through `where(is_fresh, 0, gathered)` and
    zeroed by the fresh-page initializer, with its status;
  - a per-request planning-failed flag that fails every later row of the request at planning;
  - a device failure for a row after its stream's final tail;
  - no commit wait and no call-order check limiting the steps in flight;
  - with the option on, `E(S)` captured for both graphed encoder arms with the copy of its valid
    frame prefix into `D(t(S))`'s frame input, so each decoder tier's entry is allocated before the
    encoder entries that copy into it;
  - REG-MEM-031's masked-row staging, which `Pre(S)` reproduces;
  - the applied-input count on the page that sets each row's frontend target (Geometry rows);
  - one startup geometry, any of five, with no transaction-graph condition;
  - `transaction_graphs_on` for every on/off decision;
  - the one measurement implementation (REG-MEM-027);
  - the state layer's report of every binding after the serving capture;
  - REG-STATE-018's view lifetime, and REG-STATE-014.
- **`session`** and **`transcription`:** none specific to this component; a file is a stream.
- **Repository instructions:** `AGENTS.md` lists `TXG` among the owned prefixes.

## Default-on gate

The option stays opt-in in this release. Turning it on by default at a geometry is a later
change, made per geometry, after that geometry meets tier 5 in full and tier 4 with the option on,
and with Pete's approval (Pete, 2026-12-12). The gate also requires the `--enforce-eager`
resolution of Configuration checks and the counter reader in routine use under a multiprocess
engine.

## Implementation notes

- **Modules.** The binding, cells, step arena, classification, signature and counters live in
  `nemotron_asr/transaction_graph.py`; the configuration checks live in a module importing no
  vLLM.
- **Phase split.** `advance.advance_model_rows` is composed of prepare, glue and segment functions
  that take the same arguments in total, so the graphs-off transaction and the chain run the same
  glue code: `Pre` is the prepare-to-encoder glue and `Post` the decoder-to-scatter glue.
- **Transaction interface.** `advance.advance_model_rows` is the one entry to the streaming
  transaction, and its arguments and return are exactly these:
  - positional: `core`, the model's acoustic core; `input_ids` and `inputs_embeds`, the runner's
    token axis; `plan`, the step's row plan (Steps and rows), which carries each row's binding,
    host-produced vectors and planned-rejection bit and the step's output-slot index
    (`registration`, Output ring, Slot index as data);
  - keyword, the resident pools by role, as the model's projection forms them over the component
    pools: `channel_pools`, `time_pools`, `len_pools`, `h_pool`, `c_pool`, `queue_pool`,
    `book_pool`, `frontend_raw_pool`, `frontend_mel_pool` and `frontend_counter_pool`;
  - keyword, the endpoint arguments: `endpoint_book_pool` and `eou_token_id`, both given or
    both `None` (Endpoint arguments);
  - keyword: `adapter`, the emission adapter; `decode_resolver`; `encoder_transition`;
    `placeholder_id`, the carrier placeholder token; `staging`, the host staging ring
    (`registration`, Execution memory, Host staging); `capture`, the evidence-capture flag, off on every
    replay; and `memory_profile`, the memory-profile mode.

  It returns the forward-return buffer's slice for the step's token positions (`registration`,
  Output ring, Forward return); the rows' outputs go to the step's output slot. It raises
  `ValueError` for a structural defect, before any resident page is read or written. The signature
  at plugin `86cc01f` (`nemotron_asr/advance.py:4247-4281`) also takes `park_id`, `commit_sink`,
  `native_burst_handoff`, `file_carrier_id`, `continuation_id`, `geometry_order`,
  `graph_covers_decode` and `bucket_transition`; this design has no park token, commit reservation,
  file carrier or second geometry, so those parameters are not part of the interface.
- **Segment entries.** The chain reads `E(S)` and `D(t(S))` from the segment bindings by key, and
  records their identities in the cell's signature.
- **Counters across engines.** Module-level state is reset when a binding is built, so a second
  engine in one process starts clean.

## Decisions & Alternatives

| Decision | Chosen | Alternatives Considered | Rationale |
|----------|--------|------------------------|-----------|
| Graph hook | #67583's model-state capture hook, with core's runner at NONE (Pete, 2026-12-12) | Core's runner graphs (FULL_DECODE_ONLY) in this port; PIECEWISE through breakable graphs | #67583 is core's graph hook for model state, and keeping it open to graph optimizations is a standing direction (Pete, 2026-11-14). The model state reports `AttentionCGSupport.NEVER`, a decision in force for this port; core's runner graphs need a capture-capable `prepare_dummy_inputs` and `prepare_attn`, and `prepare_dummy_inputs` raises (`model_state_v2.py:1314-1320`), and they follow as M2 (Future roadmap) |
| Step structure | This release: one flat cell per live CHUNK-row count, the encoder and decoder kernels recorded inside it, one launch per covered step (lead ruling, 2026-12-13, on Stage 3 of the input-driven port as built). Target: four launches `Pre(S)`, `E(S)`, `D(t(S))`, `Post(S)` (Pete, 2026-12-12), now Future roadmap item per-S cells | Nested graph launches | Stage 3 built and verified count-exact cells; the per-S structure was not built, and a stale design is a defect. Nested launches fail capture. The per-S case stands as recorded: a flat cell records the encoder's kernels again in every cell (about 1.96 GB for nine prototype cells at 80 ms) and may not hold the compiled encoder, while the chain replays the segment graphs unchanged; the roadmap item's trigger is that cost measured |
| Cell key | This release: the exact CHUNK count `K`, keyed `(g, "chunk", K)`; fallbacks keyed `(reason, kind, count)` | The encoder capture size `S` (per-S cells, Future roadmap) | Exact-count cells run the graphs-off step's arithmetic with no pad rows and the frontend at the same row count. They need up to 512 cells at 512 streams against 51 at `S`, which the per-S item answers once measured |
| Encoder-to-decoder handoff (per-S cells) | `E(S)`'s captured copy also writes the valid frame prefix into rows `0..S−1` of `D(t(S))`'s frame input | `D` reads `E`'s bank directly as the strided prefix `conditioned[:, :L+1]`; a separate copy as a fifth launch | The retargeted copy needs no recapture of `D` and no extra launch. Reading the bank directly would recapture `D` over the bank's address and strides for the option alone, so the graphs-off decoder and the chain's would differ. A fifth launch adds host dispatch, the cost this component exists to remove |
| Pad rows `S..t(S)−1` of the decoder's frames (per-S cells) | Zeroed by `Pre(S)` | Zeroed by `E(S)`; by `D` | One `D(t)` serves every `S` with that tier, so it cannot know `S`. `E(S)` could zero them, but that adds a second change to a segment graph that `registration` owns; `Pre(S)` is this component's graph and already stages the decoder's other inputs. Rows `n..S−1` need no zeroing: the transition masks every frame at or past `out_lengths` |
| Geometry | One per server, any of the five, captured at startup; no lookahead refusal (Pete, 2026-12-12) | Cells only at 80 and 160 ms, refusing 320 ms and above; several geometries per server | The published checkpoint's default is 320 ms, so refusing 320 ms and above leaves the README command without graphs. Cells are keyed by geometry, and a geometry qualifies when its server does. Several geometries per server multiply the cells for a configuration no server runs |
| Output and status transport under async | `registration`'s ring of `max_concurrent_batches` output slots, written inside `Post`, the slot index as device data; no commit wait; pinned host arena ring of `B + 1` | Wait for each step's commit before preparing the next (one step in flight); fixed output buffers; a per-step copy as a fifth launch | The commit wait serializes the worker and defeats asynchronous scheduling. The runner masks `num_sampled` in place and copies outputs on another stream, so a fixed buffer races the next replay. A slot index baked per cell would multiply cells by `B` |
| Late failure | A failure mark on the page, read by `Pre`; `Post` predicates the scatter and writes only the mark for a failed row; never to block 0 | Host-only failure tracking | Under asynchronous scheduling a stream's next row can launch before the host learns of a failure, and PSTATE-FAIL-005 forbids it to commit. The block-0 predicate keeps capture and pad rows from writing the null page |
| Row kinds | One: CHUNK. Planning-failed rows stay outside the bucket; `Post` writes their rejected output by a fixed-shape select | Echo cells for REPLAY, park echo and FLUSH rows; planning-failed rows as masked bucket rows; falling back on any step with a planning-failed row | Every input-driven row returns all of its labels, so no step carries a REPLAY, park or FLUSH row and echo cells would capture shapes no step reaches. Masked bucket rows would key the step by `S(P)` instead of `S(K)` and change the encoder entry against the graphs-off step. Falling back would make a direct client's malformed input slow every co-scheduled stream |
| Pad-row positions (per-S cells) | Separate input and output positions: input position the first live CHUNK row's, output position the scratch row `P_max` | One step-position field that holds `P_max` for pad rows; input position 0; dropping pad-row stores by a predicate | One field would make the scratch index a gather index one past `ids_static`. Position 0 can hold a planning-failed row's malformed envelope, while the first live CHUNK row's envelope is always well formed. A predicated store per output adds a select to every output write, where a fixed scratch row keeps `Post`'s stores unconditional and identical in bits |
| Fault and malformed-input evidence | A separate fault-injection procedure with constructed cases, beside the CHUNK-only clauses | Requiring the fault cases in the seeded workloads | Valid packer input and route-delivered files never produce an oversized final tail, a failed page or a planning-failed row, so a seeded workload could never satisfy that requirement. The acceptance clauses judge CHUNK-only steps (Pete, 2026-12-12) |
| Option value | A list of populations whose largest entry `N` bounds the inventory at `N` cells | A boolean that captures every size up to `max_num_seqs`; a single maximum | The list is the option's form in the plugin's v0.1 releases, so existing configurations stay valid, and `N` lets a deployment trade coverage of large steps for graph memory |
| Encoder arms | Both graphed arms: `eager-graphed` and `dense-graphed` | `eager-graphed` only | A cell runs the served arm's kernels over its entry's storage, and the cells' exactness tests against the graphs-off step cover each arm |
| Default | Opt-in; default-on per geometry after that geometry's qualification and Pete's approval (Pete, 2026-12-12) | Default-on at qualified geometries in this release | Default-on changes every deployment's startup memory and time; each geometry carries its own evidence |
| Tier 5 performance criterion | Served final latency p50/p90 and TTFS, graphs on against graphs off, at 32 and 64 sessions, judged on net effect (Pete, 2026-12-12) | A transaction-level step-time rule; a feed-to-park admission-demand rule with its U(1) calibration | Served latency under the plain asynchronous command is the quantity users see. The step rule and feed-to-park rule timed synchronous transactions and parked outputs, neither of which exists under input-driven asynchronous streams |
| Graph-memory ceiling | None fixed; graph memory and KV blocks reported and judged on net effect (Pete, 2026-12-12) | A fixed ceiling for the 512-stream target | No measurement yet relates graph memory to the KV blocks a deployment needs |
| Qualification order | 320 ms, then 160 and 80 ms, then 560 and 1120 ms (Pete, 2026-12-12) | Every geometry in one round | 320 ms is the README default; one geometry at a time bounds each round |
| Frontend in `Pre` (per-S cells) | Runs over the `S` bucket rows, pad rows masked | Run the frontend outside the cell; pad the graphs-off frontend to `S` | A captured graph needs a fixed shape, so the frontend inside `Pre` runs at `S`. Running it outside the cell adds host dispatch back. Padding the graphs-off frontend changes the default path; it is the remedy if the row-count test fails (Deferred 1) |
| Capture rows' page | Every capture row names block 0 | Pages `1 … k`; model-owned scratch pages | Core guarantees memory only behind block 0 at every capture. Scratch pages would need a per-step copy of every row's state. Capture rows are rejected, so naming one page `S` times stores nothing |
| Preflight of capture rows | A capture-only mode that requires every row to name the null block ID and an empty live set, and waives exactly three row checks | Drop those refusals for every plan; a second preflight function | Dropping the refusals removes the protection real plans need; a second function would duplicate every other check |
| Graph-memory accounting | Core's: its estimate through the profiling capture when it runs, or its reading of free memory after the captures under the extensible KV cache | A model-owned admission inventory and graph pool | Core already measures the same graphs before it sizes the state pages |
| Serving against profiling | Aggregate call totals with one flat charged margin | A per-cell margin; a warning only | Rounding arises per allocator segment over the whole call; a warning would serve with uncharged memory where core estimated |
| Pool source at capture | `ModelState.state_group_layouts`, checked against the bound views, keeping plain values | The state layer's own views | The accessor is core's contract that a held page keeps its block ID and address; the identity check keeps the two in agreement |
| A binding after the serving capture | Accept views that fit the recorded layout; latch on any other | Exact equality | The extensible KV cache's growth binds no more pages over the same base; exact equality would latch at it |
| Block count | At least the admission limit plus one, checked in the configuration hook under an override and at the serving capture's pool access otherwise | Leave every check to core's scheduler | Core builds its scheduler after the captures, so a short count would capture every cell, twice when the estimate runs, and then fail |
| Qualification adapter | The input-driven core's lifecycle: one `add_request` per stream, later inputs through `CachedRequestData`, up to `B` steps in flight, no commit wait | A removal and addition per input; one step at a time | The driver must exercise the lifecycle and the ring the served engine uses |
| Exactness copy extent | Block 0 and one page per request the run can hold; every other committed page digested | Copy every committed page | Under the extensible KV cache a whole-cache copy would shrink the cache under test; a digest still catches a write to an unassigned page |
| Endpoint-policy rows | Replay their cells: the policy and the `label_confidence` bit are per-row arena inputs, and the cell runs the decision | A `signature` fallback for every policy row | The window detector is loop-free and shape-independent of the policy: every quantity is a fixed-shape per-row integer (a shift, an OR, a masked SWAR popcount and two compares), so a cell runs it exactly as the graphs-off transaction does, and a policy keeps the step on graphs |
| `--enforce-eager` | Explicit request refused; once default-on at a geometry, the default resolves off with a log line | Silently off | An explicit request is never ignored |
| Second serving capture | Refused at entry once attempted; worker-fatal; recovery by restart | Recapture over live pools | Recapture would bake new addresses while streams hold slots |
| Failure recovery | Worker-fatal latch from the first launch on; engine restart | Roll back pages; fall back after a launch error | `Post` may already have scattered, so partial mutation is unknowable |
| Process constants | Worker-fatal on change | Part of the signature | Every graph was captured under the same settings, so a fallback would be stale too |
| Post-warmup check | Plain-value layout, graph presence, identities, buffer addresses, constants; no replay | A validation replay; a first-step check | Each cell's capture already ran its validation replay; a first-step check reports ready before a mismatch is found |

## Open Questions & Future Decisions

### Deferred

1. **Frontend row-count independence.** Belongs to Future roadmap item *per-S cells*; count-exact
   cells run the frontend over the same `K` rows as the graphs-off step.
2. **Margin size.** Whether the flat 64 MiB margin absorbs the serving rounding at the deployed
   inventory; the first A40 measurement of `r` and the absorbed rounding sets it.
3. **Fit.** Each cell's glue memory and both transient peaks at each geometry, and the cross-cell
   reuse of largest-first capture (Fit analysis).
4. **Startup time.** Whether to refuse a declaration whose projected capture time for both
   captures exceeds part of `VLLM_ENGINE_READY_TIMEOUT_S`.
5. **Endpoint policies.** Settled 2026-12-13: steps with an endpoint-policy row replay their
   cells (TXG-COV-012); the `gpu` tier checks policy rows against the graphs-off transaction.
6. **Lazily bound encoder buffers.** Whether a long stream rebinds them after warm-up, causing a
   permanent `signature` fallback; to be probed on long streams.
7. **Scatter alignment padding.** Whether padding the resident-pool views to 16-byte alignment
   speeds the masked scatter enough to justify changing the state layout.

## References

- Core hooks: vllm#67583. The target core (HLD Constraints, Engine), whose source this design
  cites at `013bfd77ce`:
  `vllm/v1/worker/gpu/model_states/interface.py` (the hooks, `state_group_layouts`,
  `custom_sampler`); `vllm/v1/worker/gpu/model_runner.py` (the row-bound mask and the status copy);
  `vllm/v1/worker/gpu/async_utils.py` (the output copy); `vllm/v1/engine/core.py` (the in-flight
  bound); `vllm/config/vllm.py` (`max_concurrent_batches`); `vllm/v1/worker/gpu/cudagraph_utils.py`
  (the graph-memory estimate and the profiling KV cache); `vllm/v1/core/sched/scheduler.py` (the
  state-page refusal); `vllm/v1/worker/extensible_kv_cache.py`; `vllm/compilation/cudagraph_pool.py`.
- This repository, under `vllm_nemotron_asr_streaming/`: `capture_sizes.py`; and under
  `nemotron_asr/`: `advance.py`, `decode_graph.py`, `encoder_execution.py`, `frontend.py`,
  `model_state_v2.py`, `state_scatter.py`, `transaction_graph.py`.
- Sibling designs: `registration`, `session`, `transcription`.

## Future roadmap

Each step toward fewer launches keeps the bitwise rule against the graphs-off transaction and is
judged by net effect.

- **Per-S cells.** Trigger: the capture time or graph memory of `N` count-exact cells blocks a
  needed `N` (for example `N` 512) at a qualified geometry, measured on the A40. Shape: one cell
  per encoder capture size `S` up to `S(N)` (11 cells at `max_num_seqs` 64 and 51 at 512 under
  `"vllm"`), keyed `(g, S)` and serving every step with `S(K) = S`. Each cell holds two graphs, a
  prepare-to-encoder graph `Pre(S)` and a decoder-to-scatter graph `Post(S)`, and a covered step
  runs `Pre(S)`, `E(S)`, `D(t(S))`, `Post(S)` by sequential replay. `Pre(S)` zeroes rows `S` to
  `t(S) − 1` of the decoder's frame input, `E(S)`'s captured output copy writes the valid frame
  prefix into rows `0` to `S − 1`, and inter-launch buffers of `S(N)` rows hold what `Post(S)`
  reads after `Pre(S)` writes it. Bucket rows `K` to `S − 1` are *pad rows*: each has an input
  position equal to the step position of the step's first live CHUNK row and an output position
  equal to the output slot's scratch row `P_max`, held as separate fields, so the scratch index is
  never a gather index and a planning-failed row's envelope is never a pad row's input; every pad
  row stores the rejected-row constants, and nothing reads the scratch row. A test puts a
  planning-failed row at step position 0, followed by live CHUNK rows whose launch needs padding,
  and checks the live rows' outputs and the scratch row's bits (`registration`'s REG-RING-005,
  deferred). The frontend then runs over `S` rows in `Pre(S)` and over `K` rows in the
  graphs-off step, so an oracle at every cell size and every `K < S` with `S(K) = S` must show
  each live row's frontend bits equal at both counts outside batch-invariant mode (TXG-EQ-013);
  if it fails at any size, the graphs-off step stages its frontend at `S(K)` rows too
  (TXG-DEF-003), and its transcripts must stay equal to the previous release's. The qualification
  then adds, per cell whose `S` exceeds the next smaller capture size by more than one, a replay
  with `K < S`.

- **M2: core FULL_DECODE_ONLY.** Trigger: the step chain qualified at a geometry. Shape: the model
  state reports `UNIFORM_SINGLE_TOKEN_DECODE` with a capture-capable `prepare_dummy_inputs` and
  `prepare_attn`, and core resolves FULL_DECODE_ONLY for it: a mode that needs piecewise capture
  and finds none drops to its non-piecewise form (`vllm/config/compilation.py:1684-1695`). Core
  then captures the whole step at its decode request sizes, one launch per step, with the encoder
  and decoder run flat inside its capture. A stream's first input is not decode-graph eligible
  (`vllm/v1/worker/gpu/model_runner.py:1534-1586`), so steps that carry one run through the
  model-owned chain; that coverage question belongs to M2 (Pete, 2026-12-12). M2 closes the
  plugin's arm of core's runner-graph acceptance test. It is measured against the chain before
  switching.
- **M3: fused glue.** Trigger: the kernel count per step measured after M2. Shape: the gathers and
  frontend staging fused, and the projection, status and scatter as row-local Triton or CUDA
  kernels.
- **M4: RNN-T greedy decode as one kernel.** Trigger: the decoder's share of device time after M3.
  Shape: a fused decode kernel; it changes numerics and needs a precision review.
- **M5: the compiled encoder by default.** Done in v0.2.0rc2 for the segment arms; transaction
  graphs accept it, measured with it at 160 ms in v0.2.0rc2 (evidence: v0.2.0rc2 on an A40); 80 ms
  is owed.
- **M6: a persistent decoder kernel, then a step megakernel.** Trigger: launch gaps dominate after
  M5. Shape: one persistent kernel per step, measured on the A40 and on Hopper-class devices.
- **Default-on per geometry.** Trigger: that geometry meets tier 5 in full and tier 4 with the
  option on, and Pete approves. Shape: a default change under LID light, with the `--enforce-eager`
  resolution of Configuration checks.
- **Sleep mode with transaction graphs.** Trigger: `registration` accepts sleep mode. Shape:
  `clear_cudagraphs` releases the serving cells, and the entry check of A second serving capture
  admits the one recapture core makes after a full wake with no state held.
- **Multi-unit rows.** Trigger: the `registration` design's multi-unit rows. Shape: the arena,
  static inputs and output slot address units gathered by `query_start_loc`, or such steps keep
  falling back with `multi-token`.
- **A measured startup allowance.** Trigger: an A40 round records the device memory in use before
  the engine starts. Shape: the exactness runs' headroom margin uses that measured figure plus a
  stated spread.
