# Implementation layout

The module layout the tests are written against. The designs and specs under `docs/intent/` state
the behaviour; this file names where it lives so tests and code agree. Changing a name here means
changing the tests that use it.

## Package `vllm_nemotron_asr_streaming`

| Module | Public names |
| --- | --- |
| `__init__` | `register` (entry point `vllm_nemotron_asr_streaming:register`), `ARCHITECTURE`; `Nemotron3_5AsrStreamingForRNNT`, the registry's reference, resolved from `model` on first access by a module `__getattr__` (REG-003, REG-019) |
| `plugin` | `register()` |
| `identity` | `ARCHITECTURE`, `OFFLINE_ARCHITECTURE`, `LAZY_MODEL` |
| `card_parser` | Translation records `card_default_num_lookahead_tokens` from the card's `default_num_lookahead_tokens` and the default arms `encoder_execution_arm` `dense-graphed`, `decode_dispatch_arm` `dense-graphed`. `NemotronAsrStreamingConfigParser` (a `ConfigParserBase`, registered as `nemotron_asr_streaming`); `translate_card(config, processor) -> dict`; `schema_errors(config, processor) -> list[str]` |
| `tokenizer_mode` | `NemotronAsrStreamingTokenizer` with classmethod `from_pretrained(path_or_repo, *args, **kwargs)`, registered in `TokenizerRegistry` as `nemotron_asr_streaming`; the refusal for an appended token at a wrong ID says "unexpected ID" |
| `streaming_config` | `Nemotron3_5AsrStreamingConfig(VerifyAndUpdateConfig)` with static `verify_and_update_model_config` and `verify_and_update_config` |
| `lookahead` | `GEOMETRIES` (right context, label, geometry index): (0, `80ms`, 0), (1, `160ms`, 1), (3, `320ms`, 2), (6, `560ms`, 3), (13, `1120ms`, 4); `cadence_label`, `geometry_index`, `right_context_for_label`, `served_lookahead(hf_config) -> int` (the server's one lookahead: `num_lookahead_tokens` when present, else `card_default_num_lookahead_tokens`; REG-LA-001, REG-LA-009). No served set and no separate default reader exist. |
| `locales` | `locale_language(name)`, `default_locale(table)`, `resolve_file_locale(table, *, language, exact_locale, language_locales)`, `supported_languages()` |
| `engine_flags` | `persistent_state_config_errors(vllm_config) -> list[str]`; `runner_mode_refusals(vllm_config, *, stage) -> list[str]`, the one function that evaluates REG-ENG-021 to REG-ENG-025 for `verify_and_update_config` (`stage="hook"`) and for model and model-state construction (`stage="constructor"`) (REG-ENG-027); `model_state_has_state_group_layouts() -> bool`, whether the running core's `ModelState` defines `state_group_layouts` (a property counts), which both callers of `transaction_graph_config_errors` pass as `has_state_group_layouts` (TXG-CFG-016); `ADAPTER_DEPENDENCIES` (module -> names, members written dotted, e.g. `ModelState.post_warmup`, `ModelState.take_failed_requests`); `MODEL_STATE_GRAPH_HOOKS` (the six model-state hooks) |
| `capture_sizes` | Imports no vLLM and no torch. `KEY` (`encoder_capture_sizes`), `MODES` (`"vllm"`, `"exact"`), `DEFAULT_MODE` (`"vllm"`), `RETIRED_KEY` (`encoder_population_bucketing`), `RETIRED_CHUNK_KEY` (`chunk_bucket_graph_populations`); `served_mode(hf_config)`; `encoder_capture_sizes(max_num_seqs, mode) -> tuple[int, ...]` (REG-MEM-029); `capture_size_for(n, sizes) -> int`, the smallest size at least `n`, refusing a `bool`, `n ≤ 0` and `n` above the largest size (REG-MEM-031); `capture_size_errors(hf_config) -> list[str]`, the conditions of REG-VAL-009, which `verify_and_update_model_config` and the encoder binding's construction both call |
| `transaction_graph_config` | Imports no vLLM. `transaction_graphs_on(hf_config)`, `largest_population(hf_config)`, `transaction_graph_config_errors(vllm_config, *, has_state_group_layouts) -> list[str]` (TXG-CFG-001, TXG-CFG-003; the keyword says whether the running core's model state offers `state_group_layouts`, which TXG-CFG-016 reads; its callers pass it) |
| `transcription` | `build_file_prompt(stt_params) -> dict` |
| `model` | `Nemotron3_5AsrStreamingForRNNT` (`get_generation_prompt`, `get_speech_to_text_config`, `supported_languages`, `buffer_realtime_audio`, `realtime_max_tokens`, `get_model_state_cls`) |

Served-configuration fields for the control tokens: `eos_token_id` (park), `audio_chunk_token_id`,
`eou_token_id`, `file_carrier_token_id`, `continuation_token_id`; `vocab_size` is also the logit
width; `blank_token_id` and `num_asr_labels` are `blank`.

## Package `vllm_nemotron_asr_streaming.session`

Importing `session` imports neither vLLM nor the model class modules; the factory imports vLLM
lazily.

| Module | Public names |
| --- | --- |
| `session` | `create_session_factory(engine_client, model_config)`, `SessionRefused`, `SessionFailed`, `PackerCapacityError` |
| `session.packer` | `Unit` (`prompt_token_ids`, `row` float32 of width 17,927, `chunk_sequence`, `final_tail`); `Packer(*, right_context, geometry_index, locale_row, carrier_token_id, clock_ms, first_chunk_sequence=0)` with `append(samples) -> list[Unit]`, `close() -> Unit`, `set_locale_row(row)`, `buffered` |
| `session.factory` | `StreamingSessionFactory(engine_client, hf_config)`; `open(*, locale)`; `sessions` maps caller ID to a record whose `admission` is `pending`, `accepted` or `refused`; `_faults` holds the cleanup faults the next `drain` returns (the seam conformance adapter reads both); `build_session_factory(factory_cls, engine_client, model_config)` (SESS-FAC-010) |

## Model internals (`vllm_nemotron_asr_streaming.nemotron_asr`)

| Module or object | Public names and constraints |
| --- | --- |
| `manifests` | `REALTIME_MAX_TOKENS`, the one definition of the per-unit emission bound |
| `plan` (request rules) | `request_shape_fault(prompt, mm_features, *, num_computed_tokens, chunk_token_id, file_carrier_id, carrier_width)`, the request rule, which applies `feature_placement_fault(mm_features)` and `encoder_item_fault(feature, *, carrier_width)`; each returns the fault or `None` (REG-STATE-015) |
| `output_ring` | `OutputRing(slots, max_rows, row_bound, max_tokens, vocab_size, device)`: the ring slots (each `P_max` rows and one scratch row), the forward-return buffer and the logits buffer, allocated once in `prepare_execution_memory` (REG-RING-002, REG-RING-006 to REG-RING-008); `take()` (a real step's slot, round-robin) and `take_none()` (a dummy step's: no slot; REG-RING-003); `RingSampler(base, ring)`, the model's `custom_sampler`, which returns core's `SamplerOutput` as views of the step's slot (REG-RING-004); `core_carries_token_values()` |
| model state | `add_request` records each request's verdict of `plan.request_shape_fault`, which refuses a file-carrier request with `transcription.FILE_CARRIER_UNSUPPORTED`; a later input reaches the stream's kept row with no model-state call, and `prepare_inputs_embeds` screens it with `plan.later_input_fault` (REG-STATE-008); `prepare_inputs` takes the real step's ring slot and plans the step once; a request whose row failed at planning is recorded once (REG-FAIL-003) |
| `encoder_execution` | `uncaptured_transition(geometry=, count=)`, the encoder binding's uncaptured transition at one CHUNK count, over the entry at that count's capture size with REG-MEM-031's masked rows (TXG-CAP-003); the binding's `warmed`, `capture_graph_domain`, `release_graphs` and `profile_uncaptured_cell`; `warmup_populations`, the binding's encoder capture sizes (REG-MEM-030), and `capture_sizes_mode`; `ready_receipt()` carries `encoder_capture_sizes` and `capture_sizes` for a graphed arm; `build_encoder_execution` compiles a compiled arm through a counting backend that admits one singleton and one batch-dynamic frame per geometry, during warm-up only (REG-MEM-018, REG-MEM-030) |
| `decode_graph` | `GraphRuntime` (`captures_on(device)`, `wrap`, `capture_scope`, `sync`), `platform_graph_runtime()`, `EagerStaticGraphWrapper` (REG-MEM-028), `wrapper_holds_graph` |
| `graph_memory` | The one capture-memory implementation (REG-MEM-027): `free_memory`, `retained`, `ChargedMargin`, `allocate_margin`, `ProfilingRequirement`, `profiling_requirement(vllm_config)`, `CaptureCall`, `serving_excess`, `kept_memory(device, free_before)`, `HeldMemory`; and, for the transaction-graph part only, the capture call's transient peak: `begin_transient_peak(device)`, `transient_peak(device, reserved_at_start)` (TXG-MEM-002) |
| `transaction_graph`, `advance` seams | Listed in `tests/support/txg_api.py`, the one module through which tests reach transaction-graph names: the cell key `(geometry_index, kind, count)`, `classify`, `cell_keys`, `arena_rows`, `transaction_graph_counters` with the capture-record keys (`Record`) and the fallback key `(reason, kind, count)`, `model._transaction_graph_binding` (`cells`, `failed`, `verified`, `execute`, which returns `None` when it declines a step, and `static_inputs`, the binding-owned `(ids_static, embeds_static)` of TXG-EXEC-007), `RowPlan.planned_rejection`, `RowPlan.is_fresh` and `RowPlan.multi_token` (a row scheduled with more than one token; TXG-COV-014), and the phase functions `prepare_model_rows`, `model_rows_body`, `commit_model_rows`. The binding's `execute` and the phase functions are looked up at call time. The capture record's keys, the KV-cache sizings the tests choose (`Sizing`) and the not-applicable marking (`NOT_APPLICABLE`) are also `tests/support/txg_api.py`'s. |
| `transaction_graph` | `TransactionGraphBinding(model, vllm_config)`: `cells` (key -> `Cell(key, graph, signature, decoder_tier, encoder_size)`), `failed`, `verified`, `n`, `p_max`, `execute`, `static_inputs` (the step static inputs `(ids_static[P_max], embeds_static[P_max, H])` a covered step's two copies write and its cells gather from by step position; `None` before a capture allocates them and after their release; TXG-EXEC-007), `counters()` (fallback reasons `multi-token`, `chunk-uncovered`, `signature`, `multi-geometry`, `uncaptured`, `empty`, `memory-profile`), `record_all_failed_step(P)`, `in_flight` (`B`, the arena's host ring holding `B + 1` pinned buffers), the output ring the capture call passes (`CaptureCall.output_ring`, REG-RING-008; the cells write the slot the arena names), `live_chunk_rows(plan)`, and the hook seam the model and model state call: `check_bindings(layer)` (TXG-LIFE-009, called through the state layer's `bind_observer` after each `bind_kv_cache` while the option is on; views that fit the layout the serving capture recorded change nothing), pool access inside the capture call through `CaptureCall.state_group_layouts()` (TXG-CAP-008; the binding keeps only plain values), `static_inputs`, `check_capture_entry`, `check_profiling_requirement(requirement, profiling_ran=)`, `begin_capture`, `capture(call)`, `discard_capture`, `release_profiling`, `verify_post_warmup`, `shutdown`. Also `Classification`, `callable_identity`, `process_constants(core)`. The model builds the binding at construction for an accepted option value and reads it through the property `_transaction_graph_binding`, which is `None` whenever `transaction_graphs_on(config)` is false. |
| `transaction_graph` (cell seams) | `_cell_program(kind, count, *, capacity, resident, pools)` (host only: the prepare phase's output for a cell's capture row plan, its nested launch sites bound, its signature, decoder tier and encoder capture size) and `_run_cell(kind, count, prepared, pool_kwargs, encoder_transition)`, the body a cell captures; the CPU tests run it eagerly (`tests/support/txg_eager.py`). Arena field indices `F_POSITION`, `F_ENDPOINT_WINDOW`, `F_ENDPOINT_MIN_BLANK`, `F_ENDPOINT_MASK`; `_pack_arena`. Signature fields include `endpoint_enabled`; a row's endpoint policy is an arena input, not a signature field. `discard_capture(error)` takes the call's error. |
| `advance` (endpoint, pools) | `resident_pool_sequence(**pools)`, the projected resident-pool views in commit order; `AdvanceResult.token_values` (`float32 [rows, K, 2]`, confidence and in-unit frame per label, `(0.0, -1)` for the EOU token); `PlanContext.label_confidence` (per-row `bool`) |
| `endpointing`, `label_values` | `EndpointPolicy.from_request(policy)` (the window `T` with the host-computed `K` and mask, `columns()`), `observe_chunk` (host reference) and `observe_chunk_tensors` (loop-free tensor form) of the window detector over the schema v3 book `ENDPOINT_BOOK_FIELDS = ("hist", "seen", "has_label")`, `popcount64` (SWAR), `punctuation_blank_ids(pieces, special_ids)`, `punctuation_table` and `punctuation_table_digest` (the labels the detector does not count); `entropy_confidence(logits, alpha)` (custom op `nemotron_bi::entropy_confidence`), `entropy_confidence_reference`, `resolve_label_confidence(extra_args)`, `TOKEN_VALUE_NAMES` |
| `state_layer` | `NemotronStateLayer(MambaBase)`: one `MambaSpec` state group of `mamba_type` `PERSISTENT_STATE`, `block_size = max_model_len`, `recomputable=False` (`get_kv_cache_config`); `bind_kv_cache`; the view cache `pages` / `component_pools`, held by reference and dropped on rebind, on an identity mismatch with the bound `kv_cache` and in the model state's `clear_cudagraphs` (REG-STATE-018); `initialize_pages(slots)`. `state_spec(layout, *, block_size)`, `check_page_size(spec, layout)`. |
| `state_scatter` | `execute_masked_page_scatter_` (the prevalidated executor, looked up by name where it is called), `launch_rejected_row_scatter(pool, page)` (one rejected row naming `page`, block 0 in the capture's scatter warm-up; records the argument, alignment included, as warmed; TXG-CAP-006, TXG-CAP-013) |
| `graph_memory` (errors) | `release_error_frames(error)`: clears the finished frames an error holds through its cause and context (REG-MEM-017, TXG-LIFE-012) |
| `advance` (capture-only preflight) | `prepare_model_rows(..., capture_only=False)` and the structural preflight `_structural_preflight(plan, n_ids, n_embeds, *, capture_only=False)`: in the capture-only mode every row names the null block ID and the live set is empty, and exactly three row checks are waived (TXG-CAP-017); only a capture call's cell programs pass it, and `advance_model_rows` has no such parameter |
| `advance` (flat capture) | `flat_capture()` (the scope of a cell's warm-ups and outer capture), `flat_capture_active()`; `HostStaging` (a ring of `B + 1` buffer sets, each rewritten only after the event behind its last host-to-device copy completed; REG-STAGE-002): `HostStaging.stage`, `stage_bucket` and the un-pooled staging raise inside it and while the current CUDA stream is capturing (TXG-CAP-001, TXG-CAP-002) |

Tests assert the information a spec requires in a log line or error, not its exact wording.

## Modules other plugins import

The Parakeet Unified plugin
([`vllm-parakeet-unified-plugin`](https://github.com/pdtgct/vllm-parakeet-unified-plugin), import package
`vllm_parakeet_unified`) is a separate distribution that depends on a pinned commit of this plugin.
The lists below are what it uses, derived by following imports from its package and its tests;
module names are relative to `vllm_nemotron_asr_streaming`. The promise covers the runtime names and
the string-registered targets, and names only: `tests/registration/test_shared_surface.py` imports
each one, so a removal or rename fails there, and breaking one is a minor-version change. Everything
else here is protected by the other plugin's pin, which moves only with that plugin's suite rerun,
on CPU and GPU, against the new commit. That includes the override contracts: the methods the
subclasses override, and the model state's envelope, pool projection and retirement hooks.

**Runtime names** (promised):

| Module | Names |
| --- | --- |
| `capture_sizes` | `KEY`, `capture_size_errors`, `capture_size_for`, `encoder_capture_sizes`, `served_mode` |
| `engine_flags` | `check_engine_config`, `missing_core_items`, `runner_mode_refusals` |
| `locales` | `default_locale` |
| `nemotron_asr.advance` | `ROW_STATUS_BURST_OVERFLOW`, `ROW_STATUS_DECODE_INVARIANT`, `ROW_STATUS_ENVELOPE`, `ROW_STATUS_PLANNED_REJECTION`, `ROW_STATUS_ROLE_MISMATCH`, `ROW_STATUS_STREAM_FAILED`, `write_rejected_rows` |
| `nemotron_asr.featurizer` | `MelFeaturizer` |
| `nemotron_asr.frontend` | `ROW_STATUS_CHUNK_SAMPLES`, `ROW_STATUS_FINALIZED`, `ROW_STATUS_GEOMETRY` |
| `nemotron_asr.graph_memory` | `HeldMemory`, `allocate_margin`, `format_bytes`, `free_memory`, `kept_memory`, `profiling_requirement`, `release_error_frames`, `retained`, `serving_excess` |
| `nemotron_asr.label_values` | `CONFIDENCE_COLUMN`, `FRAME_COLUMN`, `TOKEN_VALUE_NAMES` |
| `nemotron_asr.model_state_v2` | `NemotronASRModelState` (subclassed) |
| `nemotron_asr.nemotron_asr` | `NemotronASRForRNNT` (not subclassed: its methods are taken as class attributes, below) |
| `nemotron_asr.output_ring` | `RingSampler` (subclassed), `core_carries_token_values` |
| `nemotron_asr.plan` | `RequestRowFault` |
| `nemotron_asr.processor` | `FILE_HEADER_KEY`, `NemotronASRDummyInputsBuilder`, `NemotronASRMultiModalProcessor` (subclassed), `NemotronASRProcessingInfo` |
| `nemotron_asr.rnnt` | `DecodeState`, `Joint`, `Predictor`, `decode_dense_masked_frames`, `greedy_decode_chunk` |
| `nemotron_asr.state_layer` | `NemotronStateLayer` |
| `nemotron_asr.state_profile` | `StateDescriptor`, `StateLayout` |
| `nemotron_asr.state_scatter` | `execute_masked_page_scatter_`, `launch_rejected_row_scatter`, `validate_masked_page_scatter` |
| `session.errors` | `SessionRefused` |
| `session.factory` | `FILE_FEED_UNITS`, `FLUSHED`, `OPEN`, `PUNCT_RUN_KEEP`, `SessionLease` (subclassed), `StreamingSessionFactory` (subclassed), `VALUE_COLUMNS`, `build_session_factory` (SESS-FAC-010) |
| `session.options` | `EndpointingRefused`, `UNSUPPORTED`, `stream_extra_args` |
| `session.packer` | `ENVELOPE_VERSION`, `HEADER_LIMIT`, `wall_clock_ms` |
| `session.segments` | `FileTranscript`, `SegmentReport`, `UnitFrames`, `join_finals` |
| `session.vocabulary` | `Vocabulary` |

A configuration class of the other plugin declares its hook-captured graph with the class attribute
`hook_captured_graph`, which `engine_flags.selects_hook_captured_graph` reads for the runner check
and for the model state's `needs_cudagraph_capture` (REG-ENG-025, REG-MEM-019).

**String-registered targets** (promised; registered by name, so absent from an import closure): the
tokenizer class `vllm_nemotron_asr_streaming.tokenizer_mode:NemotronAsrStreamingTokenizer`, which
the other plugin registers under its own tokenizer mode.

**Pin-protected names** (used by the package, not promised). The same test checks that each exists,
so that this list stays true; a change that removes or renames one updates the list. A name of a class
can be a method, a dataclass field or an attribute that `__init__` sets:

| Module or class | Names |
| --- | --- |
| `nemotron_asr.transaction_graph` | `_all_fit`, `_describe_layouts`, `_views_layout` |
| `session.factory` | `_check_samples` |
| `session.packer` | `_drain` |
| `streaming_config` | `_generation_errors`, `_turn_off_mm_processor_cache` (called with the architecture its log names) |
| `nemotron_asr.nemotron_asr:NemotronASRForRNNT` | `_endpoint_controls`, `_forward_return`, `_label_confidence`, `_rows_by_position`, `compute_logits`, `embed_input_ids`, `embed_multimodal`, `get_generation_prompt`, `get_speech_to_text_config` |
| `nemotron_asr.model_state_v2` | `_Request`, `_Screen` |
| `nemotron_asr.model_state_v2:NemotronASRModelState` | `_request_shape_fault`, `_requests`, `_ring`, `_row_features`, `_screen_rows`, `_snapshot`, `custom_sampler`, `envelope_fault`, `envelope_geometry_count`, `get_supported_generation_tasks`, `project_state_pools`, `retire_stream` |
| `nemotron_asr.model_state_v2:_Request` | `fault`, `metadata`, `planning_failed` |
| `nemotron_asr.model_state_v2:_Screen` | `encoder_inputs`, `failed`, `headers`, `input_batch` |
| `nemotron_asr.model_state_v2:ProjectionSnapshot` | `stream_headers` |

**Borrowed behaviour** (pin-protected). The other plugin's model state reads the inherited
`_requests` in `retire_stream` and relies on a retiring request having left it by then. Its model state
for whole files overrides `_request_shape_fault` and `_screen_rows`, so it also relies on when the
inherited planning calls them and on what planning does with a `_Screen`: a request in `failed` fails
alone, and `headers` becomes the snapshot's `stream_headers`. Its session
lease uses the inherited private machinery of `SessionLease` (the call and I/O scopes, sending,
report collection, failure and cancellation). Its session factory does not call the parent
constructor: it initializes the factory state itself, overrides `_make_lease` and uses the inherited
`_segmenter` and `_start_cleanup`. No test here covers these; the other plugin's engine and serving
tests do.

**Test-only** (used by the other plugin's tests and copied test support; not public API): `register`
and `Nemotron3_5AsrStreamingForRNNT` of the package; `card_parser.NemotronAsrStreamingConfigParser`;
`streaming_config.Nemotron3_5AsrStreamingConfig`; `model.Nemotron3_5AsrStreamingForRNNT`;
`engine_flags.selects_hook_captured_graph`; the `nemotron_asr` modules `decode_graph`,
`encoder_execution`, `nemotron_asr` and `transaction_graph`, whose `capture_pool` its CUDA double
replaces; `session.create_session_factory`; `session.errors.SessionFailed`;
`session.factory.FAILED`; the constructors `Vocabulary.from_pieces` and
`NemotronAsrStreamingTokenizer.from_pretrained` of two promised classes; and names from the lists above.

## Future roadmap

- **Page initial values in core.** Trigger: the `registration` design's Future roadmap 10. Shape:
  `state_layer` drops `initialize_pages`, and the forward's call to it goes.
- **Multi-unit rows.** Trigger: the `registration` design's Future roadmap 12. Shape: the
  transaction-graph seams address units instead of rows.
