# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the transaction-graph tests (``TXG`` specs).

The interface these tests assume is documented once, in ``support.txg_api``.

Generic fixtures, usable by every transaction-graph test module:

* ``repo_root``: the repository root.
* ``hf_config`` / ``engine_config``: factories of served and engine
  configuration doubles (``support.txg_fakes``), in the attribute shape
  ``transaction_graph_config_errors`` reads.
* ``plan_builder``: ``plan_builder("ccox", geometry=0, fresh=False,
  file=False)`` or ``plan_builder([Row(...), ...])`` builds a CPU
  ``RowPlan`` (``c`` CHUNK, ``o`` other, ``x`` planning failed).
* ``cell_inventory``: ``cell_inventory(n, geometry_index, missing=())``
  builds ``2N`` fake cells (``FakeCell`` with a ``FakeGraph`` whose
  ``replay()`` logs to ``cell_events``); ``has_graph_of(cells)`` gives the
  callable ``classify`` takes.
* ``recording_sink``: a ``RecordingSink`` commit sink.
* ``txn_env``: ``txn_env(lookahead, device="cpu")`` -> a
  ``support.txg_transaction.TransactionEnv`` (``engine`` tests only): row
  fixtures from real steps of the runnable synthetic card, composed steps,
  and the option-off transaction on cloned pools. Built once per
  ``(lookahead, device)`` per session.
* ``on_cpu``: ``on_cpu(n=2, ...)`` -> ``SimpleNamespace(env, core)``: an
  option-on model state on CPU through the fake-capture seam
  (``support.txgcap_harness.on_cpu``) and its ``support.core_order.CoreOrder``,
  not started.
* ``off_cpu``: ``off_cpu(...)`` -> the option-off environment
  (``support.txgcap_harness.build_off``).
* ``on_cuda``: ``on_cuda(lookahead=0, n=..., startup=False, ...)`` -> a
  ``support.txg_gpu.GpuEnv`` (``gpu`` tests only): the model and model state
  on CUDA with transaction graphs on; its ``core`` takes it through core's
  startup order (``startup=True`` runs it). Every environment built is shut
  down after the test.
"""

from __future__ import annotations

import functools
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "installed_engine(name, ...): the test reads the named engine runs of its "
        "module's ENGINE_RUNS, started in child processes before any test runs "
        "(support.engine_child)",
    )


#: Why the tests in :data:`STAGE_3` are skipped: the model refuses
#: transaction graphs on input-driven streams until the port's third stage
#: ports the captured transaction onto the output ring.
STAGE_3_REASON = "transaction graphs: Stage 3 of the D4 port"

#: The tests (``module::function``, every parametrization) that drive the
#: transaction-graph path through the commit sink, cached replay steps or the
#: file rows the input-driven port removed. Stage 3 rewrites them on the
#: output ring.
STAGE_3 = frozenset(
    {
        "test_capture.py::test_a_capture_call_addresses_only_block_zero_of_the_state_pools",
        "test_capture.py::test_a_capture_call_captures_no_cell_off_and_exactly_2n_on",
        "test_capture.py::test_a_validation_replay_that_changes_block_zero_fails_the_capture",
        "test_capture.py::test_capture_rows_all_name_block_zero_and_are_all_rejected",
        "test_capture.py::test_capture_rows_alternate_their_fresh_and_file_bits",
        "test_capture.py::test_cells_are_captured_largest_first_chunk_then_echo",
        "test_capture.py::test_cells_reach_the_pools_only_through_the_state_group_layouts_in_the_call",
        "test_capture.py::test_chunk_cells_nest_the_encoder_at_its_capture_size",
        "test_capture.py::test_counts_that_share_a_capture_size_share_its_entry_and_keep_their_own_transition",
        "test_capture.py::test_each_capture_row_keeps_its_rejection_whatever_block_zero_holds",
        "test_capture.py::test_each_cell_runs_reference_three_warm_ups_capture_and_one_validation_replay",
        "test_capture.py::test_every_capture_uses_cores_stream_and_pool_and_creates_neither",
        "test_capture.py::test_host_staging_inside_an_outer_capture_raises",
        "test_capture.py::test_no_nested_graph_launch_while_a_cell_captures",
        "test_capture.py::test_only_a_capture_calls_cell_programs_pass_the_capture_only_mode",
        "test_capture.py::test_outside_the_capture_only_mode_a_null_block_row_is_refused",
        "test_capture.py::test_scatter_warm_up_names_block_zero_of_each_pool_before_the_first_cell",
        "test_capture.py::test_segment_bindings_expose_their_uncaptured_paths",
        "test_capture.py::test_the_block_count_check_uses_the_admission_limit",
        "test_capture.py::test_the_call_compares_and_addresses_no_page_but_block_zero",
        "test_capture.py::test_the_capture_only_mode_accepts_rows_that_all_name_the_null_block",
        "test_capture.py::test_the_capture_only_mode_keeps_every_other_check",
        "test_capture.py::test_the_capture_only_mode_refuses_a_live_page",
        "test_capture.py::test_the_capture_stream_is_synchronized_before_the_call_ends",
        "test_capture.py::test_the_masked_scatter_receives_only_arguments_launched_at_startup",
        "test_capture.py::test_the_nested_transition_refuses_after_a_discard",
        "test_capture.py::test_the_nested_transition_refuses_another_count_or_signature",
        "test_capture.py::test_the_profiling_capture_addresses_only_block_zero_of_its_profiling_cache",
        "test_capture.py::test_the_profiling_capture_makes_no_page_count_check",
        "test_capture.py::test_the_snapshot_precedes_the_scatter_warm_up",
        "test_capture_process_constants.py::test_a_changed_process_constant_latches_and_raises",
        "test_capture_process_constants.py::test_the_check_reads_no_legacy_precision_getter",
        "test_cell_body.py::test_a_covered_step_stores_its_endpoint_pages",
        "test_cell_body.py::test_a_fresh_non_chunk_row_equals_the_option_off_transaction",
        "test_cell_body.py::test_a_seeded_sample_of_three_and_four_row_plans_equals_the_option_off_transaction",
        "test_cell_body.py::test_covered_steps_with_accepted_rows_read_nothing_on_the_host",
        "test_cell_body.py::test_each_masked_row_case_equals_the_option_off_transaction",
        "test_cell_body.py::test_every_cells_warm_ups_and_capture_read_nothing_on_the_host",
        "test_cell_body.py::test_every_plan_of_one_or_two_rows_equals_the_option_off_transaction",
        "test_cell_body.py::test_every_plan_of_three_or_four_rows_equals_the_option_off_transaction",
        "test_cell_body.py::test_plans_with_one_rejected_row_equal_the_option_off_transaction",
        "test_cell_body.py::test_the_copies_fill_the_first_p_rows_and_each_cell_gathers_by_position",
        "test_cell_body.py::test_the_static_inputs_are_binding_owned_p_max_buffers",
        "test_coverage.py::test_a_chunk_row_of_another_geometry_is_multi_geometry",
        "test_coverage.py::test_a_mixed_step_with_failed_rows_needs_the_echo_cell",
        "test_coverage.py::test_a_needed_cell_without_a_graph_is_uncaptured",
        "test_coverage.py::test_a_one_token_step_within_n_is_covered",
        "test_coverage.py::test_a_step_with_a_multi_token_row_falls_back_by_multi_token",
        "test_coverage.py::test_a_step_without_rows_is_empty",
        "test_coverage.py::test_chunk_rows_need_the_chunk_cell_and_other_rows_the_echo_cell",
        "test_coverage.py::test_classification_never_raises_on_an_unusual_plan",
        "test_coverage.py::test_classification_reads_the_cpu_plan_only",
        "test_coverage.py::test_covered_exactly_when_each_present_kind_has_its_cell",
        "test_coverage.py::test_dummy_steps_never_call_execute_on_cpu",
        "test_coverage.py::test_every_population_is_covered_at_n_equal_p_max",
        "test_coverage.py::test_ineligible_modes_are_never_covered",
        "test_coverage.py::test_multi_token_takes_precedence_over_an_absent_cell",
        "test_coverage.py::test_multi_token_takes_precedence_over_an_endpoint_signature",
        "test_coverage.py::test_n_is_the_smaller_of_p_max_and_the_admission_limit",
        "test_coverage.py::test_planning_failed_rows_count_in_p_and_e_never_k",
        "test_coverage.py::test_population_need_not_be_a_declared_entry",
        "test_coverage.py::test_rows_are_never_padded_into_a_larger_cell",
        "test_endpoint.py::test_every_cell_is_captured_with_the_endpoint_arguments",
        "test_endpoint.py::test_every_transaction_of_a_real_step_receives_the_endpoint_arguments",
        "test_endpoint.py::test_policy_rows_replay_their_cells_bit_for_bit",
        "test_endpoint.py::test_the_arena_holds_the_endpoint_vectors_of_its_rows",
        "test_endpoint.py::test_the_forward_with_the_option_on_equals_b_hook_endpoint_pages_included",
        "test_equivalence.py::test_160_ms_chunk_targets",
        "test_equivalence.py::test_160_ms_decode_reads_at_most_two_encoder_frames",
        "test_equivalence.py::test_160_ms_encoder_lengths_are_per_row_and_clamped",
        "test_equivalence.py::test_160_ms_final_tail_ignores_its_target",
        "test_equivalence.py::test_160_ms_mel_prefix_and_pre_encode_drop",
        "test_equivalence.py::test_a_chunk_cell_runs_the_option_off_encoder_entry_and_decoder_tier",
        "test_equivalence.py::test_a_served_step_does_not_depend_on_recycled_fresh_pages",
        "test_equivalence.py::test_accepted_fixtures_are_accepted",
        "test_equivalence.py::test_each_cell_equals_its_fresh_continuing_and_mixed_sub_plans",
        "test_equivalence.py::test_recycled_pages_of_fresh_rows_do_not_matter",
        "test_equivalence.py::test_split_identity_on_a_random_smoke_run",
        "test_equivalence.py::test_split_identity_on_every_accepted_plan",
        "test_equivalence.py::test_split_identity_on_random_plans",
        "test_equivalence.py::test_split_identity_with_one_rejected_row",
        "test_equivalence.py::test_the_replay_set_has_fresh_sentinel_continuing_live_and_mixed_rows",
        "test_exec_arena.py::test_planning_failed_rows_are_listed_in_the_echo_section",
        "test_exec_arena.py::test_sections_list_each_kind_in_ascending_step_position",
        "test_exec_phases.py::test_a_planning_failed_row_gets_the_rejected_row_output",
        "test_exec_phases.py::test_a_row_reads_only_its_own_inputs",
        "test_exec_phases.py::test_advance_model_rows_keeps_its_interface",
        "test_exec_phases.py::test_body_control_flow_ignores_file_and_fresh_bits",
        "test_exec_phases.py::test_body_issues_no_host_to_device_copy",
        "test_exec_phases.py::test_body_shapes_do_not_depend_on_the_fresh_count",
        "test_exec_phases.py::test_no_per_call_staging_of_fresh_positions",
        "test_exec_phases.py::test_option_off_commit_reserves_then_scatters_then_stages",
        "test_exec_phases.py::test_option_off_runs_prepare_body_commit_once_in_order",
        "test_exec_phases.py::test_output_has_one_row_per_scheduled_row",
        "test_exec_phases.py::test_outputs_follow_the_runner_order",
        "test_exec_phases.py::test_prepare_produces_the_body_vectors_on_the_host",
        "test_exec_phases.py::test_prepare_receives_no_resident_pool",
        "test_exec_phases.py::test_rows_read_and_write_at_their_own_token_positions",
        "test_exec_phases.py::test_scatter_plan_is_validated_before_the_first_scatter",
        "test_failure.py::test_a_failure_from_the_first_launch_on_latches_and_cancels",
        "test_failure.py::test_a_latched_binding_refuses_every_later_step",
        "test_failure.py::test_a_launched_step_completes_its_stage_and_collection",
        "test_failure.py::test_a_rejected_row_keeps_its_pages_while_the_others_commit",
        "test_failure.py::test_an_all_failed_step_launches_nothing_with_the_option_on",
        "test_failure.py::test_planning_failed_rows_fail_from_the_planning_failed_set",
        "test_failure.py::test_the_latch_is_checked_before_the_all_failed_bypass",
        "test_lifecycle.py::test_a_binding_of_more_pages_than_the_serving_capture_read_latches",
        "test_lifecycle.py::test_a_rebinding_with_another_layout_latches_and_raises",
        "test_lifecycle.py::test_a_rebinding_with_the_captured_layout_changes_nothing",
        "test_lifecycle.py::test_a_retry_after_a_failed_serving_capture_is_refused",
        "test_lifecycle.py::test_a_slot_at_or_above_the_extended_count_is_refused_on_the_host",
        "test_lifecycle.py::test_a_step_view_with_more_pages_than_the_cell_falls_back_on_signature",
        "test_lifecycle.py::test_bindings_before_the_serving_capture_take_no_part_in_the_comparison",
        "test_lifecycle.py::test_cells_exist_only_from_their_capture_over_the_current_layouts",
        "test_lifecycle.py::test_cells_replay_only_in_their_own_validation_and_on_verified_steps",
        "test_lifecycle.py::test_clear_releases_the_profiling_capture_and_keeps_its_figures",
        "test_lifecycle.py::test_clear_tolerates_a_profiling_capture_that_raised_or_never_ran",
        "test_lifecycle.py::test_cores_extension_with_no_more_pages_changes_nothing",
        "test_lifecycle.py::test_failed_profiling_capture_discards_everything_the_call_created",
        "test_lifecycle.py::test_failed_serving_capture_discards_everything_the_call_created",
        "test_lifecycle.py::test_prepare_execution_memory_allocates_nothing_for_transaction_graphs",
        "test_lifecycle.py::test_profiling_capture_after_a_serving_capture_attempt_is_refused",
        "test_lifecycle.py::test_profiling_capture_over_block_0_under_a_profiled_budget",
        "test_lifecycle.py::test_profiling_capture_runs_segments_warm_up_cells_then_the_margin",
        "test_lifecycle.py::test_profiling_forward_captures_and_replays_no_cell",
        "test_lifecycle.py::test_second_serving_capture_is_refused_naming_restart",
        "test_lifecycle.py::test_serving_capture_checks_the_second_capture_before_the_profiling_decision",
        "test_lifecycle.py::test_serving_capture_runs_segments_warm_up_cells_without_a_margin",
        "test_lifecycle.py::test_serving_capture_while_profiling_cells_exist_is_refused_at_entry",
        "test_lifecycle.py::test_shutdown_releases_every_cell_and_logs_the_summary",
        "test_lifecycle.py::test_shutdown_tolerates_incomplete_state",
        "test_lifecycle.py::test_steps_after_an_extension_to_fewer_pages_replay_with_no_signature_fallback",
        "test_lifecycle.py::test_transaction_graph_part_is_released_before_the_segment_graphs",
        "test_masks.py::test_a_fallback_step_launches_no_cell_and_keeps_one_chunk_bucket",
        "test_masks.py::test_a_fresh_row_starts_from_the_initial_book",
        "test_masks.py::test_all_false_masks_equal_the_stream_only_transaction",
        "test_masks.py::test_cells_bake_in_the_null_page",
        "test_masks.py::test_file_token_ids_reach_every_step",
        "test_masks.py::test_fresh_and_continuing_chunk_rows_share_one_bucket",
        "test_masks.py::test_fresh_rows_gather_zero_initial_state_from_the_null_page",
        "test_masks.py::test_no_driven_step_stores_to_the_null_page",
        "test_masks.py::test_no_transaction_stores_to_the_null_page",
        "test_masks.py::test_the_body_receives_the_file_bit_of_every_row",
        "test_masks.py::test_the_planned_rejection_bit_is_a_plan_vector",
        "test_masks.py::test_the_planned_rejection_bit_rejects_any_row",
        "test_memory.py::test_a_profiled_startup_records_the_requirement_and_its_values",
        "test_memory.py::test_a_serving_capture_failure_names_the_kv_cache_sizing",
        "test_memory.py::test_a_startup_plan_budget_is_an_expected_absence",
        "test_memory.py::test_a_transaction_graph_part_failure_names_its_phase_and_figures",
        "test_memory.py::test_every_reading_follows_a_synchronize_and_a_cache_release",
        "test_memory.py::test_profiling_capture_ends_with_one_flat_margin_and_its_raw_charge",
        "test_memory.py::test_record_holds_allocator_settings_and_versions",
        "test_memory.py::test_record_holds_call_transaction_kind_cell_and_peak_figures",
        "test_memory.py::test_record_keeps_profiling_figures_and_absorbed_rounding",
        "test_memory.py::test_serving_failure_under_a_fixed_block_count_remedies",
        "test_memory.py::test_serving_failure_under_a_fixed_budget_projects_the_remainder",
        "test_memory.py::test_serving_failure_under_a_profiled_budget_or_the_extensible_cache_remedies",
        "test_memory.py::test_serving_over_profiling_fails_startup_with_both_totals",
        "test_memory.py::test_serving_within_profiling_passes_and_no_guard_without_a_profiling_capture",
        "test_memory.py::test_the_estimate_setting_decides_the_requirement",
        "test_memory.py::test_the_record_holds_each_capture_layouts_page_count_and_the_final_count",
        "test_memory.py::test_too_few_pages_fail_the_serving_pool_access_with_a_larger_budget_or_lower_limit",
        "test_memory.py::test_transient_peak_resets_at_the_call_start",
        "test_memory.py::test_under_the_extensible_kv_cache_the_graph_memory_is_logged_as_measured",
        "test_memory.py::test_with_no_profiling_capture_the_profiling_figures_are_not_applicable",
        "test_memory.py::test_with_the_extensible_kv_cache_off_a_disabled_estimate_is_uncharged",
        "test_observability.py::test_the_capture_line_is_distinguishable_from_the_measured_line",
        "test_observability.py::test_the_capture_record_crosses_core_s_message_serializer",
        "test_observability.py::test_the_served_reader_returns_json_safe_counters",
        "test_observability.py::test_without_core_rebinding_the_final_count_is_the_bound_views_page_count",
        "test_qualification_driver.py::test_a_multi_token_row_fails_alone_among_one_token_rows",
        "test_qualification_driver.py::test_a_plan_restores_its_snapshot_on_every_step",
        "test_qualification_driver.py::test_an_exactness_run_assigns_and_writes_only_pages_up_to_the_limit",
        "test_qualification_driver.py::test_mixed_files_run_in_order_and_match_the_reference",
        "test_qualification_driver.py::test_paced_streams_run_through_the_adapter",
        "test_qualification_driver.py::test_the_adapter_drives_cores_step_lifecycle",
        "test_qualification_driver.py::test_the_fallback_mode_writes_only_its_copy_extent",
        "test_queue_counts.py::test_counts_follow_the_rows_positions",
        "test_queue_counts.py::test_each_row_reports_its_remaining_queue_count",
        "test_verification.py::test_an_unperturbed_startup_verifies",
        "test_verification.py::test_bound_views_of_fewer_pages_over_the_captured_layout_verify",
        "test_verification.py::test_bound_views_of_more_pages_than_recorded_fail_verification",
        "test_verification.py::test_checks_run_in_order_and_report_the_first_mismatch",
        "test_verification.py::test_each_recorded_quantity_is_verified_and_a_mismatch_latches",
        "test_verification.py::test_verification_replays_and_allocates_nothing",
    }
)


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    skip = pytest.mark.skip(reason=STAGE_3_REASON)
    for item in items:
        module = Path(str(item.fspath)).name
        if f"{module}::{item.originalname}" in STAGE_3:
            item.add_marker(skip)


def pytest_collection_finish(session: pytest.Session) -> None:
    """Start the installed-engine runs the selected, unskipped tests name,
    one at a time, before any test runs (``support.engine_child``): each
    engine needs its fraction of the device free, and once the in-process
    CUDA tests run, what this process holds on the device depends on which
    of them ran."""
    if session.config.option.collectonly:
        return
    runs = []
    for item in session.items:
        marker = item.get_closest_marker("installed_engine")
        if marker is None or item.get_closest_marker("skip") is not None:
            continue
        table = getattr(item.module, "ENGINE_RUNS", {})
        runs.extend((name, table[name]) for name in marker.args)
    if runs:
        from support.engine_child import prestart

        prestart(runs)


@pytest.fixture
def repo_root() -> Path:
    return REPO


@pytest.fixture
def hf_config():
    from support.txg_fakes import hf_config as make

    return make


@pytest.fixture
def engine_config():
    from support.txg_fakes import engine_config as make

    return make


@pytest.fixture
def plan_builder():
    from support.txg_fakes import Row, row_plan, rows

    def build(spec, **common):
        planned = common.pop("planned_rejection", None)
        items = rows(spec, **common) if isinstance(spec, str) else list(spec)
        assert all(isinstance(r, Row) for r in items)
        return row_plan(items, planned_rejection=planned)

    return build


@pytest.fixture
def cell_events() -> list:
    return []


@pytest.fixture
def cell_inventory(cell_events):
    from support.txg_fakes import fake_inventory

    def build(n, geometry_index=0, missing=()):
        return fake_inventory(n, geometry_index, missing=missing, events=cell_events)

    return build


@pytest.fixture
def recording_sink():
    from support.txg_fakes import RecordingSink

    return RecordingSink()


_ENVS: dict = {}


@pytest.fixture(scope="session")
def _txn_env_cache(tmp_path_factory):
    def get(lookahead: int, device: str = "cpu"):
        key = (lookahead, device)
        if key not in _ENVS:
            from support.txg_transaction import build_env

            _ENVS[key] = build_env(
                tmp_path_factory.mktemp(f"txg-env-{lookahead}-{device}"),
                lookahead,
                device=device,
            )
        return _ENVS[key]

    return get


@pytest.fixture
def txn_env(_txn_env_cache):
    return _txn_env_cache


@pytest.fixture
def on_cpu(monkeypatch, tmp_path):
    from support import txgcap_harness as t

    return functools.partial(t.on_cpu, monkeypatch, tmp_path)


@pytest.fixture
def off_cpu(monkeypatch, tmp_path):
    from support import txgcap_harness as t

    return functools.partial(t.build_off, monkeypatch, tmp_path)


@pytest.fixture
def on_cuda(monkeypatch, tmp_path, single_process_dist):
    from support.txg_gpu import build_option_on

    built = []

    def build(*, startup: bool = False, **kwargs):
        env = build_option_on(
            tmp_path / f"engine-{len(built)}",
            startup=startup,
            monkeypatch=monkeypatch,
            **kwargs,
        )
        built.append(env)
        return env

    yield build
    for env in built:
        env.shutdown()
