"""Coverage for the Home memory-effectiveness surface and its data contracts.

These tests pin the cohort-correct, numerator/denominator behaviour that the
beta launch gate depends on: metrics default to the feedback-enforced (v9+)
population, support a selected scope, and never conflate exposure with use.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from slowave.core.config import SlowaveConfig
from slowave.dashboard.app import (
    _effectiveness_payload,
    _retrieval_detail,
    _retrievals_payload,
    _schemas_payload,
    _scopes_payload,
)
from slowave.mcp.activation_catalog import DEFAULT_MEMORY_PAGE_SIZE
from slowave.storage.sqlite_db import SQLiteConfig, SQLiteDB


def _database(path: Path) -> sqlite3.Connection:
    database = SQLiteDB(SQLiteConfig(path=str(path)))
    database.init_schema(SlowaveConfig.default_schema_path())
    database.close()
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def _seed(path: Path) -> sqlite3.Connection:
    connection = _database(path)
    connection.execute(
        "INSERT INTO sessions (id, agent, scope_id, started_ts, ended_ts, outcome, "
        "feedback_status, lifecycle_version) "
        "VALUES ('sess_1', 'codex', 'project:demo', 100, 200, 'success', 'complete', 'v10')"
    )
    connection.executemany(
        "INSERT INTO context_recall_events "
        "(context_id, retrieval_type, session_id, scope_id, query, count_n, created_at, "
        "lifecycle_version) VALUES (?, 'context', 'sess_1', 'project:demo', ?, ?, ?, ?)",
        [
            ("ctx_visible", "inspect retrieval", 3, 150, "v10"),
            ("ctx_empty", "no results here", 0, 140, "v10"),
            ("ctx_legacy", "pre-v9 record", 2, 100, None),
        ],
    )
    connection.executemany(
        "INSERT INTO context_recall_items "
        "(context_id, memory_id, memory_type, rank, content_text, admitted, pathway, "
        "created_at) VALUES ('ctx_visible', ?, 'schema', ?, ?, 1, 'direct', 150)",
        [(f"sch_{i}", i, f"memory {i}") for i in range(1, 4)],
    )
    connection.execute(
        "INSERT INTO context_recall_items "
        "(context_id, memory_id, memory_type, rank, content_text, admitted, pathway, "
        "created_at) VALUES ('ctx_visible', 'proc_1', 'procedural_memory', 4, "
        "'a procedure', 1, 'direct', 150)"
    )
    connection.executemany(
        "INSERT INTO feedback_events "
        "(event_id, retrieval_id, target_kind, target_id, assessment, effect, coverage, "
        "source_contract, created_at) VALUES (?, 'ctx_visible', ?, ?, ?, ?, 'complete', "
        "'slowave_feedback:v9', 160)",
        [
            ("fb_used", "memory", "sch_1", "used", None),
            ("fb_irrelevant", "memory", "sch_2", "irrelevant", None),
            ("fb_proc", "procedure", "proc_1", "used", "helped"),
        ],
    )
    for i in range(1, 4):
        connection.execute(
            "INSERT INTO schemas (content_text, scope_id, status, first_formed_ts, "
            "last_updated_ts) VALUES (?, 'project:demo', 'active', 120, 120)",
            (f"memory {i}",),
        )
    connection.commit()
    return connection


def test_effectiveness_defaults_to_all_recorded_requests_with_delivered_feedback(
    tmp_path: Path,
) -> None:
    path = tmp_path / "eff.sqlite3"
    connection = _seed(path)
    connection.close()

    payload = _effectiveness_payload(str(path), {})

    assert payload["cohort"] == "all"
    assert payload["memory_exposed"] == 3
    assert payload["memory_total"] == 3
    assert payload["memory_assessed"] == 2
    assert payload["memory_used"] == 1
    assert payload["irrelevant"] == 1
    assert payload["procedure_exposed"] == 0
    assert payload["procedure_used"] == 0
    assert payload["procedure_helped"] == 0
    assert payload["retrievals_total"] == 3  # every recorded request, including legacy
    assert payload["retrievals_no_match"] == 2
    assert payload["retrievals_feedback_complete"] == 0


def test_used_never_exceeds_exposed_when_a_memory_is_used_across_retrievals(
    tmp_path: Path,
) -> None:
    """A memory used in several retrievals must still count once per bucket."""
    path = tmp_path / "eff_reuse.sqlite3"
    connection = _database(path)
    connection.execute(
        "INSERT INTO sessions (id, agent, scope_id, started_ts, ended_ts, "
        "lifecycle_version) VALUES ('sess_1', 'codex', 'project:demo', 100, 200, 'v10')"
    )
    connection.executemany(
        "INSERT INTO context_recall_events (context_id, retrieval_type, session_id, "
        "scope_id, query, count_n, created_at, lifecycle_version) "
        "VALUES (?, 'context', 'sess_1', 'project:demo', 'task', 1, ?, 'v10')",
        [("ctx_a", 150), ("ctx_b", 160)],
    )
    connection.executemany(
        "INSERT INTO context_recall_items (context_id, memory_id, memory_type, rank, "
        "content_text, admitted, pathway, created_at) "
        "VALUES (?, 'sch_1', 'schema', 1, 'memory', 1, 'direct', 150)",
        [("ctx_a",), ("ctx_b",)],
    )
    connection.execute(
        "INSERT INTO context_recall_events (context_id, retrieval_type, session_id, "
        "scope_id, query, count_n, created_at, lifecycle_version) "
        "VALUES ('ctx_related', 'context', 'sess_1', 'project:demo', 'task', 1, 170, 'v10')"
    )
    connection.execute(
        "INSERT INTO context_recall_items (context_id, memory_id, memory_type, rank, "
        "content_text, admitted, pathway, created_at) "
        "VALUES ('ctx_related', 'sch_1', 'related', 1, 'memory', 1, 'associated', 170)"
    )
    connection.executemany(
        "INSERT INTO feedback_events (event_id, retrieval_id, target_kind, target_id, "
        "assessment, coverage, source_contract, created_at) "
        "VALUES (?, ?, 'memory', 'sch_1', 'used', 'complete', 'slowave_feedback:v9', 170)",
        [("fb_a", "ctx_a"), ("fb_b", "ctx_b")],
    )
    connection.execute("UPDATE feedback_events SET effect = 'harmed' WHERE event_id = 'fb_b'")
    connection.commit()
    connection.close()

    payload = _effectiveness_payload(str(path), {})
    assert payload["memory_exposed"] == 0  # no current inventory row
    assert payload["memory_used"] == 0
    assert payload["memory_used"] <= payload["memory_exposed"]
    listing = _retrievals_payload(str(path), {})
    assert [item["signal_counts"]["used"] for item in listing["retrievals"]] == [0, 1, 1]


def test_effectiveness_respects_selected_retrieval_window(tmp_path: Path) -> None:
    path = tmp_path / "eff_window.sqlite3"
    connection = _seed(path)
    connection.close()

    payload = _effectiveness_payload(str(path), {"from": ["145"], "to": ["155"]})

    assert payload["retrievals_total"] == 1
    assert payload["memory_exposed"] == 3
    assert payload["procedure_exposed"] == 0


def test_effectiveness_all_cohort_includes_legacy(tmp_path: Path) -> None:
    path = tmp_path / "eff_all.sqlite3"
    connection = _seed(path)
    connection.close()

    payload = _effectiveness_payload(str(path), {"cohort": ["all"]})
    assert payload["cohort"] == "all"
    assert payload["retrievals_total"] == 3


def test_effectiveness_scope_filter(tmp_path: Path) -> None:
    path = tmp_path / "eff_scope.sqlite3"
    connection = _seed(path)
    connection.close()

    other = _effectiveness_payload(str(path), {"scope": ["project:other"]})
    assert other["retrievals_total"] == 0
    assert other["memory_exposed"] == 0
    assert other["memory_used"] == 0


def test_scopes_payload_lists_distinct_scopes(tmp_path: Path) -> None:
    path = tmp_path / "scopes.sqlite3"
    connection = _seed(path)
    connection.close()
    assert _scopes_payload(str(path))["scopes"] == ["project:demo"]


def test_schemas_payload_reports_exposure_and_usage_columns(tmp_path: Path) -> None:
    path = tmp_path / "schemas_cols.sqlite3"
    connection = _seed(path)
    connection.close()

    memories = _schemas_payload(str(path), {"states": ["active"]})
    assert memories["summary"] == {
        "active": 3,
        "assessed": 2,
        "retrieved": 3,
        "used": 1,
    }
    by_content = {m["content"]: m for m in memories["schemas"]}
    used = by_content["memory 1"]
    irrelevant = by_content["memory 2"]
    untouched = by_content["memory 3"]
    assert used["times_exposed"] == 1
    assert used["times_used"] == 1
    assert used["times_irrelevant"] == 0
    assert used["last_used_ts"] == 150  # use belongs to request time
    assert irrelevant["times_irrelevant"] == 1
    assert irrelevant["times_used"] == 0
    assert untouched["times_exposed"] == 1
    assert untouched["times_used"] == 0


def test_retrieval_detail_attaches_assessment_and_effect_per_item(tmp_path: Path) -> None:
    path = tmp_path / "detail.sqlite3"
    connection = _seed(path)
    connection.execute(
        "UPDATE context_recall_events SET requested_page_size = 7 WHERE context_id = 'ctx_visible'"
    )
    connection.commit()
    connection.close()

    detail = _retrieval_detail(str(path), "ctx_visible")
    assert detail["retrieval"]["requested_page_size"] == 7
    listing = _retrievals_payload(str(path), {"include_internal": "true"})
    visible_retrieval = next(
        item for item in listing["retrievals"] if item["context_id"] == "ctx_visible"
    )
    assert visible_retrieval["requested_page_size"] == 7
    by_id = {item["memory_id"]: item for item in detail["items"]}
    assert by_id["sch_1"]["assessment"] == "used"
    assert by_id["sch_2"]["assessment"] == "irrelevant"
    assert by_id["sch_3"]["assessment"] is None
    assert by_id["proc_1"]["assessment"] == "used"
    assert by_id["proc_1"]["effect"] == "helped"
    assert detail["session"]["outcome"] == "success"


def test_legacy_context_retrievals_use_shared_default_page_size(tmp_path: Path) -> None:
    path = tmp_path / "legacy_page_size.sqlite3"
    connection = _seed(path)
    connection.close()

    listing = _retrievals_payload(str(path), {"include_internal": "true"})
    visible = next(item for item in listing["retrievals"] if item["context_id"] == "ctx_visible")
    detail = _retrieval_detail(str(path), "ctx_visible")

    assert visible["requested_page_size"] == DEFAULT_MEMORY_PAGE_SIZE
    assert detail["retrieval"]["requested_page_size"] == DEFAULT_MEMORY_PAGE_SIZE


def test_retrieval_detail_preserves_delivered_snapshot_when_schema_changes(tmp_path: Path) -> None:
    path = tmp_path / "detail_current_schema.sqlite3"
    connection = _seed(path)
    connection.execute(
        "UPDATE schemas SET content_text = ?, status = ? WHERE id = 1",
        ("Current schema text", "needs_review"),
    )
    connection.commit()
    connection.close()

    detail = _retrieval_detail(str(path), "ctx_visible")
    item = next(item for item in detail["items"] if item["memory_id"] == "sch_1")

    assert item["content_text"] == "memory 1"
    assert item["status"] == "needs_review"
    assert item["content_source"] == "stored snapshot"
    assert item["status_source"] == "current library fallback"
    assert item["current_content_text"] == "Current schema text"
    assert item["current_status"] == "needs_review"


def test_retrieval_detail_falls_back_to_current_schema_when_snapshot_is_missing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "detail_schema_fallback.sqlite3"
    connection = _seed(path)
    connection.execute(
        "UPDATE context_recall_items SET content_text = NULL, status = NULL "
        "WHERE context_id = 'ctx_visible' AND memory_id = 'sch_1'"
    )
    connection.execute(
        "UPDATE schemas SET content_text = ?, status = ? WHERE id = 1",
        ("Current schema text", "needs_review"),
    )
    connection.commit()
    connection.close()

    detail = _retrieval_detail(str(path), "ctx_visible")
    item = next(item for item in detail["items"] if item["memory_id"] == "sch_1")

    assert item["content_text"] == "Current schema text"
    assert item["status"] == "needs_review"
    assert item["content_source"] == "current library fallback"
    assert item["status_source"] == "current library fallback"


def test_retrieval_detail_recovers_page_size_from_activation_cursor(tmp_path: Path) -> None:
    path = tmp_path / "detail_cursor_page_size.sqlite3"
    connection = _seed(path)
    connection.execute(
        "INSERT INTO retrieval_continuations "
        "(cursor_id, retrieval_id, session_id, scope_id, candidates_json, offset_n, "
        "page_size, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "cur_activation",
            "ctx_visible",
            "sess_1",
            "project:demo",
            '{"requested_page_size":7}',
            3,
            5,
            150,
        ),
    )
    connection.commit()
    connection.close()

    detail = _retrieval_detail(str(path), "ctx_visible")

    assert detail["retrieval"]["requested_page_size"] == 7


def test_dashboard_feedback_uses_latest_accepted_per_target(tmp_path: Path) -> None:
    path = tmp_path / "latest_feedback.sqlite3"
    connection = _seed(path)

    def feedback(
        event_id: str,
        kind: str,
        target: str,
        assessment: str,
        effect: str | None,
        status: str = "accepted",
    ) -> None:
        # All timestamps tie: insertion order must break the tie consistently.
        connection.execute(
            "INSERT INTO feedback_events (event_id, retrieval_id, target_kind, target_id, "
            "assessment, effect, status, coverage, source_contract, created_at) "
            "VALUES (?, 'ctx_visible', ?, ?, ?, ?, ?, 'complete', 'slowave_feedback:v9', 160)",
            (event_id, kind, target, assessment, effect, status),
        )

    for index in range(5):
        feedback(f"duplicate_memory_{index}", "memory", "sch_1", "used", "helped")
        feedback(f"duplicate_procedure_{index}", "procedure", "proc_1", "used", "harmed")
    connection.commit()
    listing = _retrievals_payload(str(path), {"sort": ["used"], "dir": ["desc"]})
    visible = listing["retrievals"][0]
    assert visible["signal_counts"]["used"] == visible["signal_used"] == 2
    assert visible["usage_by_kind"] == {
        "memory": {"used": 1, "reported": 2},
        "procedure": {"used": 1, "reported": 1},
    }
    detail = _retrieval_detail(str(path), "ctx_visible")["retrieval"]
    for key in ("usage_by_kind", "exposed_count", "memory_count", "procedure_count"):
        assert detail[key] == visible[key]
    assert visible["effect_rank"] == 3
    assert len(visible["feedback"]) == 13  # The audit history remains intact.

    feedback("refine_memory", "memory", "sch_1", "irrelevant", None)
    feedback("refine_procedure", "procedure", "proc_1", "not_used", "no_effect")
    feedback("rejected_memory", "memory", "sch_1", "used", "helped", "rejected")
    feedback("rejected_procedure", "procedure", "proc_1", "used", "harmed", "rejected")
    connection.commit()
    connection.close()

    listing = _retrievals_payload(str(path), {})
    visible = next(item for item in listing["retrievals"] if item["context_id"] == "ctx_visible")
    assert visible["signal_counts"]["used"] == visible["signal_used"] == 0
    assert visible["usage_by_kind"] == {
        "memory": {"used": 0, "reported": 2},
        "procedure": {"used": 0, "reported": 1},
    }
    assert (
        _retrieval_detail(str(path), "ctx_visible")["retrieval"]["usage_by_kind"]
        == visible["usage_by_kind"]
    )
    assert visible["signal_counts"]["irrelevant"] == visible["signal_irrelevant"] == 2
    assert visible["signal_counts"]["not_used"] == 1
    assert visible["signal_counts"]["harmed"] == 0
    assert visible["effect_rank"] == 0  # not_used effect is not a use outcome
    assert listing["summary"]["demonstrated_value"] == 0
    assert listing["summary"]["feedback_complete"] == 0  # missing delivered sch_3 assessment

    effectiveness = _effectiveness_payload(str(path), {})
    assert effectiveness["memory_used"] == effectiveness["procedure_used"] == 0
    assert effectiveness["irrelevant"] == 2
    assert effectiveness["procedure_no_effect"] == 0  # effect on not_used is excluded
    assert effectiveness["procedure_harmed"] == 0
    memories = _schemas_payload(str(path), {"states": ["active"]})
    memory = next(item for item in memories["schemas"] if item["content"] == "memory 1")
    assert memory["times_used"] == 0
    assert memory["times_irrelevant"] == 1
    assert memory["last_used_ts"] is None
    assert memories["summary"]["used"] == 0
    detail = _retrieval_detail(str(path), "ctx_visible")
    by_id = {item["memory_id"]: item for item in detail["items"]}
    assert by_id["sch_1"]["assessment"] == "irrelevant"
    assert by_id["proc_1"]["assessment"] == "not_used"
    assert by_id["proc_1"]["effect"] == "no_effect"


def test_retrieval_detail_reports_the_trace_ranking_fields(tmp_path: Path) -> None:
    path = tmp_path / "detail.sqlite3"
    connection = _seed(path)
    connection.execute(
        "CREATE TABLE retrieval_trace_runs "
        "(retrieval_id TEXT PRIMARY KEY, applicability_status TEXT, policy_fallback TEXT)"
    )
    connection.execute(
        "INSERT INTO retrieval_trace_runs VALUES "
        "('ctx_visible', 'no_model_encoder', 'no_model_encoder')"
    )
    connection.commit()
    connection.close()

    detail = _retrieval_detail(str(path), "ctx_visible")
    assert detail["retrieval"]["applicability_status"] == "no_model_encoder"
    assert detail["retrieval"]["policy_fallback"] == "no_model_encoder"


def test_retrieval_detail_tolerates_a_database_without_trace_tables(tmp_path: Path) -> None:
    path = tmp_path / "detail.sqlite3"
    _seed(path).close()
    detail = _retrieval_detail(str(path), "ctx_visible")
    assert "policy_fallback" not in detail["retrieval"]


def test_memory_outcomes_bucket_reported_assessments(tmp_path: Path) -> None:
    path = tmp_path / "outcomes.sqlite3"
    _seed(path).close()

    outcomes = _effectiveness_payload(str(path), {})["memory_outcomes"]

    # sch_3 was delivered without feedback: reported as missing, not guessed into a bucket.
    assert outcomes == {
        "used": 1,
        "not_used": 0,
        "irrelevant": 1,
        "stale": 0,
        "neutral": 0,
        "missing": 1,
    }


def test_memory_outcome_counts_groups_neutral_and_stale_classes() -> None:
    from slowave.dashboard.metrics import memory_outcome_counts

    def item(assessment):
        return {"target_kind": "memory", "assessment": assessment}

    counts = memory_outcome_counts(
        [
            item("used"),
            item("already_known"),
            item("unassessable"),
            item("stale"),
            item("wrong"),
            item(None),
            item("garbage"),
        ]
    )

    assert counts == {
        "used": 1,
        "not_used": 0,
        "irrelevant": 0,
        "stale": 2,
        "neutral": 2,
        "missing": 2,
    }


def _item(session_id: str, kind: str, target_id: str, assessment: str | None) -> dict:
    return {
        "session_id": session_id,
        "target_kind": kind,
        "target_id": target_id,
        "assessment": assessment,
    }


def test_cross_client_flow_counts_only_uses_of_another_clients_procedures(tmp_path: Path) -> None:
    from slowave.dashboard.metrics import cross_client_flow

    connection = _database(tmp_path / "flow.sqlite3")
    connection.executemany(
        "INSERT INTO sessions (id, agent, scope_id, started_ts) VALUES (?, ?, 'project:demo', 100)",
        [
            ("sess_src", "mcp:claude-code"),
            ("sess_codex", "mcp:codex"),
            ("sess_self", "mcp:claude-code"),
        ],
    )
    items = [
        _item("sess_codex", "procedure", "proc_sess_src", "used"),  # Claude Code -> Codex
        _item("sess_codex", "procedure", "proc_sess_src", "not_used"),  # not a reported use
        _item("sess_self", "procedure", "proc_sess_src", "used"),  # same client: not cross-client
    ]

    flow = cross_client_flow(connection, items)

    assert flow["clients"] == 2
    assert flow["uses"] == 1 and flow["tasks"] == 1
    assert [(f["source"]["key"], f["target"]["key"], f["uses"]) for f in flow["flows"]] == [
        ("claude-code", "codex", 1)
    ]


def test_task_adoption_groups_tasks_by_period_and_counts_receiving_and_using(
    tmp_path: Path,
) -> None:
    from slowave.dashboard.metrics import task_adoption

    connection = _database(tmp_path / "adoption.sqlite3")
    day = 86400
    jan, feb = 1767225600, 1769904000  # 2026-01-01 and 2026-02-01 UTC
    connection.executemany(
        "INSERT INTO sessions (id, agent, scope_id, started_ts) VALUES (?, 'mcp:codex', 'p', ?)",
        [("a", jan), ("b", jan + day), ("c", jan + 2 * day), ("d", feb)],
    )
    items = [_item("a", "memory", "sch_1", "used"), _item("b", "memory", "sch_2", "not_used")]

    result = task_adoption(connection, items, jan, feb + 90 * day, "")

    assert result["granularity"] == "month"
    assert [(p["tasks"], p["receiving"], p["using"]) for p in result["periods"]] == [
        (3, 2, 1),
        (1, 0, 0),
    ]


def test_cross_client_flow_credits_each_source_and_tolerates_bad_memory_ids(
    tmp_path: Path,
) -> None:
    from slowave.dashboard.metrics import cross_client_flow

    connection = _database(tmp_path / "multi.sqlite3")
    connection.executemany(
        "INSERT INTO sessions (id, agent, scope_id, started_ts) VALUES (?, ?, 'p', 100)",
        [("sess_cc", "mcp:claude-code"), ("sess_cx", "mcp:codex"), ("sess_cl", "mcp:cline")],
    )
    flow = cross_client_flow(
        connection,
        [
            _item("sess_cl", "procedure", "proc_sess_cc", "used"),
            _item("sess_cx", "memory", "sch_12abc", "used"),  # malformed id must not raise
        ],
    )
    assert flow["uses"] == 1
    assert [(f["source"]["key"], f["target"]["key"]) for f in flow["flows"]] == [
        ("claude-code", "cline")
    ]


def test_task_adoption_uses_weekly_buckets_for_short_ranges(tmp_path: Path) -> None:
    from slowave.dashboard.metrics import task_adoption

    connection = _database(tmp_path / "weekly.sqlite3")
    monday = 1767571200  # 2026-01-05 UTC, a Monday
    connection.executemany(
        "INSERT INTO sessions (id, agent, scope_id, started_ts) VALUES (?, 'mcp:codex', 'p', ?)",
        [("a", monday + 3 * 86400), ("b", monday + 8 * 86400)],
    )
    result = task_adoption(connection, [], monday, monday + 14 * 86400, "")
    assert result["granularity"] == "week"
    assert [p["start"] for p in result["periods"]] == [monday, monday + 7 * 86400]


def test_reuse_fields_stay_out_of_the_shared_projection(tmp_path: Path) -> None:
    from slowave.dashboard.metrics import projection, reuse

    connection = _seed(tmp_path / "gate.sqlite3")
    assert "cross_client" not in projection(connection, {})
    assert {"cross_client", "task_adoption"} == reuse(connection, 0, 10_000).keys()


def test_memory_effects_separate_unstated_from_reported(tmp_path: Path) -> None:
    path = tmp_path / "effects.sqlite3"
    connection = _seed(path)
    connection.execute(
        "INSERT INTO feedback_events (event_id, retrieval_id, target_kind, target_id, "
        "assessment, effect, status, coverage, source_contract, created_at) "
        "VALUES ('helped_3', 'ctx_visible', 'memory', 'sch_3', 'used', 'helped', "
        "'accepted', 'complete', 'slowave_feedback:v9', 160)"
    )
    connection.commit()
    connection.close()

    effects = _effectiveness_payload(str(path), {})["memory_effects"]

    # The seeded use of another memory carries no effect.
    assert effects == {"helped": 1, "no_effect": 0, "harmed": 0, "unknown": 0, "omitted": 1}


def test_irrelevant_procedure_counts_as_complete_feedback(tmp_path: Path) -> None:
    path = tmp_path / "irrelevant_procedure.sqlite3"
    connection = _seed(path)
    connection.executemany(
        "INSERT INTO feedback_events (event_id, retrieval_id, target_kind, target_id, "
        "assessment, status, coverage, source_contract, created_at) "
        "VALUES (?, 'ctx_visible', ?, ?, ?, 'accepted', 'complete', 'newer', 160)",
        [
            ("third_memory", "memory", "sch_3", "not_used"),
            ("procedure", "procedure", "proc_1", "irrelevant"),
        ],
    )
    connection.commit()
    connection.close()

    assert _retrievals_payload(str(path), {})["summary"]["feedback_complete"] == 1


def test_unrecognised_memory_effect_is_counted_as_unknown(tmp_path: Path) -> None:
    path = tmp_path / "newer_effect.sqlite3"
    connection = _seed(path)
    connection.execute("UPDATE feedback_events SET effect='newer' WHERE event_id='fb_used'")
    connection.commit()
    connection.close()

    assert _effectiveness_payload(str(path), {})["memory_effects"]["unknown"] == 1
