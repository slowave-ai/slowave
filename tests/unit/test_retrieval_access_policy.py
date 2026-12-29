"""Phase-2 shadow-policy tests: evidence is evaluated but never admitted live."""

from __future__ import annotations

import json
import os
import tempfile

import numpy as np
import pytest

from slowave import ops
from slowave.core.config import SlowaveConfig
from slowave.core.engine import SlowaveEngine
from slowave.core.services.feedback import _bounded_response_json
from slowave.core.services.retrieval_access import RetrievalAccessPolicy
from slowave.utils.vec import pack_f32


def _engine() -> tuple[SlowaveEngine, str]:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    return SlowaveEngine(SlowaveConfig(db_path=tmp.name, dim=2, disable_encoder=True)), tmp.name


def _cleanup(path: str) -> None:
    for ext in ("", "-wal", "-shm"):
        target = path + ext
        if os.path.exists(target):
            os.remove(target)


def test_bounded_response_json_remains_parseable_when_truncated() -> None:
    response = {
        "memory_ids": ["sch_1", "sch_2"],
        "shadow_access_traces": [{"id": index, "reason": "x" * 80} for index in range(20)],
    }

    stored = _bounded_response_json(response, 500)
    decoded = json.loads(stored)

    assert len(stored) <= 500
    assert decoded["_truncated"] is True
    assert decoded["memory_ids"] == ["sch_1", "sch_2"]
    assert decoded["omitted_counts"]["shadow_access_traces"] > 0


def _evidence(
    engine: SlowaveEngine, *, schema_id: int, useful: int, irrelevant: int, pathway: str = "direct"
) -> None:
    conn = engine.db.connect()
    cue = np.array([1.0, 0.0], dtype=np.float32)
    cue_id = conn.execute(
        """INSERT INTO retrieval_cue_prototypes
           (embedding, dim, scope_id, scope_kind, task_type, first_seen_ts, last_seen_ts)
           VALUES (?, 2, 'project:access', 'project', 'coding', 1, 1)""",
        (pack_f32(cue),),
    ).lastrowid
    conn.execute(
        """INSERT INTO schema_retrieval_evidence
           (schema_id, cue_prototype_id, pathway, useful_count, irrelevant_count, updated_at)
           VALUES (?, ?, ?, ?, ?, 1)""",
        (schema_id, cue_id, pathway, useful, irrelevant),
    )
    conn.commit()


def test_shadow_policy_inhibits_only_repeated_matching_direct_irrelevance() -> None:
    engine, path = _engine()
    try:
        schema_id = engine.schemas.create(
            content_text="valid claim",
            facets={},
            tags=[],
            embedding=np.array([1.0, 0.0], dtype=np.float32),
        )
        _evidence(engine, schema_id=schema_id, useful=0, irrelevant=2)
        trace = RetrievalAccessPolicy(engine.db).evaluate(
            schema_id=schema_id,
            raw_semantic_relevance=0.80,
            pathway="direct",
            cue_embedding=np.array([1.0, 0.0], dtype=np.float32),
            scope_id="project:access",
            task_type="coding",
        )
        assert trace["hypothetical_admitted"] is False
        assert trace["reason"] == "cue_inhibited"
        assert trace["inhibition_strength"] == 0.35
        assert trace["access_state"] == "inhibited"
    finally:
        engine.close()
        _cleanup(path)


def test_shadow_policy_preserves_pathway_isolation_and_explicit_use_recovery() -> None:
    engine, path = _engine()
    try:
        schema_id = engine.schemas.create(
            content_text="valid claim",
            facets={},
            tags=[],
            embedding=np.array([1.0, 0.0], dtype=np.float32),
        )
        _evidence(engine, schema_id=schema_id, useful=2, irrelevant=2, pathway="graph")
        direct = RetrievalAccessPolicy(engine.db).evaluate(
            schema_id=schema_id,
            raw_semantic_relevance=0.80,
            pathway="direct",
            cue_embedding=np.array([1.0, 0.0], dtype=np.float32),
            scope_id="project:access",
            task_type="coding",
        )
        graph = RetrievalAccessPolicy(engine.db).evaluate(
            schema_id=schema_id,
            raw_semantic_relevance=0.80,
            pathway="graph",
            cue_embedding=np.array([1.0, 0.0], dtype=np.float32),
            scope_id="project:access",
            task_type="coding",
        )
        assert direct["reason"] == "no_matching_access_evidence"
        assert graph["hypothetical_admitted"] is True
        assert graph["inhibition_strength"] == 0.0
    finally:
        engine.close()
        _cleanup(path)


def test_shadow_policy_labels_strong_direct_recovery_override() -> None:
    engine, path = _engine()
    try:
        schema_id = engine.schemas.create(
            content_text="valid claim",
            facets={},
            tags=[],
            embedding=np.array([1.0, 0.0], dtype=np.float32),
        )
        _evidence(engine, schema_id=schema_id, useful=0, irrelevant=3)
        trace = RetrievalAccessPolicy(engine.db).evaluate(
            schema_id=schema_id,
            raw_semantic_relevance=0.96,
            pathway="direct",
            cue_embedding=np.array([1.0, 0.0], dtype=np.float32),
            scope_id="project:access",
            task_type="coding",
        )
        assert trace["hypothetical_admitted"] is True
        assert trace["reason"] == "inhibition_override"
        assert trace["inhibition_strength"] == 0.70
    finally:
        engine.close()
        _cleanup(path)


def test_activate_persists_shadow_trace_without_changing_visible_admission() -> None:
    engine, path = _engine()
    try:

        class Encoder:
            def encode(self, _text: str) -> np.ndarray:
                return np.array([1.0, 0.0], dtype=np.float32)

        engine.encoder = Encoder()
        schema_id = engine.schemas.create(
            content_text="valid claim",
            facets={},
            tags=[],
            embedding=np.array([1.0, 0.0], dtype=np.float32),
            scope_id="project:access",
        )
        _evidence(engine, schema_id=schema_id, useful=0, irrelevant=2)
        response = ops.activate(
            engine,
            query="access policy cue",
            scope="project:access",
            task_type="coding",
            mode="strict_scope",
            min_relevance=0.0,
        )
        assert f"sch_{schema_id}" in [item["id"] for item in response["schemas"]]
        stored = (
            engine.db.connect()
            .execute(
                "SELECT response_json FROM context_recall_events WHERE context_id = ?",
                (response["retrieval_id"],),
            )
            .fetchone()[0]
        )
        trace = json.loads(stored)["shadow_access_traces"][0]
        assert trace["hypothetical_admitted"] is False
        assert trace["reason"] == "cue_inhibited"
    finally:
        engine.close()
        _cleanup(path)


def test_batch_policy_is_cue_scope_and_pathway_specific_and_reversible() -> None:
    engine, path = _engine()
    try:
        sid = engine.schemas.create(content_text="claim", facets={}, tags=[], embedding=None)
        _evidence(engine, schema_id=sid, useful=0, irrelevant=2)
        policy = RetrievalAccessPolicy(engine.db)
        kwargs = dict(
            schema_ids=[sid],
            cue_embedding=np.array([1.0, 0.0]),
            scope_id="project:access",
            task_type="coding",
        )
        assert policy.inhibition_by_schema(**kwargs) == {sid: 0.35}
        assert (
            policy.inhibition_by_schema(**{**kwargs, "cue_embedding": np.array([0.0, 1.0])}) == {}
        )
        assert policy.inhibition_by_schema(**{**kwargs, "scope_id": "project:other"}) == {}
        assert policy.inhibition_by_schema(**kwargs, pathway="graph") == {}
        engine.db.connect().execute("UPDATE schema_retrieval_evidence SET useful_count=1")
        assert policy.inhibition_by_schema(**kwargs) == {}
    finally:
        engine.close()
        _cleanup(path)


def test_live_v2_admission_uses_cue_inhibition_and_preserves_constraints(monkeypatch):
    from slowave.core import admission_v2
    from slowave.core.activation_selection import ContributionCandidate

    engine, path = _engine()
    try:
        ids = [
            engine.schemas.create(content_text=f"claim {i}", facets={}, tags=[], embedding=None)
            for i in range(2)
        ]
        for sid in ids:
            _evidence(engine, schema_id=sid, useful=0, irrelevant=2)
        candidates = [
            ContributionCandidate(
                memory_id=sid,
                text=f"claim {i}",
                score=0.9,
                eligible=True,
                eligibility_reason="eligible",
                need_indexes=(0,),
                facets={"schema_class": "constraint" if i else "fact"},
            )
            for i, sid in enumerate(ids)
        ]
        monkeypatch.setattr(admission_v2, "pool_features", lambda *args, **kwargs: np.zeros((2, 1)))
        monkeypatch.setattr(
            admission_v2, "cheap_probability", lambda features: np.array([0.9, 0.8])
        )
        kwargs = dict(
            candidates=candidates,
            schemas={sid: engine.schemas.get(sid) for sid in ids},
            need_texts=["cue"],
            e5_evidence={},
            probability_out={},
            access_scope="project:access",
            access_task_type="coding",
        )
        original, _ = engine._retrieval._admit_v2(**kwargs)
        changed, _ = engine._retrieval._admit_v2(
            **{**kwargs, "probability_out": {}, "access_cue_embedding": np.array([1.0, 0.0])}
        )
        assert [x.schema.id for x in original] == ids
        assert [x.schema.id for x in changed] == ids[::-1]
        assert changed[0].score == 0.8
        assert changed[1].score == 0.9 * 0.65
        other, _ = engine._retrieval._admit_v2(
            **{**kwargs, "probability_out": {}, "access_cue_embedding": np.array([0.0, 1.0])}
        )
        assert [x.schema.id for x in other] == ids
    finally:
        engine.close()
        _cleanup(path)


def _assess(
    engine: SlowaveEngine,
    *,
    retrieval_id: str,
    schema_id: int,
    assessment: str,
    created_at: int = 1,
    effect: str | None = None,
) -> None:
    conn = engine.db.connect()
    conn.execute(
        """INSERT INTO feedback_events
           (event_id, retrieval_id, scope_id, target_kind, target_id, assessment, effect,
            coverage, status, source_contract, mutation_mode, created_at)
           VALUES (?, ?, 'project:access', 'memory', ?, ?, ?, 'complete', 'accepted',
                   'test', 'active', ?)""",
        (
            f"fbe_{retrieval_id}_{created_at}",
            retrieval_id,
            f"sch_{schema_id}",
            assessment,
            effect,
            created_at,
        ),
    )
    conn.commit()


def _feedback(
    engine: SlowaveEngine, *, schema_id: int, assessment: str, times: int, effect: str | None = None
) -> list[str]:
    """Record ``times`` separate retrievals in which the memory got ``assessment``."""
    conn = engine.db.connect()
    retrieval_ids = []
    for _ in range(times):
        retrieval_id = (
            f"ctx_{conn.execute('SELECT COUNT(*) FROM context_recall_events').fetchone()[0]}"
        )
        conn.execute(
            "INSERT INTO context_recall_events (context_id, scope_id, created_at) "
            "VALUES (?, 'project:access', 1)",
            (retrieval_id,),
        )
        _assess(
            engine,
            retrieval_id=retrieval_id,
            schema_id=schema_id,
            assessment=assessment,
            effect=effect,
        )
        retrieval_ids.append(retrieval_id)
    return retrieval_ids


def _memory(engine: SlowaveEngine, text: str) -> int:
    return engine.schemas.create(content_text=text, facets={}, tags=[], embedding=None)


def test_rejection_suppresses_a_memory_rejected_five_times_and_rarely_used() -> None:
    engine, path = _engine()
    try:
        schema_id = _memory(engine, "often off-topic claim")
        _feedback(engine, schema_id=schema_id, assessment="irrelevant", times=5)
        _feedback(engine, schema_id=schema_id, assessment="used", times=1)

        strengths = RetrievalAccessPolicy(engine.db).rejection_strengths({schema_id: "fact"})

        assert strengths == {schema_id: 1.0}
    finally:
        engine.close()
        _cleanup(path)


def test_rejection_spares_a_memory_used_more_than_a_quarter_as_often() -> None:
    engine, path = _engine()
    try:
        schema_id = _memory(engine, "sometimes right")
        _feedback(engine, schema_id=schema_id, assessment="irrelevant", times=5)
        _feedback(engine, schema_id=schema_id, assessment="used", times=2)

        assert RetrievalAccessPolicy(engine.db).rejection_strengths({schema_id: "fact"}) == {}
    finally:
        engine.close()
        _cleanup(path)


def test_rejection_does_not_count_a_harmful_use_as_a_use() -> None:
    engine, path = _engine()
    try:
        schema_id = _memory(engine, "misleading claim")
        _feedback(engine, schema_id=schema_id, assessment="irrelevant", times=5)
        _feedback(engine, schema_id=schema_id, assessment="used", times=2, effect="harmed")

        strengths = RetrievalAccessPolicy(engine.db).rejection_strengths({schema_id: "fact"})

        assert strengths == {schema_id: 1.0}
    finally:
        engine.close()
        _cleanup(path)


def test_rejection_suppresses_at_exactly_one_use_per_four_rejections() -> None:
    engine, path = _engine()
    try:
        schema_id = _memory(engine, "mostly off-topic claim")
        _feedback(engine, schema_id=schema_id, assessment="irrelevant", times=8)
        _feedback(engine, schema_id=schema_id, assessment="used", times=2)

        strengths = RetrievalAccessPolicy(engine.db).rejection_strengths({schema_id: "fact"})

        assert strengths == {schema_id: 1.0}
    finally:
        engine.close()
        _cleanup(path)


def test_rejection_counts_only_the_latest_assessment_of_each_retrieval() -> None:
    engine, path = _engine()
    try:
        schema_id = _memory(engine, "claim the agent reconsidered")
        retrievals = _feedback(engine, schema_id=schema_id, assessment="irrelevant", times=5)
        # The agent later corrects one rejection to a use: 4 irrelevant and 1 used remain.
        _assess(
            engine,
            retrieval_id=retrievals[0],
            schema_id=schema_id,
            assessment="used",
            created_at=2,
        )

        assert RetrievalAccessPolicy(engine.db).rejection_strengths({schema_id: "fact"}) == {}
    finally:
        engine.close()
        _cleanup(path)


def test_rejection_only_demotes_a_warning() -> None:
    engine, path = _engine()
    try:
        warning = _memory(engine, "careful with migrations")
        _feedback(engine, schema_id=warning, assessment="irrelevant", times=4)

        strengths = RetrievalAccessPolicy(engine.db).rejection_strengths({warning: "warning"})

        # Smoothed irrelevant rate (4+1)/(4+0+2) = 5/6; (5/6 - 0.5) / 0.5 * 0.6 = 0.4.
        assert strengths == {warning: pytest.approx(0.4)}
    finally:
        engine.close()
        _cleanup(path)


def test_rejection_never_touches_a_constraint() -> None:
    engine, path = _engine()
    try:
        constraint = _memory(engine, "never push to main")
        _feedback(engine, schema_id=constraint, assessment="irrelevant", times=10)

        strengths = RetrievalAccessPolicy(engine.db).rejection_strengths({constraint: "constraint"})

        assert strengths == {}
    finally:
        engine.close()
        _cleanup(path)


def test_rejected_memory_leaves_activation_but_stays_reachable_by_recall(monkeypatch) -> None:
    from slowave.core import admission_v2
    from slowave.core.activation_selection import ContributionCandidate

    engine, path = _engine()
    try:
        rejected, fresh = _memory(engine, "often off-topic"), _memory(engine, "fresh claim")
        _feedback(engine, schema_id=rejected, assessment="irrelevant", times=5)
        candidates = [
            ContributionCandidate(
                memory_id=sid,
                text="claim",
                score=0.9,
                eligible=True,
                eligibility_reason="eligible",
                need_indexes=(0,),
                facets={"schema_class": "fact"},
            )
            for sid in (rejected, fresh)
        ]
        monkeypatch.setattr(admission_v2, "pool_features", lambda *args, **kwargs: np.zeros((2, 1)))
        monkeypatch.setattr(
            admission_v2, "cheap_probability", lambda features: np.array([0.9, 0.8])
        )
        kwargs = dict(
            candidates=candidates,
            schemas={sid: engine.schemas.get(sid) for sid in (rejected, fresh)},
            need_texts=["cue"],
            e5_evidence={},
        )

        activation, _ = engine._retrieval._admit_v2(**kwargs, probability_out={})
        recall, _ = engine._retrieval._admit_v2(**kwargs, probability_out={}, recall=True)

        assert [item.schema.id for item in activation] == [fresh]
        assert [item.schema.id for item in recall] == [rejected, fresh]
    finally:
        engine.close()
        _cleanup(path)


def test_live_inhibition_can_be_switched_off(monkeypatch) -> None:
    engine, path = _engine()
    try:
        schema_id = engine.schemas.create(
            content_text="weak claim",
            facets={},
            tags=[],
            embedding=np.array([1.0, 0.0], dtype=np.float32),
        )
        _evidence(engine, schema_id=schema_id, useful=0, irrelevant=5)
        monkeypatch.setenv("SLOWAVE_FEEDBACK_INHIBITION", "off")
        strengths = RetrievalAccessPolicy(engine.db).inhibition_by_schema(
            schema_ids=[schema_id],
            cue_embedding=np.array([1.0, 0.0], dtype=np.float32),
            scope_id="project:access",
            task_type="coding",
        )
        assert strengths == {}
        _feedback(engine, schema_id=schema_id, assessment="irrelevant", times=5)
        assert RetrievalAccessPolicy(engine.db).rejection_strengths({schema_id: "fact"}) == {}
    finally:
        engine.close()
        _cleanup(path)
