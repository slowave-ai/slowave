"""Persistence for cue-conditioned retrieval-access evidence."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from dataclasses import asdict, dataclass

import numpy as np

from slowave.core.services.effective_feedback import effective_feedback_sql
from slowave.storage.sqlite_db import SQLiteDB
from slowave.utils.vec import pack_f32, unpack_f32


@dataclass(frozen=True)
class RetrievalAccessPolicyConfig:
    """Live cue- and scope-conditioned inhibition parameters.

    ``cue_match_threshold`` is the similarity at which one cue's evidence counts
    for another cue. Stored cue prototypes have a median pairwise similarity
    around 0.36 on real data, so the historical 0.90 never fired; this default is
    calibrated to the observed distribution instead of to an outcome.

    ``rejection_*`` suppresses, during automatic activation, a memory that agents
    keep rejecting: at least ``rejection_min_irrelevant`` irrelevant marks and no
    more than ``rejection_max_used_ratio`` uses per irrelevant mark. A ratio,
    rather than "never used", is what catches a memory used 3 times and rejected
    36. Warnings are only demoted, by ``warning_*``, because a rarely useful
    warning can still prevent a costly mistake; constraints are never touched.
    The defaults come from a chronological replay of real feedback (Dec 2026):
    about 22% of irrelevant exposures removed for under 1% of uses lost.
    """

    cue_match_threshold: float = 0.75
    negative_evidence_threshold: int = 2
    inhibition_per_net_negative: float = 0.35
    inhibition_cap: float = 0.70
    direct_override_threshold: float = 0.95
    rejection_min_irrelevant: int = 5
    rejection_max_used_ratio: float = 0.25
    warning_min_irrelevant: int = 3
    warning_irrelevant_rate_floor: float = 0.5
    warning_inhibition_cap: float = 0.6


INHIBITION_ENV = "SLOWAVE_FEEDBACK_INHIBITION"


def inhibition_enabled() -> bool:
    """Feedback inhibition is live unless explicitly switched off."""
    return (os.environ.get(INHIBITION_ENV) or "on").strip().lower() not in {
        "0",
        "off",
        "false",
        "no",
    }


class RetrievalAccessPolicy:
    """Read-only access evaluator: cue-matched evidence and repeated-rejection counts."""

    def __init__(self, db: SQLiteDB, config: RetrievalAccessPolicyConfig | None = None):
        self.db = db
        self.config = config or RetrievalAccessPolicyConfig()

    def inhibition_by_schema(
        self,
        *,
        schema_ids: list[int],
        cue_embedding: np.ndarray | None,
        scope_id: str | None,
        task_type: str | None,
        pathway: str = "direct",
        before_ts: int | None = None,
    ) -> dict[int, float]:
        """Fetch matching evidence in one query for an entire candidate pool.

        ``before_ts`` restricts evidence to rows that already existed at that
        instant, so a historical replay cannot be helped by feedback recorded
        after the activation it is replaying.
        """
        if (
            not schema_ids
            or cue_embedding is None
            or pathway not in RetrievalAccessEvidenceStore._PATHWAYS
            or not inhibition_enabled()
        ):
            return {}
        cue = np.asarray(cue_embedding, dtype=np.float32)
        if cue.ndim != 1 or not cue.size or not np.isfinite(cue).all():
            return {}
        norm = float(np.linalg.norm(cue))
        if norm < 1e-12:
            return {}
        marks = ",".join("?" for _ in schema_ids)
        sql = (
            "SELECT e.schema_id, e.useful_count, e.irrelevant_count, c.embedding, c.dim "
            "FROM schema_retrieval_evidence e JOIN retrieval_cue_prototypes c "
            "ON c.id = e.cue_prototype_id WHERE e.schema_id IN (" + marks + ") "
            "AND e.pathway = ? AND c.dim = ? AND c.scope_id IS ? AND c.task_type IS ? "
        )
        params: tuple = (*schema_ids, pathway, int(cue.size), scope_id, task_type)
        if before_ts is not None:
            sql += "AND e.updated_at <= ? AND c.first_seen_ts <= ? "
            params = (*params, int(before_ts), int(before_ts))
        rows = self.db.connect().execute(sql + "ORDER BY e.cue_prototype_id", params).fetchall()
        best: dict[int, tuple[float, float]] = {}
        for row in rows:
            try:
                prototype = unpack_f32(row["embedding"], int(row["dim"]))
                similarity = float(
                    cue.dot(prototype) / (norm * float(np.linalg.norm(prototype)) + 1e-12)
                )
            except (TypeError, ValueError):
                continue
            if not np.isfinite(similarity) or similarity < self.config.cue_match_threshold:
                continue
            sid = int(row["schema_id"])
            net = max(0, int(row["irrelevant_count"]) - int(row["useful_count"]))
            strength = min(
                self.config.inhibition_cap,
                max(0, net - self.config.negative_evidence_threshold + 1)
                * self.config.inhibition_per_net_negative,
            )
            if sid not in best or similarity > best[sid][0]:
                best[sid] = similarity, strength
        return {sid: score[1] for sid, score in best.items() if score[1] > 0}

    def rejection_strengths(self, schema_classes: dict[int, str | None]) -> dict[int, float]:
        """Inhibition for memories that agents keep marking irrelevant.

        ``schema_classes`` maps each candidate memory id to its schema class.
        Counts span every retrieval and scope, using each retrieval's latest
        effective assessment; a ``used`` whose effect was ``harmed`` is not
        counted as a use.
        """
        candidates = [sid for sid, kind in schema_classes.items() if kind != "constraint"]
        if not candidates or not inhibition_enabled():
            return {}
        marks = ",".join("?" for _ in candidates)
        rows = (
            self.db.connect()
            .execute(
                "SELECT f.target_id, "
                "SUM(f.assessment = 'irrelevant') AS irrelevant, "
                "SUM(f.assessment = 'used' AND COALESCE(f.effect, '') != 'harmed') AS used "
                "FROM feedback_events f WHERE f.target_kind = 'memory' "
                "AND f.target_id IN (" + marks + ") AND " + effective_feedback_sql() + " "
                "GROUP BY f.target_id",
                tuple(f"sch_{sid}" for sid in candidates),
            )
            .fetchall()
        )
        strengths: dict[int, float] = {}
        for row in rows:
            sid = int(str(row["target_id"]).removeprefix("sch_"))
            irrelevant, used = int(row["irrelevant"]), int(row["used"])
            if schema_classes[sid] == "warning":
                strength = self._warning_strength(irrelevant=irrelevant, used=used)
            elif (
                irrelevant >= self.config.rejection_min_irrelevant
                and used <= irrelevant * self.config.rejection_max_used_ratio
            ):
                strength = 1.0
            else:
                strength = 0.0
            if strength > 0:
                strengths[sid] = strength
        return strengths

    def _warning_strength(self, *, irrelevant: int, used: int) -> float:
        """Graded demotion from the Beta(1, 1)-smoothed irrelevant rate."""
        if irrelevant < self.config.warning_min_irrelevant:
            return 0.0
        rate = (irrelevant + 1) / (irrelevant + used + 2)
        floor = self.config.warning_irrelevant_rate_floor
        excess = max(0.0, (rate - floor) / (1.0 - floor))
        return self.config.warning_inhibition_cap * excess

    def evaluate(
        self,
        *,
        schema_id: int,
        raw_semantic_relevance: float,
        pathway: str,
        cue_embedding: np.ndarray | None,
        scope_id: str | None,
        task_type: str | None,
    ) -> dict[str, object]:
        """Return a trace only; policy callers must never mutate admission from it."""
        trace: dict[str, object] = {
            "policy_mode": "shadow",
            "parameters": asdict(self.config),
            "schema_id": schema_id,
            "pathway": pathway,
            "raw_semantic_relevance": round(raw_semantic_relevance, 6),
            "cue_prototype_id": None,
            "cue_prototype_similarity": None,
            "useful_count": 0,
            "irrelevant_count": 0,
            "inhibition_strength": 0.0,
            "access_state": "eligible",
            "conscious_score": round(raw_semantic_relevance, 6),
            "hypothetical_admitted": True,
            "reason": "no_matching_access_evidence",
        }
        if pathway not in RetrievalAccessEvidenceStore._PATHWAYS or cue_embedding is None:
            trace["reason"] = "unsupported_pathway_or_missing_cue"
            return trace

        cue = np.asarray(cue_embedding, dtype=np.float32)
        cue_norm = float(np.linalg.norm(cue))
        if cue.ndim != 1 or cue.size == 0 or cue_norm < 1e-12:
            trace["reason"] = "invalid_cue_embedding"
            return trace
        rows = (
            self.db.connect()
            .execute(
                """
            SELECT e.cue_prototype_id, e.useful_count, e.irrelevant_count,
                   c.embedding, c.dim
            FROM schema_retrieval_evidence e
            JOIN retrieval_cue_prototypes c ON c.id = e.cue_prototype_id
            WHERE e.schema_id = ? AND e.pathway = ?
              AND c.dim = ? AND c.scope_id IS ? AND c.task_type IS ?
            ORDER BY e.cue_prototype_id
            """,
                (schema_id, pathway, int(cue.size), scope_id, task_type),
            )
            .fetchall()
        )
        best: tuple[float, sqlite3.Row] | None = None
        for row in rows:
            try:
                prototype = unpack_f32(row["embedding"], int(row["dim"]))
            except (TypeError, ValueError):
                continue
            similarity = float(
                cue.dot(prototype) / (cue_norm * float(np.linalg.norm(prototype)) + 1e-12)
            )
            if best is None or similarity > best[0]:
                best = (similarity, row)
        if best is None or best[0] < self.config.cue_match_threshold:
            trace["reason"] = "no_matching_access_evidence"
            return trace

        similarity, row = best
        useful = int(row["useful_count"])
        irrelevant = int(row["irrelevant_count"])
        net_negative = max(0, irrelevant - useful)
        inhibition = min(
            self.config.inhibition_cap,
            max(0, net_negative - self.config.negative_evidence_threshold + 1)
            * self.config.inhibition_per_net_negative,
        )
        override = (
            pathway == "direct" and raw_semantic_relevance >= self.config.direct_override_threshold
        )
        inhibited = inhibition > 0.0 and not override
        trace.update(
            cue_prototype_id=int(row["cue_prototype_id"]),
            cue_prototype_similarity=round(similarity, 6),
            useful_count=useful,
            irrelevant_count=irrelevant,
            inhibition_strength=round(inhibition, 6),
            access_state="inhibited" if inhibition > 0.0 else "eligible",
            conscious_score=round(raw_semantic_relevance - inhibition, 6),
            hypothetical_admitted=not inhibited,
            reason=(
                "inhibition_override" if override else "cue_inhibited" if inhibited else "eligible"
            ),
        )
        return trace


class RetrievalAccessEvidenceStore:
    """Write and inspect evidence without deciding retrieval admission."""

    _PATHWAYS = frozenset({"direct", "graph", "exploration"})

    def __init__(self, db: SQLiteDB):
        self.db = db

    def record_feedback(
        self,
        conn: sqlite3.Connection,
        *,
        retrieval_id: str,
        useful_ids: list[int],
        irrelevant_ids: list[int],
    ) -> dict[str, list[str]]:
        """Persist authorized access evidence from a recorded retrieval snapshot.

        Missing cue provenance, unadmitted items, and unknown pathways produce no
        derived evidence. The caller owns the surrounding feedback transaction.
        """
        labels_by_schema: dict[int, str] = {}
        for schema_id in useful_ids:
            labels_by_schema[schema_id] = "useful"
        for schema_id in irrelevant_ids:
            labels_by_schema[schema_id] = "irrelevant"
        applied: dict[str, list[str]] = {"useful": [], "irrelevant": [], "skipped": []}
        if not labels_by_schema:
            return applied

        snapshot = conn.execute(
            """
            SELECT cue_embedding, cue_dim, scope_id, scope_kind, task_type
            FROM context_recall_events WHERE context_id = ?
            """,
            (retrieval_id,),
        ).fetchone()
        if snapshot is None or snapshot["cue_embedding"] is None or snapshot["cue_dim"] is None:
            applied["skipped"] = [f"sch_{schema_id}" for schema_id in labels_by_schema]
            return applied

        cue_id = self._cue_prototype_id(conn, snapshot)
        rows = conn.execute(
            """
            SELECT memory_id, pathway FROM context_recall_items
            WHERE context_id = ? AND admitted = 1 AND memory_type IN ('schema', 'related')
            """,
            (retrieval_id,),
        ).fetchall()
        pathways = {
            int(row["memory_id"][4:]): str(row["pathway"])
            for row in rows
            if isinstance(row["memory_id"], str)
            and row["memory_id"].startswith("sch_")
            and row["memory_id"][4:].isdigit()
            and row["pathway"] in self._PATHWAYS
        }
        now = int(time.time())
        for schema_id, label in labels_by_schema.items():
            pathway = pathways.get(schema_id)
            if pathway is None:
                applied["skipped"].append(f"sch_{schema_id}")
                continue
            if label == "useful":
                conn.execute(
                    """
                    INSERT INTO schema_retrieval_evidence
                      (schema_id, cue_prototype_id, pathway, useful_count, last_useful_ts, updated_at)
                    VALUES (?, ?, ?, 1, ?, ?)
                    ON CONFLICT(schema_id, cue_prototype_id, pathway) DO UPDATE SET
                      useful_count = useful_count + 1,
                      last_useful_ts = excluded.last_useful_ts,
                      updated_at = excluded.updated_at
                    """,
                    (schema_id, cue_id, pathway, now, now),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO schema_retrieval_evidence
                      (schema_id, cue_prototype_id, pathway, irrelevant_count, last_irrelevant_ts, updated_at)
                    VALUES (?, ?, ?, 1, ?, ?)
                    ON CONFLICT(schema_id, cue_prototype_id, pathway) DO UPDATE SET
                      irrelevant_count = irrelevant_count + 1,
                      last_irrelevant_ts = excluded.last_irrelevant_ts,
                      updated_at = excluded.updated_at
                    """,
                    (schema_id, cue_id, pathway, now, now),
                )
            applied[label].append(f"sch_{schema_id}")
        return applied

    def reconcile_feedback(
        self, conn: sqlite3.Connection, *, retrieval_id: str, memory_ids: list[int]
    ) -> None:
        """Rebuild touched cue/pathway aggregates from durable evidence.

        Canonical corrections replace observations; legacy CLI rows retain their
        original per-event interpretation. Recomputing also heals a retry after
        ledger persistence but before the derived write.
        """
        snapshot = conn.execute(
            "SELECT * FROM context_recall_events WHERE context_id = ?", (retrieval_id,)
        ).fetchone()
        if snapshot is None or snapshot["cue_embedding"] is None or snapshot["cue_dim"] is None:
            return
        binding = (
            snapshot["cue_embedding"],
            snapshot["cue_dim"],
            snapshot["scope_id"],
            snapshot["task_type"],
        )
        cue = conn.execute(
            "SELECT id FROM retrieval_cue_prototypes WHERE embedding = ? AND dim = ? "
            "AND scope_id IS ? AND task_type IS ? ORDER BY id LIMIT 1",
            binding,
        ).fetchone()
        if cue is None:
            has_negative = conn.execute(
                "SELECT 1 FROM feedback_events WHERE retrieval_id = ? "
                "AND target_kind = 'memory' AND status = 'accepted' "
                "AND mutation_mode = 'active' AND assessment = 'irrelevant' LIMIT 1",
                (retrieval_id,),
            ).fetchone()
            if has_negative is None:
                return  # Neutral/use feedback does not create new access evidence.
        cue_id = int(cue["id"]) if cue else self._cue_prototype_id(conn, snapshot)
        for schema_id in set(memory_ids):
            target = f"sch_{schema_id}"
            exposure = conn.execute(
                "SELECT pathway FROM context_recall_items WHERE context_id = ? "
                "AND memory_id = ? AND admitted = 1 AND memory_type IN ('schema', 'related')",
                (retrieval_id, target),
            ).fetchone()
            if exposure is None or exposure["pathway"] not in self._PATHWAYS:
                continue
            pathway = str(exposure["pathway"])
            # Match the exact cue binding used by the original evidence writer.
            contexts = conn.execute(
                "SELECT DISTINCT r.context_id FROM context_recall_events r "
                "JOIN context_recall_items i ON i.context_id = r.context_id "
                "WHERE r.cue_embedding = ? AND r.cue_dim = ? AND r.scope_id IS ? "
                "AND r.task_type IS ? AND i.memory_id = ? AND i.pathway = ? "
                "AND i.admitted = 1 AND i.memory_type IN ('schema', 'related')",
                (*binding, target, pathway),
            ).fetchall()
            useful, irrelevant = 0, 0
            for context in contexts:
                context_id = str(context["context_id"])
                irrelevant += int(
                    conn.execute(
                        "SELECT COUNT(*) FROM feedback_events f WHERE f.retrieval_id = ? "
                        "AND f.target_kind = 'memory' AND f.target_id = ? "
                        "AND f.assessment = 'irrelevant' AND " + effective_feedback_sql(),
                        (context_id, target),
                    ).fetchone()[0]
                )
                useful += int(
                    conn.execute(
                        "SELECT COUNT(*) FROM feedback_events f WHERE f.retrieval_id = ? "
                        "AND f.target_kind = 'memory' AND f.target_id = ? "
                        "AND f.assessment = 'used' AND " + effective_feedback_sql(),
                        (context_id, target),
                    ).fetchone()[0]
                )
                legacy = conn.execute(
                    "SELECT feedback, used_memory_ids_json, irrelevant_memory_ids_json "
                    "FROM context_feedback_events WHERE context_id = ?",
                    (context_id,),
                ).fetchall()
                for row in legacy:
                    if row["feedback"] == "useful" and target in json.loads(
                        row["used_memory_ids_json"] or "[]"
                    ):
                        useful += 1
                    if row["feedback"] == "irrelevant" and target in json.loads(
                        row["irrelevant_memory_ids_json"] or "[]"
                    ):
                        irrelevant += 1
            now = int(time.time())
            conn.execute(
                "INSERT INTO schema_retrieval_evidence "
                "(schema_id, cue_prototype_id, pathway, useful_count, irrelevant_count, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(schema_id, cue_prototype_id, pathway) "
                "DO UPDATE SET useful_count = excluded.useful_count, irrelevant_count = excluded.irrelevant_count, "
                "updated_at = excluded.updated_at",
                (schema_id, cue_id, pathway, useful, irrelevant, now),
            )

    def inspect_schema(self, schema_id: int) -> list[dict[str, object]]:
        """Return read-only access evidence for one semantic schema."""
        rows = (
            self.db.connect()
            .execute(
                """
            SELECT e.cue_prototype_id, e.pathway, e.useful_count, e.irrelevant_count,
                   e.last_useful_ts, e.last_irrelevant_ts, e.inhibition_strength,
                   e.access_state, e.updated_at, c.scope_id, c.task_type
            FROM schema_retrieval_evidence e
            JOIN retrieval_cue_prototypes c ON c.id = e.cue_prototype_id
            WHERE e.schema_id = ?
            ORDER BY e.updated_at DESC, e.cue_prototype_id, e.pathway
            """,
                (schema_id,),
            )
            .fetchall()
        )
        return [dict(row) for row in rows]

    def shadow_policy(self) -> RetrievalAccessPolicy:
        """Build the read-only Phase-2 policy over this evidence store's database."""
        return RetrievalAccessPolicy(self.db)

    @staticmethod
    def _cue_prototype_id(conn: sqlite3.Connection, snapshot: sqlite3.Row) -> int:
        row = conn.execute(
            """
            SELECT id FROM retrieval_cue_prototypes
            WHERE embedding = ? AND dim = ? AND scope_id IS ? AND task_type IS ?
            ORDER BY id LIMIT 1
            """,
            (
                snapshot["cue_embedding"],
                snapshot["cue_dim"],
                snapshot["scope_id"],
                snapshot["task_type"],
            ),
        ).fetchone()
        now = int(time.time())
        if row is not None:
            cue_id = int(row["id"])
            conn.execute(
                "UPDATE retrieval_cue_prototypes "
                "SET support_count = support_count + 1, last_seen_ts = ? WHERE id = ?",
                (now, cue_id),
            )
            return cue_id
        cur = conn.execute(
            """
            INSERT INTO retrieval_cue_prototypes
              (embedding, dim, scope_id, scope_kind, task_type, first_seen_ts, last_seen_ts)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                snapshot["cue_embedding"],
                snapshot["cue_dim"],
                snapshot["scope_id"],
                snapshot["scope_kind"],
                snapshot["task_type"],
                now,
                now,
            ),
        )
        if cur.lastrowid is None:
            raise RuntimeError("cue prototype insert did not return an ID")
        return int(cur.lastrowid)


def canonical_cue_text(
    *,
    query: str | None,
    goal: str | None,
    task_type: str | None,
    situation: dict[str, object] | None,
    requirements: list[str] | None,
    topics: list[str] | None,
    entities: list[str] | None,
) -> str:
    """Compose the semantic retrieval cue; scope remains metadata."""
    return " ".join(
        part
        for part in (
            query or "",
            goal or "",
            task_type or "",
            " ".join(f"{key} {value}" for key, value in sorted((situation or {}).items())),
            " ".join(requirements or []),
            " ".join(topics or []),
            " ".join(entities or []),
        )
        if part
    )


def packed_cue_embedding(encoder, cue_text: str, *, vector=None) -> tuple[bytes, int] | None:
    """Pack a canonical cue embedding for snapshot persistence.

    Callers that already evaluated the same canonical cue can pass ``vector``.
    This keeps telemetry observational: it records the exact vector used by
    the retrieval-side shadow policy without paying for a second inference.
    """
    if vector is None:
        if encoder is None or not cue_text:
            return None
        vector = encoder.encode(cue_text)
    vector = np.asarray(vector, dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0:
        return None
    return pack_f32(vector), int(vector.size)
