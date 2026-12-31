"""Procedure contracts and legacy family compatibility."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable

from slowave.symbolic.procedure_search import load_procedure_search_documents

_NAME = re.compile(r"^[a-z][a-z0-9_.:-]{0,63}$")
_SCALAR = (str, int, float, bool)
_FAILED_PROCEDURE_WARNING = (
    "This procedure previously failed; treat it as cautionary evidence, not recommended guidance."
)
_HELPED_BONUS = 0.03
_HELPED_BONUS_CAP = 0.09
_HARMED_PENALTY = 0.06
_HARMED_PENALTY_CAP = 0.18
_VERIFIED_SUCCESS_BONUS = 0.015
_PARTIALLY_VERIFIED_SUCCESS_BONUS = 0.0075
_FAILED_SOURCE_PENALTY = 0.03

# Graded relevance gate (retrieve_relevant_procedures). Calibrated on the live
# corpus: any floor from -3.5 to +2 kept empty-result queries empty, so -2.5 sits
# mid-plateau; the margin only guards against a flood of near-equal matches.
PROCEDURE_RESULT_LIMIT = 3
_GATE_CANDIDATES = 15
_GATE_PROBABILITY_FLOOR = 0.0
_GATE_LOGIT_MARGIN = 6.0
_GATE_UTILITY_WEIGHT = 5.0  # utility is <= ~0.1, so it moves a logit by <= ~0.5
_GATE_TASK_HEAD_CHARS = 200

log = logging.getLogger(__name__)


class ProcedureScorerUnavailable(RuntimeError):
    """The relevance scorer cannot run (model assets missing or failing).

    Raised instead of a bare backend error so callers can fall back narrowly and
    a genuine bug in the retrieval code is not mistaken for a missing model.
    """


def _clean_name(value: Any, field: str) -> str:
    text = str(value or "").strip().lower()
    if not _NAME.fullmatch(text):
        raise ValueError(f"{field} must be a lowercase identifier")
    return text


def normalize_facets(value: dict[str, Any] | None, field: str) -> dict[str, Any]:
    """Validate an opaque JSON object without assigning domain semantics."""

    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")

    def visit(item: Any, path: str, depth: int) -> Any:
        if depth > 8:
            raise ValueError(f"{field} is nested too deeply")
        if isinstance(item, dict):
            result: dict[str, Any] = {}
            for key, child in item.items():
                clean_key = _clean_name(key, f"{field} key")
                result[clean_key] = visit(
                    child, f"{path}.{clean_key}" if path else clean_key, depth + 1
                )
            return result
        if isinstance(item, list):
            if any(not isinstance(child, _SCALAR) or child is None for child in item):
                raise ValueError(f"{field}.{path} arrays may contain scalar values only")
            return list(dict.fromkeys(item))
        if isinstance(item, _SCALAR) and item is not None:
            return item
        raise ValueError(f"{field}.{path} must be a scalar, scalar array, or object")

    normalized = visit(value, "", 0)
    if len(json.dumps(normalized, ensure_ascii=False)) > 16_384:
        raise ValueError(f"{field} exceeds 16 KiB")
    return normalized


def flatten_facets(value: dict[str, Any] | None) -> dict[str, frozenset[str]]:
    """Flatten nested JSON into canonical exact-match path/value facets."""

    normalized = normalize_facets(value, "facets")
    out: dict[str, frozenset[str]] = {}

    def visit(item: Any, path: str) -> None:
        if isinstance(item, dict):
            for key, child in item.items():
                visit(child, f"{path}.{key}" if path else key)
        elif isinstance(item, list):
            out[path] = frozenset(_facet_value(child) for child in item)
        else:
            out[path] = frozenset({_facet_value(item)})

    visit(normalized, "")
    return out


def _facet_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".12g")
    return str(value).strip().lower()


@dataclass(frozen=True)
class ProcedureStep:
    summary: str
    operation: str
    target: str

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ProcedureStep":
        if not isinstance(value, dict):
            raise ValueError("procedure.steps entries must be objects")
        summary = str(value.get("summary") or "").strip()
        if not summary:
            raise ValueError("procedure step summary must not be empty")
        return cls(
            summary=summary,
            operation=_clean_name(value.get("operation"), "procedure step operation"),
            target=_clean_name(value.get("target"), "procedure step target"),
        )

    def as_dict(self) -> dict[str, str]:
        return {
            "summary": self.summary,
            "operation": self.operation,
            "target": self.target,
        }

    @property
    def key(self) -> tuple[str, str]:
        return self.operation, self.target


@dataclass(frozen=True)
class ProcedureAttempt:
    session_id: str
    scope_id: str | None
    initial_goal: str
    final_goal: str
    outcome: str
    outcome_summary: str
    summary: str
    preconditions: dict[str, Any]
    retrieval_context: dict[str, Any]
    steps: tuple[ProcedureStep, ...]


@dataclass(frozen=True)
class ProcedureFamily:
    family_id: str
    scope_id: str | None
    member_ids: tuple[str, ...]
    summary: str
    steps: tuple[ProcedureStep, ...]
    preconditions: dict[str, frozenset[str]]
    successes: int
    partials: int
    failures: int
    min_pairwise_alignment: float
    context_facets: dict[str, dict[str, int]]
    warnings: tuple[str, ...]
    source_goals: tuple[str, ...]

    @property
    def status(self) -> str:
        if self.successes >= 2:
            return "supported"
        if self.successes == 0:
            return "warning"
        return "insufficient_success_evidence"

    def as_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "scope_id": self.scope_id,
            "member_ids": list(self.member_ids),
            "summary": self.summary,
            "steps": [step.as_dict() for step in self.steps],
            "preconditions": {key: sorted(values) for key, values in self.preconditions.items()},
            "successes": self.successes,
            "partials": self.partials,
            "failures": self.failures,
            "min_pairwise_alignment": round(self.min_pairwise_alignment, 4),
            "context_facets": self.context_facets,
            "warnings": list(self.warnings),
            "source_goals": list(self.source_goals),
            "status": self.status,
        }


def validate_procedure(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("procedure must be a JSON object")
    summary = str(value.get("summary") or "").strip()
    if not summary:
        raise ValueError("procedure.summary must not be empty")
    raw_steps = value.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("procedure.steps must be a non-empty list")
    for step in raw_steps:
        if not isinstance(step, dict):
            raise ValueError("procedure.steps entries must be objects")
        if not str(step.get("summary") or "").strip():
            raise ValueError("procedure step summary must not be empty")

    rejected = {"preconditions", "retrieval_context"} & value.keys()
    if rejected or any("operation" in step or "target" in step for step in raw_steps):
        raise ValueError(
            "controlled preconditions, retrieval_context, operation, and target "
            "are not part of the procedure contract"
        )
    if value.get("version", 2) != 2:
        raise ValueError("procedure.version must be 2")

    raw_caveats = value.get("caveats", [])
    if not isinstance(raw_caveats, list):
        raise ValueError("procedure.caveats must be a list")
    caveats: list[str] = []
    for caveat in raw_caveats:
        text = str(caveat or "").strip()
        if not text:
            raise ValueError("procedure.caveats entries must not be empty")
        caveats.append(text)
    deduplication_key = value.get("deduplication_key")
    if deduplication_key is not None:
        deduplication_key = _clean_name(deduplication_key, "procedure deduplication_key")
    return {
        "version": 2,
        "summary": summary,
        "context": normalize_facets(value.get("context"), "procedure.context"),
        "steps": [{"summary": str(step["summary"]).strip()} for step in raw_steps],
        "caveats": caveats,
        # An explicit producer assertion—not a semantic inference—that these
        # alternatives implement the same method.
        "deduplication_key": deduplication_key,
    }


def validate_procedure_uses(value: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """Validate observed influence without inferring procedure identity."""

    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("procedure_uses must be a list")
    allowed_use = {"used", "not_used"}
    allowed_effect = {"helped", "no_effect", "harmed", "unknown"}
    normalized: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("procedure_uses entries must be objects")
        procedure_id = str(item.get("procedure_id") or "").strip()
        if not procedure_id:
            raise ValueError("procedure_uses procedure_id must not be empty")
        if procedure_id in seen:
            raise ValueError("procedure_uses procedure_id must be unique")
        seen.add(procedure_id)
        use = str(item.get("use") or "").strip()
        effect = str(item.get("effect") or "").strip()
        contribution = str(item.get("contribution") or "").strip()
        if use not in allowed_use:
            raise ValueError("procedure_uses use must be used or not_used")
        if effect not in allowed_effect:
            raise ValueError("procedure_uses effect must be helped, no_effect, harmed, or unknown")
        if use == "not_used":
            if effect != "unknown" or contribution:
                raise ValueError(
                    "not_used procedure_uses require effect=unknown and no contribution"
                )
        elif not contribution:
            raise ValueError("used procedure_uses require a contribution")
        normalized_item = {
            "procedure_id": procedure_id,
            "use": use,
            "effect": effect,
        }
        if contribution:
            normalized_item["contribution"] = contribution
        normalized.append(normalized_item)
    return normalized


def load_procedures(conn: Any, *, scope: str | None = None) -> list[dict[str, Any]]:
    """Load standalone procedures and aggregate their observed influence."""

    documents = load_procedure_search_documents(conn, scope=scope)
    params: list[Any] = []
    where = "WHERE e.type='task_complete'"
    if scope:
        where += " AND s.scope_id = ?"
        params.append(scope)
    rows = conn.execute(
        "SELECT s.id, s.scope_id, COALESCE(s.final_goal, s.initial_goal, s.goal, '') AS goal, "
        "COALESCE(s.outcome, 'unknown') AS outcome, COALESCE(s.outcome_summary, '') AS outcome_summary, "
        "s.verification_json, s.started_ts, e.ts AS completed_ts, e.metadata_json "
        "FROM sessions s JOIN raw_events e ON e.session_id=s.id "
        f"{where} ORDER BY s.started_ts, e.id",
        params,
    ).fetchall()
    procedures: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    influence_rows: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in rows:
        metadata = json.loads(row["metadata_json"] or "{}")
        for use in metadata.get("procedure_uses") or []:
            influence_rows.append((use, dict(row)))
        raw = metadata.get("procedure")
        if not isinstance(raw, dict) or raw.get("version") != 2:
            continue
        procedure = validate_procedure(raw)
        if procedure is None:
            continue
        item = {
            "id": f"proc_{row['id']}",
            "scope_id": row["scope_id"],
            "goal": str(row["goal"]),
            "summary": procedure["summary"],
            "context": procedure["context"],
            "steps": procedure["steps"],
            "caveats": [
                *procedure["caveats"],
                *([_FAILED_PROCEDURE_WARNING] if row["outcome"] == "failure" else []),
            ],
            "deduplication_key": procedure["deduplication_key"],
            "outcome": str(row["outcome"]),
            "outcome_summary": str(row["outcome_summary"]),
            "verification_status": _verification_status(row["verification_json"]),
            "created_at": row["completed_ts"] or row["started_ts"],
            "evidence": {
                "retrieved": 0,
                "used": 0,
                "not_used": 0,
                "irrelevant": 0,
                "unassessable": 0,
                "helped": 0,
                "no_effect": 0,
                "harmed": 0,
                "unknown": 0,
            },
            "contributions": [],
        }
        document = documents.get(item["id"])
        if document is not None:
            item["applicability_text"] = document.applicability_text
            item["strategy_text"] = document.strategy_text
        else:
            # A failed optional migration must preserve the old retrieval
            # behaviour instead of hiding otherwise valid procedures.
            item["applicability_text"] = str(row["goal"])
            item["strategy_text"] = " ".join(
                (item["summary"], *(step["summary"] for step in item["steps"]))
            )
        procedures.append(item)
        by_id[item["id"]] = item
    for use, downstream in influence_rows:
        influenced = by_id.get(str(use.get("procedure_id") or ""))
        if influenced is None:
            continue
        evidence = influenced["evidence"]
        evidence["retrieved"] += 1
        if use.get("use") == "used":
            evidence["used"] += 1
            effect = str(use.get("effect") or "unknown")
            evidence[effect] += 1
            influenced["contributions"].append(
                {
                    "effect": effect,
                    "contribution": str(use.get("contribution") or ""),
                    "downstream_session_id": str(downstream["id"]),
                    "downstream_scope_id": downstream["scope_id"],
                    "downstream_goal": str(downstream["goal"]),
                    "downstream_outcome": str(downstream["outcome"]),
                    "downstream_outcome_summary": str(downstream["outcome_summary"]),
                    "created_at": downstream["completed_ts"] or downstream["started_ts"],
                }
            )
        else:
            evidence["not_used"] += 1
    feedback_where = "WHERE f.target_kind = 'procedure' AND f.status = 'accepted'"
    feedback_params: list[Any] = []
    if scope:
        feedback_where += " AND f.scope_id = ?"
        feedback_params.append(scope)
    feedback_rows = conn.execute(
        "SELECT f.retrieval_id, f.target_id, f.assessment, f.effect, f.contribution, "
        "f.created_at, f.rowid FROM feedback_events f "
        f"{feedback_where} ORDER BY f.created_at, f.rowid",
        feedback_params,
    ).fetchall()
    latest_feedback: dict[tuple[str, str], Any] = {}
    for row in feedback_rows:
        latest_feedback[(str(row["retrieval_id"]), str(row["target_id"]))] = row
    for row in latest_feedback.values():
        procedure = by_id.get(str(row["target_id"]))
        if procedure is None:
            continue
        evidence = procedure["evidence"]
        assessment = str(row["assessment"] or "")
        effect = str(row["effect"] or "unknown")
        if assessment in {"used", "not_used", "irrelevant", "unassessable"}:
            evidence[assessment] += 1
        # Every procedure row stores an effect, but only a use can have one.
        if assessment == "used":
            if effect in {"helped", "no_effect", "harmed", "unknown"}:
                evidence[effect] += 1
            procedure["contributions"].append(
                {
                    "effect": effect,
                    "contribution": str(row["contribution"] or ""),
                    "downstream_session_id": "",
                    "downstream_scope_id": "",
                    "downstream_goal": "",
                    "downstream_outcome": "",
                    "downstream_outcome_summary": "",
                    "created_at": row["created_at"],
                }
            )
    return procedures


def _gate_terms(text: str) -> set[str]:
    # Unicode word characters, no language-specific stopword list: inverse
    # document frequency already discounts function words in any language.
    return {token for token in re.findall(r"\w+", text.casefold()) if len(token) > 2}


def _procedure_document(item: dict[str, Any]) -> str:
    return f"{item.get('applicability_text') or ''} {item['goal']} {item['summary']}"


def retrieve_relevant_procedures(
    procedures: list[dict[str, Any]],
    *,
    query: str,
    goal: str | None,
    retrieval_context: dict[str, Any] | None,
    scorer: Any,
    encoder: Any,
    vector_store: Any = None,
    limit: int = PROCEDURE_RESULT_LIMIT,
    suppression_trace: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Return only procedures that are relevant to the task, at most ``limit``.

    Admission is graded, not a cap filler:

    1. Context-incompatible procedures are dropped.
    2. A cheap stage ranks the rest by dense similarity of the goal to each
       procedure's applicability text plus inverse-document-frequency coverage
       of the goal and the head of the task. Reuse evidence is deliberately
       excluded here: letting it pick candidates made the same procedures
       return for unrelated queries.
    3. The pair scorer over the shared encoder scores the top candidates
       against the goal.
    4. A procedure is admitted when its score reaches ``max(floor, best -
       margin)`` and the best score itself reaches the floor, so a pool with no
       real match returns nothing instead of its three least-bad members.
    5. Admitted procedures are ordered by relevance, with reuse evidence only a
       small tie-break, and ``limit`` bounds the result. Exact method
       duplicates collapse only under cap pressure, as before, so independently
       recorded attempts stay comparable through helped/harmed feedback.

    The cue is the goal (or the head of the task when no goal exists), never the
    whole verbatim prompt, which flooded the result in evaluation. Raises when
    the scorer cannot run so the caller can fall back.
    """

    task = (query or "").strip()
    head = task[:_GATE_TASK_HEAD_CHARS]
    goal_text = (goal or "").strip()
    cue = goal_text or head
    lexical_cue = f"{goal_text}. {head}" if goal_text else head
    candidates = [
        item for item in procedures if _contexts_compatible(item.get("context"), retrieval_context)
    ]
    if not candidates or not cue:
        return []

    if len(candidates) > _GATE_CANDIDATES:
        document_frequency: Counter[str] = Counter()
        for item in procedures:
            document_frequency.update(_gate_terms(_procedure_document(item)))
        total = len(procedures)

        def idf(term: str) -> float:
            frequency = document_frequency.get(term, 0)
            return math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))

        cue_terms = _gate_terms(lexical_cue)
        denominator = sum(idf(term) for term in cue_terms) or 1.0
        stage_one = [
            0.5
            * sum(idf(term) for term in cue_terms & _gate_terms(_procedure_document(item)))
            / denominator
            for item in candidates
        ]
        if encoder is not None:
            cue_vector = encoder.encode(cue)
            entries = [
                (item["id"], "applicability", str(item.get("applicability_text") or item["goal"]))
                for item in candidates
            ]
            if (
                vector_store is not None
                and hasattr(encoder, "embedding_spec")
                and getattr(getattr(encoder, "cfg", None), "use_onnx", True)
            ):
                vectors = vector_store.vectors("procedure", entries, encoder)
            else:
                vectors = [encoder.encode(text) for _id, _role, text in entries]
            stage_one = [
                score + 0.5 * max(0.0, float(cue_vector.dot(vector)))
                for score, vector in zip(stage_one, vectors)
            ]
        order = sorted(
            range(len(candidates)),
            key=lambda i: (-stage_one[i], _stable_procedure_key(candidates[i])),
        )[:_GATE_CANDIDATES]
        candidates = [candidates[i] for i in order]

    # A vague goal ("repair another workload") can hide an informative short
    # task, so a short task is a second cue. A long prompt is never a cue: the
    # whole verbatim text matched nearly everything in evaluation.
    cues = [cue]
    if goal_text and task and task != cue and len(task) <= _GATE_TASK_HEAD_CHARS:
        cues.append(task)
    try:
        scores = scorer.score(cues, [f"{item['goal']}. {item['summary']}" for item in candidates])
    except (OSError, RuntimeError, ValueError) as exc:
        raise ProcedureScorerUnavailable(str(exc)) from exc
    admitted = [False] * len(candidates)
    # Scores are calibrated log-odds centred on 0.5, so the gate is the
    # probability boundary itself.
    floor = _GATE_PROBABILITY_FLOOR
    for column in range(scores.shape[1]):
        best = float(scores[:, column].max())
        if best < floor:
            continue
        cutoff = max(floor, best - _GATE_LOGIT_MARGIN)
        for index in range(len(candidates)):
            admitted[index] = admitted[index] or float(scores[index, column]) >= cutoff
    logits = scores.max(axis=1)
    ranked: list[tuple[float, dict[str, Any]]] = []
    for item, logit, keep in zip(candidates, logits, admitted):
        if not keep:
            continue
        result = dict(item)
        result["score"] = round(float(logit), 4)
        result["match"] = {
            "admission": "calibrated_pool_relative",
            "logit": round(float(logit), 4),
            "context": (
                "matched"
                if _context_agreement(item.get("context"), retrieval_context)
                else "compatible"
            ),
        }
        ranked.append(
            (float(logit) + _GATE_UTILITY_WEIGHT * procedure_feedback_utility(item), result)
        )
    ranked.sort(key=lambda pair: (-pair[0], _stable_procedure_key(pair[1])))
    return _deduplicate_ranked_procedures(ranked, limit=limit, suppression_trace=suppression_trace)


def _verification_status(value: Any) -> str:
    try:
        parsed = json.loads(value or "{}") if not isinstance(value, dict) else value
    except (TypeError, ValueError):
        return "unverified"
    status = str(parsed.get("status") or "unverified")
    return status if status in {"verified", "partially_verified", "unverified"} else "unverified"


def _source_outcome_adjustment(item: dict[str, Any]) -> float:
    """Use source evidence as a small prior, never as an applicability gate."""

    outcome = str(item.get("outcome") or "unknown")
    verification = str(item.get("verification_status") or "unverified")
    if outcome == "failure":
        return -_FAILED_SOURCE_PENALTY
    if outcome == "success" and verification == "verified":
        return _VERIFIED_SUCCESS_BONUS
    if outcome == "success" and verification == "partially_verified":
        return _PARTIALLY_VERIFIED_SUCCESS_BONUS
    return 0.0


def procedure_feedback_utility(item: dict[str, Any]) -> float:
    """Bounded reuse evidence for ordering already-applicable procedures.

    The single helped/harmed formula shared by the current retriever and the
    shared-v1 policy. Relevance and context compatibility stay prerequisites:
    callers must apply this only to candidates that admission already accepted,
    so historical reward can never surface an irrelevant procedure. One harmed
    report outweighs one helped report at a relevance tie.
    """

    evidence = item.get("evidence") or {}
    utility = min(_HELPED_BONUS_CAP, evidence.get("helped", 0) * _HELPED_BONUS) - min(
        _HARMED_PENALTY_CAP, evidence.get("harmed", 0) * _HARMED_PENALTY
    )
    return utility + _source_outcome_adjustment(item)


def _deduplicate_ranked_procedures(
    ranked: list[tuple[float, dict[str, Any]]],
    *,
    limit: int,
    suppression_trace: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Keep a duplicate family from consuming a capped result.

    Explicit producer-declared groups identify alternative presentations of a
    method. Exact strategy/context duplicates are repeated attempts at the
    same method. We only collapse candidates when the pool exceeds the public
    limit, so small existing result sets and feedback comparisons retain their
    members.
    """

    if limit <= 0:
        return []
    selected: list[dict[str, Any]] = []
    seen_methods: dict[tuple[str, tuple[tuple[str, tuple[str, ...]], ...]], str] = {}
    seen_declared_groups: dict[str, str] = {}
    for _score, item in ranked:
        method_key = (
            _normalise_method_text(str(item.get("strategy_text") or item.get("summary") or "")),
            tuple(
                sorted(
                    (key, tuple(sorted(values)))
                    for key, values in flatten_facets(item.get("context")).items()
                )
            ),
        )
        declared_group = str(item.get("deduplication_key") or "")
        # A producer-declared group is safe to suppress even when the result
        # set is smaller than the public cap. Exact textual deduplication keeps
        # its older cap-pressure behaviour so existing small result sets and
        # feedback comparisons retain independently recorded attempts.
        representative = seen_declared_groups.get(declared_group) if declared_group else None
        if representative is None and len(ranked) > limit:
            representative = seen_methods.get(method_key)
        if representative is not None:
            if suppression_trace is not None:
                suppression_trace.append(
                    {"candidate_id": str(item["id"]), "redundant_with": representative}
                )
            continue
        seen_methods[method_key] = str(item["id"])
        if declared_group:
            seen_declared_groups[declared_group] = str(item["id"])
        selected.append(item)
        if len(selected) >= max(0, limit):
            break
    return selected


def _normalise_method_text(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def _stable_procedure_key(item: dict[str, Any]) -> tuple[str, str, str, str]:
    """Stable content identity for deterministic ranking ties.

    The source ID includes a random session UUID, so it is deliberately
    excluded. The final field distinguishes semantically identical fixtures.
    """
    steps = " ".join(
        str(step.get("summary") or "") for step in item.get("steps", []) if isinstance(step, dict)
    )
    return (
        _normalise_method_text(str(item.get("goal") or "")),
        _normalise_method_text(str(item.get("summary") or "")),
        _normalise_method_text(steps),
        json.dumps(item.get("context") or {}, sort_keys=True, ensure_ascii=False),
    )


def _contexts_compatible(
    procedure_context: dict[str, Any] | None, retrieval_context: dict[str, Any] | None
) -> bool:
    left = flatten_facets(procedure_context)
    right = flatten_facets(retrieval_context)
    # A runbook for one checkout instance may still be useful for search.  A
    # concrete identifier narrows an occurrence, whereas an incompatible
    # failure mode or environment changes the procedure's applicability.
    shared = {
        key for key in left.keys() & right.keys() if not key.rsplit(".", 1)[-1].endswith("_id")
    }
    return all(not left[key].isdisjoint(right[key]) for key in shared)


def _context_agreement(
    procedure_context: dict[str, Any] | None, retrieval_context: dict[str, Any] | None
) -> int:
    left = flatten_facets(procedure_context)
    right = flatten_facets(retrieval_context)
    shared = {
        key for key in left.keys() & right.keys() if not key.rsplit(".", 1)[-1].endswith("_id")
    }
    return sum(1 for key in shared if not left[key].isdisjoint(right[key]))


def step_alignment(left: Iterable[ProcedureStep], right: Iterable[ProcedureStep]) -> float:
    a, b = tuple(left), tuple(right)
    if not a or not b:
        return 0.0
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, first in enumerate(a, 1):
        for j, second in enumerate(b, 1):
            table[i][j] = (
                table[i - 1][j - 1] + 1
                if first.key == second.key
                else max(table[i - 1][j], table[i][j - 1])
            )
    return 2 * table[-1][-1] / (len(a) + len(b))


def common_steps(
    left: Iterable[ProcedureStep], right: Iterable[ProcedureStep]
) -> tuple[ProcedureStep, ...]:
    a, b = tuple(left), tuple(right)
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, first in enumerate(a, 1):
        for j, second in enumerate(b, 1):
            table[i][j] = (
                table[i - 1][j - 1] + 1
                if first.key == second.key
                else max(table[i - 1][j], table[i][j - 1])
            )
    result: list[ProcedureStep] = []
    i, j = len(a), len(b)
    while i and j:
        if a[i - 1].key == b[j - 1].key:
            result.append(a[i - 1])
            i -= 1
            j -= 1
        elif table[i - 1][j] >= table[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return tuple(reversed(result))


def _preconditions_compatible(left: ProcedureAttempt, right: ProcedureAttempt) -> bool:
    a, b = flatten_facets(left.preconditions), flatten_facets(right.preconditions)
    return all(not (a[key].isdisjoint(b[key])) for key in a.keys() & b.keys())


def attempts_compatible(
    left: ProcedureAttempt, right: ProcedureAttempt, *, min_alignment: float = 0.6
) -> bool:
    return (
        left.scope_id == right.scope_id
        and step_alignment(left.steps, right.steps) >= min_alignment
        and _preconditions_compatible(left, right)
    )


def form_families(
    attempts: list[ProcedureAttempt],
    *,
    min_support: int = 2,
    min_alignment: float = 0.6,
) -> list[ProcedureFamily]:
    """Complete-link grouping prevents one bridging execution from chaining families."""

    groups: list[list[ProcedureAttempt]] = []
    for attempt in sorted(attempts, key=lambda item: (item.scope_id or "", item.session_id)):
        eligible = [
            group
            for group in groups
            if all(
                attempts_compatible(attempt, member, min_alignment=min_alignment)
                for member in group
            )
        ]
        if not eligible:
            groups.append([attempt])
            continue
        best = max(
            eligible,
            key=lambda group: (
                sum(step_alignment(attempt.steps, member.steps) for member in group) / len(group)
            ),
        )
        best.append(attempt)
    return [
        family
        for group in groups
        if len(group) >= min_support
        for family in [_consolidate(group)]
        if len(family.steps) >= 2
    ]


def _consolidate(members: list[ProcedureAttempt]) -> ProcedureFamily:
    core = members[0].steps
    for member in members[1:]:
        core = common_steps(core, member.steps)
    pair_scores = [
        step_alignment(members[i].steps, members[j].steps)
        for i in range(len(members))
        for j in range(i + 1, len(members))
    ]
    precondition_maps = [flatten_facets(member.preconditions) for member in members]
    common_preconditions: dict[str, frozenset[str]] = {}
    if precondition_maps:
        for key in set.intersection(*(set(item) for item in precondition_maps)):
            values = set.intersection(*(set(item[key]) for item in precondition_maps))
            if values:
                common_preconditions[key] = frozenset(values)
    context_counts: dict[str, dict[str, int]] = {}
    for member in members:
        for key, context_values in flatten_facets(member.retrieval_context).items():
            bucket = context_counts.setdefault(key, {})
            for value in context_values:
                bucket[value] = bucket.get(value, 0) + 1
    successes = sum(member.outcome == "success" for member in members)
    partials = sum(member.outcome == "partial" for member in members)
    failures = sum(member.outcome == "failure" for member in members)
    warnings = tuple(
        member.outcome_summary or f"{member.outcome}: {member.final_goal}"
        for member in members
        if member.outcome != "success"
    )
    member_ids = tuple(member.session_id for member in members)
    identity = {
        "scope": members[0].scope_id,
        "steps": [step.key for step in core],
        "preconditions": {key: sorted(values) for key, values in common_preconditions.items()},
    }
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:12]
    representative = max(members, key=lambda item: (len(item.summary), item.session_id))
    return ProcedureFamily(
        family_id=f"proc_{digest}",
        scope_id=members[0].scope_id,
        member_ids=member_ids,
        summary=representative.summary,
        steps=core,
        preconditions=common_preconditions,
        successes=successes,
        partials=partials,
        failures=failures,
        min_pairwise_alignment=min(pair_scores) if pair_scores else 1.0,
        context_facets=context_counts,
        warnings=warnings,
        source_goals=tuple(dict.fromkeys(member.final_goal for member in members)),
    )


def _query_score(query: str, family: ProcedureFamily) -> float:
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    family_terms = set(
        re.findall(r"[a-z0-9]+", " ".join((family.summary, *family.source_goals)).lower())
    )
    return len(query_terms & family_terms) / len(query_terms) if query_terms else 0.0


def _preconditions_match(
    required: dict[str, frozenset[str]], current: dict[str, frozenset[str]]
) -> bool:
    return all(
        key in current and not values.isdisjoint(current[key]) for key, values in required.items()
    )


def retrieve_families(
    families: list[ProcedureFamily],
    *,
    query: str,
    retrieval_context: dict[str, Any] | None = None,
    limit: int = 3,
    min_score: float = 0.15,
    statuses: tuple[str, ...] = ("supported",),
) -> list[dict[str, Any]]:
    current = flatten_facets(retrieval_context)
    hits: list[dict[str, Any]] = []
    for family in families:
        if family.status not in statuses or not _preconditions_match(family.preconditions, current):
            continue
        semantic = _query_score(query, family)
        comparable = 0
        matched = 0
        for key, values in current.items():
            if key not in family.context_facets:
                continue
            comparable += 1
            if any(value in family.context_facets[key] for value in values):
                matched += 1
        context_score = matched / comparable if comparable else 0.0
        score = 0.75 * semantic + 0.25 * context_score
        if score < min_score:
            continue
        item = family.as_dict()
        item.update(
            {
                "score": round(score, 4),
                "query_score": round(semantic, 4),
                "context_score": round(context_score, 4),
            }
        )
        hits.append(item)
    hits.sort(key=lambda item: (item["score"], item["successes"]), reverse=True)
    return hits[: max(0, limit)]


def load_attempts(conn: Any, *, scope: str | None = None) -> tuple[list[ProcedureAttempt], int]:
    """Load canonical structured attempts and count legacy string-step sessions."""

    columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(sessions)").fetchall()}
    initial_expr = "COALESCE(initial_goal, goal)" if "initial_goal" in columns else "goal"
    final_expr = "COALESCE(final_goal, goal)" if "final_goal" in columns else "goal"
    outcome_summary_expr = "COALESCE(outcome_summary, '')" if "outcome_summary" in columns else "''"
    params: list[Any] = []
    where = "WHERE s.outcome IS NOT NULL"
    if scope:
        where += " AND s.scope_id = ?"
        params.append(scope)
    rows = conn.execute(
        f"SELECT s.id, s.scope_id, s.outcome, {initial_expr} AS initial_goal, "
        f"{final_expr} AS final_goal, {outcome_summary_expr} AS outcome_summary, "
        "e.content, e.metadata_json FROM sessions s "
        "JOIN raw_events e ON e.session_id=s.id AND e.type='task_complete' "
        f"{where} ORDER BY s.started_ts, e.id",
        params,
    ).fetchall()
    attempts: list[ProcedureAttempt] = []
    for row in rows:
        metadata = json.loads(row["metadata_json"] or "{}")
        procedure = validate_procedure(metadata.get("procedure"))
        # The family builder is a v1 compatibility experiment. Natural-language
        # Procedures must not be forced back through controlled identity fields.
        if procedure is None or procedure["version"] != 1:
            continue
        attempts.append(
            ProcedureAttempt(
                session_id=str(row["id"]),
                scope_id=row["scope_id"],
                initial_goal=str(row["initial_goal"] or ""),
                final_goal=str(row["final_goal"] or row["initial_goal"] or ""),
                outcome=str(row["outcome"] or "unknown"),
                outcome_summary=str(row["outcome_summary"] or ""),
                summary=procedure["summary"],
                preconditions=procedure["preconditions"],
                retrieval_context=procedure["retrieval_context"],
                steps=tuple(ProcedureStep.from_dict(item) for item in procedure["steps"]),
            )
        )
    legacy_row = conn.execute(
        "SELECT COUNT(DISTINCT s.id) FROM sessions s JOIN raw_events e ON e.session_id=s.id "
        "AND e.type='step' WHERE s.outcome IS NOT NULL" + (" AND s.scope_id = ?" if scope else ""),
        ([scope] if scope else []),
    ).fetchone()
    return attempts, int(legacy_row[0]) if legacy_row else 0
