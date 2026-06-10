"""v1.5 ANTI-OVERFIT-2: shared quorum / shape-diversity helpers.

The AND-shaped external-dogfood recency quorum (formerly inline in
``scripts/self_evolve_loop.py:196-313``) lives here so the
``self_mod_attempt`` prototype + every other external-task CLI can
consult the SAME invariant without duplicating the SQL.

Adds a sibling ``check_self_mod_shape_diversity`` that detects the
"every recent self-mod cycle has the same shape" monoculture the
v1.5 5-reviewer adversarial pass flagged (one-shot / code-patch /
self_mod bucket Thompson-sampling toward a CLI-flag template).

Importing this module is intentionally side-effect free; the
existing constants (`_MAX_HOURS_*`, `_KNOWN_EXTERNAL_TASK_CLASSES`,
`_class_has_live_catalog`, `_max_hours_for_class`) continue to live
in ``scripts.self_evolve_loop`` so back-compat callers (and the
test suite that imports them by name) keep working byte-identically.
"""

from __future__ import annotations

import logging
import math

import sqlalchemy as sa
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


# v1.5 ANTI-OVERFIT-2: median pairwise cosine above this floor means
# the last K self-mod rows are effectively the same shape (the bucket
# has collapsed to a monoculture). 0.92 picked off the reviewer's
# observed cluster (5 CLI-flag rows clustered at ~0.96 cosine; the
# next non-flag row sat at ~0.81). Above 0.92, cross-shard reach-out
# is the right escape; below it, normal Thompson exploration keeps
# the bucket honest.
DIVERSITY_THRESHOLD = 0.92

# v1.5 ANTI-OVERFIT-2: how many recent self_mod rows we look at when
# scoring monoculture. K=3 because the prototype guard needs to fire
# BEFORE a 5-cycle monoculture entrenches; K=5 was the reviewer's
# detection floor, K=3 is the prevention floor.
DEFAULT_LAST_K = 3


def check_external_dogfood_recency(
    engine: Engine,
    *,
    exempt_classes: frozenset[str] = frozenset(),
) -> tuple[bool, str]:
    """v0.9 M3.3 + M5.1 + M6.2 quorum check, extracted intact.

    AND-shaped recency: every class in the active quorum set must
    have either an `org_graphs` row OR a `runs` heartbeat within its
    per-class budget. See the in-line documentation in
    ``scripts.self_evolve_loop._check_external_dogfood_recency``
    (preserved as a thin delegating alias for back-compat) for the
    full rationale of the AND-shape, the bootstrap concession, the
    heartbeat path, and the per-class exemption semantics.
    """
    from datetime import datetime, timezone

    # Late import so `liquid_org.feedback.quorum` stays loadable
    # without `scripts/` on the path (scripts/ is not in the package
    # import graph by default).
    from scripts.self_evolve_loop import (
        _active_external_task_classes,
        _max_hours_for_class,
    )

    from liquid_org.feedback.runs import latest_attempt_per_class
    from liquid_org.orgs.schema import org_graphs

    now = datetime.now(timezone.utc)
    per_class_status: list[tuple[str, str]] = []
    stale_or_missing: list[str] = []
    active_classes = _active_external_task_classes() - exempt_classes

    heartbeats = latest_attempt_per_class(
        engine, classes=tuple(sorted(active_classes))
    )

    with engine.connect() as conn:
        for cls in sorted(active_classes):
            latest = conn.execute(
                sa.select(sa.func.max(org_graphs.c.created_at))
                .where(
                    sa.func.json_extract(
                        org_graphs.c.raw_outcome, "$.task_class"
                    ) == cls
                )
            ).scalar()
            if latest is None:
                hb_only = heartbeats.get(cls)
                if hb_only is None:
                    per_class_status.append((cls, "no rows yet"))
                    stale_or_missing.append(f"{cls} (no rows yet)")
                    continue
                latest = hb_only
            if isinstance(latest, str):
                latest = datetime.fromisoformat(latest)
            if latest.tzinfo is None:
                latest = latest.replace(tzinfo=timezone.utc)
            hb = heartbeats.get(cls)
            if hb is not None and hb > latest:
                latest = hb
            age_hours = (now - latest).total_seconds() / 3600.0
            cls_budget = _max_hours_for_class(cls)
            heartbeat_note = ""
            if hb is not None and hb == latest:
                heartbeat_note = " [heartbeat]"
            per_class_status.append(
                (
                    cls,
                    f"{age_hours:.1f}h ago{heartbeat_note} "
                    f"(budget {cls_budget:.0f}h)",
                )
            )
            if age_hours > cls_budget:
                stale_or_missing.append(
                    f"{cls} ({age_hours:.1f}h > {cls_budget:.0f}h budget)"
                )

    status_str = ", ".join(f"{c}={s}" for c, s in per_class_status)

    if all(s == "no rows yet" for _, s in per_class_status):
        return True, (
            f"no external history yet ({sorted(active_classes)!r}, "
            f"warn-only)"
        )

    if stale_or_missing:
        return False, (
            f"AND-shaped quorum failed: every external task_class must "
            f"have a row within its per-class recency budget (M5.1). "
            f"stale or missing: [{', '.join(stale_or_missing)}]. "
            f"current per-class status: [{status_str}]. "
            f"the anti-overfit invariant requires diverse external "
            f"dogfood to stay current; run "
            f"`scripts/tools/dogfood_calibrated.py` (code_refactor) and/or "
            f"`scripts/real_repo_dogfood.py` (real_repo_bug_fix) before "
            f"more self-evolution. (override: --allow-stale-external)"
        )

    return True, f"external dogfood recency ok (per-class: [{status_str}])"


def _tokenize(text: str) -> list[str]:
    """Tiny tokenizer for the bag-of-words "embedding" the
    orchestrator persists.

    The `embedding` field is a one-sentence canonical restatement of
    the task (per ``EXTRACTION_PROMPT``), not a numeric vector. We
    score similarity by lowercased token-set cosine — same proxy the
    matcher BM25 narrowing uses, just without the FTS5 dependency.
    """
    return [t for t in text.lower().split() if t]


def _bow_cosine(a: str, b: str) -> float:
    """Cosine similarity between two short strings using a token
    bag-of-words. Pure stdlib (no numpy dep)."""
    ta = _tokenize(a)
    tb = _tokenize(b)
    if not ta or not tb:
        return 0.0
    from collections import Counter

    ca, cb = Counter(ta), Counter(tb)
    keys = set(ca) | set(cb)
    dot = sum(ca.get(k, 0) * cb.get(k, 0) for k in keys)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _median(values: list[float]) -> float:
    """Median of a non-empty list of floats. Stdlib statistics.median
    is fine but pinning the contract here keeps the function pure-
    Python and avoids the import for tiny K (<=5)."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n % 2 == 1:
        return sorted_vals[n // 2]
    return 0.5 * (sorted_vals[n // 2 - 1] + sorted_vals[n // 2])


def check_self_mod_shape_diversity(
    engine: Engine,
    *,
    last_k: int = DEFAULT_LAST_K,
    threshold: float = DIVERSITY_THRESHOLD,
) -> tuple[bool, str]:
    """v1.5 ANTI-OVERFIT-2: refuse new self-mod cycles when the last
    K self-mod rows are shape-monoculture.

    Reads `org_graphs` rows whose `raw_outcome.task_class == "self_mod"`
    in created_at-descending order, takes the most recent K, computes
    pairwise embedding-cosine across them, and returns

      (False, "<reason>")  when median pairwise cosine > `threshold`
                           (monoculture detected — cycle should NOT run
                            without --bootstrap)
      (True,  "<reason>")  otherwise (diverse enough OR not enough
                           history to judge — bootstrap-friendly default)

    Honors the goodhart-2 invariant: only rows whose recorder-side
    `gated_by` stamp is NOT "ungated" are counted. Ungated rows are
    test debris and including them would let an operator dodge the
    diversity floor by emitting ungated rows under varied shapes.
    """
    from liquid_org.orgs.schema import org_graphs

    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(org_graphs)
            .where(org_graphs.c.superseded_by.is_(None))
            .order_by(org_graphs.c.created_at.desc())
        ).all()

    # Filter to gated self_mod rows. We mirror the orchestrator's
    # GOODHART-2 stamp semantics: only rows AFFIRMATIVELY flagged
    # `gated_by="ungated"` are dropped; legacy unstamped rows are
    # kept (back-compat with pre-stamp DBs).
    self_mod_rows: list = []
    for r in rows:
        raw = r.raw_outcome or {}
        if raw.get("task_class") != "self_mod":
            continue
        if raw.get("gated_by") == "ungated":
            continue
        self_mod_rows.append(r)
        if len(self_mod_rows) >= last_k:
            break

    if len(self_mod_rows) < 2:
        # Not enough history to judge — let the cycle proceed
        # (bootstrap-friendly default).
        return True, (
            f"self_mod shape diversity check: only "
            f"{len(self_mod_rows)} gated row(s) — too few to judge "
            f"(need ≥2). proceeding."
        )

    # Pairwise embedding-cosine. The `embedding` field on
    # task_signature_v2 is a one-sentence canonical restatement
    # (per EXTRACTION_PROMPT), so token-BoW cosine is the right
    # proxy here (and is what the FTS5/BM25 cascade uses too).
    embeddings = [
        (r.task_signature_v2 or {}).get("embedding", "") or ""
        for r in self_mod_rows
    ]
    pairwise: list[float] = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            pairwise.append(_bow_cosine(embeddings[i], embeddings[j]))

    if not pairwise:
        return True, (
            "self_mod shape diversity check: no pairwise scores "
            "computable (empty embeddings). proceeding."
        )

    med = _median(pairwise)
    if med > threshold:
        return False, (
            f"self_mod shape monoculture: last {len(self_mod_rows)} "
            f"gated self-mod row(s) have median pairwise cosine "
            f"{med:.3f} > threshold {threshold:.2f}. operator: last "
            f"{len(self_mod_rows)} self-mod cycles share shape — "
            f"pass --bootstrap to override, or wait for diverse "
            f"cycles from self_evolve_loop / external dogfood."
        )

    return True, (
        f"self_mod shape diversity ok: last {len(self_mod_rows)} "
        f"gated row(s) median pairwise cosine {med:.3f} "
        f"≤ threshold {threshold:.2f} (diverse)."
    )


__all__ = [
    "DIVERSITY_THRESHOLD",
    "DEFAULT_LAST_K",
    "check_external_dogfood_recency",
    "check_self_mod_shape_diversity",
]
