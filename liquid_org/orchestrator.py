"""End-to-end composition + run.

`compose_and_run(task_description, engine, ...)` is the v0.1 product surface:
extract signature → fetch candidates from store → (if match >= threshold,
reuse that graph's exact topology+members; else pick a fresh seed shape from
the signature, assign members from pool) → compile → run → persist the new
org graph with parent_graph_id when reused.

This wires axes 1, 2, and 3 of the "liquid" design:
  axis 1: which talent fills which slot (member assignment)
  axis 2: which past org instance gets reused (matched-graph retrieval)
  axis 3: which seed shape suits this task (decision_depth -> topology)

Axis 4 (generative shape synthesis) is v0.2.

Outcome recording is separate (see `feedback/recorder.py`).
"""

from __future__ import annotations

import logging
import os
import random
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING

import sqlalchemy as sa
from sqlalchemy.engine import Engine

if TYPE_CHECKING:
    from liquid_org.eval.grader import GraderResult

from liquid_org.composition.llm import (
    LLMCaller,
    ModelFallbackCaller,
    build_default_fallback_chain,
)
from liquid_org.composition.matcher import OrgGraphCandidate, match_signature
from liquid_org.composition.signature import (
    SIGNATURE_PROMPT_VERSION,
    SignatureCache,
    TaskSignature,
    extract_signature,
)
from liquid_org.orgs.schema import org_edges, org_graphs, org_nodes
from liquid_org.orgs.seeds import (
    DEBATE,
    HUB_AND_SPOKE,
    LINEAR,
    SeedTopology,
    topology_from_dict,
    topology_to_dict,
)
from liquid_org.runtime.compiler import (
    _topological_order,
    compile_org,
    make_initial_state_for,
)
from liquid_org.store.artifacts import (
    build_parent_trace_for_reuse,
    build_trace_excerpt,
    write_compose_artifacts,
)
from liquid_org.store.fts_index import bm25_top_k, index_graph_signature
from liquid_org.talents.schema import talents
from liquid_org.talents.seeds import TalentSeed

LLMFactory = Callable[[TalentSeed], LLMCaller]

# Topology lookup for axis-2 reuse: matched graphs store their topology name
# in runtime_config.topology, so we need to resolve it back to a SeedTopology
# object the compiler can consume.
_TOPOLOGY_BY_NAME: dict[str, SeedTopology] = {
    LINEAR.name: LINEAR,
    HUB_AND_SPOKE.name: HUB_AND_SPOKE,
}


# Cache of ModelFallbackCaller instances keyed by fallback chain. v0.3.1: the
# per-instance 429 cache only pays off across calls when the SAME instance
# is reused. Without this cache, default_llm_factory would mint a fresh
# ModelFallbackCaller per (talent, trial) pair, defeating the purpose. By
# keying on the chain tuple, talents that share a fallback chain (e.g. all
# Opus-preferred talents) share an instance and its accumulated 429 knowledge.
_FACTORY_CALLER_CACHE: dict[tuple[str, ...], ModelFallbackCaller] = {}


def reset_caller_cache() -> None:
    """Clear the process-global factory caller cache. Tests call this to
    isolate caller state between cases (e.g. so a "model 429d" memory from
    one test doesn't bleed into the next)."""
    _FACTORY_CALLER_CACHE.clear()


def default_llm_factory(talent: TalentSeed) -> LLMCaller:
    """Production factory: each talent gets a fallback chain anchored at its
    preferred model, falling through to Sonnet, then Haiku.

    Rationale: Claude.ai OAuth tokens often have tier-restricted access to
    Sonnet/Opus (e.g., Max subscription with daily caps). Haiku is the
    always-available safety net. API-key users with full access still get
    their preferred model on the first attempt — the fallback is a no-op
    for them.

    v0.3.1: returns the SAME `ModelFallbackCaller` instance for a given
    fallback chain on subsequent calls. The 429 cache lives on the
    instance; without this caching layer the per-instance scope is too
    short to be useful (measured: ~10s/trial latency tax on OAuth tokens
    where Sonnet/Opus 429 reliably).
    """
    chain = build_default_fallback_chain(talent["model_preference"])
    key = tuple(chain)
    cached = _FACTORY_CALLER_CACHE.get(key)
    if cached is None:
        cached = ModelFallbackCaller(chain)
        _FACTORY_CALLER_CACHE[key] = cached
    return cached


def _load_talent_pool(engine: Engine) -> list[TalentSeed]:
    with engine.begin() as conn:
        rows = conn.execute(
            sa.select(talents)
            .where(talents.c.archived.is_(False))
            .order_by(talents.c.id)
        ).all()
    return [
        TalentSeed(
            id=r.id,
            persona_prompt=r.persona_prompt,
            tools=r.tools,
            model_preference=r.model_preference,
            tags=r.tags,
        )
        for r in rows
    ]


CANDIDATE_LIMIT = 12  # max graphs handed to the matcher per compose call
# v0.5: only graphs that passed every grader axis qualify as candidate
# parents. v1.5 GOODHART-1: promoted to a per-task_class dict so the
# self_mod path's "composite is None" carve-out (recorder no longer
# pins composite=1.0 from the vacuous AST collapse) is enforced by
# the matcher's quality filter — None composites are NOT eligible
# parents. Lookup is via `_MIN_PARENT_COMPOSITE.get(task_class,
# _MIN_PARENT_COMPOSITE["_default"])` so unknown task_classes still
# clear at the legacy 1.0 floor. The module-level
# `MIN_PARENT_COMPOSITE` constant stays at 1.0 so legacy importers
# (and the `_passed_all_axes` default kwarg) keep working
# byte-identically for non-self_mod rows.
MIN_PARENT_COMPOSITE = 1.0  # v0.5 default; v1.5 honoured by _default key.
_MIN_PARENT_COMPOSITE: dict[str, float] = {
    "self_mod": 1.0,
    "_default": 1.0,
}
BM25_TOP_K_PER_BUCKET = 3  # v0.6: max BM25 survivors per (depth, modality) bucket

# v1.5 ANTI-OVERFIT-2: minimum self_mod row count in a bucket before the
# monoculture check kicks in. Below this we can't compute meaningful
# pairwise similarity stats (and the bucket is too young to be a
# monoculture risk yet). Mirrors `quorum.DEFAULT_LAST_K` because the
# reviewer-observed cluster size was K=5 and the prevention floor is K=3.
_DIVERSITY_MIN_BUCKET_SIZE = 3
# v1.5 ANTI-OVERFIT-2: median pairwise embedding-cosine above which a
# self_mod bucket is judged collapsed. 0.92 chosen off the live cluster
# observation; centralised in `quorum.DIVERSITY_THRESHOLD` to keep the
# orchestrator-side floor and the prototype guard's floor in lockstep.
_DIVERSITY_THRESHOLD = 0.92

# v1.5 ANTI-OVERFIT-2 / R3: cap on how many rows of a bucket feed the
# pairwise-cosine monoculture test. The naive test built the full
# K*(K-1)/2 pairwise list for EVERY self_mod bucket on EVERY
# `_fetch_candidates` call (superlinear: ~8.7x slower at K=100, ~29x at
# K=200 vs a 40-row baseline) — a hot path whose size grows with
# self_mod accumulation. Monoculture is a property of RECENT cycles
# repeating (the original anti-overfit-2 finding + prototype guard used
# last_k=3), so we bound the input to the most-recent W rows of the
# bucket. This makes the check O(1) in bucket size AND more faithful to
# intent. For buckets <= W rows behavior is IDENTICAL to the old
# full-scan (the slice is a no-op), so existing anti-overfit-2 tests are
# unchanged. W ~= one self-mod "epoch" of recent cycles.
_DIVERSITY_RECENT_WINDOW = 25

# v1.5 DRIFT-2: when the active corpus drops below this many rows after
# the signature_prompt_version filter, emit a structured WARN so the
# operator knows the matcher is degraded. Mirrors the
# `feedback.normalize.MIN_PRIOR_N` value — same notion of "below this
# point, statistics are not load-bearing." Re-declared (rather than
# imported) to keep this module's import surface narrow.
_MIN_PRIOR_N_WARN = 3

# v1.5 DRIFT-2 escape hatch: operator sets this to "1" to accept rows
# whose `signature_prompt_version` does not match the running
# `SIGNATURE_PROMPT_VERSION`. Use when a fresh prompt edit has starved
# the matcher (every existing row is now legacy) — the operator opts
# into some retrieval drift in exchange for non-empty candidate sets.
_ALLOW_LEGACY_SIG_ENV = "LIQUID_ALLOW_LEGACY_SIGNATURES"

# v1.5 DRIFT-2 / R1: the sentinel the v15001 migration back-fills onto
# every pre-v1.5 row's `signature_prompt_version` column (rows that
# predate the stamp, so have unknown — but NOT proven-different —
# provenance). MUST stay in lockstep with
# `liquid_org.store.migrations.versions.v15001_signature_prompt_version`
# `_LEGACY_SENTINEL`. The cohort filter GRANDFATHERS this value (and
# NULL/missing) so a populated legacy corpus is preserved for retrieval
# by default — only rows stamped with a KNOWN-DIFFERENT non-legacy
# prompt version are excluded.
_LEGACY_SIGNATURE_SENTINEL = "legacy-pre-v1.5"

# v1.5 GOODHART-2 escape hatch: operator sets this to "1" to accept
# self_mod rows whose `raw_outcome.gated_by == "ungated"` (rows persisted
# by a debug path that bypassed the production gates). Default OFF — the
# matcher refuses these so it cannot learn to reuse ungated successes.
# Escape hatch exists for back-compat when the candidate pool is starved
# on top of drift-2 + goodhart-1 (stratified buckets already shrink the
# self_mod survivor count).
_ALLOW_UNGATED_SELF_MOD_ENV = "LIQUID_ALLOW_UNGATED_SELF_MOD"

logger = logging.getLogger(__name__)


def _legacy_signatures_allowed() -> bool:
    """v1.5 DRIFT-2: read the env override fresh on every call so tests
    can monkeypatch ``os.environ`` between cases without module
    reload."""
    return os.environ.get(_ALLOW_LEGACY_SIG_ENV, "").strip() == "1"


def _ungated_self_mod_allowed() -> bool:
    """v1.5 GOODHART-2: read the env override fresh on every call so
    tests can monkeypatch ``os.environ`` between cases without module
    reload."""
    return os.environ.get(_ALLOW_UNGATED_SELF_MOD_ENV, "").strip() == "1"


def _is_ungated_self_mod(row) -> bool:
    """v1.5 GOODHART-2: a row is "ungated self_mod" iff its raw_outcome
    explicitly stamps ``gated_by == "ungated"`` (recorder-side stamp set
    when a self_mod row was persisted with neither a judge_verdict nor
    a coverage_changed_lines signal). Legacy rows (no stamp at all) are
    NOT excluded — only rows the recorder has affirmatively flagged.
    Keeping the filter conservative avoids breaking any existing
    persisted DB.
    """
    raw = row.raw_outcome or {}
    return raw.get("gated_by") == "ungated"


def _signature_cohort_admitted(row) -> bool:
    """v1.5 DRIFT-2 / R1: decide whether a row survives the
    signature-prompt-version cohort filter by DEFAULT (no env override).

    GRANDFATHER semantics — keep a row if its `signature_prompt_version`
    is:
      (a) == the running ``SIGNATURE_PROMPT_VERSION`` (current cohort), OR
      (b) == the legacy sentinel ``"legacy-pre-v1.5"`` (a pre-v1.5 row the
          v15001 migration back-filled — unknown-but-not-proven-different
          provenance), OR
      (c) None / missing (a row that predates the stamp entirely, same
          unknown-provenance class as (b)).

    EXCLUDE only rows stamped with a KNOWN-DIFFERENT, non-legacy version
    — a genuinely different FUTURE prompt cohort whose signature axes
    come from a different ``EXTRACTION_PROMPT`` and would corrupt
    BM25/Pareto/Thompson ranking if mixed in.

    Rationale: rows predating versioning have unknown — not
    proven-different — provenance. The safe-for-retrieval default is to
    INCLUDE them (preserve the historical corpus / lineage / reuse)
    while still separating genuinely-different future cohorts. The old
    strict ``== SIGNATURE_PROMPT_VERSION`` filter silently nuked the
    ENTIRE legacy corpus the moment the v15001 migration back-filled it
    to the sentinel (which never equals the sha256 hash) — total loss of
    retrieval with no error.
    """
    version = getattr(row, "signature_prompt_version", None)
    if version is None:
        return True
    if version == SIGNATURE_PROMPT_VERSION:
        return True
    if version == _LEGACY_SIGNATURE_SENTINEL:
        return True
    return False


def _dead_end_registry_enabled() -> bool:
    """v1.5 AutoScientists-import-2: read the dead-end registry flag
    FRESH on every call (delegates to the library's reader so the env-var
    name lives in one place) so tests can monkeypatch ``os.environ``
    between cases without a module reload. Default OFF."""
    from liquid_org.feedback.dead_end_registry import (
        dead_end_registry_enabled,
    )

    return dead_end_registry_enabled()


def _drop_dead_end_rows(engine: Engine, rows: list) -> list:
    """v1.5 AutoScientists-import-2: drop candidate rows whose
    `raw_outcome.mutation_signature` is a confirmed dead-end for the
    row's OWN task_class.

    The dead-set is prefetched ONCE per distinct task_class present in
    `rows` (bounded by the handful of task_classes a live corpus carries
    — never a per-row DB hit). A row with no `mutation_signature` (the
    overwhelming majority — only mutants carry one) is always kept. Only
    called when the flag is ON; the caller guards the no-op path.
    """
    from liquid_org.feedback.dead_end_registry import load_dead_ends

    # Collect the distinct task_classes among rows that actually carry a
    # mutation_signature — no point querying for a task_class whose rows
    # are all non-mutants.
    sig_by_row: dict = {}
    task_classes: set[str | None] = set()
    for r in rows:
        raw = r.raw_outcome or {}
        sig = raw.get("mutation_signature")
        if sig is None:
            continue
        sig_by_row[id(r)] = (sig, raw.get("task_class"))
        task_classes.add(raw.get("task_class"))

    if not sig_by_row:
        return rows  # no mutant rows — nothing to filter

    dead_by_class: dict[str | None, set[str]] = {}
    for tc in task_classes:
        # `load_dead_ends` is keyed by a concrete task_class string; a row
        # whose task_class is None can never match a dead-end (dead-ends
        # are always recorded under a real task_class), so skip the query.
        if tc is None:
            dead_by_class[tc] = set()
            continue
        dead_by_class[tc] = load_dead_ends(engine, tc)

    kept = []
    for r in rows:
        entry = sig_by_row.get(id(r))
        if entry is not None:
            sig, tc = entry
            if sig in dead_by_class.get(tc, set()):
                continue  # known dead lineage — drop
        kept.append(r)
    return kept


# v0.6-C: module-level RNG used by `_fetch_candidates` for Thompson sampling.
# Tests monkeypatch this with a seeded `random.Random(...)` to get
# deterministic Thompson picks; production uses the unseeded default and
# samples fresh every retrieval call. Production sampling is intentionally
# non-deterministic — that's the exploration knob of the bandit.
_rng: random.Random = random.Random()


def _passed_all_axes(
    row,
    *,
    min_composite: float | None = None,
    task_class: str | None = None,
) -> bool:
    """v0.5 parent-quality filter.

    A graph qualifies as a candidate parent only if the dogfood actually
    succeeded on it (raw composite ≥ `min_composite`). Ungraded graphs
    (no `raw_outcome`) and partial successes are excluded.

    Why: v0.4 dogfood showed csv-quote-handling regressed -0.133 when
    retrieval injected trace excerpts from past graphs that scored 0.67
    (pytest+AST pass, ruff fail). The proposer faithfully imitated the
    lint-flagging idiom from the parent. Filtering parents to
    composite=1.0 removes that failure mode.

    v1.5 GOODHART-1: ``task_class`` is read from `row.raw_outcome` when
    not supplied explicitly, and the per-class threshold is looked up
    from `_MIN_PARENT_COMPOSITE`. A row whose composite is ``None``
    (the goodhart-1 carve-out for self_mod with empty ast_validation)
    is REFUSED — None means "no signal," and the matcher must not
    learn to reuse rows without composite evidence. Other task_classes
    keep the v0.5 numeric ≥-threshold semantics.

    The `min_composite` kwarg keeps its v0.5 contract: callers that
    pass it explicitly override the per-class lookup. None (the new
    default) means "look me up by task_class."
    """
    raw = row.raw_outcome or {}
    composite = (raw.get("axes") or {}).get("composite")
    if composite is None:
        # v1.5 GOODHART-1: None composite means no signal (the
        # recorder refused to invent one). Not eligible.
        return False
    if not isinstance(composite, (int, float)):
        return False
    if min_composite is None:
        effective_class = task_class
        if effective_class is None:
            effective_class = raw.get("task_class")
        min_composite = _MIN_PARENT_COMPOSITE.get(
            effective_class or "_default",
            _MIN_PARENT_COMPOSITE["_default"],
        )
    return composite >= min_composite


def _fetch_candidates(
    engine: Engine,
    query_signature: TaskSignature | None = None,
    *,
    rng: random.Random | None = None,
    candidate_graph_ids: frozenset[str] | None = None,
) -> list[OrgGraphCandidate]:
    """v0.6 candidate cascade: quality gate → Revise filter → bucket →
    BM25 narrow → Pareto top-scorer + Thompson-sampled exploration row.

    Per (decision_depth × output_modality) bucket, return the top-scoring
    graph AND a Beta-Bernoulli Thompson-sampled graph from the BM25-
    narrowed survivors. Bounded by CANDIDATE_LIMIT.

    Motivation (v0.3 Pareto): the v0.2.1 N=5 dogfood discovered a failure
    mode — when matched-graph reuse is enabled and the first attempt at a
    task fails, pure recency-bounded retrieval reinforces the failure
    (matcher reuses the failed graph; subsequent failures compound). The
    multi-file-rename cell went 0/5 with retrieval vs 3/5 without. GEPA's
    Pareto-frontier sampling is the literature-backed mitigation:
    per-instance non-dominated candidates only.

    v0.5 quality gate: only graphs with raw composite ≥
    `MIN_PARENT_COMPOSITE` qualify. Imperfect parents are filtered before
    the bucket logic runs (see `_passed_all_axes`).

    v0.6-B Revise filter: graphs whose `superseded_by` is non-null have
    been replaced by a better child. Excluded from the SELECT itself so
    they never enter the bucket grouping.

    v0.6-A BM25 narrow: when `query_signature` is provided, each bucket
    is reduced to the BM25 top-K most lexically similar graphs to the new
    task's `signature.embedding`. Buckets with no lexical overlap fall
    back to the full bucket (no starvation). The matcher still scores the
    survivors — there is no short-circuit; v0.6-A's prototype short-circuit
    is intentionally NOT shipped (caused dict-key apply-fail in dogfood).

    v0.6-C Thompson exploration: per (narrowed) bucket, sample s =
    Beta(alpha, beta) per row and keep the argmax. Replaces v0.3's
    most-recent tiebreaker — parents with strong child-success records
    dominate; Beta(1,1) untouched rows still get a fair shot. Same
    outcome-supervised idea as RetICL / Reward-RAG, but with conjugate-
    posterior counting instead of contrastive fine-tuning (no new deps;
    `random.betavariate` is stdlib).

    v0.8.1 task_class stratification: bucket key now includes `task_class`
    from `raw_outcome.task_class` (NOT `task_signature_v2` — task_class is
    a recorder-time label, not a compose-time signature axis). Without
    this, self-mod and code_refactor parents share the (one-shot, code-
    patch) bucket and Thompson sampling under self-mod monoculture (α=3
    after only 5 cycles) starts to deterministically prefer self-mod
    parents for unrelated code_refactor matches within ~20 more cycles.
    Reviewer phrasing: "self-mod and code_refactor become non-fungible
    at retrieval time." Graphs whose `raw_outcome.task_class` is missing
    fall into a `None` bucket — they don't cross-pollinate with labelled
    rows. Single-task_class corpora (today's code_refactor-only liquid.db)
    see byte-identical behavior because every row maps to the same key.

    `rng`: optional `random.Random` for deterministic Thompson picks in
    tests. Production callers leave this unset and use module-level `_rng`.

    `candidate_graph_ids`: an optional immutable experiment allowlist. It is
    applied in the initial SELECT, before every existing quality, safety,
    cohort, diversity, BM25, Pareto, and Thompson gate. An explicit empty
    allowlist returns no candidates; it never falls back to the live corpus.
    """
    if candidate_graph_ids is not None and not candidate_graph_ids:
        return []
    sampler = rng if rng is not None else _rng

    with engine.begin() as conn:
        query = sa.select(org_graphs).where(org_graphs.c.superseded_by.is_(None))
        if candidate_graph_ids is not None:
            query = query.where(org_graphs.c.id.in_(candidate_graph_ids))
        rows = conn.execute(query.order_by(org_graphs.c.created_at.desc())).all()

    # v0.5 quality gate: drop ungraded / partial-success graphs.
    rows = [r for r in rows if _passed_all_axes(r)]

    # v1.5 ROLLBACK-1: a self-mod whose auto-merge was reverted (via
    # `scripts/tools/self_mod_revert.py`) is a KNOWN-BAD parent. Exclude
    # `reverted IS TRUE` rows so the matcher never resurfaces a change a
    # human just rolled back. NULL (legacy rows, never reverted) and
    # False are BOTH accepted — only an affirmative True excludes a row
    # (`reverted IS NOT TRUE` semantics). `getattr` guards rows fetched
    # before the column existed (e.g. a stale in-memory row in a test
    # that bypassed the migration).
    rows = [r for r in rows if getattr(r, "reverted", None) is not True]

    # v1.5 AutoScientists-import-2: drop rows whose mutation lineage is a
    # KNOWN dead-end. A row carries `raw_outcome.mutation_signature` when
    # it was recorded as a mutant; if that signature is confirmed-dead
    # (seen failing >= min_dead_count times) for the row's own task_class,
    # the matcher must not re-seed from it. GATED by
    # `LIQUID_DEAD_END_REGISTRY`: flag OFF (default) → this predicate is a
    # COMPLETE no-op (no query issued, `rows` untouched, byte-identical to
    # the pre-import candidate set). The dead-set is prefetched ONCE per
    # distinct task_class present in `rows` (a small bounded number — never
    # a per-row DB hit) and runs BEFORE bucketing/diversity so it is
    # orthogonal to the 4 v1.5 filters and never perturbs the
    # median-cosine monoculture input.
    if _dead_end_registry_enabled():
        rows = _drop_dead_end_rows(engine, rows)

    # v1.5 GOODHART-2: exclude self_mod rows whose recorder-side
    # provenance stamp says they bypassed both production gates
    # (judge + coverage). Without this filter the matcher learns to
    # reuse ungated self_mod successes as if they were full-gated
    # — Goodhart on the gate signal itself. Legacy rows (no
    # `gated_by` stamp) are accepted; we only drop rows that are
    # AFFIRMATIVELY flagged "ungated" by the recorder. Env override
    # `LIQUID_ALLOW_UNGATED_SELF_MOD=1` re-admits ungated rows for
    # operators who hit candidate-pool starvation on top of drift-2
    # + goodhart-1.
    if not _ungated_self_mod_allowed():
        rows = [r for r in rows if not _is_ungated_self_mod(r)]

    # v1.5 DRIFT-2 / R1: filter on `signature_prompt_version` to keep
    # genuinely-different prompt cohorts from corrupting BM25/Pareto/
    # Thompson ranking (their signature axes come from a different
    # `EXTRACTION_PROMPT`). GRANDFATHER unknown-provenance rows: keep
    # rows stamped with the running version, the legacy sentinel
    # (`_LEGACY_SIGNATURE_SENTINEL`, back-filled by the v15001
    # migration onto every pre-v1.5 row), or NULL/missing — and EXCLUDE
    # only rows stamped with a KNOWN-DIFFERENT, non-legacy version.
    #
    # The earlier strict `== SIGNATURE_PROMPT_VERSION` filter silently
    # starved the matcher on any populated legacy DB: the migration
    # back-fills every pre-v1.5 row to the sentinel, which never equals
    # the sha256(EXTRACTION_PROMPT)[:12] hash, so EVERY legacy row was
    # excluded → zero candidates → total loss of retrieval/reuse/lineage
    # with no error. Grandfathering preserves the historical corpus
    # by default while still separating future cohorts.
    #
    # The env override `LIQUID_ALLOW_LEGACY_SIGNATURES=1` remains an
    # ADDITIONAL escape hatch: it admits even known-different future
    # cohorts (full drift tolerance) for operators who hit starvation
    # after a fresh prompt edit.
    pre_filter_n = len(rows)
    if not _legacy_signatures_allowed():
        rows = [r for r in rows if _signature_cohort_admitted(r)]
        if len(rows) < _MIN_PRIOR_N_WARN and pre_filter_n >= _MIN_PRIOR_N_WARN:
            # Honesty signal: the corpus HAD enough rows for retrieval
            # to be statistically meaningful before the prompt-version
            # filter, and DOESN'T after. Operator should consider
            # ``LIQUID_ALLOW_LEGACY_SIGNATURES=1`` or backfilling the
            # stamp on legitimate rows. Structured fields so log
            # processors can alert on it.
            logger.warning(
                "drift-2: active corpus dropped below MIN_PRIOR_N "
                "after signature_prompt_version filter "
                "(pre_filter=%d post_filter=%d threshold=%d "
                "running_version=%s allow_legacy_env=%s)",
                pre_filter_n,
                len(rows),
                _MIN_PRIOR_N_WARN,
                SIGNATURE_PROMPT_VERSION,
                _ALLOW_LEGACY_SIG_ENV,
            )

    # Group by (decision_depth, output_modality, task_class).
    # v0.8.1: task_class lives in `raw_outcome` (the recorder writes it
    # there at grade time, not in `task_signature_v2`). The v0.5 quality
    # gate above guarantees every surviving row has a non-empty
    # `raw_outcome` with an `axes.composite >= 1.0`, but task_class can
    # in principle be absent on hand-inserted rows — we use `None` as a
    # distinct bucket key for those so they don't cross-pollinate with
    # labelled rows.
    groups: dict[tuple[str | None, str | None, str | None], list] = {}
    for r in rows:
        sig = r.task_signature_v2 or {}
        task_class = (r.raw_outcome or {}).get("task_class")
        key = (
            sig.get("decision_depth"),
            sig.get("output_modality"),
            task_class,
        )
        groups.setdefault(key, []).append(r)

    query_text = (
        (query_signature or {}).get("embedding", "") if query_signature else ""
    )

    selected_ids: dict[str, "object"] = {}
    for group_rows in groups.values():
        # v0.6-A: BM25 narrow the bucket BEFORE the Thompson + top-scorer
        # picks run. When no query signature was passed (legacy callers,
        # tests), skip BM25 and let the bucket flow through whole. When
        # BM25 returns nothing for this bucket (no lexical overlap with
        # the query), also fall back to the whole bucket so it isn't
        # starved — degrades to v0.5 behavior for that bucket only.
        if query_signature is not None and query_text:
            bucket_ids = [r.id for r in group_rows]
            bm25_hits = bm25_top_k(
                engine,
                query_text,
                k=BM25_TOP_K_PER_BUCKET,
                restrict_to=bucket_ids,
            )
            if bm25_hits:
                hit_set = set(bm25_hits)
                narrowed = [r for r in group_rows if r.id in hit_set]
            else:
                narrowed = group_rows
        else:
            narrowed = group_rows

        # v0.6-C: Thompson-sampled exploration pick. Sample s =
        # Beta(alpha, beta) per row, keep argmax. NOT NULL DEFAULT 1
        # schema means every row starts at Beta(1,1) = uniform; the
        # max(_, 1) clamp is dead-code defense against corrupted rows.
        best_sample = -1.0
        best_row = None
        for r in narrowed:
            alpha = max(int(getattr(r, "alpha", 1) or 1), 1)
            beta = max(int(getattr(r, "beta", 1) or 1), 1)
            s = sampler.betavariate(alpha, beta)
            if s > best_sample:
                best_sample = s
                best_row = r
        if best_row is not None:
            selected_ids[best_row.id] = best_row

        # Top-scorer by composite z (exploitation pick — known winners).
        scored = [
            (r, (r.outcome_metrics_normalized or {}).get("composite"))
            for r in narrowed
            if r.outcome_metrics_normalized
        ]
        scored = [(r, s) for r, s in scored if isinstance(s, (int, float))]
        if scored:
            top = max(scored, key=lambda x: x[1])[0]
            selected_ids[top.id] = top

    # v1.5 ANTI-OVERFIT-2: cross-shard reach-out. When a self_mod bucket
    # has collapsed to a shape monoculture (>= _DIVERSITY_MIN_BUCKET_SIZE
    # rows whose median pairwise embedding-cosine is above the floor),
    # ensure the returned set contains AT LEAST ONE row from an adjacent
    # bucket. Two paths:
    #   (a) a non-home-shard row is already selected (via the home
    #       bucket's neighbor having its own top-scorer / Thompson
    #       pick) — annotate that row as cross_shard_pick. The
    #       provenance trail honestly reflects "this neighbor was
    #       surfaced because home was monoculture."
    #   (b) no non-home-shard row was selected — inject one from the
    #       closest available neighbor.
    # Fails gracefully when no neighbor shard has rows: returns the
    # home-shard candidates unchanged with no annotations.
    saturated_home_keys: set[tuple[str | None, str | None, str | None]] = set()
    for bucket_key, group_rows in groups.items():
        _, _, task_class = bucket_key
        if task_class != "self_mod":
            continue
        if len(group_rows) < _DIVERSITY_MIN_BUCKET_SIZE:
            continue
        # v1.5 R3: bound the pairwise-cosine input to the most-recent
        # _DIVERSITY_RECENT_WINDOW rows of the bucket. Monoculture is
        # about RECENT cycles repeating, and the full K*(K-1)/2 scan was
        # a superlinear hot-path cost that grows with self_mod
        # accumulation. The `_fetch_candidates` query orders rows by
        # created_at DESC and bucket construction preserves arrival
        # order, so `group_rows` is already most-recent-first — the
        # window is simply its first W rows. For buckets <= W this slice
        # is a no-op → behavior identical to the old full scan, so the
        # existing anti-overfit-2 tests are unchanged.
        recent_rows = _most_recent_window(group_rows, _DIVERSITY_RECENT_WINDOW)
        embeddings = [
            (r.task_signature_v2 or {}).get("embedding", "") or ""
            for r in recent_rows
        ]
        if _is_shape_monoculture(embeddings, threshold=_DIVERSITY_THRESHOLD):
            saturated_home_keys.add(bucket_key)

    # row_id -> (closest_home_key_distance) for any selected row that
    # came from a NON-home bucket. We compute distance against the
    # nearest saturated home so the annotation reflects the minimum
    # axis-distance to any monoculture bucket.
    cross_shard_meta: dict[str, int] = {}
    # row_id -> bucket_key map for selected rows, so we can compute
    # distances cheaply without re-querying.
    row_bucket: dict[str, tuple[str | None, str | None, str | None]] = {}
    for bucket_key, group_rows in groups.items():
        for r in group_rows:
            row_bucket[r.id] = bucket_key

    if saturated_home_keys:
        # Path (a): annotate any already-selected non-home row.
        for rid in list(selected_ids.keys()):
            bk = row_bucket.get(rid)
            if bk is None or bk in saturated_home_keys:
                continue
            distance = min(
                sum(1 for a, b in zip(bk, home_key) if a != b)
                for home_key in saturated_home_keys
            )
            if distance >= 1:
                cross_shard_meta[rid] = distance

        # Path (b): if NO non-home row got selected, force one in.
        if not cross_shard_meta:
            # Try each saturated home; pick the closest neighbor not
            # already selected and inject it.
            for home_key in saturated_home_keys:
                neighbor_row, distance = _pick_cross_shard_neighbor(
                    groups, home_key, exclude_ids=set(selected_ids.keys())
                )
                if neighbor_row is not None:
                    selected_ids[neighbor_row.id] = neighbor_row
                    cross_shard_meta[neighbor_row.id] = distance
                    # One injection is sufficient for the matcher trail
                    # to gain a non-monoculture alternative.
                    break

    # Order by recency, hard-cap at CANDIDATE_LIMIT for prompt budget safety.
    final = sorted(
        selected_ids.values(), key=lambda r: r.created_at, reverse=True
    )[:CANDIDATE_LIMIT]

    return [
        OrgGraphCandidate(
            graph_id=r.id,
            signature=r.task_signature_v2,
            outcome_z_score=(
                (r.outcome_metrics_normalized or {}).get("composite")
                if r.outcome_metrics_normalized
                else None
            ),
            traces=build_trace_excerpt(r.id),
            cross_shard_pick=r.id in cross_shard_meta,
            shard_distance=cross_shard_meta.get(r.id, 0),
        )
        for r in final
    ]


def _most_recent_window(rows: list, window: int) -> list:
    """v1.5 R3: return the most-recent `window` rows of `rows`.

    `rows` arrives most-recent-first from `_fetch_candidates` (the query
    orders by created_at DESC and bucket construction preserves arrival
    order), so the recent window is just its first `window` elements.
    We additionally re-sort by `created_at` when every row exposes a
    mutually-comparable value, so the window stays correct even if a
    future change reorders the upstream query; when created_at is
    absent or mixed-type (e.g. hand-built test rows) we fall back to
    the existing arrival order rather than risk a cross-type comparison
    TypeError on the hot path.

    For `len(rows) <= window` the result is the input unchanged (order
    preserved), so the monoculture test is byte-identical to the old
    full-scan on small buckets.
    """
    if len(rows) <= window:
        return rows
    created = [getattr(r, "created_at", None) for r in rows]
    if all(c is not None for c in created):
        try:
            ordered = sorted(
                rows, key=lambda r: r.created_at, reverse=True
            )
        except TypeError:
            # Mixed / non-comparable created_at types — keep arrival
            # order (already most-recent-first from the query).
            ordered = rows
    else:
        ordered = rows
    return ordered[:window]


def _is_shape_monoculture(
    embeddings: list[str],
    *,
    threshold: float = _DIVERSITY_THRESHOLD,
) -> bool:
    """v1.5 ANTI-OVERFIT-2 bucket-level monoculture test.

    Mirrors `liquid_org.feedback.quorum._bow_cosine` (token bag-of-
    words cosine) so the prototype-side guard and the matcher-side
    diversity floor agree on the metric. Returns True when the median
    pairwise cosine across `embeddings` is strictly above `threshold`.

    Empty / single-element inputs return False — we can't judge
    monoculture on <2 samples.
    """
    if len(embeddings) < 2:
        return False
    # Lazy import; quorum imports nothing orchestrator-side so this
    # stays cycle-free.
    from liquid_org.feedback.quorum import _bow_cosine, _median

    pairwise: list[float] = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            pairwise.append(_bow_cosine(embeddings[i], embeddings[j]))
    if not pairwise:
        return False
    return _median(pairwise) > threshold


def _pick_cross_shard_neighbor(
    groups: dict[tuple[str | None, str | None, str | None], list],
    home_key: tuple[str | None, str | None, str | None],
    *,
    exclude_ids: set[str],
) -> tuple[object, int]:
    """v1.5 ANTI-OVERFIT-2 neighbor selection.

    From `groups` (the bucket map already built by `_fetch_candidates`)
    pick ONE row from a bucket adjacent to `home_key`. Adjacency is
    measured by axis-count: an "other task_class within the same
    (depth, modality)" neighbor differs on 1 axis; an "other (depth,
    modality) within the same task_class" neighbor also differs on 1
    axis; further-out neighbors differ on 2-3 axes.

    Prefers the closest neighbor (shard_distance = 1), falling back to
    farther shards only when no closer bucket is available. Within a
    distance tier, picks the row with the highest stored composite
    (`outcome_metrics_normalized.composite`) — the highest-utility
    member of that shard, breaking ties by recency.

    Returns (None, 0) when no eligible neighbor exists — the caller
    falls back to home-shard candidates unchanged.

    `exclude_ids` lets the caller pass already-selected ids so the
    cross-shard pick never duplicates a Thompson- or top-scorer-
    selected row.
    """
    home_depth, home_mod, home_class = home_key
    # Build (distance, row, recency) tuples for every candidate row in
    # every non-home bucket.
    candidates: list[tuple[int, object]] = []
    for key, rows in groups.items():
        if key == home_key:
            continue
        # Axis distance: number of axes differing from the home key.
        distance = sum(
            1
            for h, k in zip(home_key, key)
            if h != k
        )
        if distance == 0:
            continue
        for row in rows:
            if row.id in exclude_ids:
                continue
            candidates.append((distance, row))

    if not candidates:
        return None, 0

    # Sort by (distance asc, composite desc, created_at desc). Smaller
    # distance wins; within a tier, prefer the highest composite, then
    # most recent.
    def _ts(row):
        ts = row.created_at
        if hasattr(ts, "timestamp"):
            return ts.timestamp()
        # Defensive: rare path where created_at came back as a string.
        from datetime import datetime
        try:
            return datetime.fromisoformat(str(ts)).timestamp()
        except (TypeError, ValueError):
            return 0.0

    def _sort_key(item):
        distance, row = item
        composite = (row.outcome_metrics_normalized or {}).get("composite")
        comp_val = composite if isinstance(composite, (int, float)) else -1.0
        # Negate composite so sorting ascending yields highest first.
        return (distance, -comp_val, -_ts(row))

    candidates.sort(key=_sort_key)
    distance, best_row = candidates[0]
    return best_row, distance


def _assign_members(
    topology: SeedTopology,
    pool: list[TalentSeed],
    *,
    rng: random.Random | None = None,
) -> dict[str, TalentSeed]:
    if rng is not None:
        if len(pool) < len(topology.slots):
            raise ValueError(
                f"talent pool has {len(pool)} members but topology "
                f"{topology.name!r} needs {len(topology.slots)} unique members"
            )
        stable_pool = sorted(pool, key=lambda talent: talent["id"])
        return {
            slot.label: talent
            for slot, talent in zip(
                topology.slots, rng.sample(stable_pool, len(topology.slots))
            )
        }

    by_role = {seed["id"].removeprefix("t-"): seed for seed in pool}
    members: dict[str, TalentSeed] = {}
    for slot in topology.slots:
        match = by_role.get(slot.role_hint)
        if match is None:
            raise ValueError(
                f"talent pool has no member for role {slot.role_hint!r} "
                f"(slot {slot.label!r} in topology {topology.name!r}). "
                f"Available roles: {sorted(by_role.keys())}"
            )
        members[slot.label] = match
    return members


def _pick_seed_topology(
    signature: TaskSignature, *, rng: random.Random | None = None
) -> SeedTopology:
    """Axis 3: choose a starting topology from the signature's decision depth.

      one-shot   -> LINEAR (sequential pipeline, no coordinator)
      multi-step -> HUB_AND_SPOKE (planner coordinates specialists)
      debate     -> DEBATE (bounded proposer<->auditor rounds + adjudication)
    """
    if rng is not None:
        # The experiment baseline must be runnable and comparable across
        # versions. DEBATE has a compiler in v1.x, but its multi-round
        # messages and adjudicator semantics are not comparable with the
        # single-pass LINEAR/HUB treatment shapes.
        return rng.choice((LINEAR, HUB_AND_SPOKE))

    depth = signature.get("decision_depth", "multi-step")
    if depth == "one-shot":
        return LINEAR
    if depth == "debate":
        # v1.6: `debate` now has a real compiler (compile_debate_org) — a
        # bounded multi-round argue+adjudicate graph. Before this it fell
        # through to HUB because the DEBATE compiler didn't exist.
        return DEBATE
    return HUB_AND_SPOKE


def _resolve_topology(runtime_config: dict) -> SeedTopology | None:
    """v1.5 (self-dev): resolve a persisted graph's topology.

    Prefers the full persisted structure (`topology_struct`) so
    machine-mutated topologies rehydrate even when their name isn't in
    SEED_TOPOLOGIES. Falls back to name → frozen-dict for legacy rows
    written before v1.5. Returns None when neither path yields a
    topology (the reuse drift-guard treats None as "can't reconstruct,
    skip").
    """
    struct = runtime_config.get("topology_struct")
    if struct:
        try:
            return topology_from_dict(struct)
        except (KeyError, TypeError):
            # Malformed struct — fall through to the name path rather
            # than crash the reuse cascade. Conservative.
            pass
    return _TOPOLOGY_BY_NAME.get(runtime_config.get("topology"))


def _load_reusable_graph(
    engine: Engine,
    graph_id: str,
    pool: list[TalentSeed],
) -> tuple[SeedTopology, dict[str, TalentSeed]] | None:
    """Axis 2: hydrate a past org graph's exact topology + member assignments.

    Returns None (and logs nothing — caller handles the fallback) if:
      - the topology can't be reconstructed (no persisted structure AND
        the name is unknown to the current code);
      - any member talent_id has been archived or removed from the pool.

    Returning None on these conditions is the right call: the matched graph
    can't be reconstructed faithfully, and silently substituting a different
    talent or topology would corrupt the evolution signal.

    v1.5 (self-dev): prefer the persisted FULL structure
    (runtime_config.topology_struct) so machine-mutated topologies
    rehydrate even though their name isn't in SEED_TOPOLOGIES. Legacy
    rows (pre-v1.5, struct absent) fall back to the name → frozen-dict
    resolution.
    """
    with engine.connect() as conn:
        graph = conn.execute(
            sa.select(org_graphs).where(org_graphs.c.id == graph_id)
        ).one_or_none()
        if graph is None:
            return None
        node_rows = conn.execute(
            sa.select(org_nodes.c.node_label, org_nodes.c.talent_id).where(
                org_nodes.c.graph_id == graph_id
            )
        ).all()

    runtime_config = graph.runtime_config or {}
    topology = _resolve_topology(runtime_config)
    if topology is None:
        return None

    by_id = {t["id"]: t for t in pool}
    members: dict[str, TalentSeed] = {}
    for nrow in node_rows:
        talent = by_id.get(nrow.talent_id)
        if talent is None:
            return None  # member archived/missing -> cannot faithfully reuse
        members[nrow.node_label] = talent

    # Sanity: every slot in the topology must have a member.
    if {s.label for s in topology.slots} - members.keys():
        return None

    return topology, members


def _persist_new_graph(
    engine: Engine,
    graph_id: str,
    signature: TaskSignature,
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    *,
    parent_graph_id: str | None = None,
    composition_metadata: dict | None = None,
) -> None:
    runtime_config = {
        "runtime": "langgraph",
        "topology": topology.name,
        # v1.5 (self-dev): persist the FULL structure so machine-mutated
        # topologies can be rehydrated for reuse.
        "topology_struct": topology_to_dict(topology),
    }
    if composition_metadata:
        runtime_config["composition"] = dict(composition_metadata)
    with engine.begin() as conn:
        conn.execute(
            org_graphs.insert().values(
                id=graph_id,
                task_signature_v2=dict(signature),
                runtime_config=runtime_config,
                parent_graph_id=parent_graph_id,
                # v1.5 DRIFT-2: stamp the running EXTRACTION_PROMPT
                # fingerprint so future `_fetch_candidates` calls can
                # filter out rows from a different prompt cohort and
                # `apply_org_graph_transitions` can group active-counts
                # within-cohort (post-edit rows mustn't be archived
                # against pre-edit "last active" siblings).
                signature_prompt_version=SIGNATURE_PROMPT_VERSION,
            )
        )
        for ordinal, slot in enumerate(topology.slots):
            conn.execute(
                org_nodes.insert().values(
                    graph_id=graph_id,
                    talent_id=members[slot.label]["id"],
                    node_label=slot.label,
                    ordinal=ordinal,
                )
            )
        for edge in topology.edges:
            conn.execute(
                org_edges.insert().values(
                    graph_id=graph_id,
                    src_node_label=edge.src,
                    dst_node_label=edge.dst,
                    comm_pattern=edge.pattern,
                )
            )

    # v0.6-A: index the new graph's signature embedding into the FTS5 table
    # so future BM25 cascade queries can rank it. The trace_excerpt is
    # initially empty — `feedback.recorder.record_outcome_for_graph`
    # back-fills it via `update_graph_trace` once the graph is graded.
    # No-op on non-SQLite engines.
    index_graph_signature(
        engine,
        graph_id,
        embedding=signature.get("embedding", "") or "",
    )


def _should_reseed(reseed_probability: float) -> bool:
    """v1.5 cycle 5 (Theme C — seed restoring force): decide whether to
    SKIP reuse this compose and fall back to a fresh seed topology even
    when a high-scoring match exists.

    The matcher's candidate corpus is drawn only from persisted graphs,
    and `_pick_seed_topology` is merely the reuse-failure fallback — so
    once machine-mutated topologies dominate a bucket, reuse keeps
    winning and the hand-designed seeds never re-enter rotation
    (adversarial drift Sev-1: bucket monoculture). A small reseed
    probability is the exploration floor that re-injects a HAND seed.

    LIMITATION (batch-2 drift review): `_pick_seed_topology` is
    deterministic in `decision_depth` (one-shot→LINEAR, else→
    HUB_AND_SPOKE), so reseed re-injects only ONE seed shape per bucket
    — it breaks mutant monoculture but does NOT surface DEBATE /
    PARALLEL_FAN_IN / ADVERSARIAL_TRIANGLE. Restoring full seed
    diversity needs `_pick_seed_topology` to actually vary; tracked as
    a v1.5-batch2 follow-up.

    Default 0.0 → never reseed → behavior identical to pre-v1.5. Uses
    the module `_rng` so tests seed it deterministically. NOTE: when
    `>0.0` this draws from the shared `_rng`, advancing the stream the
    Thompson sampler also uses (determinism drift when exploration is
    on; harmless at the default).
    """
    return reseed_probability > 0.0 and _rng.random() < reseed_probability


def compose_and_run(
    task_description: str,
    *,
    engine: Engine,
    llm_factory: LLMFactory | None = None,
    signature_client: LLMCaller | None = None,
    matcher_client: LLMCaller | None = None,
    retrieval_threshold: float = 0.7,
    retrieval_enabled: bool = True,
    reseed_probability: float = 0.0,
    signature_cache: SignatureCache | None = None,
    random_baseline: bool = False,
    random_seed: int | None = None,
    trial_metadata: dict | None = None,
    candidate_graph_ids: frozenset[str] | None = None,
    warmup_corpus_id: str | None = None,
) -> tuple[str, dict, TaskSignature]:
    """Compose an org for `task_description`, run it, and persist the new graph.

    Returns: (org_graph_id, final_state, signature)

    When `retrieval_enabled=True` (default), the matcher is consulted and a
    high-score match (>= retrieval_threshold) triggers axis-2 reuse: the
    matched graph's exact topology and member assignments are loaded, and
    the new graph's parent_graph_id points back for lineage.

    When `random_baseline=True`, retrieval must be disabled and `random_seed`
    is required. A local PRNG chooses a runnable LINEAR/HUB topology and a
    unique, role-agnostic talent assignment. This makes the OFF arm both a
    genuine random baseline and exactly replayable without perturbing the
    module-level Thompson/reseed RNG.

    `candidate_graph_ids`, when provided, freezes retrieval to an immutable
    historical allowlist. Existing quality, safety, cohort, BM25, Pareto, and
    Thompson gates continue to run inside that boundary. When `random_seed`
    is supplied on a retrieval run, it also makes the Thompson exploration
    draw replayable for that cell.

    `signature_cache` (v1.5 bridge): when provided, signature extraction
    consults the cache before calling the model and writes on miss. Required
    when `signature_client` is a backend that can't honor `temperature=0`
    (e.g. an `LLMCaller` whose transport exposes no temperature flag); the
    cache pins the first extraction so identical tasks keep mapping to the
    same signature, preserving retrieval reproducibility. None = current
    behavior (every call hits the model).
    """
    if random_baseline and retrieval_enabled:
        raise ValueError("random_baseline requires retrieval_enabled=False")
    if random_baseline and random_seed is None:
        raise ValueError("random_baseline requires a recorded random_seed")
    if warmup_corpus_id is not None and not warmup_corpus_id.strip():
        raise ValueError("warmup_corpus_id must be non-empty when provided")

    factory = llm_factory or default_llm_factory
    signature = extract_signature(
        task_description, client=signature_client, cache=signature_cache
    )

    # v0.6: pass the signature into the cascade so BM25 narrowing can run.
    # When retrieval is disabled, skip the fetch entirely (no LLM matcher call,
    # no past graphs can be reused — dogfood retrieval-OFF baseline mode).
    candidate_rng = random.Random(random_seed) if random_seed is not None else None
    candidates = (
        _fetch_candidates(
            engine,
            query_signature=signature,
            rng=candidate_rng,
            candidate_graph_ids=candidate_graph_ids,
        )
        if retrieval_enabled
        else []
    )
    matches = (
        match_signature(signature, candidates, client=matcher_client)
        if candidates
        else []
    )

    pool = _load_talent_pool(engine)

    reused_from: str | None = None
    topology_and_members: tuple[SeedTopology, dict[str, TalentSeed]] | None = None
    # v1.5 cycle 5: the reseed floor short-circuits reuse with
    # `reseed_probability`, keeping seed topologies in rotation even
    # when mutants dominate the corpus. Default 0.0 = always reuse.
    if (
        not _should_reseed(reseed_probability)
        and matches
        and matches[0].score >= retrieval_threshold
    ):
        topology_and_members = _load_reusable_graph(
            engine, matches[0].graph_id, pool
        )
        if topology_and_members is not None:
            reused_from = matches[0].graph_id

    baseline_rng = random.Random(random_seed) if random_baseline else None
    if topology_and_members is None:
        topology = _pick_seed_topology(signature, rng=baseline_rng)
        members = _assign_members(topology, pool, rng=baseline_rng)
    else:
        topology, members = topology_and_members

    composition_metadata = {
        "selection": (
            "random-baseline"
            if random_baseline
            else ("retrieved" if reused_from else "signature-seed")
        ),
        "random_seed": random_seed,
        "trial": dict(trial_metadata or {}),
    }
    if warmup_corpus_id is not None:
        composition_metadata["corpus"] = {
            "role": "warmup",
            "id": warmup_corpus_id,
        }

    return _build_run_persist(
        engine,
        task_description=task_description,
        signature=signature,
        topology=topology,
        members=members,
        factory=factory,
        reused_from=reused_from,
        composition_metadata=composition_metadata,
    )


def _ordered_slots(topology: SeedTopology) -> list:
    """Sequence a topology's slots the way the runtime would execute them.

    `compile_dag_org` (and the LINEAR/HUB compilers it generalises) order
    nodes by a topological sort over the `handoff`/`broadcast` edges only —
    `debate`/`feedback` edges are comm patterns, not ordering constraints.
    We reuse the compiler's exact `_topological_order` (Kahn's, ties broken
    by `sorted`) so the plan's step order is byte-faithful to how the run
    would sequence the slots. For LINEAR this is just slot order; for HUB it
    puts the planner first. If the handoff/broadcast edges somehow can't be
    ordered (true cycle), fall back to slot-declaration order.
    """
    by_label = {s.label: s for s in topology.slots}
    slot_labels = [s.label for s in topology.slots]
    ordering_edges = [
        (e.src, e.dst)
        for e in topology.edges
        if e.pattern in ("handoff", "broadcast")
    ]
    order = _topological_order(slot_labels, ordering_edges)
    if order is None:
        order = slot_labels
    return [by_label[label] for label in order]


def compose_plan(
    task_description: str,
    *,
    engine: Engine,
    decision_depth: str = "multi-step",
    output_modality: str = "code-patch",
    prefer_reuse: bool = True,
) -> dict:
    """Compose an org for a task WITHOUT running the talents (model-free).

    The "compose-without-run" sibling of `compose_and_run`: it does only the
    deterministic data work — build signature, fetch/reuse-or-assemble a
    (topology, members) pair, persist the UNGRADED graph — and returns an
    OrgPlan dict the *calling* Claude (e.g. a skill) can parse and dispatch
    the talent roles from via its own subagents.

    KEY PROPERTY — ZERO model/LLM calls. The two LLM touchpoints of
    `compose_and_run` are intentionally NOT used here:
      - signature extraction (`extract_signature`): the caller supplies the
        bucket axes (`decision_depth`, `output_modality`) directly, and the
        embedding is just the raw task text (BM25 indexes/queries it as-is);
      - the matcher (`match_signature`): replaced by DETERMINISTIC
        top-candidate reuse. `_fetch_candidates` already quality-gates +
        Pareto/Thompson-ranks per bucket, so `candidates[0]` is a sound
        reuse pick without asking a model to re-rank. The calling Claude can
        opt out of reuse entirely by passing `prefer_reuse=False`.

    Args mirror the axes `extract_signature` would otherwise infer.

    Returns an OrgPlan dict:
        {
          "graph_id": "g-...",                # the freshly persisted graph
          "topology": <topology.name>,
          "reused_from": <parent graph id or None>,
          "signature": {"decision_depth": ..., "output_modality": ...},
          "steps": [                          # one per slot, run order
             {"ordinal": i, "node_label": ..., "role_hint": ...,
              "talent_id": ..., "persona_prompt": ..., "model_preference": ...},
          ],
          "edges": [{"src": ..., "dst": ..., "pattern": ...}],
        }
    """
    # (a) Build a TaskSignature from the provided axes. Keys match the
    # TaskSignature TypedDict / extract_signature output shape exactly
    # (embedding, tool_requirements, decision_depth, output_modality). The
    # embedding is the raw task text — `_fetch_candidates`' BM25 narrow
    # queries it directly; the axes bucket the candidate pool.
    signature: TaskSignature = {
        "embedding": task_description,
        "tool_requirements": [],
        "decision_depth": decision_depth,
        "output_modality": output_modality,
    }

    # (b) Live talent pool.
    pool = _load_talent_pool(engine)

    # (c) Deterministic reuse: fetch ranked candidates (NON-LLM) and reuse
    # the TOP one. This REPLACES the LLM matcher — `_fetch_candidates` has
    # already applied the quality gate + Pareto/Thompson ranking, so
    # candidates[0] is the best reuse pick for this bucket. The matcher is
    # intentionally bypassed (no `match_signature` call here).
    reused_from: str | None = None
    topology_and_members: tuple[SeedTopology, dict[str, TalentSeed]] | None = None
    if prefer_reuse:
        candidates = _fetch_candidates(engine, query_signature=signature)
        if candidates:
            topology_and_members = _load_reusable_graph(
                engine, candidates[0].graph_id, pool
            )
            if topology_and_members is not None:
                reused_from = candidates[0].graph_id

    # (d) Fresh assembly when reuse didn't fire (no candidates, or the
    # matched graph couldn't be reconstructed faithfully).
    if topology_and_members is None:
        topology = _pick_seed_topology(signature)
        members = _assign_members(topology, pool)
    else:
        topology, members = topology_and_members

    # (e) Persist the UNGRADED graph (same id scheme as `_build_run_persist`).
    # No run happened, so no outcome is recorded — `raw_outcome` stays NULL
    # until a later `record_outcome_for_graph` grades it.
    graph_id = f"g-{uuid.uuid4().hex[:12]}"
    _persist_new_graph(
        engine,
        graph_id,
        signature,
        topology,
        members,
        parent_graph_id=reused_from,
    )

    # (f) Return the OrgPlan. Steps are ordered the way the runtime would
    # sequence them (topo-order over handoff/broadcast edges); for LINEAR
    # that's slot order, for HUB the planner leads.
    steps = []
    for ordinal, slot in enumerate(_ordered_slots(topology)):
        member = members[slot.label]
        steps.append(
            {
                "ordinal": ordinal,
                "node_label": slot.label,
                "role_hint": slot.role_hint,
                "talent_id": member["id"],
                "persona_prompt": member["persona_prompt"],
                "model_preference": member["model_preference"],
            }
        )
    return {
        "graph_id": graph_id,
        "topology": topology.name,
        "reused_from": reused_from,
        "signature": {
            "decision_depth": decision_depth,
            "output_modality": output_modality,
        },
        "steps": steps,
        "edges": [
            {"src": e.src, "dst": e.dst, "pattern": e.pattern}
            for e in topology.edges
        ],
    }


def _build_run_persist(
    engine: Engine,
    *,
    task_description: str,
    signature: TaskSignature,
    topology: SeedTopology,
    members: dict[str, TalentSeed],
    factory: LLMFactory,
    reused_from: str | None,
    force_general: bool = False,
    composition_metadata: dict | None = None,
) -> tuple[str, dict, TaskSignature]:
    """Compile → run → persist a chosen (topology, members) pair.

    Factored out of `compose_and_run` (v1.5) so the matcher path and
    the v1.5 `compose_and_run_with_topology` injection path share one
    build/run/persist tail — no drift between how a matched topology
    and a machine-mutated topology get executed + recorded.

    `force_general` (v1.5 cycle 4): run on the general DAG compiler +
    DAG state regardless of topology name — used by the empirical-apply
    gate to compare a mutant against its base on the SAME compiler.
    """
    callers = {member["id"]: factory(member) for member in members.values()}
    app = compile_org(topology, members, callers, force_general=force_general)

    # v0.4: when we reused a parent graph, hand its full trace excerpt to
    # the executor so every talent can read it (Meta-Harness Table 3:
    # full traces ≫ scores-only). v0.3 fed traces only to the matcher,
    # which made retrieval a topology+members swap — invisible to talents
    # whenever defaults matched the parent. See v0.3.2 CHANGELOG.
    #
    # v0.6.2: use `build_parent_trace_for_reuse` (canonical patch.diff
    # verbatim + excerpt) instead of `build_trace_excerpt` (excerpt only
    # with per-message truncation). The matcher path still uses
    # `build_trace_excerpt` — it needs compactness across N candidates.
    # This caller needs fidelity for ONE parent. See CHANGELOG v0.6.2.
    parent_trace = build_parent_trace_for_reuse(reused_from) if reused_from else ""
    final_state = app.invoke(
        make_initial_state_for(
            topology, task_description, parent_trace=parent_trace,
            force_general=force_general,
        )
    )

    graph_id = f"g-{uuid.uuid4().hex[:12]}"
    _persist_new_graph(
        engine,
        graph_id,
        signature,
        topology,
        members,
        parent_graph_id=reused_from,
        composition_metadata=composition_metadata,
    )

    # v0.2: write per-graph artifacts to disk so future matchers can read
    # the full execution trace, not just the typed signature. See
    # liquid_org/store/artifacts.py and Meta-Harness Table 3.
    artifact_runtime_config = {
        "runtime": "langgraph",
        "topology": topology.name,
        "topology_struct": topology_to_dict(topology),
    }
    if composition_metadata:
        artifact_runtime_config["composition"] = dict(composition_metadata)
    write_compose_artifacts(
        graph_id,
        signature=signature,
        runtime_config=artifact_runtime_config,
        messages=list(final_state.get("messages", [])),
        members=members,
    )

    return graph_id, final_state, signature


def compose_and_run_with_topology(
    task_description: str,
    topology: SeedTopology,
    *,
    engine: Engine,
    members: dict[str, TalentSeed] | None = None,
    llm_factory: LLMFactory | None = None,
    signature: TaskSignature | None = None,
    signature_client: LLMCaller | None = None,
    parent_graph_id: str | None = None,
    force_general: bool = False,
    signature_cache: SignatureCache | None = None,
    mutation_metadata: dict | None = None,
    grader_result: "GraderResult | None" = None,
    task_class: str = "code_refactor",
    now: str | None = None,
) -> tuple[str, dict, TaskSignature]:
    """v1.5 (self-dev): compose + run a CALLER-SUPPLIED topology,
    bypassing the matcher/picker. This is the injection point that
    lets a machine-mutated topology actually execute (and persist its
    full structure, so it's reusable afterward).

    `members`: explicit slot→talent assignment. When None, members are
    auto-assigned from the live pool via `_assign_members` (raises if
    the pool can't fill a slot's role — same contract as the seed path).

    `signature`: optional precomputed TaskSignature. When None it's
    extracted from `task_description` (one LLM call). The empirical-
    apply driver passes the parent graph's signature to avoid the call
    and to keep the mutant comparable to its parent.

    `parent_graph_id`: lineage pointer (e.g., the topology this mutant
    was derived from), recorded on the new graph.

    `force_general` (v1.5 cycle 4): run on the general DAG compiler +
    DAG state regardless of topology name. The empirical-apply gate
    uses this so a base and its mutant are compared on the SAME
    compiler (replaces the cycle-3 `~asis` rename hack).

    `mutation_metadata` (v1.5 AutoScientists-import-2, DEAD-END PRODUCER):
    the mutation provenance the empirical-apply driver computes for a
    machine-mutated topology — ``{mutation_op, parent_topology_hash,
    mutant_topology_hash}`` (the EXACT keys
    `recorder._compute_dead_end_signature` reads). When supplied, this
    function records the mutant's graded outcome via
    `record_outcome_for_graph(extra_metadata=mutation_metadata)`, which —
    gated by ``LIQUID_DEAD_END_REGISTRY`` inside the recorder — computes
    the mutation_signature and UPSERTs a dead-end row for a FAILED mutant.

    The producer builds `mutation_metadata` ONLY when
    `dead_end_registry_enabled()`, so with the flag OFF the driver passes
    ``None`` here, NO recorder call is made from this entry, and behavior
    is byte-identical to a build without the registry. The matcher path
    (`compose_and_run`) never threads `mutation_metadata` and is wholly
    unaffected.

    `grader_result` / `task_class` / `now`: the graded outcome to record
    for the mutant. Only consulted when `mutation_metadata` is supplied —
    the producer hands the mutant's GraderResult so the recorder's
    failure-detection (composite below the parent / floor) has real grader
    axes to attribute the dead-end to. `now` is an injectable ISO string
    threaded to the recorder for deterministic dead-end timestamps.
    """
    factory = llm_factory or default_llm_factory
    if signature is None:
        signature = extract_signature(
            task_description, client=signature_client, cache=signature_cache
        )
    pool = _load_talent_pool(engine)
    if members is None:
        members = _assign_members(topology, pool)
    graph_id, final_state, out_signature = _build_run_persist(
        engine,
        task_description=task_description,
        signature=signature,
        topology=topology,
        members=members,
        factory=factory,
        reused_from=parent_graph_id,
        force_general=force_general,
    )

    # v1.5 AutoScientists-import-2 (DEAD-END PRODUCER): when the driver
    # threaded mutation provenance (ONLY built when the registry flag is
    # ON), record the mutant's outcome through the recorder so the
    # dead-end signature is computed + a FAILED mutant is indexed. With
    # `mutation_metadata=None` (the flag-off path, and EVERY non-mutant
    # caller) this block is skipped entirely — no recorder call, no DB
    # write, byte-identical to before.
    if mutation_metadata is not None and grader_result is not None:
        from liquid_org.feedback.recorder import record_outcome_for_graph

        record_outcome_for_graph(
            graph_id,
            grader_result,
            task_class=task_class,
            engine=engine,
            now=_iso_to_datetime(now),
            extra_metadata=mutation_metadata,
        )

    return graph_id, final_state, out_signature


def _iso_to_datetime(now: str | None):
    """Parse an injectable ISO-8601 string to an aware datetime for the
    recorder's `now` kwarg, or None (recorder stamps its own UTC clock).

    Kept deterministic: the lib path never reads a naked wall clock —
    callers that need reproducibility pass an explicit ISO string; the
    None default defers the single clock read to the recorder."""
    if now is None:
        return None
    from datetime import datetime

    return datetime.fromisoformat(now)
