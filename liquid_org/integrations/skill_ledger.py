"""Skill outcome ledger — a small, self-contained, append-only store of
per-skill outcome events, used by the hermes skill ranker (B0).

Why this exists (and why it is deliberately weak):
liquid-org scores ORG / TASK outcomes, not per-skill ones. Attributing a task
outcome to a single skill that was loaded is a SPARSE, NOISY signal. So this
ledger is not a "skill reward authority" — it is a thin evidence accumulator
that the ranker consults ONLY above a minimum CONFIDENCE-MASS threshold (sum of
attribution_confidence, NOT a raw event count), and whose aggregate is SHRUNK
toward neutral when total confidence is low (Codex guardrail: guard against
"false reward authority").

  Why a confidence-weighted MEAN alone is not enough (B1 fix): the weights in a
  weighted mean NORMALIZE OUT — three events at confidence 0.02 give the plain
  mean, not a down-weighted value. So a thin aggregate could in fact dominate.
  The real defenses are therefore (a) a confidence-MASS gate (sum of weights,
  not event count) and (b) shrinkage toward 0 when that mass is small. Both live
  in `query()`; `attribution_confidence()` caps how much mass any one event can
  carry (observed-source events are hard-capped at 0.20).

Storage: JSONL-by-path (append-only, one JSON object per line). Chosen over
sqlite because it is trivially self-contained, atomic-append-friendly, and
human-inspectable. The path is injectable, so tests seed a tmp file.

This module contains ZERO retention/prune/archive/delete logic — it only
appends and reads. Retention is intentionally out of scope for B0.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

# Codex's capped attribution-confidence model maps. Each factor is in [0, 1] and
# the product is the per-event weight, so the SOURCE cap is a hard ceiling on how
# much any single event can ever contribute. An "observed" (purely correlational)
# event can never exceed 0.20 of mass, no matter how clean the rest of the signal.
_SOURCE_CAP = {
    "observed": 0.20,
    "matched": 0.50,
    "ablation": 0.80,
    "randomized": 1.00,
}
_USAGE_WEIGHT = {
    "surfaced": 0.05,
    "loaded": 0.40,
    "used_in_trace": 1.00,
}

# Provenance string for events written by `record_observation`. Versioned so a
# future, less-weak attribution model can coexist without re-interpreting old
# rows.
OBSERVED_OUTCOME_SOURCE = "compose-org-observed-v1"

# Provenance string for SHADOW-OBSERVATION telemetry (the A/shadow path). These
# rows are QUARANTINED: they record what the ranker WOULD have picked vs what was
# actually loaded, for offline drift analysis only. They are EXCLUDED FROM
# RANKING BY CONSTRUCTION (see `query()`), independent of the confidence-mass
# gate — even 10,000 shadow rows leave `rank()` byte-identical. This is the
# metric-laundering guard: shadow evidence must NEVER feed the causal/observed
# aggregate the ranker consults. Versioned so a future shadow schema can coexist.
SHADOW_OUTCOME_SOURCE = "shadow-v1"

# Provenance string for PAIRED-ABLATION evidence (the B/evidence-factory path).
# Unlike shadow, this is CAUSAL evidence: each row is the paired delta between a
# run WITH a skill deliberately injected and a run WITHOUT it, on the same task —
# the only per-skill signal that isolates the skill's effect from confounds. It
# is DELIBERATELY NOT in `query()`'s shadow-exclusion: ablation rows ARE counted,
# because admitting exactly this evidence (above the confidence-mass gate) is the
# entire reason the gate exists. The "ablation" source cap (0.80) means two
# clean ablation events (|delta|>=1) sum to 1.6 of mass, clearing the default
# 1.0 gate. Versioned so a future, stronger ablation schema can coexist.
ABLATION_OUTCOME_SOURCE = "ablation-v1"


def canonical_task_key(signature: object) -> str:
    """Stable string key for a `TaskSignature` (or any JSON-able mapping).

    A `TaskSignature` is a plain TypedDict, so two equal-by-value signatures can
    differ by key order or list identity and would not compare equal across a
    JSON round-trip. We canonicalize to a sorted-keys JSON string so the SAME
    task always produces the SAME stored key, and `query` can match events by
    string equality. Lists are preserved (order-significant).

    Non-mapping / non-serializable inputs degrade to `str(signature)` rather than
    raising — the key just won't collide with a real signature's key.
    """
    if isinstance(signature, dict):
        try:
            return json.dumps(
                {k: signature[k] for k in sorted(signature)},
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        except (TypeError, ValueError):
            return str(signature)
    return str(signature)


def attribution_confidence(
    *,
    source: str,
    usage: str,
    num_loaded_skills: int,
    context_quality: float,
    residual_z: float,
) -> float:
    """Codex's CAPPED per-event attribution confidence in [0, 1] (pure).

    confidence = source_cap * usage * fanout * context_quality * signal_strength

      - source_cap:       observed=0.20, matched=0.50, ablation=0.80,
                          randomized=1.00. The hard ceiling: a correlational
                          ("observed") event tops out at 0.20.
      - usage:            surfaced=0.05, loaded=0.40, used_in_trace=1.00.
      - fanout:           1/sqrt(num_loaded_skills) (num_loaded_skills>=1) —
                          credit is split when many skills were loaded together.
      - context_quality:  caller-supplied confound-context quality in [0, 1]
                          (e.g. 1.0 when confound keys are present, <=0.5 when
                          they are absent). Clamped to [0, 1].
      - signal_strength:  min(1, abs(residual_z)).

    A NEGATIVE outcome must lower the SCORE (outcome_score), never the
    confidence — confidence measures how attributable the signal is, not whether
    it was good. So `residual_z` enters only via its magnitude.

    Unknown source/usage strings contribute a 0.0 factor (fail-closed: an
    unrecognized provenance carries no weight rather than a default high one).
    """
    source_cap = _SOURCE_CAP.get(source, 0.0)
    usage_w = _USAGE_WEIGHT.get(usage, 0.0)
    n = max(1, int(num_loaded_skills))
    fanout = 1.0 / math.sqrt(n)
    cq = min(1.0, max(0.0, float(context_quality)))
    signal_strength = min(1.0, abs(float(residual_z)))
    conf = source_cap * usage_w * fanout * cq * signal_strength
    # Guard floating-point so the cap is exact and the result stays in [0, 1].
    return max(0.0, min(1.0, conf))


@dataclass(frozen=True)
class SkillOutcomeEvent:
    """One outcome observation attributable (weakly) to a skill.

    Fields are the Codex-specified required set. All are persisted verbatim.

    - skill:                  skill name / id (matches SKILL.md frontmatter `name`).
    - content_hash:           sha256 of the SKILL.md raw bytes at observation time.
                              Lets a query distinguish events for the *current*
                              skill content from events for a since-edited version.
    - task_signature:         a serializable descriptor of the task the skill was
                              used on (e.g. the 4-axis TaskSignature dict, or a
                              compact string). Stored opaquely; used for filtering.
    - loaded_skill:           whether the skill was actually loaded into the run.
                              Only loaded_skill=True events contribute to attribution
                              (a skill that was never loaded cannot have caused the
                              outcome).
    - outcome_score:          the task/org outcome score attributed to this event,
                              normalized to roughly [-1, 1] or [0, 1] by the caller.
    - outcome_source:         provenance string, e.g. "org-outcome", "manual",
                              "regression-suite" — lets a future auditor weight or
                              filter by source.
    - attribution_confidence: [0, 1] — how confident we are this outcome is
                              attributable to THIS skill (vs the rest of the org /
                              other loaded skills). Used as the aggregation weight.
    - ts:                     unix epoch seconds at append time.
    - evidence_ref:           an opaque pointer (path / url / run-id) to the raw
                              evidence, for human audit. Never dereferenced here.
    """

    skill: str
    content_hash: str
    task_signature: object
    loaded_skill: bool
    outcome_score: float
    outcome_source: str
    attribution_confidence: float
    ts: float
    evidence_ref: str


class SkillLedger:
    """Append-only JSONL ledger of `SkillOutcomeEvent`s, keyed by file path.

    Read-side aggregation gates on `loaded_skill` (a never-loaded or
    zero-confidence event contributes nothing) and returns, alongside the
    aggregate, the TOTAL CONFIDENCE MASS so callers can gate on confidence-mass
    rather than a raw event count. The aggregate is SHRUNK toward neutral when
    that mass is low. The ledger NEVER prunes, archives, or deletes — it only
    appends and reads.
    """

    # Shrinkage constant `k` in `shrunk = mean * (mass / (mass + k))`. With k=1.0
    # an aggregate at 1.0 unit of confidence-mass is pulled halfway to neutral;
    # large mass leaves the mean essentially untouched. Small + tunable.
    SHRINKAGE_K: float = 1.0

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    # ----------------------------------------------------------------- append
    def append(
        self,
        event: SkillOutcomeEvent | None = None,
        **fields: object,
    ) -> SkillOutcomeEvent:
        """Append one event as a JSON line. Returns the persisted event.

        Two call styles:
          - `append(SkillOutcomeEvent(...))` — pass a fully-built event.
          - `append(skill=..., outcome_score=..., ...)` — keyword construction;
            `ts` defaults to now, and the few non-load-bearing fields default to
            benign values so test seeding stays terse.
        """
        if event is None:
            fields.setdefault("ts", time.time())
            fields.setdefault("loaded_skill", True)
            fields.setdefault("outcome_source", "unspecified")
            fields.setdefault("attribution_confidence", 1.0)
            fields.setdefault("evidence_ref", "")
            fields.setdefault("content_hash", "")
            fields.setdefault("task_signature", None)
            event = SkillOutcomeEvent(**fields)  # type: ignore[arg-type]
        elif fields:
            raise TypeError("pass either an event OR keyword fields, not both")

        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(event), ensure_ascii=False, sort_keys=True)
        # Append mode + single write() of a newline-terminated line is the
        # atomic-append idiom on POSIX for lines below PIPE_BUF; concurrent
        # appenders interleave whole lines, never corrupt one.
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return event

    # ------------------------------------------------------------------ read
    def _read_events(self) -> list[dict]:
        """Read all events as raw dicts. Missing/unreadable file → []. Malformed
        lines are skipped (never raise) so a hand-edited ledger degrades to less
        evidence rather than a crash."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return []
        out: list[dict] = []
        for raw in text.splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
        return out

    def query(
        self,
        skill: str,
        task_signature: object = None,
        *,
        content_hash: str | None = None,
    ) -> tuple[float | None, int, float]:
        """Return `(aggregate_score, evidence_count, total_confidence)` for `skill`.

        Aggregation rules (the heart of the false-reward guard):
          - Only events with matching `skill` AND `loaded_skill=True` count.
          - If `task_signature` is provided (non-None), restrict to events whose
            stored `task_signature` EQUALS it — both sides are canonical strings
            (see `canonical_task_key`), so a skill's score is scoped to the kind
            of task being ranked, not a global average. Events stored under a
            different task (or unscoped legacy events with task_signature=None)
            do not match a real key.
          - If `content_hash` is provided, restrict to events for THAT content
            version (so a since-edited skill isn't credited with the old body's
            outcomes).
          - `total_confidence` = sum of `attribution_confidence` over contributing
            events: the confidence MASS. This is what callers gate on — NOT
            `evidence_count` — because a raw count of tiny-confidence events is
            not strong evidence.
          - aggregate = SHRUNK confidence-weighted mean. The plain weighted mean
            normalizes the weights out (so thin evidence would otherwise read at
            full strength); we then multiply by `mass / (mass + SHRINKAGE_K)` to
            pull a low-mass aggregate toward neutral (0).
          - `evidence_count` = number of contributing events (display only).

        Returns `(None, 0, 0.0)` when there is NO evidence — None means "no
        data", distinct from a real average of 0.0 (mirrors the matcher's
        treatment of outcome_z_score=0.0/null as neutral-not-average). The ranker
        maps a None score to "fall back to signature+content", never to 0.
        """
        weighted_sum = 0.0
        weight_total = 0.0
        count = 0
        for ev in self._read_events():
            # METRIC-LAUNDERING GUARD: exclude SHADOW telemetry by SOURCE, before
            # any other guard. Shadow rows are quarantined observation logs and
            # MUST NEVER feed the causal aggregate the ranker reads — so they are
            # dropped here BY CONSTRUCTION, not merely held back by the mass gate.
            # Excluding the single shadow constant (rather than allowlisting
            # causal sources) means a future legitimate causal source is never
            # silently dropped; this stays a hard, gate-independent exclusion.
            if ev.get("outcome_source") == SHADOW_OUTCOME_SOURCE:
                continue
            if ev.get("skill") != skill:
                continue
            if not ev.get("loaded_skill"):
                continue
            if task_signature is not None and ev.get("task_signature") != task_signature:
                continue
            if content_hash is not None and ev.get("content_hash") != content_hash:
                continue
            try:
                conf = float(ev.get("attribution_confidence", 0.0))
                score = float(ev.get("outcome_score"))
            except (TypeError, ValueError):
                continue
            if conf <= 0.0:
                # Zero/negative confidence is non-evidence: it neither moves the
                # aggregate nor adds to the confidence mass.
                continue
            weighted_sum += conf * score
            weight_total += conf
            count += 1

        if count == 0 or weight_total <= 0.0:
            return (None, 0, 0.0)

        weighted_mean = weighted_sum / weight_total
        # Shrinkage toward neutral. The weighted mean alone is mass-invariant, so
        # thin evidence (small weight_total) would read at full strength; this
        # factor pulls it toward 0 and only approaches 1 as mass grows.
        shrink = weight_total / (weight_total + self.SHRINKAGE_K)
        shrunk = weighted_mean * shrink
        return (shrunk, count, weight_total)

    # ------------------------------------------------------- observe (telemetry)
    def record_observation(
        self,
        *,
        skill: str,
        num_loaded_skills: int,
        residual_z: float,
        outcome_score: float,
        content_hash: str = "",
        task_signature: object = None,
        hashes: dict[str, str] | None = None,
        evidence_ref: str = "",
        usage: str = "surfaced",
    ) -> SkillOutcomeEvent:
        """Append ONE purely-observational outcome event (QUARANTINED telemetry).

        This is the honest observational-attribution path: it records a
        correlation, not a cause. The confidence is computed by
        `attribution_confidence(source="observed", ...)`, so it is HARD-CAPPED at
        0.20 (the observed source cap) — even a clean, high-z, single-skill
        observation can only ever contribute 0.20 of confidence mass.

        Confound context: `hashes` (model/team/repo/prompt/tool fingerprints) is
        stashed under the event's `evidence_ref` payload for later audit, and its
        presence raises `context_quality` to 1.0 (absent => 0.5), per Codex's
        spec that missing confound keys cap context quality.

        A NEGATIVE `outcome_score` lowers the recorded SCORE, never the
        confidence (confidence is computed from |residual_z|, not the sign).

        QUARANTINE CONTRACT: this method ONLY appends. It does not prune,
        archive, promote, or change live ranking, and it is NOT auto-wired into
        hermes. The task_signature is stored in canonical form so a future scoped
        query can match it; until something opts in, these rows are inert.
        """
        context_quality = 1.0 if hashes else 0.5
        conf = attribution_confidence(
            source="observed",
            usage=usage,
            num_loaded_skills=num_loaded_skills,
            context_quality=context_quality,
            residual_z=residual_z,
        )
        # Fold the confound fingerprints into the evidence_ref payload (opaque to
        # query/aggregation, present for human audit). Stay a plain string so the
        # JSONL row schema is unchanged.
        ref = evidence_ref
        if hashes:
            try:
                ref = json.dumps(
                    {"evidence_ref": evidence_ref, "hashes": hashes},
                    sort_keys=True,
                    ensure_ascii=False,
                )
            except (TypeError, ValueError):
                ref = evidence_ref
        stored_sig = (
            None if task_signature is None else canonical_task_key(task_signature)
        )
        return self.append(
            skill=skill,
            content_hash=content_hash,
            task_signature=stored_sig,
            loaded_skill=True,
            outcome_score=float(outcome_score),
            outcome_source=OBSERVED_OUTCOME_SOURCE,
            attribution_confidence=conf,
            evidence_ref=ref,
        )

    # -------------------------------------------------- shadow (quarantined log)
    def record_shadow_observation(
        self,
        *,
        task_signature: object,
        ranker_top1: str,
        loaded_skill: str,
        outcome_score: float | None = None,
        num_loaded_skills: int = 1,
        residual_z: float = 0.0,
        content_hash: str = "",
        evidence_ref: str = "",
    ) -> SkillOutcomeEvent:
        """Append ONE SHADOW-OBSERVATION telemetry event (QUARANTINED).

        Captures, per task, what the B0 ranker WOULD have surfaced (`ranker_top1`)
        vs the skill that was actually loaded (`loaded_skill`), with an optional
        observed `outcome_score`. The point is purely offline drift analysis —
        does the ranker's top pick agree with what got used? — NOT a reward.

        METRIC-LAUNDERING GUARD: the row is stamped with `SHADOW_OUTCOME_SOURCE`,
        which `query()` EXCLUDES BY CONSTRUCTION before any aggregation. So no
        number of shadow events can ever move `rank()`'s output. This is the hard
        separation between shadow telemetry and causal evidence.

        Confidence is computed via the existing cap formula at
        `attribution_confidence(source="observed", usage="surfaced", ...)` — so it
        is tiny (surfaced => 0.05 usage, observed => 0.20 cap; the product is
        always <= 0.20, and far below in practice). It is recorded only for schema
        uniformity / human audit; it is never aggregated, because the source
        exclusion fires first.

        The `skill` field is set to `loaded_skill` (the actually-loaded skill), so
        even a hypothetical query for that skill name would still drop this row by
        source. `ranker_top1` and the None-ness of `outcome_score` are folded into
        a JSON `evidence_ref` payload (the row schema is unchanged; the float
        `outcome_score` field stores 0.0 when None, with None recorded in the
        payload). Append-only; no pruning, no promotion, no auto-wiring.
        """
        conf = attribution_confidence(
            source="observed",
            usage="surfaced",
            num_loaded_skills=num_loaded_skills,
            context_quality=1.0,
            residual_z=residual_z,
        )
        stored_sig = (
            None if task_signature is None else canonical_task_key(task_signature)
        )
        # Fold the shadow-specific fields into the evidence_ref payload, keeping
        # the JSONL row schema identical to every other event. `outcome_score`
        # None-ness is preserved here while the float column stays valid (0.0).
        try:
            ref = json.dumps(
                {
                    "evidence_ref": evidence_ref,
                    "shadow": True,
                    "ranker_top1": ranker_top1,
                    "loaded_skill": loaded_skill,
                    "outcome_score": outcome_score,
                },
                sort_keys=True,
                ensure_ascii=False,
            )
        except (TypeError, ValueError):
            ref = evidence_ref
        return self.append(
            skill=loaded_skill,
            content_hash=content_hash,
            task_signature=stored_sig,
            loaded_skill=True,
            outcome_score=0.0 if outcome_score is None else float(outcome_score),
            outcome_source=SHADOW_OUTCOME_SOURCE,
            attribution_confidence=conf,
            evidence_ref=ref,
        )

    # ----------------------------------------------- ablation (causal evidence)
    def record_ablation_observation(
        self,
        *,
        skill: str,
        task_signature: object,
        paired_delta: float,
        num_loaded_skills: int = 1,
        content_hash: str = "",
        evidence_ref: str = "",
        source: str = "ablation",
    ) -> SkillOutcomeEvent:
        """Append ONE CAUSAL paired-ablation outcome event (the evidence factory).

        Unlike `record_observation` (correlational, source-capped at 0.20) and
        `record_shadow_observation` (quarantined, excluded from ranking), this
        records a CAUSAL delta: `paired_delta = score_with_skill - score_without`
        on the SAME task, so the skill's effect is isolated from confounds. It is
        the ONLY per-skill evidence the confidence-mass gate exists to admit.

        Confidence is computed via the cap formula at
        `attribution_confidence(source=source, usage="used_in_trace", ...)`. The
        `source` selects the cap and DEFAULTS to "ablation" (0.80) — its meaning
        is the `attribution_confidence` source key, NOT the row's stored
        `outcome_source` (always `ABLATION_OUTCOME_SOURCE`). With used_in_trace
        usage (1.0), num_loaded_skills=1 (fanout 1.0), context_quality 1.0, and
        signal_strength=min(1,|delta|), a |delta|>=1 event scores EXACTLY 0.80 —
        the ablation cap. Two such events (mass 1.6) clear the default 1.0 gate.

        SIGN HANDLING: a NEGATIVE `paired_delta` means the skill HURT — that is
        VALID negative evidence. It lowers the recorded SCORE (`outcome_score`),
        NEVER the confidence: confidence comes from `attribution_confidence`,
        which uses |residual_z| (= |delta|), so the magnitude of evidence is
        sign-independent. `residual_z` is set to `paired_delta` so the signal
        strength tracks the delta's magnitude.

        QUARANTINE CONTRACT: this method ONLY appends a causal row. It does not
        prune, archive, promote, auto-select, or otherwise change retention. The
        row IS counted by `query()` (it is not shadow), which is the intended,
        gate-mediated unblock — that is causal evidence informing ranking, not
        auto-selection. The task_signature is stored in canonical form so a
        scoped query matches it.
        """
        conf = attribution_confidence(
            source=source,
            usage="used_in_trace",
            num_loaded_skills=num_loaded_skills,
            context_quality=1.0,
            residual_z=paired_delta,
        )
        return self.append(
            skill=skill,
            content_hash=content_hash,
            task_signature=canonical_task_key(task_signature),
            loaded_skill=True,
            outcome_score=float(paired_delta),
            outcome_source=ABLATION_OUTCOME_SOURCE,
            attribution_confidence=conf,
            evidence_ref=evidence_ref,
        )
