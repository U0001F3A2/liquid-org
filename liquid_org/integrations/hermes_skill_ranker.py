"""hermes-agent skill RANKING ADAPTER (B0) — read-only, preview/report only.

hermes stores skills as `~/.hermes/skills/**/SKILL.md` (YAML frontmatter:
`name`, `description`; + markdown body) and ranks them by a DUMB alphabetical
list, GCing by an inactivity timestamp — no scoring, no reward signal.

This adapter gives hermes the SCORED RETRIEVAL its curator lacks, by REUSING
liquid-org's existing primitives instead of reinventing similarity:

  - `match_signature` (composition.matcher) for the signature-similarity axis,
    fed a `TaskSignature` inferred from the task and a per-skill candidate
    signature parsed/derived from the SKILL.md frontmatter.
  - A cheap lexical token-Jaccard for the content-similarity axis (the same
    "FTS-style" lexical-narrowing idea as store.fts_index, kept dependency-free
    and offline so the adapter never needs an API key for the content axis).
  - `SkillLedger` for the OPTIONAL per-skill outcome axis.

CODEX GUARDRAILS enforced here (the point of B0):
  - SEPARATE RANKING FROM RETENTION: this module contains ZERO
    prune/archive/delete/retention logic. It ranks and reports ONLY.
  - READ-ONLY on the skills dir: it only `open(...).read()`s files; it never
    writes, moves, or deletes anything under `skills_dir`.
  - GUARD AGAINST FALSE REWARD AUTHORITY: the per-skill outcome score enters
    the combined score ONLY when the ledger's TOTAL CONFIDENCE MASS for THIS
    task clears `min_effective_evidence` (sum of attribution_confidence, default
    1.0) — NOT a raw event count, which a flood of tiny-confidence events would
    trivially clear. Below that mass the ranking falls back to signature+content
    similarity and breaks ties ALPHABETICALLY by name. A confidence-weighted MEAN
    is mass-invariant (weights normalize out), so thinness is handled by this
    mass gate PLUS the ledger's shrink-toward-neutral, not by the mean itself.
    Outcome events are also TASK-SCOPED: only events stored under this task's
    canonical signature contribute.
  - SKIP STALE/MISSING gracefully: an unreadable / missing / malformed SKILL.md
    is skipped with a warning, never raised.
"""

from __future__ import annotations

import hashlib
import logging
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from liquid_org.composition.matcher import (
    MatchedGraph,
    OrgGraphCandidate,
    match_signature,
)
from liquid_org.composition.signature import (
    TaskSignature,
    _VALID_DECISION_DEPTH,
    _VALID_OUTPUT_MODALITY,
    extract_signature,
)
from liquid_org.integrations.skill_ledger import SkillLedger, canonical_task_key

logger = logging.getLogger(__name__)

# Default hermes skills location. Resolved lazily (not at import) so tests
# never accidentally touch the real ~/.hermes.
DEFAULT_SKILLS_DIR = Path("~/.hermes/skills")

# Signature-extraction function contract: (task_str, *, client=None) -> TaskSignature.
SignatureFn = Callable[..., TaskSignature]

_FRONTMATTER_RE = re.compile(r"^---\s*\n(?:(.*?)\n)?---\s*\n?(.*)\Z", re.DOTALL)
_KV_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


# ---------------------------------------------------------------------------
# Parsed-skill + ranked-skill records
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SkillEntry:
    """A parsed SKILL.md (read-only view)."""

    name: str
    path: Path
    description: str
    body: str
    content_hash: str
    # Optional frontmatter-supplied axes (rare); fall through to the task's axes.
    decision_depth: str | None = None
    output_modality: str | None = None


@dataclass(frozen=True)
class RankedSkill:
    """One entry in the ranking output."""

    name: str
    path: Path
    signature_match_score: float
    content_similarity: float
    skill_success_score: float | None  # None == no/insufficient evidence (not 0.0)
    evidence_count: int
    combined_score: float
    # Debug/preview provenance.
    used_outcome: bool = False
    reasoning: str = ""


# ---------------------------------------------------------------------------
# Parsing helpers (read-only)
# ---------------------------------------------------------------------------
def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Split a SKILL.md into (frontmatter_dict, body).

    Prefers `yaml.safe_load` if PyYAML is importable; otherwise falls back to a
    tiny `key: value` line parser (no new dependency). Returns ({}, full_text)
    when there is no leading `---` block.
    """
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    raw_fm, body = (m.group(1) or ""), m.group(2)

    fm: dict[str, str] = {}
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(raw_fm)
        if isinstance(loaded, dict):
            fm = {str(k): "" if v is None else str(v) for k, v in loaded.items()}
            return fm, body
    except Exception:
        # PyYAML missing or frontmatter not valid YAML — fall through to the
        # minimal line parser. Never raise on a malformed block.
        pass

    for line in raw_fm.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        kv = _KV_RE.match(line)
        if kv:
            fm[kv.group(1)] = kv.group(2).strip().strip("'\"")
    return fm, body


def parse_skill_file(path: Path) -> SkillEntry | None:
    """Parse one SKILL.md into a `SkillEntry`, READ-ONLY.

    Returns None (and warns) for a missing / unreadable / contentless file —
    the caller skips it (Codex guardrail: skip stale/missing gracefully, never
    crash). `content_hash` is sha256 of the raw bytes, used to key the ledger to
    a specific content version.
    """
    try:
        raw_bytes = path.read_bytes()
    except (OSError, ValueError) as exc:
        warnings.warn(f"hermes skill skipped (unreadable): {path}: {exc}", stacklevel=2)
        return None

    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        warnings.warn(f"hermes skill skipped (not utf-8): {path}: {exc}", stacklevel=2)
        return None

    fm, body = _parse_frontmatter(text)
    # `name` falls back to the parent directory name (hermes lays skills out as
    # <skill-name>/SKILL.md), then to the file stem — a missing frontmatter
    # `name` should not drop the skill, just degrade its label.
    name = (fm.get("name") or "").strip()
    if not name:
        name = path.parent.name or path.stem
    description = (fm.get("description") or "").strip()

    depth = (fm.get("decision_depth") or "").strip() or None
    if depth is not None and depth not in _VALID_DECISION_DEPTH:
        depth = None
    modality = (fm.get("output_modality") or "").strip() or None
    if modality is not None and modality not in _VALID_OUTPUT_MODALITY:
        modality = None

    if not description and not body.strip():
        warnings.warn(f"hermes skill skipped (empty): {path}", stacklevel=2)
        return None

    return SkillEntry(
        name=name,
        path=path,
        description=description,
        body=body,
        content_hash=content_hash,
        decision_depth=depth,
        output_modality=modality,
    )


def _tokenize(text: str) -> set[str]:
    """Lowercased alphanumeric/underscore token SET (for Jaccard). Mirrors the
    fts_index tokenization spirit (ASCII alnum + underscore) without depending on
    SQLite — content similarity must work fully offline."""
    return {t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) > 1}


def _content_similarity(task: str, entry: SkillEntry) -> float:
    """Cheap lexical token-Jaccard between the task text and the skill's
    description+body. Range [0, 1]. Deterministic and offline — the content axis
    never needs an API key, so the acceptance criteria run without a network."""
    task_tokens = _tokenize(task)
    skill_tokens = _tokenize(f"{entry.description}\n{entry.body}")
    if not task_tokens or not skill_tokens:
        return 0.0
    inter = task_tokens & skill_tokens
    union = task_tokens | skill_tokens
    return len(inter) / len(union) if union else 0.0


def _skill_candidate(entry: SkillEntry, task_sig: TaskSignature) -> OrgGraphCandidate:
    """Build a matcher candidate for a skill WITHOUT an LLM call per skill.

    The skill's `embedding` is its description (or name), so `match_signature`
    scores on embedding/tool overlap. `decision_depth`/`output_modality` default
    to the TASK's own axes unless the frontmatter supplied them — so a skill
    without declared axes is scored on embedding semantics, not penalized for a
    missing axis it never claimed. `outcome_z_score` is left None: per-skill
    outcome belongs to the ledger axis, and None (not 0.0) is the matcher's
    "no data == neutral" sentinel (matcher.py:81)."""
    cand_sig = TaskSignature(
        embedding=entry.description or entry.name,
        tool_requirements=task_sig.get("tool_requirements", []),
        decision_depth=entry.decision_depth or task_sig["decision_depth"],
        output_modality=entry.output_modality or task_sig["output_modality"],
    )
    return OrgGraphCandidate(
        graph_id=entry.name,
        signature=cand_sig,
        outcome_z_score=None,
    )


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------
@dataclass
class HermesSkillRanker:
    """Read-only scored-retrieval adapter over a hermes skills directory.

    All LLM-touching collaborators are injectable so the acceptance criteria run
    deterministically and offline:
      - `signature_fn`:  infers a TaskSignature from the task string
                         (default `extract_signature`).
      - `match_client`:  the LLMCaller passed to `match_signature`
                         (default None -> matcher uses AnthropicCaller).

    Weights blend signature_match_score, content_similarity, and (above
    threshold) skill_success_score. ZERO retention logic lives here.
    """

    skills_dir: Path = field(default_factory=lambda: DEFAULT_SKILLS_DIR)
    ledger: SkillLedger | None = None
    # Raw-count threshold — kept for DISPLAY only (the `*` flag / report); the
    # real gate is `min_effective_evidence` below.
    min_evidence: int = 3
    # Confidence-MASS gate: the outcome axis enters the combined score only when
    # the ledger's total attribution_confidence for THIS task >= this value. A
    # mass (not count) threshold so many tiny-confidence events cannot activate
    # the blend.
    min_effective_evidence: float = 1.0
    # Blend weights for the no-outcome (fallback) score.
    w_signature: float = 0.6
    w_content: float = 0.4
    # How much the outcome axis can shift the combined score, once it qualifies.
    w_outcome: float = 0.5
    signature_fn: SignatureFn = extract_signature
    match_client: object | None = None

    def __post_init__(self) -> None:
        self.skills_dir = Path(self.skills_dir).expanduser()

    # ---------------------------------------------------------------- scan
    def scan_skills(self) -> list[SkillEntry]:
        """Discover and parse every `SKILL.md` under `skills_dir`, READ-ONLY.

        Missing dir -> [] (warn). Unreadable/empty/stale SKILL.md files are
        skipped (never raise). Results are sorted by name for a stable base
        order (the alphabetical baseline the ranker must beat)."""
        root = self.skills_dir
        if not root.exists():
            warnings.warn(f"hermes skills_dir does not exist: {root}", stacklevel=2)
            return []

        entries: list[SkillEntry] = []
        for skill_path in sorted(root.rglob("SKILL.md")):
            entry = parse_skill_file(skill_path)
            if entry is not None:
                entries.append(entry)
        entries.sort(key=lambda e: e.name.lower())
        return entries

    # --------------------------------------------------------------- rank
    def rank(self, task: str, *, k: int | None = None) -> list[RankedSkill]:
        """Return skills ranked for `task`. Preview/report ONLY — no retention.

        Pipeline:
          1. scan_skills() (read-only).
          2. Infer the task TaskSignature via `signature_fn`.
          3. signature_match_score: one `match_signature` call over all skill
             candidates (REUSE — not reinvented).
          4. content_similarity: offline token-Jaccard.
          5. skill_success_score: TASK-SCOPED ledger query; enters
             combined_score ONLY when total confidence mass >=
             min_effective_evidence (false-reward guard).
          6. Sort by combined_score desc, ties broken ALPHABETICALLY by name.
        """
        entries = self.scan_skills()
        if not entries:
            return []

        task_sig = self.signature_fn(task, client=self.match_client)
        # Canonical string key for the CURRENT task — the scoped form events are
        # stored under. Passed to ledger.query so only events for THIS task
        # contribute (BUG 1 fix: previously task_signature=None leaked outcomes
        # from every task into this task's score).
        task_key = canonical_task_key(task_sig)

        # One matcher call for the signature axis over all candidates (reuse).
        candidates = [_skill_candidate(e, task_sig) for e in entries]
        matched: list[MatchedGraph] = match_signature(
            task_sig,
            candidates,
            k=len(candidates),
            client=self.match_client,
        )
        sig_scores = {m.graph_id: m.score for m in matched}
        sig_reasoning = {m.graph_id: m.reasoning for m in matched}

        ranked: list[RankedSkill] = []
        for entry in entries:
            sig_score = float(sig_scores.get(entry.name, 0.0))
            content_sim = _content_similarity(task, entry)

            success_score: float | None = None
            evidence_count = 0
            total_conf = 0.0
            if self.ledger is not None:
                success_score, evidence_count, total_conf = self.ledger.query(
                    entry.name,
                    task_signature=task_key,
                    content_hash=entry.content_hash,
                )

            # Base (fallback) score: signature + content only. This is exactly
            # the ranking used below the evidence threshold.
            base = self.w_signature * sig_score + self.w_content * content_sim

            # Gate on confidence MASS, not raw count (BUG 2 fix). A confidence-
            # weighted mean is mass-invariant, so a raw count of tiny-confidence
            # events would otherwise activate the blend at full strength; gating
            # on summed confidence (and the ledger's shrink-toward-neutral)
            # ensures thin evidence neither activates nor dominates.
            used_outcome = (
                success_score is not None
                and total_conf >= self.min_effective_evidence
            )
            if used_outcome:
                # Outcome qualifies on confidence mass. success_score is already
                # SHRUNK toward neutral by the ledger when mass is modest, so it
                # cannot overshoot what the evidence supports.
                combined = (1.0 - self.w_outcome) * base + self.w_outcome * success_score
            else:
                # Below threshold (or no ledger): outcome does NOT enter the
                # score at all. Pure signature+content fallback.
                combined = base

            ranked.append(
                RankedSkill(
                    name=entry.name,
                    path=entry.path,
                    signature_match_score=sig_score,
                    content_similarity=content_sim,
                    skill_success_score=success_score,
                    evidence_count=evidence_count,
                    combined_score=combined,
                    used_outcome=used_outcome,
                    reasoning=sig_reasoning.get(entry.name, ""),
                )
            )

        # Sort: combined_score DESC, ties ALPHABETICALLY by name (guardrail).
        ranked.sort(key=lambda r: (-r.combined_score, r.name.lower()))
        if k is not None:
            ranked = ranked[:k]
        return ranked

    # ------------------------------------------------------------- report
    def report(self, task: str, *, k: int | None = None) -> str:
        """Render the ranking as a human-readable preview string.

        PREVIEW/REPORT ONLY — surfaces signature_match_score,
        skill_success_score, and evidence_count. It does NOT change any
        archive/prune/retention behavior; ranking is SEPARATE from retention.
        """
        ranked = self.rank(task, k=k)
        if not ranked:
            return f"(no hermes skills found under {self.skills_dir})"

        lines = [
            f"hermes skill ranking for task: {task!r}",
            f"  skills_dir={self.skills_dir}  min_evidence={self.min_evidence}",
            "  (preview only — no retention/prune/archive performed)",
            "",
            f"  {'rank':>4}  {'sig':>5}  {'cont':>5}  {'succ':>6}  "
            f"{'evid':>4}  {'comb':>6}  name",
        ]
        for i, r in enumerate(ranked, 1):
            succ = "  -  " if r.skill_success_score is None else f"{r.skill_success_score:+.2f}"
            flag = "*" if r.used_outcome else " "
            lines.append(
                f"  {i:>4}  {r.signature_match_score:>5.2f}  "
                f"{r.content_similarity:>5.2f}  {succ:>6}{flag} "
                f"{r.evidence_count:>4}  {r.combined_score:>6.3f}  {r.name}"
            )
        lines.append("")
        lines.append(
            "  * = outcome score qualified "
            f"(confidence mass >= min_effective_evidence={self.min_effective_evidence})"
        )
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tiny CLI (preview only)
# ---------------------------------------------------------------------------
def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="hermes_skill_ranker",
        description="Read-only scored ranking of hermes skills for a task "
        "(preview only — never prunes/archives/deletes).",
    )
    parser.add_argument("task", help="the task description to rank skills for")
    parser.add_argument(
        "--skills-dir",
        default=str(DEFAULT_SKILLS_DIR),
        help="hermes skills dir (default: ~/.hermes/skills)",
    )
    parser.add_argument(
        "--ledger",
        default=None,
        help="optional path to a JSONL skill-outcome ledger",
    )
    parser.add_argument("--min-evidence", type=int, default=3)
    parser.add_argument("--top", type=int, default=None, help="limit to top-K")
    args = parser.parse_args(argv)

    ledger = SkillLedger(args.ledger) if args.ledger else None
    ranker = HermesSkillRanker(
        skills_dir=Path(args.skills_dir),
        ledger=ledger,
        min_evidence=args.min_evidence,
    )
    print(ranker.report(args.task, k=args.top))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
