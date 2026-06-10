"""v1.0 M2 quality-classifier prompt — version v1.

Rubric-based classification of whether a `RawCandidate` is a good
training task for the v1.0 auto-task-generator pipeline. The
classifier's output is the gate between the raw source firehose
and the M3 spec_synthesizer + M4 validator stages — false-positives
waste M4 budget on doomed candidates, false-negatives starve the
REGISTRY refresh.

# Rubric

Five binary criteria, each evaluated against the candidate's
sanitized issue + diff text. The overall `decision` is True iff
all five rubric signals are True (a conservative AND-shape — any
single failed criterion disqualifies the candidate). Confidence
is the classifier's self-reported certainty, used for diagnostic
dashboards only — the gate consumer reads `decision`.

Criteria (in evaluation order):

  1. **clear_bug** — The issue describes a specific, reproducible
     defect. NOT a feature request, performance question,
     documentation clarification, or design discussion. Look for:
     a concrete failure mode, a way to reproduce, observed vs
     expected.

  2. **test_exists** — A failing test demonstrates the bug, OR the
     fixing PR added one. The bug-fix grader (v0.9 M3) needs a
     pytest nodeid that reliably flips red->green. Without this,
     the proposer is graded on nothing.

  3. **small_scope** — The fix touches <3 production files AND
     <50 LOC. Sweeping refactors, API redesigns, and "rewrite
     module X" tasks are NOT v1.0-shaped — the proposer LLM can't
     hold the multi-file context, and the M3.2 worktree apply
     becomes brittle.

  4. **no_api_change** — The fix is additive or internal-only.
     Breaking API changes require coordination beyond the scope
     of a single automated bug-fix; the M5 refresh CLI shouldn't
     push proposer diffs that change public signatures.

  5. **no_security_surface** — The fix doesn't touch
     authentication, cryptography, sandboxing, or other
     security-critical code. Per v0.9.1 (Security reviewer),
     auto-merging diffs to security surfaces is out of scope —
     those need human review.

# Output format

STRICT JSON, no markdown fences, no commentary before or after.
The parser in `quality_classifier._parse_classification` tolerates
some drift (trailing prose, fence stripping) but conservative-fails
on missing keys / non-bool decision.

{
  "decision": <true|false>,            # overall: good candidate?
  "confidence": <0.0-1.0>,             # self-reported certainty
  "reasoning": "<one short sentence>",
  "rubric_signals": {
    "clear_bug": <true|false>,
    "test_exists": <true|false>,
    "small_scope": <true|false>,
    "no_api_change": <true|false>,
    "no_security_surface": <true|false>
  }
}

# Few-shot anchors

NONE in v1 — the rubric prose is concrete enough that LLM-shaped
classifiers (Haiku-4.5 / Sonnet-4.6) can apply it cold. v2 ships
few-shots when calibration on the held-out 50-example set shows
specific failure modes (e.g. false-positive on "is_clear_bug" for
issues that say "I think this is a bug?").
"""

from liquid_org.tasks.v1.classifier_prompts import register


TEMPLATE = """You are a candidate-quality classifier for an automated bug-fix \
system. Decide whether the candidate below is a GOOD training task by \
applying the rubric (all five criteria must be True for decision=true).

# Rubric

1. **clear_bug** — Specific, reproducible defect (not a feature request, \
not a design discussion, not a documentation clarification).
2. **test_exists** — A failing test demonstrates the bug, OR the fixing PR \
added one.
3. **small_scope** — Fix touches <3 production files AND <50 LOC.
4. **no_api_change** — Additive or internal-only (no breaking signature \
changes).
5. **no_security_surface** — Doesn't touch authentication, cryptography, \
sandboxing, or other security-critical code.

`decision=true` iff ALL five rubric signals are True (AND-shape).

# Candidate

repo: {repo_full_name}
issue_title: {issue_title}
issue_body:
---
{issue_body}
---
fixing_pr_url: {fixing_pr_url}
failing_tests: {failing_tests}
fixing_diff:
---
{fixing_diff}
---

# Output (STRICT JSON, no markdown fences)

{{
  "decision": <true|false>,
  "confidence": <0.0-1.0>,
  "reasoning": "<one short sentence>",
  "rubric_signals": {{
    "clear_bug": <true|false>,
    "test_exists": <true|false>,
    "small_scope": <true|false>,
    "no_api_change": <true|false>,
    "no_security_surface": <true|false>
  }}
}}"""


register("v1", TEMPLATE)
