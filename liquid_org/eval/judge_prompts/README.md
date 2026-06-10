# `liquid_org.eval.judge_prompts` — versioned judge prompts

The LLM-as-judge (`liquid_org.eval.judge.judge_diff`) selects its prompt
body from this package. Each `vN.py` exports a single `PROMPT` string
that is the EXACT body sent to the judge model (with `{task_description}`
and `{diff}` substituted by `.format`).

## The contract

**Once a prompt version is shipped AND has a calibration result on file,
its `PROMPT` string is FROZEN.** Any byte-level change — a new few-shot,
a typo fix, a wording tweak, a re-ordered example — REQUIRES a new
version file (`vN+1.py`) plus bumping `LATEST` in `__init__.py`.

Why this is non-negotiable:

1. **Verdict provenance.** Every `raw_outcome.judge_verdict` blob
   records the `prompt_version` that produced it. Editing `vN.py` in
   place silently invalidates every historical verdict that claims to
   be from `vN`. The graphs would say "judged by v2" while the prompt
   body is no longer the v2 that judged them.

2. **Re-calibration is meaningful.** When we re-score a graph under a
   new prompt and compare to the old verdict, the comparison is only
   informative if both prompt bodies are immutable. Mutable prompts =
   irreproducible calibrations.

3. **Backstop for unexpected regressions.** If `v3` calibrates worse
   than `v2` on some dimension, we want to be able to flip `LATEST`
   back to `"v2"` and get IDENTICAL behavior to the v2 era. That only
   works if `v2.PROMPT` is byte-identical to what it was the day v2
   shipped.

## Adding a new version

1. Copy the current `LATEST` to `v<N+1>.py` (preserves provenance —
   the new prompt starts from a known-calibrated body).
2. Make the change. Document WHY in the new file's module docstring
   (what failure mode does the new few-shot target? what new traffic
   class motivated it?).
3. Register it in `__init__.py`'s `_REGISTRY` and bump `LATEST`.
4. Run `scripts/judge_calibration.py` and verify the new version is
   still >=18/20 on the v1 calibration set (gate the regression).
   Extend the calibration set if the new version targets new traffic
   the existing set doesn't cover.
5. Commit calibration results to `judge_calibration_results.json`
   alongside the code change. CHANGELOG entry under `[Unreleased]`.

## Calibration provenance

| version | shipped | calibration                                                 |
|---------|---------|-------------------------------------------------------------|
| `v1`    | v0.8.0  | 20/20 on 7-fake + 13-honest validator/dict-key set (`3ff049b`) |
| `v2`    | v0.8.1  | v1 set: 20/20 retained · 4 recent CLI-flag self-mods: 4/4 REAL |

## Choosing a version

- **Production code** uses `LATEST` (default kwarg on `judge_diff`).
- **Replay / audit** uses the version recorded on the original
  `raw_outcome.judge_verdict.prompt_version`. This is the whole point
  of stamping provenance — you can re-run the original judgment
  exactly, even after the default has moved on.
- **Experiments** explicitly name the version under test
  (`judge_diff(..., prompt_version="v3")`) so the result is
  attributable.
