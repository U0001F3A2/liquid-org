"""Guard: script paths referenced inside scripts/ must exist.

Regression for 13a57c7 (v1.4-m1 housekeeping), which deleted
`scripts/calibrate_tasks.py` while `scripts/tools/dogfood_calibrated.py`
and `scripts/self_evolve_loop.py` still hard-depended on its output —
recalibration was impossible until the 2026-06-12 restore, and no test
caught it because (same bug class as v1.4-m9.1's REPO_ROOT breakage)
nothing exercised the reference.

Scope is deliberately scripts/**/*.py only: every `scripts/...py`
string there is an operational reference (run instruction, error
message pointing the operator at a producer, docstring cross-link).
References elsewhere are NOT covered on purpose — judge prompt
versions (liquid_org/eval/judge_prompts/v*.py) embed frozen few-shot
example diffs that mention script paths, and schema/tasks modules
mention explicitly-future scripts; flagging those would force edits
to replay-frozen prompt text.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

_TRUE_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPT_REF = re.compile(r"scripts/[A-Za-z0-9_/]+\.py")


def test_referenced_script_paths_exist():
    missing: dict[str, list[str]] = {}
    for src in (_TRUE_REPO_ROOT / "scripts").rglob("*.py"):
        for ref in sorted(
            set(_SCRIPT_REF.findall(src.read_text(encoding="utf-8")))
        ):
            if not (_TRUE_REPO_ROOT / ref).is_file():
                missing.setdefault(ref, []).append(
                    str(src.relative_to(_TRUE_REPO_ROOT))
                )
    assert not missing, (
        f"dangling script references (deleted/moved a script that other "
        f"scripts still point operators at?): {missing}"
    )


def test_calibrate_tasks_importable_and_band_matches_methodology():
    """The consumers' error messages point operators at this exact
    script, and self_evolve_loop's quorum logic interprets its JSON —
    so it must import cleanly (this also exercises its cross-import of
    CANDIDATE_TASKS from scripts/tools/run_multi_trial.py) and keep the
    pre-registered [30%, 70%] variance band from
    references/EVAL_METHODOLOGY.md.
    """
    if str(_TRUE_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_TRUE_REPO_ROOT))
    module = importlib.import_module("scripts.calibrate_tasks")
    assert module.VARIANCE_BAND_LO == 0.30
    assert module.VARIANCE_BAND_HI == 0.70
    assert callable(module.main)
