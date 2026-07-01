"""Real hermes oneshot runner with per-run SKILL TOGGLING — the injection
mechanism the ablation harness (skill_ablation) needs to compare a task run
with a target skill PRESENT vs ABSENT.

Why config-toggle, not ``hermes -z --skills``: hermes's ``run_oneshot`` has no
``skills`` parameter and the ``-z`` dispatch never threads ``args.skills``
through (hermes_cli/main.py / oneshot.py), so the CLI flag is a no-op for
oneshot. Patching that would fork NousResearch's repo. Instead we use the
SUPPORTED config seam: hermes filters discovery by ``name in skills.disabled``
(agent/skill_commands.py:387, agent/skill_utils.py:get_disabled_skill_names),
so adding a skill's NAME to ``skills.disabled`` in ``~/.hermes/config.yaml``
makes hermes not discover it — for builtin OR external skills, by name. We
temp-edit that one key and ALWAYS restore the original file.

UNSANDBOXED: this runs the external hermes agent. Keep it behind the same
opt-in the benchmark uses and run only in a trusted environment.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Iterable

_OPT_IN = "LIQUID_BENCHMARK_ALLOW_HERMES"
DEFAULT_HERMES_HOME = Path(os.environ.get("HERMES_HOME", "~/.hermes")).expanduser()
# Resolve `hermes` on PATH by default; override with HERMES_BIN for a venv-local
# install (no hardcoded, environment-specific paths).
DEFAULT_HERMES_BIN = Path(os.environ.get("HERMES_BIN", "hermes")).expanduser()


def _load_yaml(text: str) -> dict:
    import yaml  # local import: yaml is a benchmark-time dep, not core

    data = yaml.safe_load(text) if text.strip() else {}
    return data if isinstance(data, dict) else {}


def run_hermes_with_skill(
    task: str,
    *,
    disable: Iterable[str] = (),
    model: str = "gpt-5.5",
    hermes_home: Path = DEFAULT_HERMES_HOME,
    hermes_bin: Path = DEFAULT_HERMES_BIN,
    timeout: int = 300,
    cwd: str | None = None,
    _runner=subprocess.run,
) -> str:
    """Run ``hermes -z task`` with the named skills DISABLED; return stdout.

    ``disable`` is the set of skill NAMES made unavailable for this run (the
    rest of the config — auth, model, external_dirs — is untouched). The
    original ``config.yaml`` is always restored, even on error/timeout.

    ``_runner`` is injectable so the config-toggle/restore logic is unit-testable
    without spawning the real agent (tests pass a fake that records argv + env).
    """
    if os.environ.get(_OPT_IN) != "1":
        raise RuntimeError(
            f"run_hermes_with_skill runs the external hermes agent UNSANDBOXED; "
            f"set {_OPT_IN}=1 to opt in, in a trusted environment only."
        )
    cfg_path = Path(hermes_home) / "config.yaml"
    original = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else None
    cfg = _load_yaml(original or "")
    cfg.setdefault("skills", {})
    if not isinstance(cfg["skills"], dict):
        cfg["skills"] = {}
    cfg["skills"]["disabled"] = sorted(set(disable))
    if model:
        cfg["model"] = model

    import yaml

    try:
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        env = {**os.environ, "HERMES_HOME": str(hermes_home)}
        proc = _runner(
            [str(hermes_bin), "-z", task],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=env,
        )
        return proc.stdout
    finally:
        # ALWAYS restore the user's config exactly as it was.
        if original is not None:
            cfg_path.write_text(original, encoding="utf-8")
        elif cfg_path.exists():
            cfg_path.unlink()


def make_pair_runner(skill_name: str, **kw):
    """Adapter for skill_ablation: returns ``runner(task, skill)`` where
    ``skill==skill_name`` runs with it PRESENT and ``skill is None`` runs with
    ``skill_name`` DISABLED (the absent arm of the pair)."""
    def _runner(task: str, skill: str | None) -> str:
        disable = () if skill == skill_name else (skill_name,)
        return run_hermes_with_skill(task, disable=disable, **kw)
    return _runner
