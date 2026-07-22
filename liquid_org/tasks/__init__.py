"""v1.0 task-generation subpackage.

Per `references/v1.0_design.md`: the v1.0 auto-task-generator
synthesizes REGISTRY entries from a hybrid pipeline:

  Sources (vendored SWE-bench-Lite + GitHub Search)
    -> quality_classifier (LLM)
    -> spec_synthesizer (RawCandidate -> RepoSpec shape)
    -> validate_spec_candidate (sandboxed clone + repro-verify)
    -> REGISTRY (with provenance fields)

This package owns the v1.0 sources + synthesizer + validator
pipeline. The output is a RepoSpec that passes the same v0.9
validators (`liquid_org.real_repo.spec.RepoSpec.__post_init__`)
the hand-curated entries do — so v1.0 and v0.9 specs are
indistinguishable to the dogfood loop.
"""
