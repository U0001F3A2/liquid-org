"""v1.2-m1.3 — Generate (task, curated_team, random_team) pairs
for user judgment (independence-eval signal iii).

This script provides an independent human-judgment check for curated
and random team choices. It
generates a markdown ballot — for each task, two candidate teams
side-by-side (one curated, one random baseline, ORDER SHUFFLED PER
ROW so the user doesn't pattern-match on position). The user picks
"team A" or "team B" for each row; we tally how often they pick the
curated team.

Why shuffled order: if the curated team is always "team A", the
user's intuitive bias toward the first option becomes an
unmeasured confound. Per-row shuffling makes the ordering
position-balanced over the ballot.

Output: a Markdown ballot with N tasks,
each presenting two teams. The user fills in their choice + a
short note. Re-run with a different `--seed` to refresh the
ballot. Once filled, the user can either send the file back to me
for tallying, or use the side `--score-fill <file>` mode to
compute the curated-preferred rate locally.

Run:
  uv run python scripts/v1_2_judgment_sample.py --seed 42 --n 12
  uv run python scripts/v1_2_judgment_sample.py --score-fill \\
      liquid_artifacts/v1_2_user_judgment_sample.md
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from liquid_org.composition.ablation import (
    CuratedTaskMapping,
    random_extraction,
)
from liquid_org.composition.extractor import ExtractionResult, extract_subteam
from liquid_org.orgs.companies import SEED_COMPANY_TEMPLATES, template_by_name
from liquid_org.talents.seeds import SEED_TALENTS

# Re-use the canonical mappings the ablation demo declared so the
# ballot stays in sync with what the system actually claims to
# extract well.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v1_2_ablation_demo import CURATED_MAPPINGS  # noqa: E402


def _format_team(result: ExtractionResult) -> str:
    """Compact human-readable team block — no template name in it
    (that would leak the answer to the human judge)."""
    lines = [
        f"  - {len(result.topology.slots)} slots, "
        f"{len(result.topology.edges)} edges",
        "  - roles + talents:",
    ]
    for slot in result.topology.slots:
        talent = result.members[slot.label]
        lines.append(
            f"      {slot.label:30s} -> {talent['id']} "
            f"(model: {talent.get('model_preference', '?')})"
        )
    if result.topology.edges:
        lines.append("  - edges:")
        for edge in result.topology.edges:
            lines.append(
                f"      {edge.src:30s} --{edge.pattern:10s}--> {edge.dst}"
            )
    return "\n".join(lines)


def _pick_curated(
    m: CuratedTaskMapping, pool: list
) -> ExtractionResult | None:
    tmpl = template_by_name(m.template_name)
    if tmpl is None:
        return None
    return extract_subteam(tmpl, task_type=m.task_type, pool=pool)


def _team_signature(result: ExtractionResult) -> tuple:
    """Identity used to detect "Team A is the same as Team B" rows
    — bug from v1.2-m1.3 first ballot where random_template_hint
    could (and did) collide with curated, producing an unfillable
    'they are the fucking same' row."""
    return (
        result.template_name,
        result.task_type,
        tuple(sorted(s.label for s in result.topology.slots)),
        tuple(sorted(t["id"] for t in result.members.values())),
    )


def generate_ballot(seed: int | None, n: int, output: Path) -> int:
    rng = random.Random(seed) if seed is not None else random.Random()
    pool = list(SEED_TALENTS)
    templates = list(SEED_COMPANY_TEMPLATES)

    base = list(CURATED_MAPPINGS)
    # NO TASK REPEATS. Cap n at len(base) — running each curated
    # task twice produces correlated rows (the user makes the same
    # call both times) which biases the curated-pref rate estimator.
    n = min(n, len(base))
    rng.shuffle(base)
    chosen = base[:n]

    rows_md: list[str] = []
    answer_key: list[tuple[str, str]] = []  # (task_id, which_is_curated_A_or_B)
    # v1.2-m1.5 bugfix: previously used the outer loop index for body
    # labels (`## Row {i:02d}`) but a separate enumerate(answer_key,
    # start=1) for the answer key, so skipped-due-to-collision rows
    # caused body row numbers (1..14) to drift from key row numbers
    # (1..13). Now we use a single emitted_index that ticks only on
    # successful emission, so both stay in lockstep.
    emitted_index = 0

    for mapping in chosen:
        curated = _pick_curated(mapping, pool)
        if curated is None:
            continue
        curated_sig = _team_signature(curated)

        # Collision-resistant random pick: re-roll up to 20x if the
        # random team has the SAME signature as curated. Without
        # this the ballot can show two literally-identical teams
        # which is both useless data + visibly broken to the user.
        random_team: ExtractionResult | None = None
        for _ in range(20):
            candidate = random_extraction(
                templates, pool, rng, mode="random_template_hint"
            )
            if candidate is None:
                continue
            if _team_signature(candidate) == curated_sig:
                continue
            random_team = candidate
            break
        if random_team is None:
            # All 20 retries collided or returned None. Skip this row
            # rather than emit a degenerate one.
            continue

        # Shuffle which one is "A" vs "B" per row.
        order = rng.choice(["curated_first", "random_first"])
        team_a, team_b, curated_letter = (
            (curated, random_team, "A")
            if order == "curated_first"
            else (random_team, curated, "B")
        )
        emitted_index += 1
        answer_key.append((mapping.task_id, curated_letter))
        rows_md.append(
            f"## Row {emitted_index:02d} — task: `{mapping.task_id}`\n\n"
            f"**Task:** {mapping.task_description}\n\n"
            f"### Team A\n{_format_team(team_a)}\n\n"
            f"### Team B\n{_format_team(team_b)}\n\n"
            f"**Your pick (A/B):** _______\n\n"
            f"**Your reasoning (1 line):** _______\n\n"
            f"---\n"
        )

    if not rows_md:
        print("No rows generated — check the mappings registry.", file=sys.stderr)
        return 2

    answer_lines = "\n".join(
        f"- Row {i:02d} ({tid}): curated was **{letter}**"
        for i, (tid, letter) in enumerate(answer_key, start=1)
    )

    header = (
        f"# v1.2 user-judgment ballot — independence-eval signal iii\n\n"
        f"Generated with seed={seed}, n={n}, template_pop="
        f"{len(templates)}.\n\n"
        f"**How to fill:** for each row below, two candidate teams "
        f"(A and B) are presented for the same task. Read both, pick "
        f"the one you'd actually assign to that task, and write A or B "
        f"on the 'Your pick' line. A short reasoning line keeps you "
        f"honest about WHY you picked it.\n\n"
        f"**Why this matters:** one of the two teams is what the "
        f"curated `extraction_hint` produces; the other is a random "
        f"baseline drawn from the same template population. If you "
        f"can't tell curated from random above chance, the hand-"
        f"curated `extraction_hints` are NOT carrying signal — they're "
        f"a placebo. The answer key at the bottom (don't peek!) lets "
        f"us score the rate.\n\n"
        f"---\n\n"
    )
    footer = (
        f"\n\n"
        f"---\n\n"
        f"## Answer key — DO NOT READ before filling\n\n"
        f"{answer_lines}\n\n"
        f"## Scoring\n\n"
        f"Hits (you picked curated) / total = curated-pref rate.\n\n"
        f"- > 0.65 with N>=10 → curation carries clear signal\n"
        f"- 0.45-0.65 → curation indistinguishable from random; "
        f"system needs richer signal source (likely an LLM picker)\n"
        f"- < 0.45 → curated is WORSE than random; investigate "
        f"talent_id_hint quality + ExtractionHint role choices\n"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(header + "\n".join(rows_md) + footer)
    print(f"Wrote {len(rows_md)}-row ballot to {output}.")
    print(
        "Read the ballot (don't peek at the answer key) and fill in "
        "A or B per row. Reply when done — I'll tally."
    )
    return 0


def score_filled(path: Path) -> int:
    """Parse a filled ballot. Tally curated-preference rate.

    Each filled row should have 'Your pick (A/B): X' for some
    X ∈ {A, B}. We compare to the answer key at the bottom of
    the file."""
    text = path.read_text()
    # Pull picks
    picks: dict[int, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("**Your pick (A/B):**"):
            continue
        val = line.split("**Your pick (A/B):**", 1)[1].strip()
        val = val.replace("_", "").strip().upper()
        if val in ("A", "B"):
            picks[len(picks) + 1] = val
    # Pull answer key
    key: dict[int, str] = {}
    for line in text.splitlines():
        if line.startswith("- Row "):
            parts = line.split("curated was **")
            if len(parts) == 2:
                row_num = int(line.split(" ")[2].rstrip("("))
                letter = parts[1].split("*")[0]
                key[row_num] = letter
    if not picks:
        print("No picks found in ballot. Did you fill it in?", file=sys.stderr)
        return 1
    hits = sum(
        1 for i, p in picks.items() if i in key and p == key[i]
    )
    rate = hits / len(picks) if picks else 0.0
    print(f"Picks: {len(picks)} / Total rows in key: {len(key)}")
    print(f"Hits (picked curated): {hits}")
    print(f"Curated-pref rate: {rate:.2%}")
    if rate > 0.65:
        verdict = "curation carries clear signal"
    elif rate >= 0.45:
        verdict = "curation indistinguishable from random — investigate"
    else:
        verdict = "curated is WORSE than random — investigate"
    print(f"Verdict: {verdict}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("liquid_artifacts/v1_2_user_judgment_sample.md"),
    )
    parser.add_argument(
        "--score-fill",
        type=Path,
        default=None,
        help="Score a previously-filled ballot at this path",
    )
    args = parser.parse_args()
    if args.score_fill is not None:
        return score_filled(args.score_fill)
    return generate_ballot(args.seed, args.n, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
