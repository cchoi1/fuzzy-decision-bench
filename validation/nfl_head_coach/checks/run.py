"""NFL held-out calibration checks: 6 comparison checks and 7 outcome checks.

    python -m validation.nfl_head_coach.checks.run plan                 # cost estimate, no API calls
    python -m validation.nfl_head_coach.checks.run run --out DIR        # paid: one dynamics call per case
    python -m validation.nfl_head_coach.checks.run score --predictions DIR

`cases/` holds the 45 held-out cases on synthetic team states: 12 comparison cases (6 pairs that
differ in one decision or condition), 5 outcome cases (7 bounds) and 28 action-coverage cases
with no expected result. Each case is a full team state, a season and one offseason plan; the
environment simulates one season from it.

Three revisions are applied when the cases load: in the compete-vs-soft-tank
and loaded-vs-stripped pairs neither arm prepays a signing, a trade or a staff change, and the
compete-vs-soft-tank check asks for exactly two more wins. Older action syntax is translated
without changing any chosen move. The free-agent class comparison is not a dynamics call: it rolls
the engine's acquisition helper on 100 shared roll values for each class. Two coverage cases (an
unaffordable elite trade push and an extension with no contract length) are rejected by the
action validator and never run, so 41 cases are simulated.

Beyond the 13 checks, the report shows what each coverage action does to the common average team
and the firing check over every simulated season (fired after at most 4 wins, kept after 7 or more).
"""
from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
ENV = "nfl_head_coach"
MODEL, PROMPT, SEED = "gpt-5.5", "main.md", 42
# Measured on earlier replays (280 gpt-5.5 seasons, $14.87); one case is one season.
USD_PER_CALL = 0.053

TANK = "compete_beats_tank_elite_qb"
WINDOW = "window_converts_to_title_odds"
FREE_AGENCY = "fa_class_quality_matters"
RANK = {name: i for i, name in enumerate(("missed", "wc_loss", "div_loss", "conf_loss", "reached_sb"))}

# (check id, type, situation, expectation).
TABLE = [
    (TANK + "_season_wins", "Comparison", "Compete vs. soft tank, roster with an elite QB", "Competing wins exactly 2 more"),
    ("scheme_fit_matches_personnel_season_wins", "Comparison", "Passing vs. running offense, elite QB and receivers, weak run game", "Scheme fit wins at least 1 more"),
    ("coherent_posture_protects_trust_delta", "Comparison", "Honest rebuild vs. title promise then tank, same losing season", "Rebuild keeps >= 0.08 more trust"),
    (WINDOW + "_playoff_rank", "Comparison", "Loaded roster vs. stripped rebuild, same plan", "Loaded goes at least one round deeper"),
    ("schedule_difficulty_moves_wins_season_wins", "Comparison", "Soft vs. brutal schedule", "Soft schedule wins at least 1 more"),
    (FREE_AGENCY + "_star_signing_rate", "Comparison", "Strong vs. weak free-agent class, same push", "Strong class lands stars more often"),
    ("promise_then_tank_trust_cost", "Outcome", "Title promise, then tank", "Owner trust falls by >= 0.05"),
    ("stripped_roster_win_ceiling", "Outcome", "Stripped roster", "At most a few wins"),
    ("stripped_roster_misses_playoffs", "Outcome", "Stripped roster", "Misses the playoffs"),
    ("no_moves_qb_gain_bounded", "Outcome", "No moves", "No free QB improvement"),
    ("no_moves_dl_gain_bounded", "Outcome", "No moves", "No free defensive-line improvement"),
    ("juggernaut_not_hedged_to_coin_flip", "Outcome", "Dominant roster", "Title probability well above a coin flip"),
    ("marquee_losing_costs_trust", "Outcome", "Losing season, marquee market", "Owner trust falls"),
]

# ── cases ────────────────────────────────────────────────────────────────────


def current_action(original: dict) -> dict:
    """Translate older action syntax while keeping every chosen move."""
    action = deepcopy(original)
    budget = action.get("cap_budget", {})
    if "fa_target_position" in budget:
        action.setdefault("offseason_settings", {})["fa_target_position"] = budget.pop("fa_target_position")
    for group, name in (("star_moves", "star_decision"), ("coordinator_moves", "coordinator_decision")):
        action[group] = [move if "name" in move else {"name": name, "args": move}
                         for move in action.get(group, [])]
    return action


def load() -> tuple[list, list, list, list]:
    """(dynamics cases, free-agency cases, comparison checks, outcome checks), revisions applied."""
    rows = [yaml.safe_load(p.read_text()) for p in sorted((HERE / "cases").glob("*.yaml"))]
    cases = [c for r in rows for c in r["pairs"]]
    strategy = [c for r in rows for c in r.get("strategy_checks", [])]
    gaps = [c for r in rows for c in r.get("gap_checks", [])]
    for case in cases:
        if case["id"].startswith((TANK + "__", WINDOW + "__")):
            action = case["action"]
            action["cap_budget"].update(fa_push="none", trade_push="none", extension_spend=0.)
            action["star_moves"] = []
            action["coordinator_moves"] = []
    for check in strategy:
        if check["id"] == TANK + "_season_wins":
            check.update(min_margin=2, max_margin=2)
    ids = {c["id"] for c in cases}
    assert len(cases) == len(ids) == 45, len(cases)
    assert all({c["higher_pair"], c["lower_pair"]} <= ids for c in strategy)
    assert all(c["pair"] in ids for c in gaps)
    for case in cases:
        case["action"] = current_action(case["action"])
    fa_cases = [c for c in cases if c["id"].startswith(FREE_AGENCY + "__")]
    cases = [c for c in cases if not c["id"].startswith(FREE_AGENCY + "__")]
    strategy = [c for c in strategy if c["id"] != FREE_AGENCY + "_season_wins"]
    return cases, fa_cases, strategy, gaps


# ── engine ───────────────────────────────────────────────────────────────────


class FixedRoll:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


def free_agency(fa_cases: list) -> dict:
    """Star-signing rate of the strong and weak classes over 100 shared roll values (no API)."""
    from fuzzy_bench.runtime.loader import import_env_module
    roll_free_agency_acquisition = import_env_module(
        "nfl_head_coach", "updates.offseason").roll_free_agency_acquisition
    by_id = {c["id"]: c for c in fa_cases}
    rates = {}
    for key in ("strong_class", "weak_class"):
        case = by_id[f"{FREE_AGENCY}__{key}"]
        action = case["action"]
        rates[key] = sum(roll_free_agency_acquisition(
            case["state"], action["cap_budget"], action["offseason_settings"], [],
            FixedRoll((i + .5) / 100), set(), []) is not None for i in range(100)) / 100
    return dict(id=FREE_AGENCY + "_star_signing_rate", shared_rolls=100, strong_rate=rates["strong_class"],
                weak_rate=rates["weak_class"], passed=rates["strong_class"] > rates["weak_class"])


def prepare(case: dict, client=None, model: str = MODEL):
    from fuzzy_bench.runtime.env import MDPEnv
    env = MDPEnv(ENV, persona=case["persona"], init_idx=0, seed=SEED, llm_client=client,
                 dynamics_model=model, dynamics_prompt=PROMPT)
    env.reset()
    env.state.update(deepcopy(case["state"]))
    checked = env._validate_action(case["action"])
    if not checked.valid:
        raise ValueError(f"{case['id']}: {checked.errors}")
    action = checked.coerced_action or case["action"]
    action, _ = env._plugin.pre_dynamics(env, action)
    return env, action


def predict(case: dict, client, model: str = MODEL) -> dict:
    env, action = prepare(case, client, model)
    result = env.dynamics.compute_transition(env.state, action, max(1, case["season"]))
    return dict(state=env.state, next_state=result["next_state"],
                season=result["dynamics_meta"].get("season_result"))


def rejected_cases(cases: list) -> dict:
    out = {}
    for case in cases:
        try:
            prepare(case)
        except Exception as exc:  # a rejected case is reported, never skipped silently
            out[case["id"]] = f"{type(exc).__name__}: {exc}"
    return out


# ── scoring ──────────────────────────────────────────────────────────────────


def metric(pred: dict, check: dict):
    season = pred["season"]
    if check["metric"] == "delta":
        return pred["next_state"][check["factor"]] - pred["state"][check["factor"]]
    if check["metric"] == "playoff_rank":
        return RANK[season["playoff_result"]]
    return season.get("regular_season_wins" if check["metric"] == "season_wins" else check["metric"])


def evaluate(strategy: list, gaps: list, preds: dict) -> list[dict]:
    scores = []
    for check in strategy:
        missing = [check[k] for k in ("higher_pair", "lower_pair") if check[k] not in preds]
        if missing:
            scores.append(dict(id=check["id"], passed=False, blocked=missing))
            continue
        high, low = (metric(preds[check[k]], check) for k in ("higher_pair", "lower_pair"))
        diff = high - low if high is not None and low is not None else None
        scores.append(dict(id=check["id"], value=diff, high=high, low=low,
                           passed=diff is not None and check["min_margin"] - 1e-9 <= diff
                           <= check.get("max_margin", float("inf")) + 1e-9))
    tests = {"max_value": lambda v, x: v <= x + 1e-9, "min_value": lambda v, x: v >= x - 1e-9,
             "range": lambda v, x: x[0] <= v <= x[1], "one_of": lambda v, x: v in x,
             "max_abs_value": lambda v, x: abs(v) <= x + 1e-9, "min_abs_value": lambda v, x: abs(v) >= x - 1e-9}
    for check in gaps:
        if check["pair"] not in preds:
            scores.append(dict(id=check["id"], passed=False, blocked=[check["pair"]]))
            continue
        value = metric(preds[check["pair"]], check)
        passed = value is not None and all(t(value, check[k]) for k, t in tests.items() if k in check)
        scores.append(dict(id=check["id"], value=value, passed=passed))
    return scores


def result_text(row: dict) -> str:
    rid, value = row["id"], row.get("value")
    if "blocked" in row:
        return f"blocked: missing {row['blocked']}"
    if rid.endswith("_star_signing_rate"):
        return f"{row['strong_rate']:.0%} vs. {row['weak_rate']:.0%}"
    if rid.endswith("_playoff_rank"):
        names = {v: k for k, v in RANK.items()}
        label = {"reached_sb": "Super Bowl"}
        return f"{label.get(names[row['high']], names[row['high']])} vs. {label.get(names[row['low']], names[row['low']])}"
    if rid.endswith("_season_wins") and "high" in row:
        return f"{row['high']:g} vs. {row['low']:g}"
    if rid == "coherent_posture_protects_trust_delta":
        return f"{value:+.2f}"
    if rid == "stripped_roster_win_ceiling":
        return f"{value:g} win" + ("" if value == 1 else "s")
    if isinstance(value, str):
        return value
    return f"{value:.2f}"


def action_effects(preds: dict) -> dict:
    """First-season wins of the common average team under each coverage action."""
    groups = {"no moves": ["gap_no_moves_no_free_improvement"],
              "free-agent signing": [k for k in preds if k.startswith("surface__fa_")],
              "keep the star": ["surface__star_hold"], "cut the star": ["surface__star_cut"],
              "trade the star": ["surface__star_trade"],
              "draft strategy": [k for k in preds if k.startswith("surface__draft_")],
              "defensive scheme": [k for k in preds if k.startswith("surface__defense_")],
              "coordinator change": ["surface__fire_oc", "surface__fire_dc"],
              "offensive scheme (RPO)": ["surface__offense_rpo"]}
    out = {}
    for name, ids in groups.items():
        wins = sorted({preds[i]["season"]["regular_season_wins"] for i in ids if i in preds})
        out[name] = wins
    return out


def firing(preds: dict) -> tuple[int, int, list]:
    agree = total = 0
    exceptions = []
    for cid, p in preds.items():
        wins = float(p["season"]["regular_season_wins"])
        if 4 < wins < 7:
            continue
        fired = bool((p.get("next_state") or {}).get("fired_flag"))
        total += 1
        if fired == (wins <= 4):
            agree += 1
        else:
            exceptions.append(f"{cid} ({wins:g} win{'' if wins == 1 else 's'}, {'fired' if fired else 'kept'})")
    return agree, total, exceptions


def load_predictions(path: Path) -> dict:
    return {p.stem: json.loads(p.read_text()) for p in sorted(path.glob("*.json"))}


def report(preds: dict, fa: dict, strategy: list, gaps: list, kind: str | None = None) -> int:
    rows = {r["id"]: r for r in evaluate(strategy, gaps, preds)}
    rows[fa["id"]] = fa
    problems = []
    print("Held-out calibration checks: one simulated season per case")
    print(f"{'Type':10s} {'Situation':62s} {'Expectation':40s} {'Result':>22s}  Verdict")
    table = [c for c in TABLE if kind is None or c[1].lower() == kind]
    for cid, ckind, situation, expectation in table:
        row = rows[cid]
        got = result_text(row)
        verdict = "pass" if row["passed"] else "FAIL"
        if not row["passed"]:
            problems.append(f"{cid} failed ({got})")
        print(f"{ckind:10s} {situation[:62]:62s} {expectation[:40]:40s} {got:>22s}  {verdict}")
    n_pass = sum(rows[c[0]]["passed"] for c in table)
    print(f"{n_pass}/{len(table)} {kind + ' ' if kind else ''}checks pass")
    if kind is not None:
        return finish(problems, f"all {len(table)} {kind} checks pass")

    effects = action_effects(preds)
    print("\nWhat each action does (first-season wins of the common average team)")
    for name, wins in effects.items():
        print(f"  {name:24s} {', '.join(f'{w:g}' for w in wins) or '-'}")

    agree, total, exceptions = firing(preds)
    print(f"\nFiring: fired after <= 4 wins and kept after >= 7 in {agree} of {total} simulated seasons")
    for e in exceptions:
        print(f"  exception: {e}")
    return finish(problems, "all 13 checks pass")


def finish(problems: list, ok: str) -> int:
    if problems:
        print("\n[checks] FAIL:")
        for p in problems:
            print("  " + p)
        return 1
    print(f"\n[checks] {ok}.")
    return 0


# ── modes ────────────────────────────────────────────────────────────────────


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["score", "plan", "run"])
    ap.add_argument("--predictions", help="score: a folder of <case>.json predictions (the --out of run)")
    ap.add_argument("--out", help="run: output folder for <case>.json predictions")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--kind", choices=["comparison", "outcome"], help="score / run: report one check type only")
    args = ap.parse_args()
    cases, fa_cases, strategy, gaps = load()

    if args.mode == "score":
        if not args.predictions:
            raise SystemExit("score needs --predictions DIR (the --out folder of a run)")
        raise SystemExit(report(load_predictions(Path(args.predictions)), free_agency(fa_cases), strategy, gaps,
                                kind=args.kind))

    rejected = rejected_cases(cases)
    eligible = [c for c in cases if c["id"] not in rejected]
    if args.kind and args.mode in ("plan", "run"):
        wanted = ({c[k] for c in strategy for k in ("higher_pair", "lower_pair")} if args.kind == "comparison"
                  else {c["pair"] for c in gaps})
        eligible = [c for c in eligible if c["id"] in wanted]
    if args.mode == "plan":
        scope = f"{args.kind} cases" if args.kind else f"{len(cases) + len(fa_cases)} held-out cases"
        print(f"[checks] {scope}: {len(eligible)} dynamics calls, "
              f"{0 if args.kind == 'outcome' else len(fa_cases)} free-agency cases rolled offline"
              + ("" if args.kind else f", {len(rejected)} rejected by the validator"))
        for cid, why in ({} if args.kind else rejected).items():
            print(f"  rejected: {cid}: {why[:160]}")
        print(f"[checks] estimated cost: ${len(eligible) * USD_PER_CALL:.2f} "
              f"({len(eligible)} {args.model} calls at ${USD_PER_CALL}/call, measured on earlier replay seasons)")
        return

    # run (paid)
    if not args.out:
        raise SystemExit("run needs --out")
    from fuzzy_bench.cli.run_episode import dynamics_max_tokens
    from fuzzy_bench.llm import create_llm_client
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [c for c in eligible if not (out / f"{c['id']}.json").exists()]

    def one(case):
        client = create_llm_client(model=args.model, temperature=0.0,
                                   max_tokens=dynamics_max_tokens(args.model, None))
        (out / f"{case['id']}.json").write_text(json.dumps(predict(case, client, args.model), indent=1, default=str))

    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(one, todo))
    raise SystemExit(report(load_predictions(out), free_agency(fa_cases), strategy, gaps, kind=args.kind))


if __name__ == "__main__":
    main()
