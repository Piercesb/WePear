"""Command line interface.

    python -m engine plan          full six-month plan
    python -m engine runrate       what the goal actually requires
    python -m engine skills        ranked skill gaps
    python -m engine ventures      the catalog
    python -m engine log           append an event to the ledger
    python -m engine review        weekly review against the ledger
    python -m engine calibrate     score your own forecasts
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .allocator import Objective
from .calibration import from_ledger
from .forecast import Resources, SimConfig
from .ledger import Event, Ledger
from .planner import Plan, load_registry, plan, run_rate_analysis, weekly_review
from .risk import RiskPolicy, Severity
from .skills import SkillProfile, capability
from .ventures import default_data_dir, load_default_catalog

DEFAULT_PROFILE = default_data_dir() / "profile.json"
DEFAULT_LEDGER = Path("data/ledger.jsonl")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def load_profile(path: Path | None) -> SkillProfile:
    p = path or DEFAULT_PROFILE
    if not p.exists():
        print(
            f"no skill profile at {p}\n"
            "create one with:  python -m engine init-profile\n"
            "Using an all-zero profile, which will make every forecast look dreadful.",
            file=sys.stderr,
        )
        return SkillProfile({})
    data = json.loads(p.read_text())
    return SkillProfile(data.get("levels", data))


def _rule(title: str) -> str:
    return f"\n{title}\n{'-' * len(title)}"


def _money(x: float) -> str:
    return f"${x:,.0f}"


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_init_profile(args) -> int:
    reg = load_registry()
    path = Path(args.out or DEFAULT_PROFILE)
    if path.exists() and not args.force:
        print(f"{path} already exists; pass --force to overwrite", file=sys.stderr)
        return 1
    body = {
        "_comment": (
            "Rate yourself 0.0 to 1.0 on each skill. 1.0 means 'reliably good, "
            "have done this for money, repeatedly'. Be harsh: an inflated profile "
            "produces an inflated plan, and the plan is the thing you were going "
            "to act on."
        ),
        "levels": {s.id: 0.0 for s in reg},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2) + "\n")
    print(f"wrote {path} — edit it, then run: python -m engine plan")
    return 0


def cmd_runrate(args) -> int:
    r = run_rate_analysis(args.goal, args.weeks, gross_margin=args.margin)
    print(_rule(f"Run rate required for {_money(args.goal)} in {args.weeks} weeks"))
    print(f"  naive assumption          {_money(r['naive_monthly'])}/month")
    print(f"  actually required (peak)  {_money(r['required_peak_monthly'])}/month")
    print(f"  ramp tax                  {r['ramp_tax_multiple']}x")
    print(f"\n{r['note']}")
    return 0


def cmd_ventures(args) -> int:
    cat = load_default_catalog()
    profile = load_profile(args.profile)
    print(_rule("Venture catalog"))
    rows = sorted(cat, key=lambda v: -v.naive_hourly())
    print(
        f"  {'id':26s} {'model':9s} {'cap':>5s} {'naive $/h':>10s} "
        f"{'sales h/deal':>13s} {'0%':>5s} {'evidence':>9s}"
    )
    for v in rows:
        cap = capability(v.required_skills, profile)
        print(
            f"  {v.id:26s} {v.model:9s} {cap:5.2f} {v.naive_hourly():10,.0f} "
            f"{v.expected_sales_hours_per_deal(cap):13.1f} "
            f"{v.zero_percent_score:5.2f} {v.evidence:>9s}"
        )
    print(
        "\n  cap          = your capability multiplier from the skill profile\n"
        "  naive $/h    = delivery-only rate; always optimistic, sales is not free\n"
        "  0%           = how far into 'general models fail here' territory it sits\n"
        "  evidence     = how much the priors behind this row can be trusted"
    )
    return 0


def cmd_skills(args) -> int:
    p = _build_plan(args)
    print(_rule("Skill gaps, ranked by profit unlocked per hour of learning"))
    for g in p.skill_gaps[:10]:
        print(f"  {g}")
    if p.learning_plan:
        total = sum(g.hours for g in p.learning_plan)
        gain = sum(g.value_gain for g in p.learning_plan)
        print(_rule(f"Learning plan ({total:.0f} hours)"))
        for g in p.learning_plan:
            print(f"  {g.name:45s} {g.hours:5.0f}h  +{_money(g.value_gain)}")
        print(f"\n  {total:.0f} hours of study -> {_money(gain)} expected additional profit")
    return 0


def cmd_plan(args) -> int:
    p = _build_plan(args)
    _print_plan(p)
    if args.json:
        Path(args.json).write_text(json.dumps(_plan_dict(p), indent=2) + "\n")
        print(f"\nwrote {args.json}")
    return 0 if p.is_committable else 2


def cmd_log(args) -> int:
    ledger = Ledger(args.ledger or DEFAULT_LEDGER)
    e = ledger.append(Event(
        type=args.type,
        venture_id=args.venture or "",
        week=args.week,
        amount=args.amount,
        hours=args.hours,
        note=args.note or "",
        ref=args.ref or "",
    ))
    print(f"logged {e.type} week={e.week} venture={e.venture_id or '-'} "
          f"amount={e.amount} hours={e.hours}")
    return 0


def cmd_review(args) -> int:
    ledger = Ledger(args.ledger or DEFAULT_LEDGER)
    p = _build_plan(args, ledger=ledger)
    review = weekly_review(p, ledger)

    pace = review["pace"]
    print(_rule(f"Week {review['week']} review"))
    print(f"  banked                {_money(pace['banked'])}")
    print(f"  remaining to goal     {_money(pace['remaining'])}")
    if pace["required_weekly_from_here"] is not None:
        print(f"  required per week     {_money(pace['required_weekly_from_here'])}")
    print(f"  pace ratio            {pace['pace_ratio']}  (1.0 = exactly on track)")

    if review["checkpoints_due"]:
        print(_rule("Checkpoints due this week"))
        for c in review["checkpoints_due"]:
            flag = "PASS" if c["met"] else "FAIL"
            print(f"  [{flag}] {c['venture']}: {c['criterion']}")
            if not c["met"]:
                print(f"         -> {c['verdict']}")

    if review["prior_vs_observed"]:
        print(_rule("Observed vs. prior"))
        print(json.dumps(review["prior_vs_observed"], indent=2))

    print(_rule("Current beliefs (profit per hour)"))
    for row in review["beliefs"]:
        obs = row["observed_hourly"]
        obs_s = f", observed ${obs:,.0f}" if obs is not None else ""
        print(
            f"  {row['venture']:26s} ${row['expected_hourly']:8,.0f} "
            f"[{row['ci80_low']:,.0f}-{row['ci80_high']:,.0f}] "
            f"n={row['observations']}{obs_s}"
        )

    if review["calibration"]:
        print(_rule("Calibration"))
        print(json.dumps(review["calibration"], indent=2))
    return 0


def cmd_calibrate(args) -> int:
    ledger = Ledger(args.ledger or DEFAULT_LEDGER)
    report = from_ledger(ledger)
    print(_rule("Forecast calibration"))
    print(json.dumps(report.summary(), indent=2))
    if report.buckets:
        print(_rule("Reliability by confidence bucket"))
        for b in report.buckets:
            print(
                f"  predicted {b['range']:>9s}  n={b['n']:3d}  "
                f"mean {b['mean_predicted']:.2f} -> actual {b['actual_rate']:.2f}"
            )
    print(
        f"\nThe haircut of {report.haircut:.2f} is applied to lead and close rates "
        "in every future simulation."
    )
    return 0


# ---------------------------------------------------------------------------
# plumbing
# ---------------------------------------------------------------------------


def _build_plan(args, ledger: Ledger | None = None) -> Plan:
    return plan(
        profile=load_profile(args.profile),
        resources=Resources(
            hours_per_week=args.hours,
            starting_capital=args.capital,
            monthly_personal_burn=args.burn,
            min_cash_reserve=args.reserve,
        ),
        goal=args.goal,
        horizon_weeks=args.weeks,
        policy=RiskPolicy(max_ruin=args.max_ruin),
        objective=Objective(name=args.objective, max_ruin=args.max_ruin),
        max_concurrent=args.max_concurrent,
        ledger=ledger,
        seed=args.seed,
        paths=args.paths,
    )


def _print_plan(p: Plan) -> None:
    r = p.allocation.result
    rr = p.run_rate

    print(_rule("Target"))
    print(f"  goal                      {_money(p.config.goal)} net, {p.config.horizon_weeks} weeks")
    print(f"  naive monthly             {_money(rr['naive_monthly'])}")
    print(f"  actually required (peak)  {_money(rr['required_peak_monthly'])}  "
          f"({rr['ramp_tax_multiple']}x the naive figure)")

    print(_rule("Allocation"))
    for row in p.breakdown:
        print(
            f"  {row['hours_per_week']:5.1f} h/wk  {row['venture']:34s} "
            f"cap {row['capability']:.2f}  {_money(row['expected_profit']):>10s}  "
            f"${row['profit_per_hour']:,.0f}/h"
        )

    print(_rule("Forecast"))
    s = r.summary()
    print(f"  P(hit {_money(p.config.goal)})          {s['p_goal']:.1%}")
    print(f"  expected profit           {_money(s['expected_profit'])}")
    print(f"  median profit             {_money(s['median_profit'])}")
    print(f"  80% range                 {_money(s['p10'])} to {_money(s['p90'])}")
    print(f"  P(loss)                   {s['p_loss']:.1%}")
    print(f"  P(ruin)                   {s['p_ruin']:.1%}")
    print(f"  median first cash         week {s['median_first_cash_week']}")
    if s["expected_ending_mrr"] > 0:
        print(f"  expected ending MRR       {_money(s['expected_ending_mrr'])}")

    if p.calibration is not None and p.config.optimism_haircut < 1.0:
        print(f"  optimism haircut applied  {p.config.optimism_haircut:.2f}")

    print(_rule("Risk"))
    if not p.violations:
        print("  no policy violations")
    for v in p.violations:
        print(f"  [{v.severity.name:5s}] {v.message}")
        print(f"          -> {v.action}")

    print(_rule("Kill criteria (decide now, not later)"))
    for charter in p.charters:
        print(f"\n  {charter.name} — {charter.hours_per_week:.0f} h/wk")
        for c in charter.criteria:
            print(f"    week {c.week:2d}: {c.description}")

    print(_rule("Highest-leverage skills to build"))
    for g in p.skill_gaps[:5]:
        print(f"  {g}")

    if not p.is_committable:
        print(_rule("VERDICT"))
        print("  Do not start this plan as written. Resolve the BLOCK items above.")


def _plan_dict(p: Plan) -> dict:
    return {
        "goal": p.config.goal,
        "horizon_weeks": p.config.horizon_weeks,
        "run_rate": p.run_rate,
        "allocation": {k: round(v, 2) for k, v in p.allocation.allocation.hours.items()},
        "breakdown": p.breakdown,
        "forecast": p.allocation.result.summary(),
        "violations": [
            {"severity": v.severity.name, "code": v.code,
             "message": v.message, "action": v.action}
            for v in p.violations
        ],
        "charters": [
            {
                "venture": c.name,
                "hours_per_week": c.hours_per_week,
                "criteria": [
                    {"week": k.week, "metric": k.metric,
                     "threshold": k.threshold, "description": k.description}
                    for k in c.criteria
                ],
            }
            for c in p.charters
        ],
        "skill_gaps": [
            {"skill": g.name, "current": g.current, "target": g.target,
             "hours": round(g.hours), "value_gain": round(g.value_gain),
             "value_per_hour": round(g.value_per_hour, 2)}
            for g in p.skill_gaps
        ],
        "beliefs": p.beliefs.table(),
        "committable": p.is_committable,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="engine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("--profile", type=Path, help="path to skill profile JSON")
        sp.add_argument("--goal", type=float, default=100_000.0)
        sp.add_argument("--weeks", type=int, default=26)
        sp.add_argument("--hours", type=float, default=40.0, help="working hours per week")
        sp.add_argument("--capital", type=float, default=10_000.0)
        sp.add_argument("--burn", type=float, default=3_000.0, help="monthly living costs")
        sp.add_argument("--reserve", type=float, default=2_000.0)
        sp.add_argument("--paths", type=int, default=2000)
        sp.add_argument("--seed", type=int, default=20260803)
        sp.add_argument("--max-ruin", type=float, default=0.10)
        sp.add_argument("--max-concurrent", type=int, default=3)
        sp.add_argument("--objective", default="p_goal",
                        choices=["p_goal", "expected_profit", "median_profit"])
        return sp

    p_plan = common(sub.add_parser("plan", help="produce the full plan"))
    p_plan.add_argument("--json", help="also write the plan to this JSON file")
    p_plan.set_defaults(func=cmd_plan)

    p_sk = common(sub.add_parser("skills", help="ranked skill gaps"))
    p_sk.set_defaults(func=cmd_skills)

    p_rev = common(sub.add_parser("review", help="weekly review against the ledger"))
    p_rev.add_argument("--ledger", type=Path)
    p_rev.set_defaults(func=cmd_review)

    p_rr = sub.add_parser("runrate", help="what the goal actually requires")
    p_rr.add_argument("--goal", type=float, default=100_000.0)
    p_rr.add_argument("--weeks", type=int, default=26)
    p_rr.add_argument("--margin", type=float, default=0.9)
    p_rr.set_defaults(func=cmd_runrate)

    p_v = sub.add_parser("ventures", help="show the catalog")
    p_v.add_argument("--profile", type=Path)
    p_v.set_defaults(func=cmd_ventures)

    p_i = sub.add_parser("init-profile", help="write a blank skill profile")
    p_i.add_argument("--out")
    p_i.add_argument("--force", action="store_true")
    p_i.set_defaults(func=cmd_init_profile)

    p_l = sub.add_parser("log", help="append an event to the ledger")
    p_l.add_argument("type", choices=sorted(
        ["hours", "lead", "proposal", "win", "loss", "cash_in", "cash_out",
         "forecast", "outcome", "kill", "note"]))
    p_l.add_argument("--venture")
    p_l.add_argument("--week", type=int, default=0)
    p_l.add_argument("--amount", type=float, default=0.0)
    p_l.add_argument("--hours", type=float, default=0.0)
    p_l.add_argument("--note")
    p_l.add_argument("--ref", help="key linking a forecast to its outcome")
    p_l.add_argument("--ledger", type=Path)
    p_l.set_defaults(func=cmd_log)

    p_c = sub.add_parser("calibrate", help="score your own forecasts")
    p_c.add_argument("--ledger", type=Path)
    p_c.set_defaults(func=cmd_calibrate)

    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
