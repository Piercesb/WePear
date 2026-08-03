"""The planner: everything above, assembled into one answer.

Call :func:`plan` once at the start to get a six-month plan, then again every
week with the ledger attached. The second call is the one that matters — the
plan is not the deliverable, the weekly re-plan against evidence is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .allocator import (
    AllocationCandidate,
    BeliefState,
    Objective,
    build_priors,
    explain_allocation,
    optimise_allocation,
)
from .calibration import CalibrationReport, from_ledger
from .economics import required_ceiling, naive_run_rate, ramp_tax
from .forecast import Resources, SimConfig, simulate
from .ledger import Ledger, LiveState, observed_rates, update_beliefs
from .risk import RiskPolicy, VentureCharter, Violation, build_charter, evaluate_plan
from .skills import (
    SkillGap,
    SkillProfile,
    SkillRegistry,
    learning_schedule,
    rank_skill_gaps,
)
from .ventures import VentureCatalog, default_data_dir, load_default_catalog


@dataclass
class Plan:
    allocation: AllocationCandidate
    beliefs: BeliefState
    violations: list[Violation]
    charters: list[VentureCharter]
    skill_gaps: list[SkillGap]
    learning_plan: list[SkillGap]
    run_rate: dict
    catalog: VentureCatalog
    profile: SkillProfile
    resources: Resources
    config: SimConfig
    live: LiveState | None = None
    calibration: CalibrationReport | None = None
    breakdown: list[dict] = field(default_factory=list)

    @property
    def p_goal(self) -> float:
        return self.allocation.result.p_goal

    @property
    def is_committable(self) -> bool:
        """Whether any BLOCK-level violation stands in the way."""
        from .risk import Severity

        return not any(v.severity == Severity.BLOCK for v in self.violations)


def load_registry(data_dir: Path | None = None) -> SkillRegistry:
    d = data_dir or default_data_dir()
    return SkillRegistry.from_json(d / "skills.json")


def run_rate_analysis(
    goal: float,
    horizon_weeks: int,
    gross_margin: float = 0.9,
    k: float = 1.1,
    t_mid: float = 2.5,
) -> dict:
    """What monthly run rate the goal actually implies, versus what people assume.

    Worth running before anything else, because it reframes the target. "$100k
    in six months" is not "$16.7k a month" — under a realistic ramp you only
    collect about four ceiling-months of the six, and margin takes a further
    bite, so the run rate you must actually reach is materially higher and you
    must reach it *early*.
    """
    horizon_months = horizon_weeks / (52.0 / 12.0)
    naive = naive_run_rate(goal, horizon_months)
    required = required_ceiling(goal, horizon_months, k, t_mid, gross_margin)
    return {
        "goal": goal,
        "horizon_months": round(horizon_months, 2),
        "naive_monthly": round(naive, 2),
        "required_peak_monthly": round(required, 2),
        "ramp_tax_multiple": round(ramp_tax(goal, horizon_months, k, t_mid, gross_margin), 2),
        "assumed_gross_margin": gross_margin,
        "assumed_months_to_half_ceiling": t_mid,
        "note": (
            f"To bank ${goal:,.0f} in {horizon_months:.1f} months you need to reach "
            f"about ${required:,.0f}/month in revenue, not ${naive:,.0f}/month — "
            "and you need to be there by roughly the halfway point, because the "
            "months before the ramp completes collect only a fraction of it."
        ),
    }


def plan(
    profile: SkillProfile,
    resources: Resources,
    goal: float = 100_000.0,
    horizon_weeks: int = 26,
    catalog: VentureCatalog | None = None,
    registry: SkillRegistry | None = None,
    policy: RiskPolicy | None = None,
    objective: Objective | None = None,
    max_concurrent: int = 3,
    ledger: Ledger | None = None,
    seed: int = 20260803,
    paths: int = 2000,
    learning_hours: float = 60.0,
) -> Plan:
    """Produce a full six-month plan.

    Order of operations matters here. Calibration is read *first* so the haircut
    is in force for every simulation that follows; beliefs are updated from the
    ledger *before* the allocator runs, so the search is steered by evidence
    rather than corrected after the fact.
    """
    cat = catalog or load_default_catalog()
    reg = registry or load_registry()
    pol = policy or RiskPolicy()

    calibration = from_ledger(ledger) if ledger is not None else None
    haircut = calibration.haircut if calibration is not None else 1.0

    cfg = SimConfig(
        horizon_weeks=horizon_weeks,
        paths=paths,
        seed=seed,
        goal=goal,
        optimism_haircut=haircut,
    )

    beliefs = build_priors(cat, resources, profile, cfg)
    live = None
    if ledger is not None:
        live = ledger.replay()
        beliefs = update_beliefs(beliefs, live)

    candidate = optimise_allocation(
        cat, resources, profile, cfg, objective or Objective(max_ruin=pol.max_ruin),
        max_concurrent=max_concurrent, beliefs=beliefs,
    )

    violations = evaluate_plan(candidate, cat, resources, pol)

    charters = [
        build_charter(cat[vid], hours, start_week=1, policy=pol)
        for vid, hours in sorted(candidate.allocation.hours.items(), key=lambda kv: -kv[1])
        if hours > 0
    ]

    # Skill gaps are valued against the *currently chosen* allocation, so the
    # ranking answers "what would most improve the plan I am about to run",
    # not "what is generically useful". Deliberately cheap on paths: this is a
    # ranking, and its ordering is stable long before its magnitudes are.
    gap_cfg = SimConfig(
        horizon_weeks=horizon_weeks, paths=400, seed=seed + 7,
        goal=goal, optimism_haircut=haircut,
    )

    def value_of(p: SkillProfile) -> float:
        return simulate(cat, candidate.allocation, resources, p, gap_cfg).expected_profit

    relevant = sorted({
        sid
        for vid in candidate.allocation.active()
        for sid in cat[vid].required_skills
    })
    gaps = rank_skill_gaps(profile, reg, value_of, skill_ids=relevant)
    schedule = learning_schedule(gaps, learning_hours)

    return Plan(
        allocation=candidate,
        beliefs=beliefs,
        violations=violations,
        charters=charters,
        skill_gaps=gaps,
        learning_plan=schedule,
        run_rate=run_rate_analysis(goal, horizon_weeks),
        catalog=cat,
        profile=profile,
        resources=resources,
        config=cfg,
        live=live,
        calibration=calibration,
        breakdown=explain_allocation(candidate, cat, profile),
    )


def weekly_review(plan_obj: Plan, ledger: Ledger) -> dict:
    """The Monday-morning report: pace, evidence, and what the charters say.

    The ``prior_vs_observed`` block is the one to read first. If observed lead
    rates or close rates are far below the priors, reallocating hours is
    rearranging furniture — go and fix the input.
    """
    state = ledger.replay()
    week = state.current_week
    pace = state.pace(plan_obj.config.goal, plan_obj.config.horizon_weeks)

    due: list[dict] = []
    for charter in plan_obj.charters:
        for crit in charter.due_at(week):
            actual = state.ventures.get(charter.venture_id)
            met = _criterion_met(crit, actual)
            due.append({
                "venture": charter.name,
                "week": crit.week,
                "criterion": crit.description,
                "metric": crit.metric,
                "threshold": crit.threshold,
                "met": met,
                "verdict": "continue" if met else "KILL OR FIX — this was decided in week 1",
            })

    return {
        "week": week,
        "pace": pace,
        "checkpoints_due": due,
        "prior_vs_observed": observed_rates(state),
        "beliefs": plan_obj.beliefs.table(),
        "calibration": (
            plan_obj.calibration.summary() if plan_obj.calibration is not None else None
        ),
    }


def _criterion_met(crit, actual) -> bool | None:
    if actual is None:
        return False
    value = {
        "conversations": actual.leads,
        "proposals": actual.proposals,
        "deals_won": actual.wins,
        "cash_collected": actual.cash_in,
        "profit_per_hour": actual.profit_per_hour,
    }.get(crit.metric)
    if value is None:
        return None
    return value >= crit.threshold
