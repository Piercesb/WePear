"""The adaptive layer: deciding where the hours go, and changing your mind well.

This is the part that learns. Each venture is an arm of a bandit whose payoff is
profit per operator-hour. Beliefs start as priors, get sampled by Thompson
sampling to decide what to try, and are updated by Bayes from whatever the
ledger says actually happened.

Why Thompson sampling and not a neural network: with six months of weekly data
you will observe on the order of twenty points per venture. Anything with more
parameters than that is fitting noise and will do so confidently. The hard part
of this problem is not function approximation — it is the explore/exploit
trade-off under tiny samples, which is exactly what Thompson sampling is for,
and it is provably near-optimal at it.

The other reason is structural. A regressor would learn what *did* happen. This
learns what *would* happen under allocations you have not tried, because the
simulator supplies the counterfactual. That is the difference between a model
that reports history and one that can plan.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from .forecast import (
    Allocation,
    ForecastResult,
    Resources,
    SimConfig,
    simulate,
)
from .rng import Rng
from .skills import SkillProfile, capability
from .ventures import Venture, VentureCatalog

# Beliefs live on the log scale: profit per hour is positive and right-skewed,
# so a normal posterior on log dollars behaves and a normal posterior on raw
# dollars does not (it happily predicts negative revenue).
_MIN_HOURLY = 1.0


@dataclass
class VenturePosterior:
    """Normal-normal posterior over log(profit per hour) for one venture.

    Conjugate with known observation variance. That "known variance" assumption
    is a simplification, and the honest defence of it is that with n < 25 you
    cannot estimate the variance meaningfully anyway — trying just adds a second
    badly-estimated parameter to the first.
    """

    venture_id: str
    mu: float
    """Posterior mean of log(profit per hour)."""
    tau2: float
    """Posterior variance of ``mu`` — your uncertainty about the arm."""
    sigma2: float
    """Observation noise on the log scale — the arm's inherent week-to-week
    variance, which never shrinks no matter how much you learn."""
    n: int = 0
    total_profit: float = 0.0
    total_hours: float = 0.0

    @classmethod
    def from_prior(cls, expected_hourly: float, confidence: float) -> "VenturePosterior":
        """Build a prior from an expected hourly rate and a confidence weight.

        ``confidence`` is pseudo-observations: 1.0 is "one deal's worth of
        belief", which is appropriately feeble for a number you made up.
        """
        mu = math.log(max(expected_hourly, _MIN_HOURLY))
        sigma2 = 0.55 ** 2
        return cls(venture_id="", mu=mu, tau2=sigma2 / max(confidence, 0.25), sigma2=sigma2)

    def update(self, profit: float, hours: float) -> None:
        """Fold in one observed (profit, hours) pair.

        A loss is informative and must not be discarded. Since log requires a
        positive value we floor the observation at $1/hour, which encodes
        "this went badly" without letting a single disaster send the posterior
        to negative infinity.
        """
        if hours <= 0:
            return
        observed = max(profit / hours, _MIN_HOURLY)
        y = math.log(observed)
        precision_prior = 1.0 / self.tau2
        precision_obs = 1.0 / self.sigma2
        self.mu = (precision_prior * self.mu + precision_obs * y) / (precision_prior + precision_obs)
        self.tau2 = 1.0 / (precision_prior + precision_obs)
        self.n += 1
        self.total_profit += profit
        self.total_hours += hours

    def sample(self, rng: Rng) -> float:
        """One Thompson draw: a plausible true profit-per-hour for this arm.

        Sampling the *parameter*, not the outcome. Arms you know little about
        produce wild draws and therefore get tried; arms you have measured
        produce tight ones. Exploration falls out of the uncertainty rather than
        being bolted on as an epsilon, and it decays at exactly the right rate.
        """
        return math.exp(rng.normal(self.mu, math.sqrt(self.tau2)))

    @property
    def expected_hourly(self) -> float:
        """Posterior mean on the dollar scale (lognormal mean, not exp(mu))."""
        return math.exp(self.mu + self.tau2 / 2.0)

    @property
    def observed_hourly(self) -> float | None:
        if self.total_hours <= 0:
            return None
        return self.total_profit / self.total_hours

    def credible_interval(self, level: float = 0.8) -> tuple[float, float]:
        from .rng import norm_ppf

        z = norm_ppf(0.5 + level / 2.0)
        sd = math.sqrt(self.tau2)
        return math.exp(self.mu - z * sd), math.exp(self.mu + z * sd)


@dataclass
class BeliefState:
    """The engine's beliefs about every venture, plus the learning it has done."""

    posteriors: dict[str, VenturePosterior] = field(default_factory=dict)

    def get(self, vid: str) -> VenturePosterior | None:
        return self.posteriors.get(vid)

    def observe(self, venture_id: str, profit: float, hours: float) -> None:
        p = self.posteriors.get(venture_id)
        if p is not None:
            p.update(profit, hours)

    def sample_ranking(self, rng: Rng) -> list[tuple[str, float]]:
        draws = [(vid, p.sample(rng)) for vid, p in self.posteriors.items()]
        draws.sort(key=lambda t: t[1], reverse=True)
        return draws

    def table(self) -> list[dict]:
        rows = []
        for vid, p in sorted(
            self.posteriors.items(), key=lambda kv: kv[1].expected_hourly, reverse=True
        ):
            lo, hi = p.credible_interval()
            rows.append({
                "venture": vid,
                "expected_hourly": round(p.expected_hourly, 2),
                "ci80_low": round(lo, 2),
                "ci80_high": round(hi, 2),
                "observations": p.n,
                "observed_hourly": (
                    round(p.observed_hourly, 2) if p.observed_hourly is not None else None
                ),
            })
        return rows


def build_priors(
    catalog: VentureCatalog,
    resources: Resources,
    profile: SkillProfile,
    config: SimConfig | None = None,
    paths: int = 400,
) -> BeliefState:
    """Seed each venture's posterior by simulating it in isolation.

    Priors come from the simulator rather than from ``naive_hourly`` because the
    naive figure prices only delivery and so is optimistic by a factor of two to
    four — it silently assumes the work finds itself.

    Confidence is set by the venture's evidence level, so a venture backed by
    real observations starts with a tight prior the bandit will exploit, and a
    guess starts with a loose one the bandit will go and test.
    """
    cfg = config or SimConfig()
    probe = SimConfig(
        horizon_weeks=cfg.horizon_weeks,
        paths=paths,
        seed=cfg.seed + 101,
        goal=cfg.goal,
        optimism_haircut=cfg.optimism_haircut,
    )
    state = BeliefState()
    for v in catalog:
        hours = max(v.min_hours_per_week, 12.0)
        result = simulate(catalog, Allocation({v.id: hours}), resources, profile, probe)
        hourly = result.venture_hourly(v.id)
        post = VenturePosterior.from_prior(
            expected_hourly=max(hourly, _MIN_HOURLY),
            confidence=v.prior_strength / 6.0,
        )
        post.venture_id = v.id
        state.posteriors[v.id] = post
    return state


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------


@dataclass
class Objective:
    """What the allocator is trying to maximise, and what it refuses to trade.

    The default is P(hitting the goal) rather than expected profit, and the
    difference is not academic. Maximising the expectation will happily accept a
    plan that earns $400k in one future out of fifty and nothing in the other
    forty-nine. That plan has a magnificent mean and is worthless to someone who
    gets one attempt at the next six months.
    """

    name: str = "p_goal"
    max_ruin: float = 0.10
    ruin_penalty: float = 50.0
    downside_weight: float = 0.0
    """Weight on the 10th percentile outcome. Raise it to buy floor at the cost
    of ceiling."""

    def score(self, result: ForecastResult) -> float:
        if self.name == "p_goal":
            base = result.p_goal
        elif self.name == "expected_profit":
            base = result.expected_profit / max(result.config.goal, 1.0)
        elif self.name == "median_profit":
            base = result.median_profit / max(result.config.goal, 1.0)
        else:
            raise ValueError(f"unknown objective {self.name!r}")

        if self.downside_weight > 0:
            base += self.downside_weight * (
                result.profit_quantile(10) / max(result.config.goal, 1.0)
            )

        # Ruin is a constraint expressed as a steep penalty rather than a hard
        # filter, so the search still gets a gradient to climb when every
        # candidate under consideration violates it.
        excess_ruin = max(0.0, result.p_ruin - self.max_ruin)
        return base - self.ruin_penalty * excess_ruin


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


@dataclass
class AllocationCandidate:
    allocation: Allocation
    result: ForecastResult
    score: float


def _feasible_subsets(
    catalog: VentureCatalog,
    budget_hours: float,
    max_concurrent: int,
    capital: float,
) -> list[tuple[str, ...]]:
    """Venture combinations that fit the hour and capital budgets.

    ``max_concurrent`` is a focus constraint, not a computational one. Running
    five ventures at once means five sales motions, five contexts, and five
    half-built things, and the simulator's minimum-hours rule will show you the
    hours evaporating.
    """
    ids = catalog.ids()
    out: list[tuple[str, ...]] = []
    for r in range(1, max_concurrent + 1):
        for combo in itertools.combinations(ids, r):
            min_hours = sum(catalog[v].min_hours_per_week for v in combo)
            setup_capital = sum(catalog[v].setup_capital for v in combo)
            if min_hours <= budget_hours and setup_capital <= capital:
                out.append(combo)
    return out


def _equal_split(combo: tuple[str, ...], catalog: VentureCatalog, budget: float) -> Allocation:
    """Give each venture its minimum, then split the remainder evenly."""
    hours = {v: catalog[v].min_hours_per_week for v in combo}
    left = budget - sum(hours.values())
    if left > 0 and combo:
        per = left / len(combo)
        for v in combo:
            hours[v] += per
    return Allocation(hours)


def optimise_allocation(
    catalog: VentureCatalog,
    resources: Resources,
    profile: SkillProfile,
    config: SimConfig | None = None,
    objective: Objective | None = None,
    max_concurrent: int = 3,
    beliefs: BeliefState | None = None,
    coarse_paths: int = 250,
    refine_paths: int = 700,
    final_paths: int | None = None,
    shortlist: int = 5,
    step_hours: float = 4.0,
    rng: Rng | None = None,
) -> AllocationCandidate:
    """Search for the hour split that best serves the objective.

    Three stages, because a full search would be wasteful and a single-stage
    coarse search would be noisy:

    1.  **Screen** every feasible combination on an equal split with few paths.
    2.  **Refine** the shortlist by coordinate descent over the hour split.
    3.  **Confirm** the winner at full path count, so the reported number is not
        the one that got lucky during the search.

    Stage 3 matters more than it looks. Picking the argmax of a noisy objective
    biases the reported score upward — the winner is partly the candidate that
    got favourable draws. Re-simulating with a different seed removes that bias,
    which is why the final score is sometimes lower than the search score.
    """
    cfg = config or SimConfig()
    obj = objective or Objective()
    r = rng or Rng(cfg.seed + 31337)

    budget = resources.hours_per_week
    combos = _feasible_subsets(catalog, budget, max_concurrent, resources.starting_capital)
    if not combos:
        raise ValueError(
            "no venture fits the available hours and capital — "
            f"{budget:.0f}h/week and ${resources.starting_capital:,.0f} is below "
            "the minimum viable staffing of every venture in the catalog"
        )

    # Thompson sampling reorders which combinations get screened first when
    # beliefs exist, so learning steers the search rather than only the ranking.
    if beliefs is not None:
        sampled = dict(beliefs.sample_ranking(r))
        combos.sort(key=lambda c: -sum(sampled.get(v, 0.0) for v in c) / len(c))

    coarse_cfg = _with_paths(cfg, coarse_paths)
    screened: list[tuple[float, tuple[str, ...]]] = []
    for combo in combos:
        alloc = _equal_split(combo, catalog, budget)
        res = simulate(catalog, alloc, resources, profile, coarse_cfg)
        screened.append((obj.score(res), combo))
    screened.sort(key=lambda t: t[0], reverse=True)

    refine_cfg = _with_paths(cfg, refine_paths)
    best: AllocationCandidate | None = None
    for _, combo in screened[:shortlist]:
        cand = _coordinate_descent(
            catalog, combo, resources, profile, refine_cfg, obj, budget, step_hours
        )
        if best is None or cand.score > best.score:
            best = cand
    assert best is not None

    final_cfg = _with_paths(cfg, final_paths or cfg.paths)
    final_cfg.seed = cfg.seed + 991  # fresh draws, so the winner cannot coast
    final = simulate(catalog, best.allocation, resources, profile, final_cfg)
    return AllocationCandidate(best.allocation, final, obj.score(final))


def _with_paths(cfg: SimConfig, paths: int) -> SimConfig:
    return SimConfig(
        horizon_weeks=cfg.horizon_weeks,
        paths=paths,
        seed=cfg.seed,
        goal=cfg.goal,
        optimism_haircut=cfg.optimism_haircut,
    )


def _coordinate_descent(
    catalog: VentureCatalog,
    combo: tuple[str, ...],
    resources: Resources,
    profile: SkillProfile,
    cfg: SimConfig,
    obj: Objective,
    budget: float,
    step: float,
    passes: int = 3,
) -> AllocationCandidate:
    """Shift hours between pairs of ventures while the objective improves.

    Not convex, so this finds a local optimum. Acceptable: the objective surface
    is flat near the top (moving four hours between two similar ventures barely
    matters) and the screening stage supplies several different starting points,
    so a bad local optimum would have to beat all of them.
    """
    alloc = _equal_split(combo, catalog, budget)
    best_res = simulate(catalog, alloc, resources, profile, cfg)
    best_score = obj.score(best_res)

    for _ in range(passes):
        improved = False
        for giver, taker in itertools.permutations(combo, 2):
            hours = dict(alloc.hours)
            if hours[giver] - step < catalog[giver].min_hours_per_week:
                continue
            hours[giver] -= step
            hours[taker] += step
            trial = Allocation(hours)
            res = simulate(catalog, trial, resources, profile, cfg)
            score = obj.score(res)
            if score > best_score + 1e-9:
                alloc, best_res, best_score = trial, res, score
                improved = True
        if not improved:
            break

    return AllocationCandidate(alloc, best_res, best_score)


def explain_allocation(
    candidate: AllocationCandidate,
    catalog: VentureCatalog,
    profile: SkillProfile,
) -> list[dict]:
    """Per-venture breakdown of the chosen plan, for the report."""
    rows = []
    for vid, hours in sorted(candidate.allocation.hours.items(), key=lambda kv: -kv[1]):
        v: Venture = catalog[vid]
        rows.append({
            "venture": v.name,
            "id": vid,
            "hours_per_week": round(hours, 1),
            "capability": round(capability(v.required_skills, profile), 3),
            "expected_profit": round(candidate.result.venture_profit(vid), 0),
            "profit_per_hour": round(candidate.result.venture_hourly(vid), 2),
            "zero_percent_score": v.zero_percent_score,
            "evidence": v.evidence,
        })
    return rows
