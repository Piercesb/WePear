"""The skill graph: what competence a venture demands, and what you actually have.

The user's question was "what skills are required to build this". This module
answers it as arithmetic rather than as a list, because a list does not tell you
what to learn *first*, and learning order is the whole game when the clock is
six months long.

Two modelling decisions drive everything here:

1.  **Skills combine geometrically, not arithmetically.** They are complements.
    An operator who is world-class at delivery and hopeless at sales does not
    perform "averagely" — they perform close to zero, because no work arrives.
    A weighted geometric mean punishes the weakest link the way reality does.

2.  **There is a floor, not a zero.** A skill you lack at level 0 still gets a
    small effective value, because you can subcontract it, partner for it, or
    buy it. The floor is what that escape hatch is worth, and it is low.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

# What a skill you do not have is still worth, via hiring/partnering/copying.
# Low on purpose: outsourcing your weakest critical function is expensive and
# slow, and on a six-month clock it usually costs more than it buys.
SUBSTITUTION_FLOOR = 0.15


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    category: str
    hours_to_competence: float
    """Hours of deliberate practice from zero to level 1.0 ("reliably good")."""
    description: str = ""
    prerequisites: tuple[str, ...] = ()
    half_life_months: float = 36.0
    """Unused skills decay. Sales atrophies fast; arithmetic does not."""

    def hours_for_delta(self, current: float, target: float) -> float:
        """Hours to move from ``current`` to ``target`` level.

        Learning curves are convex: the last 20% of competence costs far more
        than the first 20%. Modelled as hours ∝ level^1.6, which reproduces the
        usual "80% in a fortnight, the rest in a year" shape.
        """
        if target <= current:
            return 0.0
        f = lambda lv: self.hours_to_competence * (max(lv, 0.0) ** 1.6)
        return f(target) - f(current)


@dataclass
class SkillProfile:
    """Your current levels, 0.0 (never done it) to 1.0 (reliably good)."""

    levels: dict[str, float] = field(default_factory=dict)

    def get(self, skill_id: str) -> float:
        return min(max(self.levels.get(skill_id, 0.0), 0.0), 1.0)

    def effective(self, skill_id: str) -> float:
        """Level after the substitution floor is applied."""
        return SUBSTITUTION_FLOOR + (1.0 - SUBSTITUTION_FLOOR) * self.get(skill_id)

    def with_level(self, skill_id: str, level: float) -> "SkillProfile":
        new = dict(self.levels)
        new[skill_id] = min(max(level, 0.0), 1.0)
        return SkillProfile(new)

    def decayed(self, months_idle: dict[str, float], registry: "SkillRegistry") -> "SkillProfile":
        """Apply exponential decay to skills you have not used."""
        new = {}
        for sid, lv in self.levels.items():
            idle = months_idle.get(sid, 0.0)
            skill = registry.get(sid)
            hl = skill.half_life_months if skill else 36.0
            new[sid] = lv * (0.5 ** (idle / hl)) if idle > 0 else lv
        return SkillProfile(new)


class SkillRegistry:
    def __init__(self, skills: list[Skill]) -> None:
        self._by_id = {s.id: s for s in skills}

    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self):
        return iter(self._by_id.values())

    def get(self, skill_id: str) -> Skill | None:
        return self._by_id.get(skill_id)

    def require(self, skill_id: str) -> Skill:
        s = self._by_id.get(skill_id)
        if s is None:
            raise KeyError(f"unknown skill: {skill_id!r}")
        return s

    def ids(self) -> list[str]:
        return list(self._by_id)

    @classmethod
    def from_json(cls, path: str | Path) -> "SkillRegistry":
        data = json.loads(Path(path).read_text())
        return cls([
            Skill(
                id=s["id"],
                name=s["name"],
                category=s.get("category", "general"),
                hours_to_competence=float(s["hours_to_competence"]),
                description=s.get("description", ""),
                prerequisites=tuple(s.get("prerequisites", ())),
                half_life_months=float(s.get("half_life_months", 36.0)),
            )
            for s in data["skills"]
        ])


def capability(required: dict[str, float], profile: SkillProfile) -> float:
    """Weighted geometric mean of effective skill levels. Returns (0, 1].

    This becomes a direct multiplier on lead generation, close rate, and
    delivery speed in the simulator. A capability of 0.5 does not mean you earn
    half as much — it compounds across three stages of the funnel, so it means
    you earn roughly an eighth as much. That non-linearity is the point.
    """
    if not required:
        return 1.0
    total_w = sum(required.values())
    if total_w <= 0:
        return 1.0
    log_sum = sum(w * math.log(profile.effective(sid)) for sid, w in required.items())
    return math.exp(log_sum / total_w)


@dataclass(frozen=True)
class SkillGap:
    skill_id: str
    name: str
    current: float
    target: float
    hours: float
    value_gain: float
    """Expected six-month profit unlocked by closing this gap."""

    @property
    def value_per_hour(self) -> float:
        return self.value_gain / self.hours if self.hours > 0 else 0.0

    def __str__(self) -> str:
        return (
            f"{self.name}: {self.current:.2f} -> {self.target:.2f} "
            f"({self.hours:.0f}h, +${self.value_gain:,.0f}, "
            f"${self.value_per_hour:,.0f}/learning-hour)"
        )


def rank_skill_gaps(
    profile: SkillProfile,
    registry: SkillRegistry,
    value_fn,
    skill_ids: list[str] | None = None,
    target_level: float = 0.8,
    min_step: float = 0.15,
) -> list[SkillGap]:
    """Rank skills by profit unlocked per hour spent learning them.

    ``value_fn(profile) -> float`` is any scalar you want to maximise; the
    planner passes the portfolio's expected six-month profit. We perturb one
    skill at a time and measure — a numerical gradient, in dollars per hour.

    The ranking is what makes this actionable. Everyone knows they should get
    better at sales *and* at delivery *and* at pricing. This says which one buys
    the most, per hour, from where you are standing right now.
    """
    base = value_fn(profile)
    ids = skill_ids if skill_ids is not None else registry.ids()
    gaps: list[SkillGap] = []

    for sid in ids:
        skill = registry.get(sid)
        if skill is None:
            continue
        current = profile.get(sid)
        target = min(max(target_level, current + min_step), 1.0)
        if target <= current:
            continue
        hours = skill.hours_for_delta(current, target)
        if hours <= 0:
            continue
        gain = value_fn(profile.with_level(sid, target)) - base
        gaps.append(SkillGap(sid, skill.name, current, target, hours, gain))

    gaps.sort(key=lambda g: g.value_per_hour, reverse=True)
    return gaps


def learning_schedule(
    gaps: list[SkillGap],
    hours_available: float,
    min_value_per_hour: float = 0.0,
) -> list[SkillGap]:
    """Greedy fill of a learning budget from the ranked gaps.

    Greedy is optimal here up to the last partial item, because value-per-hour
    is fixed per gap and the budget is a single dimension. The one thing it
    cannot see is that skills have prerequisites, which the caller should
    respect when reading the list.
    """
    chosen: list[SkillGap] = []
    remaining = hours_available
    for gap in gaps:
        if gap.value_per_hour < min_value_per_hour:
            break
        if gap.hours <= remaining:
            chosen.append(gap)
            remaining -= gap.hours
    return chosen
