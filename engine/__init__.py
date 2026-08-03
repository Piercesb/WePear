"""WePear: a capital-generation engine built on explicit arithmetic.

The engine converts a goal, a set of skills, and a weekly hour budget into a
plan, a probability, and a set of pre-committed kill criteria — then updates all
three every week from what actually happened.

It will not tell you that you are going to make $100,000. It will tell you the
probability that you do, which of your inputs is holding it down, and what to
change first.
"""

__version__ = "0.1.0"

from .allocator import BeliefState, Objective, VenturePosterior  # noqa: F401
from .economics import UnitEconomics, required_ceiling  # noqa: F401
from .forecast import Allocation, ForecastResult, Resources, SimConfig, simulate  # noqa: F401
from .ledger import Event, Ledger  # noqa: F401
from .planner import Plan, plan, weekly_review  # noqa: F401
from .risk import RiskPolicy, build_charter  # noqa: F401
from .skills import SkillProfile, SkillRegistry, capability  # noqa: F401
from .ventures import Venture, VentureCatalog, load_default_catalog  # noqa: F401
