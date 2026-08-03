# WePear
Group Dating Platform

---

# Capital Engine

A decision engine for turning hours and capital into cash under explicit
uncertainty. Zero dependencies — Python 3.10+ standard library only.

It does **not** predict markets and it is not a trading bot. It answers three
questions a spreadsheet cannot:

1. What does the goal *actually* require, once you account for the ramp?
2. What is the probability you hit it — from where you are standing, with your
   skills, your hours, and your runway?
3. Which single input is holding that probability down, and what is changing it
   worth per hour invested?

Read [`docs/STRATEGY.md`](docs/STRATEGY.md) for the reasoning, the targeting
heuristic it is built on, and the honest limitations.

## Quick start

```bash
python -m engine init-profile        # write a blank skill profile
$EDITOR data/profile.json            # rate yourself 0.0-1.0, harshly
python -m engine runrate             # what $100k in 6 months really requires
python -m engine plan                # the full plan
python -m engine skills              # what to learn first, ranked by $/hour
```

Then, every week:

```bash
python -m engine log hours  --venture agent_reliability_audit --week 3 --hours 22
python -m engine log lead   --venture agent_reliability_audit --week 3
python -m engine log cash_in --venture agent_reliability_audit --week 4 --amount 6500

# log a forecast with every proposal, and its outcome when it resolves —
# this is what teaches the engine how optimistic you are
python -m engine log forecast --amount 0.7   --ref acme-audit --week 3
python -m engine log outcome  --amount 1.0   --ref acme-audit --week 6

python -m engine review              # pace, checkpoints, updated beliefs
python -m engine calibrate           # how wrong you have been, and the correction
```

## What it produces

```
Target
------
  goal                      $100,000 net, 26 weeks
  naive monthly             $16,667
  actually required (peak)  $32,087  (1.93x the naive figure)

Allocation
----------
   21.0 h/wk  Context engineering retainer       cap 0.51     $23,550  $43/h
   19.0 h/wk  Fractional staff engineer          cap 0.56     $49,043  $99/h

Forecast
--------
  P(hit $100,000)          12.0%
  expected profit           $54,593
  80% range                 $13,150 to $104,410
  P(ruin)                   5.1%
  median first cash         week 6

Risk
----
  [WARN ] probability of hitting the goal is 12.0%
          -> no reshuffling of hours fixes this — the binding constraint is an
             input. Run the skill gap analysis, raise prices, or extend the horizon
```

A low `p_goal` is a finding, not a failure. The engine's job is to tell you
which input to change, then show you what changing it bought.

## Architecture

| Module | Responsibility |
|---|---|
| `rng.py` | Seeded sampling. Everything downstream is reproducible from `seed`. |
| `economics.py` | The deterministic equations: ramp curves, run-rate solver, LTV/CAC/payback, Kelly sizing. |
| `skills.py` | Skill graph, geometric capability scoring, gap ranking by $/learning-hour. |
| `ventures.py` | Venture definitions and priors, each labelled with its evidence strength. |
| `forecast.py` | Weekly Monte Carlo of the portfolio — leads, closes, delivery, churn, cash. |
| `allocator.py` | Bayesian posteriors + Thompson sampling + search over hour splits. |
| `risk.py` | Policy limits, plan violations, dated kill criteria. |
| `ledger.py` | Append-only event log; replays into observed state and updated beliefs. |
| `calibration.py` | Scores your forecasts, derives the optimism haircut. |
| `planner.py` | Assembles all of the above into one plan and the weekly review. |
| `cli.py` | Command line entry points. |

### Three ideas doing the heavy lifting

**Parameter uncertainty is separated from outcome noise.** You do not know your
true close rate (drawn once per simulated path); and even at a known rate, this
week's leads are a coin flip (drawn every week). Collapsing the two — the usual
mistake — makes the distribution far too narrow, because averaging over weeks
quietly averages away the thing you are actually unsure about.

**The objective is P(goal), not expected profit.** Maximising the expectation
happily accepts a plan earning $400k in one future out of fifty and nothing in
the other forty-nine. Magnificent mean; worthless to someone who gets one
attempt at the next six months.

**Ruin is a constraint, not a cost.** A path that goes broke in month four does
not get to collect month six. No upside in the surviving paths compensates.

## Tests

```bash
python -m pytest tests/ -q      # 201 tests
```

The suite checks the arithmetic against independent derivations where one
exists — the closed-form ramp integral is verified against numerical
integration, `norm_ppf` against known quantiles and by round-tripping through
the CDF — and asserts the structural properties the model depends on: that
capability punishes the weakest link, that more evidence narrows a prior, that
concurrency caps bind, that the haircut can never exceed 1.0.

## Configuration

- `data/ventures.json` — the opportunity catalog and its priors.
- `data/skills.json` — the skill graph, hours-to-competence, decay half-lives.
- `data/profile.json` — your self-assessment.
- `data/ledger.jsonl` — what actually happened (append-only).

Every prior ships with an `evidence` label (`guess` / `anecdote` / `observed` /
`measured`) that controls how much the simulator trusts it. Replace guesses with
your own observations as you gather them; until you do, the engine's precision
exceeds its accuracy.
