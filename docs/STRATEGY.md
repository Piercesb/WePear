# Strategy: how this engine thinks about making $100,000 in six months

## 1. The article you sent, and what it actually says

The link — [finance.biggo.com/news/8d2088ca2c5e7244](https://finance.biggo.com/news/8d2088ca2c5e7244)
— is not a trading article, despite sitting on a finance site. It is coverage of
Jeff Dean (Google's chief scientist) on the Y Combinator Startup Podcast, and
its content is about where AI capability is going. Its central claims:

- **The 0% rule.** *"Look for something where the model succeeds 0% or 1% of the
  time, not 20%."* If a frontier model already does your task 20% of the time,
  the capability is present and scale will finish the job — probably before you
  ship. The durable opportunities are where models fail outright today.
- **Progress is shifting from models to systems.** The next wave comes from
  inference hardware, and from *context engineering* — retrieval, memory, tool
  use, agent orchestration. Everything outside the weights.
- **Automated experimentation compounds.** His example: a quantum-chemistry
  simulation that ran overnight, approximated by a neural network and
  accelerated ~300,000×, enabling a screen of ten million molecular
  configurations.

So the article is not a money-making method. It is a **targeting heuristic**,
and a good one. Translated into commercial terms: *sell into the gap where
general models fail, because that is the only place your margin is defensible.*
If a buyer can solve their problem by pasting it into a chat window, you have no
pricing power, and whatever you build gets commoditised on the next release.

That heuristic is why every venture in `data/ventures.json` carries a
`zero_percent_score`, and why the catalog is built as a barbell.

## 2. What this engine is, and what it is not

**It is not a trading bot, and it does not predict markets.** Nothing here
forecasts a price. If a reliable ML system existed that turned a modest account
into $100k in six months, the person holding it would run it quietly, not
publish it — the strategy's capacity is the constraint, and sharing it destroys
the edge. Any repository that offers you one is selling something.

**What it is:** a decision engine for converting *your hours and your capital*
into cash, under explicit uncertainty. It says three things a spreadsheet cannot:

1. **What the goal actually requires** — the run-rate arithmetic, ramp included.
2. **The probability you hit it** from where you are standing, with your skills,
   your hours, and your runway — not a point estimate, a distribution.
3. **Which single input is holding that probability down**, and what changing it
   is worth per hour invested.

The honest headline: with $100,000 in six months as the target, the engine's
answer for most starting positions is a probability well under 50%. That is not
a defect. Any tool that reports 90% for this goal is lying to you, and the
expensive kind of lie — the kind you quit a job on.

## 3. The strategy the engine encodes

### 3.1 The barbell

The catalog deliberately spans two extremes, and holds nothing in the middle:

| | Ballast (low `zero_percent_score`) | Exploration (high `zero_percent_score`) |
|---|---|---|
| Examples | data pipeline contracts, fractional engineering | eval harnesses, agent audits, context retainers |
| Margin | commodity, eroding | defensible while the gap persists |
| Certainty | high — buyers are used to paying | low — you must create the category |
| Ceiling | capped at your billable hours | compounds |
| Role | pays rent, funds the runway | the actual thesis |

Neither half works alone. Pure ballast never compounds and caps out at hours
sold. Pure exploration runs out of money before it lands. The engine allocates
across both, and the ratio it picks is driven by your runway: thin runway pushes
hours toward ballast, deep runway pushes them toward exploration. That is the
correct response, and it is arithmetic rather than temperament.

### 3.2 Hours are the denominator, always

Revenue is not comparable across ventures. A $20,000 contract that consumes 300
hours is worse than a $6,000 one that consumes 40. Every ranking in this engine
is **profit per operator-hour**, because hours are the binding constraint and
the only resource you cannot buy more of.

This has a corollary the engine enforces: **your own time is priced into CAC.**
If you do not charge yourself for the hours spent selling, every venture looks
profitable, because its largest input is free.

### 3.3 The ramp tax

"$100,000 in six months" does not mean "$16,667 per month."

Revenue ramps. Under a logistic ramp reaching half its ceiling at month 2.5, the
six-month window collects only about 3.9 ceiling-months of revenue, not 6. Add
margin and the target run rate is roughly **1.9× the naive figure** — about
$32,000/month, and you need to be there by roughly the halfway point.

```
python -m engine runrate --goal 100000 --weeks 26
```

Most six-month plans fail because they were built against $16,667/month. The
arithmetic is in `economics.cumulative_factor`, with a closed form
(`[softplus(k(H-m)) - softplus(-km)] / k`) tested against numerical integration.

### 3.4 Pre-commitment beats willpower

Every venture gets a **charter** with dated kill criteria, derived from its own
sales cycle, written before it starts. Week 5: five qualified conversations.
Week 9: money in the account. Miss it, and the decision was already made.

This exists because the decision at week 14 is made by someone who has sunk
sixty hours into the venture and would very much like it to work. The charter
takes the decision away from that person and gives it to you, now, while you are
calm. That is what "fortitude" means here — not endurance, but *the capacity to
keep functioning when the forecast turns out to be wrong.*

## 4. The skills required — and the order to build them

The brief asked what skills this takes. The engine answers this as arithmetic,
not as a list, because a list cannot tell you what to learn *first* — and
learning order is the whole game on a six-month clock.

### 4.1 Why order matters more than coverage

Skills combine **geometrically, not additively** (`skills.capability`). They are
complements. An operator who is world-class at delivery and hopeless at sales
does not perform averagely — they perform close to zero, because no work
arrives. Capability then multiplies through three stages of the funnel (lead
generation, close rate, delivery speed), so a capability of 0.5 does not halve
your income, it cuts it to roughly an eighth.

That non-linearity means the highest-value skill is almost never the one you are
best at. It is your **weakest critical** one.

### 4.2 The four families

**Commercial — the usual binding constraint.** Outbound (180h to competence),
discovery (120h), pricing (90h), scoping (80h). Most technically strong
operators sit near 0.2 here and it caps everything downstream. Note that
outbound has a **9-month half-life** — the fastest-decaying skill in the graph.

**Technical — where the 0% rule bites.** Eval design (250h), context engineering
(300h), production systems (600h), data engineering (400h). Context engineering
carries an 18-month half-life because the substrate moves; systems engineering
has a 60-month one. That asymmetry is worth internalising: the fashionable
skills expire, the boring ones compound.

**Operational — contributes nothing, prevents catastrophes.** Delivery
management (150h), business ops/contracts/tax (100h). Unpaid invoices and a
surprise tax bill are the two most common ways a nominally successful six months
ends with no money.

**Distribution — pay now, collect later.** Writing (200h), audience building
(350h). Near-zero return inside six months, large return after eighteen. This is
why every product-shaped venture scores badly on this clock: the constraint is
distribution, not the product.

### 4.3 Let the engine rank them

```
python -m engine skills
```

It perturbs one skill at a time, re-simulates, and reports **dollars unlocked
per hour of study** — valued against the plan you are actually about to run, not
against generic usefulness. Typical output for a strong engineer with weak
commercial skills:

```
Discovery and qualification:            0.30 -> 0.80 (66h,  +$6,449, $97/learning-hour)
Project delivery under commitment:      0.60 -> 0.80 (39h,  +$3,641, $94/learning-hour)
Pricing and packaging:                  0.25 -> 0.80 (53h,  +$4,611, $87/learning-hour)
Cold outbound and pipeline generation:  0.15 -> 0.80 (117h, +$8,452, $72/learning-hour)
Production systems engineering:         0.85 -> 1.00 (137h, +$2,936, $21/learning-hour)
```

Read the last line carefully. Getting *better at the thing you are already best
at* is worth about a fifth of learning to run a discovery call. This is the most
common and most expensive misallocation of effort in the entire problem, and it
is comfortable, which is why people keep making it.

## 5. What the engine learns, and how

Each venture is a bandit arm; its payoff is profit per hour. Beliefs are
normal-normal posteriors on log dollars, sampled by **Thompson sampling** to
decide what to try, updated by Bayes from the ledger.

**Why not a neural network.** Six months of weekly data gives you roughly twenty
observations per venture. Anything with more parameters than that fits noise and
does so confidently. The hard part here is not function approximation — it is
explore/exploit under tiny samples, which is precisely what Thompson sampling is
for and provably near-optimal at. There is also a structural reason: a regressor
learns what *did* happen, while this learns what *would* happen under
allocations you have never tried, because the simulator supplies the
counterfactual. That is the difference between reporting history and planning.

Exploration falls out of the posterior variance rather than being bolted on as
an epsilon, so it decays at exactly the right rate: arms you know little about
produce wild draws and get tried; arms you have measured produce tight ones and
get exploited.

### 5.1 The calibration loop

The dominant error in any six-month revenue plan is not variance — variance
averages out. It is **systematic optimism** about how many people say yes and
how fast, and that does not average out.

So the engine scores your own forecasts. Log a prediction whenever you send a
proposal; log the outcome when it resolves. The engine computes your bias and
derives an `optimism_haircut` applied to lead and close rates in every future
simulation. It combines the conversion signal and the deal-size signal by taking
**the more conservative of the two, not the average** — a good deal-size
estimate must not be allowed to mask a bad conversion estimate.

The haircut is bounded to [0.5, 1.0]. It can never exceed 1.0, because a lucky
fortnight must not be allowed to inflate your forecasts.

## 6. Honest limitations

- **The priors are invented.** Every number in `ventures.json` is a starting
  belief, labelled with its `evidence` level, and the simulator widens the
  spread for weak evidence. They are plausible for a strong technical operator
  in 2026; they are not measurements. Replace them with your own — that is what
  the ledger is for, and until you do, the engine's precision exceeds its
  accuracy.
- **The simulator is a model of a services funnel.** It handles leads, close
  rates, delivery capacity, churn, payment lag, and concurrency caps. It does
  not model referrals compounding, reputation effects, partnerships,
  seasonality, or a client who simply refuses to pay.
- **`p_goal` is conditional on the priors being roughly right.** It is a good
  relative signal for comparing plans and a weak absolute one. Trust the
  ranking; treat the level with suspicion until calibration data exists.
- **It cannot tell you whether you will actually do the outbound.** This is the
  real failure mode, and no amount of arithmetic addresses it. The charters are
  the closest thing to a defence.

## 7. What to do on Monday

1. `python -m engine init-profile`, then rate yourself honestly. Harshly. An
   inflated profile produces an inflated plan, and the plan is the thing you
   were going to act on.
2. `python -m engine runrate` — internalise the real number.
3. `python -m engine plan` — read the BLOCK items before anything else.
4. `python -m engine skills` — start on the top-ranked gap this week.
5. Log everything: hours, conversations, proposals, wins, losses, cash. Log a
   forecast with every proposal you send.
6. `python -m engine review` every Monday. Watch `required_weekly_from_here`.
   Its *rate of climb* is a far earlier warning than the cumulative total.
7. Honour the charters. That is the entire discipline.

## Sources

- [Jeff Dean: Target Problems Where AI Succeeds 0% of the Time — BigGo Finance](https://finance.biggo.com/news/8d2088ca2c5e7244)
- [Jeff Dean: The Hidden 1,000X Energy Gap in AI — Y Combinator Startup Podcast](https://finance.biggo.com/podcast/8d2088ca2c5e7244)
- [Jeff Dean's Lecture for YC AI — Y Combinator](https://www.ycombinator.com/blog/jeff-deans-lecture-for-yc-ai/)
- [Google Chief Scientist Jeff Dean: Slashing AI Inference Latency by 50x — BigGo Finance](https://finance.biggo.com/news/eb483735-e289-4bd3-a0b3-823936413d37)
