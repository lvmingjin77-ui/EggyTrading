# US Single-Agent Quant — Next Optimization Plan

> For Hermes: planning/design only in this document. Do not modify code from this file alone.

Goal: define the next optimization wave and the subagent structure after Iteration 1, based on the observed fact that AAPL sentinel experiments on both FMP and hetero_trade_mas datasets show no performance improvement versus the rule baseline.

Architecture: keep the current move toward a true single-agent system, but stop treating the problem as “better ranking.” The next step should explicitly target single-name state transitions, trade deadbands, and conviction-to-cash discipline so that the agent can produce materially different, measurable portfolio behavior without overfitting to AAPL.

Tech Stack: existing FastAPI backend, current US backtest services, deterministic portfolio constructor, long-running experiment workflow, delegate_task subagents.

---

## Current empirical diagnosis

Observed experiments:

1. FMP AAPL rule
- total_return: 0.2586
- sharpe: 1.5183

2. FMP AAPL agent
- total_return: 0.2586
- sharpe: 1.5183

3. HTM AAPL rule
- total_return: 0.2727
- sharpe: 1.4085

4. HTM AAPL agent
- total_return: 0.2727
- sharpe: 1.4085

Conclusion:
- The current Iteration 1 architecture is more correct than before, but it does not yet generate a trading path that differs meaningfully from the baseline in single-name AAPL mode.
- The system is still too close to “always mostly own AAPL when AAPL is the only candidate” and therefore cannot generate alpha relative to the baseline.

Most likely root causes:
1. Single-name mode lacks a true state machine.
2. The system has no meaningful deadband / minimum trade threshold, so many tiny conviction shifts create noisy micro-trades rather than decisive portfolio state changes.
3. Cash is not a sufficiently strong competitor to the candidate in single-name mode.
4. The agent can produce richer thesis text, but that thesis is not yet translated into materially different hold/de-risk/exit behavior.
5. The current data layer still lacks several high-value US event-driven features, but before solving that, single-name decision mechanics must be sharpened.

---

## Optimization philosophy for the next wave

Do not immediately jump to a huge feature expansion.

Instead, prioritize this sequence:

1. Make single-name behavior structurally different from the rule baseline.
2. Reduce useless trade churn.
3. Make cash and de-risking first-class actions.
4. Only then add richer US-specific alpha features.

This is the shortest route to proving that the system is actually acting as a single agent rather than a cosmetically richer reranker.

---

## Recommended next optimization wave

### Optimization Theme A: Single-name conviction state machine

Objective:
Replace the current de facto “candidate exists -> near-full allocation” behavior with a real state machine.

Target states:
- FLAT
- ENTER
- HOLD
- DE_RISK
- EXIT

State semantics:
- FLAT: no exposure, cash preferred
- ENTER: candidate edge is strong enough to initiate risk
- HOLD: existing thesis remains valid, no large adjustment needed
- DE_RISK: thesis weakened or regime worsened; reduce exposure but do not fully exit
- EXIT: thesis invalidated or cash clearly dominates

Required transition drivers:
- conviction score
- evidence quality
- catalyst freshness
- thesis age / decay
- invalidation triggers
- regime compatibility
- unrealized PnL context only as a secondary modifier, never the primary reason

Why this matters:
- Right now, single-name mode does not separate “still valid hold” from “reduce risk” strongly enough.
- Without these states, agent output remains too similar to rule behavior.

---

### Optimization Theme B: Trade deadband / minimum trade threshold

Objective:
Stop translating tiny belief changes into tiny trades.

Candidate mechanisms:
1. Weight deadband
- if target weight change < x%, do not trade

2. Quantity deadband
- if proposed share delta < y shares, do not trade

3. Conviction hysteresis
- require stronger evidence to change state than to maintain state
- example:
  - FLAT -> ENTER needs score >= 0.72
  - HOLD -> EXIT only if score <= 0.38 or invalidation fires
  - HOLD -> DE_RISK if score enters intermediate weak band

4. Thesis persistence window
- if thesis is intact and no invalidation occurs, do not re-trade simply because rank wiggles slightly

Why this matters:
- Current AAPL runs show many 1-share oscillations.
- That means the system is too sensitive to low-value state changes.
- Reducing churn should produce cleaner differentiation between agent and rule behavior.

---

### Optimization Theme C: Cash as a real competitor

Objective:
Make cash/de-risking a genuine action in single-name mode.

Current problem:
- Even when the agent writes cautious language, the portfolio behavior still mostly stays heavily invested.

Required changes:
1. Explicit cash hurdle
- A candidate must exceed a threshold to justify deployment

2. Separate enter threshold from hold threshold
- Enter should be harder than hold
- This prevents weak candidates from getting full exposure just because they are the only name available

3. De-risk ladder
- full size
- partial size
- flat
rather than binary in/out only

4. Thesis expiry
- if no confirming evidence arrives within horizon, downgrade to DE_RISK or EXIT

Why this matters:
- For single-name US stock decisions, “AAPL vs cash” is the real decision.
- This is where the agent should create alpha relative to a rule strategy that is almost always long.

---

### Optimization Theme D: Thesis lifecycle and invalidation enforcement

Objective:
Make the thesis object causally relevant to trading.

Needed upgrades:
1. Thesis age tracking
2. Expiry/degradation logic
3. Explicit invalidation triggers mapped to state transitions
4. Persist recent thesis state into next rebalance

Examples:
- enter on catalyst confirmation
- hold while catalyst persists
- de-risk after decay without confirmation
- exit if invalidation happens or catalyst reverses

Why this matters:
- The current system records thesis-like fields, but they do not yet create a robust lifecycle.
- Without lifecycle, the agent is still effectively re-deciding from scratch every rebalance.

---

### Optimization Theme E: Only after A-D, add richer alpha features

Second-tier additions after the state machine is working:
- estimate revision features
- guidance / surprise persistence
- post-event drift features
- sector-relative strength
- transcript semantics
- ownership / buyback / issuance events

These will matter, but they should be layered onto a sharper single-name action engine.

---

## Recommended subagent design for the next wave

I recommend 5 active subagents for the next optimization round. This is slightly leaner than the previous 6-agent campaign, because we now know the immediate bottleneck is inside single-name decision mechanics rather than broad campaign setup.

### Subagent 1: Single-Name Decision Architect

Objective:
Design the new single-name decision engine.

Owns:
- state machine design
- threshold design
- deadband / hysteresis rules
- cash-vs-candidate decision semantics
- thesis lifecycle semantics

Deliverables:
- formal state machine
- threshold table
- transition logic
- expected files/classes to modify
- acceptance metrics for single-name improvement

Why needed:
This is now the highest-leverage design problem.

Toolsets:
- file
- terminal

---

### Subagent 2: Strategy Implementer

Objective:
Implement the approved state-machine/deadband/thesis-lifecycle changes.

Owns:
- code changes in decision layer / constructor / execution threshold logic
- any small schema changes needed
- telemetry additions if needed

Likely files:
- backend/app/services/us_portfolio_constructor.py
- backend/app/services/us_decision_agent.py
- backend/app/services/backtest_service.py
- backend/app/schemas.py
- possibly new helper module for state transitions

Why needed:
This is the builder.

Toolsets:
- file
- terminal

---

### Subagent 3: Correctness Reviewer

Objective:
Review the new single-name decision mechanics before expensive experiments.

Must verify:
- state transitions are coherent
- deadband does not silently break execution
- de-risk / exit / flat behavior really results in changed holdings
- no PIT regressions
- telemetry still matches actual execution

Deliverables:
- PASS / FAIL
- critical issues
- important issues

Why needed:
We cannot afford long experiments on invalid state logic.

Toolsets:
- file
- terminal

---

### Subagent 4: Experiment Runner & Comparator

Objective:
Run the next experiment package and compare against baseline.

Must run at least:
1. AAPL rule baseline (existing or re-run if config changes)
2. AAPL agent next-iteration
3. one non-AAPL single-name check (MSFT or NVDA recommended)
4. one small multi-name sanity run

Naming convention:
Keep the same pattern, bump iteration/config:
- USQ|iter=2026Q2_i002|scn=aapl_sentinel|mode=agent|ds=...|cfg=c02|model=...
- USQ|iter=2026Q2_i002|scn=msft_sentinel|mode=agent|ds=...|cfg=c02|model=...
- USQ|iter=2026Q2_i002|scn=portfolio_multi|mode=agent|ds=...|cfg=c02|model=...

Why needed:
Need clean experiment bundle and direct before/after comparison.

Toolsets:
- terminal
- file

---

### Subagent 5: Performance Diagnostician

Objective:
Explain whether the new iteration truly improved behavior.

Must answer:
- Did single-name behavior diverge from baseline?
- Was improvement due to fewer micro-trades?
- Did cash/de-risk states appear meaningfully?
- Did thesis lifecycle actually matter?
- Did non-AAPL hold up?

Deliverables:
- diagnosis memo
- recommendation: accept / reject / iterate again
- next optimization suggestion if still weak

Why needed:
Without this role, we only compare return numbers and miss structural learning.

Toolsets:
- file
- terminal

---

## Next experiment package

### Required experiment bundle for next optimization

1. AAPL rule baseline
- existing baseline can be reused if config-identical
- if c02 changes behavior materially, rerun baseline under c02

2. AAPL next-iteration agent
Goal:
- must now produce a different trade path than baseline
- not necessarily always higher return, but must show meaningful behavioral differentiation

3. MSFT or NVDA single-name agent
Goal:
- ensure single-name logic is not becoming AAPL-specific

4. Small multi-name sanity run
Suggested:
- hetero_trade_mas_cache_us_v1
- symbols: AAPL, MSFT, NVDA, TSLA
Goal:
- verify single-name improvements did not break broader portfolio logic

### Primary metrics for the next wave

Not just return:
1. total_return
2. sharpe_ratio
3. max_drawdown
4. trade_count
5. average holding duration
6. fraction of time in cash / de-risk state
7. number of state transitions
8. average trade size
9. number of tiny trades removed vs prior iteration

### Single-name acceptance criteria

AAPL agent should satisfy all of:
- trade path differs materially from current c01 baseline/agent path
- tiny-trade count drops materially
- cash/de-risk states are actually used when evidence weakens
- no collapse in total_return or Sharpe
- ideally improved risk-adjusted performance

Non-AAPL check should satisfy:
- same logic runs cleanly
- no symbol-specific assumptions
- behavior remains coherent

---

## Files likely to change in the next iteration

High probability:
- backend/app/services/us_portfolio_constructor.py
  - add state-machine aware sizing
  - add deadband / hysteresis logic
  - add enter/hold/de-risk/exit thresholds

- backend/app/services/us_decision_agent.py
  - ensure LLM output or parser can support richer state transitions cleanly

- backend/app/services/backtest_service.py
  - honor deadband / minimum trade threshold in execution layer if constructor emits small changes

- backend/app/schemas.py
  - if needed, add explicit state or transition telemetry fields

Optional helper file:
- backend/app/services/us_single_name_state_machine.py
  - if logic becomes too dense inside constructor

---

## What should be deferred

Do NOT do these in the immediate next wave:
1. giant feature expansion
2. transcript pipeline overhaul
3. multi-agent debate architecture
4. RL portfolio optimizer
5. huge memory system rebuild
6. live-trading prep

Those are all secondary until single-name decision mechanics are made meaningful.

---

## Risks and tradeoffs

1. More conservative entry logic may initially lower raw return
That is acceptable if:
- Sharpe improves
- drawdown improves
- trade quality improves
- non-AAPL transfer improves

2. Overly strong deadbands may suppress useful adaptation
This is why the next wave needs explicit diagnostics, not just a code change.

3. Single-name improvements may not immediately translate to multi-name gains
That is acceptable for one iteration, as long as multi-name is not harmed materially.

---

## Recommended execution order

1. Single-Name Decision Architect
2. Strategy Implementer
3. Correctness Reviewer
4. Experiment Runner & Comparator
5. Performance Diagnostician

Repeat until:
- AAPL agent is structurally different and stronger
- at least one non-AAPL single-name check also looks good
- then move to richer alpha feature expansion

---

## Final recommendation

The next optimization wave should not be “more intelligence.”
It should be:
“make the agent’s single-name conviction actually control portfolio state.”

That means the next round should focus on:
- state machine
- deadband
- cash competition
- thesis lifecycle

Once that works, adding richer US alpha features will have a much better chance of translating into higher returns rather than just prettier research cards.
