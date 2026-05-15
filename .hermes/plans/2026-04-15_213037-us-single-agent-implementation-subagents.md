# US Single-Agent Quant Implementation Subagent Plan

> For Hermes: planning only. Do not modify code yet. This document defines the subagent system for iterative redesign, implementation, review, and long-running backtest experiments on the US equity stack.

Goal: design a clean subagent system that can modify and audit the current US single-agent decision chain, run long backtests with explicit experiment names, use AAPL as a sentinel case, and still optimize for transferability to other US stocks rather than overfitting a single ticker.

Architecture: use a compact set of specialized subagents with clear boundaries. Separate architecture/design, implementation, evaluation, and generalization policing. The system should support long experiment cycles, repeated review, and optional training/memory modules without becoming bloated.

Tech stack: delegate_task, file/terminal tools, repo at /Users/susu/Desktop/NIPS2026/eggy, backend US backtest pipeline, long-running experiments, backtest-only scope.

---

## Core design principles

1. AAPL is a sentinel, not the optimization target.
- We can require that every iteration runs an AAPL experiment for observability and debugging.
- But every accepted change must also pass transfer checks on a holdout basket of other US stocks or datasets.
- No feature, prompt, memory, or rule may encode ticker-specific logic for AAPL.

2. Long experiments must be first-class.
- Subagents must assume each meaningful experiment may take a long time.
- Experiment orchestration, naming, metadata logging, and result triage need a dedicated owner.

3. Keep the architecture lean.
- Use the minimum number of subagents necessary.
- Avoid a giant swarm.
- Each subagent must own a distinct failure mode.

4. Changes are allowed to be large.
- The current decision chain can be heavily altered.
- We are not constrained to preserve the current two-pass LLM structure if a better bounded design emerges.

5. Every iteration must be measurable.
- Every experiment needs a stable experiment_name.
- Every accepted change must beat at least one relevant baseline and not collapse on transfer tests.

---

## Proposed subagent set

I recommend 6 subagents total. This is enough to cover architecture, implementation, evaluation, generalization, and long-run experiment ops without being redundant.

### Subagent 1: Research Architect

Objective:
Own the evolving target architecture for the US single-agent stack.

Responsibilities:
- Convert research findings and prior audits into repo-specific design decisions.
- Decide whether each iteration should change:
  - opportunity set construction
  - research packet/context design
  - underwriting logic
  - deterministic portfolio construction
  - memory/retrieval design
  - execution/rebalancing behavior
  - evaluation protocol
- Produce the per-iteration spec before code changes start.
- Keep the design bounded and non-bloated.

Inputs:
- prior research memos
- current repo structure
- prior experiment results
- reviewer feedback

Outputs:
- iteration design memo
- success criteria for the iteration
- files/modules likely to change
- expected effect on single-name and multi-name modes

Why needed:
Without a dedicated architect, the implementation subagents will drift into local fixes instead of coherent system improvement.

Recommended toolsets:
- file
- terminal

---

### Subagent 2: Strategy Implementer

Objective:
Implement the architectural iteration in the codebase.

Responsibilities:
- Modify the US decision chain according to the current spec.
- Keep code changes bounded and coherent.
- If a training/memory module is introduced, integrate it cleanly.
- Add or adjust experiment naming hooks if needed.
- Prepare the system so that long backtests can be launched reproducibly.

Expected work areas:
- backend/app/services/us_backtest_service.py
- backend/app/services/backtest_service.py
- backend/app/services/us_decision_agent.py
- backend/app/services/us_research_context.py
- backend/app/services/event_engine.py
- backend/app/services/risk_engine.py
- backend/app/strategies/runtime.py
- relevant providers/repositories/schemas

Outputs:
- code changes
- any required config knobs
- notes on migration / assumptions

Why needed:
This is the main builder. It should not be responsible for deciding whether the architecture itself is good.

Recommended toolsets:
- file
- terminal

---

### Subagent 3: Code & Logic Reviewer

Objective:
Review each implementation pass for correctness, architecture alignment, and subtle logic bugs.

Responsibilities:
- Verify the implementation matches the iteration design memo.
- Review for:
  - PIT correctness
  - execution correctness
  - clean interaction between agent, risk, and execution
  - memory/retrieval safety
  - whether experiment naming is wired correctly
- Flag silent architecture regressions, not just syntax bugs.
- Explicitly check single-name and multi-name paths.

Outputs:
- PASS / FAIL review
- critical issues
- important issues
- recommended fixes before experiments run

Why needed:
The repo’s current main failure is architectural correctness, not just coding style. This reviewer protects against shipping invalid experiments.

Recommended toolsets:
- file
- terminal

---

### Subagent 4: Experiment Runner & Benchmark Operator

Objective:
Own long-running experiment execution and benchmark discipline.

Responsibilities:
- Launch experiments with explicit, structured experiment names.
- Ensure each iteration runs:
  1. a required AAPL sentinel backtest
  2. at least one baseline comparison
  3. at least one transfer/generalization batch
- Manage long-running backtests and collect results.
- Keep an experiment registry for the current campaign.
- Re-run failed or incomplete experiments safely.

Experiment naming convention:
Use a strict scheme such as:
- ussa_v{iteration}_{variant}_{dataset}_{mode}_{symbolscope}_{datewindow}

Examples:
- ussa_v03_execfix_rulebaseline_localcache_single_aapl_2025q4-2026q1
- ussa_v03_execfix_agent_localcache_single_aapl_2025q4-2026q1
- ussa_v03_execfix_agent_localcache_multi_holdout7_2025q4-2026q1
- ussa_v04_revisions_agent_alpaca_multi_holdout10_2024-2025

Required per iteration:
- baseline experiment name
- candidate experiment name
- AAPL sentinel experiment name
- holdout basket experiment name

Outputs:
- launched experiments
- collected metrics
- per-iteration experiment table

Why needed:
Experiments are long-running and central to progress. This should not be mixed into architecture or code review duties.

Recommended toolsets:
- terminal
- file

---

### Subagent 5: Generalization Guard

Objective:
Prevent the system from becoming “AAPL-optimized but useless elsewhere.”

Responsibilities:
- Define and maintain holdout validation policy.
- Review new features/prompts/memory modules for ticker-specific leakage or overfitting.
- Require that any improvement on AAPL is checked against a broader validation basket.
- Inspect whether a change is merely exploiting one ticker’s path or whether it improves the decision framework.

Transfer protocol:
Every promising iteration must be checked on:
- AAPL sentinel
- at least 5-10 additional US symbols from different sectors/style buckets
- preferably more than one dataset path if available

Suggested holdout basket categories:
- megacap tech: MSFT, NVDA
- financials: JPM
- energy: XOM
- healthcare: UNH or similar if available
- consumer/discretionary: AMZN/TSLA/etc.
- plus sector ETF or benchmark-relative sanity checks

Acceptance principle:
- AAPL improvement is necessary for the requested workflow
- but insufficient for accepting a change
- a change must show non-trivial transferability

Outputs:
- overfitting risk assessment
- transfer verdict
- suggested holdout expansions

Why needed:
This is the explicit mechanism that enforces your requirement: do not optimize only for AAPL.

Recommended toolsets:
- file
- terminal

---

### Subagent 6: Performance Analyst & Iteration Planner

Objective:
Turn experiment results into the next iteration decision.

Responsibilities:
- Compare the candidate variant vs baselines and prior variants.
- Diagnose whether gains/losses came from:
  - better candidate generation
  - better underwriting
  - better sizing/rebalancing
  - lower turnover
  - reduced leakage
  - accidental concentration
  - data-source artifacts
- Recommend whether to:
  - keep the iteration
  - rollback it
  - narrow it
  - expand it
  - start a new branch of experiments
- Define the next iteration hypothesis.

Outputs:
- iteration performance memo
- recommended next-step experiment plan
- “accept / reject / modify” verdict for the current variant

Why needed:
Without a dedicated analyst, the loop degenerates into random code changes plus long experiments.

Recommended toolsets:
- file
- terminal

---

## How the 6 subagents work together

### Phase 0: Campaign setup
Subagent 1 (Research Architect)
- defines the first implementation target
- picks one bounded architectural improvement
- defines success criteria and experiment package

### Phase 1: Build
Subagent 2 (Strategy Implementer)
- makes the code changes for that iteration

### Phase 2: Review
Subagent 3 (Code & Logic Reviewer)
- checks correctness before expensive experiments start

### Phase 3: Run experiments
Subagent 4 (Experiment Runner & Benchmark Operator)
- launches long backtests
- uses structured experiment names
- ensures baseline + AAPL sentinel + holdout basket are all run

### Phase 4: Transfer policing
Subagent 5 (Generalization Guard)
- checks whether the apparent gain is portable beyond AAPL
- blocks acceptance if it is ticker-specific or structurally suspicious

### Phase 5: Learn and loop
Subagent 6 (Performance Analyst & Iteration Planner)
- analyzes outcomes
- recommends next hypothesis
- hands back to Subagent 1

This forms a closed improvement loop.

---

## Why this set is not redundant

Subagent 1 vs 6
- 1 decides architecture before coding
- 6 decides next step after evidence arrives

Subagent 2 vs 3
- 2 builds
- 3 reviews and blocks bad logic before costly experiments

Subagent 4 vs 5
- 4 runs experiments and gathers data
- 5 ensures those results are not just AAPL overfit

This separation is important because your task is explicitly iterative and experiment-heavy.

---

## Required experiment policy

Every iteration must include these experiment classes.

### Class A: baseline
Purpose:
- compare against prior best and/or rule baseline

Examples:
- current repo baseline
- rules-only baseline
- previous accepted best variant

### Class B: AAPL sentinel
Purpose:
- fast interpretability and debugging on a known single-name path

Important:
- this is required for visibility
- but not enough for acceptance

### Class C: transfer basket
Purpose:
- prevent ticker-specific overfitting

Minimum acceptance basket:
- 5-10 non-AAPL US names from multiple sectors

### Class D: multi-name portfolio test
Purpose:
- ensure portfolio construction works, not just single-name conviction

### Class E: robustness / ablation
Purpose:
- verify which module actually caused improvement

---

## Candidate iteration types the architect can choose from

To keep the loop clean, the architect should only choose one main iteration type at a time.

1. Execution-correctness iteration
- true rebalance to target
- no signal changes yet

2. Candidate-set iteration
- widen or restructure opportunity set
- incumbents + event-driven candidates + broad prescore

3. Underwriting iteration
- revise agent schema / packet design / thesis output

4. Deterministic portfolio-construction iteration
- move weight logic out of LLM and into deterministic allocator

5. Memory/retrieval iteration
- leak-safe analog retrieval or thesis ledger introduction

6. Feature/data iteration
- revisions / guidance / transcript / sector-relative / post-event drift / ownership features

7. Calibration/evaluation iteration
- confidence calibration, walk-forward, holdout redesign

Each iteration should primarily touch one of these, with small supporting changes only.

---

## Acceptance criteria for any variant

A variant can only be accepted if:

1. Correctness
- no known PIT leakage
- no broken execution semantics
- no silent mismatch between intended and realized portfolio behavior

2. Naming and reproducibility
- all experiments have structured experiment_name values
- variant is traceable to a code/config state

3. AAPL sentinel
- AAPL run is completed and interpretable

4. Transferability
- non-AAPL holdout basket also improves or at least remains strong
- no sign of ticker-specific logic

5. Baseline superiority
- beats relevant baseline(s) on chosen metrics

6. Robustness
- not purely the result of one narrow window or one lucky path

---

## What not to do

1. Do not create a separate subagent for every tiny module.
That would be noisy and redundant.

2. Do not optimize directly for AAPL-only behavior.
AAPL is a sentinel test, not the target objective.

3. Do not let the implementer run long experiments without pre-review.
Too expensive and error-prone.

4. Do not let the experiment runner decide whether the architecture is good.
It only runs and collects.

5. Do not accept a result without a transfer verdict from the Generalization Guard.

6. Do not add memory/training modules unless they clearly serve one of:
- better opportunity scoring
- better thesis persistence
- better calibration
- better transfer

---

## Minimal viable subagent loop

If we want the leanest working version, the campaign can start with this order:

1. Research Architect
2. Strategy Implementer
3. Code & Logic Reviewer
4. Experiment Runner & Benchmark Operator
5. Generalization Guard
6. Performance Analyst & Iteration Planner

Then repeat.

This is the smallest complete loop that satisfies your requirements.

---

## First recommended campaign sequence

Iteration 1:
- execution-correctness first
- get target rebalancing and experiment naming correct

Iteration 2:
- candidate-set widening + incumbents as first-class objects

Iteration 3:
- replace LLM raw weighting with deterministic portfolio constructor

Iteration 4:
- leak-safe memory / thesis ledger

Iteration 5:
- revisions + guidance persistence + post-event drift

Iteration 6:
- sector-relative + regime-conditioned features

Iteration 7:
- transcript semantics / ownership / buyback / issuance

This sequence keeps the structure clean and avoids building alpha modules on top of broken execution.

---

## Final note

This 6-subagent design is intentionally compact.
It gives you:
- one architect
- one builder
- one correctness gate
- one long-experiment operator
- one anti-overfitting guard
- one learning/iteration analyst

That is enough to run a serious iterative research-and-improvement campaign without turning the system into an unmanageable swarm.
