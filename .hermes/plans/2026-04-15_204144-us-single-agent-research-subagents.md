# US Single-Agent Quant Research Subagent Plan

> For Hermes: this phase is planning only. Do not modify application code yet. Use delegated subagents to produce evidence, critique the current US workflow, and converge on a high-quality backtest-only single-agent redesign.

Goal: design a precise subagent research program to identify state-of-the-art US equity quant methods, especially single-agent or agentic decision systems, and translate that evidence into a concrete redesign of this repo’s current US decision chain for both single-name and multi-name backtests.

Architecture: use a small set of specialized subagents with non-overlapping mandates. Two subagents gather external evidence on methods and papers. Two subagents inspect the local codebase from different angles: pipeline/mechanics and alpha/research quality. One synthesis subagent converts findings into ranked modifications, experiments, and an implementation roadmap. The parent agent then reconciles conflicts and produces the final modification plan.

Tech stack: delegate_task, web/arXiv research, local code inspection under /Users/susu/Desktop/NIPS2026/eggy, backtest-only US equities.

---

## Why this subagent split

The current repo already has a clear US chain:
- import/providers -> candidate generation -> event/context enrichment -> two-stage LLM decision -> risk overlay -> next-open execution backtest
- the likely bottleneck is not one bug but a system-level mismatch between:
  1. research evidence from recent literature and strong practice,
  2. candidate-generation structure,
  3. agent context quality,
  4. portfolio construction/risk coupling,
  5. evaluation design.

A single generalist subagent would blur those issues. We want independent lines of attack and then a synthesis pass.

---

## Subagent set

### Subagent 1: Literature Scout — top-tier methods and benchmarks

Objective: identify strong recent methods for US equity prediction/portfolio construction from top venues and adjacent high-signal sources, with emphasis on methods relevant to single-agent or decision-making systems rather than pure factor baselines.

Primary question:
- What methods from NeurIPS/ICML/ICLR/KDD/AAAI/WWW/ACL/EMNLP/financial ML literature are most relevant to a backtest-only US single-agent stock selection system?

Focus:
- equity return prediction and cross-sectional ranking
- event-driven stock selection
- long-only portfolio construction from LLM/research outputs
- retrieval-augmented financial decision systems
- agentic decision pipelines if available
- state/action/observation formulations for daily equity trading
- methods with evidence of alpha or robustness on US equities

Deliverable:
- ranked table of 10-20 methods/papers
- for each: venue/year, task, data used, signal family, architecture, why relevant, what to borrow, what not to copy
- explicit notes on single-stock vs multi-stock implications
- shortlist of 3-5 methods most transferable to this repo

Constraints:
- prioritize methods from 2022-2026, but include older canonical work if still structurally important
- do not waste space on crypto or A-share specifics
- do not recommend live trading infrastructure

Recommended toolsets: web, terminal

Suggested prompt skeleton:
- Search top-tier and high-signal finance ML papers for US equity selection, event-driven ranking, LLM-for-finance, and agentic portfolio decision systems. Focus on transferable structure, not hype. Produce a ranked research memo tailored to a backtest-only long-only US stock single-agent system.

---

### Subagent 2: Agent Systems Researcher — single-agent architecture patterns

Objective: study how strong single-agent systems are structured in adjacent domains and in finance-like settings, then extract design patterns for a real single-agent decision loop.

Primary question:
- What distinguishes a true high-quality single-agent decision system from a “rules prefilter + LLM reranker” pipeline, and how should those ideas map into daily US stock backtests?

Focus:
- single-agent planning loops
- bounded tool use / retrieval use
- memory design for analog events
- separation or unification of underwriting and sizing
- confidence calibration and abstention
- explicit thesis/invalidation management
- portfolio state awareness and turnover-aware decision-making
- how to handle single-name vs multi-name action spaces within one agent

Deliverable:
- architectural principles memo
- comparison table: current repo vs true single-agent patterns
- anti-patterns currently present in repo structure
- proposed target agent loop with state, observation, memory, action, and guardrails
- special section for single-name mode and multi-name mode

Constraints:
- keep recommendations compatible with backtests and deterministic evaluation
- avoid general-purpose “autonomous agent” fluff unless it maps directly to stock decision quality

Recommended toolsets: web, terminal

Suggested prompt skeleton:
- Research architecture patterns for true single-agent decision systems and translate them into a daily US equity backtest setting. Emphasize practical structures that improve decision quality versus a candidate reranker architecture.

---

### Subagent 3: Codebase Forensics — current US pipeline and failure modes

Objective: perform a deep local audit of the existing US decision chain and identify structural bottlenecks, weak assumptions, and likely points of underperformance.

Primary question:
- Given the actual code, where does the current US pipeline constrain alpha, induce brittleness, or prevent the LLM from behaving like a real single agent?

Scope in repo:
- backend/app/services/us_backtest_service.py
- backend/app/services/backtest_service.py
- backend/app/services/us_decision_agent.py
- backend/app/services/us_research_context.py
- backend/app/services/us_agent_prompts.py
- backend/app/services/market_context.py
- backend/app/services/event_engine.py
- backend/app/services/risk_engine.py
- backend/app/strategies/runtime.py
- backend/app/strategies/factors.py
- providers affecting US data quality

Deliverable:
- exact decision-chain trace
- list of structural issues ranked by expected performance harm
- code-anchored evidence with file paths and function names
- separate diagnosis for:
  1. candidate generation,
  2. context construction,
  3. LLM decision schema,
  4. risk overlay,
  5. execution/backtest assumptions,
  6. data quality / point-in-time issues
- explicit callout of single-name pathologies and multi-name pathologies

Constraints:
- no code changes yet
- no A-share commentary except if a shared base class leaks design assumptions into US flow

Recommended toolsets: file, terminal

Suggested prompt skeleton:
- Audit the repo’s current US single-agent backtest pipeline as an adversarial reviewer. Identify system-level failure modes and rank them by expected damage to decision quality and backtest performance.

---

### Subagent 4: Alpha & Data Reviewer — signal quality, context quality, and evaluation leakage

Objective: inspect whether the current features, events, memory cases, and evaluation setup are adequate to support strong US equity decisions.

Primary question:
- Are the current candidate signals and research packets information-rich enough for a single agent to outperform, and if not, what exact missing data/feature/context pieces matter most?

Focus:
- candidate factor composition and whether it over-constrains search
- event taxonomy adequacy for US equities
- missing data families: revisions, guidance, earnings quality, transcript semantics, sector-relative features, regime labels, analyst estimate drift, post-event drift features, etc.
- whether memory_cases are actually useful analog retrieval or just superficial similarity
- whether benchmark/comparison design is enough to detect gains from agent improvements

Deliverable:
- feature/context gap analysis
- list of highest-value missing US-specific signals and event abstractions
- recommendation for what should be in a proper candidate packet for single-name and multi-name decisions
- evaluation upgrades for proving improvement, not just describing it

Constraints:
- ground every claim in either the codebase or external evidence
- focus on daily backtest feasibility

Recommended toolsets: file, web, terminal

Suggested prompt skeleton:
- Evaluate whether the current US signals, events, memory, and evaluation design are sufficient for strong single-agent stock decisions. Propose the minimum high-value upgrades that could materially improve backtest outcomes.

---

### Subagent 5: Synthesis Architect — redesign and experiment roadmap

Objective: synthesize the outputs of the first four subagents into a prioritized redesign for this repo.

Primary question:
- What exact redesign should this project implement next to become a high-quality backtest-only US single-agent quant decision system, and in what order?

Inputs:
- outputs from Subagents 1-4
- no fresh broad research unless needed to resolve conflicts

Deliverable:
- target architecture proposal
- prioritized change list: P0/P1/P2
- design differences for single-stock vs multi-stock mode
- revised decision-chain diagram
- experiment matrix to verify each modification
- “what not to build yet” section
- implementation sequencing for later coding phase

Constraints:
- must be specific to this repo rather than generic finance advice
- must separate “highest expected Sharpe/return impact” from “highest engineering leverage”
- should recommend a minimal viable redesign first, not a huge rewrite

Recommended toolsets: file, terminal

Suggested prompt skeleton:
- Using the prior research and code audit findings, produce a repo-specific redesign plan for a high-quality backtest-only US single-agent decision system. Prioritize changes by expected performance impact and implementation leverage.

---

## Execution order

Recommended order:
1. Subagent 1 and Subagent 2 in parallel
2. Subagent 3 and Subagent 4 in parallel
3. Parent agent compares findings, resolves tensions
4. Subagent 5 synthesizes into one redesign roadmap
5. Parent agent writes the final modification plan for implementation

Reason:
- external method evidence and local code diagnosis should be generated independently first
- synthesis is most valuable only after both literature and codebase critiques exist

---

## What each subagent must explicitly answer

Every subagent must include a section titled:
- Single-name implications
- Multi-name implications
- Highest-impact modifications for this repo
- Confidence and evidence quality

This prevents vague output and forces direct mapping to your stated goal.

---

## Parent-agent acceptance criteria for subagent outputs

A subagent result is acceptable only if it:
- is specific to US equities
- distinguishes research signal improvements from mere prompt tuning
- names exact files/functions when critiquing code
- proposes modifications that can be evaluated in backtests
- addresses both single-name and multi-name paths
- avoids live trading scope

Reject outputs that are generic, non-financial, or “LLM agent” fluff.

---

## Expected high-value questions the synthesis phase should resolve

1. Should candidate generation remain a rule-based prefilter, or be widened into an agent-owned search/ranking stage?
2. Should underwriting and portfolio construction remain two-stage, or be unified with explicit portfolio-state reasoning?
3. How should analog memory be redesigned so it captures event archetypes and post-event drift instead of shallow same-industry matches?
4. What new event/signal features are most likely to improve US equity results without exploding complexity?
5. How should single-name mode differ from multi-name mode in action space, conviction thresholds, cash policy, and replacement logic?
6. Which current constraints are helpful guardrails, and which ones are suppressing alpha?
7. What evaluation protocol will convincingly tell us whether the redesign truly improved performance?

---

## Final planned output after all subagents finish

The final parent deliverable should contain:
- concise diagnosis of why the current system is not yet a true single-agent quant system
- literature-backed target architecture
- exact modifications to current US pipeline
- distinct recommendations for single-name and multi-name
- a staged implementation plan for the next coding phase
- a backtest experiment suite to validate gains in return, Sharpe, drawdown, turnover, and robustness

---

## Recommended delegation batch structure

Batch 1:
- Task A: Subagent 1 Literature Scout
- Task B: Subagent 2 Agent Systems Researcher
- Task C: Subagent 3 Codebase Forensics

Batch 2:
- Task D: Subagent 4 Alpha & Data Reviewer

Batch 3:
- Task E: Subagent 5 Synthesis Architect

Note: Batch 2 can also run in parallel with Batch 1 if concurrency budget allows, but keeping Codebase Forensics and Alpha/Data review slightly staggered may improve reuse of parent context when crafting the synthesis prompt.

---

## Handoff note

After this plan, the next step is to actually dispatch the subagents with self-contained prompts and strict output templates, then reconcile the results into a repo-specific redesign proposal.
