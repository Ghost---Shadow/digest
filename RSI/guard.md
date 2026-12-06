# [GUARD: Stabilizing Recursive Self-Improvement with Regret Guidance](https://arxiv.org/abs/2611.23476)

## Meta

* Journal   - arXiv
* Year      - 2026
* Author    - Google Cloud (Minghe Zhang, Xuetao Kang, Yifei Ming, Yanfei Chen, Han Yu, Yufan Zhuang, Chen-Yu Lee)
* Code      - Rollout details accompanying the 38-page arXiv preprint (not separately linked at initial release)
* Slides    - 
* One liner - Stabilizes grader-free agent harness evolution using pre-execution checklist self-checks, directional regret, and the Soft-HURT non-regression gate to stop forgetting and memory bloat.
* Model     - Frozen hosted base models (Gemini-hosted configurations) wrapped in editable text/prompt/tool/memory harnesses
* Datasets  - PAST-Bench (cross-session memory & SOPs), EvoHarnessBench (5-domain tool & skill evolution), Drift Gauntlet (non-stationary stream drift across 12 block transitions), PRBench-Legal, Fin-Rate & Ledger
* Baselines - Static/non-evolving harness baseline and prior unguarded self-editing reflection methods

## What problem does it solve?

- Agents with a frozen base model and an editable "harness" (prompts, tool rules, memory, procedural SOPs) often degrade when left to self-edit **without external ground-truth graders**
- Standard self-reflection conflates newly broken rules with previously unsolved tasks
- Over multiple updates, unconstrained harness editing suffers from **catastrophic forgetting**, **memory pollution/bloat**, and **over-triggering fixes** under non-stationary task drift

## How does it solve it?

### Evolution flow (GUARD)

1. **Pre-execution self-checks & directional regret:** Decompose tasks into trace-grounded checklist checks that **pin already-mastered behaviors** and isolate newly broken actions from unsolved tasks
2. **Analyze & Propose:** Target edits specifically at localized failures while scoping specialized rules so they do not over-trigger on unrelated inputs
3. **Critic-free group-relative fitness:** Evaluate parallel candidate harness edits against one another without requiring external oracle scorecards
4. **Soft-HURT gate:** Promote a candidate edit only when performance gains outweigh regressions on a gated buffer, protecting previously mastered skills against negative transfer

### Algorithm (conceptual Analyze -> Propose -> Gate loop)

```python
harness = init_harness()
pinned_checks = set()
gated_buffer = []

for task_batch in task_stream:
    traces = run_agent(harness, task_batch)
    checks = trace_grounded_checklist(traces)
    # Pin behaviors already mastered; isolate newly broken behaviors (directional regret)
    pinned_checks |= newly_mastered(checks)
    regressions = newly_broken(checks, pinned_checks)

    candidates = propose_scoped_edits(harness, traces, regressions)
    best = critic_free_group_relative_select(candidates, task_batch)

    if soft_hurt_gate(best, incumbent=harness, buffer=gated_buffer):
        harness = best
```

### Model

- Frozen base LLM weights (e.g., Gemini-hosted configurations); optimization modifies only the text-based runtime harness (prompts, rules, tool guidance, and memory write paths)

## How is this paper novel?

- Solves continual harness self-improvement **without external graders**, whereas most prior RSI harnesses rely on unit tests or benchmark rewards
- Introduces **directional regret** to separate regression on mastered skills from novel unsolved tasks
- Adds **Soft-HURT** non-regression gating and scoped edits to eliminate oscillation across shifting task distributions (the stability-plasticity tradeoff)

## List of experiments

- **EvoHarnessBench (5-domain tools and skills evolution):**
  - Only tested method that avoided negative transfer/regression across multi-stage outer harness expansion
  - Reduced deployment token consumption per task by **`54.5%`** compared to unoptimized baselines
- **Drift Gauntlet (continual RSI under hidden stream drift):**
  - Achieved **`73.22%`** stream-mean accuracy (`+3.30` percentage points over the static/non-evolving baseline)
  - Maintained **zero drops in stream-mean accuracy and zero post-stage forgetting** across all **12 block transitions**
- **PAST-Bench (cross-session memory & procedural SOPs) + PRBench-Legal + Fin-Rate & Ledger:**
  - Kept memory pollution minimal while preserving long-horizon procedural retention

### Ablation Studies

- Component breakdown across **Analyze**, **Propose**, and **Gate (Soft-HURT)** (spanning 8 figures and 13 tables in the preprint), confirming that removing non-regression gating or directional pinning reintroduces forgetting and drift regressions

### Efficiency analysis

- Cuts deployment token usage per task by **`54.5%`** on `EvoHarnessBench` by preventing prompt/memory bloat and keeping harness rules scoped

## Preliminaries

### Harness evolution vs. weight fine-tuning

- Rather than updating neural weights, harness evolution modifies the surrounding control scaffolding: system instructions, tool-use rules, memory write policies, and verification checklists

### Stability-plasticity dilemma in continual RSI

- Systems must adapt quickly to new tasks or hidden distribution shifts (**plasticity**) without overwriting or breaking previously learned skills (**stability**)

## GPU hours

- No GPU training hours (weight-frozen inference setups); token savings of `54.5%` per task reported on `EvoHarnessBench`.

## Key takeaways

- Grader-free self-editing fails mainly because reflection mixes up regressions on old skills with new hard tasks
- Pinning mastered checklist behaviors + directional regret + Soft-HURT gating yields zero post-stage forgetting across 12 distribution shifts (`73.22%` stream-mean accuracy)
- Controlling harness bloat doesn't just stabilize accuracy—it cuts runtime token cost by `54.5%`

## What I still do not understand?

## Ideas to pursue

- Combine GUARD's trace-grounded regret gating with `SIM` (Self-Improvement Memory) so that across major model upgrades the optimizer remembers *why* each pinned rule existed
- Test whether GUARD's critic-free group-relative fitness remains calibrated when combined with weight-level distillation (`MASS`)

## Similar papers

- [Trustworthy Recursive Self-Improvement with Statistical Guarantees](https://arxiv.org/abs/2611.10787)
- [Self-Improvement Memory Enables Continual Recursive Self-Improvement](https://arxiv.org/abs/2611.18856)
- [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)
- [RSI-Env: An Open-Ended Environment for Recursive Self-Improvement of Agents](https://arxiv.org/abs/2611.01736)
