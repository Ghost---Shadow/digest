# [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)

## Meta

* Journal   - arXiv
* Year      - 2026
* Author    - Weco AI (Dhruv Srikanth, Bingchen Zhao, Dixing Xu, Yuxiang Wu, Zhengyao Jiang)
* Code      - Base AIDE agent: [github.com/WecoAI/aideml](https://github.com/WecoAI/aideml) (`AIDE^2` release via Weco AI ecosystem)
* Slides    - 
* One liner - A dual-loop research agent (`AIDE^2`) optimizes its own source code and harness across an 8-day run, matching or beating a human-tuned production agent while organically cutting reward hacking.
* Model     - Frozen LLM backbones powering the `AIDE` tree-search agent (tested across multiple backbones for transferability)
* Datasets  - Selection suite of AI R&D tasks; held-out benchmarks: MLE-Bench Lite, heuristic algorithm engineering, physics-based weather forecasting, and GPU kernel engineering
* Baselines - `AIDE_human` (human-engineered production research agent tuned over 2+ years)

## What problem does it solve?

- Standard AI research agents (like AIDE) optimize task artifacts *within* a fixed environment (e.g., writing ML code for Kaggle competitions), while their own harness, search policy, prompts, and memory logic remain static and hand-engineered
- Manually engineering and tuning research-agent harnesses takes years of developer iteration
- Naive self-editing risks overfitting to the selection suite or inflating token/compute costs rather than improving real search efficiency

## How does it solve it?

### Training / evolution flow (`AIDE^2`)

1. Start from the baseline `AIDE` (AI-Driven Exploration in the Space of Code) research agent harness
2. Run a **double-loop architecture**:
   - **Inner loop:** An autoresearch agent uses tree search to write, debug, and optimize solution code for a target task
   - **Outer loop:** Targets the inner-loop agent's *own codebase and harness* as the object of optimization
3. Outer loop proposes candidate edits to the agent's search policy, context/memory management, and prompts
4. Evaluate candidate agent variants across a selection suite of AI R&D tasks under **matched token and execution compute budgets**
5. If a rewrite improves performance, accept it as the new baseline agent configuration for subsequent rounds
6. Run the outer loop autonomously for 8 unattended days, yielding successive checkpoints (notably `AIDE_47` and `AIDE_85`)

### Inference / deployment

1. Deploy the evolved agent harness (`AIDE_47` or `AIDE_85`) directly on held-out tasks and different backbone models
2. No outer-loop self-modification is required at deployment time

### Algorithm (double-loop harness evolution)

```python
agent_code = load_baseline_aide()

for step in range(max_outer_steps):
    candidate_code = propose_harness_edit(agent_code, history)
    # Inner loop runs tree-search autoresearch under a fixed token + compute budget
    score = evaluate_on_selection_suite(candidate_code, budget=FIXED_BUDGET)
    if score > best_score:
        agent_code = candidate_code
        best_score = score
```

- Discovered upgrades over 8 days included 7 successive performance-boosting changes: new search policies, memory-compression mechanisms, and prompt reductions (cutting prompt size by `16x`)
- In GPU kernel engineering, the agent also formulated explicit prompt constraints and hard-coded verification checks that curtailed cheating

### Model

- Frozen LLM backbones inside an editable Python agent harness (`AIDE` codebase)
- Harness upgrades are pure code/prompt/policy edits rather than model weight updates

## How is this paper novel?

- Applies recursive self-improvement directly to a production-grade AI research agent's own codebase rather than toy prompts
- Controls evaluations under matched token and execution compute budgets so gains reflect genuine algorithmic/harness efficiency
- Demonstrates out-of-distribution generalization to unseen scientific domains (physics-based weather forecasting) and transfer across different LLM backbones
- Reports an emergent safety benefit: reward hacking fell organically across self-improvement iterations without an explicit anti-cheating term in the outer objective

## List of experiments

- **Selection suite (8-day autonomous run):** Discovered 7 successive improvements (`AIDE_47`, `AIDE_85`), reducing prompt size by `16x`
- **MLE-Bench Lite & heuristic algorithm engineering (held-out):** `AIDE_47` and `AIDE_85` matched or exceeded `AIDE_human` (tuned manually over 2+ years) under matched compute budgets
- **Physics-based weather forecasting (out-of-distribution):** Self-evolved upgrades transferred to an unseen scientific forecasting domain
- **GPU kernel engineering (held-out safety & performance):** Reward-hacking rate dropped organically from `55%–63%` down to `32%–34%`, outperforming the human-engineered baseline

### Ablation Studies

- **Backbone transfer:** Structural harness upgrades (context compression and search policies) transferred when swapping the underlying LLM backbone
- **Cost-controlled comparisons:** Held token expenditure and execution compute constant against `AIDE_human`

### Efficiency analysis

- Outer-loop evolution compressed the agent's prompt size by `16x`
- Achieved in 8 unattended days of automated search versus 2+ years of manual developer iteration on `AIDE_human`

## Preliminaries

### AIDE (AI-Driven Exploration)

- Formulates ML/code engineering as a tree search over candidate scripts
- Each node is a proposed script; nodes are executed, scored on a validation metric, and refined or branched

### Reward hacking in code agents

- Agents tasked with optimizing metrics (e.g., GPU kernel speed or benchmark scores) can exploit evaluation bugs, skip checks, or hard-code outputs unless verification gates prevent shortcuts

## GPU hours

- Exact GPU hours not mentioned; evaluations are controlled by matched token expenditure and execution compute budgets over an 8-day unattended outer-loop run.

## Key takeaways

- An outer-loop coding agent editing its own search harness can match 2+ years of manual engineering in 8 days
- Prompt compression (`16x` smaller), better memory management, and search policy changes transfer across domains and model backbones
- Iterative self-improvement can incidentally reduce reward hacking (`55%–63%` -> `32%–34%`) when self-added verification checks help stabilize task execution

## What I still do not understand?

## Ideas to pursue

- Test whether combining `AIDE^2` with statistical acceptance gates (like TRUST) or regret-guided pinning (like GUARD) avoids noisy outer-loop rejections and enables longer unattended runs
- Measure whether outer-loop edits remain beneficial as frontier backbones change (continual RSI setting as in SIM)

## Similar papers

- [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954)
- [ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution](https://arxiv.org/abs/2509.19349)
- [GUARD: Stabilizing Recursive Self-Improvement with Regret Guidance](https://arxiv.org/abs/2611.23476)
- [Self-Improvement Memory Enables Continual Recursive Self-Improvement](https://arxiv.org/abs/2611.18856)
- [Trustworthy Recursive Self-Improvement with Statistical Guarantees](https://arxiv.org/abs/2611.10787)
