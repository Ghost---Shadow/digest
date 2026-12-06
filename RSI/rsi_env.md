# [RSI-Env: An Open-Ended Environment for Recursive Self-Improvement of Agents](https://arxiv.org/abs/2611.01736)

## Meta

* Journal   - arXiv
* Year      - 2026
* Author    - Wanying Qu, Zhiyuan Fan, Jiyao Liu, Jiang Zhou, Jianghan Shen, Yanwei Fu, Dongrui Liu
* Code      - Not separately linked in summary ([arxiv.org/abs/2611.01736](https://arxiv.org/abs/2611.01736))
* Slides    - 
* One liner - A persistent environment for joint model-and-harness co-evolution ("Self as Improver") across open-ended, capability-directed, and benchmark-guided loops without a fixed external teacher.
* Model     - `Qwen3.8-27B` with a minimal initial agent harness
* Datasets  - 7 diverse tasks spanning reasoning, coding, and QA, including GPQA Diamond, AIME 2026, SimpleQA, and Terminal-Bench
* Baselines - Two fixed external Teacher baselines vs. the "Self as Improver" loop

## What problem does it solve?

- Prior RSI studies isolate either **model weight training** (with a fixed harness) or **harness editing** (with frozen model weights)
- Most setups also rely on a stronger external teacher or fixed task-specific benchmark feedback, rather than testing whether an agent can sustainably improve both itself and its harness across multiple generations

## How does it solve it?

### Environment & co-evolution flow (RSI-Env)

1. Separate an **Independent Host Controller** (managing evaluation pipelines, system versioning, and structural services safely) from the agent's mutable workspace
2. Initialize from `Qwen3.8-27B` paired with a minimal agent harness
3. Use the **"Self" Improver paradigm**: each accepted model-and-harness iteration becomes the active agent that drives the next round of improvement (jointly co-evolving model + harness)
4. Evaluate under **three experimental regimes** varying goal specificity and feedback access:
   - **Open-General:** Open-ended self-improvement goals with *no benchmark feedback*
   - **Capability-Directed:** Targeted capability objectives
   - **Benchmark-Guided:** Direct benchmark feedback loops

### Algorithm (conceptual joint co-evolution)

```python
agent = (load_model("Qwen3.8-27B"), minimal_harness)

for generation in range(max_generations):
    # Agent operates inside RSI-Env; host controller isolates versioning & eval
    candidate_model, candidate_harness = agent.propose_self_upgrade(regime=REGIME)
    if host_controller.verify_and_accept(candidate_model, candidate_harness):
        agent = (candidate_model, candidate_harness)   # "Self" becomes next improver
```

### Model

- Starts from `Qwen3.8-27B` with a minimal initial harness; updates both model and harness inside the unified workspace

## How is this paper novel?

- Unifies **model-level** and **harness-level** self-improvement in one persistent, version-controlled environment
- Isolates the **Host Controller** from the agent's mutable space so self-modifications cannot corrupt evaluation or versioning infrastructure
- Tests open-ended self-improvement *even without benchmark feedback* (`Open-General` setting) and compares Self-improvers directly against fixed external Teachers

## List of experiments

Evaluated across 7 tasks (including **GPQA Diamond**, **AIME 2026**, **SimpleQA**, and **Terminal-Bench**):

- **Open-General (no benchmark feedback):**
  - **GPQA Diamond:** `65.2% -> 73.2%`
  - **AIME 2026:** `53.3% -> 56.7%`
- **Capability-Directed:** All Self runs achieved target-aligned capability gains
- **Multigenerational continuation ("Knowledge Self"):** **SimpleQA** accuracy compounded across generations: `82.0% -> 85.0% -> 88.0%`
- **Trade-offs:** Optimizing one targeted capability can still induce localized regressions in unconstrained capabilities

### Ablation Studies

- **Self vs. fixed external Teachers:** External Teachers do not universally outperform Self-evolving loops; relative utility depends on the task
- **Goal specificity & feedback access:** Benchmark guidance accelerates convergence on targeted tasks (e.g., `Terminal-Bench`), while open-ended exploration (`Open-General`) still yields strong general reasoning gains (`GPQA Diamond`)

### Efficiency analysis

- Not separately quantified beyond multi-generation trajectory comparisons against external Teacher baselines

## Preliminaries

### Model-harness co-evolution

- A model's effective capability depends jointly on its weights and its scaffolding (prompts, tools, memory, control flow); co-evolving both removes the ceiling imposed by fixing either side

### Host controller isolation

- Critical safety/integrity pattern in RSI testbeds: evaluation harnesses, sandboxes, and rollback snapshots live outside the agent's write permissions

## GPU hours

- Not mentioned in summary metadata (`Qwen3.8-27B` multi-generation training + evaluation).

## Key takeaways

- An agent co-evolving both its model and harness in an isolated host environment can gain `+8.0` points on GPQA Diamond (`65.2% -> 73.2%`) even in the **Open-General** setting with no benchmark feedback
- Sequential multi-generation runs can compound knowledge (`SimpleQA: 82% -> 85% -> 88%`), and external Teachers are not always better than "Self as Improver"
- Cross-capability equilibrium remains unsolved: gains in targeted dimensions can still cause localized regressions elsewhere

## What I still do not understand?

## Ideas to pursue

- Enforce `GUARD`'s Soft-HURT regression checks or `TRUST`'s statistical bounds inside `RSI-Env`'s Host Controller to prevent cross-capability regressions during multi-generation continuation
- Benchmark `RSI-Env` runs on the `HCI` / 5-stage scale from *The Last AI Built by Humans*

## Similar papers

- [The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement](https://arxiv.org/abs/2609.11873)
- [Recursive Self-Improvement through Multi-Agent Self-Supervision](https://arxiv.org/abs/2610.12176)
- [GUARD: Stabilizing Recursive Self-Improvement with Regret Guidance](https://arxiv.org/abs/2611.23476)
- [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)
