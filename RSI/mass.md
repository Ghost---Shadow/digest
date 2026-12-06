# [Recursive Self-Improvement through Multi-Agent Self-Supervision](https://arxiv.org/abs/2610.12176)

## Meta

* Journal   - arXiv
* Year      - 2026
* Author    - UC Berkeley, Sakana AI (Hyunin Lee, Yujin Tang, Jinglue Xu, Jeffrey Seely, Donghyun Lee, Somayeh Sojoudi, Matei Zaharia)
* Code      - [github.com/SakanaAI/mass](https://github.com/SakanaAI/mass)
* Slides    - 
* One liner - One base model alternates between solver team, multi-agent workflow optimizer, and evaluator, distilling winning collective traces back into its own weights to break the non-verifiable RSI supervision bottleneck.
* Model     - `Qwen3.6-27B` (LoRA fine-tuning across recursive cycles); evaluated against external judges (`GPT-5.5`, `Claude Opus 4.8`)
* Datasets  - MLR-Bench, DSBench, ScienceAgentBench, AstaBench, and synthetic open-ended research tasks
* Baselines - Unmodified base model (`Qwen3.6-27B`), single-agent self-supervision student

## What problem does it solve?

- Most recursive self-improvement (RSI) works only on verifiable tasks (coding, math) where an automated unit test or exact answer provides a clean reward signal
- On open-ended, non-verifiable tasks (like scientific research), human evaluation does not scale and naive single-model self-critique fails—a model critiquing an identical copy of itself hits a "supervision bottleneck"
- Pure inference-time multi-agent orchestration improves quality at high token cost, without permanently upgrading the base model weights

## How does it solve it?

### Training flow (MASS)

1. Start from a single shared base model `M_0` (`Qwen3.6-27B`)
2. Use `M_t` in three distinct alternating roles:
   - **Executor Team:** Multiple role-specialized agents collaborate to solve an open-ended task
   - **Workflow Optimizer:** Runs evolutionary search (under structural graph-based guardrails) to refine agent roles, information passing, and orchestration topology
   - **Evaluator:** Compares and ranks competing multi-agent execution workspaces and trajectories
3. **Inner loop (workflow search):** Evolve multi-agent graph orchestrations to find high-performing team workflows
4. **Outer loop (distillation via SFT):** Run the top workflows, let the Evaluator rank the trajectories, and fine-tune `M_t` with LoRA on the winning orchestrator-subagent conversations to produce `M_{t+1}`
5. Repeat for recursive cycles (main experiments run 2 cycles)

### Inference

1. Deploy the fine-tuned model `M_t` (either standalone or with evolved multi-agent workflows)
2. The distilled weights retain coordination and reasoning patterns directly, improving performance per output token

### Algorithm

```python
model = load_base_model("Qwen3.6-27B")

for cycle in range(num_cycles):
    # 1. Inner loop: evolutionary search over multi-agent workflow graphs
    workflows = evolve_workflows(
        optimizer=model,
        executor=model,
        evaluator=model,
        tasks=training_tasks,
    )
    # 2. Run champion workflows and select top trajectories via self-evaluation
    trajectories = rollout(executor=model, workflows=workflows, tasks=training_tasks)
    top_traces = rank_and_filter(evaluator=model, trajectories=trajectories)

    # 3. Outer loop: SFT with LoRA back into the shared base model
    model = lora_sft(model, top_traces)
```

### Model

- Shared `Qwen3.6-27B` backbone updated via LoRA across outer-loop rounds
- External frontier models (`GPT-5.5`, `Claude Opus 4.8`) are used as independent judges in evaluation, not during training

## How is this paper novel?

- Replaces brittle single-agent self-critique on non-verifiable tasks with **multi-agent self-supervision** from a single shared weight checkpoint
- Bridges inference-time workflow search (inner loop) and parameter-level weight updates (outer loop)
- Demonstrates that multi-agent trajectories carry stronger training signal per token than single-agent self-training traces

## List of experiments

- **Public research benchmarks (`MLR-Bench`, `DSBench`, `ScienceAgentBench`, `AstaBench`):** Over 2 cycles of MASS on `Qwen3.6-27B`, achieved `1.2x` to `1.6x` higher performance per output token across target benchmarks
- **Head-to-head synthetic research tasks (judged by `GPT-5.5` and `Claude Opus 4.8`):** Win rate against the unmodified base model climbed from `53.9%` after round 1 to `69.9%` after round 2

### Ablation Studies

- **Multi-agent vs. single-agent self-supervision:** A student trained on multi-agent self-supervised traces outperformed a single-agent student trained on `1.4x` more training tokens

### Efficiency analysis

- Improves performance-per-output-token by `1.2x` to `1.6x`
- Requires `>1.4x` fewer training tokens than single-agent self-distillation to reach higher quality

## Preliminaries

### The supervision bottleneck in RSI

- Once tasks move beyond unit-testable code or exact-answer math, obtaining reliable scalar rewards without humans is hard
- Self-evaluation by a single monolithic model often reinforces its own blind spots; decomposing execution into structured multi-agent workflows and comparative trajectory ranking produces cleaner supervision

### Graph-based multi-agent orchestration

- Represents an agent team as a directed workflow of role-assigned nodes and communication edges, which can be mutated by an evolutionary optimizer under structural constraints

## GPU hours

- Not mentioned in the summary metadata; uses LoRA SFT on `Qwen3.6-27B` across 2 cycles.

## Key takeaways

- A single model acting as solver team, workflow optimizer, and comparative evaluator can bootstrap itself on open-ended, non-verifiable research tasks
- Distilling multi-agent execution traces back into the shared base model permanently raises capability per token (`1.2x–1.6x` across 2 cycles)
- Multi-agent traces are more data-efficient supervision than single-agent traces (`>1.4x` token efficiency)

## What I still do not understand?

## Ideas to pursue

- Test whether MASS continues compounding past 2 cycles (e.g., 5–10 cycles) or hits evaluator collapse / mode collapse without an external anchor
- Combine MASS's weight updates with harness/memory tracking (like SIM or GUARD) so workflow search and weight distillation co-adapt cleanly

## Similar papers

- [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954)
- [ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution](https://arxiv.org/abs/2509.19349)
- [RSI-Env: An Open-Ended Environment for Recursive Self-Improvement of Agents](https://arxiv.org/abs/2611.01736)
- [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)
