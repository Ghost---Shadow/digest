# [US20210174205A1: Artificial Intelligence System](https://patents.google.com/patent/US20210174205A1/en)

## Meta

* Patent    - US20210174205A1 (Published Patent Application; foundational prior art for literal `"recursive self-improvement"` on Google Patents)
* Year      - 2021 (Published Jun 10, 2021; Filed Nov 30, 2020)
* Assignee  - GoodAi Research s.r.o.
* Inventors - Marek Rosa et al.
* One liner - Memory-based multi-sub-agent meta-learning architecture that explicitly claims recursive self-improvement via evolving inter-sub-agent communication policies and dynamic sub-agent spawning.
* Model     - Modular AI processing system with `>=2` stateful sub-agent modules + communication algorithm + sub-agent spawning module
* Datasets  - Unseen / open-ended divergent learning environments
* Baselines - Conventional monolithic neural networks (prone to catastrophic interference/forgetting)

## What problem does it solve?

- Conventional neural networks suffer from **catastrophic forgetting / interference** when adapting to new, unseen environments
- Hardcoded learning algorithms cannot improve *how* sub-components communicate and adapt across tasks
- Serves as one of the clearest explicit patent disclosures using the exact term **"recursive self-improvement"** in a modular meta-learning setup

## How does it solve it?

### Claimed modular system & training flow

1. Structure a single agent as an **Input Module**, **Output Module**, and **First Agent Module** containing two or more **sub-agent modules** (`sub_agents`), each with its own **internal memory state**
2. Connect sub-agents via communication channels governed by a shared **communication algorithm / policy**
3. **Iterative processing:** Pass inputs through the stateful sub-agent network so behavior emerges from inter-sub-agent communication ("learning to learn" via communication)
4. **Evaluation against dynamic thresholds:** Score outputs against accuracy, convergence rate, loss, or execution-time thresholds
5. **Recursive self-improvement / feedback:** Use structured feedback (rewards or classification losses) to iteratively update communication policies across outer cycles
6. **Sub-agent spawning & pruning:** Dynamically replicate existing sub-agents (via a **Sub-Agent Spawning Module**) and verify criteria to scale capacity without overwriting existing memory states

### Algorithm (conceptual modular meta-learning loop)

```python
sub_agents = [init_sub_agent(memory=empty()) for _ in range(N)]
comm_policy = init_communication_policy()

for cycle in range(max_cycles):
    out = run_communicating_subagents(sub_agents, comm_policy, task_input)
    metrics = evaluate(out)   # accuracy, loss, convergence rate, runtime

    if not meets_thresholds(metrics, dynamic_thresholds):
        feedback = compute_structured_feedback(metrics)
        comm_policy = update_policy(comm_policy, feedback)
        if capacity_needed(metrics):
            sub_agents.append(spawn_replica(select_sub_agent(sub_agents)))
```

### Model

- Homogeneous stateful sub-agent modules communicating via a learned/evolved communication policy, plus a dynamic replication/spawning module

## How is this patent novel?

- Explicitly anchors `"recursive self-improvement"` in a patent specification via **inner/outer meta-learning loops** over homogeneous stateful sub-agents
- Avoids catastrophic forgetting by isolating memory inside modular sub-agents and growing capacity via replication (`Sub-Agent Spawning Module`)
- Anticipates 2026 multi-agent RSI work (where communication/orchestration graphs among homogeneous sub-agents are evolved, as in `MASS`)

## List of experiments / claimed validation

- Patent specification details modular apparatus claims and training/diversification/verification methods (no standard public LLM benchmark table in patent summary)

### Ablation Studies

- Not reported in public bibliographic summary

### Efficiency analysis

- Uses dynamic threshold conditions (including convergence rate and execution time limits) to gate adaptation and spawning

## Preliminaries

### Learning to learn via communication

- Instead of retraining one monolithic weight matrix for every new task, keep sub-agents modular and evolve the *protocol* by which they pass messages and spawn helpers

### Relationship to 2026 RSI patents & papers

- Notice the contrast: **2021** (`US20210174205A1`) openly used the phrase *"recursive self-improvement"* in claims/specs for abstract multi-agent meta-learning, whereas **2025–2026** filings (`US20260339634A1`, `US20260147804A1`, `US20260017525A1`) mostly drop the buzzword and patent concrete LLM/RL mechanisms (assembly verification, RAG-to-LoRA distillation, dual-model validation)

## GPU hours

- Not mentioned in patent bibliographic summary.

## Key takeaways

- When searching Google Patents literally for `"recursive self-improvement"`, `US20210174205A1` is still one of the primary exact-match hits—highlighting why 2026 RSI search requires looking beyond the literal phrase
- Its core mechanism—homogeneous sub-agents evolving their **communication algorithm** via inner/outer feedback—directly foreshadows 2026 multi-agent RSI frameworks like `MASS` (`arXiv:2610.12176`)

## What I still do not understand?

## Ideas to pursue

- Compare GoodAI's 2021 sub-agent communication-policy evolution against Sakana AI's 2026 `MASS` (`arXiv:2610.12176`), which evolves multi-agent workflow graphs from a single base model and distills them back into weights

## Similar papers & patents

- [Recursive Self-Improvement through Multi-Agent Self-Supervision](https://arxiv.org/abs/2610.12176)
- [US12293169: Self-creating, self-improving, and self-simulating artificial intelligence](https://patents.google.com/?q=US12293169)
- [US12316655B1: Cyber Resilience Agentic Mesh](https://patents.google.com/patent/US12316655B1/en)
- [WO2026151479A1: Assistive Technology System for Orchestrating Multiple AI Services with Validation](https://patents.google.com/patent/WO2026151479A1/en)
