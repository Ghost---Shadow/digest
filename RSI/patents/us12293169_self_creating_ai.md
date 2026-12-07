# [US12293169: Self-creating, self-improving, and self-simulating artificial intelligence](https://patents.google.com/?q=US12293169)

## Meta

* Patent    - US12293169 (Granted US Patent)
* Year      - 2025 (Granted May 6, 2025; Filed Oct 11, 2022)
* Assignee  - Artificially Intelligent LLC
* Inventors - Trevor E. Chandler
* One liner - Generates AI models from a self-creating script by mapping target objectives to prior action code and recursively simulating, evaluating, and improving virtual agent/neural structures.
* Model     - Self-creating script + generated neural networks / simulated virtual agents and sensor networks
* Datasets  - Objective specifications, action-code library, and virtual simulation environments
* Baselines - Manually coded / static AI model pipelines

## What problem does it solve?

- Traditional AI engineering requires developers to manually write model-building scripts, wire up architectures, and run external tuning loops
- Aims to let a system bootstrap new AI models automatically from an objective description using reusable action code and self-contained virtual simulation feedback

## How does it solve it?

### Claimed generation & self-simulation flow

1. Receive an **objective** for a target AI model
2. Run a **self-creating script** coded in a programming language to retrieve **action code** corresponding to actions that satisfy similar objectives
3. Generate the candidate AI model / neural structure from the retrieved and adapted action code
4. Place virtual artificial agents, sensor networks, and neural structures inside a **self-simulation environment**
5. Recursively simulate behavior, evaluate against the objective, and iteratively improve the generated structures across simulation cycles

### Algorithm (conceptual self-creation & self-simulation loop)

```python
objective = receive_model_objective()
action_code = lookup_action_code(objective, prior_objectives_db)
model = self_creating_script.synthesize_model(action_code, objective)

for cycle in range(num_cycles):
    sim_outcomes = virtual_sim_env.run(model, sensor_networks)
    if not meets_objective(sim_outcomes, objective):
        model = refine_from_simulation(model, sim_outcomes, action_code)
```

### Model

- Script-synthesized neural networks and virtual agents evaluated inside an internal simulation environment

## How is this patent novel?

- Explicitly claims **self-creating, self-improving, and self-simulating** model synthesis from an objective-indexed library of action code
- Combines code-level synthesis (generating the model from a self-creating script) with internal virtual simulation loops to iterate before real-world deployment

## List of experiments / claimed validation

- Disclosed as computer-implemented methods and simulation architectures in the granted US patent specification (no empirical benchmark scores reported in bibliographic abstract)

### Ablation Studies

- Not reported in public bibliographic summary

### Efficiency analysis

- Aims to accelerate model creation by reusing action code tied to similar prior objectives and testing inside virtual simulations

## Preliminaries

### Action-code reuse vs. LLM coding agents

- Earlier 2022-filed self-creating AI patents rely on retrieving and assembling indexed `action_code` blocks + simulation loops, whereas 2025–2026 LLM agents (`DGM`, `AIDE^2`) synthesize arbitrary Python diffs using frontier foundation models

## GPU hours

- Not mentioned in patent bibliographic summary.

## Key takeaways

- Granted in May 2025 (`US12293169`, filed Oct 2022), this patent shows how "self-creating / self-improving AI" was framed pre-LLM-coding-agent wave: **objective -> action-code lookup -> script synthesis -> virtual self-simulation**
- Functionally anticipates the inner-simulation / harness-editing pattern later scaled up with frontier coding LLMs in `RSI-Env` (`arXiv:2611.01736`) and `DGM` (`arXiv:2505.22954`)

## What I still do not understand?

## Ideas to pursue

- Check whether the `action_code` retrieval pattern overlaps with modern reusable skill/tool libraries in self-evolving coding agents (`EvoHarnessBench` / `DGM`)

## Similar papers & patents

- [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954)
- [RSI-Env: An Open-Ended Environment for Recursive Self-Improvement of Agents](https://arxiv.org/abs/2611.01736)
- [US20210174205A1: Artificial Intelligence System](https://patents.google.com/patent/US20210174205A1/en)
- [US12316655B1: Cyber Resilience Agentic Mesh](https://patents.google.com/patent/US12316655B1/en)
