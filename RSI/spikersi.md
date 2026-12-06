# [SpikeRSI: Recursive Self-Improvement for Spiking Neural Network Design](https://arxiv.org/abs/2612.05516)

## Meta

* Journal   - arXiv
* Year      - 2026
* Author    - National University of Singapore (Wangcheng Tao, Zhanglu Yan, Kaiwen Tang, Weng-Fai Wong)
* Code      - Preprint methods & formulas released in paper (ecosystem includes related repos such as `SpikWM`)
* Slides    - 
* One liner - Applies RSI to Spiking Neural Network architecture discovery via spike-telemetry "sighted search" and co-evolution of the screening/design pipeline, boosting accuracy by `6.5–19.7` points or cutting SynOps to `6%–13%`.
* Model     - Spiking Neural Networks (including residual and transformer SNN backbones)
* Datasets  - 4 datasets including neuromorphic event-stream `CIFAR10-DVS`
* Baselines - EoH (Evolution of Heuristics), FunSearch, OpenArchEvo (matched initial models, LLMs, and 100-model training budget)

## What problem does it solve?

- Designing Spiking Neural Networks (SNNs) requires balancing accuracy against neuromorphic energy efficiency (measured in Synaptic Operations, **SynOps**)
- Prior LLM-based evolutionary architecture search (`FunSearch`, `EoH`, `OpenArchEvo`) treats the LLM as a blind mutation operator inside a fixed loop, ignoring spike-level internal diagnostics and never improving its own search/screening procedure

## How does it solve it?

### Search & RSI flow (SpikeRSI)

1. Co-evolve **two things** iteratively across rounds:
   - The **SNN model architecture** itself
   - The **procedural generation and screening pipeline** (design rules, plans, screening logic) that produces and filters candidate architectures
2. **Sighted search:** Instead of blind mutations, the agent inspects spike-level telemetry—such as input spike rates and layer-wise **SynOps**—and reasons diagnostically about where capacity or energy is wasted
3. **Dual resource-constraint modes:**
   - **Hard constraint:** Maximize accuracy subject to a fixed SynOps cap
   - **Soft constraint:** Optimize an explicit accuracy-vs-SynOps trade-off

### Algorithm (conceptual sighted RSI loop)

```python
pipeline = init_design_and_screening_pipeline()
archive = [seed_snn]

for round_idx in range(num_rounds):
    # Sighted architecture search using spike-rate & layer-wise SynOps telemetry
    for _ in range(candidates_per_round):
        telemetry = inspect_spike_stats(archive.best())
        cand_snn = pipeline.propose_snn(archive, telemetry, constraint=HARD_OR_SOFT)
        if pipeline.screen(cand_snn):
            score, synops = train_and_eval(cand_snn)
            archive.add(cand_snn, score, synops)

    # Outer RSI step: agent improves the generation & screening pipeline itself
    pipeline = agent_improve_pipeline(pipeline, archive.history)
```

### Model

- SNN architectures ranging from smaller baseline models across 4 datasets up to larger residual and transformer-based SNN backbones on `CIFAR10-DVS`

## How is this paper novel?

- Brings recursive self-improvement (jointly updating the target artifact *and* its generation/screening procedure) to neuromorphic / SNN architecture search
- Replaces blind code mutation with **telemetry-grounded "sighted search"** over spike rates and per-layer SynOps
- Explicitly optimizes under hard and soft hardware-energy constraints within a tight `100`-model evaluation budget

## List of experiments

Matched against **EoH**, **FunSearch**, and **OpenArchEvo** using identical initial models, LLMs, and a fixed budget of **100 trained candidate models**:

- **Hard SynOps constraint (4 datasets):** Improved baseline SNN accuracy by **`+6.5` to `+19.7` points**
- **Soft constraint:** Discovered models using only **`6%` to `13%` of the SynOps** of the initial starting model while keeping competitive accuracy
- **Large-scale event data (`CIFAR10-DVS`):** Successfully scaled to improve larger foundational SNNs with residual and transformer architectures

### Ablation Studies

- Compares against fixed-loop LLM evolutionary baselines (`EoH`, `FunSearch`, `OpenArchEvo`) under an identical 100-model training budget, showing the gains come from sighted telemetry reasoning and pipeline self-improvement rather than extra search compute

### Efficiency analysis

- Operates within a tight budget of `100` trained candidate SNN models while finding architectures with `87%–94%` fewer SynOps (`6%–13%` of baseline)

## Preliminaries

### Spiking Neural Networks (SNNs) & SynOps

- SNNs communicate via sparse binary spikes over time rather than dense continuous activations
- Neuromorphic compute energy scales primarily with **Synaptic Operations (SynOps)**: the count of synaptic accumulations triggered by spikes across layers and timesteps

### Sighted vs. blind evolutionary search

- Blind search only sees final scalar fitness (`accuracy`); sighted search feeds internal per-layer diagnostics (`spike rate`, `layer SynOps`) back to the LLM proposer so mutations target actual bottlenecks

## GPU hours

- Not mentioned; search budget is strictly capped at `100` trained candidate SNN models per run.

## Key takeaways

- Giving an RSI proposer internal diagnostic telemetry ("sighted search") plus letting it refine its own screening pipeline beats blind LLM architecture search under equal budgets
- On SNNs, RSI delivers both huge accuracy jumps (`+6.5` to `+19.7` points) under hard SynOps caps and massive compute savings (`6%–13%` of baseline SynOps) under soft constraints
- Co-evolving the *screening heuristic* alongside the *model architecture* stretches fixed candidate budgets (`100` models) much further

## What I still do not understand?

## Ideas to pursue

- Port the "sighted search" telemetry pattern to transformer/LLM architecture and kernel RSI (feed profiler traces, activation norms, or memory stalls back into `AIDE^2` or `ShinkaEvolve`)
- Add statistical gating (`TRUST`) for noisy low-epoch proxy screening so fast filters don't discard late-converging SNN topologies

## Similar papers

- [ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution](https://arxiv.org/abs/2509.19349)
- [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)
- [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954)
- [RSI-Env: An Open-Ended Environment for Recursive Self-Improvement of Agents](https://arxiv.org/abs/2611.01736)
