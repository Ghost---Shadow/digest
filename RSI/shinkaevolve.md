# [ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution](https://arxiv.org/abs/2509.19349)

## Meta

* Journal   - ICLR (2026) / arXiv (2025)
* Year      - 2025
* Author    - Sakana AI (Robert Tjarko Lange, Yuki Imajuku, Edoardo Cetin)
* Code      - [github.com/SakanaAI/ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)
* Slides    - 
* One liner - Combines island-based parent sampling, code-novelty rejection sampling, and UCB1 bandit LLM selection to evolve SOTA algorithms and harnesses in ~150 evaluations instead of thousands.
* Model     - Ensemble of LLMs dynamically selected by a UCB1 bandit
* Datasets  - 26-circle packing, AIME mathematical reasoning harnesses, ALE-Bench competitive programming, Mixture-of-Experts (MoE) load-balancing loss design
* Baselines - Earlier LLM-evolutionary frameworks (such as FunSearch / AlphaEvolve-style high-sample evolution)

## What problem does it solve?

- LLM-guided evolutionary program search (e.g., FunSearch, DGM) is often **sample-inefficient**, requiring thousands of expensive LLM calls and evaluations to discover strong solutions
- Naive evolutionary loops suffer from premature convergence (re-sampling near-identical programs) and waste budget querying suboptimal LLMs for every mutation

## How does it solve it?

### Evolution flow

1. Maintain an archive of evolved programs organized across **island subpopulations (demes)** to preserve diversity
2. **Weighted parent sampling:** Sample a parent program by combining performance scores with novelty/lineage-underexploration weights
3. **Bandit-based LLM ensemble selection:** Use a UCB1 multi-armed bandit to choose which LLM from an ensemble generates the next code mutation, adapting to each model's historical reward rate
4. **Code novelty rejection-sampling:** Embed the proposed code diff/segment and compare against existing archive entries; if similarity is too high, ask an LLM judge whether the change is meaningfully distinct before paying for full evaluation
5. Evaluate surviving novel candidates asynchronously in a sandbox and update the archive, island populations, and bandit rewards

### Inference

1. Extract the best evolved program, loss function, or agent harness from the archive
2. Use the discovered artifact directly at zero extra search cost

### Algorithm

```python
archive = init_islands(seed_program)
bandit = UCB1(llm_ensemble)

for step in range(max_evals):
    parent = weighted_parent_sample(archive)   # score + under-explored lineage boost
    llm = bandit.select()
    candidate = llm.mutate(parent)

    if is_novel(candidate, archive, embed_threshold, llm_novelty_judge):
        score = evaluate(candidate)
        archive.add(candidate, score)
        bandit.update(llm, reward=score - parent.score)
```

### Model

- Dynamic ensemble of multiple LLMs managed via UCB1 bandit selection
- No base model weights are modified; search operates over executable Python programs and harnesses

## How is this paper novel?

- Cuts sample budget by roughly an order of magnitude (hundreds of evaluations rather than thousands) through three complementary mechanisms: weighted parent sampling, embedding + LLM novelty rejection, and UCB1 LLM routing
- Open-sources a full asynchronous cluster-ready framework with genealogy visualization (`shinka_visualize`)
- Generalizes across pure math optimization, agent harness design, competitive programming, and neural training loss discovery

## List of experiments

- **26-circle packing (maximizing sum of radii inside a unit square):** Discovered a **new state-of-the-art solution** in only **150 program evaluations**
- **AIME mathematical reasoning:** Automatically evolved agentic search and verification harnesses tailored for AIME problems
- **Competitive programming (`ALE-Bench`):** Evolved higher-scoring solution structures across benchmark tasks
- **MoE load-balancing loss design:** Discovered novel load-balancing loss functions that improved/stabilized Mixture-of-Experts training dynamics

### Ablation Studies

- Isolates contributions of weighted parent sampling (balancing exploitation and island diversity), novelty rejection-sampling (preventing duplicate evaluations), and bandit LLM selection

### Efficiency analysis

- Reaches SOTA on 26-circle packing in `150` evaluations, orders of magnitude fewer samples than prior LLM evolutionary baselines

## Preliminaries

### UCB1 multi-armed bandit

- Balances exploration and exploitation when choosing among `K` options (here, LLMs in an ensemble) by picking the arm maximizing `mean_reward + c * sqrt(ln(N) / n_k)`

### Island model (demes) in evolutionary algorithms

- Splits the population into semi-isolated subpopulations ("islands") with occasional migration so distinct solution strategies can mature without one dominant variant wiping out diversity

## GPU hours

- Primarily CPU/sandbox program evaluation plus LLM API calls (exact GPU hours for MoE training experiments not listed in summary).

## Key takeaways

- Sample-efficient RSI/program evolution depends heavily on **avoiding wasted evaluations** (novelty filtering) and **routing mutations to the right model** (bandit selection)
- `150` well-chosen evaluations can beat brute-force evolutionary runs using thousands of samples
- The same evolutionary harness works for math optimization, agent design, and ML loss function discovery

## What I still do not understand?

## Ideas to pursue

- Use `ShinkaEvolve` as the outer-loop proposer inside `AIDE^2` or `RSI-Env` so harness self-modification needs far fewer evaluation rollouts
- Pair novelty rejection with statistical noninferiority gates (`TRUST`) when task evaluations are noisy rather than deterministic (unlike circle packing)

## Similar papers

- [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954)
- [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)
- [Recursive Self-Improvement through Multi-Agent Self-Supervision](https://arxiv.org/abs/2610.12176)
- [SpikeRSI: Recursive Self-Improvement for Spiking Neural Network Design](https://arxiv.org/abs/2612.05516)
