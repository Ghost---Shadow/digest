# [Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents](https://arxiv.org/abs/2505.22954)

## Meta

* Journal   - ICLR (2026) / arXiv (2025)
* Year      - 2025
* Author    - University of British Columbia, Sakana AI (Jenny Zhang, Shengran Hu, Cong Lu, Robert Lange, Jeff Clune)
* Code      - [github.com/jennyzzt/dgm](https://github.com/jennyzzt/dgm)
* Slides    - 
* One liner - Replaces the uncomputable formal proofs of Schmidhuber's Gödel Machine with Darwinian open-ended archive search and empirical coding benchmarks, growing self-modifying coding agents.
* Model     - Frozen foundation models inside an editable Python agent (`Claude 3.5 Sonnet` for self-modification and SWE-bench; `o3-mini` for Polyglot evaluation)
* Datasets  - SWE-bench (real GitHub issues), Polyglot (multi-language repository coding tasks)
* Baselines - Initial seed coding agent (`20.0%` on SWE-bench, `14.2%` on Polyglot)

## What problem does it solve?

- Jürgen Schmidhuber's theoretical **Gödel Machine** (2003) rewrites its own code only when it can *mathematically prove* the rewrite increases expected utility—impractical for real-world neural/agentic systems
- Fixed human-designed coding agents plateau on software engineering benchmarks unless engineers manually add tools, context handlers, and review loops
- Greedy single-lineage self-editing easily gets stuck in local optima or breaks the agent's ability to edit itself

## How does it solve it?

### Evolution flow (`DGM_outer.py`)

1. Initialize an **archive** with a seed coding agent (`coding_agent.py`) powered by a frozen foundation model plus basic bash/file-editing tools
2. In each outer generation, **sample** parent agents from the archive (balancing performance and novelty / exploration so stepping stones are kept)
3. The sampled agent uses its frozen foundation model + tools to **propose and implement a self-modification** to its own codebase (e.g., better file-editing tools, peer-review loops, context-window management)
4. Verify that the modified agent **still compiles and can execute self-modifications**, then evaluate it empirically on coding benchmark subsets (SWE-bench / Polyglot) inside sandboxed containers
5. Add valid, compiling variants back to the growing evolutionary **archive tree** (not only the single highest scorer, preserving diverse stepping stones)

### Inference

1. Select top-performing agents from the final archive and run them as standard coding agents on held-out test tasks
2. No further self-modification runs during final test evaluation

### Algorithm

```python
archive = [seed_coding_agent]

for generation in range(num_generations):
    parent = sample_from_archive(archive)  # balances score + archive diversity
    child = parent.self_modify(foundation_model=LLM)
    if compiles_and_valid(child):
        child.score = evaluate_in_sandbox(child, benchmark_tasks)
        archive.append(child)
```

### Model

- Frozen foundation models (`Claude 3.5 Sonnet`, `o3-mini`) wrapped in an editable agent codebase (`coding_agent.py`, `tools/`, `prompts/`)
- No model weights are trained; all self-improvement happens in agent code, tools, and prompts

## How is this paper novel?

- Practical realization of the Gödel Machine idea by swapping formal utility proofs for **empirical validation** on real software engineering tasks
- Uses **open-ended Darwinian archive search** (retaining diverse stepping stones rather than greedy hill-climbing) so non-monotonic or exploratory edits can unlock later breakthroughs
- Demonstrates that an agent can autonomously invent nontrivial software-engineering harness features (patch validation, multi-attempt review, long-context management)

## List of experiments

| Benchmark | Initial seed agent | Evolved DGM agent |
|---|---|---|
| SWE-bench | `20.0%` | `50.0%` |
| Polyglot | `14.2%` | `30.7%` |

- Discovered self-modifications included improved file viewing/editing tools, automated peer-review / verification loops, and better long-context management

### Ablation Studies

- **Compute scaling:** Capability scales steadily as more evolutionary generations and compute are allocated to the open-ended search
- **Open-ended archive vs. greedy hill-climbing:** Keeping an archive of diverse agents preserves stepping stones needed for larger downstream jumps

### Efficiency analysis

- Trade-off between archive evaluation cost and discovered capability: evaluating each candidate across sandboxed SWE-bench/Polyglot instances is compute-intensive, motivating later sample-efficient search frameworks (such as `ShinkaEvolve`)

## Preliminaries

### Gödel Machine (Schmidhuber, 2003)

- A self-referential universal problem solver that can rewrite any part of its own code (including the proof searcher) once it finds a formal proof that the rewrite improves expected future utility
- Fails in practice on neural/LLM systems because environment dynamics and LLM behavior cannot be formally proved

### Open-ended / quality-diversity search

- Instead of keeping only the single best solution, maintain a population archive of diverse solutions so intermediate "stepping stones" remain available for future mutations

## GPU hours

- No GPU training hours (uses API inference with `Claude 3.5 Sonnet` and `o3-mini` inside sandboxed CPU containers); exact API dollar/token cost not listed in summary.

## Key takeaways

- Replacing formal proofs with empirical benchmark validation makes self-rewriting coding agents work in practice (`20.0% -> 50.0%` on SWE-bench, `14.2% -> 30.7%` on Polyglot)
- Maintaining an open-ended archive of stepping stones is critical—agents discover multi-step harness improvements that greedy search misses
- Sandboxing and strict human oversight are essential when agents execute self-written code

## What I still do not understand?

## Ideas to pursue

- Combine DGM's open-ended archive with `ShinkaEvolve`-style novelty rejection-sampling and bandit LLM selection to cut outer-loop evaluation cost
- Add `TRUST`-style statistical gating or `GUARD` regression checks so benchmark noise does not pollute the archive

## Similar papers

- [ShinkaEvolve: Towards Open-Ended And Sample-Efficient Program Evolution](https://arxiv.org/abs/2509.19349)
- [Recursive self-improvement of AI research agents](https://arxiv.org/abs/2609.26457)
- [RSI-Env: An Open-Ended Environment for Recursive Self-Improvement of Agents](https://arxiv.org/abs/2611.01736)
- [Self-Improvement Memory Enables Continual Recursive Self-Improvement](https://arxiv.org/abs/2611.18856)
