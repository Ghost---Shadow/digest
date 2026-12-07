# [Goedel-Prover-V2: Scaling Formal Theorem Proving with Scaffolded Data Synthesis and Self-Correction](https://arxiv.org/abs/2508.03613)

## Meta

* Journal   - ICLR 2026
* Year      - 2025 (preprint; accepted at ICLR 2026)
* Author    - Yong Lin, Shange Tang, Bohan Lyu, Ziran Yang, Jui-Hui Chung, Haoyu Zhao, Lai Jiang, Yihan Geng, Jiawei Ge, Jingruo Sun, Jiayun Wu, Jiri Gesi, Ximing Lu, David Acuna, Kaiyu Yang, Hongzhou Lin, Yejin Choi, Danqi Chen, Sanjeev Arora, Chi Jin
* Code      - [Goedel-Prover-V2](https://github.com/Goedel-LM/Goedel-Prover-V2); 8B and 32B models
* Slides    -
* One liner - Improves expert iteration with difficulty-scaffolded proof data, Lean-feedback self-correction, and checkpoint averaging, scaling strong Lean proof performance down to 8B.
* Model     - Goedel-Prover-V2-8B and Goedel-Prover-V2-32B
* Datasets  - miniF2F; PutnamBench; formalized math problems
* Baselines - DeepSeek-Prover-V2-671B and other open-source provers

## What problem does it solve?

- Expert iteration can produce more solved proofs over time, but the model may struggle to learn progressively harder proof tasks
- A failed proof can contain useful verifier feedback that a one-shot supervised example does not capture
- Late training can reduce output diversity, limiting the value of additional sampling

## How does it solve it?

### Training flow

1. Synthesize proof tasks scaffolded by increasing difficulty, so training expands toward harder theorems
2. Use an expert-iteration and reinforcement-learning pipeline to search for and train on successful Lean proofs
3. Train the model to use Lean compiler feedback to revise an incorrect proof
4. Average/merge checkpoints to mitigate diversity loss in later training stages
5. Evaluate standard sampling and a verifier-guided self-correction mode

### Algorithm (conceptual self-correction loop)

```python
proof = model.generate(theorem, difficulty_scaffold=curriculum_level)

for _ in range(max_revisions):
    result = lean.check(theorem, proof)
    if result.is_valid:
        break
    proof = model.revise(theorem, proof, feedback=result.errors_and_goals)

return proof if lean.check(theorem, proof).is_valid else None
```

- Training uses scaffolded data synthesis, expert iteration, RL, and checkpoint averaging; this snippet isolates the inference-time correction idea

### Model

- Releases 8B and 32B Lean prover models
- Uses Lean compiler feedback as part of iterative correction
- Self-correction is an inference procedure that adds attempts and verifier interactions; its score should be read separately from standard pass@k

## How is this paper novel?

- Combines difficulty-scaffolded synthetic data, verifier-guided self-correction, and model averaging in one scaling recipe
- Reports a compact 8B model reaching performance comparable to a much larger earlier prover at the same miniF2F pass@32 metric
- Shows self-correction can further improve proof success beyond standard sampling

## List of experiments

- **miniF2F-test, 8B:** **84.6% pass@32**
- **miniF2F-test, 32B:** **88.1% pass@32** in standard mode; **90.4%** in self-correction mode
- **PutnamBench, 32B:** solves **43 problems at pass@32** in standard mode, **57 at pass@32** with self-correction, and **86 at pass@184** with self-correction
- The authors report the 8B pass@32 score exceeds DeepSeek-Prover-V2-671B's score under the same metric
- Results depend on sampling and, in self-correction mode, extra Lean feedback loops; compare only against matching evaluation settings

### Ablation Studies

- The paper investigates scaffolded data synthesis, verifier-guided correction, and model averaging as contributors to the final prover

### Efficiency analysis

- The 8B result shows a favorable model-size/performance point relative to 671B at the same reported miniF2F pass@32 metric
- Self-correction improves the 32B result from **88.1%** to **90.4%**, at added inference and verifier cost
- Putnam pass@184 should not be directly ranked against results using different attempt budgets

## Preliminaries

### Expert iteration

- Search produces new verified proofs; those proofs become training data for the next model iteration
- Scaffolded synthesis orders generated tasks by difficulty to support a curriculum

### Verifier-guided self-correction

- The model receives Lean's error or goal feedback and tries to revise the proof
- The feedback is grounded in formal checking, though the model still has to interpret and act on it correctly

## GPU hours

- No single end-to-end GPU-hour figure is stated in the abstract; training combines large-scale data synthesis, expert iteration, RL, and repeated Lean evaluation.

## Key takeaways

- Better data scheduling and self-correction can matter as much as simply increasing model size
- The 8B model's miniF2F result is especially notable because it is reported under the same pass@32 metric as the cited 671B comparison
- Verifier interaction costs should be included when comparing self-correcting systems

## What I still do not understand?

- How much of the compact model's result is reproducible with a public, fixed compute budget?
- Does compiler-feedback self-correction improve proofs outside the benchmarks used to build the training curriculum?

## Ideas to pursue

- Compare self-correction with independent resampling using equal numbers of Lean calls
- Measure the diversity and reuse of synthetic proof tasks across curriculum stages
