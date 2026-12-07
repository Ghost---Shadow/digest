# [DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition](https://arxiv.org/abs/2504.21801)

## Meta

* Journal   - arXiv
* Year      - 2025
* Author    - Z. Z. Ren, Zhihong Shao, Junxiao Song, Huajian Xin, Haocheng Wang, Wanjia Zhao, Liyue Zhang, Zhe Fu, Qihao Zhu, Dejian Yang, Z. F. Wu, Zhibin Gou, Shirong Ma, Hongxuan Tang, Yuxuan Liu, Wenjun Gao, Daya Guo, Chong Ruan
* Code      - [DeepSeek-Prover-V2](https://github.com/deepseek-ai/DeepSeek-Prover-V2); 7B and 671B model releases
* Slides    -
* One liner - Uses DeepSeek-V3 to recursively decompose formal problems into subgoals, builds cold-start proof traces, then trains Lean 4 provers with RL.
* Model     - DeepSeek-Prover-V2-7B and DeepSeek-Prover-V2-671B
* Datasets  - miniF2F; ProofNet; PutnamBench; ProverBench (325 problems, including 15 AIME 2024–25 problems)
* Baselines - DeepSeek-Prover-V1.5 and other neural provers; DeepSeek-V3 on natural-language answer generation for selected AIME problems

## What problem does it solve?

- Formal proof generation requires both a global mathematical plan and correct low-level Lean steps
- Training on isolated completed proofs gives limited supervision about how to decompose a difficult theorem
- Very large provers may solve problems only with many samples, while smaller models need better initialization and structure

## How does it solve it?

### Recursive subgoal decomposition

1. Prompt DeepSeek-V3 to produce a high-level proof sketch for a complex theorem and break it into subgoals
2. Formalize those subgoals in Lean 4 and prove the tractable ones
3. Synthesize successful subgoal proofs into a chain of reasoning that serves as cold-start training data
4. Combine the formal proof traces with step-by-step mathematical reasoning
5. Train the specialized prover with reinforcement learning and use the resulting model to solve the original theorem
6. Use a two-model setup in some experiments: a general-purpose DeepSeek-V3 performs decomposition while the specialized 7B prover handles formal subgoals

### Algorithm (conceptual recursive decomposition)

```python
def prove(goal, depth=0):
    if depth == max_depth:
        return lean_prover.search(goal)

    subgoals = deepseek_v3.decompose_and_formalize(goal)
    subproofs = [prove(g, depth + 1) for g in subgoals]
    if all(lean.check(g, p) for g, p in zip(subgoals, subproofs)):
        return lean_prover.combine(goal, subgoals, subproofs)
    return lean_prover.search(goal)
```

- This captures the cold-start data-generation idea; the released system uses more involved data synthesis, training, and proof search

### Model

- 7B and 671B variants; V2-7B builds on DeepSeek-Prover-V1.5-Base
- The 7B model supports up to 32K context in the released model card
- ProverBench adds 325 formalized problems, including selected AIME problems

## How is this paper novel?

- Treats proof decomposition as an explicit part of the prover's training pipeline
- Uses recursively solved formal subgoals to bridge informal planning and Lean proof construction
- Shows a general-purpose frontier model can scaffold a smaller specialized prover
- Evaluates both established theorem benchmarks and recently formalized competition problems

## List of experiments

- **miniF2F-test, 671B:** **82.4% pass@32**, **88.9% pass@8,192**
- **miniF2F-valid, 671B:** **91.0%** reported in the paper
- **ProofNet-test:** **37.1% pass@1,024**
- **PutnamBench:** solves **49 of 658** problems
- **ProverBench AIME subset:** proves **6 of 15** selected 2024–25 AIME problems; DeepSeek-V3 solves 8 of these using natural-language majority voting, a different task and success criterion
- The paper also reports the DeepSeek-V3 + specialized 7B subgoal-guided setup reaching **90.2%** on miniF2F-valid

### Ablation Studies

- The paper compares model sizes, subgoal-guided data/training, and sampling budgets
- The 7B prover's performance with DeepSeek-V3 decomposition indicates that a capable general model can contribute useful proof structure without being the final Lean proof generator

### Efficiency analysis

- The 671B model's strongest score uses pass@8,192, whereas pass@32 gives a lower but still substantial **82.4%**
- Comparing model sizes without accounting for the external decomposition model and sampling budget can hide total system cost

## Preliminaries

### Subgoals in Lean

- A tactic can turn one goal into several obligations; the original theorem is complete only when every obligation is proved
- Solving smaller obligations can make a difficult proof trajectory easier to learn and search

### Cold-start data

- Initial successful examples are used to start RL from a stronger policy than raw next-token imitation alone would provide

## GPU hours

- Not reported as one directly comparable end-to-end GPU-hour figure; the pipeline uses DeepSeek-V3 generation, Lean proof search, and RL training.

## Key takeaways

- Decomposition is a practical interface between informal mathematical planning and machine-checked proof steps
- The 7B specialist plus a general-purpose decomposer is an interesting alternative to using only one very large model
- Pass@k and external model calls are essential context for the best reported results

## What I still do not understand?

- How much does recursively solved subgoal data improve over equally large synthetic proof traces without decomposition?
- What is the total inference cost of the two-model decomposition pipeline on a fixed set of problems?

## Ideas to pursue

- Compare subgoal decomposition strategies with equal verifier-call and token budgets
- Track whether intermediate subgoals transfer to new theorems rather than only helping the original proof
