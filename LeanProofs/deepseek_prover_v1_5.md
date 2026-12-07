# [DeepSeek-Prover-V1.5: Harnessing Proof Assistant Feedback for Reinforcement Learning and Monte-Carlo Tree Search](https://arxiv.org/abs/2408.08152)

## Meta

* Journal   - arXiv
* Year      - 2024
* Author    - Huajian Xin, Z. Z. Ren, Junxiao Song, Zhihong Shao, Wanjia Zhao, Haocheng Wang, Bo Liu, Liyue Zhang, Xuan Lu, Qiushi Du, Wenjun Gao, Qihao Zhu, Dejian Yang, Zhibin Gou, Z. F. Wu, Fuli Luo, Chong Ruan
* Code      - [DeepSeek-Prover-V1.5](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5)
* Slides    -
* One liner - Combines Lean feedback, reinforcement learning, and intrinsic-reward-guided tree search to improve Lean 4 proof generation.
* Model     - DeepSeek-Prover-V1.5-Base and DeepSeek-Prover-V1.5-RL (7B family)
* Datasets  - Lean 4 theorem-proving data; miniF2F; ProofNet
* Baselines - DeepSeek-Prover-V1; prior neural provers and tree-search systems

## What problem does it solve?

- A model can generate a plausible proof script that Lean rejects; the verifier's feedback is useful training signal
- Whole-proof sampling does not expose intermediate proof states to targeted search
- Search can repeatedly explore similar failed paths unless the system encourages diversity

## How does it solve it?

### Training and search flow

1. Start from a Lean 4 language model fine-tuned for formal proof generation
2. Use Lean's compiler/verifier to determine whether generated proof candidates close the goal
3. Reinforce successful proof behavior using verifier-derived rewards
4. At inference, apply **RMaxTS**, a Monte-Carlo tree-search variant with intrinsic rewards for diverse exploration
5. Use the proof assistant to validate candidate tactics and complete proof trajectories

### Algorithm (conceptual RMaxTS loop)

```python
root = lean.start(theorem)
tree = SearchTree(root)

while budget.remains():
    node = tree.select_with_intrinsic_reward()
    tactic = policy.sample(node.proof_state)
    next_state = lean.apply(tactic, node.proof_state)
    reward = verifier_reward(next_state) + exploration_bonus(node, tactic)
    tree.expand(node, tactic, next_state, reward)

proof = tree.best_complete_proof()
```

- Lean determines whether each candidate state and completed proof is valid
- The exploration bonus is a conceptual sketch of RMaxTS's intrinsic-reward signal, not the paper's full scoring equation

### Model

- Open-source 7B model family, with base and reinforcement-learning variants
- The method improves both training and inference relative to the first DeepSeek-Prover
- Reports use Lean 4 and evaluate on both high-school competition proofs and undergraduate-level material

## How is this paper novel?

- Makes proof-assistant feedback part of the reinforcement-learning signal
- Adds intrinsic reward to MCTS to encourage exploring distinct proof paths
- Demonstrates a combined learning-and-search recipe rather than relying only on single-pass proof generation

## List of experiments

- On miniF2F-test, DeepSeek-Prover-V1.5 reports **63.5%** in its search setting
- On ProofNet, it reports **25.3%** under its paper's evaluation budget
- These figures are search-budget-dependent and should not be compared directly with pass@1 or with other papers' sampling setups

### Ablation Studies

- The paper compares training/inference variants and search strategies, reporting gains from reinforcement learning and RMaxTS over the preceding V1 setup

### Efficiency analysis

- Search uses repeated Lean calls; performance therefore trades inference compute for more proof attempts
- The paper reports pass rates at specified sampling/search budgets rather than a compute-normalized comparison across systems

## Preliminaries

### Lean feedback

- Lean reports whether each tactic is accepted and what goals remain
- This creates an executable reward signal for training formal proof generation

### Monte-Carlo tree search

- Search nodes correspond to proof states; actions are candidate tactics
- Intrinsic reward encourages exploring useful or novel branches, while Lean determines validity

## GPU hours

- Not stated as one directly comparable end-to-end GPU-hour figure; training and search use substantial compute, including repeated Lean verification.

## Key takeaways

- A formal verifier provides unusually crisp feedback for learning and search: proof candidates either type-check or they do not
- Search remains a major contributor to headline scores, so the attempt budget belongs beside every result
- V1.5 is an important transition from proof synthesis toward verifier-guided reasoning loops

## What I still do not understand?

- How much of the improvement is attributable to the intrinsic reward versus the larger search budget?
- How robust are the reported gains to Lean and Mathlib version changes?

## Ideas to pursue

- Report solved-theorem curves against wall-clock and verifier calls, not only pass@k
- Compare verifier-derived RL rewards with supervised training on the same successful search traces
