# [InternLM2.5-StepProver: Advancing Automated Theorem Proving via Expert Iteration on Large-Scale LEAN Problems](https://arxiv.org/abs/2410.15700)

## Meta

* Journal   - arXiv
* Year      - 2024
* Author    - Zijian Wu, Suozhi Huang, Zhejian Zhou, Huaiyuan Ying, Jiayu Wang, Dahua Lin, Kai Chen
* Code      - [InternLM-Math](https://github.com/InternLM/InternLM-Math); models and searched proofs released
* Slides    -
* One liner - Scales expert iteration over a large Lean problem set and adds a learned critic to steer search toward promising proof branches.
* Model     - InternLM2.5-StepProver policy and critic models (7B class)
* Datasets  - Lean-Workbook / Lean-Workbook-Plus; miniF2F; ProofNet; Putnam
* Baselines - InternLM2-StepProver, DeepSeek-Prover-V1.5-RL, other open theorem provers

## What problem does it solve?

- Theorem proving needs many formal problems and successful proofs for iterative training
- Search effort is highly imbalanced: most CPU time is spent on problems that remain unsolved
- Best-first search ranked only by policy likelihood often fails to reach deeper proofs

## How does it solve it?

### Expert iteration and critic-guided search

1. Run a Lean proof policy over a large set of formalized math problems
2. Verify candidate proofs and collect successful traces
3. Fine-tune the policy on discovered proofs, then repeat the search-and-training cycle
4. Train a critic to estimate which problems or proof states are promising
5. Use critic guidance to allocate trials and explore deeper proof paths, alongside best-first search
6. Use informal proof skeletons in some settings to help connect mathematical reasoning with Lean steps

### Algorithm (conceptual expert-iteration loop)

```python
policy, critic = initialize_policy(), initialize_critic()
proof_bank = []

for round_idx in range(num_rounds):
    tasks = choose_tasks(problem_pool, critic=critic)
    proofs = search_with_lean(policy, tasks, critic=critic)
    proof_bank.extend(p for p in proofs if lean.check(p))
    policy = fine_tune(policy, proof_bank)
    critic = train_critic(critic, tasks, proofs)
```

- This abstracts the paper's search, proof verification, and expert-iteration stages; it omits implementation-specific search details

### Model

- InternLM2.5-StepProver includes a proof policy and learned critic
- The paper uses a large Lean-Workbook search campaign, reporting more than **20,000 CPU days** of attempted search
- The approach is expert iteration: the system learns from proofs it can discover and verify itself

## How is this paper novel?

- Scales expert iteration to a large corpus of Lean problems
- Uses a critic to direct search rather than using policy likelihood alone
- Quantifies how concentrated proof-search compute is among the subset of solvable problems

## List of experiments

- **MiniF2F-test:** **65.9%**; MiniF2F-valid: **69.6%**
- **MiniF2F pass@64:** **59.2%** in the reported best-first setting
- **ProofNet:** **27.0% pass@256** on the whole dataset
- **Putnam:** solves **6 problems** in the reported setup
- **Lean-Workbook-Plus:** proves or disproves **17.0%** of problems, up from **9.5%** reported at the dataset's release
- Of the reported Lean-Workbook search compute, **331 CPU days (1.5%)** yielded the 17.0% solved/disproved problems; the remaining **21,033 CPU days** did not produce successful outcomes

### Ablation Studies

- The paper studies critic-guided search against policy-only best-first search and analyzes the impact of proof skeletons on benchmark tasks

### Efficiency analysis

- A learned critic aims to spend search on promising states; the resource analysis shows how much of a large search budget can be consumed by hard or currently unsolved tasks

## Preliminaries

### Expert iteration

- Alternate between searching for proofs and training on the successful proofs found so far
- The prover supplies its own verified training examples, reducing dependence on human-written proof traces

### Critic-guided search

- A policy proposes the next tactic; a critic scores a state or problem for search priority
- Separating proposal from evaluation can help search past locally likely but unproductive steps

## GPU hours

- Search cost is reported in CPU days: more than **20,000 CPU days** across the Lean-Workbook effort. A comparable total GPU-hour figure is not given.

## Key takeaways

- Self-training can scale formal proof discovery, but proof search is expensive and compute is concentrated on difficult tasks
- A critic can help prioritize search beyond next-tactic likelihood
- Scores depend on search budget, dataset split, and use of informal proof skeletons; those settings must accompany comparisons

## What I still do not understand?

- Can critic guidance reliably distinguish hard-but-solvable problems from problems that are currently beyond the policy?
- How much of the benchmark performance is due to expert iteration versus the cumulative search budget?

## Ideas to pursue

- Evaluate a fixed policy with and without critic guidance under identical Lean-call budgets
- Use solved-problem prediction to adaptively stop search and measure the resulting resource savings
