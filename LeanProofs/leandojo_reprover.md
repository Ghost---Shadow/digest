# [LeanDojo: Theorem Proving with Retrieval-Augmented Language Models](https://arxiv.org/abs/2306.15626)

## Meta

* Journal   - NeurIPS 2023 Datasets and Benchmarks Track
* Year      - 2023
* Author    - Kaiyu Yang, Aidan M. Swope, Alex Gu, Rahul Chalamala, Peiyang Song, Shixing Yu, Saad Godil, Ryan Prenger, Anima Anandkumar
* Code      - [LeanDojo](https://github.com/lean-dojo/LeanDojo) (MIT)
* Slides    -
* One liner - Releases an open Lean research stack and trains ReProver, which retrieves Mathlib premises before generating each next tactic.
* Model     - ReProver, an encoder-decoder tactic generator with a premise retriever
* Datasets  - LeanDojo Benchmark (98,734 theorems/proofs); miniF2F; ProofNet
* Baselines - No-retrieval prover, GPT-4 with best-first search, existing theorem-proving systems

## What problem does it solve?

- LLM theorem-proving work was difficult to reproduce because data, proof-environment access, and code were often private or expensive
- A tactic can be syntactically plausible and still fail because it needs a lemma or definition from a large library
- Random train/test splits can hide whether a prover can use premises it did not see during training

## How does it solve it?

### LeanDojo and ReProver flow

1. Instrument Lean to extract proof states, tactics, and the premises used by each proof step
2. Make Lean available as a programmatic environment, so a model can inspect a goal and submit candidate tactics
3. Train a retriever to rank potentially useful theorems and definitions from the current library
4. Give the proof state and retrieved premises to an encoder-decoder model, which generates the next tactic
5. Repeat tactic generation and Lean checking until the goal is closed or search fails
6. Evaluate on a `novel_premises` split where test proofs rely on premises absent from training

### Algorithm (conceptual)

```python
state = lean.start(theorem)
while not state.is_solved and budget remains:
    premises = retriever.rank(state, accessible_mathlib_premises)
    tactic = prover.generate(state, premises[:k])
    state = lean.apply(tactic, state)
```

### Model

- The paper primarily studies Lean 3; Lean 4 support was early-stage in this work
- ReProver explicitly retrieves premises rather than expecting a model to memorize the whole library
- Training cost is reported as about one GPU week

## How is this paper novel?

- Makes Lean data extraction and interaction reproducible with an open toolkit
- Provides premise annotations and hard negative examples from Lean's program analysis
- Treats premise selection as part of LLM theorem proving and tests generalization to unseen premises
- Releases an open benchmark and model under a permissive license

## List of experiments

- The LeanDojo Benchmark contains **98,734 theorems and proofs**, **128,163 premises**, and **212,787 tactics**
- On its random split, ReProver reaches **51.2% Pass@1**, versus **47.6%** without retrieval
- On the harder `novel_premises` split, it reaches **26.3% Pass@1**, versus **23.2%** without retrieval
- On miniF2F, it reaches **26.5% Pass@1**; on ProofNet it proves **39 of 349** theorems (**13.8% Pass@1**)
- The GPT-4 baseline uses generated tactics plus best-first search; the authors flag possible training-data contamination and caution against direct comparison with other papers' setups

### Ablation Studies

- Retrieval improves both standard and unseen-premise splits over the same prover without retrieval
- The gap between random and `novel_premises` performance shows that library generalization remains a separate challenge

### Efficiency analysis

- ReProver requires about **one GPU week** of training, with the proof assistant and open-source artifacts lowering the cost of follow-up experiments

## Preliminaries

### Tactics and proof states

- Lean tactics transform a current goal into zero or more new goals
- A proof is complete when Lean's kernel accepts a term that closes every goal

### Premise selection

- Premises are named results and definitions available in the environment
- A useful tactic often depends on finding the right library fact; retrieval makes those facts explicit model inputs

## GPU hours

- About one GPU week for ReProver training; evaluation search also incurs Lean CPU time.

## Key takeaways

- Retrieval can improve tactic generation, especially when a proof needs facts from a large library
- A benchmark split with unseen premises tests a harder and more realistic form of generalization than a random split
- The paper's durable contribution is infrastructure as much as model performance

## What I still do not understand?

- How well do these retrieval results transfer from the paper's Lean 3 setting to current Lean 4 and Mathlib versions?
- How much of the remaining gap comes from retrieval misses versus tactic generation and search?

## Ideas to pursue

- Compare premise retrieval and whole-proof reasoning on a fixed Lean 4 benchmark with the same search budget
- Measure performance as the library changes, including newly added premises and theorem renamings
