# [Embarrassingly Simple Self-Distillation Improves Code Generation](https://arxiv.org/abs/2604.01193)

## Meta

* Journal   - arXiv
* Year      - 2026
* Author    - Apple (Ruixiang Zhang, Richard He Bai, Huangjie Zheng, Navdeep Jaitly, Ronan Collobert, Yizhe Zhang)
* Code      - [github.com/apple/ml-ssd](https://github.com/apple/ml-ssd)
* Slides    -
* One liner - Fine-tunes a code model on its own unverified samples, drawn at a high, truncated temperature. This gains up to +12.9 pass@1 on LiveCodeBench with no verifier, teacher or RL.
* Model     - Llama-3.1-8B-Instruct, Qwen3-4B-Instruct/Thinking-2507, Qwen3-30B-A3B-Instruct/Thinking-2507, GPT-OSS-20B
* Datasets  - About 10K rStarCoder seed prompts, with prompts only and no reference solutions (training). LiveCodeBench v6 and v5 (evaluation). AIME, HumanEval, CruxEval and MMLU (out-of-domain)
* Baselines - The base model with official sampling settings, and the base model at its best-tuned temperature

## What problem does it solve?

- Can a code model improve from its own outputs alone, with no unit tests, teacher, reward model or RL?
  - Teacher distillation is capped by the teacher
  - RL with verifiable rewards needs a sandbox and can be unstable
  - Intrinsic-reward RL (majority vote, entropy minimization) can reward-hack and collapse diversity
- **Precision–exploration conflict:** code has two kinds of token positions
  - **Lock:** one token is right, but a distractor tail remains. A lock wants a low temperature.
  - **Fork:** several continuations are viable, such as the choice of algorithm. A fork wants a higher temperature.
  - A single evaluation temperature must compromise between the two

## How does it solve it?

### Training flow

1. Keep a frozen copy of the base model as the "teacher". It is the same model, decoded differently.
2. For each prompt, sample **one** solution at training temperature `T_train` with top-k/top-p truncation
3. Drop only empty outputs and single-line stubs. No tests are run, and wrong solutions stay in.
4. Fine-tune the base model on the (prompt, solution) pairs with plain token-level cross-entropy

### Inference

1. Sample from the fine-tuned model with its own `T_eval`, top-k and top-p
2. Nothing else happens at test time

### Algorithm

```python
def simple_self_distillation(base_model, prompts, train_decoding, eval_decoding):
    training_pairs = []
    for prompt in prompts:
        # One sample per prompt. Correctness is never checked: the signal is the
        # *shape* of the tempered + truncated distribution, not right answers.
        solution = base_model.generate(prompt, **train_decoding)
        if is_empty(solution) or is_single_line_stub(solution):
            continue
        training_pairs.append((prompt, solution))

    student = copy_of(base_model)
    for prompt, solution in batches(training_pairs):
        loss = -student.log_prob(solution, given=prompt).sum()  # plain SFT
        loss.backward()
        optimizer.step()

    return lambda prompt: student.generate(prompt, **eval_decoding)


def tempered_truncated_target(teacher_next_token_probs, temperature, top_k, top_p):
    """What the student is actually fitted to at each context (vLLM order: T, then top-k, then top-p)."""
    tempered = teacher_next_token_probs ** (1 / temperature)
    tempered = tempered / tempered.sum()

    ranked_tokens = tempered.argsort(descending=True)[:top_k]
    cumulative_mass = tempered[ranked_tokens].cumsum() / tempered[ranked_tokens].sum()
    kept_tokens = ranked_tokens[: first_index_where(cumulative_mass >= top_p) + 1]

    target = zeros_like(tempered)
    target[kept_tokens] = tempered[kept_tokens] / tempered[kept_tokens].sum()
    return target
```

- Sampling a solution and training on it is a one-sample estimate of `cross_entropy(tempered_truncated_target, student)` at every position

### Equations

- Per-context loss: `L(θ) = E_{v~q}[-log p_θ(v | context)]`, where `q` is the tempered, truncated teacher
- Decomposition, with retained set `S` and `T = T_train`:

  `L(θ) = -log KeptMass_θ(S) + (1 - T) · H_{1/T}(p_θ(·|S)) + T · KL(q ‖ p_{θ,T}(·|S)) + const`

  - **Support compression,** `-log KeptMass_θ(S)`: pushes the student's mass off the tokens outside `S`. This **sharpens locks** by removing the tail from the weights.
  - **Within-support reshaping,** `(1 - T) · H_{1/T}`: `H_{1/T}` is the Rényi entropy of order `1/T`. For `T > 1` the coefficient is negative, so minimizing the loss raises entropy among the kept tokens. This **flattens forks**.
  - **Alignment,** `T · KL(...)`: matches the tempered student to the target inside `S`
- At `T = 1` with no truncation the expected gradient is zero, because `E_{y~p_θ}[∇ log p_θ(y)] = 0`. All of the signal comes from the mismatch between the decoding transform and the identity.
- Without truncation, performance tracks `T_eff = T_train × T_eval` (R² = 0.75), peaking near `T_eff ≈ 1.2`

### Model

- Megatron-LM on 8×B200, AdamW with cosine decay, peak LR 5e-6, global batch 32, sequence length 65,536
- 2,500 iterations for instruct models, 300 for thinking models
- Sampling with vLLM

## How is this paper novel?

- Shows that self-training with **no correctness filter** helps code generation. STaR, ReST-EM and CodeRL all filter samples by correctness.
- Explains the gain as per-context distribution reshaping (locks sharpened, forks flattened). A global decoding knob cannot do this, because any temperature/top-k/top-p is the same power transform in every context.
- Keeps pass@k diversity, unlike entropy-minimization style unsupervised RL

## List of experiments

| LiveCodeBench v6 pass@1 | Gain over base |
|---|---|
| Qwen3-30B-A3B-Instruct | **+12.9** (42.4 → 55.3) |
| Qwen3-4B-Instruct | +7.5 |
| GPT-OSS-20B | +5.3 |
| Llama-3.1-8B-Instruct | +3.5 |
| Qwen3-4B-Thinking | +3.3 |
| Qwen3-30B-A3B-Thinking | +2.1 |

- **LCB v5:** Qwen3-30B-Instruct goes from 45.8 to 54.3 (+8.5)
- **Gains are larger on harder problems.** Qwen3-30B-Instruct pass@1 gains are easy +6.5, medium +14.2 and hard +15.3. Hard pass@5 goes from 31.1 to 54.1.
- **pass@5 gains exceed pass@1 gains:** Qwen3-30B-Instruct gains +18.1 at pass@5 vs +12.9 at pass@1. Qwen3-4B-Instruct gains +15.8 vs +7.5.
- **SSD beats the best-tuned base temperature.** Sweeping the base temperature moves pass@1 by only 1.5–3 points. SSD still leads by +11.8 (Qwen3-30B-Instruct), +5.8 (4B-Instruct), +2.2 (4B-Thinking) and +1.1 (30B-Thinking).
- **Out-of-domain:** the 30B models stay within about ±2 points everywhere. The smaller models show uneven trade-offs:

| Out-of-domain | AIME'24 | AIME'25 | HE Py | HE Shell | Crux In | Crux Out | MMLU |
|---|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | 4.7 | 2.0 | 65.2 | 25.3 | 33.9 | 5.9 | 68.4 |
| + SSD | 0.3 | 0.3 | 67.1 | 29.1 | 38.8 | 10.1 | 68.3 |
| Qwen3-4B-Instruct | 61.3 | 44.6 | 87.8 | 47.5 | 85.5 | 77.6 | 70.6 |
| + SSD | 55.0 | 43.3 | 88.4 | 31.7 | 86.8 | 77.6 | 70.0 |
| Qwen3-4B-Thinking | 85.0 | 76.7 | 86.0 | 41.1 | 43.0 | 39.5 | 68.7 |
| + SSD | 84.3 | 77.7 | 87.2 | 38.6 | 52.4 | 49.6 | 68.7 |
| Qwen3-30B-Instruct | 77.3 | 58.5 | 95.1 | 51.3 | 90.3 | 82.9 | 80.2 |
| + SSD | 78.9 | 58.1 | 94.5 | 50.6 | 91.6 | 81.1 | 80.1 |
| Qwen3-30B-Thinking | 91.3 | 80.5 | 94.5 | 52.5 | 94.4 | 92.4 | 78.7 |
| + SSD | 90.6 | 80.1 | 95.1 | 50.6 | 92.5 | 91.6 | 78.4 |

- Llama-8B's AIME collapse is a format failure: it writes a code block instead of a numeric answer

### Ablation Studies

- **Training-time truncation:** raises the ceiling. On Qwen3-30B-Instruct, `T_train = 2.0` with top-k 10 and `T_eval = 1.1` gives 49.7% pass@1 (+7.3), above every untruncated run. Stricter truncation shifts the optimal `T_eff` higher.
- **Garbage-data stress test:** `T_train = 2.0` with no truncation. About 62% of the samples contain no extractable code and the final loss is 11.29, yet the best checkpoint still gives 48.1% pass@1 (+5.7) and 64.0% pass@5 (+10.5). It falls below baseline at `T_eval = 1.3`.
- **Toy model** (an FSM with forks and locks):
  - The teacher's best success rate is 8.32% (at T = 0.64). The student's is 13.77% (at T = 2.09).
  - Locks: the student keeps 94.8% of the mass on the correct token
  - Forks: the teacher's probabilities over the options are [48, 18, 17, 17]%. The student's are [32, 23, 23, 23]%, a near-uniform plateau.
- **Token-rank analysis** (Qwen3-30B-Instruct): SSD has less tail mass and keeps more tokens after truncation at the same `T_eval`

### Efficiency analysis

- One sample per prompt and a single round of SFT. There is no execution sandbox, reward model or RL loop.
- Inference cost is unchanged

## Preliminaries

### Temperature and truncation

- Temperature `T` is a power transform `p ** (1 / T)`, renormalized. `T < 1` sharpens and `T > 1` flattens.
- Top-k keeps the k most likely tokens. Top-p keeps the smallest prefix whose mass reaches p. Both cut the tail at decode time only; SSD moves that cut into the weights.

### Rényi entropy

- `H_α(p) = log(Σ p_i^α) / (1 - α)`. As `α → 1` it becomes Shannon entropy.

## GPU hours

- Not reported. Training ran on 8×B200.

## Key takeaways

- A model's own unverified samples carry a useful signal when they are drawn under a **different** decoding transform than the identity
- The gain comes from reshaping the distribution, not from correct samples: the 62%-garbage run still helps
- Decoding knobs are global, while the right temperature is per-context. Training can learn the per-context version; tuning the decoder cannot.
- Thinking models gain the least (+2 to +3). My guess is that long reasoning already supplies fork-level exploration.

## What I still do not understand?

- How much would a test filter add on top? The obvious comparison is SSD vs rejection-sampling fine-tuning on the same samples.
- LCB v6 has only about 131 problems, so a few points of pass@1 is a handful of problems. The paper averages 10 repetitions, but the variance across seeds of the SFT run itself is unclear.
- Does iterating SSD keep helping, or does it converge once the tails are gone?
- The main per-model table is an image. These notes only use the numbers the paper quotes in its prose.

## Ideas to pursue

- Iterate SSD for several rounds and track when pass@1 and pass@k saturate
- Apply a different truncation per position, chosen by an entropy estimate, instead of one global training top-k
- Try it on non-code reasoning (math, Lean proofs), where locks and forks also exist
- Mix in a small amount of general data to stop the out-of-domain regressions in small models

## Similar papers

- [STaR: Bootstrapping Reasoning With Reasoning](https://arxiv.org/abs/2203.14465)
- [Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models (ReST-EM)](https://arxiv.org/abs/2312.06585)
- [Born-Again Neural Networks](https://arxiv.org/abs/1805.04770)
- [TTRL: Test-Time Reinforcement Learning](https://arxiv.org/abs/2504.16084)
- [The Curious Case of Neural Text Degeneration (nucleus sampling)](https://arxiv.org/abs/1904.09751)
- [Truncation Sampling as Language Model Desmoothing](https://arxiv.org/abs/2210.15191)
- [Evaluating Large Language Models Trained on Code](../dario/codex.md)
