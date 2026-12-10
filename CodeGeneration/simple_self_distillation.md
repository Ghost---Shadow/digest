# [Embarrassingly Simple Self-Distillation Improves Code Generation](https://arxiv.org/abs/2604.01193)

**TL;DR:** Sample one solution per prompt from the model at a high, truncated temperature. Do not check whether it is correct. Fine-tune the same model on these samples with plain SFT. LiveCodeBench pass@1 goes up by 2 to 13 points, because training reshapes each token distribution in a way that no decoding setting can copy.

**Source Code:** [apple/ml-ssd](https://github.com/apple/ml-ssd)

**Datasets:**
- Training prompts: about 10K competitive-programming problems from the rStarCoder seed subset. Only the prompts are used, not the reference solutions.
- Evaluation: LiveCodeBench v6 (Feb–May 2025, main) and v5 (Aug 2024–Feb 2025).
- Out-of-domain checks: AIME'24 and '25, HumanEval (Python, Shell), CruxEval and MMLU.

**Author:** Apple (Ruixiang Zhang, Richard He Bai, Huangjie Zheng, Navdeep Jaitly, Ronan Collobert, Yizhe Zhang)

**Journal:** arXiv (2604.01193)

**Year of Submission:** 2026

## What problem does it solve?

- Can a code model improve using only its own unverified outputs? That rules out a verifier, unit tests, a teacher, a reward model and RL.
- The existing routes all have a cost:
  - Teacher distillation is capped by the teacher.
  - RL with verifiable rewards needs an execution sandbox and can be unstable.
  - Intrinsic-reward RL (majority vote, entropy minimization) can reward-hack and collapse.
- The paper's diagnosis is the **precision–exploration conflict**. Code has two kinds of token positions:
  - **Locks.** One token is clearly right, but a long tail of wrong tokens remains. A lock needs precision, which means a low temperature.
  - **Forks.** Several continuations are all viable, such as which algorithm or which loop structure. A fork needs exploration, which means a higher temperature.
- One evaluation temperature has to serve both. A low temperature protects the locks but collapses the forks onto the single top choice. A high temperature opens the forks but lets the tail back in at the locks.

## How does it solve it?

The method is called SSD (simple self-distillation).

### Training flow

1. Freeze a copy of the base model as the "teacher". It is the same model, just decoded differently.
2. For each prompt, sample **one** solution with a training temperature `T_train` and truncation (top-k and/or top-p).
3. Drop only degenerate outputs: empty ones and single-line stubs. No tests are run, and wrong solutions stay in.
4. Fine-tune the base model on these (prompt, solution) pairs with ordinary token-level cross-entropy.
5. Decode the fine-tuned model with a separate evaluation setting (`T_eval`, top-k, top-p).

Training setup:
- Megatron-LM on 8×B200, AdamW with cosine decay, peak LR 5e-6, global batch 32, sequence length 65,536.
- Instruct models train for 2,500 iterations; thinking models for 300.

Models:
- Llama-3.1-8B-Instruct
- Qwen3-4B-Instruct/Thinking-2507
- Qwen3-30B-A3B-Instruct/Thinking-2507
- GPT-OSS-20B

### Pseudocode

```python
def sample_self_distillation_data(base_model, prompts, train_temperature, train_top_k, train_top_p):
    training_pairs = []
    for prompt in prompts:
        # One sample per prompt is enough. Nothing is executed and nothing is
        # checked for correctness: the gain comes from the *shape* of the
        # sampled distribution, not from the samples being right.
        solution = base_model.generate(
            prompt,
            temperature=train_temperature,  # usually > 1: flattens the head of each distribution
            top_k=train_top_k,              # truncation cuts the distractor tail
            top_p=train_top_p,
        )
        if is_empty(solution) or is_single_line_stub(solution):
            continue  # the only filter: degenerate outputs
        training_pairs.append((prompt, solution))
    return training_pairs


def simple_self_distillation(base_model, prompts, train_decoding, eval_decoding):
    training_pairs = sample_self_distillation_data(base_model, prompts, **train_decoding)

    student = copy_of(base_model)  # starts from the same weights as the teacher
    for prompt, solution in batches(training_pairs):
        # Plain SFT: negative log-likelihood of the sampled tokens
        loss = -student.log_prob(solution, given=prompt).sum()
        loss.backward()
        optimizer.step()

    # The evaluation temperature is tuned separately. It composes with the
    # training temperature (see "Hyperparameters" below).
    return lambda prompt: student.generate(prompt, **eval_decoding)
```

What the student is actually fitted to, per context. This follows vLLM's order: temperature first, then top-k, then top-p.

```python
def tempered_truncated_target(teacher_next_token_probs, temperature, top_k, top_p):
    # Temperature is a power transform: p ** (1 / T), renormalized
    tempered = teacher_next_token_probs ** (1 / temperature)
    tempered = tempered / tempered.sum()

    # Keep the top-k tokens, then the smallest prefix of them reaching top_p mass
    ranked_tokens = tempered.argsort(descending=True)[:top_k]
    cumulative_mass = tempered[ranked_tokens].cumsum() / tempered[ranked_tokens].sum()
    kept_tokens = ranked_tokens[: first_index_where(cumulative_mass >= top_p) + 1]

    # Renormalize on the kept support; everything else gets zero
    target = zeros_like(tempered)
    target[kept_tokens] = tempered[kept_tokens] / tempered[kept_tokens].sum()
    return target

# Sampling one solution and training on it with cross-entropy is a one-sample
# estimate of: cross_entropy(tempered_truncated_target(...), student_next_token_probs)
```

### Equations

Per-context loss is the cross-entropy from the tempered, truncated teacher `q` to the student:

`L(θ) = E_{v~q}[ -log p_θ(v | context) ]`

The paper decomposes it, for retained token set `S` and `T = T_train`:

`L(θ) = -log KeptMass_θ(S)  +  (1 - T) · H_{1/T}(p_θ(·|S))  +  T · KL(q ‖ p_{θ,T}(·|S))  +  const`

1. **Support compression**, `-log KeptMass_θ(S)`. This term pushes the student's probability off tokens outside `S`. Their logit gradient is `+p_θ(v)`, which drives them down. This term **sharpens the locks**: the distractor tail is deleted from the model itself, not just hidden at decode time.
2. **Within-support reshaping**, `(1 - T) · H_{1/T}(...)`. `H_{1/T}` is the Rényi entropy of order `1/T`. With `T > 1` the coefficient is negative, so minimizing the loss *raises* the entropy among the kept tokens. This term **flattens the forks**: viable alternatives get closer to equal probability.
3. **Alignment**, `T · KL(...)`. This term matches the tempered student to the target inside `S`.

Why plain self-training at `T = 1` without truncation does nothing: the expected gradient of `log p_θ(y)` with `y ~ p_θ` is zero (the score-function identity). The model is already a fixed point of its own samples, so all of SSD's signal comes from the mismatch between the training-time decoding transform and the identity.

### Why can't you just tune the decoder?

- Any decode-only policy, meaning any temperature, top-k or top-p, applies **one** power transform to a prefix of the frozen token ranking, and it applies the same one in every context.
- It cannot sharpen locks and flatten forks at the same time, because it doesn't know which context is which.
- SSD bakes the truncation into the weights. Afterwards, the tail at a lock is already small. You can then decode at a moderate temperature that explores at forks without reopening the tail at locks.
- Empirically, sweeping the base model's temperature moves pass@1 by only 1.5–3 points, while SSD gains up to 12.9.

### Hyperparameters

- **Without truncation,** performance tracks the effective temperature `T_eff = T_train × T_eval`, with R² = 0.75. The peak is near `T_eff ≈ 1.2`. Training and evaluation temperatures compose.
- **With truncation,** the ceiling rises. Example: Qwen3-30B-Instruct, `T_train = 2.0`, training top-k 10, `T_eval = 1.1` gives 49.7% pass@1 (+7.3), above every untruncated run in the sweep. Stricter truncation also moves the optimal `T_eff` higher.

### Inference

Ordinary sampling from the fine-tuned model with its own tuned `T_eval` and truncation. Nothing extra happens at test time.

## Results

LiveCodeBench v6 pass@1, base → SSD:

| Model | Gain (pp) |
|---|---|
| Qwen3-30B-A3B-Instruct | +12.9 (42.4 → 55.3) |
| Qwen3-4B-Instruct | +7.5 |
| GPT-OSS-20B | +5.3 |
| Llama-3.1-8B-Instruct | +3.5 |
| Qwen3-4B-Thinking | +3.3 |
| Qwen3-30B-A3B-Thinking | +2.1 |

- **The gains are larger on hard problems.** For Qwen3-30B-Instruct the pass@1 gains are:

  | Difficulty | Gain (pp) |
  |---|---|
  | Easy | +6.5 |
  | Medium | +14.2 |
  | Hard | +15.3 |

  Hard pass@5 goes from 31.1 to 54.1.
- **pass@5 gains exceed pass@1 gains.** For Qwen3-30B-Instruct they are +18.1 and +12.9. So diversity is preserved and not collapsed, unlike in entropy-minimization methods.
- **The gains hold against the best-tuned base temperature.** SSD still leads by:

  | Model | Lead (pp) |
  |---|---|
  | Qwen3-30B-Instruct | +11.8 |
  | Qwen3-4B-Instruct | +5.8 |
  | Qwen3-4B-Thinking | +2.2 |
  | Qwen3-30B-Thinking | +1.1 |
- **The gains don't come from correct samples.** A stress test used Qwen3-30B-Instruct at `T_train = 2.0` with no truncation:
  - About 62% of the training samples contained no extractable code at all.
  - The final training loss was 11.29.
  - The best checkpoint still reached 48.1% pass@1 (+5.7) and 64.0% pass@5 (+10.5).
- **Thinking models gain less** (+2 to +3). Plausibly their long reasoning already provides fork-level exploration, though this is my reading and not the paper's.
- **Toy model.** A finite-state machine with forks and locks shows the mechanism:

  | | Teacher | Student |
  |---|---|---|
  | Best success rate | 8.32% (at T = 0.64) | 13.77% (at T = 2.09) |
  | Probability mass on the correct token at a lock | — | 94.8% |
  | Probability distribution across options at a fork | [48, 18, 17, 17]% | [32, 23, 23, 23]%, a near-uniform plateau |

### Out-of-domain (Table 5)

| Model | AIME'24 | AIME'25 | HE Py | HE Shell | Crux In | Crux Out | MMLU |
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

- The 30B models stay within about ±2 points everywhere.
- Smaller models trade off unevenly:
  - Qwen3-4B-Instruct loses 15.8 points on HumanEval Shell and 6.3 on AIME'24.
  - Llama-8B's AIME collapse is a format failure: it writes a code block instead of a numeric answer.

## Limitations and open questions

- **High-temperature runs are fragile.** The untruncated high-temperature variant depends on evaluation-time truncation. It falls below baseline at `T_eval = 1.3`.
- **Narrow fine-tuning leaks into other domains** for small models (see the out-of-domain table). The training set is code only.
- **Much of the analysis uses one model.** The mechanism analysis (token-rank mass, post-truncation entropy) is on Qwen3-30B-Instruct, plus the toy.
- **The evaluation set is small.** LiveCodeBench v6 has only about 131 problems, so a few points of pass@1 is a handful of problems. The paper averages over 10 repetitions per configuration.
- **There are three hyperparameters per stage.** Training and evaluation each have a temperature, a top-k and a top-p. They interact, and the best setting differs per model.
- **My open question: what about the base model's own test-filtered samples?** Comparing SSD with rejection-sampling fine-tuning would show how much a verifier adds on top of the reshaping effect.

## Related

- Hinton et al. 2015 (distillation) and Furlanello et al. 2018 (Born-Again Networks): self-distillation with soft targets.
- STaR (Zelikman 2022), ReST-EM (Singh 2024) and CodeRL: self-training that **filters** samples by correctness. SSD's point is that you don't need the filter.
- TTRL, entropy minimization and unsupervised RLVR: these use intrinsic rewards and tend to collapse diversity. SSD keeps pass@k.
- Nucleus sampling (Holtzman 2020) and truncation as desmoothing (Hewitt 2022): the decode-time versions of the truncation that SSD moves into the weights.
- Forking tokens (Bigelow 2025) and high-entropy minority tokens (Wang 2025): the "fork" side of the lock/fork picture.
