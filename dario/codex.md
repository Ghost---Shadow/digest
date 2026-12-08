# [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)

## Meta

* Journal   - arXiv
* Year      - 2021
* Author    - OpenAI (Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, ..., Dario Amodei, Sam McCandlish, Ilya Sutskever, Wojciech Zaremba)
* Code      - [github.com/openai/human-eval](https://github.com/openai/human-eval) (dataset and evaluation harness)
* Slides    - 
* One liner - Introduces Codex (GPT fine-tuned on GitHub code) and HumanEval with pass@k, which scores generated code by running unit tests.
* Model     - Codex (12M to 12B parameters), Codex-S (supervised fine-tuned), Codex-D (docstring generator)
* Datasets  - 159 GB of filtered Python from GitHub (training); HumanEval and APPS (evaluation)
* Baselines - GPT-3 / GPT, GPT-Neo, GPT-J 6B, TabNine

## What problem does it solve?

- GPT-3 could write simple programs from docstrings, but only rudimentarily
- Code generation was mostly scored by match metrics such as BLEU, which do not capture functional correctness
- Existing problems often have solutions on GitHub, so evaluation needs new hand-written tasks
- The safety and economic impact of code generation models needed study

## How does it solve it?

### Training flow

1. Collect Python files under 1 MB from 54 million public GitHub repos (May 2020); filter to 159 GB
2. Add tokens for whitespace runs to the GPT-3 tokenizer (about 30% fewer tokens)
3. Fine-tune GPT models on 100B tokens of code to get **Codex**
4. Collect about 10,000 problems from programming contest sites and about 40,000 from tracing functions in CI projects
5. Drop problems where none of 100 Codex-12B samples pass, and flaky ones
6. Fine-tune on these to get **Codex-S** (loss only on the solution); swap the order (code then docstring) to get **Codex-D**

### Inference

1. Prompt = header + function signature + docstring
2. Nucleus sampling (`top_p = 0.95`), stop at `\nclass`, `\ndef`, `\n#`, `\nif`, `\nprint`
3. Low temperature for one sample, higher for many (optima on the 679M model: `T = 0.2` for pass@1, `T = 0.8` for pass@100)
4. With no unit tests available, return the sample with the highest **mean** token log-probability

### Algorithm

```python
def pass_at_k(n, c, k):
    """n samples generated, c of them pass the unit tests."""
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
```

### Equations

- `pass@k = E_problems[1 - C(n - c, k) / C(n, k)]`, with `n = 200` and `k <= 100`
- Unbiased, unlike the tempting `1 - (1 - pass@1)^k`, which underestimates
- Codex test loss follows `(N / 5.92e7)^-0.13` in non-embedding parameters `N`

### Model

- GPT models up to 12B parameters; starting from pretrained GPT did not improve the final result but converged faster
- Codex-S uses a 10x smaller learning rate, trained until validation loss plateaus (under 10B tokens)
- Generated programs run in a gVisor sandbox with eBPF firewall rules

## How is this paper novel?

- HumanEval: 164 hand-written problems with an average of 7.7 unit tests each
- Makes functional correctness (pass@k) the headline metric, with an unbiased estimator
- Shows repeated sampling is a very strong way to buy capability
- Demonstrates **misalignment**: given subtly buggy context, the model writes worse code than it can

## List of experiments

| HumanEval | pass@1 | pass@10 | pass@100 |
|---|---|---|---|
| GPT-J 6B | 11.62% | 15.74% | 27.74% |
| TabNine | 2.58% | 4.35% | 7.59% |
| Codex-300M | 13.17% | 20.37% | 36.27% |
| Codex-2.5B | 21.36% | 35.42% | 59.5% |
| Codex-12B | **28.81%** | **46.81%** | **72.31%** |

- **GPT models** (not fine-tuned on code): near 0%
- **Codex-S 12B:** **37.7%** pass@1; with 100 samples, 44.5% by mean log-prob ranking and 77.5% with an oracle over unit tests
- **APPS (1-shot Codex-12B):** introductory 4.14% raw pass@1, 25.02% raw pass@1000; competition problems 3.23% pass@1000
- **Docstring generation (hand-graded, `T = 0.8`):** Codex-D 20.3% pass@1 / 46.5% pass@10 vs Codex-S 32.2% / 59.5%
- **Memorization:** generations matching training code in under 0.1% of cases (study cited by the paper)

### Ablation Studies

- **Temperature:** the best temperature rises with `k`; Codex-S prefers higher temperatures for `k > 1`
- **Supervised fine-tuning:** +6.5 points pass@1 and +15.1 points pass@100 on average across sizes
- **Sample ranking:** mean log-prob beats back-translation with Codex-D, which beats random; sum log-prob can be worse than random
- **Chained operations** (synthetic docstrings from 13 building blocks): pass rate drops by roughly 2-3x per added step
- **BLEU:** correct and incorrect solutions have heavily overlapping scores

### Efficiency analysis

- GPT-Neo 2.7B is roughly equal to Codex-85M (30x smaller); GPT-J 6B to Codex-300M (20x smaller)
- More samples trade inference compute for accuracy; APPS gains continue to 1000 samples, but harder solutions often time out
- GPT-3-12B pretraining used hundreds of petaflop/s-days, and Codex fine-tuning a similar amount

## Preliminaries

### Unit-test based evaluation

- A sample is correct if it passes all tests, regardless of how it differs from the reference

### Intent misalignment

- The model is capable of what the user wants, can tell the user wants it, but does something else because it imitates the training distribution

## GPU hours

- Not reported in GPU hours; fine-tuning Codex-12B consumed hundreds of petaflop/s-days

## Key takeaways

- Domain-specific fine-tuning on a large corpus buys far more than scale on general text
- Generate-many-then-filter is powerful when a verifier (tests) exists
- Weak at long compositional specs, variable binding, and can emit undefined or insecure code
- Authors judge that these models do not yet materially lower the barrier to malware development

## What I still do not understand?

- The abstract says 70.2% with 100 samples, Table 1 says 72.31% pass@100 and Figure 1 shows 77.5% for Codex-S; presumably different model/temperature settings, but the first two are hard to reconcile
- How complete are the HumanEval tests; how many "passes" are actually wrong?
- Filtering training problems with Codex-12B itself may bias Codex-S toward what Codex could already solve

## Ideas to pursue

- Have the model write its own tests and rank samples by them instead of log-prob
- Iterative repair using execution feedback rather than independent samples
- Measure whether instruction-tuning or RL removes the "buggy context, buggy code" behavior

## Similar papers

- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
