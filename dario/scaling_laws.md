# [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)

## Meta

* Journal   - arXiv
* Year      - 2020
* Author    - OpenAI, Johns Hopkins University (Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, Dario Amodei)
* Code      - Not mentioned
* Slides    - 
* One liner - Language model cross-entropy loss follows smooth power laws in model size, data and compute, and these tell you how to split a compute budget.
* Model     - Decoder-only Transformers from 768 to 1.5B non-embedding parameters; LSTMs and Universal Transformers for comparison
* Datasets  - WebText2 (training and test); Books Corpus, Common Crawl, Wikipedia, Internet Books (transfer tests)
* Baselines - LSTMs, recurrent (Universal) Transformers

## What problem does it solve?

- Unclear how loss depends on architecture, model size, compute and data
- Without a predictive model, choosing the size, batch, steps and dataset for a large training run is guesswork
- Researchers typically train smaller models close to convergence, which may waste compute

## How does it solve it?

### Experimental flow

1. Train many models with Adam (Adafactor above 1B), 1024-token context, usually `2^19` tokens per batch and `2.5e5` steps
2. Vary one axis at a time: size, dataset size (22M to 23B tokens), shape, context length, batch size
3. Fit power laws for loss against `N` (non-embedding parameters), `D` (tokens) and `C ~= 6NBS` (compute)
4. Correct for batch size using the critical batch size `B_crit(L)` to get `C_min` and `S_min`
5. Combine the fits into `L(N, D)` and `L(N, S)`, then solve for the compute-optimal allocation

### Algorithm

```python
def plan(C_min):  # C_min in PF-days, non-embedding
    N = 1.3e9 * C_min ** 0.73   # parameters: take most of the budget
    B = 2.0e6 * C_min ** 0.24   # batch size in tokens
    S = 5.4e3 * C_min ** 0.03   # serial steps: nearly flat (lower bound)
    D = 2.0e10 * C_min ** 0.27  # tokens, single epoch
    return N, B, S, D
```

### Equations

- Size limited: `L(N) = (N_c / N)^0.076`, `N_c ~= 8.8e13`
- Data limited: `L(D) = (D_c / D)^0.095`, `D_c ~= 5.4e13`
- Compute limited: `L(C_min) = (C_c / C_min)^0.050`, `C_c ~= 3.1e8` PF-days
- Joint size and data: `L(N, D) = [(N_c / N)^(a_N / a_D) + D_c / D]^a_D`
- Size and training time: `L(N, S) = (N_c / N)^a_N + (S_c / S_min)^a_S`, with `a_S ~= 0.76`, `S_c ~= 2.1e3`
- Critical batch size: `B_crit(L) = B* / L^(1/a_B)`, `B* ~= 2e8`, `a_B ~= 0.21`
- `L` is cross-entropy in nats; the `a_X` are the fitted exponents; the constants depend on tokenization

### Model

- Transformer parameter count: `N ~= 12 * n_layer * d_model^2` with the standard `d_attn = d_ff / 4 = d_model`
- Embedding parameters are excluded, which makes the trends much cleaner

## How is this paper novel?

- Clean power laws over many orders of magnitude (8 in `C_min`, 6 in `N`, 2 in `D`)
- Goes beyond single-axis trends: joint formulas for overfitting, early stopping and compute allocation
- Shows model shape barely matters compared with scale
- Counter-intuitive recommendation: train very large models and stop well short of convergence

## List of experiments

- **Shape:** loss varies only a few percent across depth/width, heads and feed-forward ratio; `(6, 4288)` is within 3% of `(48, 1600)`
- **Size:** doubling `N` multiplies loss by about `0.95`
- **Overfitting:** penalty depends on `N^0.74 / D`; 8x more parameters needs only about 5x more data
- **Compute-optimal size:** `N` grows about **5x per 10x compute**, data processed only about 2x
- **Transfer:** loss on other text distributions improves in parallel with WebText2 loss
- **LSTM vs Transformer:** similar on early tokens in the context, LSTMs fall behind on later ones
- **Batch size:** `B_crit` roughly doubles for every 13% decrease in loss; about 1-2M tokens at convergence for the largest models

### Ablation Studies

- **Embedding parameters:** including them makes performance look depth-dependent; excluding them collapses the curves
- **Learning rate schedule:** results at convergence largely independent of it
- **Recurrent Transformers:** slightly better per parameter, slightly worse per FLOP
- **Tiny datasets:** `L(N, D)` fits poorly at about `2e7` tokens (an epoch is only 40 updates)

### Efficiency analysis

- Compute-efficient training stops about 10% above the converged loss
- Versus training to 2% of convergence: **7.7x fewer updates, 2.7x more parameters, 65% less compute** for the same loss
- Models 0.6x to 2.2x the optimal size cost only 20% more compute
- A 2.2x larger model needs 45% fewer steps for 20% more compute

## Preliminaries

### Power law

- `y = a * x^k`, a straight line on a log-log plot; with a small exponent, returns diminish but never abruptly stop

### Critical batch size (McCandlish et al.)

- Below `B_crit`, a bigger batch is almost free in compute efficiency; above it, returns diminish
- Training at `B_crit` costs about `2 * S_min` steps and `2 * E_min` examples

## GPU hours

- Not mentioned; compute is reported in PF-days (`8.64e19` floating point operations)

## Key takeaways

- Scale (`N`, `D`, `C`) dominates; architecture details are secondary
- Big models are more sample efficient, so spend extra compute mostly on parameters
- Loss is predictable, but it does not say which capabilities appear at a given loss
- The fits are empirical: the authors state they have no solid theory for them

## What I still do not understand?

- The extrapolations eventually contradict each other (data-limited vs compute-limited) at roughly `1e4` PF-days, `1e12` parameters; what actually happens there?
- How sensitive is the compute-optimal exponent (`0.73`) to tuning learning rates for short runs? (they did not try higher ones)
- Later work ([Chinchilla](https://arxiv.org/abs/2203.15556)) says model size and tokens should grow in equal proportion; which assumption here drives the difference?

## Ideas to pursue

- Refit the laws with per-budget learning rate schedules and compare the optimal `N` vs `D` split
- Fit the same functional forms on code or images to see which constants are universal
- Predict final loss of a big run from the early part of its learning curve and measure the error

## Similar papers

- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
