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

### Flow diagram

```mermaid
flowchart TD
    A["Train many language models, varying one thing at a time"] --> B["Fit loss against parameters N"]
    A --> C["Fit loss against dataset size D"]
    A --> D["Measure critical batch size against loss"]
    B --> E["Joint law L(N, D): how overfitting behaves"]
    C --> E
    D --> F["Convert steps to minimum steps S_min"]
    B --> G["Joint law L(N, S_min): effect of training time"]
    F --> G
    G --> H["Choose N, batch and steps that minimise loss for a compute budget"]
    E --> I["Check how fast data must grow"]
    H --> I
```

- In the paper: [Figure 3](https://arxiv.org/abs/2001.08361) shows how a growing compute budget should be split between model size, batch size and serial steps

### Experimental flow

1. Train many models with Adam (Adafactor above 1B), 1024-token context, usually `2^19` tokens per batch and `2.5e5` steps
2. Vary one axis at a time: size, dataset size (22M to 23B tokens), shape, context length, batch size
3. Fit power laws for loss against `N` (non-embedding parameters), `D` (tokens) and `C ~= 6NBS` (compute)
4. Correct for batch size using the critical batch size `B_crit(L)` to get `C_min` and `S_min`
5. Combine the fits into `L(N, D)` and `L(N, S)`, then solve for the compute-optimal allocation

### Algorithm

```python
def compute_optimal_plan(compute_pf_days):  # budget counted without embedding parameters
    # parameters take most of any extra budget: this is the largest exponent
    parameters = 1.3e9 * compute_pf_days ** 0.73
    # batch grows because the critical batch size rises as loss falls
    batch_tokens = 2.0e6 * compute_pf_days ** 0.24
    # serial steps barely move, since wider batches absorb the extra data
    serial_steps = 5.4e3 * compute_pf_days ** 0.03
    # tokens needed to see each one once, a floor on dataset size
    dataset_tokens = 2.0e10 * compute_pf_days ** 0.27
    return parameters, batch_tokens, serial_steps, dataset_tokens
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

- Clean power laws that hold over many orders of magnitude in compute, parameters and data
- Goes beyond single-axis trends: joint formulas for overfitting, early stopping and compute allocation
- Shows model shape barely matters compared with scale
- Counter-intuitive recommendation: train very large models and stop well short of convergence, because extra parameters buy more than extra serial steps

## List of experiments

| Question | Setup | Measured |
|---|---|---|
| Does shape matter at fixed size? | vary layers, heads and feed-forward ratio | converged loss |
| How does loss depend on size? | 768 to 1.5B non-embedding parameters | converged loss |
| How does loss depend on data? | fixed model, subsets of WebText2, early stopping | test loss |
| How does loss depend on compute? | choose the best model for each budget | loss, optimal `N`, `B`, `S` |
| Does it transfer? | test WebText2-trained models on other text | loss per dataset |
| Is the Transformer special? | LSTMs and recurrent Transformers | loss per parameter, per FLOP, per context position |
| How large can batches be? | sweep batch size | critical batch size against loss |

### Why the results come out this way

```mermaid
flowchart LR
    A["Bigger model"] --> B["Reaches a given loss in fewer steps and tokens"]
    C["Loss falls as training scales up"] --> D["Critical batch size grows"]
    D --> E["Extra data goes into wider batches, not more steps"]
    B --> F["Spend extra compute mostly on model size"]
    E --> F
    G["Same parameter count, different shape"] --> H["Deep nets may act like ensembles of shallow ones"]
    H --> I["Loss barely changes with shape"]
    J["Transformer can use the whole context"] --> K["Beats LSTM on later tokens"]
```

- **Shape barely matters.** Depth independence would follow if deep Transformers behave like ensembles of shallower ones `(authors' explanation, tentative)`.
- **The trend is clean only without embedding parameters.** This suggests the embedding matrix is larger than it needs to be `(authors' explanation)`; with them included, depth appears to matter `(ablation)`.
- **Transformers beat LSTMs.** The two match on early tokens, but LSTMs stop improving along the context: the gap is use of long contexts `(authors' explanation)`.
- **Bigger models are more sample efficient.** The paper gives no mechanism. It notes that larger models also pick up patterns with less context.
- **Compute-optimal training puts most compute into size.** The critical batch size rises as loss falls, so serial steps hardly need to grow `(authors' explanation, derived from the fits)`.
- **Why the critical batch size rises.** Gradient noise scale is expected to diverge as loss approaches its minimum `(authors' explanation)`.
- **Overfitting depends on model size relative to data.** The `1/D` form is argued from dataset variance `(authors' explanation, called speculative)`.
- **Other text distributions improve in step with WebText2, whatever the depth or training time.** The paper gives no reason.
- **The joint fit fails on the tiniest dataset.** An epoch is so short that it may be a different regime, with overfitting very early `(authors' explanation, "perhaps")`.
- In the paper: [Figure 7](https://arxiv.org/abs/2001.08361) shows LSTMs against Transformers by context position, Figure 10 the critical batch size against loss, and Figure 15 where the fitted trends contradict each other

### Ablation Studies

- **Embedding parameters:** curves plotted with and without them
- **Learning rate schedule:** several schedules compared; results at convergence are largely independent of it
- **Parameter reuse:** recurrent Transformers against standard ones, per parameter and per FLOP
- **Context length:** very short against full context, compared position by position
- **Tiny datasets:** where the `L(N, D)` fit stops working

### Efficiency analysis

- Compares compute-efficient training with training close to convergence: updates, parameters and compute needed for the same loss. The efficient route uses a larger model, stops earlier and costs less compute
- Measures the penalty for a model that is off the optimal size: moderate misses are cheap
- Measures how much a larger model reduces serial steps: a useful trade when wall-clock time matters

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

- The data-limited and compute-limited trends eventually contradict each other, far beyond the sizes trained; what actually happens there?
- How sensitive is the compute-optimal exponent for model size to tuning learning rates for short runs?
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
