# [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)

## Meta

* Journal   - Transformer Circuits Thread
* Year      - 2021
* Author    - Anthropic (Nelson Elhage, Neel Nanda, Catherine Olsson, ..., Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Chris Olah)
* Code      - [PySvelte](https://github.com/anthropics/PySvelte) (visualization library); Garcon probing tool described in a [separate article](https://transformer-circuits.pub/2021/garcon/index.html)
* Slides    - 
* One liner - Rewrites attention-only transformers as a sum of end-to-end paths with separate QK and OV circuits, then reverse engineers 0, 1 and 2 layer models and finds induction heads.
* Model     - 0, 1 and 2 layer decoder-only attention-only transformers (typically 12 heads with `d_head = 64`; one example with 32 heads and `d_head = 128`)
* Datasets  - Training data as described in Kaplan et al.; probes on the first paragraph of Harry Potter and repeated random token sequences
* Baselines - None in the usual sense (analysis paper); compares 0, 1 and 2 layer models

## What problem does it solve?

- Large language models show behaviours (including harmful ones) that creators discover long after training
- Circuit-style reverse engineering had been done for vision models (Distill Circuits thread on InceptionV1), but not for transformers
- The usual "keys, queries, values, concatenate heads" description is efficient to compute but hard to interpret

## How does it solve it?

### Reframing the transformer

1. Drop MLP layers (also ignore biases and layer norm) to get "attention-only" toy models
2. Treat the **residual stream** as a linear communication channel with no privileged basis; every layer reads and writes subspaces of it
3. Treat each attention head as independent and additive
4. Split each head into a **QK circuit** (where to attend) and an **OV circuit** (what effect attending has)
5. **Path expansion:** multiply out the product of layers into a sum of end-to-end token-to-logit paths
6. Read behaviour directly from the weight matrices of each path

### Algorithm (marginal effect of n-th order virtual-head terms)

```python
patterns = run(model, record_attention=True)
saved = run(model, freeze=patterns, head_outputs=zeros)   # save real head outputs
losses = [saved.loss]
for n in range(1, max_order + 1):
    # feed each head the output saved in the previous run, limiting path depth
    saved = run(model, freeze=patterns, head_outputs=saved.outputs)
    losses.append(saved.loss)
marginal = [losses[n - 1] - losses[n] for n in range(1, len(losses))]
```

### Equations

- Head: `h(x) = (A ⊗ W_O W_V) x`, with `A = softmax(x^T W_Q^T W_K x)`
- Zero layers: `T = W_U W_E` (can only model bigram statistics)
- One layer: `T = Id ⊗ W_U W_E + sum_h A^h ⊗ (W_U W_OV^h W_E)`
- QK circuit `W_E^T W_QK^h W_E` and OV circuit `W_U W_OV^h W_E` are both `[n_vocab, n_vocab]`
- Two layers add virtual heads: `sum_{h1,h2} (A^h2 A^h1) ⊗ (W_U W_OV^h2 W_OV^h1 W_E)`
- K-composition score: `||W_QK^h2 W_OV^h1||_F / (||W_QK^h2||_F ||W_OV^h1||_F)` (Q and V variants are analogous)

### Model

- `d_model = n_heads * d_head`, context of 2048 tokens, dense attention
- Positional signal is added just before `W_Q` and `W_K` (similar to Press et al.), not to the residual stream

## How is this paper novel?

- End-to-end mechanistic account of attention heads from weights, not just descriptions of attention patterns
- Names three kinds of composition: **Q, K** (change where a head attends) and **V** (creates "virtual attention heads")
- Identifies **induction heads**: `[a][b] … [a] → [b]`
- The authors say most of the maths is not itself new; the contribution is using it for interpretability

## List of experiments

- **Zero layer:** the direct path approximates the bigram log-likelihood
- **One layer:** behaves as an ensemble of bigram and **skip-trigram** (`A… B C`) models
  - Examples: Python `def … ( → self`, LaTeX `left … \ → right`, `keep … in → mind`
  - **10 out of 12 heads** are significantly copying (positive OV eigenvalues)
  - Skip-trigram "bugs": a head that boosts `keep… in mind` and `keep… at bay` also boosts `keep… in bay`
- **Two layer:** significant K-composition between a previous-token head and some second-layer heads (induction heads)
  - Induction heads work on repeated sequences of completely random tokens
  - All induction heads have both a copying OV circuit and a "same matching" QK term (positive eigenvalues)

### Ablation Studies

Term importance in the two-layer model (marginal loss reduction):

| Term | Reduction | Number of terms |
|---|---|---|
| Direct path (order 0), vs uniform | **1.8 nats** | 1 |
| Individual heads (order 1), vs direct path | **5.2 nats** | 24 |
| Virtual heads (order 2), vs above | **0.3 nats** | 144 |

- Layer 2 heads matter much more: **4.0 nats** (vs direct + layer 1) against **0.05 nats** for layer 1 (vs direct + layer 2)

### Efficiency analysis

- Expanded OV/QK matrices are huge (vocabulary ~50,000, so ~2.5 billion entries) but only rank 64 or 128, which allows efficient low-rank computation

## Preliminaries

### Virtual weights

- Because the residual stream is linear, any two layers are implicitly connected by the product of one layer's output weights and the other's input weights

### Eigenvalues as a copying test

- A positive eigenvalue of the OV circuit means some set of tokens raises its own logits
- Strong evidence of copying, but the authors say it is not proof

## GPU hours

- Not mentioned.

## Key takeaways

- One layer = lookup tables of skip-trigrams; two layers = something closer to an algorithm
- Depth matters through composition: induction heads need at least two attention layers
- MLP layers are ~2/3 of a standard transformer's parameters and are not covered; the authors call this a major weakness
- A published correction: a library bug affected the composition diagram; there is more composition than first shown

## What I still do not understand?

- How to summarize billion-entry OV/QK matrices without hunting for large entries
- How much loss do the skip-trigram bugs actually cost?
- Do virtual attention heads matter much more in large models?

## Ideas to pursue

- Compute Q/K/V composition scores on a small open model and check whether the induction heads fall out of weights alone
- Matrix decomposition of OV circuits to find token clusters
- Variant of the term-importance algorithm that isolates Q or K composition (suggested in the paper)

## Similar papers

- [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)
- [Toy Models of Superposition](https://arxiv.org/abs/2209.10652)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
