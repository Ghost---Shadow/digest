# [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)

## Meta

* Journal   - Transformer Circuits Thread / arXiv
* Year      - 2022
* Author    - Anthropic (Catherine Olsson, Nelson Elhage, Neel Nanda, ..., Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Chris Olah)
* Code      - Not mentioned
* Slides    - 
* One liner - Gives six lines of evidence that induction heads, which form in an abrupt early phase change, may drive most in-context learning in transformers.
* Model     - 34 decoder-only transformers: 1-6 layer attention-only and MLP models, full-scale models from 13M to 13B parameters, and "smeared key" variants
* Datasets  - Filtered Common Crawl, internet books and smaller distributions (~10% Python); some small models trained on books only
* Baselines - One-layer models (cannot form induction heads); vanilla controls for the smeared-key models

## What problem does it solve?

- In-context learning (loss falls at later token positions) is important but its mechanism is unknown
- The earlier circuits paper explained induction heads only in 2-layer attention-only models
- Large models with many layers and MLPs are too hard to reverse engineer directly, so indirect evidence is needed

## How does it solve it?

### Definitions

1. **Induction head:** on a repeated random sequence it does *prefix matching* (attends to the token that followed the current token before) and *copying* (raises that token's logit)
2. **In-context learning score:** `loss(token 500) - loss(token 50)`, averaged over examples (more negative = more in-context learning)
3. **Per-token loss PCA:** collect the loss of 10,000 fixed tokens for every model snapshot and project onto two principal components

### The six arguments

1. **Co-occurrence:** induction heads form in the same window where in-context learning jumps
2. **Co-perturbation:** change the architecture so they form earlier, and the jump moves with them
3. **Ablation:** knock the heads out in small models and in-context learning falls
4. **Generality:** the same heads do translation and abstract pattern matching
5. **Mechanism:** in small models we can explain how they work from the weights
6. **Continuity:** measurements look alike from small to large models

### Algorithm (what an induction head does)

```python
# [A][B] ... [A] -> predict [B]
def induction(tokens):
    current = tokens[-1]
    for j in reversed(range(1, len(tokens) - 1)):
        if similar(tokens[j - 1], current):   # K-composition with a previous-token head
            return boost_logit(tokens[j])     # OV circuit copies
```

### Equations

- Smeared key: `k_j = sigma(a) * k_j + (1 - sigma(a)) * k_{j-1}`, with `a` trainable per head
- Minimal induction QK term: `Id ⊗ h_prev ⊗ W`, where `W` has positive eigenvalues

### Model

- Small models: `d_model = 768`, 12 heads per layer, context 8192, vocabulary `2^16`, ~10B training tokens, 200 snapshots
- Full-scale: 4, 6, 10, 16, 24, 40 layers (13M, 42M, 200M, 810M, 2.7B, 13B), `d_model = 128 * n_layer`

## How is this paper novel?

- Ties a macroscopic training-curve event to a specific circuit
- The authors believe it is the first mechanistic account of a phase change in machine learning
- Extends induction heads from literal copying to "fuzzy" matching `[A*][B*] … [A] → [B]`

## List of experiments

- **Phase change:** in-context learning goes from under **0.15 nats** to about **0.4 nats**, then stays flat
- It appears as a bump in the loss curve and a sharp turn in the PCA trajectory; one-layer models show neither
- Across model sizes the score after the change is roughly the same, from 2 layers to 13B parameters

| Example head (40-layer model) | Layer | Copying score | Prefix matching score |
|---|---|---|---|
| Literal copying | 21 | 0.89 | 0.75 |
| Translation (English, French, German) | 7 | 0.20 | 0.85 |
| Pattern matching | 8 | 0.69 | 0.94 |

- The pattern-matching head puts about **65%** of its attention from colons on the correct positions

### Ablation Studies

- **Head knockout (small models only):** more than 50,000 ablations; almost all in-context learning in small attention-only models comes from induction heads
- **Smeared keys:** a one-layer model now gets the phase change, and the two-layer model gets it earlier
- No ablations for the full-scale models

### Efficiency analysis

- Not mentioned.

## Preliminaries

### Strength of evidence (authors' own rating)

| Claim | Small attention-only | Small with MLPs | Large |
|---|---|---|---|
| Contributes some | Strong, causal | Strong, causal | Medium, correlational and mechanistic |
| Contributes majority | Strong, causal | Medium, causal | Medium, correlational |

### K-composition

- A later head builds its keys from what an earlier head wrote, so a key can describe the *previous* token

## GPU hours

- Not mentioned.

## Key takeaways

- Over **75%** of the final in-context learning score forms in one short window (about 1-2% of training for large models)
- Strong claim for small attention-only models; only correlational for large ones
- Alternative explanation to keep in mind: the window may be when composition in general is learned
- GPT-2 can build induction heads differently ("pointer arithmetic" on positional embeddings with Q-composition)
- No evidence of mesa-optimizers was observed

## What I still do not understand?

- Why is the in-context learning score nearly constant across model sizes?
- The text gives the window as 2.5-5B tokens in one place and 1-3B in the model details; which applies to which models?
- The pattern-matching head is called layer 26 in the text but 8 / 40 in the table
- What are the prefix-matching heads with *negative* copying scores in models above 16 layers?

## Ideas to pursue

- Reproduce the phase change on a tiny transformer and ablate heads at each checkpoint
- Check whether a smeared-key layer improves sample efficiency of small models
- Track other composition heads in the same window to separate cause from shared timing

## Similar papers

- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Toy Models of Superposition](https://arxiv.org/abs/2209.10652)
