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

### Flow diagram

```mermaid
flowchart TD
    A["Claim: induction heads drive most in-context learning"] --> B["Define the head by behaviour on repeated random tokens"]
    B --> C["Train many models and save snapshots over training"]
    C --> D["Argument 1: do heads and learning appear together?"]
    C --> E["Argument 2: does moving one move the other?"]
    C --> F["Argument 3: does knocking out heads remove learning?"]
    B --> G["Argument 4: do the same heads do abstract tasks?"]
    B --> H["Argument 5: do the weights explain the behaviour?"]
    D --> I["Argument 6: do large models look like small ones?"]
    F --> J["Verdict: causal for small models, correlational for large"]
    E --> J
    G --> J
    H --> J
    I --> J
```

### Algorithm (what an induction head does)

```python
# Behaviour: [A][B] ... [A] -> predict [B]
def induction_head_logits(tokens, token_before, similarity, copy_logits):
    current_token = tokens[-1]
    candidate_positions = range(1, len(tokens) - 1)

    # A position's key must say what came BEFORE it (written there by a previous-token head),
    # because matching a position's own token could never point at "what came next"
    match_scores = [similarity(current_token, token_before(tokens, position))
                    for position in candidate_positions]
    # "similarity", not equality: fuzzy matching is what could allow translation-like behaviour
    attention = softmax(match_scores)

    # Raise the logit of the attended token itself: the head copies, it does not memorise pairs,
    # so it works even on random sequences never seen in training
    return sum(weight * copy_logits(tokens[position])
               for weight, position in zip(attention, candidate_positions))
```

### Equations

- Smeared key: `k_j = sigma(a) * k_j + (1 - sigma(a)) * k_{j-1}`, with `a` trainable per head
- Minimal induction QK term: `Id ⊗ h_prev ⊗ W`, where `W` has positive eigenvalues

### Model

- Small models: `d_model = 768`, 12 heads per layer, context 8192, vocabulary `2^16`, ~10B training tokens, 200 snapshots
- Full-scale: 4, 6, 10, 16, 24, 40 layers (13M, 42M, 200M, 810M, 2.7B, 13B), `d_model = 128 * n_layer`

![Keys and queries of an induction head on Harry Potter text](figures/induction_heads_fig1.png)

- The key at a position carries the text before it; the query carries the current text; where they match, the token at that position is copied
- Figure 1 (my numbering, the paper does not number figures; cropped) from Olsson et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [arXiv 2209.11895](https://arxiv.org/abs/2209.11895)

## How is this paper novel?

- Ties a macroscopic training-curve event to a specific circuit
- The authors believe it is the first mechanistic account of a phase change in machine learning
- Extends induction heads from literal copying to "fuzzy" matching `[A*][B*] … [A] → [B]`

## List of experiments

- **Timing:** when, over training, do the in-context learning score, each head's prefix-matching score, the loss curve and the PCA trajectory change?
  - Compared across 1 vs more layers, with and without MLPs, two datasets, and full-scale models
- **What changed:** per-token loss on the first Harry Potter paragraph, before vs after the transition
- **Generality:** literal copying, translation (English, French, German) and template pattern matching in the 40-layer model; copying score, prefix-matching score, attention and logit attribution
- **Mechanism:** QK and OV circuit analysis of small attention-only models

### Why the results come out this way

```mermaid
flowchart LR
    A["Two or more attention layers"] --> B["Previous-token head feeds a later key"]
    C["Smeared key mixes in previous token"] --> D["Induction head can form"]
    B --> D
    D --> E["Match earlier context, copy what followed"]
    E --> F["Repeats predicted better"]
    E --> G["Broken repeats predicted worse"]
    F --> H["In-context learning jumps"]
    H --> I["Bump in loss, turn in PCA path"]
    J["Knock out induction heads"] --> K["Most in-context learning disappears"]
```

- **In-context learning improves abruptly early in training**: induction heads form in the same window, and a head that finds an earlier match and copies what followed gets more useful as context grows. (authors' explanation; ablations support it for small models)
- **One-layer models show no jump**: a key must depend on the token before it, which needs one head feeding another. (authors' explanation)
- **Smeared keys give one-layer models the jump and make deeper ones jump earlier**: the key already contains the previous token, so no second head has to be learned first. (authors' explanation, tested by an architecture change)
- **Removing induction heads removes most in-context learning in small attention-only models**: there the effect is essentially a sum over heads, and the contributing heads are the induction heads. With MLPs this is less certain. (ablation)
- **The loss bump and PCA turn are about repetition**: repeated phrases become much easier, while a familiar word followed by something new becomes harder. (authors' explanation, from per-token losses)
- **The same heads translate and match templates**: hypothesis that they match and copy on more abstract features built by earlier layers; not reverse engineered. (authors' explanation)
- **The score then stops improving and is alike across model sizes**: the authors call this unexplained; part of it is that large models gain their advantage in the first few tokens. (authors' explanation, partial)
- **The case is weaker for large models**: no ablations, few snapshots, and other composition circuits may form in the same window. (authors' explanation)

![In-context learning score for vanilla and smeared-key models](figures/induction_heads_fig2.png)

- Making induction easy (smeared keys) moves the jump into one-layer models and earlier in two-layer ones
- Figure 2 (my numbering; cropped) from Olsson et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [arXiv 2209.11895](https://arxiv.org/abs/2209.11895)

![Effect of ablating each head on in-context learning](figures/induction_heads_fig3.png)

- The heads whose removal hurts in-context learning are the induction heads, and they start to matter during the transition
- Figure 3 (my numbering; cropped) from Olsson et al., [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), [arXiv 2209.11895](https://arxiv.org/abs/2209.11895)

### Ablation Studies

- **Head knockout (small models only):** more than 50,000 ablations; how much does each head contribute to the in-context learning score, and to the before/after change in per-token loss?
- **Smeared keys vs vanilla controls:** does making induction easier to express shift the transition?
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

- Most of the final in-context learning score forms in one short window early in training
- Strong claim for small attention-only models; only correlational for large ones
- Alternative explanation to keep in mind: the window may be when composition in general is learned
- GPT-2 can build induction heads differently ("pointer arithmetic" on positional embeddings with Q-composition)
- No evidence of mesa-optimizers was observed

## What I still do not understand?

- Why is the in-context learning score nearly constant across model sizes?
- The text gives the window as 2.5-5B tokens in one place and 1-3B in the model details; which applies to which models?
- The pattern-matching head is called layer 26 in the text but layer 8 in the paper's table of example heads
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
