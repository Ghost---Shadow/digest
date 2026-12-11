# In-context Learning and Induction Heads

## Meta

* **Name**: [IN-CONTEXT LEARNING AND INDUCTION HEADS](https://arxiv.org/abs/2209.11895)
* **Journal**: Transformer Circuits Thread / arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
* **Code**: Not released
* **One-liner**: Induction heads, which find an earlier copy of the current token and predict what followed it, form in a short burst early in training, exactly when most in-context learning appears. Six lines of evidence argue they cause much of it, with causal proof only for small models.
* **Model**: 34 decoder-only transformers: 1 to 6 layer attention-only and with-MLP models, full-scale models from 13M to 13B parameters, and "smeared key" variants
* **Datasets**: Filtered Common Crawl, internet books and smaller sources (about 10% Python). One extra set of small models uses books only
* **Baselines**: One-layer models (cannot form induction heads), vanilla controls for the smeared-key models

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2209.11895) (Olsson et al., 2022, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Formulas

### In-Context Learning Score

$$
\text{score} = \frac{1}{N} \sum_{n=1}^{N} \big( \ell_n(500) - \ell_n(50) \big)
$$

where:

- $\ell_n(t)$: Loss at token position $t$ of example $n$. Examples are 512 tokens long.
- More negative means more in-context learning: late tokens are much easier than early ones.

### Induction Head

A head is an induction head if, on repeated random tokens, it does **prefix matching** (attends to the token that followed the current one last time) and **copying** (raises that token's logit).

$$
\text{prefix matching} = \frac{1}{\lvert P \rvert} \sum_{(t,s) \in P} A_{t,s}
$$

- $A_{t,s}$: Attention weight from position $t$ to position $s$.
- $P$: Pairs where $s$ holds a token that followed an earlier copy of the token at $t$.
- The copying score measures how much of the head's logit increase goes to the attended token, scaled to $[-1, 1]$.

### Smeared Key

$$
k_j^h = \sigma(\alpha^h) \thinspace  k_j^h + \big(1 - \sigma(\alpha^h)\big) \thinspace  k_{j-1}^h
$$

- $k_j^h$: Key of head $h$ at position $j$ (the left side is the key actually used).
- $\alpha^h$: Trainable number per head. It lets a key carry the previous token without any earlier head.

### Induction Circuit Term

$$
\text{Id} \otimes h_{\text{prev}} \otimes W
$$

- The piece of the query-key circuit built from the current token directly ($\text{Id}$) and a key written by an earlier previous-token head ($h_{\text{prev}}$).
- $W$ has positive eigenvalues, which means "match the same token". So the head compares the current token with the token **before** each earlier position.

## Training Flow

### Training Flow Steps

1. Choose model families that differ in depth, size, MLP layers and key smearing.
2. Train each as an ordinary language model. Models on the same dataset see the same examples in the same order.
3. Save snapshots over training (200 for small models, about 15 for full-scale ones), because the claim is about **when** things appear.

### Training Flow Code

```python
def train_model_family(architectures, token_stream):
    snapshots = {}
    for architecture in architectures:
        model = initialize(architecture)
        # Same tokens in the same order for every model, so differences come from the architecture
        for step, batch in enumerate(token_stream.replay()):
            update(model, next_token_loss(model, batch))
            # Heads and abilities are tracked over time, so keep intermediate models
            if step in snapshot_steps(architecture):
                snapshots[architecture, step] = copy(model)
    return snapshots


def smeared_keys(head, keys):
    # Blend each key with the one before it, so the head can match on the previous token
    # without first needing a second head to learn to copy it there
    keep_current = sigmoid(head.smear_parameter)
    smeared = copy(keys)
    smeared[1:] = keep_current * keys[1:] + (1 - keep_current) * keys[:-1]
    return smeared  # the first key has nothing before it
```

## Inference Flow

There is no deployment step. Every snapshot is analyzed.

### Inference Flow Steps

1. Run each snapshot on the same 10,000 examples and record the loss of every token.
2. Compute the in-context learning score. Take one fixed token per example and project these loss vectors with PCA.

3. Score every head on repeated random tokens (prefix matching and copying).
4. In small models, remove one head at a time and measure again.
5. Line all of these up against training time.

### Inference Flow Code

```python
def analyze_snapshot(model, fixed_examples, random_tokens):
    # Same examples for every snapshot, so losses are comparable token by token
    losses, saved_attention = run(model, fixed_examples)

    # Late tokens minus early tokens: how much the extra context helps
    def in_context_score(token_losses):
        return mean(token_losses[:, 500]) - mean(token_losses[:, 50])
    pca_row = [losses[example, position] for example, position in fixed_random_positions]

    # Random repeats cannot be predicted from training statistics, only from the context itself
    repeated = prepend_start_token(tile(random_tokens, times=4))
    for head in model.heads:
        head.prefix_matching = mean_attention_to_what_followed(model, head, repeated)
        head.copying = logit_boost_for_attended_token(model, head, random_tokens)

    if model.is_small:  # too expensive for the full-scale models
        for head in model.heads:
            # Keep attention patterns frozen: remove only what this head writes,
            # not its side effects on where later heads look
            ablated_losses, _ = run(model, fixed_examples, zero_output_of=head, attention=saved_attention)
            head.contribution = in_context_score(ablated_losses) - in_context_score(losses)

    return in_context_score(losses), pca_row, model.heads
```

## Experiments

### List of Experiments

1. Co-occurrence of induction heads and in-context learning (Argument 1)
2. Per-token changes on Harry Potter
3. Smeared keys vs vanilla architecture (Argument 2)
4. Attention head ablations (Argument 3)
5. Generality to translation and template matching (Argument 4)
6. Mechanism read from the weights (Argument 5)
7. Continuity from small to large models (Argument 6)
8. Sensitivity of the in-context learning score (Unexplained Curiosities)

## Proofs

None in the paper.
