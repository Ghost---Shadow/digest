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

![Attention goes back to the token that followed the current token last time, and that token is copied](induction_head_behavior.png)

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

![A previous-token head writes into the key, so the induction head can match on what came before a position](key_shifting_circuit.png)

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

   ![One token loss per example forms a vector per snapshot, and PCA puts all snapshots in one plane](per_token_loss_pca_method.png)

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

1. **Co-occurrence** (Argument 1): when during training do the in-context learning score, each head's prefix matching score, the loss curve and the PCA path change? Also checked against the learning rate and weight decay schedule, and on a books-only dataset.
   - **Why all of them change in one window:** induction heads form there, and a head that copies what followed an earlier match gets more useful as context grows. (authors' explanation)
   - **Why one-layer models show no jump:** matching on the previous token needs one head feeding another, so at least two layers. (authors' explanation)
   - **Why this is not proof:** the model may simply learn to compose layers then, which would cause both. (authors' explanation)

   ![In-context learning improves abruptly in models with more than one layer](in_context_learning_jump.png)

   ![Induction heads form in the same window, and never in the one-layer model](heads_form_in_phase_change.png)

2. **What the model got better and worse at:** per-token loss on the opening of Harry Potter, before and after the window.
   - **Why repeats get easier and broken repeats harder:** the model now predicts that a sequence will continue as it did last time. (authors' explanation)

   ![Repeated phrases become more predictable, and familiar words followed by something new less so](repeated_text_per_token_change.png)

3. **Smeared keys vs vanilla** (Argument 2): if induction is made easier to express, does in-context learning move too?
   - **Why it does:** the key already holds the previous token, so no second head has to be learned first. (authors' explanation, tested by an architecture change)

   ![Smeared keys give the one-layer model a phase change and make the two-layer one happen earlier](smeared_keys_shift_phase_change.png)

4. **Ablations** (Argument 3): in small models, how does removing each head change the in-context learning score and the before/after change in per-token loss?
   - **Why the loss of in-context learning points at induction heads:** the heads it depends on are the ones that score as induction heads. (ablation)
   - **Why the case is stronger without MLPs:** in-context learning is then nearly a sum over heads, while MLPs can interact with them. (authors' explanation)
   - **Why removing some other heads seems to help:** some tokens can be predicted either way, so damaging ordinary prediction leaves more for the context to explain. (authors' explanation)

   ![Heads that contribute to in-context learning are induction heads, and they appear during the window](ablation_in_context_learning.png)

5. **Generality** (Argument 4): do heads in the 40-layer model that copy random tokens also do translation (English, French, German) and template matching? Measured with attention patterns, logit attribution, copying and prefix matching scores.
   - **Why one head could do both:** it may match and copy on more abstract features built by earlier layers. Not reverse engineered. (authors' explanation)

   ![A copying head also attends to the matching word across three languages](translation_head_attention.png)

6. **Mechanism** (Argument 5): do the weights of small attention-only models explain the behaviour? The head scores are also checked against measures computed from the weights.
   - **Why the circuit works:** the output-value part copies the attended token, and the query-key part uses what an earlier head wrote to find the right position. (authors' explanation)

7. **Continuity** (Argument 6): do the same measurements look alike from small to large models, and at what depth do induction heads form?
   - **Why this only supports an analogy:** larger models can afford other kinds of composing heads that may form in the same window. (authors' explanation)

8. **Score sensitivity** (section "Unexplained Curiosities"): does model size change the in-context learning score if other token positions are used, and where in the context do large models gain over small ones?
   - **Why the score barely depends on size:** large models take most of their advantage from the first few tokens. Why the later gain is so similar is left open. (authors' explanation, partial)

   ![Large models pull ahead very early in the context, after which the gap stays roughly fixed](large_model_advantage_early.png)

## Proofs

None in the paper.
