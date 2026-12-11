# Scaling Laws and Interpretability of Learning from Repeated Data

## Meta

* **Name**: [SCALING LAWS AND INTERPRETABILITY OF LEARNING FROM REPEATED DATA](https://arxiv.org/abs/2205.10487)
* **Journal**: arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
* **Code**: None linked in the paper
* **One-liner**: Repeating a small slice of the training data a middling number of times hurts a language model far more than the slice's share, and it hits copying and induction heads hardest.
* **Model**: Decoder-only Transformers from about 1.5M to 800M parameters with an 8192-token context, plus 1 and 2 layer attention-only models for inspection
* **Datasets**: Filtered Common Crawl, internet books and smaller sources (much from The Pile), and Python code
* **Baselines**: Control models trained on unique data, and models trained from scratch (for finetuning)

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2205.10487) (Hernandez et al., 2022), licensed [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/).

## Formulas

### Repeated Training Mix

The paper describes this mix in words. As a formula, the size of the sample that gets repeated is:

$$
\lvert D_{\text{repeated}} \rvert = \frac{f \thinspace  T}{E}
$$

where:

- $T$: Total training tokens (100B for every language model).
- $f$: Fraction of training tokens that come from repeats.
- $E$: Repeated epochs, the number of passes over the sample.
- At a fixed $f$, more epochs means a smaller sample.

### Model Size Multiplier

A power law is fitted to the control models, then inverted to read any test loss as a model size. The paper says this in words, so the notation here is mine:

$$
L_{\text{control}}(N) = a N^{b}, \qquad m = \frac{L_{\text{control}}^{-1}\left(L_{\text{test}}\right)}{N}
$$

where:

- $N$: Parameter count of the model being judged.
- $L_{\text{test}}$: Its cross-entropy on held-out data that contains no repeats.
- $a, b$: Fitted constants.
- $m$: Size of the clean-data model with the same loss, relative to $N$. Below 1 means damage.

### Poor Performance Region

Both edges of the region with at least half of the peak damage fit a power law:

$$
E = k N^{\alpha}
$$

| Edge (text data) | $k$ | $\alpha$ |
| --- | --- | --- |
| Left (fewer repeats) | 4.2e6 | -0.56 |
| Right (more repeats) | 5.1e7 | -0.50 |

### Why Memorizing Can Pay Off in Loss

The authors' rough arithmetic for an 800M model with 10% repeated tokens, in nats per token:

$$
0.9 \times 2.2 + 0.1 \times 0 = 1.98 < 2.0
$$

- 2.0: Typical loss of an 800M model. 2.2: Typical loss of a 400M model.
- Memorizing the repeats (loss 0 on them) lowers the average even if everything else gets as bad as in a model half the size.

## Training Flow

### Training Flow Steps

1. Hold out a test set that contains no repeated data.
2. Draw most training tokens from the corpus once, and the rest as repeats of a tiny sample.
3. Train Transformers for the same number of tokens, varying model size, repeated fraction and repeated epochs.
4. Train control models on unique data only and fit their scaling law.
5. For finetuning, continue from a repeated-data model or a control model on unique Python.

### Training Flow Code

```python
total_tokens = 100e9  # held fixed, so differences come from the data mix alone

def build_training_data(corpus, repeated_fraction, repeated_epochs):
    # The repeated share of tokens is fixed, so more epochs forces a smaller sample
    repeated_sample = corpus.take(total_tokens * repeated_fraction / repeated_epochs)

    # Everything else is seen exactly once
    unique_data = corpus.take_unused(total_tokens * (1 - repeated_fraction))

    return shuffle(unique_data + repeated_sample * repeated_epochs)

control_models = [train(transformer(size), corpus.take(total_tokens))
                  for size in model_sizes]

# Sweep all three knobs, because the damaging number of epochs depends on model size
repeated_models = [train(transformer(size), build_training_data(corpus, fraction, epochs))
                   for size in model_sizes
                   for fraction in repeated_fractions
                   for epochs in epoch_counts]
```

## Inference Flow

There is no deployment step. The trained models are scored and probed.

### Inference Flow Steps

1. Measure loss on the clean test set and turn it into a model size multiplier.
2. Measure loss on a paragraph copied several times in one context.
3. Measure the prefix matching score: on repeated random tokens, how much a head attends to the token that followed the earlier match.
4. Compare per-token losses of attention-only models on proper names.

### Inference Flow Code

```python
control_scaling_law = fit_power_law([(model.parameter_count, test_loss(model, clean_test_set))
                                     for model in control_models])

def probe(model):
    # Ask which clean-data model size would reach this loss, so damage is comparable across sizes
    equivalent_size = control_scaling_law.invert(test_loss(model, clean_test_set))
    size_multiplier = equivalent_size / model.parameter_count

    # Copying works the same way for any content, so it tests generalization and not recall
    copying_loss = loss(model, first_harry_potter_paragraph * 11)

    # Random tokens cannot be memorized, so only a pattern-completing head scores well here
    tokens = repeated_random_tokens()
    prefix_matching_score = mean(
        attention_to_token_after_previous_occurrence(head, tokens)
        for head in model.attention_heads
    )

    return size_multiplier, copying_loss, prefix_matching_score
```

## Experiments

### List of Experiments

1. Repeated epochs across model sizes
2. Learning curves and double descent
3. Divergence from the scaling law
4. Copying and in-context learning
5. Induction head prefix matching
6. Proper names in attention-only models
7. Logit attribution in 2-layer models
8. Off-distribution loss on Python
9. Repetition when training on Python
10. Finetuning after repeated pretraining
11. Shorter copied paragraph (ablation)

## Proofs

None in the paper.
