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

![Most tokens come from the corpus once and a small fixed share from many passes over a tiny sample, with a separate test set](dataset_construction.png)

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

1. **Repeated epochs and model size**: test loss for each model size as the repeats increase, next to the train loss on the repeated sample.
   - **Why the damage peaks in the middle:** a few repeats are not memorized, and a tiny sample repeated very often is cheap to memorize. In between, the data can be memorized and takes much of the capacity. The authors call this a suspicion. (authors' explanation)
   - **Why the train loss is a warning sign:** the peak appears where the loss on the repeated sample approaches zero. This is a co-occurrence. (authors' explanation)

   ![Test loss bumps at middle repeat counts, where the train loss on the repeated sample collapses](double_descent_and_overfitting.png)

2. **Learning curves**: test loss over training for heavily repeated data. Does it rise partway through and fall again?
   - **Why:** epoch-wise double descent. The loss rises while the repeats are being memorized. (authors' explanation)

   ![Test loss of the largest model over training, with bumps at some repeat counts and long plateaus when less data is repeated](learning_curves_double_descent.png)

3. **Divergence from the scaling law**: model size multiplier across sizes, and the region of repeats and sizes where damage is large.
   - **Why bigger models are hit at fewer repeats:** the paper fits the boundary but gives no reason. Possibly more capacity memorizes with fewer exposures. (my reading)

   ![Each repeat count damages its own range of model sizes, and the damaging region shifts to fewer repeats as models grow](poor_performance_region.png)

4. **Copying and in-context learning**: loss on a paragraph copied several times, compared with the damage to test loss, and loss at each token position.
   - **Why copying suffers more than average loss:** memorization pushes the network away from content-independent algorithms such as copying. (authors' explanation)

   ![Effective model size lost on the copying task next to that lost on test loss](copying_vs_test_loss.png)

   ![At the damaging repeat count, extra copies of the paragraph stop helping and loss falls less along the context](copying_and_in_context_learning.png)

5. **Induction heads**: prefix matching score across repeated fractions and model sizes, compared with test loss.
   - **Why they degrade:** in the 2 layer model, the pressure to memorize seems to make a skip-trigram head replace the induction head. (authors' explanation)

   ![Effective model size lost on prefix matching next to that lost on test loss](prefix_matching_vs_test_loss.png)

6. **Proper names in attention-only models**: per-token loss of control and repeated-data models with 1 and 2 layers.
   - **Why names are the thing to look at:** a name seen earlier in the text is easiest to predict by copying it, which in a 1 layer model is a skip-trigram. (authors' explanation)

   ![Per-token loss difference on a Harry Potter paragraph, orange where the control model is better, with repeated names underlined](one_layer_name_copying.png)

7. **Logit attribution** (2 layer models): is the induction head firing more weakly, or are other heads interfering?

8. **Off distribution**: Python loss of models trained on repeated text.
   - **Why a drop is expected:** the model has overfitted its training distribution. (authors' explanation)

9. **Training on Python**: does the same double descent and damaging region appear with code?
   - **Why the code boundaries are less clean:** fewer repeated fractions were averaged, the scan may be too coarse, and code already contains copied examples and forks. (authors' explanation)

10. **Finetuning**: Python finetuning after pretraining on repeated or unique text, compared with training from scratch.
    - **Why much of the damage is recovered:** the model forgets the repeated sample quickly. (authors' explanation)

    ![Repeated-data pretraining finetunes worse than from scratch, while the loss on the repeated sample climbs back to the test loss](finetuning_after_repeats.png)

11. **Shorter copied paragraph** (ablation): is the failure about copying, or only about long contexts?

## Proofs

None in the paper.
