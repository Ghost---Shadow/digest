# [Scaling Laws and Interpretability of Learning from Repeated Data](https://arxiv.org/abs/2205.10487)

## Meta

* Journal   - arXiv
* Year      - 2022
* Author    - Anthropic (Danny Hernandez, Tom Brown, Tom Conerly, ..., Dario Amodei, Nicholas Joseph, Jared Kaplan, Sam McCandlish)
* Code      - Not mentioned
* Slides    - 
* One liner - Repeating a small slice of the data a middling number of times hurts language models far more than its share, and damages copying and induction heads.
* Model     - Decoder-only Transformers, about 1.5M to 800M parameters, 8192-token context; 1 and 2 layer attention-only models for inspection
* Datasets  - Filtered Common Crawl, internet books and smaller sources (much from The Pile); Python code
* Baselines - Control models trained on unique data; models trained from scratch (for finetuning)

## What problem does it solve?

- Large datasets contain repeats, by deliberate upweighting or imperfect deduplication
- Earlier work reported large harm from repetition, without explaining why it is so large
- No way to predict which amount of repetition is dangerous

## How does it solve it?

### Flow diagram

```mermaid
flowchart TD
    A["Original corpus"] --> B["Mostly unique tokens, one pass"]
    A --> C["Small subset, repeated many times"]
    A --> T["Held-out test set"]
    B --> D["Train Transformers of many sizes"]
    C --> D
    D --> E["Test loss as effective model size"]
    T --> E
    D --> F["Copying and induction head probes"]
    D --> G["Python and finetuning checks"]
```

![The training mix: a mostly unique stream plus a tiny sample repeated many times, with a separate held-out test set](figures/learning_from_repeated_data_fig1.png)

Repeats hold a fixed share of tokens, so more repeats means a smaller sample. Figure 1 from Hernandez et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [source](https://arxiv.org/abs/2205.10487)

### Experimental flow

1. Build datasets where most tokens appear once and a fixed fraction (e.g. 10%) comes from a small subset repeated many times
2. Train every model for 100B tokens, varying model size, repeat count and repeated fraction
3. Convert test loss (on unrepeated data) into an effective model size using a power law fitted to the control models
4. Map the band of model size and repeat count where damage is large
5. Probe copying and induction heads on the same models
6. Check Python code, off-distribution loss and finetuning

### Algorithm

```python
# language_model: decoder-only Transformer trained to predict the next token
def build_training_data(corpus, total_tokens, repeated_fraction, repeat_count):
    # the repeated share of tokens is held fixed, so more repeats means a smaller pool
    repeated_pool = corpus.take(total_tokens * repeated_fraction / repeat_count)
    unique_part = corpus.take_other(total_tokens * (1 - repeated_fraction))
    return shuffle(unique_part + repeated_pool * repeat_count)

def effective_size_multiplier(model, control_models, clean_test_set):
    # test data is held out and contains none of the repeated text
    # loss = average of -log(probability the model gave the true next token)
    loss_versus_size = fit_power_law([(m.parameter_count, test_loss(m, clean_test_set))
                                      for m in control_models])
    # "which clean-data model size would have reached this loss?"
    equivalent_size = loss_versus_size.invert(test_loss(model, clean_test_set))
    # a ratio lets damage be compared across model sizes and across different evals
    return equivalent_size / model.parameter_count
```

### Equations

- Boundaries of the bad region: `repeat_count = k * parameters^a`
- Left edge: `k = 4.2e6`, `a = -0.56`; right edge: `k = 5.1e7`, `a = -0.50` (text data, half of the peak effect)
- Hypothesis for why memorising pays off (rough numbers for 800M): `0.9 * 2.2 + 0.1 * 0 = 1.98 < 2.0` nats per token

### Model

- Same settings as Askell et al. (2021), GPT-2 vocabulary of 50,304 tokens

## How is this paper novel?

- Shows double descent caused by a sub-distribution inside a realistic language model dataset
- Gives a predictable danger region in (model size, repeat count)
- Bridges macroscopic scaling laws and mechanistic interpretability: the same event seen in loss and in attention heads

## List of experiments

- **Repeat count and size:** effect on held-out test loss across repeated fractions
- **Learning curves:** test loss over training at heavy repetition, and train loss on the repeated subset
- **Copying:** loss on the first paragraph of Harry Potter repeated several times, compared with test loss damage
- **In-context learning:** loss per token position and per consecutive copy
- **Induction heads:** prefix matching score on repeated random token sequences
- **Attention-only models:** per-token comparison of control and repeated-data models on proper names; logit attribution
- **Off distribution:** Python loss of text-trained models
- **Python training:** whether the same region appears with code
- **Finetuning:** Python finetuning after repeated vs unique pretraining, compared with training from scratch

### Why the results come out this way

```mermaid
flowchart TD
    A["Subset small enough to memorise, seen often enough"] --> B["Zero loss on it is worth a lot"]
    B --> C["Memorisation takes a large share of capacity"]
    C --> D["Worse test loss on everything else"]
    C --> E["Induction heads weakened"]
    E --> F["Copying and in-context learning suffer most"]
    G["Few repeats"] --> H["Not memorised: little harm"]
    I["Huge repeats of a tiny set"] --> J["Memorised cheaply: little harm"]
```

![Test loss bumps at middle repeat counts, and the bump starts where train loss on the repeated subset collapses](figures/learning_from_repeated_data_fig2.png)

The bump appears where the repeated subset gets overfitted. Figure 2 from Hernandez et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [source](https://arxiv.org/abs/2205.10487)

![At the peak, extra copies of a paragraph no longer help, and test loss falls much less along the context](figures/learning_from_repeated_data_fig7.png)

At the peak the model stops using earlier copies. Figure 7 from Hernandez et al., [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), [source](https://arxiv.org/abs/2205.10487)

- **Harm peaks at a middle repeat count:** the data can be memorised and doing so uses much of the capacity (authors' explanation, "we suspect"). Few repeats are not memorised; a tiny set is cheap to memorise
- **Memorising pays off in loss:** driving a small slice to near zero lowers average loss even if the rest gets worse (authors' explanation, informal arithmetic)
- **Peak lines up with overfitting:** train loss on the repeated subset approaches zero there; this is co-occurrence (authors' explanation)
- **Copying suffers more than average loss:** induction heads degrade; in the 2-layer model a skip-trigram head seems to replace the induction head (authors' explanation). Logit attribution gave no clear evidence either way
- **Worse Python loss at high repetition:** expected from overfitting the training distribution (authors' explanation)
- **Finetuning recovers much of the damage:** the model forgets the repeated set quickly (authors' explanation)
- **Bigger models are hit at fewer repeats:** the paper fits the boundary but gives no reason. Possibly more capacity memorises with fewer exposures (my reading)

### Ablation Studies

- Repeated fraction varied from small to dominant
- Shorter copied paragraph, to separate copying failure from long-context failure
- Not explored by the authors: early stopping, dropout, weight decay

### Efficiency analysis

- Effective model size lost, per fraction and repeat count
- Training tokens needed to forget the repeated set during finetuning

## Preliminaries

### Epoch-wise double descent

- Test loss falls, then rises as the model starts fitting the data exactly, then falls again with more training

### Induction heads

- A two-head attention circuit: find an earlier occurrence of the current token, then predict what followed it
- Prefix matching score: how strongly a head attends to the token after that earlier match

## GPU hours

- Not mentioned

## Key takeaways

- Damage is largest at an intermediate repeat count: enough to memorise, large enough to use up capacity
- The authors suspect this capacity explanation; it is a hypothesis, not a proof
- The peak coincides with training loss on the repeated data reaching about zero, a usable warning sign
- Copying suffers much more than average loss
- Fixed 100B tokens, pre-Chinchilla; real higher-quality repeats and downstream tasks were not tested

## What I still do not understand?

- Do the boundaries move predictably for compute-optimal training with far more tokens?
- Do induction heads get worse because they are replaced by memorisation, or is this only co-occurrence?
- Does upweighting high-quality data behave like repeating a random subset?

## Ideas to pursue

- Monitor train loss on the repeated or upweighted subset as an early warning
- Repeat paragraphs or near-duplicates rather than whole documents
- Estimate how many parameters go to memorised text across the double descent

## Similar papers

- [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)
- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
- [Toy Models of Superposition](https://arxiv.org/abs/2209.10652)
