# [Softmax Linear Units](https://transformer-circuits.pub/2022/solu/index.html)

## Meta

* Journal   - Transformer Circuits Thread
* Year      - 2022
* Author    - Anthropic (Nelson Elhage, Tristan Hume, Catherine Olsson, Neel Nanda, ..., Dario Amodei, Christopher Olah)
* Code      - Not mentioned
* Slides    - 
* One liner - Swapping the MLP activation for `x * softmax(x)` makes many more neurons readable at about the same performance, but may hide other features.
* Model     - Transformers from 1 to 64 layers (about 10M to 50B parameters), 8192 token context, rotary attention
* Datasets  - Training mix not named on the page; evals on Lambada, ARC, OpenBookQA, TriviaQA, arithmetic, MMLU, HellaSwag
* Baselines - Otherwise identical transformers with the standard activation; a 16-layer model with the extra LayerNorm but no SoLU

## What problem does it solve?

- MLP neurons in transformer language models are often **polysemantic** (one neuron responds to unrelated things), which blocks mechanistic interpretability
- A likely cause is **superposition**: the network packs more features than it has neurons
- Can the architecture be chosen so features line up with neurons, without losing performance?

## How does it solve it?

### Argument

1. Things that should discourage polysemanticity: sparse activations, neurons inhibiting each other, superlinear activations
2. GeLU is close to an input times a sigmoid of it; replacing sigmoid with its multi-class version, softmax, gives all three roughly at once
3. A large value on one neuron survives; a feature spread over many neurons gets squashed
4. Plain SoLU cost a lot of performance (like a much smaller model), so an extra LayerNorm is added after it
5. LayerNorm rescales small activations back up, which likely lets some superposition sneak back

### Flow diagram

```mermaid
flowchart TD
    A["Polysemantic MLP neurons block reverse engineering"] --> B["Suspected cause: superposition"]
    B --> C["Design an activation that favors one feature per neuron"]
    C --> D["SoLU plus LayerNorm"]
    D --> E["Train SoLU and baseline models at many sizes"]
    E --> F["Check loss and NLP evals"]
    E --> G["Blinded human rating of random neurons"]
    G --> H["Explore neurons by layer depth"]
```

Architecture of the changed MLP layer:

```mermaid
flowchart LR
    A["Residual stream"] --> B["Input weights"]
    B --> C["SoLU: x times softmax of x"]
    C -->|"neurons are read here"| D["LayerNorm"]
    D --> E["Output weights"]
    E --> F["Added back to residual stream"]
```

### Algorithm

```python
def solu_mlp_layer(residual_stream, input_weights, output_weights, input_bias, output_bias):
    pre_activation = input_weights @ residual_stream + input_bias
    # softmax makes neurons compete: big ones stay, small or spread-out ones shrink
    neuron_activation = pre_activation * softmax(pre_activation)  # this is what gets interpreted
    # LayerNorm wins back the lost performance (likely by re-amplifying suppressed values)
    return output_weights @ layer_norm(neuron_activation) + output_bias


def blinded_neuron_study(solu_model, baseline_model, neurons_per_model=60):
    neurons = (random_neurons(solu_model, neurons_per_model)
               + random_neurons(baseline_model, neurons_per_model))
    shuffle(neurons)  # evaluator must not know which model a neuron is from
    for neuron in neurons:
        # about 20 text snippets where it fires hardest, shaded by activation strength
        snippets = top_activating_snippets(neuron, how_many=20)
        # 1-2 minutes: does one rule explain at least 80% of the strongest firings?
        neuron.interpretable = human_judges(snippets)
    return fraction_interpretable_per_model(neurons)
```

### Equations

- `SoLU(x) = x * softmax(x)`; the layer actually applies `LayerNorm(SoLU(x))`
- LayerNorm ignores input scale, so the softmax denominator has no effect on the output (only on the activations observed before LayerNorm)

### Model

- Architecture similar to GPT-3 and Gopher; SoLU and baseline share all hyperparameters
- With tensor parallelism, softmax and LayerNorm are applied over subsets of neurons to avoid communication

## How is this paper novel?

- Changes the architecture **for interpretability**, not for loss
- Measures interpretability with a randomized, blinded human study across model sizes
- Gives circumstantial evidence for the superposition hypothesis: performance returned when superposition could return

## List of experiments

- **Performance:** loss curves of SoLU vs. baseline at each size, also expressed as an equivalent model-size multiplier
- **Downstream tasks:** accuracy on the NLP evals listed above, per size
- **Neuron interpretability:** fraction of neurons judged interpretable at first glance, 1, 16, 24, 40 and 64 layer models, 60 neurons each from SoLU and baseline; evaluators were authors
- **Annotator differences:** how the effect varies with each evaluator's strictness
- **Exploration (informal):** kinds of features in early, middle and late layers; one-layer neurons checked against their output logits
- **LayerNorm effect:** examples before vs. after LayerNorm at different activation levels, including about 1,000 hand-labeled examples for one neuron

### Why the results come out this way

```mermaid
flowchart TD
    A["Softmax makes neurons compete and is superlinear"] --> B["Spread-out features are shrunk, single-neuron features survive"]
    B --> C["More neurons are readable"]
    B --> D["Less superposition, so worse loss"]
    D --> E["Add LayerNorm"]
    E --> F["Shrunk features are scaled back up"]
    F --> G["Performance recovers"]
    F --> H["Some features stay hidden in small activations"]
```

- **More interpretable neurons:** lateral inhibition and superlinearity favor features aligned with one neuron (authors' explanation, argued from toy vectors)
- **LayerNorm alone helps only partway:** so the gain is not all due to SoLU (ablation)
- **Plain SoLU worse than baseline, more so when large:** less superposition means fewer usable features, as the hypothesis predicts (ablation, preliminary; authors' explanation)
- **LayerNorm restores performance:** it likely lets superposition through in the smaller activations (authors' explanation); informally, post-LayerNorm examples of a neuron are less consistent at low activation
- **Gain much smaller for the 64-layer model:** reason unknown; guesses are that its concepts are too sophisticated to read in 1-2 minutes, or an effect of depth or optimization (authors' explanation, speculative)
- **Annotators differ in effect size:** one seemed to use a stricter bar and ignored fewer small activations (authors' explanation)
- **Evals match the baseline:** consistent with the loss matching; no separate reason is given for the tasks that differ
- In the paper: [Figure 4](https://transformer-circuits.pub/2022/solu/index.html) shows interpretable fraction against model size, Figure 9 how consistency drops after LayerNorm, Figures 5-8 example neurons

### Ablation Studies

- **LayerNorm without SoLU:** 16-layer model, 60 neurons, to separate the two effects
- **SoLU without LayerNorm:** preliminary performance comparison

### Efficiency analysis

- Extra training time from the softmax over MLP activations

## Preliminaries

### Privileged basis

- If a layer is surrounded only by linear maps, its axes are arbitrary; an element-wise nonlinearity makes the individual neurons special. MLP activations have this, the residual stream does not

### Superposition

- Sparse features can share neurons as nearly orthogonal directions, at the cost of some interference

## GPU hours

- Not mentioned

## Key takeaways

- Making neurons compete makes more of them readable, though much less so at 64 layers
- Loss and evals stay about the same as the baseline, probably because LayerNorm gives superposition a way back (no hyperparameter search for either)
- Early layers rebuild words from tokens, middle layers hold abstract concepts, late layers turn them back into tokens
- Not a free lunch: some features may now be even harder to see
- The authors later grew more pessimistic about judging neurons from top examples only, and say Toy Models of Superposition supersedes the superposition discussion here

## What I still do not understand?

- Why does the benefit shrink at 64 layers? (the authors offer guesses only)
- How many important features live in the small activations that LayerNorm rescales?
- Are the neurons judged interpretable still so at low activations and on counter-examples?

## Ideas to pursue

- Look for a normalization that recovers performance without re-amplifying suppressed features
- Score neurons on samples from the whole activation range, not just the top
- Compare SoLU neurons with dictionary-learned features of a baseline model

## Similar papers

- [Toy Models of Superposition](https://arxiv.org/abs/2209.10652)
- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861)
