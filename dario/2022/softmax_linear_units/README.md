# Softmax Linear Units

## Meta

* **Name**: [SOFTMAX LINEAR UNITS](https://transformer-circuits.pub/2022/solu/index.html)
* **Journal**: Transformer Circuits Thread
* **Year**: 2022
* **Authors**: 
  1. Anthropic
* **Code**: Not released
* **One-liner**: Replacing the MLP activation with $x \cdot \text{softmax}(x)$ plus a LayerNorm makes many more neurons readable at about the same performance, because neurons now compete. Some other features may become even better hidden.
* **Model**: Transformers from 1 to 64 layers (up to about 50B parameters), 8192 token context, rotary attention
* **Datasets**: Training mix not named (more books than GPT-3's). Evals: Lambada, HellaSwag, WinoGrande, TriviaQA, MMLU, ARC, OpenBookQA, arithmetic
* **Baselines**: Otherwise identical transformers with the standard activation, and a 16-layer model with the extra LayerNorm but no SoLU

Figures in this folder are the images embedded in the [article](https://transformer-circuits.pub/2022/solu/index.html) (Elhage et al., 2022). No PDF version was found.

## Formulas

### SoLU

$$
\text{SoLU}(x) = x \cdot \text{softmax}(x), \qquad \text{SoLU}(x)_i = x_i \thinspace  \frac{e^{x_i}}{\sum_j e^{x_j}}
$$

where:

- $x$: Pre-activations of all neurons in an MLP layer.
- Large values suppress small ones: $\text{SoLU}(4,1,4,1) \approx (2,0,2,0)$.
- A feature on one neuron survives, $\text{SoLU}(4,0,0,0) \approx (4,0,0,0)$, while a spread-out one is squashed, $\text{SoLU}(1,1,1,1) \approx (\tfrac14,\tfrac14,\tfrac14,\tfrac14)$.

### Superlinearity

$$
f\left(\frac{x}{\sqrt{N}}\right) < \frac{f(x)}{\sqrt{N}}
$$

- $f$: Superlinear activation. $N$: Number of neurons a feature is spread over.
- Spreading a feature shrinks it, so features that do not line up with neurons are penalized.

### What Is Actually Applied

$$
f(x) = \text{LN}(\text{SoLU}(x)) = \text{LN}(x \cdot e^{x})
$$

- $\text{LN}$: LayerNorm, added because plain SoLU lost a lot of performance.
- LayerNorm ignores the scale of its input, so the softmax denominator does not change the output. It only changes the activations seen before LayerNorm, which are the ones interpreted.
- The same invariance scales a squashed vector back up.

![Neuron-aligned features pass through, while a fully spread-out vector is squashed by SoLU and restored by LayerNorm](solu_layernorm_suppression.png)

## Training Flow

### Training Flow Steps

1. Start from the suspected cause of polysemantic neurons: the model packs more features than it has neurons (superposition).

   ![Polysemanticity appears when features do not line up with neurons, and is unavoidable under superposition](polysemanticity_vs_superposition.png)

2. Replace the MLP activation of a standard transformer with SoLU followed by LayerNorm, keeping everything else.
3. Train SoLU and baseline models at each size, with no hyperparameter search for either.
4. Train a 16-layer control with the LayerNorm but without SoLU.
5. For large models, apply softmax and LayerNorm over blocks of neurons, so that parallel devices need not communicate.

### Training Flow Code

```python
def solu_mlp_layer(residual_stream, input_weights, input_bias, output_weights, output_bias):
    pre_activation = input_weights @ residual_stream + input_bias

    # softmax makes neurons compete: a few large ones survive, spread-out ones shrink
    # Large models do this per block, so devices that each hold part of the layer need not communicate
    neuron_activation = [block * softmax(block) for block in split_by_device(pre_activation)]

    # LayerNorm wins back the lost performance, likely by re-amplifying what softmax suppressed
    normalized = concatenate([layer_norm(block) for block in neuron_activation])

    return output_weights @ normalized + output_bias


def train_comparison(layer_counts, token_stream):
    for layer_count in layer_counts:
        # Identical hyperparameters, so any difference comes from the activation
        for activation in ["standard", "solu_with_layernorm"]:
            train(transformer(layer_count, activation), token_stream)
    # Control: tells apart what SoLU does from what the extra LayerNorm does
    train(transformer(16, "standard_with_layernorm"), token_stream)
```

## Inference Flow

The model runs like any transformer. The procedure the paper adds is reading its neurons.

### Inference Flow Steps

1. Run text through the model and record neuron activations **before** the LayerNorm.
2. For a neuron, collect the snippets where it fires hardest (typically 20), shaded by strength.

   ![An evaluator sees the snippets a neuron fires on, here all-caps text](evaluator_dataset_examples.png)

3. A person, not knowing which model the neuron came from, spends 1 to 2 minutes looking for one rule that explains at least 80% of the strongest firings.
4. In a one-layer model, check the rule against which output tokens the neuron raises.

### Inference Flow Code

```python
def blinded_neuron_study(solu_model, baseline_model, neurons_per_model=60):
    neurons = (random_neurons(solu_model, neurons_per_model)
               + random_neurons(baseline_model, neurons_per_model))
    shuffle(neurons)  # evaluators must not know which model a neuron is from, or they could favour SoLU

    for neuron in neurons:
        snippets = top_activating_snippets(neuron, how_many=20)
        # A short time limit: not proof of meaning, but cheap enough to cover hundreds of neurons
        rule = human_looks_for_rule(snippets, max_minutes=2)
        neuron.interpretable = rule is not None and share_explained(rule, snippets) >= 0.8

    return fraction_interpretable_per_model(neurons)
```

## Experiments

### List of Experiments

1. **Training loss** (section "Results on Performance"): loss curves of SoLU and baseline at each size, also converted into the baseline model size that would match, plus training speed.
   - **Why plain SoLU does worse, more so when large:** less superposition means fewer usable features. (authors' explanation, preliminary)
   - **Why LayerNorm repairs it:** it likely lets superposition back in through small activations. (authors' explanation)

   ![SoLU and baseline loss curves per size, and the matching model-size multiplier](training_loss_and_size_multiplier.png)

2. **Downstream tasks:** accuracy of both models on the evals listed above, at each size.
   - **Why they track each other:** consistent with the matching loss. No reason is given for the few tasks that differ.

3. **Neuron interpretability** (section "Results on Interpretability"): fraction of neurons judged interpretable at first glance in 1, 16, 24, 40 and 64 layer models.
   - **Why SoLU neurons are easier to read:** inhibition between neurons and superlinearity favor features on a single neuron. (authors' explanation, argued from toy vectors)
   - **Why the gain shrinks in the 64-layer model:** unknown. Its concepts may be too sophisticated to read in minutes, or depth or optimization may interfere. (authors' explanation, speculative)
   - The authors later grew pessimistic about this metric: top examples say little about weaker activations.

   ![Fraction of neurons suggesting an interpretation, by model size](interpretable_neuron_fraction.png)

4. **LayerNorm without SoLU:** is the interpretability change due to SoLU or to the extra LayerNorm? (Shown in the figure above.)
   - **Why both are needed:** the LayerNorm alone accounts for only part of the change. (ablation)

5. **Annotator differences:** does the effect depend on who judges?
   - **Why it does:** one evaluator seemed to hold a higher bar and was less willing to ignore small activations. (authors' explanation)

6. **One-layer neurons:** do the dataset examples agree with the tokens the neuron promotes?
   - **Why this check is possible here:** with one layer, a neuron's only effect is a direct, nearly linear one on the output logits. (authors' explanation)

   ![A base64 neuron: it fires on encoded text and promotes mixed-case fragments over English words](base64_neuron.png)

7. **Features by depth** (informal): what do neurons in large models respond to in early layers (turning tokens into words), middle layers (abstract ideas) and late layers (turning words back into tokens)? Also neuron splitting and families.

   ![Early layers: separate neurons for the word "die" in Afrikaans, German and Dutch](early_layer_die_neurons.png)

   ![Middle layers: a neuron for numbers that count people](middle_layer_people_count_neuron.png)

   ![Late layers: neurons that fire on one token and promote the next piece of the word](late_layer_retokenization_neurons.png)

8. **Effect of LayerNorm on meaning:** how often do examples contradict a neuron's apparent meaning, before and after LayerNorm, across activation levels? About 1,000 examples were hand-labeled for one neuron.
   - **Why weak activations are less clean after LayerNorm:** it scales up features that are not aligned with neurons. (authors' explanation, informal and not blinded)

   ![Unrelated examples among weak activations, before and after LayerNorm](layernorm_inconsistent_examples.png)

## Proofs

None in the paper.
