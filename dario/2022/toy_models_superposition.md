# [Toy Models of Superposition](https://arxiv.org/abs/2209.10652)

## Meta

* Journal   - Transformer Circuits Thread / arXiv
* Year      - 2022
* Author    - Anthropic, Harvard (Nelson Elhage, Tristan Hume, Catherine Olsson, Nicholas Schiefer, ..., Dario Amodei, Martin Wattenberg, Christopher Olah)
* Code      - [github.com/anthropics/toy-models-of-superposition](https://github.com/anthropics/toy-models-of-superposition)
* Slides    - 
* One liner - Small ReLU networks on sparse synthetic data store more features than they have dimensions, which explains how polysemantic neurons can arise.
* Model     - Linear, ReLU-output, ReLU-hidden and absolute-value toy models
* Datasets  - Synthetic sparse vectors: each feature is 0 with probability `S`, else uniform
* Baselines - Linear model (learns only the top `m` features, like PCA)

## What problem does it solve?

- We would like each neuron to mean one thing, but many neurons respond to unrelated inputs (**polysemanticity**)
- Superposition had been hypothesized, but the authors knew of no unambiguous demonstration of feature superposition
- Without knowing all features, it is hard to claim a model never does something (e.g. deception)

## How does it solve it?

### Experimental setup

1. Generate `x` with `n` features, each with a sparsity `S` and an importance `I_i`
2. Compress to `m < n` dimensions with `h = Wx`
3. Reconstruct with the transposed matrix, a bias and (optionally) a ReLU
4. Minimize importance-weighted squared error
5. Vary sparsity and importance, and inspect `W^T W`, feature norms and interference

### Flow diagram

```mermaid
flowchart TD
    A["Hypothesis: networks store more features than dimensions"] --> B["Synthetic sparse features with known importance"]
    B --> C["Squeeze n features into m dimensions and reconstruct"]
    C --> D["Linear model as control"]
    C --> E["ReLU output model"]
    E --> F["Phase diagrams and feature geometry"]
    E --> G["Training dynamics and adversarial attacks"]
    C --> H["ReLU hidden layer: neurons become a privileged basis"]
    H --> I["Compute abs(x) to test computation in superposition"]
```

### Architecture diagram (ReLU output model)

```mermaid
flowchart LR
    X["x: n sparse features"] -->|"W"| H["h: m dimensions, fewer than n"]
    H -->|"W transposed"| P["n values"]
    B["bias b"] --> P
    P -->|"ReLU"| Y["reconstruction of x"]
```

### Algorithm

```python
def training_step(weights, bias, sparsity, importance, batch_size, feature_count):
    # Features are usually absent: this is the property that makes superposition pay off
    magnitudes = uniform(0, 1, (batch_size, feature_count))
    is_present = uniform(0, 1, (batch_size, feature_count)) > sparsity
    true_features = magnitudes * is_present

    # Squeeze many features through fewer dimensions (weights: hidden_dims x feature_count)
    hidden = true_features @ weights.T

    # Decode with the transpose so each column is unambiguously one feature's direction.
    # ReLU plus a negative bias lets the model discard small interference noise
    reconstruction = relu(hidden @ weights + bias)

    # Importance decides which features deserve space when they cannot all fit cleanly
    loss = (importance * (true_features - reconstruction) ** 2).sum()
    loss.backward()
```

### Equations

- Loss: `L = sum_x sum_i I_i (x_i - x'_i)^2`
- Linear case: `L ~ sum_i I_i (1 - ||W_i||^2)^2 + sum_{i≠j} I_j (W_j·W_i)^2` (feature benefit + interference)
- Feature dimensionality: `D_i = ||W_i||^2 / sum_j (Ŵ_i · W_j)^2`

### Model

- ReLU output: `x' = ReLU(W^T W x + b)`
- ReLU hidden: `h = ReLU(Wx)`, which gives a privileged (neuron) basis
- Computation: `h = ReLU(W1 x)`, `y' = ReLU(W2 h + b)`, target `y = abs(x)` with `x` in `[-1, 1]`

## How is this paper novel?

- Direct demonstration of superposition in a natural setup, with a theory of when it happens
- **Phase diagram:** a feature is ignored, given its own dimension, or stored in superposition
- Links superposition to uniform polytopes and the Thomson problem
- Shows some computation (absolute value) can be done *while* in superposition

## List of experiments

- **Sparsity sweep** (`n=20, m=5` and `n=80, m=20`): which features get represented, and do they share dimensions?
- **Phase diagrams** (2 features in 1 dimension, 3 in 2): for each sparsity and relative importance, is the extra feature ignored, dedicated or superposed? Compared with a closed-form theory
- **Uniform superposition** (`n=400, m=30`): dimensions used per feature, and each feature's dimensionality, across sparsity
- **Correlated and anti-correlated features:** how are they arranged relative to each other?
- **Learning dynamics:** feature dimensionality and loss over training steps
- **Adversarial robustness:** loss under optimal L2 attacks compared with a model without superposition
- **Computation** (`n=100, m=40`): are neurons monosemantic or polysemantic, and what circuit do the weights implement?

### Why the results come out this way

```mermaid
flowchart LR
    A["Dense features"] --> B["Interference paid often"]
    B --> C["Keep the most important, orthogonal"]
    D["Sparse features"] --> E["Interference rarely paid"]
    E --> F["More features than dimensions"]
    G["Output ReLU"] --> H["Negative interference is cheap"]
    H --> F
    F --> I["Packing problem on a sphere"]
    I --> J["Pairs, triangles, pentagons"]
    F --> K["Small cross-feature weights"]
    K --> L["Easier adversarial attacks"]
```

- **Dense data gives a PCA-like solution, sparse data gives superposition**: representing one more feature helps, but interference costs whenever features co-occur; sparsity makes that rare. (authors' explanation)
- **The linear model never superposes**: interference outweighs the benefit of any feature beyond `m`; the output ReLU makes negative interference free when only one feature is active, and a negative bias hides small positive interference. (ablation: ReLU removed; authors' explanation from the loss)
- **Switching between ignored, dedicated and superposed is abrupt**: the loss curves of the competing weight layouts cross, so the best layout jumps. (authors' explanation)
- **Features pair up as opposites first and stay that way over a wide sparsity range**: antipodal pairs are a very efficient packing. (authors' explanation) Opposite directions only interfere negatively, which ReLU removes. (my reading)
- **Regular shapes appear** (tetrahedron, triangle, pentagon, square antiprism): the model is solving a generalized Thomson problem, and combining small shapes in orthogonal subspaces stops them interfering with each other. (authors' explanation, offered as a possible reason)
- **Making one pentagon feature much rarer flips the shape to two pairs**: past a threshold, dropping that feature has lower loss than keeping all five. (authors' explanation, from the crossing loss curves)
- **Correlated features avoid each other** (orthogonal, else side by side, else merged into their principal component): co-active features would interfere, and merging keeps the more useful sparse direction. Anti-correlated ones share opposite directions since they rarely fire together. (my reading of the authors' PCA vs superposition trade-off)
- **Training moves in sudden jumps with loss drops**: the paper shows features swapping dimensionality but gives no mechanism.
- **Superposition makes models easier to attack**: the small cross-feature weights give an attacker a lever on the target feature. (authors' explanation; vulnerability tracks features per dimension, which is correlational)
- **Neurons turn polysemantic as sparsity grows, least important features first**: the same benefit vs interference trade-off, now inside a layer that must use its ReLU to compute. (authors' explanation)
- **Computing in superposition uses lopsided weights plus an inhibiting neuron**: interference is made one-way, then the harmful positive part is turned negative, which the output ReLU mostly forgives. (authors' explanation, from the weights)

Original figures are not copied (arXiv non-exclusive licence). The paper does not number them:

- In the paper: the introduction figure shows five features in two dimensions moving from two axes to a pentagon as sparsity rises ([arXiv](https://arxiv.org/abs/2209.10652))
- In the paper: "Superposition as a Phase Change" shows measured and theoretical phase diagrams
- In the paper: "The Asymmetric Superposition Motif" shows the weights of the computing circuit

### Ablation Studies

- Remove the output ReLU: does superposition still appear?
- Make one of five features sparser or denser: how does the geometry respond?
- Adversarial training: does it reduce superposition, and how large must attacks be?
- L1 penalty on `h`: does it remove superposition, and at what cost in loss?

### Efficiency analysis

- How many features can fit? Related to a compressed-sensing lower bound, `m = Ω(-n (1-S) log(1-S))`: linear in `m` but modulated by sparsity

## Preliminaries

### Features as directions

- A representation is linear if each feature has a direction `W_i` and activations add up
- Superposition means more features than dimensions, so `W^T W` is not invertible

### Privileged basis

- Word embeddings and the residual stream can be rotated freely; neuron layers cannot, so only there does "is this neuron interpretable?" make sense

## GPU hours

- Not mentioned.

## Key takeaways

- Sparsity trades interference against the benefit of representing more features
- Networks may be noisily simulating much larger, sparser networks
- Three ways out: build models without superposition, find an overcomplete basis (sparse coding), or a hybrid
- The authors expect superposition and polysemanticity to generalize more than the geometry and dynamics results

## What I still do not understand?

- How to estimate feature sparsity and importance curves for a real model
- Is there a statistical test for catching superposition?
- Does superposition shrink with scale, or stay a constant fraction?
- Which kinds of computation, beyond `abs(x)`, work in superposition?

## Ideas to pursue

- Run the Colab/repo and repeat the phase diagrams with other activation functions (an external replication said they differ a lot)
- Train a sparse overcomplete dictionary on toy activations where the true features are known
- Test whether mixture-of-experts layers show less superposition, as the paper predicts

## Similar papers

- [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html)
- [In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)
