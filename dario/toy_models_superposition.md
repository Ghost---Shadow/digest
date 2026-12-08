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

### Algorithm

```python
x = uniform(0, 1, (batch, n)) * (uniform(0, 1, (batch, n)) > S)
h = x @ W.T                 # n -> m
x_hat = relu(h @ W + b)     # m -> n
loss = (I * (x - x_hat) ** 2).sum()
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

- **Sparsity sweep** (`n=20, m=5` and `n=80, m=20`): dense data gives the PCA-like solution; sparser data packs more features, first as antipodal pairs
- **Uniform superposition** (`n=400, m=30`): dimensions per feature is "sticky" at **1** and **1/2**
- Feature dimensionalities cluster at specific shapes:

| Dimensionality | Geometry |
|---|---|
| 3/4 | Tetrahedron |
| 2/3 | Triangle |
| 1/2 | Antipodal pair (digon) |
| 2/5 | Pentagon |
| 3/8 | Square antiprism |

- **Correlated features** prefer to be orthogonal (or side by side, or merged like PCA); anti-correlated ones prefer opposite directions
- **Learning dynamics:** features make discrete "energy level" jumps, matched by sudden loss drops
- **Adversarial robustness:** vulnerability rises by **more than 3x** as superposition forms and tracks features per dimension
- **Computation** (`n=100, m=40`): neurons shift from monosemantic to polysemantic as sparsity grows; finds an "asymmetric superposition + inhibition" motif

### Ablation Studies

- Removing the output ReLU (linear model) removes superposition
- Making one of five pentagon features much sparser (~2.5x) flips the solution to two digons
- Adversarial training reduces superposition, but fully removing it needed very large attacks (80% of input L2 norm)
- An L1 penalty on `h` removes superposition in the toy models, at higher loss

### Efficiency analysis

- Compressed-sensing bound: `m = Ω(-n (1-S) log(1-S))`, so the number of features is linear in `m` but modulated by sparsity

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
