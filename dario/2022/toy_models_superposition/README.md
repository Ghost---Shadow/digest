# Toy Models of Superposition

## Meta

* **Name**: [TOY MODELS OF SUPERPOSITION](https://arxiv.org/abs/2209.10652)
* **Journal**: Transformer Circuits Thread / arXiv
* **Year**: 2022
* **Authors**: 
  1. Anthropic
  2. Harvard
* **Code**: [GitHub Repository](https://github.com/anthropics/toy-models-of-superposition)
* **One-liner**: When features are sparse, a small ReLU network stores more features than it has dimensions, because they are rarely active together and so rarely interfere. This explains how polysemantic neurons can arise.
* **Model**: Linear, ReLU-output, ReLU-hidden and absolute-value toy models
* **Datasets**: Synthetic sparse vectors. Feature $i$ is 0 with probability $S_i$, else uniform
* **Baselines**: Linear model (keeps only the most important features, like PCA)

Figures in this folder are cropped from the [paper's PDF](https://arxiv.org/pdf/2209.10652) (Elhage et al., 2022).

## Formulas

### Linear and ReLU-Output Models

$n$ features are squeezed into $m < n$ dimensions and decoded with the transpose of the same matrix:

$$
h = Wx, \qquad x'_{\text{linear}} = W^T h + b, \qquad x'_{\text{relu}} = \text{ReLU}(W^T h + b)
$$

where:

- $x \in \mathbb{R}^n$: Feature vector.
- $h \in \mathbb{R}^m$: Compressed hidden vector.
- $W_i$: Column $i$ of $W$, the direction that stands for feature $i$.
- $b$: Bias.

### Loss

$$
L = \sum_x \sum_i I_i \thinspace  (x_i - x'_i)^2
$$

- $I_i$: Importance of feature $i$. It decides which features get space when they cannot all fit.

### Why Linear Models Do Not Superpose

$$
L \sim \sum_i I_i \left(1 - \lVert W_i \rVert^2\right)^2 + \sum_{i \neq j} I_j (W_j \cdot W_i)^2
$$

where:

- $\sum_i I_i \left(1 - \lVert W_i \rVert^2\right)^2$: **Feature benefit**. Cost of not storing feature $i$ at full length, weighted by its importance.
- $\sum_{i \neq j} I_j (W_j \cdot W_i)^2$: **Interference**. Cost of feature $i$ leaking into feature $j$ when their directions are not orthogonal.

### Feature Dimensionality

$$
D_i = \frac{\lVert W_i \rVert^2}{\sum_j (\hat{W}_i \cdot W_j)^2}
$$

- $\hat{W}_i$: Unit vector along $W_i$.
- Numerator: how strongly feature $i$ is represented. Denominator: how many features share its direction.
- An antipodal pair gives $D_i = 1/2$. A feature that is not learned gives $D_i = 0$.

### Computation in Superposition

$$
h = \text{ReLU}(W_1 x), \qquad y' = \text{ReLU}(W_2 h + b), \qquad y = \text{abs}(x)
$$

- $x_i \in [-1, 1]$ when present, and the two weight matrices are no longer tied.

## Training Flow

### Training Flow Steps

1. Generate synthetic features with a chosen sparsity and importance, so the true features are known.
2. Treat them as the neurons of an imagined larger network, and squeeze them into fewer dimensions.
3. Reconstruct them through the transposed weights, a bias and a ReLU.
4. Minimize the importance-weighted squared error.
5. Repeat across sparsity levels and look at how the feature directions are arranged.

### Training Flow Code

```python
feature_count, hidden_dims = 20, 5

# Earlier features matter more, so we can see which ones the model chooses to keep
importance = 0.7 ** arange(feature_count)

weights = random_parameter(hidden_dims, feature_count)  # one column per feature
bias = zero_parameter(feature_count)

for step in range(num_steps):
    # Features are usually absent: this is the property that makes superposition pay off
    magnitudes = uniform(0, 1, (batch_size, feature_count))
    is_present = uniform(0, 1, (batch_size, feature_count)) > sparsity
    true_features = magnitudes * is_present

    # Squeeze many features through fewer dimensions
    hidden = true_features @ weights.T

    # Decode with the transpose so each column is unambiguously one feature's direction
    # ReLU plus a negative bias lets the model throw away small interference noise
    reconstruction = relu(hidden @ weights + bias)

    loss = (importance * (true_features - reconstruction) ** 2).sum()
    update(weights, bias, loss)
```

## Inference Flow

There is no deployment step. After training, the model is analyzed.

### Inference Flow Steps

1. Take each column of the weights as one feature's direction.
2. Use its norm to see whether the feature was learned.
3. Use its overlap with other columns to see whether it is in superposition.
4. Compute its dimensionality to find which geometric shape it belongs to.
5. Attack the inputs to measure how much superposition costs in robustness.

### Inference Flow Code

```python
def analyze(weights):
    for feature_index, direction in enumerate(weights.T):
        # Norm near 1 means the feature is represented, near 0 means it was dropped
        strength = norm(direction)

        # Overlap with every other feature's direction: non-zero means they share space
        unit_direction = direction / strength
        others = delete_column(weights, feature_index)
        superposition = sum((unit_direction @ others) ** 2)

        # Fraction of a dimension this feature owns, e.g. 1/2 for an antipodal pair
        dimensionality = strength**2 / sum((unit_direction @ weights) ** 2)

        yield strength, superposition, dimensionality
```

## Experiments

### List of Experiments

1. Linear vs ReLU output across sparsity (Basic Results)
2. Phase diagrams (Superposition as a Phase Change)
3. Geometry under uniform superposition (The Geometry of Superposition)
4. Non-uniform sparsity (Non-Uniform Superposition)
5. Correlated and anti-correlated features
6. Learning dynamics (Superposition and Learning Dynamics)
7. Adversarial robustness
8. Privileged basis (Superposition in a Privileged Basis)
9. Computing absolute value (Computation in Superposition)
10. Ablations

## Proofs

### List of Proofs

* **Theorem 1** (appendix, "Connection between compressed sensing lower bounds and the toy model"): if $\text{ReLU}(W_2 W_1 x - b)$ recovers $x$ to within a small enough error and $W_1$ has the restricted isometry property, then $m = \Omega(k \log(n/k))$ for $k$-sparse inputs. This limits how much can be superposed.
* **Lemma 1**: such a toy model can be turned into a compressed sensing algorithm, by keeping the $k$ largest outputs and solving a convex problem.
* **Theorem 2** (cited from Do Ba et al.): the sparse recovery lower bound that, with Lemma 1, gives Theorem 1.
