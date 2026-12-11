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

The linear model computes $x' = W^T W x + b$, so the output for feature $i$ splits into its own signal and leakage from the other features:

$$
x'_i = \underbrace{\lVert W_i \rVert^2 x_i}_{\text{own signal}} + \underbrace{\sum_{j \neq i} (W_i \cdot W_j) \thinspace x_j}_{\text{leakage}} + b_i
$$

Squaring and averaging the two kinds of error gives two competing terms in the loss:

$$
L \sim \sum_i I_i \left(1 - \lVert W_i \rVert^2\right)^2 + \sum_{i \neq j} I_j \thinspace (W_j \cdot W_i)^2
$$

The $\sim$ hides a constant factor. It assumes independent, equally sparse features, with the bias absorbing their means. Sparsity then drops out, so the linear model picks the same solution however sparse the data is.

#### Before the plus sign: how badly a feature's own signal is reproduced

$$
\sum_i I_i \left(1 - \lVert W_i \rVert^2\right)^2
$$

The multiplier $\lVert W_i \rVert^2$ should be 1.

| $\lVert W_i \rVert^2$ | Meaning | Cost |
|---|---|---|
| 0 | Feature dropped | $I_i$ |
| 0.5 | Feature half stored | $0.25 \thinspace I_i$ |
| 1 | Feature fully stored | 0 |

The paper calls this **feature benefit**, because storing a feature removes this cost. $I_i$ makes dropping an important feature hurt more.

#### After the plus sign: how much features corrupt each other

$$
\sum_{i \neq j} I_j \thinspace (W_j \cdot W_i)^2
$$

- This is **interference**. $W_j \cdot W_i$ is how much of feature $i$ shows up in the output for feature $j$.
- The weight is $I_j$, the importance of the feature being damaged.
- It is zero only when the two directions are at right angles, and there are only $m$ such directions.
- Because of the square, opposite directions cost as much as identical ones.

#### The trade-off in the smallest case

Two features, one dimension, importance 1 and 0.5:

| $W$ | First term | Second term | Total |
|---|---|---|---|
| $[1, 0]$: keep only the first | 0.5 | 0 | **0.5** |
| $[1, -1]$: store both as opposites | 0 | 1.5 | 1.5 |

No other $W$ does better than $[1, 0]$ here, so the linear model drops the weaker feature.

#### Why a ReLU changes this

Take $W = [1, -1]$ with only the first feature active, $x = (1, 0)$:

- **Linear:** the output is $(1, -1)$, so the second slot is wrong.
- **ReLU:** the $-1$ is clipped, giving $(1, 0)$, which is exact.

The antipodal pair now fails only when both features fire together, which is rare if they are sparse. That is where superposition comes from. A negative bias also hides small positive interference.

![A single active feature leaks into the others, and several active features can add up](interference.png)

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

![A hypothetical network with one neuron per feature is projected into a smaller observed network](experiment_setup.png)

![As sparsity rises, five features in two dimensions go from two axes to antipodal pairs to a pentagon](sparsity_overview.png)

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

1. **Linear vs ReLU output across sparsity** (section "Basic Results"): which features get represented, and do they share dimensions?
   - **Why:** dense features co-occur often, so interference is expensive and the model keeps only the most important ones. Sparse features rarely co-occur, so packing in more is worth it. (authors' explanation)

   ![Weight matrices and feature norms for the linear model and for ReLU models of rising sparsity](linear_vs_relu.png)

2. **Phase diagrams** (section "Superposition as a Phase Change"): for each sparsity and relative importance, is an extra feature ignored, given its own dimension, or superposed?
   - **Why the switch is abrupt:** the loss curves of the competing weight layouts cross, so the best layout jumps. (authors' explanation)

   ![Measured phase diagram for two features in one dimension](phase_diagram_measured.png)

   ![Phase diagram predicted from theory for the same setup](phase_diagram_theory.png)

3. **Geometry under uniform superposition** (section "The Geometry of Superposition"): how many dimensions does each feature get as sparsity changes?
   - **Why regular shapes appear:** the model is solving a version of the Thomson problem (spreading points on a sphere). Small shapes placed in orthogonal subspaces do not interfere with each other. (authors' explanation)

   ![Feature dimensionalities cluster at the values of antipodal pairs, triangles, tetrahedrons and pentagons](feature_geometry.png)

4. **Non-uniform sparsity** (section "Non-Uniform Superposition"): what happens when one feature of a pentagon becomes rarer or denser?
   - **Why the shape flips to two pairs:** past a threshold, dropping the rare feature has a lower loss than keeping all five. (authors' explanation)

   ![The pentagon deforms and then jumps to two antipodal pairs where the loss curves cross](pentagon_to_digons.png)

5. **Correlated and anti-correlated features** (section "Correlated and Anticorrelated Features"): how are they placed relative to each other?
   - **Why:** co-active features would interfere, so correlated ones are kept orthogonal, else side by side, else merged. Anti-correlated ones can share opposite directions because they rarely fire together. (my reading)

   ![Correlated features sit orthogonally, anti-correlated features sit opposite each other](correlated_features.png)

6. **Learning dynamics** (section "Superposition and Learning Dynamics"): how do feature directions and loss move during training?
   - **Why the loss drops in steps:** each drop coincides with the weights reorganizing into a new geometry. The paper gives no mechanism for the suddenness.

   ![Two sets of correlated features push apart, open into triangles and rotate into an antiprism](learning_trajectories.png)

7. **Adversarial robustness** (section "Relationship to Adversarial Robustness"): how much more loss does an attack cause than in a model without superposition?
   - **Why superposition is fragile:** the small overlaps between features give an attacker a lever on the target feature. The link to features per dimension is a correlation. (authors' explanation)

   ![Adversarial vulnerability rises together with the number of features per dimension](adversarial_vulnerability.png)

8. **Privileged basis** (section "Superposition in a Privileged Basis"): with a ReLU on the hidden layer, does each neuron stand for one feature or several?

9. **Computing absolute value** (section "Computation in Superposition"): can the model compute on features while they are superposed?
   - **Why neurons turn polysemantic:** the same benefit vs interference trade-off, now inside a layer that must use its ReLU to compute. The least important features share first. (authors' explanation)
   - **Why the circuit works:** interference is made one-way, and the harmful positive part is turned negative by an inhibiting neuron, which the output ReLU mostly forgives. (authors' explanation)

   ![Neurons become polysemantic as sparsity rises, starting with the least important features](neurons_turn_polysemantic.png)

   ![Asymmetric superposition makes interference one-way, and inhibition removes the rest](inhibition_circuit.png)

10. **Ablations**: remove the output ReLU, make one feature sparser or denser, adversarially train, or add an L1 penalty on $h$. Does superposition still appear, and at what cost?

## Proofs

### List of Proofs

* **Theorem 1** (appendix, "Connection between compressed sensing lower bounds and the toy model"): if $\text{ReLU}(W_2 W_1 x - b)$ recovers $x$ to within a small enough error and $W_1$ has the restricted isometry property, then $m = \Omega(k \log(n/k))$ for $k$-sparse inputs. This limits how much can be superposed.
* **Lemma 1**: such a toy model can be turned into a compressed sensing algorithm, by keeping the $k$ largest outputs and solving a convex problem.
* **Theorem 2** (cited from Do Ba et al.): the sparse recovery lower bound that, with Lemma 1, gives Theorem 1.
