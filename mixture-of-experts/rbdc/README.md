# Recursive Block-Diagonal Coupling for Resource-Efficient Training of Vision Models

## Meta

* **Name**: [RECURSIVE BLOCK-DIAGONAL COUPLING FOR RESOURCE-EFFICIENT TRAINING OF VISION MODELS](https://arxiv.org/abs/2605.23656)
* **Journal**: arXiv
* **Year**: 2026
* **Authors**: 
  1. Montefiore Institute, University of Liège
* **Code**: None linked in the paper
* **One-liner**: Train two half-width models, place their weights on the diagonal of a full-width model with zeros elsewhere, and keep training, recursively.
* **Model**: DeiT (Tiny, Small, Base) and ResNet-50D (0.125x, 0.25x, 0.5x, 1.0x width)
* **Datasets**: ImageNet-1K; COCO 2017 for transfer
* **Baselines**: Standard training from scratch, Net2Net, Firefly, GradMax, MixtureGrowth, LiGO, BTViT

## Formulas

### Weight Matrix

![Which weights the model uses](weight_matrix.png)

- **Used:** Every entry of the matrix at the current width: 192, 384 and 768 for DeiT-Tiny, Small and Base; 0.125x to 1.0x channels for ResNet-50D.
- **Unused:** No weight sits out. Coupling adds two zero off-diagonal blocks, half of the wide matrix. The narrow models' optimizer states are thrown away.
- **Training:** The narrowest models start from distinct random seeds and train independently. A wide model starts with the trained narrow weights on the diagonal and zeros elsewhere; then every entry trains, with a new optimizer and learning rate schedule.

### Block-Diagonal Coupling

```math
W_{wide} = \begin{bmatrix} W^{(1)} & 0 \\ 0 & W^{(2)} \end{bmatrix}, \qquad b_{wide} = \begin{bmatrix} b^{(1)} \\ b^{(2)} \end{bmatrix}
```

where:
- $W^{(1)}, W^{(2)}$: The same layer in the two narrow models, each half the input and output width of $W_{wide}$.
- Convolutions couple over channels and keep the kernel size; attention query, key and value are coupled separately, then stacked.
- Normalization scales, biases and batch norm running statistics are concatenated.

### Classification Head

```math
W_{head} = \begin{bmatrix} \frac{1}{2} W_{head}^{(1)} & \frac{1}{2} W_{head}^{(2)} \end{bmatrix}, \qquad b_{head} = \frac{b_{head}^{(1)} + b_{head}^{(2)}}{2}
```

where:
- The classes are not doubled, so the wide model starts close to an average of the two narrow models.

### Epoch Allocation

```math
\text{epochs}_i = \frac{\text{epochs}_{target}}{r^i}, \qquad \text{FLOPs}_{total} = \sum_{i=0}^{S} 2^i \thinspace \text{epochs}_i \thinspace \vert D \vert \thinspace 3 \thinspace F_i
```

where:
- $S$: Number of width halvings. $i = 0$ is the target model, and there are $2^i$ models at level $i$.
- $r$: Ratio of wide to narrow epochs, 2 by default.
- $\vert D \vert$: Training images. $F_i$: Forward FLOPs of one model at level $i$; the factor 3 covers forward and backward.

### Cost

- **Compute**: Forward cost is about 4x lower per halving (ResNet-50D: 8.7G, 2.20G, 0.56G, 0.14G FLOPs), so level $i$ costs about $(1/(2r))^i$ of the target model's own training, all its models together.
- **Parameters**: The coupling is parameter-free; the target model has its usual size.
- **Training overhead**: $2^{S+1} - 1$ training runs. The authors run them one after another, so time falls less than FLOPs.

## Training Flow

### Training Flow Steps

1. Halve the width until the narrowest models, and train each from its own random seed.
2. Couple the models in pairs and train the result for twice as many epochs.
3. Repeat until the target width.

### Training Flow Code

```python
def block_diagonal(first, second):  # zeros let the wide model learn links between the two later
    return concat_rows([concat_columns([first, zeros_like(first)]),
                        concat_columns([zeros_like(second), second])])

def couple(first, second):
    wide = empty_model(width=2 * first.width)
    for layer in wide.layers:
        left, right = first[layer.name], second[layer.name]
        if layer.is_head:  # halved, so the two sets of logits are averaged
            layer.weight, layer.bias = concat_columns([left.weight, right.weight]) / 2, (left.bias + right.bias) / 2
        elif layer.is_query_key_value:  # couple each projection separately, then restack
            layer.weight = concat_rows([block_diagonal(*pair) for pair in zip(split3(left.weight), split3(right.weight))])
            layer.bias = concat(interleave(split3(left.bias), split3(right.bias)))  # same row order as the weight
        elif layer.is_linear_or_convolution:  # convolutions couple over the channel axes
            layer.weight, layer.bias = block_diagonal(left.weight, right.weight), concat([left.bias, right.bias])
        else:  # normalization: scales, biases and running statistics are per feature
            layer.copy_per_feature_values(concat, left, right)
    return wide

def train_recursively(width, epochs, halvings_left, ratio=2):
    if halvings_left == 0:
        model = random_model(width, seed=new_seed())  # distinct seeds give different features
    else:
        # Follows the supplement's epoch formula; Algorithm 1 as printed gives ratio 4 at the second level
        first = train_recursively(width // 2, epochs / ratio, halvings_left - 1, ratio)
        second = train_recursively(width // 2, epochs / ratio, halvings_left - 1, ratio)
        model = couple(first, second)
    train(model, epochs, new_optimizer(model), new_schedule_with_warmup(epochs))
    return model
```

## Inference Flow

### Inference Flow Steps

1. Run the final wide model as an ordinary DeiT or ResNet.

### Inference Flow Code

```python
def predict(model, images):
    return model(images).argmax(dim=-1)
```

## Experiments

### List of Experiments

1. Accuracy against training FLOPs on DeiT-Base with 0, 1 and 2 recursive steps (Section 4.1, Figure 2)
2. Ratio of wide to narrow training epochs (Section 4.2, Figure 3)
3. Comparison with growth protocols on ResNet-50D (Section 4.3, Table 1)
4. Comparison with growth protocols on DeiT-Base (Section 4.3, Table 2)
5. Transfer to COCO object detection and instance segmentation (Section 4.4, Table 3)

## Proofs

### List of Proofs

None in the paper.
