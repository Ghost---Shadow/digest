# Slimmable Neural Networks

## Meta

* **Name**: [SLIMMABLE NEURAL NETWORKS](https://arxiv.org/abs/1812.08928)
* **Journal**: ICLR
* **Year**: 2019
* **Authors**: 
  1. University of Illinois at Urbana-Champaign
  2. Snap Inc.
  3. ByteDance Inc.
* **Code**: [GitHub Repository](https://github.com/JiahuiYu/slimmable_networks)
* **One-liner**: One set of weights that runs at several widths, with separate batch normalization for each width.
* **Model**: Slimmable MobileNet v1, MobileNet v2, ShuffleNet and ResNet-50
* **Datasets**: ImageNet, COCO 2017
* **Baselines**: Networks trained individually at each width; naive training with shared batch normalization; incremental training

## Formulas

### Weight Matrix

![Which weights the model uses](weight_matrix.png)

- **Used:** At width $k$, every layer keeps its first $k$ fraction of channels (Figure 1), so a weight matrix uses the top-left block: the first $k$ of its output rows and input columns. The blocks of the widths are nested.
- **Unused:** All rows and columns of the channels above $k$. Nothing is added to or removed from the shared matrix, and only batch normalization is added, one copy per width.
- **Training:** All widths run in every step and their gradients are summed, so a weight gets gradient from every width whose block contains it. The shared weights and each width's batch normalization are initialised and trained together from the start.

### Width-k Layer (follows from Section 1 and Figure 1)

$$
y_k = W[0 : k C_{out}, \thinspace 0 : k C_{in}] \thinspace x_k
$$

where:
- $W$: The layer's full weight matrix (or convolution), with $C_{out}$ output and $C_{in}$ input channels.
- $k$: Width, one of a predefined list such as 0.25, 0.5, 0.75 and 1.0. The network input and the class outputs keep their size.

### Switchable Batch Normalization

$$
y' = \gamma_k \frac{y - \mu_k}{\sqrt{\sigma_k^2 + \epsilon}} + \beta_k
$$

where:
- $\mu_k$, $\sigma_k^2$: Mean and variance, from the mini-batch in training and a moving average in testing, kept separately for each width. A channel sums a different number of inputs at each width, so shared averages are wrong for all of them.
- $\gamma_k$, $\beta_k$: Learned scale and bias, also private because they cost nothing after merging: $\gamma' = \gamma / \sqrt{\sigma^2 + \epsilon}$ and $\beta' = \beta - \gamma' \mu$.

### Training Loss

$$
L = \sum_{k \in K} L_{task}(M_k(x), y)
$$

where:
- $K$: The list of widths. $M_k$: The sub-network at width $k$. The sum is unweighted.

### Cost

- **Compute**: A chosen width costs the same as an individual network of that width.
- **Parameters**: The full network's weights plus the extra batch normalization copies. Batch normalization is under 1% of the full model (Table 2).
- **Training**: Each step runs every width once. For MobileNet v1 at 4 widths, the FLOPs in Table 3 add up to about 1.9 times the full width alone.

## Training Flow

### Training Flow Steps

1. Build the shared convolutions and fully connected layers, with one batch normalization per width.
2. For each mini-batch, run every width, accumulate the gradients, then update once.
3. For COCO, pretrain on ImageNet, fix the batch normalization averages, then fine-tune the same way with a shared detection head.

### Training Flow Code

```python
widths = [0.25, 0.5, 0.75, 1.0]

def slim_layer(features, layer, width, output_count):
    input_count = features.shape[1]  # already narrowed by the layer before
    outputs = convolve(features, layer.weights[:output_count, :input_count])
    return layer.batch_norms[width](outputs)  # private: statistics change with the input count

for images, labels in training_data:
    optimizer.zero_grad()
    for width in widths:  # every width in every step, so the shared weights serve all of them
        logits = model(images, width)
        cross_entropy(logits, labels).backward()  # one width at a time to save memory
    optimizer.step()
```

## Inference Flow

### Inference Flow Steps

1. Pick a width from on-device benchmarks and the current resource limit.
2. Slice the weights and load that width's batch normalization, which can be merged into the convolutions on the fly.
3. Run it as an ordinary network.

### Inference Flow Code

```python
def switch_width(model, width):
    for layer in model.layers:
        rows, columns = active_counts(layer, width)
        scale, bias = merge_batch_norm(layer.batch_norms[width])  # fusing is cheap enough at runtime
        layer.active_weights = scale[:, None] * layer.weights[:rows, :columns]
        layer.active_bias = bias
```

## Experiments

### List of Experiments

1. Incremental training from MobileNet v2 0.35x to 0.5x (Section 3.1)
2. Share of parameters in batch normalization (Section 3.2, Table 2)
3. Naive training against switchable batch normalization (Section 4.1, Figure 2)
4. ImageNet: slimmable against individual networks (Section 4.1, Table 3)
5. Eight widths against four (Section 4.2, Table 4)
6. COCO detection, instance segmentation and keypoints (Section 4.3, Table 5)
7. Top-activated images of one channel across widths (Section 5, Figure 3)
8. Batch normalization values across widths (Section 5, Figure 4)
9. Private against shared scale and bias (Appendix C, Table 6)

## Proofs

### List of Proofs

None in the paper.
