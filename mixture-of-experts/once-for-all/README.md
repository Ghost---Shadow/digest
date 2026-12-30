# Once-for-All: Train One Network and Specialize It for Efficient Deployment

## Meta

* **Name**: [ONCE-FOR-ALL: TRAIN ONE NETWORK AND SPECIALIZE IT FOR EFFICIENT DEPLOYMENT](https://arxiv.org/abs/1908.09791)
* **Journal**: ICLR
* **Year**: 2020
* **Authors**: 
  1. Massachusetts Institute of Technology
  2. MIT-IBM Watson AI Lab
* **Code**: [GitHub Repository](https://github.com/mit-han-lab/once-for-all)
* **One-liner**: Train one large CNN whose nested sub-networks vary in depth, width, kernel size and resolution, then search it for each device without retraining.
* **Model**: Once-for-all (OFA) network in the MobileNetV3 search space (and the ProxylessNAS space for some hardware)
* **Datasets**: ImageNet
* **Baselines**: MobileNetV2, MobileNetV3, EfficientNet, NASNet-A, DARTS, MnasNet, FBNet, ProxylessNAS, SinglePathNAS, AutoSlim, Slimmable Nets

## Formulas

### Weight Matrix

![Which weights the model uses](weight_matrix.png)

- **Used:** Each layer picks an expansion ratio of 3, 4 or 6 and a kernel of 3x3, 5x5 or 7x7. Ratio $w$ uses the first $w/6$ of the expanded channels after sorting by importance. Kernel 7x7 uses all 49 weights, 5x5 the central 25 and 3x3 the central 9, after transformation. Each unit runs its first 2, 3 or 4 layers.
- **Unused:** The less important channels, the kernel border and the last layers of a unit. Two matrices per layer (25x25 and 9x9) are added to transform the small kernels.
- **Training:** The full network trains first from scratch. Later stages fine-tune it on sampled sub-networks, so shared weights get gradient whenever a sampled sub-network contains them. Nothing is frozen.

### Training Objective

$$
\min_{W_o} \sum_{arch_i} L_{val}\big(C(W_o, arch_i)\big)
$$

where:
- $W_o$: Weights of the once-for-all network. $C(W_o, arch_i)$: The part of them that forms the sub-network with configuration $arch_i$.

### Kernel Transformation (Section 3.3, Figure 5)

$$
K_5 = T_{25} \cdot \text{center}_5(K_7), \qquad K_3 = T_9 \cdot \text{center}_3(K_5)
$$

where:
- $K_7$: One channel's depthwise kernel, flattened. $\text{center}_n$: Its central $n \times n$ weights.
- $T_{25}$, $T_9$: Learned matrices, one pair per layer, shared by its channels. A small kernel used alone may need other values than the middle of a large one.

### Channel Importance

$$
importance_c = \Vert W_c \Vert_1
$$

where:
- $W_c$: Weights of channel $c$. Channels are sorted before the width shrinks, so narrow layers start from the most important ones.

### Cost

- **Compute**: A chosen sub-network runs as an ordinary CNN of its size.
- **Parameters**: 7.7M store more than $10^{19}$ sub-networks. The transforms add 706 per layer.
- **Training**: About 1,200 V100 GPU hours, paid once. Collecting the accuracy predictor's data takes 40 GPU hours. Optional fine-tuning of a chosen sub-network costs 25 or 75 epochs per deployment.

## Training Flow

### Training Flow Steps

1. Train the largest network (depth 4, ratio 6, kernel 7) for 180 epochs.
2. Progressive shrinking: add smaller kernels, then smaller depths, then smaller widths, fine-tuning after each addition. Larger choices stay in the sampling space.
3. Sample the image size (128 to 224 in steps of 4) for every batch, in all stages.
4. After step 1, add distillation from the largest network to the loss on the real labels.

### Training Flow Code

```python
def inverted_bottleneck(features, layer, expand_ratio, kernel_size):
    width = expand_ratio * features.shape[1]  # channels are sorted, so a prefix is the best subset
    kernels = layer.depthwise_kernels[:width]  # 7x7
    if kernel_size <= 5: kernels = transform(center(kernels, 5), layer.matrix_25)
    if kernel_size == 3: kernels = transform(center(kernels, 3), layer.matrix_9)
    hidden = convolve(features, layer.expand_weights[:width])
    return convolve(depthwise_convolve(hidden, kernels), layer.project_weights[:, :width])

train_on_labels(model, largest_config, epochs=180)
teacher = copy_of(model)  # the largest network supplies the soft labels
# (kernels, depths, ratios, epochs, sub_networks_per_step)
stages = [([3, 5, 7], [4], [6], 125, 1),
          ([3, 5, 7], [3, 4], [6], 25, 2), ([3, 5, 7], [2, 3, 4], [6], 125, 2),
          ([3, 5, 7], [2, 3, 4], [4, 6], 25, 4), ([3, 5, 7], [2, 3, 4], [3, 4, 6], 125, 4)]
for kernels, depths, ratios, epochs, sample_count in stages:
    if new_width_added(ratios):
        sort_channels_by_l1_norm(model)  # keeps the important channels in every narrower prefix
    for images, labels in loader(epochs, random_resolution_per_batch=True):
        for config in sample_configs(kernels, depths, ratios, sample_count):
            logits = model.sub_network(config)(images)  # each unit runs its first config.depth layers
            loss = label_loss(logits, labels) + distillation_loss(logits, teacher(images))
            loss.backward()  # gradients add up over the sampled sub-networks
        optimizer_step()
```

## Inference Flow

### Inference Flow Steps

1. Train an accuracy predictor on 16K random sub-networks, scored on 10K images held out from training.
2. For each device, build a latency lookup table and run evolutionary search under its latency limit.
3. Extract the chosen sub-network, optionally fine-tune it, and use it.

### Inference Flow Code

```python
samples = [(config, evaluate(model.sub_network(config), heldout_images))
           for config in random_configs(16_000)]
accuracy_predictor = fit_three_layer_network(samples)  # done once for all devices

def specialize(device, latency_limit):
    latency_table = build_latency_table(device)
    best_config = evolutionary_search(
        score=accuracy_predictor,  # predictions replace measuring, so a new device is cheap
        allowed=lambda config: latency_table.predict(config) <= latency_limit)
    return model.sub_network(best_config)
```

## Experiments

### List of Experiments

1. Sub-network accuracy with and without progressive shrinking (Section 4.1, Figure 7)
2. Accuracy, latency and design cost against NAS methods on Pixel1 (Section 4.2, Table 1, Figure 8)
3. Trade-offs under MACs and latency limits, against training from scratch (Section 4.2, Figure 9)
4. Six mobile devices against MobileNetV3 (Section 4.2, Figure 10)
5. GPUs, CPU, mobile GPU and FPGAs (Section 4.2, Figure 11)
6. Arithmetic intensity and roofline on FPGAs (Section 4.2, Figures 12-13)
7. Architectures chosen for different hardware (Figure 14)
8. Accuracy predictor error against the selected sub-network's accuracy (Appendix A, Figure 15)

## Proofs

### List of Proofs

None in the paper.
