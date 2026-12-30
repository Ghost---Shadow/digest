# Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer

## Meta

* **Name**: [OUTRAGEOUSLY LARGE NEURAL NETWORKS: THE SPARSELY-GATED MIXTURE-OF-EXPERTS LAYER](https://arxiv.org/abs/1701.06538)
* **Journal**: ICLR
* **Year**: 2017
* **Authors**: 
  1. Google Brain
  2. Jagiellonian University
* **Code**: Not given in the paper
* **One-liner**: A noisy top-k router runs a few of up to thousands of feedforward experts per input, so capacity grows without the matching compute.
* **Model**: A MoE layer between two LSTM layers (language modeling) or in the encoder and decoder of a shrunk GNMT (translation), up to 131,072 experts and 137B parameters
* **Datasets**: 1 Billion Word benchmark, 100B-word Google News, WMT'14 En→Fr and En→De, Google Production En→Fr, a 12-pair multilingual set
* **Baselines**: LSTM language models, compute-matched dense models, Kneser-Ney 5-gram, GNMT, PBMT, DeepAtt

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Each token runs k experts of n. Flat layers use k=4 (k=2 of 512 for multilingual). Hierarchical layers pick 2 groups, then 2 experts in each.
- **Skipped:** The other n-k experts, whose gates are exactly 0. MoE-4 (4 of 4) skips none.
- **Router gradient:** The task loss reaches only the k kept scores (none if k=1). The importance loss reaches the same k. The load loss reaches all n. The top-k choice itself passes no gradient.

### MoE Layer

$$y = \sum_{i=1}^{n} G(x)_i \thinspace E_i(x), \qquad y_H = \sum_{i} \sum_{j} G^{primary}(x)_i \thinspace G_i(x)_j \thinspace E_{i,j}(x)$$

where:
- $x$: One input. $E_i$: Expert $i$, a feedforward network with one ReLU hidden layer. It runs only if $G(x)_i \neq 0$.
- $y_H$: Hierarchical form, where a primary router picks groups and each group's router $G_i$ picks experts.

### Noisy Top-K Gating

```math
H(x)_i = (x \cdot W_g)_i + \epsilon_i \cdot \text{Softplus}\left((x \cdot W_{noise})_i\right), \qquad G(x) = \text{Softmax}(\text{KeepTopK}(H(x), k))
```

where:
- $W_g$, $W_{noise}$: Router weights, both initialized to zero so that load starts out even.
- $\epsilon_i$: Standard normal noise. KeepTopK sets all but the $k$ largest values to $-\infty$.

### Balancing Losses

```math
L_{importance} = w_{importance} \cdot CV\left(\sum_{x \in X} G(x)\right)^2, \qquad L_{load} = w_{load} \cdot CV\left(\sum_{x \in X} P(x)\right)^2
```

```math
P(x, i) = \Phi\left(\frac{(x \cdot W_g)_i - \text{threshold}_i}{\text{Softplus}((x \cdot W_{noise})_i)}\right)
```

where:
- $CV$: Coefficient of variation over experts. $X$: Batch.
- $P(x, i)$: Probability that expert $i$ is picked if only its noise is redrawn, a smooth stand-in for the example count. $\Phi$ is the normal CDF.
- $\text{threshold}_i$: The $k$-th largest value of $H(x)$, leaving out expert $i$.

### Router Gradient (follows from the gating)

```math
\frac{\partial L_{task}}{\partial H_j} = \left(\frac{\partial L_{task}}{\partial y} \cdot (E_j(x) - y)\right) G(x)_j \quad \text{for kept } j, \text{ else } 0
```

```math
\frac{\partial H_j}{\partial (W_g)_j} = x, \qquad \frac{\partial H_j}{\partial (W_{noise})_j} = \epsilon_j \cdot \text{sigmoid}\left((x \cdot W_{noise})_j\right) x
```

where:
- $(W_g)_j$: Expert $j$'s router weights. A kept expert gains score if its output beats the current mix.
- With $k=1$, $y = E_j(x)$, so the task gradient is zero.

### Cost

- **Compute**: Only $k$ experts per input, whatever $n$ is. The router adds two matrix multiplications of size input width by $n$.
- **Parameters**: Grow linearly with $n$ (about 1M or 2M per expert in most models). A flat router holds 2 × input width × $n$ weights.
- **Communication**: Experts stay on their own devices, so only their inputs and outputs travel. With $d$ devices and batch $b$ each, an expert sees about $kbd/n$ examples.
- **Training overhead**: Synchronous training. The largest runs recompute expert activations in the backward pass and use a slimmed Adam.

## Training Flow

### Training Flow Steps

1. Zero the router weights, and keep one shared copy of each expert across devices.
2. Route with noise, run the kept experts, and add both balancing losses to the task loss.
3. Train router, experts and the rest of the model together by backpropagation (no REINFORCE).

### Training Flow Code

```python
def noisy_top_k_gating(inputs, gate_weights, noise_weights, top_k, training):
    clean_scores = inputs @ gate_weights  # (examples, experts)
    noise_scale = softplus(inputs @ noise_weights)
    noisy_scores = clean_scores
    if training:  # noise helps balance load
        noisy_scores = clean_scores + standard_normal(clean_scores.shape) * noise_scale
    kept = top_k_indices(noisy_scores, top_k)
    # softmax over the kept scores only, so dropped experts get no task gradient
    gates = scatter_into_zeros(kept, softmax(gather(noisy_scores, kept)), clean_scores.shape)
    return gates, clean_scores, noisy_scores, noise_scale

def load_estimate(clean_scores, noisy_scores, noise_scale, top_k):
    # the real example count is discrete; this smooth probability can be differentiated
    threshold = kth_largest_excluding_self(noisy_scores, top_k)
    return normal_cdf((clean_scores - threshold) / noise_scale).sum(dim=0)  # every expert

def squared_coefficient_of_variation(per_expert):
    return variance(per_expert) / mean(per_expert) ** 2

for batch in training_data:
    predictions, gating_records = model(batch, training=True)
    loss = task_loss(predictions, batch)
    for gates, clean_scores, noisy_scores, noise_scale in gating_records:  # one per MoE layer
        importance = gates.sum(dim=0)  # equal total weight per expert
        load = load_estimate(clean_scores, noisy_scores, noise_scale, model.top_k)
        loss += importance_weight * squared_coefficient_of_variation(importance)
        loss += load_weight * squared_coefficient_of_variation(load)  # equal example counts
    loss.backward()  # trains router, experts and, through the router, the layers below
    adam_step(model)
```

## Inference Flow

### Inference Flow Steps

1. Route each position to its top k experts and add up their gated outputs.
2. Some translation models used strictly balanced gating instead (Appendix F): batch-wise masks in training, learned per-expert thresholds at inference.

### Inference Flow Code

```python
def moe_layer(inputs, router, experts, top_k):
    # the paper does not say whether the noise stays on at inference; it is off here
    gates = noisy_top_k_gating(inputs, router.gate_weights, router.noise_weights, top_k, training=False)[0]
    outputs = zeros(inputs.shape[0], experts.output_width)
    for expert_id, expert in enumerate(experts):
        picked = nonzero(gates[:, expert_id])  # skipped experts are never computed
        outputs[picked] += gates[picked, expert_id, None] * expert(inputs[picked])
    return outputs
```

## Experiments

### List of Experiments

1. 1 Billion Word modeling, capacity varied at fixed compute (Section 5.1, Figure 2, Table 7)
2. 1 Billion Word modeling, compute varied at high capacity (Section 5.1, Figure 2, Table 1)
3. Computational efficiency on GPU clusters (Section 5.1, Table 7)
4. 100 billion word Google News modeling up to 131,072 experts (Section 5.2, Figure 3, Table 8)
5. Single language pair translation (Section 5.3, Tables 2-4, Figure 4)
6. Multilingual translation with one model (Section 5.4, Table 5)
7. Importance and load loss weights (Appendix A, Table 6)
8. Contexts that individual experts specialize in (Appendix E, Table 9)

## Proofs

### List of Proofs

* **Derivation**: Closed form of the load probability $P(x, i)$ (Appendix A, Equations 8-9)
