# Grouped Mixture-of-Experts

## Meta

* **Name**: [GROUPED MIXTURE-OF-EXPERTS](https://arxiv.org/abs/2611.36205)
* **Journal**: arXiv
* **Year**: 2026
* **Authors**: 
  1. Meituan (LongCat Team)
* **Code**: Not given in the paper
* **One-liner**: Project each token, split it into groups of dimensions, and give every group its own router and pool of narrow experts.
* **Model**: GMoE-69B (69B total and 3.8B activated parameters, 4 groups), plus smaller models from 3.07B to 37.04B
* **Datasets**: A 5.0T-token pretraining corpus (not named); 13 English, math, code and Chinese benchmarks for evaluation
* **Baselines**: Fine-grained MoE (LongCat-Flash-Lite backbone), LatentMoE, fine-grained MoE with matched parameters

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Every token goes through all $G$ groups, and each group's router picks $k'$ of its own $N'$ experts. In GMoE-69B this is 12 of 384 (256 FFN and 128 zero experts) in each of 4 groups. The sparsity sweep picks 6 of 128 to 2,048 per group. Weights are softmax probabilities over the group's $N'$ experts, not renormalized. Shared experts always run.
- **Skipped:** The other $N' - k'$ experts of every group. No group is skipped.
- **Router gradient:** The task loss reaches all $N'$ scores of a group through its $k'$ weights (the unchosen ones only through the softmax denominator). The routing bias gets no gradient, and the top-k choice passes none. GMoE-69B has no auxiliary loss; the 8-group design ablations add one, which reaches all $N'$ scores.

### Grouped Layer

```math
[z_1; \ldots; z_G] = \text{RMSNorm}(W_{proj} \thinspace x), \qquad \text{GMoE}(x) = W_{merge} \thinspace [y_1; \ldots; y_G] + \sum_{i=1}^{N_s} \text{Shared}_i(x)
```

where:
- $x$: One token, of width $d$. $W_{proj}, W_{merge}$: Both $d \times d$.
- $z_g$: The chunk of group $g$, of width $d/G$. $y_g$: That group's output.

### Per-Group Routing

```math
\tilde{z}_g = \sqrt{G} \thinspace z_g, \qquad S_g = \text{TopK}_j \left( R_g(\tilde{z}_g)_j + b_{g,j}, \thinspace k' \right), \qquad y_g = \sum_{i \in S_g} R_g(\tilde{z}_g)_i \thinspace \text{FFN}_{g,i}(\tilde{z}_g)
```

where:
- $R_g$: Softmax router of group $g$. $b_{g,j}$: Load balancing bias, used only to choose.
- $\text{FFN}_{g,i}$: Expert with input and output width $d/G$ and the usual fine-grained intermediate width.

### Training-Aligned Parameterization

```math
\frac{\text{RMS}(h)}{\text{RMS}(h_{base})} = G^{a+b-1/2}, \qquad \frac{\text{RMS}(\Delta h_W)}{\text{RMS}(\Delta h_{W,base})} \approx G^{a+c-\alpha}, \qquad (a, b, c) = (1/2, 0, 0)
```

where:
- $h = G^a W z_g$: Pre-activation of the router and expert gate and up projections. $\Delta h_W$: Its change from updating $W$.
- $a, b, c$: Exponents of $G$ on the forward scale, initial standard deviation and learning rate. $\alpha \in [1/2, 1]$: Update alignment.
- $W_{merge}$ is also initialized with mean 0 and variance $1/d$.

### Load-Balancing Calibration

```math
L_{aux} = \gamma N' \sum_{g=1}^{G} \sum_{i=1}^{N'} f_i^{(g)} P_i^{(g)}, \qquad \gamma = \frac{\gamma_{base}}{\sqrt{G}}
```

where:
- $f_i^{(g)}$: Fraction of tokens sent to expert $i$. $P_i^{(g)}$: Its mean routing probability.
- The task gradient at a router shrinks by $1/\sqrt{G}$ and the balancing gradient does not, hence the division.

### Cost

- **Compute**: Same routed-expert FFN FLOPs as fine-grained MoE, plus the two projections. Intermediate activations and elementwise SwiGLU work grow $G$ times.
- **Parameters**: Routed experts and routers total the same. The projections add $2d^2$ per layer (GMoE-69B: 69.0B total and 3.8B activated, against 68.8B and 3.6B).
- **Extra overhead**: More groups lower local GPU utilization. One group per GPU makes traffic independent of routing, but each GPU stores twice the expert parameters of the split layout.

## Training Flow

### Training Flow Steps

1. Replace each MoE module of a fine-grained recipe with the grouped layer.
2. Keep its hyperparameters, adding the $\sqrt{G}$ input scale, the merge initialization and the smaller auxiliary coefficient.
3. Train on the language modeling loss, updating each group's routing bias from its expert loads.

### Training Flow Code

```python
def grouped_moe_layer(hidden, layer):  # hidden: (tokens, width)
    projected = rms_norm(layer.input_projection(hidden))  # restores unit scale after projecting
    group_outputs = []
    for chunk, group in zip(projected.chunk(group_count, dim=-1), layer.groups):
        scaled = sqrt(group_count) * chunk  # offsets the smaller fan-in, at start and in updates
        probabilities = softmax(group.router(scaled))  # (tokens, experts in the group)
        chosen = top_k_indices(probabilities + group.bias, selected_count)
        output = zeros_like(scaled)
        for expert_id, expert in enumerate(group.experts):  # zero experts are identity maps
            picked = tokens_that_chose(chosen, expert_id)
            output[picked] += probabilities[picked, expert_id, None] * expert(scaled[picked])
        group_outputs.append(output)
    merged = layer.merge_projection(concatenate(group_outputs, dim=-1))
    return merged + sum(shared(hidden) for shared in layer.shared_experts)

for layer in model.layers:
    normal_(layer.merge_projection.weight, std=1 / sqrt(width))  # keeps variance through the merge
# only the balancing gradient would otherwise stay as strong as before grouping
balance_coefficient = base_coefficient / sqrt(group_count)  # set to 0 in GMoE-69B

for batch in pretraining_data:
    logits, routing = model(batch)  # one record per group per layer
    loss = cross_entropy(logits, next_tokens(batch))
    for record in routing:
        loss += balance_coefficient * expert_count * sum(record.token_fraction * record.mean_probability)
    loss.backward()
    adamw_step(model)
    for group, record in zip(all_groups(model), routing):
        # bias update of Wang et al. (2024), rate 0.01 in the large models
        update_bias_from_loads(group.bias, record.token_fraction)
```

## Inference Flow

### Inference Flow Steps

1. Project, normalize and split each token, then route it separately in every group.
2. Concatenate the group outputs, merge them and add the shared experts.
3. With one group per GPU, an all-to-all sends each chunk out before routing and another brings it back.

### Inference Flow Code

```python
def forward(model, tokens):
    hidden = model.embed(tokens)
    for layer in model.layers:  # simplified: shortcut layer wiring is left out
        hidden = hidden + layer.attention(layer.attention_norm(hidden))
        hidden = hidden + grouped_moe_layer(layer.moe_norm(hidden), layer)  # biases stay fixed
    return model.output(hidden)
```

## Experiments

### List of Experiments

1. Training-alignment ablation (Section 5.1.1, Table 2, Figure 2a)
2. Activation scales under the alignment ablations (Section 5.1.1, Figure 3)
3. Auxiliary loss coefficient recalibration (Section 5.1.1, Figure 2b)
4. Expert load balance against fine-grained MoE (Section 5.1.1, Figure 4)
5. Parameter-matched baselines and projection sharing (Section 5.1.2, Table 3)
6. Sparsity scaling (Section 5.2, Table 4, Figure 5)
7. GMoE-69B against fine-grained MoE (Section 5.3, Table 5, Figure 6)
8. GMoE-69B against LatentMoE (Section 5.3, Table 6)
9. Grouping at matched expert granularity (Section 6.1, Figure 7)
10. Cross-group similarity and routing neighbors (Section 6.2, Tables 7-8)
11. Group count against quality and efficiency (Section 6.3, Figure 8)
12. Expert placement and kernel optimization (Sections 7.1-7.2, Figure 9)
13. End-to-end training efficiency (Section 7.3, Table 9)
14. Update alignment and initialization-only scaling (Appendix A, Figures 10-11, Table 10)
15. Communication volume (Appendix D, Table 11)

## Proofs

### List of Proofs

None in the paper.
