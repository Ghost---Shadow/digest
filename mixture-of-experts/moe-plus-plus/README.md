# MoE++: Accelerating Mixture-of-Experts Methods with Zero-Computation Experts

## Meta

* **Name**: [MOE++: ACCELERATING MIXTURE-OF-EXPERTS METHODS WITH ZERO-COMPUTATION EXPERTS](https://arxiv.org/abs/2410.07348)
* **Journal**: ICLR
* **Year**: 2025
* **Authors**: 
  1. Peking University
  2. Peng Cheng Laboratory
  3. Kunlun 2050 Research and Skywork AI
* **Code**: [GitHub Repository](https://github.com/SkyworkAI/MoE-plus-plus)
* **One-liner**: Put experts that cost almost nothing (output zero, copy the input, or mix in a learned vector) into the same top-k as the FFN experts, so each token buys only the compute it needs.
* **Model**: MoE++ at 0.6B, 1B, 2B and 7B, trained from scratch
* **Datasets**: RedPajama, Dolma and the Pile
* **Baselines**: Vanilla MoE of the same size; dense models and other MoEs (OpenMoE, LLaMA-MoE)

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Each token's 2 highest-scoring experts among FFN and zero-computation experts together, weighted by softmax probabilities over all of them. A token therefore runs 0, 1 or 2 FFNs.
- **Skipped:** All other experts and, during pretraining, choices beyond an expert's capacity.
- **Router gradient:** The task loss reaches all scores of a token through the 2 used weights and the softmax denominator. A zero expert's weight multiplies 0, so nothing flows through that weight itself. The balance loss reaches all scores through the mean probabilities. No Gumbel noise or straight-through for the top-2 choice.

### Gate and Pathway-Aware Router

```math
y = \sum_{i \in \text{Topk}(G(x^j))} g_i \thinspace E_i(x^j), \qquad g = \text{softmax}(G(x^j)), \qquad
G(x^j) = \begin{cases}
W^j x^j & \text{if } j = 1 \\
W^j x^j + W_g^j \thinspace G(x^{j-1}) & \text{if } j \gt 1
\end{cases}
```

where:
- $x^j$: One token entering layer $j$. $N = N_{FFN} + N_{ZC}$: FFN plus zero-computation experts. $k = 2$.
- $W^j$: Router weights, $N$ by hidden size.
- $W_g^j$: $N$ by $N$ matrix that adds the previous layer's scores (gating residual), for stable routing. By this formula, gradient also flows into earlier layers' routers; the paper mentions no detach.

### Zero-Computation Experts

```math
E_{zero}(x) = 0, \qquad E_{copy}(x) = x, \qquad E_{const}(x) = \alpha_1 x + \alpha_2 v, \qquad [\alpha_1, \alpha_2] = \text{softmax}(W_c x)
```

where:
- $v$: Trainable vector. $W_c$: Trainable matrix, 2 by hidden size, setting how much of $x$ to replace.
- Zero with one FFN expert acts as top-1. Zero with copy skips the layer.

### Heterogeneous Load Balance Loss

```math
L = L_{CE} + \beta L_b, \qquad L_b = \sum_{i=1}^{N} \eta_i f_i P_i, \qquad \eta_i = \begin{cases} 1 & \text{FFN expert} \\ \tau & \text{zero-computation expert} \end{cases}
```

where:
- $f_i$: Fraction of tokens that select expert $i$, a count. $P_i$: Mean softmax probability of expert $i$ over the tokens, which carries the gradient.
- $\tau$: Smaller sends more tokens to zero-computation experts. Default 0.75. $\beta = 0.01$.

### Expert Capacity

```math
C_i = \begin{cases} \gamma \dfrac{\tau T}{\tau N_{FFN} + N_{ZC}} & \text{FFN expert} \\ \gamma \dfrac{T}{\tau N_{FFN} + N_{ZC}} & \text{zero-computation expert} \end{cases}
```

where:
- $T$: Number of tokens. $\gamma = 1.1$: Capacity factor. Unused capacity is padded, and overflow tokens pass straight to the next block.
- As printed there is no factor of $k$, although each token makes 2 choices.

### Cost

- **FFN compute**: The paper states $\tau N_{FFN} / (\tau N_{FFN} + N_{ZC})$ of a vanilla MoE, which is 0.75 for 16 FFN and 4 zero-computation experts at $\tau = 0.75$.
- **Throughput**: 1.1 to 2.1 times the expert forward throughput of a vanilla MoE of the same size.
- **Extra parameters**: Small. Per layer, $W_g$, a few more router rows, and $v$ and $W_c$ for constant experts.
- **Deployment**: All zero-computation experts sit on every GPU, so they need no token exchange and cause no load imbalance across GPUs.

## Training Flow

### Training Flow Steps

1. Replace every FFN with an MoE++ layer: 8+4, 16+4 or 32+8 (FFN plus zero-computation) experts, top-2.
2. In each layer add the previous scores, apply softmax, take the top 2 and enforce capacity.
3. Train from scratch on cross entropy plus the balance loss, for 100B tokens (1T for the 7B model compared with other LLMs).

### Training Flow Code

```python
zero_expert = zeros_like
copy_expert = lambda tokens: tokens

def constant_expert(tokens):  # keeps part of the token, since full replacement would lose the input
    keep, replace = softmax(mix_weights(tokens)).unbind(-1)
    return keep[:, None] * tokens + replace[:, None] * learned_vector

def moe_plus_plus_layer(tokens, previous_scores, layer, training):
    scores = layer.router(tokens)
    if previous_scores is not None:  # not the first layer
        scores = scores + layer.residual_transform(previous_scores)  # for stable routing
    probabilities = softmax(scores)  # FFN and zero-computation experts compete together
    chosen = top_k_indices(probabilities, 2)
    if training:
        chosen = drop_over_capacity(chosen, layer.capacities)
    outputs = zeros_like(tokens)
    for expert_id, expert in enumerate(layer.experts):
        picked = tokens_that_chose(chosen, expert_id)
        outputs[picked] += probabilities[picked, expert_id, None] * expert(tokens[picked])
    return outputs, scores, probabilities, chosen

def balance_loss(probabilities, chosen, is_zero_computation, tau=0.75):
    selection_fraction = one_hot(chosen, expert_count).sum(dim=1).mean(dim=0)  # a count, no gradient
    mean_probability = probabilities.mean(dim=0)
    type_weight = where(is_zero_computation, tau, 1.0)  # a weaker penalty lets cheap experts take more
    return sum(type_weight * selection_fraction * mean_probability)

for batch in pretraining_data:
    logits, router_records = model(batch, training=True)  # scores are handed layer to layer
    loss = cross_entropy(logits, next_tokens(batch))
    # The paper does not say how the layers' balance losses are combined
    loss += 0.01 * combine_layers(balance_loss, router_records)
    loss.backward()
    clipped_adamw_step(model, max_gradient_norm=1.0)
```

## Inference Flow

### Inference Flow Steps

1. Route each token as in training, carrying the router scores from layer to layer. The paper applies capacity to pretraining only.
2. Send to other GPUs only the tokens that chose FFN experts; run zero-computation experts locally.

### Inference Flow Code

```python
def forward(model, tokens):
    hidden, previous_scores = model.embed(tokens), None
    for layer in model.layers:
        hidden = hidden + layer.attention(layer.attention_norm(hidden))
        outputs, previous_scores, *_ = moe_plus_plus_layer(
            layer.moe_norm(hidden), previous_scores, layer, training=False)
        hidden = hidden + outputs
    return model.output_head(model.final_norm(hidden))
```

## Experiments

### List of Experiments

1. MoE++ against vanilla MoE from 0.6B to 7B, with expert forward time (Section 4.2, Table 3)
2. Comparison with LLMs of equivalent activated parameters (Section 4.2, Table 4)
3. Effect of the allocation parameter tau (Section 4.3, Table 3)
4. Ablation of the zero, copy and constant experts (Section 4.3, Table 5)
5. Ablation of the gating residuals (Section 4.3, Table 6)
6. Number of constant experts (Section 4.3, Figure 3)
7. Expert load by task and layer (Section 4.4, Figure 4; Appendix D, Figures A-E)
8. Number of FFN experts used per token (Section 4.4, Figure 5)
9. Routing scores with and without gating residuals (Section 4.4, Figure 6)

## Proofs

### List of Proofs

None in the paper.
