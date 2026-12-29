# ReMoE: Fully Differentiable Mixture-of-Experts with ReLU Routing

## Meta

* **Name**: [REMOE: FULLY DIFFERENTIABLE MIXTURE-OF-EXPERTS WITH RELU ROUTING](https://arxiv.org/abs/2412.14711)
* **Journal**: ICLR
* **Year**: 2025
* **Authors**: 
  1. Tsinghua University
* **Code**: [GitHub Repository](https://github.com/thu-ml/ReMoE)
* **One-liner**: Replace softmax and top-k in the router with a ReLU, so experts switch on and off continuously, and reach the wanted sparsity with an adaptively weighted L1 penalty.
* **Model**: LLaMA-style MoE with 182M, 469M and 978M active parameters, 4 to 128 experts, one active on average
* **Datasets**: The Pile; evaluated on ARC, BoolQ, HellaSwag, LAMBADA, PIQA, RACE
* **Baselines**: Dense, token-choice top-k MoE (dMoE), expert choice, Hash, Lory, SparseMixer-v2

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Every expert whose router output for the token is positive, weighted by that output. Each token-expert pair is decided on its own, so the count varies by token and layer and averages $k$.
- **Skipped:** Every expert whose router score is zero or negative. There is no top-k, no softmax and no competition between experts.
- **Router gradient:** A used pair gets the task loss gradient through its weight, plus the load-balanced L1 push toward zero. A skipped pair gets none from either, since ReLU is flat there. No sampling or straight-through is needed.

### ReLU Router

```math
R(x_t) = \text{ReLU}(x_t W), \qquad y_t = \sum_{e=1}^{E} R(x_t)_e \thinspace \text{FFN}_e(x_t)
```

where:
- $x_t \in \mathbb{R}^{d}$: Token $t$. $W \in \mathbb{R}^{d \times E}$: Router weights of the layer. $E$: Number of experts.
- $R(x_t)_e$: Weight of expert $e$. The weights are non-negative and do not sum to 1.
- Top-k routing is instead $\text{TopK}(\text{Softmax}(x_t W), k)$, which jumps when the chosen set changes. A ReLU output passes through zero as an expert turns on or off.

### Load-Balanced Sparsity Loss

```math
L = L_{lm} + \lambda_i L_{reg}, \qquad
L_{reg} = \frac{1}{LT} \sum_{l=1}^{L} \sum_{t=1}^{T} \sum_{e=1}^{E} f_{l,e} \thinspace R(x^l_t)_e, \qquad
f_{l,e} = \frac{E}{kT} \sum_{t=1}^{T} [R(x^l_t)_e \gt 0]
```

where:
- $L$: Number of layers. $T$: Tokens in the batch. $L_{lm}$: Language model loss.
- $f_{l,e}$: Share of tokens using expert $e$ of layer $l$, relative to the wanted $k/E$. It is not differentiated.
- Each positive router output gets an added gradient of $f_{l,e} \lambda_i / (LT)$, so busy experts are pushed toward zero harder.

### Adaptive Coefficient

```math
\lambda_{i+1} = \lambda_i \cdot \alpha^{\text{sign}((1 - k/E) - S_i)}, \qquad
S_i = 1 - \frac{1}{LTE} \sum_{l=1}^{L} \sum_{t=1}^{T} \sum_{e=1}^{E} [R(x^l_t)_e \gt 0]
```

where:
- $S_i$: Measured sparsity at step $i$. $1 - k/E$: Target sparsity.
- $\alpha = 1.2$ and $\lambda_0 = 10^{-8}$: The penalty grows while too many experts are on and shrinks otherwise.
- A fixed $\lambda$ would not work: ReLU outputs can be arbitrarily small, so routing could collapse toward zero.

### Cost

- **Compute**: $k$ experts per token on average, so statistically the same FLOPs as top-k. Stable-stage throughput is -2.29% to +3.89% relative to top-k (Appendix D).
- **Parameters**: Same as top-k MoE, with a $d \times E$ router ($d \times EG$ when each expert is split into $G$ smaller ones).
- **Warm-up**: Training starts nearly dense, needing more compute and memory for about the first 100 steps. The paper reports about 0.58% time overhead, and suggests smaller micro-batches or activation checkpointing for the memory.

## Training Flow

### Training Flow Steps

1. Swap each FFN for experts with a ReLU router, and start with a tiny $\lambda$.
2. Warm-up: nearly dense, so experts diversify from their random initialization.
3. Sparsifying, then stable: $\lambda$ grows until experts turn off, then sparsity holds at the target while the language model loss keeps falling.

### Training Flow Code

```python
def remoe_layer(tokens, router_weights, experts):
    gates = relu(tokens @ router_weights)
    output = zeros_like(tokens)
    for expert_index, expert in enumerate(experts):
        active = gates[:, expert_index] > 0
        # Skipping is exact: a zero gate adds nothing and passes no gradient
        output[active] += gates[active, expert_index, None] * expert(tokens[active])
    return output, gates

coefficient = 1e-8  # near zero, so training starts almost dense
for batch in loader:
    language_loss, gates_per_layer = model(batch)
    sparsity_loss = 0
    for gates in gates_per_layer:
        # Detached: the load only decides how hard each expert is penalized
        load = (gates > 0).float().mean(dim=0).detach() * num_experts / target_active
        sparsity_loss += (gates * load).sum(dim=-1).mean() / num_layers
    (language_loss + coefficient * sparsity_loss).backward()
    optimizer.step(); optimizer.zero_grad()
    sparsity = mean([(gates <= 0).float().mean() for gates in gates_per_layer])
    # Feedback control, because no fixed coefficient guarantees the compute budget
    coefficient *= 1.2 ** sign((1 - target_active / num_experts) - sparsity)
```

## Inference Flow

### Inference Flow Steps

1. Compute the ReLU router outputs for each token.
2. Run only the experts with a positive output and sum their results with those weights. It stays causal, since each token is routed alone.

### Inference Flow Code

```python
def moe_forward(tokens):
    output, _ = remoe_layer(tokens, router_weights, experts)
    return output
```

## Experiments

### List of Experiments

1. Comparison of routing methods (Section 4.2, Figure 5, Table 2)
2. Scaling in active parameters (Section 4.3, Figure 6a, Table 8)
3. Scaling in expert count (Section 4.3, Figure 6b, Table 9)
4. Scaling in expert granularity (Section 4.3, Figure 6c, Table 10)
5. Sparsity control and the three training stages (Sections 3.3 and 3.5, Figures 3 and 4)
6. Active experts against token frequency (Section 5.1, Figure 7)
7. Load balancing ablation (Section 5.2, Figure 8, Table 11)
8. Domain specialization of experts (Section 5.3, Figures 9 and 11)
9. Routing stability, flip rate and flip count (Appendix A, Figure 10)
10. Sensitivity to the coefficient's start value and multiplier (Appendix B, Tables 3 and 4)
11. Longer training (Appendix C, Table 5)
12. Training time and throughput (Appendix D, Tables 6 and 7)
13. Token specialization of experts (Appendix F, Table 12)
14. Active experts by domain and layer (Appendix G, Figure 12)
15. Top-k MoE with a near-dense warm-up (Appendix H, Figure 13, Tables 13-15)

## Proofs

### List of Proofs

None in the paper.
