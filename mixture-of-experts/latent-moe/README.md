# LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts

## Meta

* **Name**: [LATENTMOE: TOWARD OPTIMAL ACCURACY PER FLOP AND PARAMETER IN MIXTURE OF EXPERTS](https://arxiv.org/abs/2601.18089)
* **Journal**: arXiv
* **Year**: 2026
* **Authors**: 
  1. NVIDIA
* **Code**: None given
* **One-liner**: Run the routed experts in a shared low-dimensional space, and spend the savings on more experts and a larger top-k.
* **Model**: 16B total (2B active) and 95B total (8B active) Transformers, 73B total (8B active) hybrid Mamba-Attention; used in Nemotron-3 Super and Ultra
* **Datasets**: Pretraining corpus not named; evaluated on MMLU Pro, MMLU, HumanEval, MBPP, GSM8K, MATH-500, RACE, ARC-Challenge, HellaSwag, Winogrande
* **Baselines**: Standard MoE with routed and shared experts

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Each token runs the top $K'$ of $N'$ routed experts in latent space, each output weighted by its softmax probability (over all $N'$, not renormalized). It also runs all $S$ shared experts, at full width and unweighted.
- **Skipped:** The other $N' - K'$ routed experts are not run and add nothing.
- **Router gradient:** The task loss enters the router only through the probabilities of the $K'$ used cells; the softmax spreads it to the other logits, without any information about their outputs. The 8B active models add a load balancing loss (coefficient $10^{-4}$) and use auxiliary-loss-free balancing (Wang et al., 2024), a bias that is not trained by gradient and whose rule the paper does not restate.

### LatentMoE Layer

$$
y = W_{\uparrow} \left( \sum_{i \in \mathcal{T}} p_i \thinspace E_i(W_{\downarrow} x; \ell) \right) + \sum_{j=N'+1}^{N'+S} E_j(x; d)
$$

where:
- $x$: One token of width $d$. $\ell$: Latent width, smaller than $d$.
- $W_{\downarrow} \in \mathbb{R}^{\ell \times d}$, $W_{\uparrow} \in \mathbb{R}^{d \times \ell}$: Learned projections, shared by all routed experts.
- $E_i(\cdot ; \ell)$: Routed expert with matrices of size $m \times \ell$ and $\ell \times m$. The intermediate width $m$ is **not** reduced.
- $E_j(\cdot ; d)$: Shared expert in the original space.

### Routing Weights

$$
p = \text{Softmax}(W_r \thinspace x), \qquad \mathcal{T} = \text{top-}K' \text{ indices of } p
$$

where:
- $W_r \in \mathbb{R}^{N' \times d}$: Router weights. The router reads the original token, not the latent one.
- $p_i$: Weight of routed expert $i$.

### Scaling Experts and Top-k

$$
\alpha = \frac{d}{\ell}, \qquad N' = \alpha N, \qquad
\binom{\alpha N}{\alpha K} \ge \binom{N}{K}^{\alpha}
$$

where:
- $N, K$: Routed experts and active experts of the standard MoE being replaced.
- **LatentMoE-acc** (recommended): $K' = \alpha K$, more accuracy at about the same inference cost.
- **LatentMoE-eff**: $K' = K$, about the same accuracy at lower cost.
- The inequality counts the possible expert combinations per token, the paper's reason to scale both.

### Cost

- **Routed expert compute**: Each expert is $\alpha$ times smaller. So acc matches the standard MoE, and eff is $\alpha$ times cheaper.
- **All-to-all and weight loading**: eff divides both by $\alpha$, since tokens travel at width $\ell$ and experts are smaller. acc keeps both at the standard level (Table 1).
- **Parameters**: The routed experts keep the same total, with $\alpha$ times as many, each $\alpha$ times smaller.
- **Extra overhead**: Two projections of $d \ell$ weights each, and a router $\alpha$ times larger ($\alpha N d$ instead of $N d$).
- **Serving**: acc measured within about 6% of standard MoE throughput at high concurrency (Table 5).

## Training Flow

### Training Flow Steps

1. Take a standard MoE design ($d$, $m$, $N$, $K$, $S$) and set $\alpha = 4$ (higher ratios lost quality).
2. Set $\ell = d / \alpha$, $N' = \alpha N$, and $K' = \alpha K$ (acc) or $K' = K$ (eff).
3. Pretrain end to end with the baseline's hyperparameters.

### Training Flow Code

```python
def latent_moe_layer(token, router, down_projection, up_projection,
                     routed_experts, shared_experts, active_experts):
    # Full width: the router is not what limits memory bandwidth or communication
    router_probs = softmax(router @ token)
    # Discrete choice with no gradient of its own (8B active models also balance it with a bias)
    chosen = top_k_indices(router_probs, active_experts)
    latent = down_projection @ token        # only this smaller vector is sent to the expert devices
    # Multiplying by the probability is the only path from the task loss to the router
    latent_sum = sum(router_probs[i] * routed_experts[i](latent) for i in chosen)
    return up_projection @ latent_sum + sum(expert(token) for expert in shared_experts), router_probs

compression = 4
latent_width = hidden_width // compression
routed_experts = [expert(width=latent_width, inner=inner_width) for _ in range(compression * base_experts)]
active_experts = compression * base_active   # "acc"; use base_active for "eff"

for batch in pretraining_batches:
    logits, all_router_probs = model(batch)
    loss = next_token_loss(logits, batch)
    loss += 1e-4 * load_balancing_loss(all_router_probs)   # coefficient used by the 8B active models
    loss.backward()
    optimizer.step()
```

## Inference Flow

### Inference Flow Steps

1. Route on the full-width token and project it down.
2. Send the latent token to the devices holding its chosen experts, and combine their weighted outputs.
3. Project up and add the shared experts.

### Inference Flow Code

```python
def serve_latent_moe_layer(tokens):
    router_probs = softmax(tokens @ router.T)
    chosen = top_k_indices(router_probs, active_experts)
    latents = tokens @ down_projection.T
    # Both all-to-all steps carry latent vectors, so their volume does not grow with the hidden width
    received = all_to_all_dispatch(latents, chosen)
    expert_outputs = run_local_experts(received)
    latent_sum = all_to_all_combine(expert_outputs, weights=router_probs, chosen=chosen)
    # Shared experts run locally at full width, so they need no dispatch
    return latent_sum @ up_projection.T + sum(expert(tokens) for expert in shared_experts)
```

## Experiments

### List of Experiments

1. Roofline analysis of the memory bandwidth bottleneck (Section 2.1, Figure 2)
2. Communication to compute time estimate (Section 2.2)
3. Compression ratio sweep (Section 4.1, Figure 3)
4. Compression with and without more experts (Section 4.1, Figure 4)
5. eff and acc against the baseline at 16B (Section 4.1, Figure 5)
6. Validation loss at 95B (Section 4.2, Figure 6)
7. Downstream accuracy at 95B and 300B tokens (Section 4.2, Table 3)
8. Downstream accuracy of hybrid Mamba-Attention models at 1T tokens (Section 4.2, Table 4)
9. Measured serving throughput (Section 4.3, Table 5)
10. Projected throughput-latency frontiers at trillion-parameter scale (Section 4.3.1, Figure 7)

## Proofs

### List of Proofs

None in the paper.
