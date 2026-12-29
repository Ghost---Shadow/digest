# Arcee Trinity Large Technical Report

## Meta

* **Name**: [ARCEE TRINITY LARGE TECHNICAL REPORT](https://arxiv.org/abs/2602.17004)
* **Journal**: arXiv
* **Year**: 2026
* **Authors**: 
  1. Arcee AI
  2. Prime Intellect
  3. DatologyAI
* **Code**: None given; [model checkpoints](https://huggingface.co/arcee-ai)
* **One-liner**: Route with normalized sigmoid scores and balance experts with a bias that only affects selection; for 256 experts, soften each bias step with tanh and momentum so it can settle (SMEBU).
* **Model**: Trinity Nano (6B total, 1B active), Trinity Mini (26B, 3B), Trinity Large (400B, 13B)
* **Datasets**: DatologyAI mixes: 10T tokens (Nano, Mini), 17T tokens (Large)
* **Baselines**: Sign-based auxiliary-loss-free balancing (used for Nano and Mini)

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Each token's top-K routed experts by sigmoid score plus expert bias (4 of 256 in Large, 8 of 128 in Nano and Mini), weighted by their scores **without** the bias, normalized to sum to 1. Every token also uses 1 shared expert.
- **Skipped:** All other routed experts.
- **Router gradient:** The task loss reaches only the K chosen scores of each token, through their normalized weights. The bias gets no gradient and is moved by a counting rule. In Large, a small sequence-wise balance loss also sends gradient to every token-expert score.

### Sigmoid Routing with Bias

```math
s_{i,t} = \sigma(u_t^T e_i), \qquad
g'_{i,t} = \begin{cases}
s_{i,t} & \text{if } s_{i,t} + b_i \in \text{TopK}(\lbrace s_{j,t} + b_j \rbrace, K_r) \\
0 & \text{otherwise}
\end{cases}, \qquad
g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}
```

```math
h'_t = u_t + \sum_{i=1}^{N_s} \text{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t} \thinspace \text{FFN}^{(r)}_i(u_t)
```

where:
- $u_t$: MoE input of token $t$. $h'_t$: Its output. $e_i$: Router vector of routed expert $i$.
- $b_i$: Expert bias. $N_r$, $N_s$: Routed and shared experts. $K_r$: Routed experts per token.
- Table 2 also lists a route scale (2.826 for Nano and Mini, 2.448 for Large); the report does not say where it enters.

### Bias Updates

Sign-based (Nano, Mini):

```math
b_i \leftarrow b_i + \gamma \cdot \text{sign}(\bar{n} - n_i), \qquad b_i \leftarrow b_i - \frac{1}{N_r} \sum_{j=1}^{N_r} b_j
```

SMEBU (Large):

```math
v_i = \frac{\bar{n} - n_i}{\bar{n}}, \qquad \Delta b_i = \lambda \tanh(\kappa v_i), \qquad \Delta b_i \leftarrow \Delta b_i - \frac{1}{N_r} \sum_{j=1}^{N_r} \Delta b_j
```

```math
m_i \leftarrow \beta m_i + (1 - \beta) \Delta b_i, \qquad b_i \leftarrow b_i + m_i
```

where:
- $n_i$: Tokens routed to expert $i$ in this step. $\bar{n}$: Their mean over experts. $\gamma$: Update speed.
- $v_i$: Relative shortfall, independent of sequence length and batch size.
- $\tanh$: The step shrinks to 0 near balance, whereas sign always steps by the full amount and oscillates.
- $m_i$: Momentum, to damp step-to-step noise. $\lambda = 5 \times 10^{-4}$, $\beta = 0.5$, $\kappa = 2$.

### Sequence-Wise Balance Loss (Large)

```math
\mathcal{L}_{\text{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad
f_i = \frac{N_r}{K_r T} \sum_{t=1}^{T} \mathbf{1}(i \text{ chosen for } t), \qquad
P_i = \frac{1}{T} \sum_{t=1}^{T} \frac{s_{i,t}}{\sum_{j=1}^{N_r} s_{j,t}}
```

where:
- $T$: Sequence length. $\alpha = 10^{-4}$.
- $f_i$: Selection frequency (with the bias), 1 when balanced. A count, so gradient flows only through $P_i$.
- $P_i$: Scores normalized over **all** experts, so skipped experts get gradient too.

### Cost

- **Active per token**: 1 shared and 4 routed experts (Large), 1 shared and 8 routed (Nano, Mini).
- **Parameters and state**: One router vector per routed expert. Untrained state per MoE layer: $N_r$ biases, plus $N_r$ momentum values with SMEBU.
- **Extra compute**: Adding the bias, and an $O(N_r)$ update per layer per step from token counts. The balance loss reuses the router scores.

## Training Flow

### Training Flow Steps

1. Score experts with sigmoid, pick top-K with the bias, and weight outputs without it.
2. Backpropagate the language loss, adding the sequence-wise balance loss for Large.
3. Step the optimizer, then move each bias from the token counts: up if underused, down if overused.

### Training Flow Code

```python
def moe_layer(tokens, router_vectors, expert_bias, routed_experts, shared_expert, top_k):
    scores = sigmoid(tokens @ router_vectors.T)  # tokens x experts
    chosen = top_k_indices(scores + expert_bias, top_k)
    # The bias stays out of the weights: it is for balance, not for how much an expert matters
    gate_weights = normalize_to_sum_one(scores.gather(chosen))
    routed = weighted_sum(routed_experts, chosen, gate_weights, tokens)
    return tokens + shared_expert(tokens) + routed, chosen, scores

def smebu_update(expert_bias, momentum, tokens_per_expert, speed=5e-4, beta=0.5, sharpness=2.0):
    mean_load = tokens_per_expert.mean()
    shortfall = (mean_load - tokens_per_expert) / mean_load  # a ratio, so batch size does not matter
    step = speed * tanh(sharpness * shortfall)  # vanishes near balance, so the bias can settle
    step -= step.mean()
    momentum = beta * momentum + (1 - beta) * step  # smooths noisy counts
    return expert_bias + momentum, momentum

for batch in training_data:
    loss, routing = model(batch)
    if model_is_large:  # balance within each sequence, which batch-level counts cannot see
        for chosen, scores in routing.per_layer_and_sequence():
            loss += 1e-4 * balance_loss(selection_frequency(chosen), mean_normalized(scores))
    loss.backward()
    optimizer.step()
    for layer in model.moe_layers:  # outside backpropagation
        if model_is_large:
            layer.bias, layer.momentum = smebu_update(layer.bias, layer.momentum, layer.token_counts)
        else:
            layer.bias += bias_speed * sign(layer.token_counts.mean() - layer.token_counts)
            layer.bias -= layer.bias.mean()
```

## Inference Flow

### Inference Flow Steps

1. Route with the same rule and the learned biases; there are no losses or bias updates.

### Inference Flow Code

```python
output, _, _ = moe_layer(tokens, layer.router_vectors, layer.bias,  # bias as left by training
                         layer.routed_experts, layer.shared_expert, layer.top_k)
```

## Experiments

### List of Experiments

1. Preliminary test of a linear, unclamped bias update (Section 2.3)
2. Small-scale trial of SMEBU before the Large run adopted it (Section 6)
3. Expert collapse in Trinity Large and six fixes applied together, without ablations (Section 6, MaxVio in Eq. 42)
4. Inference throughput of the three models (Section 5.2, Figure 4)

## Proofs

### List of Proofs

None in the paper.
