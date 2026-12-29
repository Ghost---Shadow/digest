# Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts

## Meta

* **Name**: [AUXILIARY-LOSS-FREE LOAD BALANCING STRATEGY FOR MIXTURE-OF-EXPERTS](https://arxiv.org/abs/2408.15664)
* **Journal**: arXiv
* **Year**: 2024
* **Authors**: 
  1. DeepSeek-AI
  2. Peking University
* **Code**: None given in the paper
* **One-liner**: Balance expert load with a per-expert bias that only affects which experts are picked and is nudged after each step, instead of with an auxiliary loss.
* **Model**: 1B and 3B DeepSeekMoE models trained from scratch; used in [DeepSeek-V3](https://arxiv.org/abs/2412.19437)
* **Datasets**: DeepSeek's multilingual corpus (100B tokens for 1B, 200B for 3B)
* **Baselines**: Auxiliary-loss balancing; Expert Choice is analyzed for leakage but not compared

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Every shared expert, plus each token's top-K routed experts ranked by score plus bias. The output weight is the score without the bias.
- **Skipped:** All other routed experts, even one with a higher score than a chosen expert if its bias is low enough.
- **Router gradient:** Only the task loss, through the scores of used routed experts. With the sigmoid gate (main results), skipped scores get none; with the softmax gate (Appendix C), the denominator carries it to every routed logit. Balancing adds no gradient: the bias moves by a fixed step after each batch.

### Biased Top-K Routing

```math
g_{i,t} = \begin{cases}
s_{i,t} & \text{if } s_{i,t} + b_i \in \text{Topk}(\lbrace s_{j,t} + b_j \mid 1 \le j \le N \rbrace, K) \\
0 & \text{otherwise}
\end{cases}, \qquad s_{i,t} = G(u_t^T e_i)
```

where:
- $u_t$: Input of token $t$. $e_i$: Centroid of routed expert $i$.
- $G$: Gating function, sigmoid in the main experiments.
- $b_i$: Bias of expert $i$, starting at 0. $N, K$: Routed and active routed experts.

### Bias Update

$$
b_i \leftarrow b_i + u \cdot \text{sign}(\overline{c_i} - c_i)
$$

where:
- $c_i$: Tokens assigned to expert $i$ in the last batch. $\overline{c_i}$: Average over experts.
- $u$: Update rate (not the token input $u_t$), 0.001 in the main experiments.
- With the softmax gate the paper drops the sign and steps in proportion to the error.

### Auxiliary Loss It Replaces

$$
L_{\text{Balance}} = \alpha \sum_{i=1}^{N} f_i P_i, \qquad f_i = \frac{N}{KT} \sum_{t=1}^{T} \mathbb{1}(t \text{ selects } i), \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} s_{i,t}
$$

where:
- $f_i$: Fraction of load on expert $i$, 1 when balanced. $P_i$: Its mean score over $T$ tokens.
- $\alpha$: Strength. Too small leaves load uneven; too large interferes with language modeling.

### In DeepSeek-V3

DeepSeek-V3 uses the bias with sigmoid scores, renormalizes the chosen scores, and **keeps a very small auxiliary loss per sequence**, $L_{\text{Bal}} = \alpha \sum_i f_i P_i$, against extreme imbalance within one sequence:

$$
g_{i,t} = \frac{g'_{i,t}}{\sum_{j} g'_{j,t}}, \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} \frac{s_{i,t}}{\sum_{j} s_{j,t}}
$$

where:
- $g'$: The gate from biased top-K above. The sum in $P_i$ is over all routed experts, so this loss reaches every token-expert cell. As printed, $f_i$ counts top-K on $s$ without the bias.
- Setup: 1 shared and 256 routed experts, 8 active, in all but the first 3 layers. $\alpha = 0.0001$.
- Bias step (called $\gamma$ there): 0.001 for the first 14.3T tokens, 0 for the last 500B.
- Node limit: each token goes to at most 4 nodes, chosen by the sum of their highest affinity scores.

### Cost

- **Compute**: Standard top-K plus adding a bias before selection, and per batch a token count and one update per expert.
- **Parameters**: One bias per routed expert in each MoE layer, not trained by gradient.
- **Removed**: The balance loss and its gradient (DeepSeek-V3 keeps a small one).
- **Balance**: Steered from past batches, so no batch is guaranteed to be even.

## Training Flow

### Training Flow Steps

1. Set every bias to 0.
2. Train each batch on the language modeling loss, picking experts by biased score.
3. Raise the bias of underloaded experts and lower that of overloaded ones.

### Training Flow Code

```python
for layer in moe_layers:
    layer.expert_bias = zeros(routed_count)

def moe_layer(layer, hidden):  # one token
    scores = sigmoid(layer.expert_centroids @ hidden)
    # The bias only decides who is picked: in the weight it would distort the layer's output
    chosen = top_k_indices(scores + layer.expert_bias, active_routed)
    layer.token_counts[chosen] += 1
    shared_output = sum(expert(hidden) for expert in layer.shared_experts)
    return hidden + shared_output + sum(scores[i] * layer.routed_experts[i](hidden) for i in chosen)

for batch in corpus:
    for layer in moe_layers:
        layer.token_counts = zeros(routed_count)
    loss = language_loss(model(batch), batch)  # no balance term to compete with the language objective
    loss.backward()
    optimizer.step()
    for layer in moe_layers:
        # Updated after the batch: balancing on the current tokens would leak future ones
        overload_sign = sign(layer.token_counts.mean() - layer.token_counts)
        layer.expert_bias += update_rate * overload_sign
```

## Inference Flow

### Inference Flow Steps

1. Keep the learned biases fixed: route by biased score, weight by unbiased score.

### Inference Flow Code

```python
def moe_layer_inference(layer, hidden):
    scores = sigmoid(layer.expert_centroids @ hidden)
    # The learned bias is part of the model: without it the selection differs from the trained one
    chosen = top_k_indices(scores + layer.expert_bias, active_routed)
    output = hidden + sum(expert(hidden) for expert in layer.shared_experts)
    return output + sum(scores[i] * layer.routed_experts[i](hidden) for i in chosen)
```

## Experiments

### List of Experiments

1. Auxiliary loss strength against balance and perplexity (Section 2.2, Figure 2)
2. Loss-free against loss-controlled at 1B and 3B (Section 4.2, Table 2)
3. Batch-level balance during training (Section 4.2, Figure 3)
4. Bias update rate (Section 4.3, Figure 4)
5. Sign against proportional update rule (Section 4.3, Table 3)
6. Additive against multiplicative bias (Section 4.3, Table 4)
7. Balance against computation batch size (Section 5.1, Figure 5)
8. Future token leakage in Expert Choice (Section 5.2, Appendix D.2, Figure 9)
9. Sigmoid against softmax gate (Appendix C.1, Figure 7)
10. Loss-free balancing with a softmax gate (Appendix C.2, Table 6, Figure 8)
11. Ablation at larger scale (DeepSeek-V3 Section 4.5.2, Table 5)
12. Batch-wise against sequence-wise balancing (DeepSeek-V3 Section 4.5.3, Figure 9)

## Proofs

### List of Proofs

* **Appendix D.1**: An Expert Choice layer can leak more than $K \log_2 \frac{1-R}{R}$ bits of future information per token, with $R = K/N$.
