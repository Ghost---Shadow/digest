# DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models

## Meta

* **Name**: [DEEPSEEKMOE: TOWARDS ULTIMATE EXPERT SPECIALIZATION IN MIXTURE-OF-EXPERTS LANGUAGE MODELS](https://arxiv.org/abs/2401.06066)
* **Journal**: ACL
* **Year**: 2024
* **Authors**: 
  1. DeepSeek-AI
  2. Peking University
  3. Tsinghua University
  4. Nanjing University
* **Code**: [GitHub Repository](https://github.com/deepseek-ai/DeepSeek-MoE)
* **One-liner**: Split experts into many small ones and keep a few always on, so that the routed ones specialize; the router is a softmax top-k that learns through the gate weight and a balance loss.
* **Model**: DeepSeekMoE 2B, 16B (base and chat) and a preliminary 145B
* **Datasets**: DeepSeek's multilingual corpus, mainly English and Chinese (100B, 2T and 245B tokens); 1.4M supervised fine-tuning examples
* **Baselines**: Dense, Hash Layer, Switch Transformer, GShard, DeepSeek 7B and 67B, LLaMA2 7B

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Every shared expert, with weight 1, plus each token's top-scoring routed experts, each weighted by its softmax score.
- **Skipped:** All other routed experts.
- **Router gradient:** The task loss enters only through the scores of chosen routed experts; top-k itself passes none. The softmax denominator carries that gradient to every routed logit, chosen or not (chain rule, not written in the paper). The balance loss reaches the score of every token-expert cell. Shared experts have no router.

### Shared and Routed Experts

$$
h_t = u_t + \sum_{i=1}^{K_s} \text{FFN}_i(u_t) + \sum_{i=K_s+1}^{mN} g_{i,t} \thinspace \text{FFN}_i(u_t)
$$

where:
- $u_t, h_t$: Input and output of the MoE layer for token $t$.
- $N, K$: Experts and active experts of the conventional MoE being split.
- $m$: Granularity. Each expert has $1/m$ of the intermediate dimension, and $m$ times as many are active.
- $K_s$: Shared experts, leaving $mN - K_s$ routed experts, of which $mK - K_s$ are active.

### Router

```math
g_{i,t} = \begin{cases}
s_{i,t} & \text{if } s_{i,t} \in \text{Topk}(\lbrace s_{j,t} \mid K_s + 1 \le j \le mN \rbrace, mK - K_s) \\
0 & \text{otherwise}
\end{cases}, \qquad s_{i,t} = \text{Softmax}_i(u_t^T e_i)
```

where:
- $e_i$: Centroid of routed expert $i$, the router's only parameters.
- $s_{i,t}$: Affinity of token $t$ to expert $i$. The kept scores are not renormalized in the paper's equation.

### Balance Losses

$$
L_{\text{ExpBal}} = \alpha_1 \sum_{i=1}^{N'} f_i P_i, \qquad f_i = \frac{N'}{K'T} \sum_{t=1}^{T} \mathbb{1}(t \text{ selects } i), \qquad P_i = \frac{1}{T} \sum_{t=1}^{T} s_{i,t}
$$

$$
L_{\text{DevBal}} = \alpha_2 \sum_{d=1}^{D} f'_d P'_d, \qquad f'_d = \frac{1}{\vert E_d \vert} \sum_{j \in E_d} f_j, \qquad P'_d = \sum_{j \in E_d} P_j
$$

where:
- $N' = mN - K_s$, $K' = mK - K_s$: Routed and active routed experts. $T$: Tokens.
- $f_i$: Load of expert $i$, a count with no gradient, so the gradient goes through $P_i$.
- $E_d$: Routed experts on device $d$, out of $D$ devices.
- $\alpha_1$ is small, only to stop routing collapse. $\alpha_2$ is larger and is used only with expert parallelism.

### Cost

- **Expert compute**: Same activated expert parameters and FLOPs as GShard top-2, using 4 times as many experts of a quarter the size (Table 1).
- **Parameters**: Same expert total. The router holds one centroid per routed expert, so it grows with their number: 63 per layer against GShard's 16 in the 2B models.
- **Overhead**: Scoring and selecting over more experts. The authors write GPU kernels for gating and for fusing the experts' linear layers.

## Training Flow

### Training Flow Steps

1. Replace the FFNs with MoE layers (16B and 145B keep the first layer's FFN, where load balance converges slowly).
2. Pretrain with AdamW on the language modeling loss plus the balance losses.
3. For the chat model, fine-tune 16B on supervised data.

### Training Flow Code

```python
# (shared, routed, active routed, expert factor, device factor)
config = {"2B": (1, 63, 7, 0.01, 0), "16B": (2, 64, 6, 0.001, 0), "145B": (4, 128, 12, 0.003, 0.05)}

def moe_layer(hidden):  # one token
    scores = softmax(expert_centroids @ hidden)  # routed experts only
    chosen = top_k_indices(scores, active_routed)  # a hard choice: no gradient through the indices
    output = hidden + sum(expert(hidden) for expert in shared_experts)  # always on: nothing to decide
    for index in chosen:
        # The score scales the expert's output, which is how the task loss reaches the router
        output += scores[index] * routed_experts[index](hidden)
    return output, scores, chosen

def balance_loss(all_scores, all_chosen):  # tokens x routed experts
    load = count_per_expert(all_chosen) * routed_count / (active_routed * token_count)  # 1 if even
    mean_score = all_scores.mean(over="tokens")  # includes tokens that did not choose the expert
    loss = expert_factor * sum(load * mean_score)
    # Only devices must do equal work, so balance between groups can be pushed harder than between experts
    for group in device_groups:
        loss += device_factor * mean(load[group]) * sum(mean_score[group])
    return loss

for batch in corpus:
    logits, all_scores, all_chosen = model(batch)
    loss = language_loss(logits, batch) + sum(map(balance_loss, all_scores, all_chosen))  # per layer
    loss.backward()
    optimizer.step()
```

## Inference Flow

### Inference Flow Steps

1. Run the shared experts, then add the score-weighted outputs of the top routed experts.

### Inference Flow Code

```python
def moe_layer_inference(hidden):
    scores = softmax(expert_centroids @ hidden)
    chosen = top_k_indices(scores, active_routed)  # same rule as training, with no noise or bias
    output = hidden + sum(expert(hidden) for expert in shared_experts)
    return output + sum(scores[index] * routed_experts[index](hidden) for index in chosen)
```

## Experiments

### List of Experiments

1. 2B comparison with Dense, Hash Layer, Switch and GShard (Section 4.2, Table 1)
2. Comparison with larger GShard and dense models (Section 4.3, Table 2; Appendix B, Tables 8-10)
3. Ablation of shared expert isolation and granularity (Section 4.4, Figure 3)
4. Ratio of shared to routed experts (Section 4.4)
5. Disabling top routed experts or the shared expert (Section 4.5, Figure 4)
6. Fewer activated routed experts, also trained from scratch (Section 4.5, Figures 5 and 6)
7. 16B against DeepSeek 7B (Section 5.2.1, Table 3)
8. 16B against LLaMA2 7B and open models (Section 5.2.2, Table 4, Figure 1)
9. Chat model after supervised fine-tuning (Section 6, Table 5)
10. Preliminary 145B study (Section 7, Table 6)
11. Benchmark curves during 16B training (Appendix C, Figure 7)

## Proofs

None in the paper.
