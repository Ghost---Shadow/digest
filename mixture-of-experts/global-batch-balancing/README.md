# Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models

## Meta

* **Name**: [DEMONS IN THE DETAIL: ON IMPLEMENTING LOAD BALANCING LOSS FOR TRAINING SPECIALIZED MIXTURE-OF-EXPERT MODELS](https://arxiv.org/abs/2501.11873)
* **Journal**: [ACL](https://aclanthology.org/2025.acl-long.249/)
* **Year**: 2025
* **Authors**: 
  1. Qwen Team, Alibaba Group
  2. University of Edinburgh
  3. Stanford University
* **Code**: None given
* **One-liner**: Count how often each expert is picked over the whole global batch, not per GPU, so the balance loss stops forcing every sequence to spread evenly and experts can specialize.
* **Model**: MoE-3.4A0.6B, MoE-15A2.54B and MoE-43A6.6B (total and active parameters), trained from scratch
* **Datasets**: 120B and 400B tokens of multilingual, math and general knowledge text; evaluated on HellaSwag, MMLU, GSM8k, C-eval and held-out perplexity sets
* **Baselines**: Micro-batch load-balancing loss, auxiliary-loss-free balancing (sigmoid gating with a bias)

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Each token's 4 highest softmax-scored experts, out of 64 (3.4A0.6B) or 160 (the two larger models), weighted by those scores. Every token also uses 4 shared experts.
- **Skipped:** All other routed experts. Each token picks for itself, and routing is dropless: no token is turned away by a full expert.
- **Router gradient:** The task loss reaches the router through the 4 chosen weights, and the softmax denominator spreads it to all of that token's logits. The choice itself is not differentiated. The balance loss reaches every token-expert score through its probability, weighted by how often that expert is picked. A z-loss also acts on the router.

### MoE Output

$$
y = \sum_{i \in \text{topK}(p(x))} p_i(x) \thinspace E_i(x), \qquad p(x) = \text{softmax}(g(x))
$$

where:
- $g(x)$: Router logits of token $x$, one per routed expert. $E_i$: Expert $i$.
- $p_i(x)$: Gate weight. Only the top-k experts are run and summed.

### Micro-Batch Load-Balancing Loss (the usual one)

$$
\text{LBL}_{\text{micro}} = \frac{1}{N_P} \sum_{j=1}^{N_P} \left( N_E \sum_{i=1}^{N_E} f_i^j P_i^j \right)
$$

where:
- $N_P$: Parallel groups (GPUs). $N_E$: Experts.
- $f_i^j$: Fraction of group $j$'s tokens routed to expert $i$. A count, so it carries no gradient.
- $P_i^j$: Average gate probability of expert $i$ in group $j$. This is the differentiable part.

### Global-Batch Load-Balancing Loss

```math
\text{LBL}_{\text{global}} = N_E \sum_{i=1}^{N_E} \bar{f}_i \bar{P}_i = \frac{1}{N_P} \sum_{j=1}^{N_P} \left( N_E \sum_{i=1}^{N_E} \bar{f}_i P_i^j \right)
```

where:
- $\bar{f}_i$: Selection frequency synchronized over all groups. It weights each group's $P_i^j$, so the router is pushed away from experts overused **in the whole batch**, not in its own sequences.
- $\bar{P}_i$: Mean of $P_i^j$ over groups. It never has to be communicated.

### Buffer for Gradient Accumulation

$$
c_i \leftarrow c_i + n_i, \qquad f_i = \frac{c_i}{\text{tokens counted so far}}
$$

where:
- $n_i$: Synchronized selection count of expert $i$ in this accumulation step.
- $c_i$: Buffer, reset after each optimizer step. $f_i$ approaches $\bar{f}_i$ as it fills.

### Cost

- **Compute and parameters**: Same FLOPs as micro-batch balancing, no parameters added.
- **Communication**: One vector of $N_E$ counts is synchronized, not the token-by-expert matrices.
- **Speed (43A6.6B)**: 1.55 to 1.64 s per iteration, 5.8% slower. About 1% is communication, the rest is uneven local expert load under dropless routing. Adding the micro-batch loss at 1% of the global weight gives 1.59 s (2.6% slower). Overlapping the loss computation can bring the gap within 2%.

## Training Flow

### Training Flow Steps

1. Route each token to its top 4 softmax experts, plus the shared experts.
2. Synchronize the per-expert selection counts across parallel groups, adding them to a buffer if gradients are accumulated.
3. Multiply the global frequencies by the local mean probabilities, and add this loss and the z-loss to the language loss.
4. Backpropagate, step the optimizer, and reset the buffer.

### Training Flow Code

```python
def moe_layer(tokens, router, experts, shared_experts, top_k=4):
    probabilities = softmax(router(tokens))  # tokens x experts
    gate_weights, chosen = top_k_values_and_indices(probabilities, top_k)
    output = combine(weighted_sum(experts, chosen, gate_weights, tokens), shared_experts(tokens))
    selection_counts = count_per_expert(chosen)  # hard counts: no gradient flows through them
    return output, probabilities.mean(over=tokens), selection_counts

count_buffer, tokens_counted = zeros(num_layers, num_experts), 0
for accumulation_steps in training_data:
    for micro_batch in accumulation_steps:
        language_loss, routing_stats, router_z_loss = model(micro_batch)
        tokens_counted += all_reduce(micro_batch.num_tokens)
        balance_loss = 0
        for layer, (mean_probabilities, selection_counts) in enumerate(routing_stats):
            # Only one number per expert crosses the network, so this is cheap
            count_buffer[layer] += all_reduce(selection_counts)
            global_frequency = count_buffer[layer] / tokens_counted
            balance_loss += num_experts * sum(global_frequency * mean_probabilities)
        (language_loss + 0.008 * balance_loss + z_weight * router_z_loss).backward()
    optimizer.step_and_zero_grad()
    count_buffer, tokens_counted = zeros(num_layers, num_experts), 0
```

## Inference Flow

### Inference Flow Steps

1. Route exactly as in standard top-k MoE; the method only changes the training loss.

### Inference Flow Code

```python
output, _, _ = moe_layer(tokens, router, experts, shared_experts)  # counts are not needed
```

## Experiments

### List of Experiments

1. Balancing method and balance batch size on three model sizes (Section 4.2, Table 1)
2. Test perplexity across balance batch sizes, with and without the buffer (Section 4.2, Figure 2)
3. Top-4 against top-6 experts under micro-batch balancing (Section 4.2, Figure 2)
4. Expert selection frequency by domain (Section 4.2, Figure 1b)
5. Token count against token diversity, using shuffled micro-batches (Section 5, Table 2)
6. Loss curves when the balance scope is switched mid-training (Section 5, Figure 3, Table 3)
7. Balance loss weight under micro-batch balancing (Section 5, Table 4)
8. Training speed, and adding a small micro-batch term (Section 5, Table 5)
9. Top-k score sum across layers and domains (Section 5, Figure 4a)
10. High-frequency experts shared between domains (Section 5, Figure 4b)

## Proofs

### List of Proofs

None in the paper.
