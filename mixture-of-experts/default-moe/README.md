# Dense Backpropagation Improves Training for Sparse Mixture-of-Experts

## Meta

* **Name**: [DENSE BACKPROPAGATION IMPROVES TRAINING FOR SPARSE MIXTURE-OF-EXPERTS](https://arxiv.org/abs/2504.12463)
* **Journal**: NeurIPS
* **Year**: 2025
* **Authors**: 
  1. University of Maryland
  2. Capital One
  3. University of Chicago
  4. Mila - Quebec AI Institute
* **Code**: The anonymous repository linked in the paper has expired
* **One-liner**: Run only the top-k experts, but stand in a running average of each skipped expert's output, so the router gets a signal about every expert for every token.
* **Model**: MoE Transformers with 1.96B total parameters, plus a size ablation from 0.57B to 7.3B
* **Datasets**: FineWeb-Edu and FineWeb for pretraining; evaluated with lm-eval on LogiQA, MathQA, MMLU, ARC, HellaSwag, PIQA and others
* **Baselines**: Top-k routing, SparseMixer, ReMoE, auxiliary-loss-free balancing

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Each token runs its top $K$ of $N$ experts by router probability, a softmax over all $N$. Their outputs are weighted by those probabilities, not renormalized over the $K$.
- **Skipped:** The other $N - K$ experts are not run, but each still adds its default vector to the output, weighted by its router probability.
- **Router gradient:** The task loss reaches the router through the probability of **every** token-expert cell: through the real output for used cells and the default vector for skipped ones. The load balancing loss (coefficient 0.01, computed across nodes) also trains the router. The top-k choice itself gets no gradient.

### What Top-K Routing Misses

```math
\pi = \text{Softmax}(Wx), \qquad y = \sum_{i \in \mathcal{A}} \pi_i E_i(x), \qquad
\frac{\partial y}{\partial \pi_i} = \begin{cases}
E_i(x) & \text{if } i \in \mathcal{A} \\
0 & \text{if } i \notin \mathcal{A}
\end{cases}
```

where:
- $x$: One token. $W$: Router weights. $\pi_i$: Probability of expert $i$.
- $E_i$: Expert $i$ of $N$. $\mathcal{A}$: The $K$ experts with the largest $\pi_i$.
- Skipped logits still move through the softmax denominator, but nothing says how good their experts would have been.

### Default Output

```math
y = \sum_{i=1}^{N} \pi_i \cdot \begin{cases}
E_i(x) & \text{if } i \in \mathcal{A} \\
\hat{E}_i & \text{otherwise}
\end{cases}
\qquad \Rightarrow \qquad
\frac{\partial y}{\partial \pi_i} = \begin{cases}
E_i(x) & \text{if } i \in \mathcal{A} \\
\hat{E}_i & \text{if } i \notin \mathcal{A}
\end{cases}
```

where:
- $\hat{E}_i$: Default vector of expert $i$. It does not depend on $x$ and is shared by all tokens that skip the expert.
- It is used in the forward pass too, which trained better than using it only in the backward pass.

### Default Vector

$$
\hat{E}_i^{(t)} = \beta \thinspace \hat{E}_i^{(t-1)} + (1 - \beta) \thinspace \overline{E_i(x)}
$$

where:
- $\overline{E_i(x)}$: Average output of expert $i$ over the tokens of this step that used it.
- $\beta$: Decay rate. $\hat{E}_i$ starts at zero.
- Weighting each output by its router probability in this update makes the result insensitive to $\beta$.
- Against the dense gradient (all $N$ experts run), skipped experts are now off by $E_i(x) - \mathbb{E}_x[E_i(x)]$, zero in expectation, instead of by all of $E_i(x)$.

### Cost

- **Expert compute**: $K$ experts per token, the same as top-k.
- **Extra compute**: Each token also sums $N - K$ default vectors of size $d$, and each expert's outputs, already computed, are averaged once per step.
- **Extra memory**: No new learned parameters. One buffer of size $d$ per expert per layer, which the paper puts at 0.03% of MoE parameters ($d = 1024$, expert size $1024 \times 2816$).
- **Throughput**: 1.85% below top-k on the 1.96B model and 0.18% below on the 7.33B model (Table 3).

## Training Flow

### Training Flow Steps

1. Build an MoE Transformer with a dense first layer and zero default vectors.
2. In each MoE layer, run the top-k experts and update their default vectors.
3. Add the default vectors of skipped experts, weighted by router probability.
4. Backpropagate the language model loss plus the load balancing loss.

### Training Flow Code

```python
def default_moe_layer(tokens, router, experts, default_vectors, top_k, decay, training):
    router_probs = softmax(router(tokens))              # tokens x experts, over all experts
    chosen = top_k_indices(router_probs, top_k)
    output = zeros_like(tokens)
    for expert_id, expert in enumerate(experts):
        rows = tokens_choosing(chosen, expert_id)
        expert_output = expert(tokens[rows])
        if training and len(rows) > 0:
            # Weighting by score removes the need to tune the decay (no exact formula is given)
            recent = score_weighted_mean(expert_output, router_probs[rows, expert_id])
            # Updated before use, so this step's outputs count; detached, so it is a constant
            default_vectors[expert_id] = decay * default_vectors[expert_id] + (1 - decay) * recent.detach()
        stand_in = repeat(default_vectors[expert_id], len(tokens))
        stand_in[rows] = expert_output
        # The probability multiplies skipped cells too, so the router gets gradient from all of them
        output += router_probs[:, expert_id, None] * stand_in
    return output, router_probs

model = moe_transformer(first_layer_dense=True, default_vectors=zeros)
for batch in fineweb_batches(sequence_length=2048):     # AdamW, cosine schedule
    logits, all_router_probs = model(batch)
    loss = next_token_loss(logits, batch)
    # Gathered over all nodes, because balance per node alone does not give global balance
    loss += 0.01 * load_balancing_loss(gather_across_nodes(all_router_probs))
    loss.backward()
    optimizer.step()
```

## Inference Flow

### Inference Flow Steps

1. Route each token to its top-k experts.
2. Add the frozen default vectors of the other experts, as in the training forward pass (the paper describes no separate inference mode).

### Inference Flow Code

```python
def generate(model, prompt):
    tokens = prompt
    while not is_end(tokens[-1]):
        # training=False keeps default vectors fixed; the model was trained to expect them in its output
        logits = model(tokens, training=False)
        tokens = append(tokens, sample(logits[-1]))
    return tokens
```

## Experiments

### List of Experiments

1. Pretraining benchmarks, top-k vs Default MoE, 8 and 32 experts (Section 4.2, Table 2)
2. Loss curves on FineWeb-Edu and FineWeb (Section 4.2, Figures 11 and 12)
3. Ablations of experts and k, learning rate, model size and sparsity (Section 4.3, Figures 2 and 13)
4. Comparisons with SparseMixer, ReMoE and auxiliary-loss-free balancing (Section 4.4, Figure 5)
5. Router entropy and default vector similarity (Section 4.5, Figure 3, Appendix B.5)
6. Similarity to the dense router gradient (Section 4.5, Figure 4, Appendix B.4)
7. Throughput and memory overhead (Section 4.6, Table 3)
8. EMA decay, with and without score weighting (Appendix A.4, Figures 6-8)
9. Zero vs random initialization of default vectors (Appendix A.4, Figure 9)
10. Default vectors in forward and backward vs backward only (Appendix A.4, Figure 10)
11. Domain specialization, load balance and expert coactivation (Appendix B.1-B.3)

## Proofs

### List of Proofs

None in the paper.
