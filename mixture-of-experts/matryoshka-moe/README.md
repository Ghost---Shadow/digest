# Training Matryoshka Mixture-of-Experts for Elastic Inference-Time Expert Utilization

## Meta

* **Name**: [TRAINING MATRYOSHKA MIXTURE-OF-EXPERTS FOR ELASTIC INFERENCE-TIME EXPERT UTILIZATION](https://arxiv.org/abs/2509.26520)
* **Journal**: EMNLP
* **Year**: 2026
* **Authors**: 
  1. Xiamen University
  2. Shanghai Jiao Tong University
  3. University of Science and Technology of China
  4. Microsoft
* **Code**: Not given in the paper
* **One-liner**: Vary the number of active experts during training, layer by layer, so that one MoE model can run with any number of them at inference.
* **Model**: A 20B-parameter MoE (56 layers, group query attention, 96 experts per layer, 0.5B activated parameters with one expert)
* **Datasets**: Subsets of Nemotron-CC, deduplicated DCLM and FineWeb-Edu, code and synthetic reasoning data (public and proprietary)
* **Baselines**: Fixed top-k specialists (k = 1, 2, 4, 6) and top-p routing

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** In every layer, a token runs its $k$ highest-scoring experts of 96, with $k$ from 1 to 6. Their weights are renormalized over those $k$. For the same layer input, the experts of a smaller $k$ are among those of a larger one.
- **Skipped:** The other $96 - k$ experts of that layer.
- **Router gradient:** By the MoE Module below, the weights are a softmax over the $k$ chosen logits, so the task loss reaches only those $k$, and nothing when $k = 1$ (the weight is always 1). The paper states no auxiliary router loss.

### MoE Module

```math
s = \text{softmax}(x W_g), \qquad \text{MoE}(x) = \sum_{i \in T_k} w_i \thinspace E_i(x), \qquad w_i = \frac{s_i}{\sum_{j \in T_k} s_j}
```

where:
- $x$: One token's representation. $W_g$: Router weights. $E_i$: Expert $i$, shaped like the FFN it replaces.
- $T_k$: Indices of the $k$ largest entries of $s$.

### Expert Count per Layer

```math
k_l \sim U \lbrace k_{min}, \ldots, k_{max} \rbrace, \qquad \text{or} \qquad P(k_l = k) \propto \exp \left( \frac{\log k}{\tau} \right) = k^{1/\tau}
```

where:
- $k_l$: Experts used in layer $l$, redrawn on every forward pass. $k_{min} = 1$, $k_{max} = 6$.
- $\tau$: Temperature of capacity-aware sampling, which favors larger counts ($\tau = 2$ in that variant).
- The batch-level variants draw one uniform $k$ for all layers, per global batch or per micro-batch.

### Cost

- **Compute**: Grows with $k$ at inference. Uniform sampling averages 3.5 experts per layer in training.
- **Parameters**: 20B. M-MoE adds none.
- **Training**: One 80B-token continual run gives all expert counts, against one such run per specialist. The base model took 1T tokens (about 180,000 GPU hours).
- **Extra overhead**: Cost and memory vary from step to step. An optional activation budget caps the experts per token summed over layers: 10% less peak GPU memory, micro-batch of 4 sequences instead of 3, 8% more throughput.

## Training Flow

### Training Flow Steps

1. Pretrain a base model for 1T tokens with one expert per layer.
2. Continue for 80B tokens, each layer drawing its own expert count on every forward pass.
3. Train on the language modeling loss of that single pass, not a sum over several counts.

### Training Flow Code

```python
def moe_layer(tokens, router, experts, active_count):  # 96 experts
    probabilities = softmax(router(tokens))  # (tokens, experts)
    chosen_probabilities, chosen = top_k(probabilities, active_count)
    weights = chosen_probabilities / chosen_probabilities.sum(dim=-1, keepdim=True)
    outputs = zeros_like(tokens)
    for expert_id, expert in enumerate(experts):
        token_ids, slots = where(chosen == expert_id)
        outputs[token_ids] += weights[token_ids, slots, None] * expert(tokens[token_ids])
    return outputs

def sample_count(smallest=1, largest=6, temperature=None):
    counts = range(smallest, largest + 1)
    if temperature is None:
        return random_choice(counts)
    # larger counts have more capacity, which may need more training to fill
    return random_choice(counts, weights=[count ** (1 / temperature) for count in counts])

for global_batch in continual_pretraining_data:  # starts from the one-expert checkpoint
    global_count = sample_count()
    for micro_batch in global_batch:
        micro_count = sample_count()
        hidden = model.embed(micro_batch)
        for layer in model.layers:
            # strategy is one of the three M-MoE variants; "layer" works best
            active_count = {"global_batch": global_count, "micro_batch": micro_count,
                            "layer": sample_count()}[strategy]
            hidden = hidden + layer.attention(layer.attention_norm(hidden))
            hidden = hidden + moe_layer(layer.moe_norm(hidden), layer.router, layer.experts, active_count)
        cross_entropy(model.output(hidden), next_tokens(micro_batch)).backward()
    optimizer_step(model)
```

## Inference Flow

### Inference Flow Steps

1. Pick an expert count for the budget, either one for the whole model or one per layer.
2. In each layer, run that many top-ranked experts and renormalize their weights.

### Inference Flow Code

```python
def forward(model, tokens, counts_per_layer):  # e.g. 3 in the first 28 layers, 2 in the rest
    hidden = model.embed(tokens)
    for layer, active_count in zip(model.layers, counts_per_layer):
        hidden = hidden + layer.attention(layer.attention_norm(hidden))
        hidden = hidden + moe_layer(layer.moe_norm(hidden), layer.router, layer.experts, active_count)
    return model.output(hidden)
```

## Experiments

### List of Experiments

1. Public MoE models under different active expert counts (Section 1, Figure 1)
2. Continual pretraining: M-MoE variants and top-p against specialists (Section 4.2, Table 1)
3. Pretraining from scratch (Section 4.3, Table 2)
4. Different expert counts across layer groups at inference (Section 4.4, Table 3)
5. Router ranking consistency across expert counts (Section 4.5, Figure 2)
6. Similarity between experts' router weights (Section 4.6, Figure 3)
7. Training with an activation budget (Appendix D.1, Table 4)
8. Longer continual pretraining (Appendix D.2, Table 5, Figure 4)

## Proofs

### List of Proofs

None in the paper.
