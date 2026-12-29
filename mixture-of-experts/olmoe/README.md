# OLMoE: Open Mixture-of-Experts Language Models

## Meta

* **Name**: [OLMOE: OPEN MIXTURE-OF-EXPERTS LANGUAGE MODELS](https://arxiv.org/abs/2409.02060)
* **Journal**: ICLR
* **Year**: 2025
* **Authors**: 
  1. Allen Institute for AI
  2. Contextual AI
  3. University of Washington
  4. Princeton University
* **Code**: [GitHub Repository](https://github.com/allenai/OLMoE)
* **One-liner**: A fully open MoE language model with many small experts and plain top-8 softmax routing, plus controlled ablations of each design choice.
* **Model**: OLMoE-1B-7B (16 layers, 64 experts per layer, 8 active, 6.9B total and 1.3B active parameters) and its Instruct version
* **Datasets**: OLMoE-mix (DCLM-Baseline plus parts of Dolma 1.7); Tulu 2 SFT Mix and other instruction data; UltraFeedback for DPO
* **Baselines**: Dense models (OLMo, Llama, Gemma and others) and MoEs (DeepSeekMoE, JetMoE, OpenMoE, Qwen1.5-MoE)

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** In every layer, each token picks its 8 highest-scoring experts of 64. Each output is weighted by its softmax probability over all 64, not renormalized over the 8.
- **Skipped:** The token's other 56 experts. No token is dropped for capacity (dropless), and there is no shared expert.
- **Router gradient:** The task loss reaches all 64 scores of a token through the 8 used weights (the other 56 only through the softmax denominator). Both auxiliary losses reach all 64 scores. The top-8 choice itself passes no gradient: no Gumbel noise, no straight-through.

### MoE Module

```math
\text{MoE}(x) = \sum_{i \in \text{Topk}(s)} p_i \thinspace E_i(x), \qquad s = r(x), \qquad p = \text{softmax}(s)
```

where:
- $x$: One token's representation. $E_i$: Expert $i$, a small SwiGLU feedforward network.
- $r$: The router, a learned linear layer giving one score per expert.
- $k = 8$ of $N = 64$ experts are chosen.

### Router Gradient (follows from the MoE Module)

```math
\frac{\partial L_{CE}}{\partial s_j} = \sum_{i \in \text{Topk}(s)} \left( \frac{\partial L_{CE}}{\partial y} \cdot E_i(x) \right) p_i \thinspace (\delta_{ij} - p_j)
```

where:
- $y = \text{MoE}(x)$, and $\delta_{ij}$ is 1 if $i = j$, else 0.
- A used expert is scored up or down by how much more of its output would help. An unused expert is never run, so its own output is never judged.

### Training Loss

```math
L = L_{CE} + \alpha L_{LB} + \beta L_{RZ}, \qquad L_{LB} = N \sum_{i=1}^{N} f_i P_i, \qquad L_{RZ} = \frac{1}{B} \sum_{b=1}^{B} \left( \log \sum_{j=1}^{N} \exp(s_j^{(b)}) \right)^2
```

where:
- $f_i$: Fraction of tokens routed to expert $i$, a count. $P_i$: Routing probability given to expert $i$ over the batch, which carries the gradient.
- $B$: Batch size. $s^{(b)}$: Router scores of token $b$. Large scores are penalized to avoid numeric overflow.
- $\alpha = 0.01$, $\beta = 0.001$.

### Cost

- **Compute**: Same as standard top-k MoE. 8 experts with FFN size 1,024 equal the active parameters of a dense FFN of size 8,192, ignoring the router.
- **Parameters**: 6.9B stored for 1.3B used. The router adds about 131K weights per layer (2,048 by 64).
- **Training speed**: In the paper's dense comparison, the memory overhead gives 23,600 tokens/s per GPU against 37,500, so the 3x saving in tokens is about 2x in time.
- **Extra overhead**: The router z-loss costs about 2% of throughput. Dropless routing needs uneven per-expert batches (MegaBlocks).

## Training Flow

### Training Flow Steps

1. Pretrain from scratch for 5.1T tokens, with every FFN replaced by the MoE module.
2. Add both auxiliary losses to the cross entropy, and decay the learning rate linearly to 0 over the last 100B tokens.
3. Instruction tune, then preference tune with DPO, both without the load balancing loss (Section 4.3; Appendix B says it was included).

### Training Flow Code

```python
def moe_layer(tokens, router, experts, top_k=8):  # one layer, 64 experts
    scores = router(tokens)  # (tokens, experts)
    probabilities = softmax(scores)  # over all experts, so unused scores share the gradient
    chosen = top_k_indices(probabilities, top_k)  # indices only, nothing flows through the choice
    outputs = zeros_like(tokens)
    for expert_id, expert in enumerate(experts):
        picked = tokens_that_chose(chosen, expert_id)  # dropless: any number, all processed
        outputs[picked] += probabilities[picked, expert_id, None] * expert(tokens[picked])
    return outputs, scores, probabilities, chosen

def load_balancing_loss(probabilities, chosen):  # per layer
    token_fraction = one_hot(chosen, expert_count).sum(dim=1).mean(dim=0)  # a count, no gradient
    mean_probability = probabilities.mean(dim=0)  # lowering this for busy experts evens the load
    return expert_count * sum(token_fraction * mean_probability)

def router_z_loss(scores):  # keeps scores small to avoid overflow
    return mean(logsumexp(scores, dim=-1) ** 2)

for batch in pretraining_data:
    logits, router_records = model(batch)  # each layer records scores, probabilities, choices
    loss = cross_entropy(logits, next_tokens(batch))
    # The paper does not say how the layers' auxiliary losses are combined
    loss += 0.01 * combine_layers(load_balancing_loss, router_records)
    loss += 0.001 * combine_layers(router_z_loss, router_records)
    loss.backward()
    clipped_adamw_step(model, max_gradient_norm=1.0)
```

## Inference Flow

### Inference Flow Steps

1. Route each token in each layer to its top 8 experts, exactly as in training.
2. Each token chooses for itself, so this works one token at a time, unlike expert choice.

### Inference Flow Code

```python
def forward(model, tokens):
    hidden = model.embed(tokens)
    for layer in model.layers:
        hidden = hidden + layer.attention(layer.attention_norm(hidden))
        hidden = hidden + moe_layer(layer.moe_norm(hidden), layer.router, layer.experts)[0]
    return model.output_head(model.final_norm(hidden))
```

## Experiments

### List of Experiments

1. Downstream accuracy during pretraining against OLMo (Section 3, Figure 3)
2. Base model benchmarks (Section 3, Table 4)
3. Benchmarks after instruction and preference tuning (Section 3, Table 5)
4. MoE against a dense model with the same active parameters (Section 4.1.1, Figure 4)
5. Expert granularity (Section 4.1.2, Figure 5)
6. Shared expert against routed experts only (Section 4.1.3, Figure 6)
7. Expert choice against token choice (Section 4.1.4, Figure 7)
8. Sparse upcycling against training from scratch (Section 4.1.5, Figure 8)
9. Load balancing loss and router z-loss ablations (Sections 4.1.6-4.1.7, Figures 9-11)
10. Data mix, initialization, normalization, weight decay and AdamW epsilon (Section 4.2, Figures 12-19)
11. Adaptation: load balancing loss, annealing checkpoint, DPO against KTO (Section 4.3, Tables 6-7)
12. Router saturation during pretraining (Section 5.1, Figure 20)
13. Expert co-activation (Section 5.2, Figure 21)
14. Domain specialization against Mixtral (Section 5.3, Figure 22)
15. Vocabulary specialization (Section 5.4, Figure 23, Table 8)
16. Extra data sources, loss precision, noisy upcycling, layer-shared experts (Appendix F, Figures 26-29)

## Proofs

### List of Proofs

None in the paper.
