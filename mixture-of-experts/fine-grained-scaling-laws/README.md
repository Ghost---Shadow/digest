# Scaling Laws for Fine-Grained Mixture of Experts

## Meta

* **Name**: [SCALING LAWS FOR FINE-GRAINED MIXTURE OF EXPERTS](https://arxiv.org/abs/2402.07871)
* **Journal**: ICML
* **Year**: 2024
* **Authors**: 
  1. University of Warsaw
  2. IDEAS NCBR
  3. IPPT PAN
  4. TradeLink
  5. Nomagic
* **Code**: [GitHub Repository](https://github.com/llm-random/llm-random)
* **One-liner**: Adds expert size (granularity) to MoE scaling laws and uses them to choose model size, training tokens and granularity for a compute budget.
* **Model**: Decoder-only Transformers with every FFN replaced by expert-choice MoE, expansion rate 64, 129M to 3.7B non-embedding parameters
* **Datasets**: C4 (GPT-2 tokenizer), 16B to 130B training tokens
* **Baselines**: Dense Transformers and standard MoE (granularity 1)

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** A layer has $64 G$ experts, each $1/G$ the width of the dense FFN. Each expert picks its own tokens (expert choice), so a token is used by $G$ experts on average and its count can vary.
- **Skipped:** Every expert that did not pick the token, $64 G - G$ on average. A token may be picked by none.
- **Router gradient:** No auxiliary loss is described. The task loss reaches the router through the score that multiplies each chosen output, and through the softmax over experts to all $64 G$ scores of that token (follows from the method).

### Granularity and Expansion Rate

```math
G = \frac{d_{ff}}{d_{expert}}, \qquad E = \frac{N_{MoE}}{N_{ff}}, \qquad N_{expert} = G \thinspace E
```

where:
- $d_{ff} = 4 d_{model}$: Hidden width of the dense FFN. $d_{expert}$: Hidden width of one expert.
- $N_{MoE}$, $N_{ff}$: Parameters of the MoE layer (without router) and of the dense FFN.

### Fine-Grained MoE Layer

```math
y(x) = \text{LayerNorm}\left( \sum_{e \thinspace : \thinspace x \in T_e} p_e(x) \thinspace \text{FFN}_e(x) \right), \qquad p(x) = \text{softmax}(r(x))
```

where:
- $r$: Linear router with $G E$ outputs. $p_e$: Softmax over experts.
- $T_e$: The tokens with the highest $p_e$ in a group of 256. Matching dense compute implies 4 tokens per expert.

### Joint Scaling Law

```math
L(N, D, G) = c + \left( \frac{g}{G^{\gamma}} + a \right) \frac{1}{N^{\alpha}} + \frac{b}{D^{\beta}}
```

where:
- $L$: Final training loss. $N$: Non-embedding parameters. $D$: Training tokens.
- MoE fit: $a = 18.1$, $\alpha = 0.115$, $b = 30.8$, $\beta = 0.147$, $g = 2.1$, $\gamma = 0.58$, $c = 0.47$.
- Dense law $c + a / N^{\alpha} + b / D^{\beta}$: $a = 16.3$, $\alpha = 0.126$, $b = 26.7$, $\beta = 0.127$, $c = 0.47$.

### Compute-Optimal Allocation

```math
\min_{N, D, G} L(N, D, G) \quad \text{subject to} \quad F = (12 d_{model}^2 c_f + d_{model} E G c_r) \thinspace D \thinspace n_{blocks}
```

where:
- $F$: FLOPs budget. $c_f = 6$, $c_r = 14$: FLOPs per active parameter and token, outside and inside the router.
- $N = d_{model}^2 (8E + 4) \thinspace n_{blocks}$ and $d_{model} = 64 \thinspace n_{blocks}$.

### Cost

- **Compute**: Expert work is fixed as $G$ grows; routing grows linearly with $G$, as $d_{model} E G$ active router weights per block.
- **Parameters**: Experts hold $8 E d_{model}^2$ per layer for any $G$; the router adds $d_{model} E G$, which at very high $G$ can exceed the active expert parameters.
- **Training overhead**: More communication and memory at high $G$.

## Training Flow

### Training Flow Steps

1. Train MoE models over a grid of size, training tokens and granularity (over 100 runs), plus dense models.
2. Fit the joint law to the smoothed training losses, then the dense law.
3. For each compute budget, solve for the size, tokens and granularity with the lowest predicted loss.

### Training Flow Code

```python
def expert_choice_layer(tokens, router, experts, granularity, output_norm):  # 256 tokens, same position
    scores = softmax(router(tokens), dim=-1)  # over experts
    tokens_per_expert = len(tokens) * granularity // len(experts)  # keeps active parameters fixed
    outputs = zeros_like(tokens)
    for expert_id, expert in enumerate(experts):  # 64 * granularity of them
        picked = top_k_indices(scores[:, expert_id], tokens_per_expert)  # over tokens, so load is equal
        outputs[picked] += scores[picked, expert_id, None] * expert(tokens[picked])
    return output_norm(outputs)  # crucial for performance once experts are small

for size, token_budget, granularity in experiment_grid:  # AdamW, warmup then cosine decay
    model = build_moe(size, expansion_rate=64, granularity=granularity)
    results[size, token_budget, granularity] = smoothed_loss(train(model, c4_tokens(token_budget)))
moe_law = fit(joint_law, results, loss=huber(delta=0.1), method="BFGS", weight_decay=5e-4)
dense_law = fit(dense_scaling_law, dense_results, floor=moe_law.floor)  # data entropy is shared

def compute_optimal(flops_budget, granularity):  # repeated per granularity (assumed, not stated)
    def predicted_loss(width):  # depth follows width, so one unknown is left
        blocks = width / 64
        step_flops = (12 * width**2 * 6 + width * 64 * granularity * 14) * blocks
        parameters = width**2 * (8 * 64 + 4) * blocks
        return moe_law(parameters, flops_budget / step_flops, granularity)
    return brent_minimize(predicted_loss)
```

## Inference Flow

### Inference Flow Steps

1. Group tokens at the same position across sequences, so routing stays autoregressive.
2. Let each expert pick its tokens. The paper does not discuss how to serve fewer than 256 sequences.

### Inference Flow Code

```python
def forward(model, token_group):  # one position from each of 256 sequences
    hidden = model.embed(token_group)
    for layer in model.layers:
        hidden += layer.attention(layer.attention_norm(hidden))  # attends to each sequence's past
        hidden += expert_choice_layer(layer.moe_norm(hidden), layer.router, layer.experts,
                                      model.granularity, layer.output_norm)
    return model.output_head(model.final_norm(hidden))
```

## Experiments

### List of Experiments

1. Loss against granularity (Section 5.1, Figure 3a; Appendix F, Figure 7)
2. Loss against model size at fixed granularity (Section 5.2, Figure 3b; Appendix F, Figure 6)
3. Gain from longer training across granularities (Section 5.3, Figure 3c)
4. Fit of the joint scaling law (Section 5.4, Figure 4, Table 1)
5. Validation with the lowest-perplexity models held out (Section 5.4, Figure 5a; Appendix B, Table 5)
6. Loss against wall-clock time by granularity (Section 6, Figure 5b)
7. Compute-optimal MoE against dense models (Sections 6.2-6.3, Figure 1, Table 2)
8. Extreme granularity in narrow models (Section 7)
9. Bootstrap uncertainty of the optimal settings (Appendix C, Table 6)
10. Expansion rate 16 (Appendix D, Tables 7-9)

## Proofs

### List of Proofs

None in the paper.
