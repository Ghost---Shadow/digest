# MoSE: Mixture of Slimmable Experts for Efficient and Adaptive Language Models

## Meta

* **Name**: [MOSE: MIXTURE OF SLIMMABLE EXPERTS FOR EFFICIENT AND ADAPTIVE LANGUAGE MODELS](https://arxiv.org/abs/2602.06154)
* **Journal**: ICML
* **Year**: 2026
* **Authors**: 
  1. Mohamed bin Zayed University of Artificial Intelligence
  2. Amazon Science (work done independently of Amazon)
  3. Michigan State University
* **Code**: [GitHub Repository](https://github.com/tnurbek/mose)
* **One-liner**: An MoE whose experts can each run at a fraction of their hidden size, so one model covers many compute budgets at inference.
* **Model**: GPT2-style MoEs from 55M to 2.5B parameters, with 8 to 128 experts; DeepSeek-V2-Lite (16B) adapted by continued pretraining
* **Datasets**: OpenWebText for training and calibration; WikiText-103, LAMBADA, Winograd Schema Challenge, HellaSwag, PIQA and Social IQA for evaluation
* **Baselines**: Standard MoE; uniform-width and normalized-probability execution of MoSE

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** The router picks the top $k$ of $n$ experts (mainly 2 of 8, 4 of 8 or 4 of 16). Each picked expert runs only its first $\lceil w \cdot 4d \rceil$ hidden units, with width $w$ from 0.25 to 1.00 in steps of 0.05. In training all picked experts share one width; at inference it can differ per token and expert.
- **Skipped:** The other $n - k$ experts, and the hidden units past the width in the picked ones. No weights are removed, and at $w = 1$ this is a standard MoE.
- **Router gradient:** The next-token loss at full width and at one random width, plus load balancing and router z-losses. The router never chooses a width; widths are read off its probabilities only at inference.

### Slimmable Expert

```math
E_i^{w}(x) = \phi \left( x W^{(i)}_{up}[:, :m] + b^{(i)}_{up}[:m] \right) W^{(i)}_{down}[:m, :] + b^{(i)}_{down}, \qquad y = \sum_{i=1}^{n} G(x)_i \thinspace E_i^{w_i(x)}(x)
```

where:
- $m = \lceil w \cdot 4d \rceil$: Active hidden units. $d$: Model width. All widths share the leading units.
- $G(x)_i$: Router weight of expert $i$, zero if not picked. $\phi$: Activation such as GELU.

### Multi-Width Training Loss

```math
L_{LM} = \frac{1}{2} \left( L_{LM}(w_{max}) + L_{LM}(w) \right), \qquad w \sim \text{Uniform}(w_{min}, w_{max})
```

where:
- $L_{LM}(w)$: Next-token loss with every expert at width $w$. $w_{min} = 0.25$, $w_{max} = 1$.
- A load balancing loss (coefficient 0.01) and a router z-loss (0.001) are added.

### Router-Conditioned Widths

```math
p_i = \frac{G(x)_i}{\sum_{j \in S(x)} G(x)_j}, \qquad q_i = \frac{p_i^{\gamma}}{\sum_{j \in S(x)} p_j^{\gamma}}, \qquad w_i = \text{Proj}_{[w_{min}, w_{max}]} (\Gamma \thinspace q_i)
```

where:
- $S(x)$: Picked experts. $\Gamma$: Width budget per token, counted in full experts.
- $\gamma$: Sharpness. Near 0 splits the budget evenly; larger values give more to confident experts. Fixed at 1 in normalized-probability mode.
- Proj: Clips to the width range, optionally rounding to the grid.

### Test-Time Training

```math
\gamma^{\star} = \arg\min_{\gamma > 0} \mathbb{E}_{x \in D_{calib}} \left[ L_{LM}(\gamma; \Gamma) \right]
```

where:
- $D_{calib}$: Short calibration stream. All model and router weights stay frozen.
- $\gamma$ is one scalar shared by all layers, or one per layer.

### Cost

- **Compute**: A picked expert's work scales with its active hidden units; attention and the router are unchanged.
- **Parameters**: Same as the MoE, plus the one or few $\gamma$ values.
- **Training overhead**: Two forward and backward passes per batch, the second at a random width. Expert work averages about 1.6 full passes (follows from the uniform sampling); the rest of the model is run twice.
- **Calibration**: 50 batches of 6 sequences for each budget.

## Training Flow

### Training Flow Steps

1. Start from random weights, or from a pretrained MoE for continued pretraining.
2. Run each batch twice, at full width and at a random width, and average the two losses with the auxiliary losses.
3. Optionally calibrate $\gamma$ for a budget with everything else frozen.

### Training Flow Code

```python
def slimmable_expert(tokens, expert, width):
    units = ceil(width * expert.hidden_size)  # hidden_size is 4 * model width
    hidden = gelu(tokens @ expert.up_weight[:, :units] + expert.up_bias[:units])
    return hidden @ expert.down_weight[:units, :] + expert.down_bias

for batch in pretraining_data:
    random_width = random.choice(width_grid)  # trains the slices in between, at the price of one pass
    full_loss = language_loss(model, batch, width=1.0)
    slim_loss = language_loss(model, batch, width=random_width)
    loss = (full_loss + slim_loss) / 2
    loss += 0.01 * load_balancing_loss(model) + 0.001 * router_z_loss(model)
    loss.backward()
    clipped_adamw_step(model, max_gradient_norm=1.0)

freeze(model)
for batch in calibration_batches:  # the paper does not say how gradient crosses the integer slicing
    language_loss(model, batch, sharpness=sharpness, budget=width_budget).backward()
    sgd_step(sharpness, learning_rate=0.01)
```

## Inference Flow

### Inference Flow Steps

1. Route each token to its top $k$ experts as usual.
2. Set widths: one global value, or a budget split by router probability with fixed or calibrated $\gamma$.
3. Run each picked expert at its width.

### Inference Flow Code

```python
def router_conditioned_widths(picked_weights, sharpness, width_budget):  # weights: (..., top_k)
    shares = picked_weights / picked_weights.sum(-1, keepdim=True)
    scores = shares ** sharpness
    widths = width_budget * scores / scores.sum(-1, keepdim=True)  # budget is in full-expert units
    return round_to_grid(clip(widths, 0.25, 1.0))

def mose_layer(token, router, experts, top_k, sharpness, width_budget):
    gate_weights, picked = top_k_gate(router(token), top_k)
    widths = router_conditioned_widths(gate_weights[picked], sharpness, width_budget)
    return sum(gate_weights[expert_id] * slimmable_expert(token, experts[expert_id], width)
               for expert_id, width in zip(picked, widths))
```

## Experiments

### List of Experiments

1. Pretraining loss curves against MoE (Section 3.2, Figure 3)
2. Language modeling and zero-shot results by size and token budget (Section 3.2, Table 1)
3. Compute-quality frontiers across model sizes and more training tokens (Section 3.3, Figures 4-5)
4. Routing settings (Section 3.3, Figure 6)
5. Fewer active experts at inference than in training (Section 3.3, Figure 7)
6. Width assignment modes (Section 3.3, Figure 8)
7. Reusing calibrated sharpness on LAMBADA (Section 3.3, Figure 9)
8. GPT2-Large and 64 or 128 experts (Section 3.4, Figures 10-11)
9. Continued pretraining of DeepSeek-V2-Lite (Section 3.4, Figure 12)
10. HellaSwag, PIQA and Social IQA (Section 3.4, Table 2)
11. Learned sharpness, FLOPs breakdown, per-width curves and runtime (Appendix B.1-B.4, Figures 13-16)
12. Routing stability across widths (Appendix B.5, Figures 17-19)
13. 4 of 8 routing with more training tokens (Appendix C.1, Figure 20)
14. Short continued pretraining against full pretraining (Appendix D, Figures 21-22)

## Proofs

### List of Proofs

None in the paper.
