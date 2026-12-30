# Mixture of Nested Experts: Adaptive Processing of Visual Tokens

## Meta

* **Name**: [MIXTURE OF NESTED EXPERTS: ADAPTIVE PROCESSING OF VISUAL TOKENS](https://arxiv.org/abs/2407.19985)
* **Journal**: NeurIPS
* **Year**: 2024
* **Authors**: 
  1. Google DeepMind
  2. University of Washington
* **Code**: None given in the paper
* **One-liner**: Nested slices of each transformer block act as experts of different sizes, and a router sends important visual tokens to the large ones under a fixed compute budget.
* **Model**: MoNE on ViT S/16, B/16 and L/16 (images) and ViViT Factorized Encoder B/16 (video)
* **Datasets**: ImageNet-21K, Kinetics-400, Something-Something-v2
* **Baselines**: MatViT nested models, ViT and ViViT, Mixture-of-Depths, random router

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Each token runs exactly one of 4 nested experts, of dimension $D/8$, $D/4$, $D/2$ or $D$: the first that many rows of the attention and MLP in and out projections. One router at the first layer decides for all layers, and each expert gets a fixed share of the tokens.
- **Skipped:** The rows beyond the token's expert. No token is dropped, the MLP hidden size stays $4D$, attention is still computed at $D$, and the largest expert is the whole block.
- **Router gradient:** Only through the factor on the chosen expert's MLP output, in every layer. The assignment itself passes none, and there is no load balancing loss. Since $\alpha$ starts at 0, the router gets no gradient until $\alpha$ moves (follows from Eq. 1).

### MoNE Block

```math
z_i = x_i + B^{SA}_j(x_i), \qquad x'_i = z_i + (\alpha \thinspace p_{i,j} + 1) \thinspace B^{FFN}_j(z_i), \qquad p_i = \text{softmax}(W_r x_i + b_r)
```

where:
- $x_i$: Token $i$. $j$: Its expert. $B^{SA}_j, B^{FFN}_j$: Attention and MLP sliced to expert $j$.
- $p_i$: Router probabilities over the $E = 4$ experts (the paper writes $r_i$).
- $\alpha \in [0, 1)$: Learned, starts at 0 so the block begins unscaled.

### Nested Projections

```math
(X \odot_{d} W)_i = x_i[:d] \thinspace W[:d], \qquad (X \boxdot_{d} W)_i = x_i \thinspace (W[:d])^{\top}, \qquad d_j = D / 2^{E-j}
```

where:
- $\odot$, $\boxdot$: Sliced in and out projections. $W[:d]$: First $d$ rows. The out projection's result is padded back to $D$.

### Capacity Distribution

```math
\max_{c} \sum_{i=1}^{E} \frac{c_i}{\delta^{i-1}} - \beta \sum_{i=1}^{E} c_i \log c_i \quad \text{s.t.} \quad \sum_{i=1}^{E} c_i = 1, \quad \sum_{i=1}^{E} \frac{c_i}{2^{E-i}} = e_c, \quad 0 \le c_i \le 1
```

where:
- $c_i$: Share of tokens for expert $i$. $e_c$: Effective capacity, the compute budget as a fraction of the full model dimension.
- $\beta = 10$, $\delta = 2$. Solved with SLSQP.
- As printed, the first term weights smaller experts more, although the text says it favours larger ones.

### Cost

- **Compute**: A token's in and out projections scale with $d_j / D$ (follows from the slicing), so the budget is set by the shares $c$.
- **Parameters**: The backbone's own matrices, shared by all experts. Only a linear router and $\alpha$ are added.
- **Training overhead**: No surrogate model. Matching the baseline's training FLOPs takes more epochs, and video needs a nested model pretrained with a loss per size.

## Training Flow

### Training Flow Steps

1. Images: train from random initialization. Video: pretrain MatViViT with separate losses at all four sizes, then finetune with MoNE.
2. Route once at the first layer, assign tokens by Expert Preferred Routing, and train on the classification loss.
3. To get one model for many budgets, sample $e_c$ from 0.15, 0.25, ..., 0.95 at every step.

### Training Flow Code

```python
expert_widths = [full_dim // 8, full_dim // 4, full_dim // 2, full_dim]

def expert_preferred_routing(probabilities, shares):  # probabilities: (experts, tokens)
    token_count = probabilities.shape[1]
    assignment = zeros(token_count)  # rounding leftovers stay on the smallest expert
    open_scores = probabilities.clone()
    for expert_id in reversed(range(len(shares))):  # largest first, for the important tokens
        picked = top_k_indices(open_scores[expert_id], floor(shares[expert_id] * token_count))
        assignment[picked] = expert_id
        open_scores[:, picked] = 0  # one expert per token
    return assignment

def nested_mlp(token, mlp, width):
    hidden = gelu(token[:width] @ mlp.in_weight[:width])  # hidden size stays 4 * full_dim
    return pad_with_zeros(hidden @ mlp.out_weight[:width].T, full_dim)

def mone_forward(model, image, effective_capacity):
    shares = solve_capacity_shares(effective_capacity)
    tokens = model.embed(image)
    probabilities = softmax(model.router(tokens), dim=-1)
    assignment = expert_preferred_routing(probabilities.T, shares)
    widths = expert_widths[assignment]
    scale = 1 + model.alpha * probabilities[range(len(tokens)), assignment]  # router's only gradient path
    for block in model.blocks:
        tokens = tokens + block.nested_attention(block.attention_norm(tokens), widths)
        mlp_out = stack([nested_mlp(token, block.mlp, width) for token, width in zip(block.mlp_norm(tokens), widths)])
        tokens = tokens + scale[:, None] * mlp_out
    return model.classifier(tokens.mean(dim=0))

for images, labels in training_data:
    capacity = random_capacity() if train_adaptive else fixed_capacity
    update(model, classification_loss(mone_forward(model, images, capacity), labels))
```

## Inference Flow

### Inference Flow Steps

1. Turn the FLOP budget into $e_c$, then into token shares.
2. Route at the first layer and reuse the assignment in all layers.
3. For video, route each frame's tokens separately in the spatial transformer; the temporal one stays full size.

### Inference Flow Code

```python
def classify(model, image, flop_budget):
    return mone_forward(model, image, capacity_for_budget(flop_budget))  # no retraining per budget
```

## Experiments

### List of Experiments

1. Image classification on ImageNet-21K at three ViT sizes (Section 5, Figure 3)
2. Training at equal FLOPs on S/16 (Section 5, Figure 3a)
3. Video classification on Kinetics-400 and Something-Something-v2 (Section 5, Figure 4)
4. Evaluating at capacities other than the training one (Section 5, Figure 5)
5. Router position (Section 6, Figure 6a)
6. Number of routers (Section 6, Figure 6b)
7. Learned router against random routing (Section 6, Figure 6c)
8. Which tokens reach the full model (Section 6, Figure 7)
9. Capacity allocation methods (Section 6, Table 1)

## Proofs

### List of Proofs

None in the paper.
