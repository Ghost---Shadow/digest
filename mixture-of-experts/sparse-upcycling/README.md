# Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints

## Meta

* **Name**: [SPARSE UPCYCLING: TRAINING MIXTURE-OF-EXPERTS FROM DENSE CHECKPOINTS](https://arxiv.org/abs/2212.05055)
* **Journal**: ICLR
* **Year**: 2023
* **Authors**: 
  1. Georgia Institute of Technology
  2. Google Research
* **Code**: [Vision](https://github.com/google-research/vmoe), [Language](https://github.com/google-research/t5x/tree/main/t5x/contrib/moe)
* **One-liner**: Turn a trained dense Transformer into an MoE by copying each chosen MLP into every expert, adding a new router, and continuing to train.
* **Model**: T5 Base, Large and XL; Vision Transformer B/32, B/16, L/32 and L/16
* **Datasets**: C4 and SuperGLUE; JFT-300M and ImageNet
* **Baselines**: Continued dense training, MoE trained from scratch, warm starting a deeper dense model

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Half of the MLPs become 32 experts each. In ViT and the T5 encoder, each expert picks its $2n/32$ most probable tokens (Expert Choice), 2 experts per token on average. In the T5 decoder, each token picks its top 2 experts.
- **Skipped:** All other token and expert pairs. Under Expert Choice a token can be picked by several experts or by none, and then its MoE output is zero.
- **Router gradient:** The task loss reaches the router through the probabilities that weight the used experts. ViT renormalizes them per token, so a token with one expert sends none. The T5 decoder adds a load balancing loss (0.01).

### Upcycling Initialization

```math
\theta^{expert}_e = \theta^{MLP} \text{ for } e = 1, \dots, E, \qquad \theta^{router} \sim \mathcal{N}(0, 0.02^2)
```

where:
- $E = 32$ experts per upcycled layer.
- Attention, normalization, embedding, output and remaining MLP weights are copied unchanged.

### Expert Choice Routing

```math
y_i = \sum_{e : i \in \text{Top}_T(R_{:,e})} R_{ie} \thinspace \text{MLP}_e(x_i), \qquad T = C \thinspace \frac{n}{E}
```

where:
- $R$: Router probabilities, tokens by experts, each row summing to 1.
- $n$: Tokens in a routing group. $C = 2$: Capacity factor.

### Weight Normalization (vision only)

```math
\bar{w}_{ie} = \frac{w_{ie}}{\sum_{f} w_{if}}
```

where:
- $w_{ie}$: $R_{ie}$ if expert $e$ picked token $i$, else 0. A token picked by nobody keeps all zeros.
- At initialization every expert equals the MLP, so a picked token gets exactly the dense MLP output.

### Cost

- **Compute**: With $C = 1$, close to the dense model plus the router. With $C = 2$, each MoE layer does about two MLP passes per token.
- **Parameters**: B/16 goes from 100M to 978M, L/16 from 322M to 3.44B, T5 Base from 248M to 2.00B, Large from 783M to 7.22B, XL from 2.85B to 26.26B. MoE layers are 6 of 12 (B and Base) or 12 of 24.
- **Training overhead**: The extra budget studied is 20% to 100% of the dense training cost.

## Training Flow

### Training Flow Steps

1. Take a dense checkpoint (for ViT, one halfway through the total epochs).
2. Copy each chosen MLP into 32 experts and add a random router.
3. Continue training with the original hyperparameters; ViT also restores the optimizer state.

### Training Flow Code

```python
def upcycle(dense_model, expert_count=32):
    model = copy(dense_model)  # block count and shapes stay the same
    for block in half_of_the_blocks(model):  # T5: every other block, starting with the second
        block.experts = [copy(block.mlp) for _ in range(expert_count)]
        block.router = new_router(std=0.02)  # the dense model has nothing to copy it from
    return model

def expert_choice_layer(tokens, router, experts, capacity=2, normalize=False):  # one routing group
    probabilities = softmax(router(tokens))  # (tokens, experts)
    tokens_per_expert = capacity * len(tokens) // len(experts)
    weights = zeros_like(probabilities)
    for expert_id in range(len(experts)):  # experts choose, so their load is always even
        picked = top_k_indices(probabilities[:, expert_id], tokens_per_expert)
        weights[picked, expert_id] = probabilities[picked, expert_id]
    if normalize:  # ViT: a token used to get one full MLP, so keep its total weight at 1
        totals = weights.sum(dim=1, keepdim=True)
        weights /= where(totals > 0, totals, 1)
    return sum(weights[:, expert_id, None] * expert(tokens) for expert_id, expert in enumerate(experts))

model = upcycle(dense_checkpoint)
optimizer = new_adafactor(model)
if is_vision:
    restore_state(optimizer, dense_checkpoint)  # helped ViT but not T5; the router has none
for batch in pretraining_data:  # the learning rate schedule carries on where it stopped
    loss = task_loss(model, batch)
    if is_language:  # decoder top-2 routing does not balance experts by itself
        loss += 0.01 * decoder_load_balancing_loss(model)
    loss.backward()
    optimizer.step()
```

## Inference Flow

### Inference Flow Steps

1. ViT and the T5 encoder route a group of tokens by Expert Choice.
2. The T5 decoder routes each token to its top 2 experts, because it decodes one token at a time.

### Inference Flow Code

```python
def moe_layer(tokens, block, is_decoder):
    if is_decoder:  # same rule as in training, and it works for a single token
        return top_k_layer(tokens, block.router, block.experts, top_k=2)
    return expert_choice_layer(tokens, block.router, block.experts, normalize=is_vision)
```

## Experiments

### List of Experiments

1. Pretraining quality against extra compute, upcycling and dense continuation (Section 4.2.1, Figure 2)
2. Finetuning on ImageNet and SuperGLUE (Section 4.2.1, Figure 3)
3. Upcycling against MoE trained from scratch (Section 4.2.1, Figure 4)
4. Upcycling against warm starting a deeper dense model (Section 4.2.1, Figure 5)
5. Amount of dense pretraining before upcycling (Section 4.2.2, Figure 6)
6. Router type (Appendix B.1, Table 2, Figure 8)
7. Capacity factor, number of experts and number of MoE layers (Appendix B.2-B.4, Figures 9-12)
8. Expert initialization and optimizer state reuse (Appendix B.5-B.6, Figures 13-14)
9. Router weight normalization (Appendix B.7, Table 3)
10. Performance immediately after upcycling (Appendix B.8, Figures 15-18)
11. Changes that did not help, such as added noise (Appendix B.9)

## Proofs

### List of Proofs

None in the paper.
