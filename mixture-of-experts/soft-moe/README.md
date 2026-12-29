# From Sparse to Soft Mixtures of Experts

## Meta

* **Name**: [FROM SPARSE TO SOFT MIXTURES OF EXPERTS](https://arxiv.org/abs/2308.00951)
* **Journal**: ICLR
* **Year**: 2024
* **Authors**: 
  1. Google DeepMind
* **Code**: [GitHub Repository](https://github.com/google-research/vmoe)
* **One-liner**: Instead of choosing experts for each token, give each expert a few slots that are learned weighted averages of all tokens, so there is no discrete choice to train through.
* **Model**: Soft MoE Vision Transformers from S to H, with MoE layers usually in the second half
* **Datasets**: JFT-4B, ImageNet-1k, WebLI, LAION-400M; evaluated also on CIFAR-100, Pet, COCO
* **Baselines**: Dense ViT, Tokens Choice (top-k with Batch Priority Routing), Experts Choice

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** Every token with every slot, hence every expert. Each slot input is a weighted average of all tokens, and each token output is a weighted average of all slot outputs.
- **Skipped:** No token-expert pair. The saving is that each expert runs on its own few slots instead of on every token.
- **Router gradient:** The task loss reaches every token-slot score, through both the dispatch and the combine weight. No auxiliary loss, sampling or straight-through.

### Dispatch and Combine Weights

```math
D_{ij} = \frac{\exp((X \Phi)_{ij})}{\sum_{i'=1}^{m} \exp((X \Phi)_{i'j})}, \qquad
C_{ij} = \frac{\exp((X \Phi)_{ij})}{\sum_{j'=1}^{n p} \exp((X \Phi)_{ij'})}
```

where:
- $X \in \mathbb{R}^{m \times d}$: The $m$ tokens of one sequence, of size $d$.
- $\Phi \in \mathbb{R}^{d \times (n p)}$: One learned vector per slot, for $n$ experts with $p$ slots each.
- $D$: Dispatch weights, a softmax over tokens, so each slot's weights sum to 1.
- $C$: Combine weights, a softmax over slots of the same scores, so each token's weights sum to 1.

### Slots and Output Tokens

$$
\tilde{X} = D^{T} X, \qquad \tilde{Y}_j = f_{e(j)}(\tilde{X}_j), \qquad Y = C \thinspace \tilde{Y}
$$

where:
- $\tilde{X}, \tilde{Y} \in \mathbb{R}^{(n p) \times d}$: Input and output slots.
- $f_{e(j)}$: The expert that owns slot $j$. Each expert owns $p$ slots.
- $Y \in \mathbb{R}^{m \times d}$: Output tokens, as many as came in.

### Normalized Scores

$$
\text{scores} = \hat{X} \thinspace (s \thinspace \hat{\Phi})
$$

where:
- $\hat{X}$: Each token scaled to unit L2 norm. $\hat{\Phi}$: Each slot vector scaled to unit L2 norm. $s$: Trainable scalar.
- These replace $X \Phi$ inside both softmaxes. Slots still average the unnormalized $X$.
- Without this, softmax after LayerNorm approaches one-hot as $d$ grows.

### Cost

- **Compute**: $O(mnpd + npc)$, with $c$ the cost of one expert on one vector. With $p = O(m/n)$ this is $O(m^2 d + mc)$, and the first term matches single-headed self-attention.
- **Experts**: FLOPs depend on the total slots $np$, not on the number of experts. Matching $np$ to $m$ matches the FLOPs of the dense model.
- **Parameters**: The router holds $npd$ values plus one scalar. Many experts make the model, and its memory, large.
- **Against top-k**: No sorting or top-k, no token dropping, and no load imbalance.

## Training Flow

### Training Flow Steps

1. Replace a subset of the ViT's MLP blocks, typically the second half, with Soft MoE layers.
2. Pretrain with the task loss alone, on JFT-4B for the main results.
3. Finetune on the target task, such as ImageNet-1k.

### Training Flow Code

```python
def soft_moe_layer(tokens, slot_vectors, scale, experts, slots_per_expert):
    # Unit norms bound the scores, or the softmax collapses to one-hot in wide models
    scores = l2_normalize(tokens, dim=1) @ (scale * l2_normalize(slot_vectors, dim=0))
    dispatch = softmax(scores, dim=0)
    combine = softmax(scores, dim=1)
    slot_inputs = dispatch.T @ tokens
    slot_outputs = concat([expert(own_slots) for expert, own_slots
                           in zip(experts, split(slot_inputs, slots_per_expert))])
    return combine @ slot_outputs

for images, labels in loader:
    loss = cross_entropy(model(images), labels)  # no balancing loss: every slot is always filled
    loss.backward()  # every weight is continuous, so ordinary backpropagation trains the router
    optimizer.step()
    optimizer.zero_grad()
```

## Inference Flow

### Inference Flow Steps

1. Run the same soft assignment as in training, with no sorting, capacity limit or dropping.
2. The whole sequence is needed at once. Autoregressive decoding is left as future work, since mixing tokens has to respect causality.

### Inference Flow Code

```python
def moe_forward(tokens):
    # Only this sequence's tokens are mixed, so the result does not depend on the rest of the batch
    return soft_moe_layer(tokens, slot_vectors, scale, experts, slots_per_expert)
```

## Experiments

### List of Experiments

1. Cost against performance Pareto frontiers (Section 3.3, Figure 3, Appendix J)
2. Long training and inference-optimized models (Section 3.4, Figures 4 and 5, Table 1)
3. Number of slots and experts (Section 3.5, Figure 6)
4. Routing ablations (Section 3.6, Table 2, Appendix A, Figure 7)
5. Image-text contrastive transfer (Section 4, Table 3)
6. Token dropping in sparse MoEs (Appendix B, Figures 8-11)
7. More slots per expert (Appendix C, Figure 12)
8. Placement of MoE layers (Appendix D, Tables 4-6)
9. Softmax collapse after LayerNorm (Appendix E.2, Figures 13 and 14)
10. Pretraining from scratch on LAION-400M (Appendix F.1, Figure 15)
11. Batch Priority Routing for Tokens Choice (Appendix F.2, Table 7)
12. More experts at a fixed number of slots (Appendix F.3, Figures 17, 18 and 23)
13. Inspection of dispatch and combine weights (Appendices G and H, Figures 24-27)
14. Correlation between slot vectors (Appendix I, Figures 28-30)

## Proofs

### List of Proofs

* **Appendix E.1**: Softmax applied after LayerNorm tends to one-hot as the model dimension grows
