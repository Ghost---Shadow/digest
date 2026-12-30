# FLEXTRON: Many-in-One Flexible Large Language Model

## Meta

* **Name**: [FLEXTRON: MANY-IN-ONE FLEXIBLE LARGE LANGUAGE MODEL](https://arxiv.org/abs/2406.10260)
* **Journal**: ICML
* **Year**: 2024
* **Authors**: 
  1. NVIDIA
  2. The University of Texas at Austin
* **Code**: None given in the paper
* **One-liner**: Converts a trained LLM into one nested network whose routers pick how many MLP neurons and attention heads each layer uses, given a latency target and optionally the token.
* **Model**: FLEXTRON versions of GPT3-2B (24 layers), GPT3-8B (32 layers) and Llama2-7B (32 layers)
* **Datasets**: Domain data of the base models and Nemotron-4 curated data for training; ARC-easy, LAMBADA, PIQA, WinoGrande, MMLU and HellaSwag for evaluation
* **Baselines**: MatFormer, smaller pretrained models, Pythia, OpenLLaMA, and compression methods (Sheared-LLaMA, Compresso, LLM-Pruner, SliceGPT, LaCo, NutePrune)

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** In each elastic layer (MLP or attention) a token runs one of 4 nested experts: the first neurons or heads of the importance-sorted weights (25%, 50%, 75% or 100%). The static router picks from the latency target alone, so all tokens match; the dynamic router also reads the token's hidden state.
- **Skipped:** The neurons or heads after the chosen prefix. Experts have no weights of their own, and the largest one is the whole layer.
- **Router gradient:** Always the latency loss. The language loss arrives through a surrogate model, only while the surrogate's error is below a threshold. In joint tuning, routers and LLM train together. The paper does not say how gradient passes the argmax.

### Sorted Elastic Layers

```math
F^{(i)}_{head} = \sum_{X} \Vert \text{Attn}(X W^{Q,i}, X W^{K,i}, X W^{V,i}) \Vert_1, \qquad F^{(i)}_{neuron} = \sum_{X} \Vert X (W^{(1),i})^{\top} \Vert_1
```

```math
\text{MLP}^j(x) = \sigma \left( x (I_{d_j} W^{(1)})^{\top} \right) (I_{d_j} W^{(2)}), \qquad \text{MHA}^j(x) = \text{Concat}(head_1, \ldots, head_{d_j}) \thinspace (I_{d_j H} W^O)
```

where:
- $F$: Importance of head or neuron $i$, summed over hidden states $X$ from 512 samples. Units are sorted by it, largest first.
- $I_{d}$: Diagonal matrix with ones in the first $d$ places, in practice the slice `W[:d]`.
- $d_j$: Neurons or heads of expert $j$, increasing with $j$ up to the full layer. $H$: Head size.

### Router

```math
s_i = \arg\max R_i(T, h_i), \qquad R_i(T, h_i) = \sigma (T \cdot W + h_i W_{H_i}^{\top}) \thinspace W_{R_i}
```

where:
- $T$: Latency target. $h_i$: Hidden state entering layer $i$, projected to at most 128 dimensions.
- The static router is a small MLP $R_i(T)$ without $h_i$.

### Router Losses

```math
\mathcal{L} = \sum_t \mathcal{L}_{CE}(M_{s_t}) + \lambda \thinspace \mathcal{T}_T(M_{s_t}), \qquad \mathcal{T}_T = \sum_t \max (\text{Latency}(M_{s_t}) - T_t, 0), \qquad S(r) = \sigma (r W_{S_1}^{\top}) W_{S_2}
```

where:
- $M_{s_t}$: Sub-network chosen for latency target $T_t$. Latency comes from a lookup table.
- $S$: Surrogate model, a two-layer MLP that predicts the LLM's loss from $r$, the concatenated logits of all routers (plus the final hidden state for the dynamic router). It stands in for $\mathcal{L}_{CE}$ while routers are first trained.

### Cost

- **Compute**: MLP and attention projection work shrinks in proportion to the neurons or heads kept (follows from the slicing).
- **Parameters**: No extra expert weights. The routers are added; the surrogate is thrown away after router training.
- **Training overhead**: Four sub-networks per update in continued training (89.9B tokens), then 1.049B tokens of router tuning, plus 2.62B tokens of joint tuning for Llama2.

## Training Flow

### Training Flow Steps

1. Rank neurons and heads of the trained LLM and sort each layer by importance.
2. Continue training for 80,000 steps, each on the full model and 3 random sub-networks.
3. Freeze the LLM and train routers and surrogate for 1,000 steps.
4. Drop the surrogate and fine-tune routers and LLM jointly.

### Training Flow Code

```python
for layer in model.elastic_layers:  # MLP neurons or attention heads
    importance = sum(l1_norm_per_unit(layer.unit_outputs(batch)) for batch in ranking_samples)
    layer.permute_units(argsort(importance, descending=True))  # so a prefix is the best subset

for batch in continued_training_data:
    subnetworks = [full_sizes(model)] + [random_sizes(model) for _ in range(3)]  # too many to train all
    update(model, sum(cross_entropy(model(batch, sizes), batch.targets) for sizes in subnetworks))

freeze(model)
for batch in router_data:
    latency_target = sample_latency_target()  # the paper does not say how
    logits, sizes, router_logits, final_hidden = model.forward_routed(batch, latency_target)
    predicted_loss = surrogate(router_logits, final_hidden)  # final_hidden: dynamic router only
    surrogate_error = mean_squared_error(predicted_loss, cross_entropy(logits, batch.targets))
    router_loss = latency_weight * max(lookup_latency(sizes) - latency_target, 0)
    if surrogate_error < error_threshold:  # an inaccurate surrogate would mislead the routers
        router_loss += predicted_loss
    update(surrogate, surrogate_error)
    update(routers, router_loss)  # surrogate held fixed for this step
joint_tune(model, routers, language_loss_plus_latency_loss)  # LLM unfrozen again
```

## Inference Flow

### Inference Flow Steps

1. Give a latency target.
2. Each router picks a size: once per target (static) or per token (dynamic).
3. Run only that prefix of neurons or heads.

### Inference Flow Code

```python
def choose_size(router, latency_target, hidden=None):  # hidden is None for the static router
    if hidden is None:
        return argmax(router.latency_mlp(latency_target))
    embedding = latency_target * router.latency_weight + hidden @ router.hidden_projection.T
    return argmax(activation(embedding) @ router.output_weight)

def elastic_mlp(hidden, mlp, neuron_count):
    return activation(hidden @ mlp.up_weight[:neuron_count].T) @ mlp.down_weight[:neuron_count]

def elastic_attention(hidden, attention, head_count):
    heads = [attention.head(head_id, hidden) for head_id in range(head_count)]
    return concat(heads) @ attention.output_weight[:head_count * attention.head_size]
```

## Experiments

### List of Experiments

1. Downstream accuracy and latency against other models (Section 4.2, Tables 1-2, Figure 4)
2. Scaling-law fits of loss against latency and parameters (Section 4.2, Figure 5, Table 3)
3. Training token cost (Section 4.2, Table 4)
4. Which layers need their full size (Section 5.1, Figure 6)
5. Architectures found by the static router (Section 5.1, Figure 7; Appendix A, Figure 14)
6. Sub-network degradation and dynamic router choices by data domain (Section 5.1, Figures 8-9)
7. Sub-model loss during elastic continued training (Section 5.2, Figures 10-11)
8. Router training dynamics (Section 5.3, Figure 12)
9. Learned routers against random sub-networks (Section 5.4, Figure 13)
10. Importance sorting ablation (Section 5.5, Table 5)

## Proofs

### List of Proofs

None in the paper.
