# MatFormer: Nested Transformer for Elastic Inference

## Meta

* **Name**: [MATFORMER: NESTED TRANSFORMER FOR ELASTIC INFERENCE](https://arxiv.org/abs/2310.07707)
* **Journal**: NeurIPS
* **Year**: 2024
* **Authors**: 
  1. Google DeepMind
  2. University of Texas at Austin
  3. University of Washington
  4. Harvard University
* **Code**: [Project Website](https://devvrit.github.io/matformer/)
* **One-liner**: Nest four FFN sizes inside each Transformer block, train one sampled size per step, and mix sizes across layers to get many smaller models.
* **Model**: MatLM (decoder-only, 78M to 850M parameters) and MatViT (B/16 and L/16)
* **Datasets**: Proprietary language pretraining data with 25 English evaluation tasks; ImageNet-1K and ImageNet-21K
* **Baselines**: Independently trained Transformers of each size, DynaBERT, Once-for-All

## Formulas

### Weight Matrix

![Which weights the model uses](weight_matrix.png)

- **Used:** Size $i$ uses the first $m_i$ rows (neurons) of both FFN matrices, with all columns. In the 850M model (width 1,536, 16 layers), S, M, L and XL use the first 768, 1,536, 3,072 and 6,144 rows. Attention and embeddings are shared in full.
- **Unused:** Rows from $m_i$ to 6,144. Nothing is added or thrown away, and XL is an ordinary Transformer.
- **Training:** Trained from scratch, one size per step, used in all layers. A row gets gradient whenever the sampled size contains it, so with uniform sampling rows 0-767 learn in every step and rows 3,072-6,143 in a quarter of them (XL steps).

### Nested FFN

$$
T_i(x) = \sigma\big(x \cdot W_1[0 : m_i]^{\top}\big) \cdot W_2[0 : m_i]
$$

where:
- $x$: One token's representation of size $d_{model}$. $W_1$, $W_2$: FFN matrices of shape $d_{ff} \times d_{model}$, biases omitted.
- $m_i \in \lbrace d_{ff}/8, d_{ff}/4, d_{ff}/2, d_{ff} \rbrace$: Neurons of size $i$. $\sigma$: GELU or squared ReLU.

### Training Loss

$$
L_{sampling}(x, y) = L(M_i(x), y), \qquad i \sim \lbrace p_1, \ldots, p_g \rbrace
$$

where:
- $M_i$: The model that uses size $i$ in every layer. $g = 4$.
- $p_i$: Sampling probability, uniform in most experiments.

### Cost

- **Compute**: A sub-model runs as an ordinary Transformer with smaller FFNs.
- **Parameters**: The 850M model (453M outside embeddings, 302M in FFNs) holds every sub-model. S has 582M in total.
- **Training**: Same compute and peak memory as training the four baselines separately. Against training XL alone, it is about 2.58 times the FLOPs (Appendix E.1).
- **Extra overhead**: No distillation and no architecture search.

## Training Flow

### Training Flow Steps

1. Choose four FFN sizes, at ratios 0.5, 1, 2 and 4 of the model width.
2. In each step, sample one size, use it in every layer, and take an ordinary gradient step on the task loss.

### Training Flow Code

```python
neuron_counts = {"S": 768, "M": 1536, "L": 3072, "XL": 6144}  # 850M model

def nested_ffn(x, layer, neuron_count):
    hidden = activation(x @ layer.input_weights[:neuron_count].T)  # a prefix, so sizes nest
    return hidden @ layer.output_weights[:neuron_count]

def forward(model, tokens, layer_sizes):
    hidden = model.embed(tokens)
    for layer, size in zip(model.layers, layer_sizes):
        hidden = hidden + layer.attention(layer.attention_norm(hidden))
        hidden = hidden + nested_ffn(layer.ffn_norm(hidden), layer, neuron_counts[size])
    return model.output_head(model.final_norm(hidden))

for tokens, targets in training_data:
    size = random_choice(list(neuron_counts))  # one size per step gives more updates than all four
    loss = cross_entropy(forward(model, tokens, [size] * 16), targets)
    loss.backward()
    optimizer_step()
```

## Inference Flow

### Inference Flow Steps

1. For a trained size, use it in every layer.
2. For a budget in between, apply Mix'n'Match: sizes never decrease with depth and differ as little as possible, because training only saw uniform sizes.

### Inference Flow Code

```python
def mix_and_match(parameter_budget, layer_count=16):
    smaller, larger = neighbouring_sizes(parameter_budget)  # adjacent sizes stay close to uniform
    sizes = [smaller] * layer_count
    for layer_index in reversed(range(layer_count)):  # larger blocks go to the deeper layers
        upgraded = sizes[:layer_index] + [larger] + sizes[layer_index + 1:]
        if parameter_count(upgraded) > parameter_budget:
            break
        sizes = upgraded
    return sizes

logits = forward(model, tokens, mix_and_match(parameter_budget))
```

## Experiments

### List of Experiments

1. 850M MatLM against baselines, DynaBERT and OFA (Section 4.1, Figure 2a-b)
2. Consistency of sub-models with XL (Section 4.1.1, Figure 2c; Appendix F.1, Figure 7)
3. Mix'n'Match against architecture search (Section 4.1.1, Figure 6; Appendix D.1, Table 5)
4. Speculative decoding with S drafting for XL (Section 4.1.1, Table 2)
5. Scaling from 78M to 850M (Section 4.1.2, Figure 3, Table 3; Appendix E, Figures 9-11)
6. MatViT image classification (Section 4.2.1, Figure 4)
7. Adaptive image retrieval (Section 4.2.2, Figure 5; Appendix G.2, Table 8)
8. Nesting attention heads instead of the FFN (Appendix F.2, Figure 8)
9. Sampling probabilities of the sizes (Appendix F.3, Table 6)
10. MatFormer in pretraining against finetuning (Appendix G.1, Table 7)

## Proofs

### List of Proofs

None in the paper.
