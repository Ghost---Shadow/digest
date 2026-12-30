# Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity

## Meta

* **Name**: [SWITCH TRANSFORMERS: SCALING TO TRILLION PARAMETER MODELS WITH SIMPLE AND EFFICIENT SPARSITY](https://arxiv.org/abs/2101.03961)
* **Journal**: JMLR
* **Year**: 2022
* **Authors**: 
  1. Google
* **Code**: [T5X (JAX)](https://github.com/google-research/t5x), [Mesh TensorFlow](https://github.com/tensorflow/mesh/blob/master/mesh_tensorflow/transformer/moe.py)
* **One-liner**: Route each token to just one expert, with a simple balancing loss and fixed expert capacity, to train sparse Transformers of up to 1.6T parameters.
* **Model**: Switch-Base, Large, XXL and C (7B to 1.6T parameters)
* **Datasets**: C4 and mC4; GLUE, SuperGLUE, SQuAD, CNNDM, XSum, ANLI, ARC, Winogrande, closed-book QA
* **Baselines**: T5-Base, T5-Large, T5-XXL, mT5-Base and a top-2 MoE Transformer

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** In each Switch layer, a token runs 1 expert of N, the one with the highest router probability. N is 128 (Base, Large), 64 (XXL) or 2048 (C).
- **Skipped:** The other N-1 experts. A token over its expert's capacity runs none and passes on through the residual connection.
- **Router gradient:** The task loss reaches all N logits through the softmax behind the one gate value. The balancing loss also reaches all N, for dropped tokens too. The argmax and capacity mask pass no gradient.

### Switch Routing

```math
p(x) = \text{softmax}(W_r \cdot x), \qquad y = p_{i^*}(x) \thinspace E_{i^*}(x), \qquad i^* = \arg\max_i p_i(x)
```

where:
- $x$: One token. $W_r$: Router weights. $E_i$: Expert $i$, a feedforward network that replaces the dense one.
- The softmax is over all $N$ experts, so the gate $p_{i^*}$ depends on every logit even with one expert.

### Load Balancing Loss

$$L_{balance} = \alpha \cdot N \sum_{i=1}^{N} f_i P_i, \qquad f_i = \frac{1}{T} \sum_{x} \mathbf{1}[\arg\max p(x) = i], \qquad P_i = \frac{1}{T} \sum_{x} p_i(x)$$

where:
- $f_i$: Fraction of the $T$ tokens sent to expert $i$ (a count, no gradient). $P_i$: Its share of router probability (carries the gradient).
- $\alpha = 0.01$. One term is added per Switch layer.

### Router Gradient (follows from the two above)

```math
\frac{\partial L_{CE}}{\partial h_j} = \left(\frac{\partial L_{CE}}{\partial y} \cdot E_{i^*}(x)\right) p_{i^*} (\delta_{i^* j} - p_j), \qquad \frac{\partial L_{balance}}{\partial h_j} = \frac{\alpha N}{T} \thinspace p_j \left(f_j - \sum_i f_i p_i\right)
```

where:
- $h = W_r \cdot x$: Router logits. $\delta_{i^* j}$ is 1 if $j = i^*$, else 0. $L_{CE}$: Task cross entropy.
- Only the chosen expert is judged. The second gradient lowers the logits of experts that got more tokens than average.

### Expert Capacity

$$\text{capacity} = \frac{\text{tokens per batch}}{N} \times \text{capacity factor}$$

where:
- Tensor shapes are static, so each expert takes exactly this many token slots. Spare slots are padding, overflow tokens are dropped.

### Cost

- **Compute**: One expert per token, so FLOPs stay about flat as $N$ grows. The router costs $O(d_{model} \times N)$ per token.
- **Parameters**: Each Switch layer holds $N \times 2 \thinspace d_{model} \thinspace d_{ff}$ expert weights and $d_{model} \times N$ router weights. Switch layers replace every other FFN (every FFN in Switch-C).
- **Communication**: Tokens go to experts and back by all-to-all, growing with $N$, capacity and $d_{model}$.
- **Training overhead**: The router runs in float32 and the rest in bfloat16. Padding slots waste compute and memory.

## Training Flow

### Training Flow Steps

1. Initialize from a truncated normal with a tenth of the usual scale.
2. Route each token to one expert, with input jitter for exploration, and drop overflow.
3. Pretrain with cross entropy plus each Switch layer's balancing loss.
4. Fine-tune with more dropout inside the experts (0.4) than elsewhere (0.1).

### Training Flow Code

```python
def router(tokens, router_weights, capacity, training):
    if training:
        # exploration: the router never sees how an unchosen expert would have done
        tokens = tokens * random_uniform(1 - jitter, 1 + jitter, tokens.shape)
    logits = to_float32(tokens @ router_weights)  # bfloat16 routing diverged
    probabilities = softmax(logits)  # over all experts, so every logit gets gradient
    gate, expert_index = top_1(probabilities)
    chosen = one_hot(expert_index, expert_count)
    token_fraction = chosen.mean(dim=0)  # a count, so only mean_probability is trained
    mean_probability = probabilities.mean(dim=0)
    # counted before dropping, so overflowing experts are still pushed down
    balance_loss = expert_count * sum(token_fraction * mean_probability)
    fits = cumulative_sum(chosen, dim=0) * chosen <= capacity
    gate = gate * (chosen * fits).sum(dim=1)  # zero gate: a dropped token adds nothing
    return to_bfloat16(gate), expert_index, fits, balance_loss

def switch_layer(tokens, router_weights, experts, capacity_factor, training):
    capacity = int(len(tokens) / len(experts) * capacity_factor)  # static shapes need a fixed size
    gate, expert_index, fits, balance_loss = router(tokens, router_weights, capacity, training)
    outputs = zeros_like(tokens)
    for expert_id, expert in enumerate(experts):
        picked = where((expert_index == expert_id) & fits[:, expert_id])
        outputs[picked] = gate[picked, None] * expert(tokens[picked])
    return outputs, balance_loss

for batch in training_data:
    logits, balance_losses = model(batch, training=True)  # the residual carries dropped tokens
    loss = cross_entropy(logits, batch.targets) + 0.01 * sum(balance_losses)
    loss.backward()
    optimizer_step(model)
```

## Inference Flow

### Inference Flow Steps

1. Turn the jitter off and send each token to its highest-probability expert.
2. Scale that expert's output by the gate. Capacity limits still apply in the static-shape implementation.

### Inference Flow Code

```python
def forward(model, tokens):
    hidden = model.embed(tokens)
    for block in model.blocks:
        hidden = hidden + block.attention(block.attention_norm(hidden))
        normed = block.ffn_norm(hidden)
        if block.is_switch:
            update = switch_layer(normed, block.router_weights, block.experts,
                                  model.capacity_factor, training=False)[0]
        else:
            update = block.dense_ffn(normed)
        hidden = hidden + update
    return model.output_head(model.final_norm(hidden))
```

## Experiments

### List of Experiments

1. Switch against top-2 MoE and dense models at several capacity factors (Section 2.3, Table 1)
2. Selective precision (Section 2.4, Table 2)
3. Initialization scale (Section 2.4, Table 3)
4. Fine-tuning dropout and expert dropout (Section 2.4, Table 4)
5. Scaling with expert count, per step and per wall-clock time (Sections 3.1-3.2, Figures 1, 4, 5)
6. Against a larger dense model (Section 3.3, Figure 6)
7. Fine-tuning on downstream tasks (Section 4.1, Table 5)
8. Distillation into dense models (Section 4.2, Tables 6-8)
9. Multilingual pretraining on 101 languages (Section 4.3, Figures 7-8)
10. Models up to 1.6T parameters, pretraining and downstream (Section 5.6, Table 9)
11. Switch layers in self-attention (Appendix A, Table 10)
12. Rerouting overflow tokens, No-Token-Left-Behind (Appendix B, Figure 11)
13. Router exploration strategies (Appendix C, Table 11)
14. Very few experts (Appendix D, Figure 12)
15. Pretraining quality against downstream quality (Appendix E, Figure 13)

## Proofs

### List of Proofs

None in the paper.
