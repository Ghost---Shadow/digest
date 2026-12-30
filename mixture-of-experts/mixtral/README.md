# Mixtral of Experts

## Meta

* **Name**: [MIXTRAL OF EXPERTS](https://arxiv.org/abs/2401.04088)
* **Journal**: arXiv
* **Year**: 2024
* **Authors**: 
  1. Mistral AI
* **Code**: [GitHub Repository](https://github.com/mistralai/mistral-src)
* **One-liner**: Mistral 7B with every feedforward block replaced by 8 experts, of which a router runs 2 per token.
* **Model**: Mixtral 8x7B (32 layers, 8 experts per layer, 2 active, 47B total and 13B active parameters, 32k context) and Mixtral 8x7B Instruct
* **Datasets**: Multilingual pretraining data, an instruction dataset and a paired feedback dataset (none named)
* **Baselines**: Llama 2 7B/13B/70B, Llama 1 33B, Mistral 7B, GPT-3.5; for Instruct also GPT-3.5 Turbo, Claude-2.1, Gemini Pro and Llama 2 70B chat

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** In all 32 layers, each token picks the 2 of 8 experts with the highest router logits. Their weights are a softmax over those 2 logits only, so they sum to 1.
- **Skipped:** The token's other 6 experts. There is no shared expert, and no capacity limit or token dropping is described.
- **Router gradient:** Through this formula, the task loss reaches only the 2 chosen logits. The top-2 choice passes no gradient, and the paper states no auxiliary router loss.

### MoE Layer

```math
y = \sum_{i=0}^{n-1} \text{Softmax}(\text{Top2}(x \cdot W_g))_i \cdot \text{SwiGLU}_i(x)
```

where:
- $x$: One token's representation. $y$: The layer output.
- $W_g$: Router weights, one linear layer giving $n = 8$ logits.
- $\text{Top2}$: Keeps the 2 largest logits and sets the rest to $-\infty$.
- $\text{SwiGLU}_i$: Expert $i$, a standard feedforward block with its own weights.

### Router Gradient (follows from the MoE Layer)

```math
\frac{\partial L}{\partial \ell_a} = p_a p_b \left( \frac{\partial L}{\partial y} \cdot (E_a(x) - E_b(x)) \right) = - \frac{\partial L}{\partial \ell_b}, \qquad \frac{\partial L}{\partial \ell_j} = 0 \quad (j \neq a, b)
```

where:
- $\ell = x \cdot W_g$: Router logits. $a, b$: The 2 chosen experts, with outputs $E_a(x), E_b(x)$ and weights $p_a, p_b$.
- The router only learns which of the two chosen experts should weigh more. Only their 2 columns of $W_g$ get gradient from this token at this layer.

### Cost

- **Compute**: 13B active parameters per token. Each layer runs 2 feedforward blocks where Mistral 7B runs 1.
- **Parameters**: 47B stored. From Table 1, each expert has about 176M weights (3 by 4,096 by 14,336) and each router 32,768.
- **Training overhead**: Not reported.
- **Serving overhead**: Memory for all 47B parameters, routing, and extra memory loads with several experts per device, so it suits batched workloads. Expert parallelism needs balanced experts.

## Training Flow

### Training Flow Steps

1. Pretrain with every FFN replaced by the MoE layer, on 32k contexts with much more multilingual data than Mistral 7B. The loss, optimizer and load balancing are not described.
2. Fine tune on an instruction dataset.
3. Apply Direct Preference Optimization on a paired feedback dataset.

### Training Flow Code

```python
def moe_layer(tokens, router_weights, experts, top_k=2):
    logits = tokens @ router_weights  # (tokens, 8 experts)
    top_logits, chosen = top_k_values_and_indices(logits, top_k)
    weights = softmax(top_logits)  # over the chosen two only, so unchosen logits get no gradient
    outputs = zeros_like(tokens)
    for expert_id, expert in enumerate(experts):
        picked, slot = where(chosen == expert_id)  # any number of tokens, no capacity is described
        outputs[picked] += weights[picked, slot, None] * expert(tokens[picked])
    return outputs

for batch in pretraining_data:
    # the paper gives no training loss; next token cross entropy is assumed, with no auxiliary term
    loss = cross_entropy(model(batch), next_tokens(batch))
    loss.backward()  # the router learns here, from how its two weights changed the output
    optimizer.step()

supervised_finetune(model, instruction_data)
direct_preference_optimization(model, paired_feedback_data)
```

## Inference Flow

### Inference Flow Steps

1. Route each token in each layer to its top 2 experts, so the pair can differ at every token and layer.
2. Run only those experts, for example with the Megablocks kernels in vLLM, which handle uneven token counts.

### Inference Flow Code

```python
def forward(model, tokens):
    hidden = model.embed(tokens)
    for layer in model.layers:
        hidden = hidden + layer.attention(layer.attention_norm(hidden))
        hidden = hidden + moe_layer(layer.moe_norm(hidden), layer.router_weights, layer.experts)
    return model.output_head(model.final_norm(hidden))
```

## Experiments

### List of Experiments

1. Base model benchmarks against Llama models (Section 3, Figures 2-3, Table 2)
2. Comparison with Llama 2 70B and GPT-3.5 (Section 3, Table 3)
3. French, German, Spanish and Italian benchmarks (Section 3.1, Table 4)
4. Passkey retrieval and perplexity against context length (Section 3.2, Figure 4)
5. Bias on BBQ and BOLD (Section 3.3, Figure 5)
6. Instruct model on MT-Bench and LMSys human evaluation (Section 4, Table 3, Figure 6)
7. Expert selection by domain (Section 5, Figure 7; Appendix, Figure 9)
8. Expert choice highlighted token by token (Section 5, Figure 8)
9. Consecutive tokens assigned to the same expert (Section 5, Table 5; Appendix, Figure 10)

## Proofs

### List of Proofs

None in the paper.
