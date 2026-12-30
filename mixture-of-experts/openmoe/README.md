# OpenMoE: An Early Effort on Open Mixture-of-Experts Language Models

## Meta

* **Name**: [OPENMOE: AN EARLY EFFORT ON OPEN MIXTURE-OF-EXPERTS LANGUAGE MODELS](https://arxiv.org/abs/2402.01739)
* **Journal**: ICML
* **Year**: 2024
* **Authors**: 
  1. National University of Singapore
  2. University of Edinburgh
  3. ETH Zurich
* **Code**: [GitHub Repository](https://github.com/XueFuzhao/OpenMoE)
* **One-liner**: Openly released decoder-only MoE language models with top-2 routing, plus an analysis of what their routers learn.
* **Model**: OpenMoE-Base/16E, OpenMoE-8B/32E (and its Chat version), OpenMoE-34B/32E
* **Datasets**: RedPajama, The Stack (deduplicated) and Wikipedia-en; WildChat for instruction tuning
* **Baselines**: TinyLLaMA-1.1B, OpenLLaMA-3B; GPT-3, BIG-G and BIG-G-Sparse (BigBench-Lite); GPT-J-6B (MT-Bench)

## Formulas

### Routing Matrix

![Which experts each token uses and which are skipped](routing_matrix.png)

- **Used:** In each MoE block, each token picks its 2 most probable experts (of 16 in Base/16E, of 32 in 8B/32E and 34B/32E), weighted by their softmax probabilities over all experts, with no renormalization in the formula. A dense FFN in the same block always runs.
- **Skipped:** All other experts. A chosen expert that is already at its capacity drops the token, so tokens late in a sequence are dropped more often.
- **Router gradient:** The task loss reaches the scores through the 2 used probabilities, the load balance loss through the routing probabilities, and the router z-loss through the scores directly. The top-2 choice and the token counts pass no gradient.

### Residual MoE Block

```math
\text{MoE}(x) = \sum_{i=1}^{E} g(x)_i \thinspace e_i(x), \qquad g(x) = \text{Top2}(\text{softmax}(f(x)))
```

```math
h' = h + \text{MHA}(\text{LN}_{att}(h)), \qquad h_{out} = \text{MoE}(x) + \text{FFN}(x) + h', \qquad x = \text{LN}_{ffn}(h')
```

where:
- $e_i$: Expert $i$, a SwiGLU feedforward network. $E$: Number of experts. $g(x)_i$ is zero outside the top 2.
- $f$: The router, a linear layer giving one score per expert.
- Only every 4th block (Base/16E, 34B/32E) or every 6th block (8B/32E) has the MoE term.

### Router Gradient (follows from the MoE Block)

```math
\frac{\partial L_{CE}}{\partial s_j} = \sum_{i \in \text{Top2}} \left( \frac{\partial L_{CE}}{\partial y} \cdot e_i(x) \right) p_i \thinspace (\delta_{ij} - p_j)
```

where:
- $s = f(x)$, $p = \text{softmax}(s)$, $y = \text{MoE}(x)$, and $\delta_{ij}$ is 1 if $i = j$, else 0.
- A dropped choice adds no term to $y$, so it has no term here.

### Training Loss

```math
L = L_{CE} + L_b + L_z, \qquad L_b = E \sum_{i=1}^{E} m_i P_i, \qquad m_i = \frac{1}{B} \sum_{j=1}^{B} h(x_j)_i, \qquad L_z = \frac{1}{B} \sum_{b=1}^{B} \left( \log \sum_{j=1}^{E} \exp(s_j^{(b)}) \right)^2
```

where:
- $h(x_j)$: Which experts token $j$ was sent to. $m_i$: Fraction of tokens sent to expert $i$, not differentiable.
- $P_i$: Softmax routing probability of expert $i$, which carries the gradient. $B$: Tokens in the batch.
- The equation shows no weights. Table 12 lists load balance 0.01, z-loss 0.001 and router z-loss 0.0001.

### Cost

- **Compute**: A MoE block runs 2 experts, the dense FFN and the router for each token.
- **Parameters** (total / active in the Transformer blocks): Base/16E 650M / 142M, 8B/32E 8.7B / 2.1B, 34B/32E 34B / 6.0B.
- **Training overhead**: Two auxiliary losses. Trained on 64 to 512 TPU v3 chips with Adafactor to save memory.

## Training Flow

### Training Flow Steps

1. Pretrain with the UL2 objective (prefix LM and span corruption) on a code-heavy mixture.
2. Switch to causal LM: 8B/32E after 390K steps (780B tokens), also cutting the code share; 34B/32E after 25K steps (50B tokens).
3. Optimize cross entropy plus both auxiliary losses with Adafactor (10K warmup steps, inverse square root decay).
4. For the Chat model, fine tune 8B/32E on GPT-4 responses from WildChat.

### Training Flow Code

```python
def moe_layer(tokens, router, experts, capacity, top_k=2):
    scores = router(tokens)  # (tokens, experts)
    probabilities = softmax(scores)  # over all experts, so unchosen scores also get gradient
    chosen = top_k_indices(probabilities, top_k)  # indices only, nothing flows through the choice
    outputs = zeros_like(tokens)
    for expert_id, expert in enumerate(experts):
        picked = tokens_that_chose(chosen, expert_id)[:capacity]  # position order: late tokens drop
        outputs[picked] += probabilities[picked, expert_id, None] * expert(tokens[picked])
    return outputs, scores, probabilities, chosen

def block(hidden, layer):
    hidden = hidden + layer.attention(layer.attention_norm(hidden))
    normed = layer.ffn_norm(hidden)
    update = layer.dense_ffn(normed)  # never routed, so dropped tokens are still processed
    if layer.has_moe:  # interleaved, as routing in every block costs more than it gains
        update = update + moe_layer(normed, layer.router, layer.experts, layer.capacity)[0]
    return hidden + update

def load_balancing_loss(probabilities, chosen):  # per MoE layer
    token_fraction = one_hot(chosen, expert_count).sum(dim=1).mean(dim=0)  # a count, no gradient
    mean_probability = probabilities.mean(dim=0)  # differentiable stand-in for the count
    return expert_count * sum(token_fraction * mean_probability)

def router_z_loss(scores):  # large scores cause round-off errors
    return mean(logsumexp(scores, dim=-1) ** 2)

for step, batch in enumerate(pretraining_data):
    example = ul2_example(batch) if step < ul2_steps else causal_example(batch)  # UL2 saturates later
    logits, router_records = model(example.inputs)
    loss = cross_entropy(logits, example.targets)
    # the paper does not say how the MoE layers' auxiliary losses are combined
    loss += 0.01 * combine_layers(load_balancing_loss, router_records)
    loss += 0.0001 * combine_layers(router_z_loss, router_records)
    loss.backward()  # the router learns from all three terms
    adafactor_step(model)
```

## Inference Flow

### Inference Flow Steps

1. Route each token in each MoE block to its top 2 experts, and always run the dense FFN.
2. Under a capacity limit, a full expert drops later tokens, more so on data unlike the pretraining mixture.

### Inference Flow Code

```python
def forward(model, tokens):
    hidden = model.embed(tokens)
    for layer in model.layers:
        hidden = block(hidden, layer)
    return model.output_head(model.final_norm(hidden))
```

## Experiments

### List of Experiments

1. Ablation of MoE, UL2, code data and tokenizer with Base/16E (Section 3.1, Table 3)
2. Validation loss and accuracy per pretraining domain (Section 3.1, Figure 1)
3. Token prediction accuracy during training and UL2 saturation (Section 3.2, Figure 2)
4. TriviaQA, HumanEval and WMT16 En-Ro (Section 3.3.1, Tables 4-6)
5. BigBench-Lite against relative cost (Section 3.3.1, Figure 3, Table 14)
6. 13 tasks of lm-evaluation-harness (Section 3.3.1, Table 7)
7. MT-Bench for the Chat model (Section 3.3.2, Figure 4, Table 8)
8. Routing by domain, programming language, natural language and task (Section 4.1, Figures 5-8)
9. Routing by position ID and token ID (Section 4.1, Figures 9-10; Appendix E, Figures 15-16)
10. Top tokens of each expert (Section 4.2, Table 9; Appendix F, Table 15)
11. Token routing across intermediate checkpoints (Section 4.2, Figure 11)
12. Token drop by position, before and after instruction tuning (Section 4.3, Figure 12)
13. Token routing and token drop in Mixtral and DeepSeek-MoE (Section 4.4, Figures 13-14)
14. umT5 against LLaMA tokenizer (Section 5, Table 10)

## Proofs

### List of Proofs

None in the paper.
