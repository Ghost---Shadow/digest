# Kimi Linear: An Expressive, Efficient Attention Architecture

## Meta

* **Name**: [KIMI LINEAR: AN EXPRESSIVE, EFFICIENT ATTENTION ARCHITECTURE](https://arxiv.org/abs/2510.26692)
* **Journal**: arXiv (technical report)
* **Year**: 2025
* **Authors**:
  1. Moonshot AI (Kimi Team)
  2. Soochow University
  3. The Hong Kong University of Science and Technology (Guangzhou)
  4. Massachusetts Institute of Technology
  5. Hangzhou Institute of Medicine, CAS
* **Code**: [GitHub Repository](https://github.com/MoonshotAI/Kimi-Linear)
* **One-liner**: Gated DeltaNet with a separate decay for every key channel (Kimi Delta Attention, KDA), in 3 of every 4 layers; the 4th keeps full attention.
* **Model**: Kimi Linear, a mixture-of-experts model with 48B total and 3B activated parameters
* **Datasets**: Kimi K2 pretraining, SFT and RL data; synthetic palindrome, associative recall and stack tasks
* **Baselines**: Full-attention MLA, hybrid Gated DeltaNet (GDN-H), Kimi Linear with RoPE, Moonlight

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** In KDA layers, chunkwise computation multiplies a query explicitly with each key at or before it in the same 64-token chunk (no softmax). Every 4th layer is Multi-Head Latent Attention (MLA), which computes full softmax attention over all earlier keys.
- **Compressed:** In KDA layers, keys from earlier chunks reach the query only through a 128 x 128 state per head, which decays channel by channel and is partly overwritten along each new key.
- **Thrown away:** Only the future is masked.

### Kimi Delta Attention

$$
S_t = (I - \beta_t k_t k_t^\top) \thinspace \text{Diag}(\alpha_t) \thinspace S_{t-1} + \beta_t k_t v_t^\top, \qquad o_t = S_t^\top q_t
$$

where:

- $S_t \in \mathbb{R}^{d_k \times d_v}$: Memory state of one head.
- $\alpha_t \in [0, 1]^{d_k}$: One forget gate per key channel (Gated DeltaNet has one scalar per head).
- $\beta_t \in [0, 1]$: Writing strength of the delta rule.

### Chunkwise Form

$$
M = \Big( I + \text{StrictTril}\Big( \text{Diag}(\beta) (\Gamma \odot K) \Big( \frac{K}{\Gamma} \Big)^\top \Big) \Big)^{-1} \text{Diag}(\beta), \qquad W = M (\Gamma \odot K), \qquad U = M V
$$

$$
S_{\text{next}} = \text{Diag}(\gamma_C) \thinspace S + (\Gamma_{\to C} \odot K)^\top (U - W S)
$$

$$
O = (\Gamma \odot Q) S + \text{Tril}\Big( (\Gamma \odot Q) \Big( \frac{K}{\Gamma} \Big)^\top \Big) (U - W S)
$$

where:

- $Q, K, V$: One chunk of $C$ tokens, one token per row. $S$: state at the start of the chunk.
- $\Gamma \in \mathbb{R}^{C \times d_k}$: Row $i$ is the element-wise product of $\alpha$ from the chunk start to token $i$; $\gamma_C$ is its last row. The division is element-wise.
- Row $i$ of $\Gamma_{\to C}$: decay from just after token $i$ to the chunk end.
- $W, U$: Corrections that let a chunk's sequential overwrites be applied with matrix products.

### Cost

For $T$ tokens, chunk size $C = 64$ and head dimension $d = 128$:

- **KDA compute:** $6Td^2 + 3TCd + TC^2$ FLOPs per head, linear in $T$.
- **KDA state:** $d \times d$ per head per layer, constant in $T$.
- **MLA layers:** about $2T^2 d$ FLOPs per head and a KV cache linear in $T$. So the hybrid is still quadratic; it cuts the KV cache by up to 75%.

## Training Flow

### Training Flow Steps

1. Stack blocks of 3 KDA layers and 1 MLA layer, each followed by a mixture-of-experts layer (the first layer is dense). MLA layers use no position encoding.
2. Pretrain on 4,096-token windows with MuonClip, then run a long-context activation phase.
3. Supervised fine-tuning, then reinforcement learning.

### Training Flow Code

```python
def kda_layer(tokens, chunk_size=64):
    queries = l2_norm(swish(short_conv(query_proj(tokens))))
    keys = l2_norm(swish(short_conv(key_proj(tokens))))
    values = swish(short_conv(value_proj(tokens)))
    log_keep = log(forget_gate(forget_up(forget_down(tokens))))  # one rate per key channel
    write_strength = sigmoid(strength_proj(tokens))
    state = zeros(key_dim, value_dim)
    outputs = []
    for q, k, v, log_rate, strength in split_into_chunks(queries, keys, values, log_keep, write_strength):
        log_decay = cumsum(log_rate)
        # Subtract in log space before exponentiating: dividing by a tiny decay is unstable
        ratio = exp(log_decay[:, None] - log_decay[None, :])
        overlap = sum((k[:, None] * k[None, :]) * ratio, axis=-1)
        inverse = solve_triangular(eye + strict_lower(diag(strength) @ overlap), diag(strength))
        old_reads = inverse @ (exp(log_decay) * k)
        new_values = inverse @ v
        net_values = new_values - old_reads @ state
        pair_scores = lower_triangular(sum((q[:, None] * k[None, :]) * ratio, axis=-1))
        outputs.append((exp(log_decay) * q) @ state + pair_scores @ net_values)
        state = exp(log_decay[-1])[:, None] * state + (exp(log_decay[-1] - log_decay) * k).T @ net_values
    gate = sigmoid(gate_up(gate_down(tokens)))
    return output_proj(gate * head_rms_norm(concat(outputs)))

def kimi_linear(tokens):
    for layer_index, layer in enumerate(layers):
        # A periodic full-attention layer gives the exact retrieval a fixed-size state lacks
        mixer = layer.mla if layer_index % 4 == 3 else layer.kda
        tokens = tokens + mixer(norm(tokens))
        tokens = tokens + layer.channel_mixer(norm(tokens))
    return tokens
```

## Inference Flow

### Inference Flow Steps

1. Prefill the prompt: KDA layers use the chunkwise kernel, MLA layers fill their KV cache.
2. Decode token by token: KDA layers update their state, MLA layers attend over the growing cache.

### Inference Flow Code

```python
def kda_decode_step(query, key, value, keep_rate, write_strength, state):
    state = keep_rate[:, None] * state
    # Delta rule: replace what the memory already holds for this key instead of piling on top
    old_value = state.T @ key
    state = state + write_strength * outer(key, value - old_value)
    return state.T @ query, state
```

## Experiments

### List of Experiments

1. Synthetic palindrome, associative recall and stack tasks (Section 5.1, Figure 4)
2. Hybrid ratio, output gate and convolution ablations (Section 5.2, Table 1)
3. No position encoding vs RoPE (Section 5.2, Table 5)
4. Scaling law against full attention (Section 5.3, Table 2, Figure 5)
5. Pretrained model evaluation (Section 5.5.1, Table 3)
6. Fine-tuned model evaluation (Section 5.5.1, Table 4)
7. Long-context evaluation at 128K (Section 5.5.1, Table 5)
8. Reinforcement learning convergence on math (Section 5.5.1, Figure 6)
9. Prefill and decoding speed (Section 5.6, Figures 1 and 7)
10. Kernel speed against general diagonal-plus-low-rank (Section 3.2, Figure 2)
11. Comparison with Moonlight at 5.7T tokens (Appendix D, Tables 8 and 9)

## Proofs

### List of Proofs

* **Proposition 1** (Appendix B): the product of a chunk's state transitions is a diagonal matrix minus a sum of low-rank terms.
* **Proposition 2** (Appendix B): the writes accumulated within a chunk are a decayed sum of outer products.
