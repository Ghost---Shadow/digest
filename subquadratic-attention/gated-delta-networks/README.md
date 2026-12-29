# Gated Delta Networks: Improving Mamba2 with Delta Rule

## Meta

* **Name**: [GATED DELTA NETWORKS: IMPROVING MAMBA2 WITH DELTA RULE](https://arxiv.org/abs/2412.06464)
* **Journal**: ICLR
* **Year**: 2025
* **Authors**:
  1. MIT CSAIL
  2. NVIDIA
* **Code**: [GitHub Repository](https://github.com/NVlabs/GatedDeltaNet)
* **One-liner**: A linear attention layer that can both decay its whole memory (as in Mamba2) and overwrite one key's value (as in DeltaNet), trained chunk by chunk in linear time.
* **Model**: Gated DeltaNet, H1 (with sliding window attention, SWA) and H2 (with Mamba2 and SWA), 1.3B parameters
* **Datasets**: FineWeb-Edu (100B tokens for training)
* **Baselines**: RetNet, HGRN2, Mamba, Mamba2, DeltaNet, Transformer++, Samba

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** In chunkwise training, a query and each key at or before it in the same chunk are multiplied explicitly (no softmax). In H1 and H2, the SWA layers compute attention over a 2K-token window.
- **Compressed:** Keys from earlier chunks reach the query only through a fixed-size state per head, which decays at every token and is partly overwritten along each new key.
- **Thrown away:** Gated DeltaNet layers mask only the future. SWA layers drop every key older than the window.

### Gated Delta Rule

$$
S_t = S_{t-1} \big( \alpha_t (I - \beta_t k_t k_t^\top) \big) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t
$$

where:

- $S_t \in \mathbb{R}^{d_v \times d_k}$: Memory state of one head.
- $\alpha_t \in (0, 1)$: Scalar gate that decays the whole memory.
- $\beta_t \in (0, 1)$: Writing strength, how much of the old value at $k_t$ is replaced by $v_t$.

### Chunkwise Form

$$
\widetilde{U} = \Big[ I + \text{strictLower}\big( \text{diag}(\beta) (\Gamma \odot K K^\top) \big) \Big]^{-1} \text{diag}(\beta) \thinspace V, \qquad W = \Big[ I + \text{strictLower}\big( \text{diag}(\beta) K K^\top \big) \Big]^{-1} \text{diag}(\beta) \thinspace K
$$

$$
S_{\text{next}} = \gamma_C S + \big( \widetilde{U} - \overleftarrow{W} S^\top \big)^\top \overrightarrow{K}, \qquad O = \overleftarrow{Q} S^\top + (Q K^\top \odot \Gamma) \big( \widetilde{U} - \overleftarrow{W} S^\top \big)
$$

where:

- $Q, K, V$: One chunk of $C$ tokens, one token per row. $S$: state at the start of the chunk.
- $\Gamma_{ij} = \gamma_i / \gamma_j$ for $i \ge j$, else 0, with $\gamma_i$ the product of $\alpha$ from the chunk start to token $i$.
- $\widetilde{U}, W$: Corrections that let a chunk's sequential overwrites be applied with matrix products.
- Left arrow: row $i$ is multiplied by $\gamma_i$. Right arrow: row $i$ is multiplied by $\gamma_C / \gamma_i$.
- The paper prints $O$ with only the causal mask; $\Gamma$ follows from its recurrence.

### Cost

For $T$ tokens, chunk size $C$ and head dimension $d$ (128 is picked in the ablations):

- **Gated DeltaNet compute:** $O(T(d^2 + Cd + C^2))$ per head, linear in $T$. There is no selection or indexing step.
- **Gated DeltaNet state:** $d_v \times d_k$ per head per layer, constant in $T$.
- **SWA layers (H1, H2):** compute linear in $T$ for a fixed window, KV cache capped at the window. No layer uses full attention.

## Training Flow

### Training Flow Steps

1. Make queries, keys and values with a linear layer, short convolution and SiLU; L2-normalize queries and keys.
2. Run the gated delta rule chunk by chunk.
3. Normalize and gate the output, then apply the MLP (SwiGLU). Hybrids interleave SWA (and Mamba2) layers.
4. Train the language model with AdamW on 4K-token sequences.

### Training Flow Code

```python
def gated_delta_attention(queries, keys, values, keep_rate, write_strength):
    state = zeros(value_dim, key_dim)
    outputs = []
    for q, k, v, keep, strength in split_into_chunks(queries, keys, values, keep_rate, write_strength):
        decay = cumprod(keep)
        pair_decay = lower_triangular(decay[:, None] / decay[None, :])
        overlap = k @ k.T
        # Keys overlap, so a later write must first remove what earlier writes in the chunk stored
        new_values = solve_triangular(eye + strict_lower(diag(strength) @ (pair_decay * overlap)),
                                      diag(strength) @ v)
        old_reads = solve_triangular(eye + strict_lower(diag(strength) @ overlap),
                                     diag(strength) @ k)
        net_values = new_values - (decay[:, None] * old_reads) @ state.T
        outputs.append((decay[:, None] * q) @ state.T + (q @ k.T * pair_decay) @ net_values)
        state = decay[-1] * state + net_values.T @ ((decay[-1] / decay)[:, None] * k)
    return concat(outputs)

def block(tokens):
    queries = l2_norm(silu(short_conv(query_proj(tokens))))
    keys = l2_norm(silu(short_conv(key_proj(tokens))))
    values = silu(short_conv(value_proj(tokens)))
    attended = gated_delta_attention(queries, keys, values, decay_gate(tokens), strength_gate(tokens))
    tokens = tokens + output_proj(silu(gate_proj(tokens)) * norm(attended))
    return tokens + swiglu_mlp(tokens)
```

## Inference Flow

### Inference Flow Steps

1. Keep one state matrix per head for each Gated DeltaNet layer.
2. For each new token, decay the state, overwrite along the new key, then read with the query.
3. In hybrids, SWA layers also keep the keys and values of the last window.

### Inference Flow Code

```python
def decode_step(query, key, value, keep_rate, write_strength, state):
    state = keep_rate * state
    # Delta rule: replace what the memory already holds for this key instead of piling on top
    old_value = state @ key
    state = state + write_strength * outer(value - old_value, key)
    return state @ query, state
```

## Experiments

### List of Experiments

1. Single needle-in-a-haystack case study (Section 3.2, Table 2)
2. Language modeling and zero-shot common-sense reasoning (Section 4, Table 3)
3. In-context retrieval on real-world data (Section 4, Table 4)
4. Length extrapolation to 20K tokens (Section 4, Figure 2)
5. Long-context understanding on LongBench (Section 4, Table 5)
6. Training throughput (Section 4, Figure 3)
7. Block design ablations (Section B.2, Table S.1)
8. Hybrid layer order ablations (Section B.2, Table S.2)

## Proofs

### List of Proofs

* **Extended WY representation** (Appendix A): the state under the gated delta rule is a decayed sum of outer products, proved by induction.
