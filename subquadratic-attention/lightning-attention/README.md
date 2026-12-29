# MiniMax-01: Lightning Attention

## Meta

* **Name**: [MINIMAX-01: SCALING FOUNDATION MODELS WITH LIGHTNING ATTENTION](https://arxiv.org/abs/2501.08313)
* **Journal**: arXiv
* **Year**: 2025
* **Authors**: 
  1. MiniMax
* **Code**: [GitHub](https://github.com/MiniMax-AI)
* **One-liner**: Seven layers of linear attention, computed block by block, to every one layer of softmax attention, so long contexts stay cheap while retrieval survives.
* **Model**: MiniMax-Text-01: MoE with 456B total and 45.9B activated parameters, 80 layers, 64 heads of dimension 128
* **Datasets**: Pre-training corpus of academic literature, books, web content and code; attention studies evaluate on common sense reasoning, Needle-in-a-Haystack and SCROLLS
* **Baselines**: Softmax attention (FlashAttention-2), pure lightning, hybrid-cosformer2, hybrid-hgrn2, hybrid sliding window, HGRN2, Mamba2

This page covers only the attention.

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** in the softmax layers (every 8th), all causal pairs. In the lightning layers, causal pairs inside the same block of 256 tokens, computed pair by pair without a softmax.
- **Compressed:** in the lightning layers, all earlier blocks, summed per head into one $128 \times 128$ matrix. Figure 12 also shows a diagonal decay matrix, which the report never defines.
- **Thrown away:** nothing.

### Causal Linear Attention

$$
KV_t = KV_{t-1} + k_t v_t^T, \qquad o_t^T = q_t^T KV_t
$$

where:

- $q_t, k_t, v_t$: Query, key and value of token $t$.
- $KV_t$: State of size $d_h \times d_h$, starting at 0. $d_h$ is the head dimension.

### Lightning Tiling

$$
O_t = \left[ (Q_t K_t^T) \odot M \right] V_t + Q_t KV_{t-1}, \qquad KV_t = KV_{t-1} + K_t^T V_t
$$

where:

- $Q_t, K_t, V_t$: Rows of block $t$. Here $KV_t$ is the state after block $t$.
- $M$: Causal mask within one block.
- The first term is computed inside the block, the second reads the summary of all earlier blocks.

### Lightning Layer (Figure 3)

$$
y = W_o \left( \text{sigmoid}(G) \odot \text{RMSNorm} \left( \text{LinearAttn}(\text{SiLU}(Q), \text{SiLU}(K), \text{SiLU}(V)) \right) \right)
$$

where:

- $G$: Gate projected from the same input. $W_o$: Output projection.

### Cost

$$
\text{lightning}: O(n d^2 + n B d), \qquad \text{hybrid network FLOPs}: 72 b n l d^2 \left( 1 + \frac{n}{48d} + \frac{7}{16h} + \frac{5}{18d} \right)
$$

where:

- $n$: Sequence length. $B$: Block size. $d$: Model dimension. $h$: Heads. $l$: Layers. $b$: Batch size.
- Decoding a token in a lightning layer costs $O(d^2)$, whatever the length, and its state is a fixed size.
- **The softmax layers are still quadratic.** The $n / 48d$ term is one eighth of pure softmax's $n / 6d$, and their KV cache grows linearly in $n$.

## Training Flow

### Training Flow Steps

1. Stack 7 lightning layers, then 1 softmax layer (GQA, group size 8), and repeat up to 80 layers.
2. In each lightning layer, loop over blocks: attend inside the block, read the state, update the state.
3. For long sequences split across GPUs, each sums its own blocks, then all gather these sums (LASP+).
4. Train the whole stack on next-token prediction.

### Training Flow Code

```python
def lightning_attention(queries, keys, values, block_size=256):
    state = zeros(head_dim, head_dim)  # one per head, stands for every earlier token
    for block_query, block_key, block_value in split(queries, keys, values, block_size):
        # Pairwise inside the block: causality needs a mask, and a small block keeps this cheap
        intra = (block_query @ block_key.T * causal_mask(block_size)) @ block_value
        # Earlier blocks are all visible, so no mask and the product can be reordered
        inter = block_query @ state
        state += block_key.T @ block_value
        yield intra + inter

def layer(hidden, layer_number):
    if layer_number % 8 == 0:
        # Kept because linear attention alone is weak at retrieval
        return grouped_query_softmax_attention(hidden, group_size=8)
    query, key, value, gate = project(hidden)
    attended = lightning_attention(silu(query), silu(key), silu(value))
    return project_output(sigmoid(gate) * rms_norm(attended))
```

## Inference Flow

### Inference Flow Steps

1. Prefill the prompt block by block, padding to 32, 64, 128 or 256 tokens to waste less work.
2. Cache the state of each lightning head and the keys and values of each softmax layer.
3. Decode: add the new token to the state, then multiply its query with the state.

### Inference Flow Code

```python
def decode_step(hidden, layer_number, cache):
    if layer_number % 8 == 0:
        query, key, value = project_grouped(hidden)
        cache.append(layer_number, key, value)  # grows with every token
        return softmax_attention(query, cache.keys(layer_number), cache.values(layer_number))

    query, key, value, gate = project(hidden)
    # One token is memory bound, so decoding gets its own kernel without blocks or mask
    cache.state[layer_number] += outer(silu(key), silu(value))
    attended = silu(query) @ cache.state[layer_number]
    return project_output(sigmoid(gate) * rms_norm(attended))
```

## Experiments

### List of Experiments

1. Prefill latency against other models (Section 1, Figure 2)
2. Scaling laws for softmax, lightning and hybrid attention (Section 2.2.2.2, Table 2, Figure 6)
3. Downstream tasks and training speed (Sections 2.2.2.3 and 2.2.2.4, Figures 7 and 8)
4. Other hybrids, including sliding window (Section 2.2.3, Tables 3 and 4)
5. Hybrid lightning vs softmax in an MoE (Section 2.3, Table 5)
6. Needle-in-a-Haystack up to 4 million tokens (Section 4.2, Figure 14)
7. Long-context benchmarks of the full model (Section 5.7.2, Figure 15, Tables 9 to 11)

## Proofs

### List of Proofs

No theorems. Two derivations:

* **Tiling**: causal linear attention splits into a within-block term and a state term (Section 2.2.1, Equations 4 to 9).
* **Capacity**: softmax attention written as a recurrence has state size $O(d)$, against $O(d^2 / h)$ for lightning attention (Section 2.2.4).
