# Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention

## Meta

* **Name**: [NATIVE SPARSE ATTENTION: HARDWARE-ALIGNED AND NATIVELY TRAINABLE SPARSE ATTENTION](https://arxiv.org/abs/2502.11089)
* **Journal**: ACL
* **Year**: 2025
* **Authors**: 
  1. DeepSeek-AI
  2. Peking University
  3. University of Washington
* **Code**: None given in the paper
* **One-liner**: Each query sees a compressed view of the whole past, uses its scores to pick blocks to read exactly, and reads a local window, with this sparsity in place from pretraining on.
* **Model**: 27B total / 3B active MoE, 30 layers, 64 query heads in 4 GQA groups
* **Datasets**: Unnamed pretraining corpus, DeepSeek-R1 math traces; evaluated on general benchmarks, LongBench, Needle-in-a-Haystack, AIME 24
* **Baselines**: Full Attention, H2O, InfLLM, Quest, Exact-Top

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** The last 512 tokens, plus 16 blocks of 64 tokens: the first block, the 2 most recent and 13 picked by score. Heads in a GQA group share the choice.
- **Compressed:** The whole past, as blocks of 32 tokens with stride 16, each turned into one key-value pair. Old unpicked tokens are seen only this way.
- **Thrown away:** No part of the past, only the future (causal mask).

### Gated Sum of Three Branches

$$
o_t = \sum_{c \in \lbrace \text{cmp}, \text{slc}, \text{win} \rbrace} g_t^c \cdot \text{Attn}(q_t, \tilde{K}_t^c, \tilde{V}_t^c)
$$

where:
- $q_t$: Query at position $t$.
- $\tilde{K}_t^c, \tilde{V}_t^c$: Compressed, selected or window keys and values. Each branch has its own, and its own softmax.
- $g_t^c \in [0, 1]$: Branch gate, from an MLP and sigmoid on the input features.

### Compression

$$
\tilde{K}_t^{\text{cmp}} = \lbrace \varphi(k_{id+1:id+l}) \mid 0 \le i \le \lfloor (t-l)/d \rfloor \rbrace
$$

where:
- $\varphi$: Learnable MLP with intra-block position encoding. Values are compressed the same way.
- $l = 32$, $d = 16$: Block length and stride.

### Block Selection

$$
p_t^{\text{cmp}} = \text{Softmax}(q_t^T \tilde{K}_t^{\text{cmp}}), \qquad p_t^{\text{slc}}[j] = \sum_{m=0}^{l'/d-1} \sum_{u=0}^{l/d-1} p_t^{\text{cmp}} \left[ \frac{l'}{d} j - m - u \right]
$$

$$
I_t = \lbrace j \mid \text{rank} \left( \sum_{h=1}^{H} p_t^{\text{slc},(h)}[j] \right) \le n \rbrace
$$

where:
- $l' = 64$: Selection block size. $n = 16$: Blocks kept, counting the 3 that are always on.
- $H$: Query heads per GQA group (16). Their scores are summed so they load the same blocks.
- The scores come from the compressed branch, so selection adds no parameters or auxiliary loss.

### Cost

Keys read by a query when $s$ tokens are cached ($w = 512$ is the window):

$$
\lfloor (s-l)/d \rfloor + n l' + w = \lfloor (s-32)/16 \rfloor + 1024 + 512
$$

- **Attention compute**: Over length $T$ this is about $T^2/(2d) + (n l' + w) T$. It is **still quadratic**, with the leading term 16 times smaller than full attention's.
- **Selection**: Block scores and ranking cover a number of blocks that grows with $T$, so their total is also quadratic.
- **KV memory**: Linear. Any raw token may be picked, so none is evicted. What shrinks is the amount loaded per decoding step.

## Training Flow

### Training Flow Steps

1. Use NSA as the attention of the backbone from the start.
2. Pretrain end to end on 270B tokens of 8k-length text.
3. Continue training and supervised fine-tuning on 32k-length text with YaRN.
4. For reasoning, fine-tune on 10B tokens of 32k-length traces distilled from DeepSeek-R1.

### Training Flow Code

```python
def nsa_attention(group_queries, cache, token_features):  # one position, one GQA group
    small_keys, small_values = compressed_pairs(cache, length=32, stride=16)  # overlap limits fragmentation
    scores = softmax(group_queries @ small_keys.T)
    # Reuse those scores to rank raw blocks; summed over heads so the group loads one set
    ranked = top_k(to_selection_blocks(scores).sum(heads), k=13, exclude=first_and_last_two_blocks)
    selected_out = attend(group_queries, cache.selected.blocks(first_and_last_two_blocks | ranked))
    # Local context has its own branch so the other two cannot lean on it as a shortcut
    window_out = attend(group_queries, cache.window[-512:])
    return gated_sum(scores @ small_values, selected_out, window_out, token_features)

for batch in pretraining_batches:  # top-k passes no gradient, but the compressed branch still learns
    cross_entropy(model(batch[:, :-1]), batch[:, 1:]).backward()
    optimizer.step()
```

## Inference Flow

### Inference Flow Steps

1. Prefill with the three branches, using a kernel that loads a group's shared blocks once per query position.
2. While decoding, cache raw keys and values and add a compressed pair when a new block completes.
3. At each step load only the compressed pairs, the chosen blocks and the window.

### Inference Flow Code

```python
def decode_step(cache, token):
    group_queries = cache.append(project(token))
    if cache.new_block_completed(length=32, stride=16):
        cache.compressed.append(compress(cache[-32:]))  # never changes, so computed once
    # Decoding is limited by memory traffic: only summaries, chosen blocks and window are loaded
    return nsa_attention(group_queries, cache, token)
```

## Experiments

### List of Experiments

1. Pretraining loss against full attention (Section 4.1, Figure 4)
2. General benchmarks (Section 4.3, Table 1)
3. Needle-in-a-Haystack at 64k context (Section 4.3, Figure 5)
4. LongBench against sparse attention baselines (Section 4.3, Table 2)
5. AIME 24 after fine-tuning on reasoning traces (Section 4.3, Table 3)
6. Forward and backward kernel speed (Section 5.1, Figure 6)
7. Memory access volume during decoding (Section 5.2, Table 4)
8. Alternative block selection strategies on a 3B model (Section 6.1, Figure 7)
9. Visualization of full attention maps (Section 6.2, Figure 8)

## Proofs

### List of Proofs

None in the paper.
