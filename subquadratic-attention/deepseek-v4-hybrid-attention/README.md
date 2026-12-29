# DeepSeek-V4 Hybrid Attention (CSA and HCA)

## Meta

* **Name**: [DEEPSEEK-V4: TOWARDS HIGHLY EFFICIENT MILLION-TOKEN CONTEXT INTELLIGENCE](https://arxiv.org/abs/2606.19348)
* **Journal**: arXiv
* **Year**: 2026
* **Authors**: 
  1. DeepSeek-AI
* **Code**: [Inference implementation](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference)
* **One-liner**: Layers alternate between sparse attention over lightly compressed keys and dense attention over heavily compressed ones, each with a short exact window.
* **Model**: DeepSeek-V4-Pro (1.6T parameters, 61 layers) and DeepSeek-V4-Flash (284B, 43 layers), both 1M context
* **Datasets**: Over 32T tokens of math, code, web pages and long documents
* **Baselines**: DeepSeek-V3.2; BF16 GQA8 for KV cache size

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** the most recent 128 tokens, uncompressed, in every layer.
- **Compressed:** earlier 4-token blocks in Compressed Sparse Attention (CSA), top 1024 (Pro) or 512 (Flash) per query; all earlier 128-token blocks in Heavily Compressed Attention (HCA). CSA and HCA layers are interleaved after the first two (HCA in Pro, sliding window only in Flash).
- **Thrown away:** in CSA, unselected blocks; in Flash's first two layers, everything outside the window.

### Block Compression

```math
[S^a_{mi:m(i+1)-1}; S^b_{m(i-1):mi-1}] = \text{Softmax}_{\text{row}}\left([Z^a_{mi:m(i+1)-1} + B^a; Z^b_{m(i-1):mi-1} + B^b]\right) \\
C^{\text{Comp}}_i = \sum_{j=mi}^{m(i+1)-1} S^a_j \odot C^a_j + \sum_{j=m(i-1)}^{mi-1} S^b_j \odot C^b_j
```

where:

- $C^a, C^b$: Two KV projections of the hidden states. $Z^a, Z^b$: Their compression logits. $B^a, B^b$: Learned positional biases.
- The softmax runs over all $2m$ tokens, separately per channel.
- CSA uses $m = 4$, and entry $i$ also reads block $i-1$. HCA uses the same form with $m' = 128$ and only the $a$ term (no overlap).

### CSA Index Score

$$
I_{t,s} = \sum_{h=1}^{n^I_h} w^I_{t,h} \cdot \text{ReLU}\left(q^I_{t,h} \cdot K^{\text{IComp}}_s\right), \qquad s < \lfloor t/m \rfloor
$$

where:

- $q^I_{t,h}$, $w^I_{t,h}$: Query and weight of indexer head $h$ (of 64), from query token $t$.
- $K^{\text{IComp}}_s$: Indexer key of block $s$, compressed the same way as the KV entry. The top-k scores pick the entries.

### Core Attention

$$
s_{h,t,j} = \frac{\exp(z_{h,t,j})}{\sum_{k \in V_t} \exp(z_{h,t,k}) + \exp(z'_h)}
$$

where:

- $V_t$: The window entries plus the compressed entries visible to token $t$. All query heads share it; each entry is both key and value.
- $z_{h,t,j}$: Logit of head $h$. $z'_h$: Learned attention sink, so a head's weights can sum to less than 1.

### Cost

For sequence length $n$, window $w = 128$ and top-k $k$:

- **CSA**: core attention is $O(n(k + w))$, but the indexer still scans every block, $O(n^2/m)$.
- **HCA**: $O(n(n/m' + w))$, still quadratic with a much smaller constant.
- **KV memory**: still $O(n)$. $n/4$ entries and indexer keys per CSA layer, $n/128$ entries per HCA layer, plus a fixed-size state (window and not-yet-compressed tokens).

## Training Flow

### Training Flow Steps

1. Pre-train with dense attention at first (the first 1T tokens for Flash, longer for Pro).
2. At 64K sequence length, briefly warm up the CSA indexer.
3. Train with sparse attention from then on, while sequence length grows from 4K to 16K, 64K and 1M.
4. Post-train, with FP4 quantization-aware training on the indexer's query-key path.

### Training Flow Code

```python
def csa_entry(hidden, block):
    current = hidden[4 * block : 4 * block + 4]
    previous = hidden[4 * block - 4 : 4 * block] if block > 0 else empty
    logits = concat(current @ W_logit_a + bias_a, previous @ W_logit_b + bias_b)
    values = concat(current @ W_kv_a, previous @ W_kv_b)
    return sum(softmax(logits, dim="tokens") * values, dim="tokens")

def attention_layer(hidden, position, kind, sparse):
    entries = uncompressed_kv(hidden[max(0, position - 127) : position + 1])
    if kind == "hca":
        entries = concat([hca_entry(hidden, block) for block in range(position // 128)], entries)
    elif kind == "csa":
        blocks = arange(position // 4)
        if sparse:
            blocks = top_k(index_scores(hidden[position], blocks), k=top_k_size)
        entries = concat([csa_entry(hidden, block) for block in blocks], entries)
    return attention_with_sink(query_of(hidden[position]), keys=entries, values=entries)
```

## Inference Flow

### Inference Flow Steps

1. Attend with the new token over its window and the cached compressed entries (CSA: indexer picks top-k first).
2. Push the token's KV entry into the fixed-size window.
3. Buffer the token; once a block is full, compress it, append it to the cache and drop the uncompressed tail.

### Inference Flow Code

```python
def decode_step(token_hidden, layer):
    layer.window.push(uncompressed_kv(token_hidden))  # holds the last 128 only
    entries = layer.window
    if layer.kind == "csa":
        # This scan still grows with the context, so it runs in low precision
        scores = index_scores(token_hidden, layer.indexer_keys)
        entries = concat(layer.compressed[top_k(scores, layer.top_k_size)], entries)
    elif layer.kind == "hca":
        entries = concat(layer.compressed, entries)
    output = attention_with_sink(query_of(token_hidden), keys=entries, values=entries)

    # Compress after attending, so a query never sees the entry for its own block
    if layer.kind != "sliding_window":
        layer.buffer(token_hidden)
        if layer.block_is_full():
            layer.compress_and_append()
    return output
```

## Experiments

### List of Experiments

1. Single-token FLOPs and KV cache size against DeepSeek-V3.2 by context length (Section 1, Figure 1)
2. KV cache size against a BF16 GQA8 baseline at 1M context (Section 2.3.4)
3. Top-k speedup and recall from quantizing the indexer (Section 5.2.1)
4. Base model benchmarks, including LongBench-V2 (Section 4.3, Table 1)
5. 1M-token evaluations: MRCR and CorpusQA (Section 5.3.2, Figure 9)

## Proofs

### List of Proofs

None in the paper.
