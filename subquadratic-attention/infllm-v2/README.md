# InfLLM-V2: Dense-Sparse Switchable Attention

## Meta

* **Name**: [INFLLM-V2: DENSE-SPARSE SWITCHABLE ATTENTION FOR SEAMLESS SHORT-TO-LONG ADAPTATION](https://arxiv.org/abs/2509.24663)
* **Journal**: arXiv
* **Year**: 2025
* **Authors**: 
  1. Tsinghua University
  2. OpenBMB
  3. Harbin Institute of Technology
* **Code**: No repository linked. The trained model is [MiniCPM4.1-8B](https://huggingface.co/openbmb/MiniCPM4.1-8B)
* **One-liner**: A block-sparse attention with no extra parameters, so a model pretrained with dense attention can be finetuned to read only selected blocks on long inputs and switch back to dense on short ones.
* **Model**: 8B grouped-query Transformer (32 query heads, 2 key-value heads, head size 128)
* **Datasets**: FineWeb-Edu and Stack-v2 (pretraining), OpenMathReasoning and OpenCodeReasoning (reasoning finetuning), RULER, LongBench, LongPPL (evaluation)
* **Baselines**: Full attention, YaRN, InfLLM, MInference, NSA

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** For each query token, every causal key in the first block, the 32 most recent blocks (its own included) and the 63 highest-scoring other blocks. Blocks are 64 tokens.
- **Thrown away:** All other blocks. Mean-pooled keys are used only to score blocks and add nothing to the output.

### Visible Blocks

$$
I(i) = I_{\text{init}} \cup I_{\text{local}}(i) \cup I_{\text{topk}}(i), \qquad I_{\text{local}}(i) = \lbrace b_i - N_{\text{local}} + 1, \dots, b_i \rbrace
$$

where:

- $b_i = \lfloor (i-1)/B \rfloor + 1$: Block holding query token $i$, with block size $B = 64$.
- $I_{\text{init}}$ is the first block, $N_{\text{local}} = 32$, and $I_{\text{topk}}(i)$ holds the 63 best of the rest: 96 blocks, or 6144 tokens.

### Block Scores

```math
\begin{aligned}
K^C_j &= \text{Mean}(K_{j s_C : j s_C + l_C}), & S^C &= \text{Softmax}(Q (K^C)^T) \\
S^{\text{shared}} &= \sum_{h=1}^{G} S^C(h), & S^{\text{cmp}}_b &= \text{Max}(S^{\text{shared}}_{b s : b s + l})
\end{aligned}
```

where:

- $K^C_j$: Mean of $l_C = 32$ keys, taken every $s_C = 16$ tokens.
- $G = 16$: Query heads sharing one key-value head. They are summed so the whole group picks the same blocks.
- $l = 5$, $s = 4$: Max-pooling window and stride that turn sub-block scores into one score per block.
- The softmax normalizer is approximated from coarser keys ($l_C = 128$, $s_C = 64$), which avoids a second full pass.

### Cost

- **Sparse attention**: ordinary softmax over the visible tokens, from the same projections as dense mode. At most 6144 keys per query, so linear in sequence length $n$.
- **Block selection**: still quadratic. Each query is scored against $n/16$ pooled keys, plus $n/64$ coarse ones.
- **KV memory**: linear in $n$, since any block can be picked later.

## Training Flow

### Training Flow Steps

1. Pretrain with dense attention on short (4k) sequences.
2. Switch to sparse attention, keeping the same weights.
3. Finetune on a mix of lengths up to 32k.

### Training Flow Code

```python
def block_scores(group_queries, keys):
    # Overlapping sub-blocks keep more detail than one mean per block
    fine_keys = mean_pool(keys, window=32, stride=16)
    # Coarse keys only estimate the softmax normalizer, to make selection cheaper
    coarse_keys = mean_pool(keys, window=128, stride=64)
    log_normalizer = logsumexp(group_queries @ coarse_keys.T)
    # Summed over the head group, so its heads pick and load the same blocks
    group_scores = exp(group_queries @ fine_keys.T - log_normalizer).sum(axis="heads")
    return max_pool(group_scores, window=5, stride=4)

def sparse_attention(group_queries, keys, values, position):
    current = position // 64  # block size
    # A wide local range covers what a separate sliding window would have seen
    fixed = {0} | set(range(max(0, current - 31), current + 1))
    best = top_k(block_scores(group_queries, keys), k=63, among=set(range(current)) - fixed)
    visible = [t for t in tokens_in(fixed | best, size=64) if t <= position]
    return softmax(group_queries @ keys[visible].T / sqrt(head_size)) @ values[visible]


model = pretrain(attention=dense_attention, sequence_length=4096)
# No new parameters, so finetuning starts from a model that already works
model.attention = sparse_attention
for batch in sample_equally(["0-4k", "4-12k", "12-24k", "24-32k"]):
    update(model, language_model_loss(model, batch))
```

## Inference Flow

### Inference Flow Steps

1. Use dense attention for short inputs.
2. For long ones, score blocks, pick them, and attend to their tokens only.

### Inference Flow Code

```python
def decode_step(state, cache):
    query, key, value = project(state)
    cache.append(key, value)
    # The paper switches on sequence length but gives no threshold
    if len(cache) <= switch_length:
        return dense_attention(query, cache.keys, cache.values)
    # Works for decoding too, because each query token selects for itself
    return sparse_attention(query, cache.keys, cache.values, position=len(cache) - 1)
```

## Experiments

### List of Experiments

1. Long-finetuning training loss (Section 4.1, Figure 5)
2. RULER long-context tasks (Section 4.2, Table 1)
3. LongBench and LongPPL (Section 4.2, Table 2, Appendix B)
4. Long chain-of-thought reasoning (Section 4.2, Table 3)
5. Short-sequence tasks after switching back to dense (Section 4.2, Table 4)
6. Kernel speed against FlashAttention and NSA (Section 4.3, Figure 6)
7. Block selection with and without the normalizer approximation (Section 4.3, Table 5)
8. End-to-end prefilling and decoding speed (Section 4.3, Figure 7)

## Proofs

### List of Proofs

None in the paper.
