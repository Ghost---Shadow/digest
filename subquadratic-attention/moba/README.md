# MoBA: Mixture of Block Attention for Long-Context LLMs

## Meta

* **Name**: [MOBA: MIXTURE OF BLOCK ATTENTION FOR LONG-CONTEXT LLMS](https://arxiv.org/abs/2502.13189)
* **Journal**: NeurIPS
* **Year**: 2025
* **Authors**: 
  1. Moonshot AI
  2. Tsinghua University
  3. Zhejiang Lab / Zhejiang University
* **Code**: [GitHub Repository](https://github.com/MoonshotAI/MoBA)
* **One-liner**: Treat blocks of past keys like experts in a mixture of experts: a parameter-free gate routes each query to its top blocks, so a model can switch between full and sparse attention.
* **Model**: 568M to 2.1B models trained from scratch; Llama-8B-1M-MoBA, extended from Llama 3.1 8B
* **Datasets**: Unnamed training corpus; evaluated on general benchmarks, LongBench, RULER, Needle in a Haystack
* **Baselines**: Full attention (FlashAttention for speed)

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** The query's own block up to the query itself, plus the highest-scoring earlier blocks, top-k blocks in total. Each head of each query picks its own.
- **Thrown away:** Every token of the other earlier blocks, and the future. Block means are used only to score blocks, never attended to.

### Attention over Selected Blocks

$$
\text{MoBA}(q, K, V) = \text{Softmax}(q K[I]^T) \thinspace V[I], \qquad I = \bigcup_{g_i > 0} I_i
$$

where:
- $q$: One query. $K, V$: The $N$ keys and values.
- $I_i = [(i-1)B+1, iB]$: Positions in block $i$, with block size $B$ and $n = N/B$ blocks.
- $I$: Positions of all chosen blocks, under a single softmax.

### Block Gate

```math
s_i = \langle q, \text{meanpool}(K[I_i]) \rangle, \qquad
g_i = \begin{cases}
1 & \text{if } \text{pos}(q) \in I_i \\
1 & \text{if } iB \lt \text{pos}(q) \text{ and } s_i \in \text{Topk}(\lbrace s_j \rbrace, k) \\
0 & \text{otherwise}
\end{cases}
```

where:
- $s_i$: Affinity of the query to block $i$. It is $-\infty$ for blocks with $\text{pos}(q) \lt iB$, which are unfinished or in the future.
- First case: The current block is always chosen, with a causal mask inside it, because its mean would include future tokens.
- $k$: Blocks per query. The current block takes one, leaving $k - 1$ for the past.

### Cost

- **Attention compute**: At most $kB$ keys per query, so $N k B$ pairs: linear in $N$ when $B$ and $k$ are fixed.
- **Gate**: Every query scores every earlier block, about $N^2 / (2B)$ inner products per head. It is **still quadratic**, divided by $B$.
- **Fixed sparsity**: With 64 blocks and $k = 3$ (Figure 2b), $B$ grows with $N$ and attention stays quadratic with a smaller constant.
- **Hybrid**: The full attention layers kept in the 8B model stay quadratic.
- **KV memory**: Linear. All keys and values are kept, plus $N/B$ block means, since any block may be picked.

## Training Flow

### Training Flow Steps

1. Start from Llama 3.1 8B Base and continue pretraining while raising the context from 128K to 1M.
2. Switch all but the last 3 layers to MoBA ($B = 4096$, $k = 12$) and train on 100B tokens.
3. Fine-tune with supervision, raising the context from 32K to 1M.

### Training Flow Code

```python
def moba_attention(queries, keys, values, block_size=4096, top_k=12):  # one head
    block_means = mean_pool(keys, block_size)  # no parameters, so full attention weights carry over
    for position, query in enumerate(queries):
        current_block = position // block_size
        # Only finished blocks compete: an unfinished block's mean would leak the future
        chosen = top_k_indices(query @ block_means[:current_block].T, top_k - 1)
        visible = block_positions(chosen) + range(current_block * block_size, position + 1)
        yield softmax(query @ keys[visible].T) @ values[visible]

model = llama_3_1_8b_base()
for context_length in [128_000, 256_000, 512_000, 1_000_000]:
    continue_pretraining(model, context_length)  # positions are interpolated at 256K to ease the jump
for layer in model.layers[:-3]:  # last 3 stay full so some full attention ability survives
    layer.attention = moba_attention
continue_pretraining(model, 1_000_000, tokens=100e9)
for context_length in [32_000, 256_000, 1_000_000]:
    supervised_finetune(model, context_length)
```

## Inference Flow

### Inference Flow Steps

1. Prefill with MoBA: score the block means and pick blocks under the causal constraint.
2. Group queries by chosen block, attend with variable-length FlashAttention, and merge with online softmax.
3. Generate with full attention, which the paper's evaluations use for better performance.

### Inference Flow Code

```python
def prefill_layer(queries, keys, values):  # all positions and heads
    scores = queries @ mean_pool(keys, block_size).T
    scores[current_and_future_blocks] = -inf
    chosen = top_k_indices(scores, top_k - 1)
    # Group queries by picked block, so each block is processed as one batch
    past = flash_attention_varlen(group_by_block(queries, chosen), keys, values, causal=False)
    # The query's own block is computed apart because only it needs a causal mask
    own = flash_attention_varlen(split(queries), split(keys), split(values), causal=True)
    return combine_with_online_softmax(own, restore_order(past))  # same result as one softmax

def generate(model, prompt):
    cache, token = model.prefill(prompt, attention=prefill_layer)
    while not is_end(token):
        yield token
        token = model.step(token, cache, attention=full_attention)  # all keys were cached
```

## Experiments

### List of Experiments

1. Scaling law of LM loss against full attention (Section 3.1, Figure 3a, Table 1)
2. Scaling law of trailing-token LM loss at 32K (Section 3.1, Figure 3b-c)
3. Block granularity at equal sparsity (Section 3.1, Figure 4)
4. Training on MoBA then full attention, position-wise loss (Section 3.2, Figure 5a)
5. Layer-wise hybrid during fine-tuning (Section 3.2, Figure 5b-c)
6. Downstream benchmarks, Llama-8B-1M with MoBA and full attention (Section 3.3, Table 2)
7. Needle in a Haystack up to 1M tokens (Section 3.3, Figure 7)
8. Attention time up to 1M, and up to 10M at fixed sparsity (Section 3.4, Figure 2)
9. Scaling laws by token position (Appendix A.1, Figure 8, Table 3)

## Proofs

### List of Proofs

None in the paper.
