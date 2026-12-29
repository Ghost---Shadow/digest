# MiniMax Sparse Attention

## Meta

* **Name**: [MINIMAX SPARSE ATTENTION](https://arxiv.org/abs/2606.13392)
* **Journal**: arXiv
* **Year**: 2026
* **Authors**: 
  1. MiniMax
  2. Peking University
  3. NVIDIA
  4. Zhejiang University
  5. Huazhong University of Science and Technology
  6. Nanjing University
  7. Hangzhou Dianzi University
* **Code**: [GitHub Repository](https://github.com/MiniMax-AI/MSA) (inference kernel)
* **One-liner**: A small index head picks a few key blocks per query and per GQA group, and ordinary softmax attention runs on only those blocks.
* **Model**: 109B-parameter MoE, 41 layers, 64 query heads, 4 key-value heads; a 10B pilot model for ablations
* **Datasets**: 3T tokens of mixed text, image and video data
* **Baselines**: Full-attention Grouped Query Attention (GQA), FLOP-matched sliding window

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** for each query token and GQA group, the causally visible tokens of $k = 16$ blocks of $B_k = 128$ tokens: the query's own block plus the 15 others that score highest. The 16 query heads of a group share them.
- **Thrown away:** all other blocks. Every layer selects this way.

### Index Score and Block Selection

$$
M^{(r)}_{i,b} = \max_{j \in \mathcal{B}_b, \thinspace j \le i} \frac{q^{(r)}_i \cdot k_j}{\sqrt{d_{\text{idx}}}}, \qquad \mathcal{I}^{(r)}_i = \lbrace \text{block of } i \rbrace \cup \text{TopK}_b \left( M^{(r)}_{i,b}, \thinspace k-1 \right)
$$

where:

- $q^{(r)}_i$: Index query of token $i$, one per GQA group $r$.
- $k_j$: Index key of token $j$, a single head shared by all groups.
- $\mathcal{B}_b$: Tokens in block $b$.

### Block-Sparse Attention

$$
O^{(h)}_i = \text{softmax} \left( \frac{Q^{(h)}_i K^{(r)}[\mathcal{I}^{(r)}_i]^T}{\sqrt{d_h}} \right) V^{(r)}[\mathcal{I}^{(r)}_i]
$$

where:

- $h$: A query head in group $r$, which uses the group's key and value head.
- $[\mathcal{I}^{(r)}_i]$: Gather the causally visible tokens of the selected blocks.

### Indexer Loss

$$
L_{\text{KL}} = \frac{1}{N H_{kv}} \sum_{i=1}^{N} \sum_{r=1}^{H_{kv}} D_{\text{KL}} \left( \text{stopgrad}(P^{(r)}_i) \thinspace \Vert \thinspace P^{\text{idx},(r)}_i \right)
$$

where:

- $P^{(r)}_i$: Main attention distribution over the selected tokens, averaged over the group's query heads.
- $P^{\text{idx},(r)}_i$: Softmax of the index scores over the same tokens.
- The index branch reads stopgrad of the hidden states, so this loss trains only the index projections.

### Cost

$$
F_{\text{GQA}} = 2 H_q d_h N^2, \qquad F_{\text{MSA}} = H_{kv} d_{\text{idx}} N^2 + 4 H_q d_h N k B_k
$$

where:

- $N$: Sequence length. $H_q, H_{kv}$: Number of query and key-value heads. $d_h$: Head dimension.
- Main attention is linear in $N$, but **index scoring is still quadratic**, with a much smaller constant ($H_{kv} d_{\text{idx}} \ll H_q d_h$). Top-k also ranks $N / B_k$ blocks per query.
- KV memory stays linear in $N$: any block may be selected later, so all keys, values and index keys are kept.

## Training Flow

### Training Flow Steps

1. Start from scratch, or from a trained full-attention GQA checkpoint.
2. Warm up: run full attention while the KL loss trains the index projections.
3. Switch to sparse attention on the selected blocks.
4. Minimize the language modeling loss plus the KL loss of every layer.

### Training Flow Code

```python
def msa_layer(hidden, is_warmup):
    query, key, value = project(hidden)  # key and value have one head per GQA group
    # Detached so the selection loss cannot reshape the backbone
    index_query, index_key = project_index(stopgrad(hidden))

    if is_warmup:
        # Early attention patterns move fast and early selections are near random
        selected = all_visible_blocks(hidden)
    else:
        selected = select_blocks(index_query, index_key, block_size=128, top_k=16)
    output = block_sparse_attention(query, key, value, selected)
    teacher = mean_over_group_heads(softmax_on(query, key, selected))
    indexer_loss = kl_divergence(stopgrad(teacher), softmax_on(index_query, index_key, selected))
    return project_output(output), indexer_loss
for step, batch in enumerate(corpus):
    language_loss, indexer_losses = model(batch, is_warmup=step < warmup_steps)
    (language_loss + kl_weight * sum(indexer_losses)).backward()
    optimizer.step()
```

## Inference Flow

### Inference Flow Steps

1. Score the cached index keys and max-pool the scores within each block.
2. Keep the query's own block and the best 15 others, separately per GQA group.
3. Run softmax attention on those tokens only.
4. In prefill, the kernel loops over key-value blocks and gathers the queries that selected each one.

### Inference Flow Code

```python
def decode_step(token_hidden, cache):
    query, key, value = project(token_hidden)
    index_query, index_key = project_index(token_hidden)
    cache.append(key, value, index_key)  # nothing is evicted

    for group in gqa_groups:
        # Raw scores are enough: softmax would not change the ranking
        block_scores = max_per_block(index_query[group] @ cache.index_keys.T, block_size=128)
        local_block = cache.last_block
        # The local block is forced so the nearest context is never lost
        chosen = top_k(block_scores.without(local_block), 15) + [local_block]
        keys, values = cache.gather(group, chosen)
        for head in query_heads_of(group):
            output[head] = softmax(query[head] @ keys.T / sqrt(head_dim)) @ values

    return project_output(output)
```

## Experiments

### List of Experiments

1. Top-k kernel latency (Section 4.1, Table 1)
2. Pretraining and continued-pretraining dynamics (Section 5.2, Figures 2 and 3)
3. Downstream evaluation (Section 5.3, Table 2)
4. Long-context extension on HELMET and RULER (Section 5.3, Table 3)
5. Attention FLOPs, prefill and decoding speed (Section 5.4, Figure 4)
6. Selection patterns and first-token sink (Appendix A, Figures 5 and 6)
7. Indexer training signal, gradient detach and warmup (Appendices B.2 to B.4, Figures 7 to 11)
8. Learnable attention sink (Appendix B.5, Figures 12 and 13)
9. Dynamic selection vs sliding window (Appendix B.6, Figure 14)
10. Block size, forced blocks and index value head (Appendix C, Tables 4 to 6)

## Proofs

### List of Proofs

None in the paper.
