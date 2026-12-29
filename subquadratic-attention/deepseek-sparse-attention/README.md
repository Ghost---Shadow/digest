# DeepSeek Sparse Attention (DeepSeek-V3.2)

## Meta

* **Name**: [DEEPSEEK-V3.2: PUSHING THE FRONTIER OF OPEN LARGE LANGUAGE MODELS](https://arxiv.org/abs/2512.02556)
* **Journal**: arXiv
* **Year**: 2025
* **Authors**: 
  1. DeepSeek-AI
* **Code**: [Inference implementation](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference)
* **One-liner**: A cheap indexer scores every preceding token, and the main attention reads only the top-scoring ones.
* **Model**: DeepSeek-V3.2, continued training from DeepSeek-V3.1-Terminus (128K context)
* **Datasets**: The 128K long context extension data of DeepSeek-V3.1-Terminus
* **Baselines**: DeepSeek-V3.1-Terminus (dense MLA)

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** for each query token, the 2048 preceding tokens with the highest index score. All query heads share this set.
- **Thrown away:** every other preceding token. Nothing is summarised.

### Index Score

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \text{ReLU}\left(q^I_{t,j} \cdot k^I_s\right)
$$

where:

- $t$, $s$: Query token and a preceding token.
- $H^I$: Number of indexer heads, kept small.
- $q^I_{t,j}$, $w^I_{t,j}$: Indexer query and head weight, both from the query token.
- $k^I_s$: Indexer key from the preceding token.

### Sparse Attention

$$
u_t = \text{Attn}\left(h_t, \lbrace c_s \mid I_{t,s} \in \text{Top-k}(I_{t,:}) \rbrace\right)
$$

where:

- $h_t$: Hidden state of the query token.
- $c_s$: Key-value entry of token $s$, the MLA latent vector. It is shared by all query heads (the MQA mode of MLA).
- $u_t$: Attention output.

### Indexer Loss

$$
L^I = \sum_t D_{\text{KL}}\left(p_{t,S_t} \thinspace\Vert\thinspace \text{Softmax}(I_{t,S_t})\right)
$$

where:

- $p_{t,:}$: Main attention scores summed over all heads, then L1-normalised over the sequence.
- $S_t$: The selected tokens. During the dense warm-up, all preceding tokens are used.

### Cost

- **Main attention**: $O(Lk)$ instead of $O(L^2)$, for sequence length $L$ and $k \ll L$ selected tokens.
- **Indexer**: still $O(L^2)$, but much cheaper than dense MLA (few heads, can run in FP8).
- **KV memory**: still $O(L)$, since any preceding token can be selected, so its latent vector and indexer key must be kept.

## Training Flow

### Training Flow Steps

1. Start from the DeepSeek-V3.1-Terminus base checkpoint.
2. Dense warm-up (1000 steps): keep dense attention and train only the indexer.
3. Sparse training (15000 steps): switch on top-2048 selection and train everything.
4. Post-train with the same sparse attention (specialist distillation and mixed RL).

### Training Flow Code

```python
def training_step(batch, sparse):
    # Detached so the indexer and the main model are optimised separately
    index_scores = lightning_indexer(batch.hidden.detach())
    candidates = top_k(index_scores, k=2048) if sparse else all_preceding_tokens
    language_loss, attention_weights = model_forward(batch, candidates)

    # The indexer learns to predict where the main attention looks
    target = l1_normalize(attention_weights.sum(dim="heads")).detach()
    indexer_loss = kl_divergence(target, softmax(index_scores[candidates]))

    update(indexer, indexer_loss)
    if sparse:  # during warm-up the main model stays frozen
        update(main_model, language_loss)
```

## Inference Flow

### Inference Flow Steps

1. Compute the new token's indexer query, head weights and key, and its latent key-value entry.
2. Append the key and the entry to the cache.
3. Score all cached tokens with the indexer.
4. Gather the latent entries of the top 2048.
5. Run multi-query latent attention over those entries only.

### Inference Flow Code

```python
def decode_step(hidden, cache):
    index_query, head_weight, index_key = indexer_projections(hidden)
    cache.index_keys.append(index_key)
    cache.latents.append(compress_to_latent(hidden))

    # This scan still grows with the context, so it is kept very light
    index_scores = sum(head_weight * relu(index_query @ cache.index_keys.T), dim="heads")
    selected = top_k(index_scores, k=2048)

    # One latent per token serves every query head, so each entry is fetched once
    return multi_query_latent_attention(hidden, cache.latents[selected])
```

## Experiments

### List of Experiments

1. Standard benchmarks against DeepSeek-V3.1-Terminus (Section 2.2)
2. Human preference on ChatbotArena (Section 2.2)
3. Independent long-context evaluations: AA-LCR, Fiction.liveBench (Section 2.2)
4. Prefill and decode cost by token position (Section 2.3, Figure 3)

## Proofs

### List of Proofs

None in the paper.
