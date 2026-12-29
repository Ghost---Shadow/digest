# Log-Linear Attention

## Meta

* **Name**: [LOG-LINEAR ATTENTION](https://arxiv.org/abs/2506.04761)
* **Journal**: ICLR
* **Year**: 2026
* **Authors**: 
  1. Massachusetts Institute of Technology
  2. Princeton University
  3. Together AI
  4. Carnegie Mellon University
  5. Mohamed bin Zayed University of AI
  6. GenBio AI
* **Code**: [GitHub Repository](https://github.com/HanGuo97/log-linear-attention)
* **One-liner**: Replace the single hidden state of linear attention with a logarithmic number of states covering power-of-two segments of the past, so recent tokens are remembered more finely than distant ones.
* **Model**: Log-Linear Mamba-2 and Log-Linear Gated DeltaNet (21 layers, about 800M parameters)
* **Datasets**: MQAR, Long-Data-Collections (pretraining), Book3, WikiText, commonsense reasoning benchmarks, RULER, in-context retrieval, LongBench
* **Baselines**: Transformer, Mamba-2, Gated DeltaNet, Hyena, FlashAttention-2 (speed)

## Formulas

### Attention Matrix

![Which query-key pairs are kept and which are thrown away](attention_matrix.png)

- **Kept:** Each token's pair with itself. The chunked training algorithm also computes all causal pairs inside a chunk (64 tokens in the speed benchmarks) one by one.
- **Compressed:** Older keys and values, summed into one state per segment of 1, 2, 4, 8, ... tokens. All pairs in a segment share one level weight.
- **Thrown away:** Nothing from the past. Gated variants decay old tokens but never drop them.

### Level Weights

$$
o_t = \sum_{\ell=0}^{L-1} \lambda^{(\ell)}_t S^{(\ell)}_t q_t, \qquad S^{(\ell)}_t = \sum_{s \in B^{(\ell)}_t} v_s k_s^T
$$

where:

- $B^{(0)}_t = \lbrace t \rbrace$. For $\ell \ge 1$, $B^{(\ell)}_t$ holds $2^{\ell-1}$ tokens or is empty, following the binary digits of $t$ (a Fenwick tree).
- Counting from 0, token 7 sees the segments $\lbrace 7 \rbrace, \lbrace 6 \rbrace, \lbrace 4, 5 \rbrace, \lbrace 0, 1, 2, 3 \rbrace$.
- $\lambda^{(\ell)}_t \ge 0$: Weight of level $\ell$, linear in the current input. There are $L = O(\log T)$ levels.

### State Recurrence

```math
S^{(\ell)}_t = \begin{cases}
v_t k_t^T & \ell = 0 \\
0 & 0 \lt \ell \le \text{lssb}(t) \\
\sum_{m=0}^{\ell-1} S^{(m)}_{t-1} & \ell = \text{lssb}(t) + 1 \\
S^{(\ell)}_{t-1} & \ell \gt \text{lssb}(t) + 1
\end{cases}
```

where:

- $\text{lssb}(t)$: Position of the lowest set bit of $t$.

### Gated Variants

```math
\begin{aligned}
\text{Mamba-2:} \quad & O = \left( QK^T \odot M^S \odot M^H \right) V \\
\text{Gated DeltaNet:} \quad & O = \left( (QK^T \odot L_1) \left( I + KK^T \odot (L_1 - I) \right)^{-1} \odot M^S \odot M^H \right) V
\end{aligned}
```

where:

- $M^H_{ts} = \lambda^{(\ell(t,s))}_t$ for $s \le t$, else 0, with $\ell(t,s)$ the level of token $s$ as seen from $t$.
- $M^S_{ts} = \prod_{j=s+1}^{t} \alpha_j$ is the data-dependent decay, and $L_1$ is a lower-triangular matrix of ones.

### Cost

- **Training**: split into chunks of size $C$. Pairs inside chunks cost $O(TC)$ and one scan per coarser level costs $O(T \log (T/C))$, so $O(T \log T)$ overall.
- **Decoding**: $O(\log T)$ time per token and $O(\log T)$ states of memory. Nothing grows quadratically in $T$.

## Training Flow

### Training Flow Steps

1. Compute pairs inside each chunk directly.
2. For each coarser level, run one linear-attention scan that carries a state from the left half of each segment pair to the right half.
3. Add the level-weighted results and train on the language modeling loss.

### Training Flow Code

```python
def log_linear_mamba2(queries, keys, values, gates, level_weights, chunk_size):
    output = zeros_like(values)
    # Small chunks make the quadratic part cheap, and they cover all the fine levels
    for chunk in split(range(sequence_length), chunk_size):
        for t, s in causal_pairs(chunk):
            level = (t ^ s).bit_length()  # which Fenwick segment of t holds s
            score = dot(queries[t], keys[s]) * prod(gates[s + 1 : t + 1])
            output[t] += level_weights[t, level] * score * values[s]
    # One scan per level, so the number of passes grows only logarithmically
    for half_size in doubling(start=chunk_size, stop=sequence_length):
        level = log2(half_size) + 1
        for chunk in split(range(sequence_length), chunk_size):
            offset = chunk.start % (2 * half_size)
            if offset == 0:
                state = 0  # other segment pairs belong to other levels
            if offset >= half_size:  # right half reads what the left half stored
                for t in chunk:
                    decayed = prod(gates[chunk.start : t + 1]) * state
                    output[t] += level_weights[t, level] * (decayed @ queries[t])
            state = prod(gates[chunk]) * state
            if offset < half_size:
                state += sum(prod(gates[s + 1 : chunk.stop]) * outer(values[s], keys[s]) for s in chunk)
    return output
```

## Inference Flow

### Inference Flow Steps

1. When a token arrives, merge the finer states as its position dictates.
2. Decay the states, store the new token at level 0, and read all levels.

### Inference Flow Code

```python
def decode_step(t, inputs, states):
    query, key, value, gate, level_weights = project(inputs)
    if t > 0:
        target = (t & -t).bit_length()  # lowest set bit of t, plus one
        # Merging keeps the number of states logarithmic in the sequence length
        states[target] = sum(states[level] for level in range(target))
        for level in range(target):
            states[level] = 0
        # The paper states the recurrence without gates; this follows from its gated mask.
        # Gated DeltaNet also multiplies by (I - outer(key, key)) to overwrite old values
        for level in states:
            states[level] = gate * states[level]
    states[0] = outer(value, key)
    return sum(level_weights[level] * (states[level] @ query) for level in states)
```

## Experiments

### List of Experiments

1. Training throughput and kernel runtime (Section 3.5, Figure 4)
2. Multi-query associative recall (Section 4.1, Table 2, Figure 9)
3. Perplexity and commonsense reasoning (Section 4.2, Tables 3 and 6)
4. Per-position loss on Book3 (Section 4.2, Figure 5)
5. Needle-in-a-haystack (Section 4.2, Table 4, Figure 10)
6. In-context retrieval (Appendix D, Table 7)
7. LongBench (Appendix D, Table 8)

## Proofs

### List of Proofs

None in the paper.
