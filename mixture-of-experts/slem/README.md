# SLEM: Spectrum-Aware Latent Expert Merging

## Meta

* **Name**: [SLEM: SPECTRUM-AWARE LATENT EXPERT MERGING](https://arxiv.org/abs/2610.16484)
* **Journal**: arXiv
* **Year**: 2026
* **Authors**: 
  1. KAIST
  2. DeepAuto.ai
  3. University of Oxford
  4. Slater Labs
* **Code**: None yet (to be released upon acceptance)
* **One-liner**: Merges pairs of experts, within or across layers, by interpolating their VAE latents with weights taken from each expert's singular spectrum, using no calibration data.
* **Model**: LFM2-8B-A1B, OLMoE-1B-7B-0125-Instruct, ERNIE-4.5-21B-A3B-PT
* **Datasets**: Expert weights only for the VAE; evaluation on MMLU, ARC-Easy, ARC-Challenge, GSM8K, MATH500, MBPP and HumanEval
* **Baselines**: F-Merging, M-SMoE, HC-SMoE, Sub-MoE

## Formulas

### Weight Matrix

![Which weights the model uses](weight_matrix.png)

- **Used:** Each routed expert is one matrix of $3 D_{MoE}$ rows (gate, up, transposed down) by $D$ columns: 5,376 by 2,048 (LFM2, 22 layers of 32 experts), 3,072 by 2,048 (OLMoE, 16 layers of 64), 4,608 by 2,560 (ERNIE, 27 layers of 64). Unpaired experts keep their original weights; each pair is stored as one decoded matrix, which may serve two layers.
- **Unused:** Both original matrices of every merged pair are discarded. A reduction of 12.5% or 25% of $N$ routed experts means that many pairs: 88 or 176 of 704 (LFM2), 128 or 256 of 1,024 (OLMoE), 216 or 432 of 1,728 (ERNIE).
- **Training:** The MoE is never retrained. Only the Expert VAE gets gradient, with the pretrained expert weights as its data.

### Expert VAE

```math
\min_{\theta, \phi, \psi} \mathbb{E}_{z \sim q_\phi(z \mid W)} \left[ \Vert W - D_\theta(z) \Vert_F^2 \right] + \beta \thinspace D_{KL}\left( q_\phi(z \mid W) \Vert p_\psi(z) \right)
```

where:
- $W$: One expert's matrix. $D_\theta$: Decoder. $\beta = 0.001$.
- $q_\phi = \text{vMF}(\mu_\phi(W), \kappa)$ and $p_\psi = \text{vMF}(\nu, \kappa)$ live on the unit hypersphere, with $\kappa = 524288$ fixed and $\nu$ learned.

### Latent Similarity and Matching

```math
C_{m,n}^{(i,j)} = \frac{1}{3} \sum_{p} \cos(z_{i,p}^m, z_{j,p}^n), \qquad S(i,j) = \frac{1}{D_{MoE}^2} \sum_{m,n} C_{m,n}^{(i,j)}, \qquad \pi = \arg\max_{\pi} \sum_{m} C_{m,\pi(m)}^{(i,j)}
```

where:
- $z_{i,p}^m$: Latent of hidden unit $m$ of expert $i$ in projection $p$ (gate, up, down).
- $S$ picks the pairs, greedily and most similar first. $\pi$ is the Hungarian matching of hidden units (gate row, up row, down column), whose order within an expert is arbitrary.

### Spectral Coefficients and Interpolation

```math
\tilde{s}_{i,p,m} = \sum_{c=1}^{r} \sigma_{i,p,c}^2 A_{i,p,mc}^2, \qquad s_{i,m} = \frac{1}{3} \sum_{p} \frac{\tilde{s}_{i,p,m}}{\sum_n \tilde{s}_{i,p,n}}
```

```math
\alpha_m = \frac{s_{i,m}}{s_{i,m} + s_{j,\pi(m)}}, \qquad \tilde{z}_{ij,p}^m = \text{SLERP}(z_{i,p}^m, z_{j,p}^{\pi(m)}; 1 - \alpha_m), \qquad \tilde{W}_{ij} = D_\theta(\tilde{Z}_{ij})
```

where:
- $W_{i,p} = A_{i,p} \Sigma_{i,p} B_{i,p}^\top$: SVD of the pretrained projection, $\sigma$ its singular values, $r$ the leading directions kept (14, 16 and 12 for LFM2, OLMoE, ERNIE).
- $\text{SLERP}(a, b; t)$: Spherical interpolation from $a$ at $t = 0$ to $b$ at $t = 1$.

### Cost

- **Compute**: Three SVDs per expert, a similarity for every candidate expert pair, one Hungarian matching and one decode per merged pair. No MoE forward passes.
- **Parameters**: Each merge saves $3 D_{MoE} D$ weights: 11.0M (LFM2), 6.3M (OLMoE), 11.8M (ERNIE). At 25% this is about 1.9B, 1.6B and 5.1B.
- **Training overhead**: One VAE per model (6-layer Transformer encoder and decoder, width 3,072 or 3,840), 200 epochs on one H200; about 18.7 hours for ERNIE.

## Training Flow

### Training Flow Steps

1. Split each routed expert into gate, up and down matrices and standardize within each layer.
2. Train the Expert VAE on these matrices (200 epochs, batch 4; optimizer settings in Appendix C).
3. Encode all experts, pair them by latent similarity under a per-layer limit, and match their hidden units.
4. Interpolate with spectral coefficients, decode, and replace each pair with the result.

### Training Flow Code

```python
def train_expert_vae(vae, expert_matrices):  # one matrix per routed expert, all layers
    for batch in minibatches(expert_matrices, size=4, epochs=200):
        latents, posterior, prior = vae.encode(batch)  # no positional encoding: unit order is arbitrary
        loss = squared_error(vae.decode(latents), batch) + 0.001 * kl_divergence(posterior, prior)
        optimizer_step(vae, loss, max_gradient_norm=1.0)

def spectral_importance(expert, rank):
    scores = []
    for weights in expert.projections:  # gate, up, down, each (expert_width, hidden_size)
        left_vectors, singular_values, _ = svd(weights)
        energy = (left_vectors[:, :rank] ** 2) @ (singular_values[:rank] ** 2)
        scores.append(energy / energy.sum())
    return mean(scores)

def merge_experts(vae, experts, pair_count, rank, per_layer_limit):
    latents = {expert: vae.encode_latents(expert) for expert in experts}  # (3, expert_width, latent_size)
    similarity = {pair: mean(unit_compatibility(latents, pair)) for pair in all_pairs(experts)}
    # The paper does not give the limit's value or how a cross-layer pair counts toward it
    for first, second in greedy_disjoint_pairs(similarity, pair_count, per_layer_limit):
        partner = hungarian_match(unit_compatibility(latents, (first, second)))  # one order for all projections
        first_score = spectral_importance(first, rank)
        first_share = first_score / (first_score + spectral_importance(second, rank)[partner])
        blended = slerp(latents[first], latents[second][:, partner], 1 - first_share[:, None])
        store_once(vae.decode(blended), replaces=(first, second))
```

## Inference Flow

### Inference Flow Steps

1. Run the compressed MoE; the VAE is no longer needed.
2. Where a routed expert was merged, run the merged expert in its place. The paper does not say how router scores are combined or how a merged matrix is de-standardized across two layers.

### Inference Flow Code

```python
def moe_layer(tokens, layer, top_k):
    weights, chosen = layer.router(tokens, top_k)  # assumed unchanged: the paper gives no new router
    outputs = layer.shared_experts(tokens)  # ERNIE only; shared experts are never merged
    for expert_id in layer.expert_ids:
        expert = stored_experts[layer.location[expert_id]]  # two old indices can point to one expert
        picked = tokens_that_chose(chosen, expert_id)
        outputs[picked] += weights[picked, expert_id, None] * expert(tokens[picked])
    return outputs
```

## Experiments

### List of Experiments

1. Fidelity of VAE-reconstructed experts (Section 4.2, Table 1)
2. Comparison with merging baselines at two reduction rates (Section 4.3, Table 1, Figure 1)
3. Latent-space against parameter-space merging (Section 4.4, Figure 4)
4. Spectral rank against uniform coefficients (Section 4.4, Figure 5)
5. Cross-layer against within-layer merging (Section 4.4, Table 1)
6. Baselines limited to groups of two (Section 4.5.1, Table 2)
7. Token-level divergence and perplexity against the original model (Section 4.5.2, Figure 6)
8. Spectra of expert weights (Figure 3; Appendix G, Figure 7)
9. Grouping without the per-layer limit (Appendix D.1, Table 5)
10. Coefficient variants: uniform, row norm, single projection (Appendix D.2, Table 5)
11. VAE without KL regularization (Appendix E, Table 6)
12. Bootstrap confidence intervals against HC-SMoE (Appendix F, Table 7)
13. Importance distributions across ranks (Appendix H, Figure 8)

## Proofs

### List of Proofs

None in the paper.
