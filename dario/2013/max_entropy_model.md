# [The simplest maximum entropy model for collective behavior in a neural network](https://arxiv.org/abs/1207.6319)

## Meta

* Journal   - Journal of Statistical Mechanics (2013) P03011
* Year      - 2013
* Author    - IST Austria, Institut de la Vision, ENS Paris, Princeton University (Gašper Tkačik, Olivier Marre, Thierry Mora, Dario Amodei, Michael J. Berry II, William Bialek)
* Code      - Not mentioned
* Slides    - 
* One liner - Matching only how many cells spike together gives an exactly solvable model whose entropy almost equals its energy, a hint that the retina sits near a critical point.
* Model     - Maximum entropy model constrained on the distribution of the number of active cells
* Datasets  - 160 of about 200 ganglion cells in a patch of salamander retina; 19 s natural movie repeated 297 times
* Baselines - Independent cells

## What problem does it solve?

- Most work matched pairwise correlations, which makes the inverse problem (fitting the parameters) hard
- Wants the simplest model that still gives a glimpse of collective behaviour in a large population, not a precise one

## How does it solve it?

### Experimental flow

1. In each 20 ms bin, count `K`, the number of cells that spike
2. Measure the distribution of `K` over many random groups of `N` cells
3. Solve for the energy of each `K` in closed form
4. Check that energy and entropy scale with `N`, and extrapolate per-neuron values
5. Plot entropy against energy, and separately examine the probability of total silence

### Flow diagram

```mermaid
flowchart TD
    A["Spike words from retina"] --> B["Count active cells per bin"]
    B --> C["Distribution of the count for groups of size N"]
    C --> D["Exact energy for each count"]
    D --> E["Entropy vs energy per neuron"]
    E --> F["Extrapolate to large N"]
    B --> G["Probability of silence"]
    G --> H["Free energy per neuron"]
```

### Algorithm

```python
def fit_active_count_model(spike_words, group_size, number_of_groups):
    count_probability = zeros(group_size + 1)
    for neurons in random_groups(total_neurons=160, size=group_size, how_many=number_of_groups):
        active_count = spike_words[:, neurons].sum(axis=1)     # spike = 1, silent = 0
        count_probability += histogram(active_count) / number_of_groups
        # which particular cells fired is deliberately thrown away

    # entropy of a count = log of how many different words contain that many spikes
    entropy = [log(binomial(group_size, k)) for k in range(group_size + 1)]
    energy = entropy - log(count_probability)                  # exact: no iterative fitting
    energy -= energy[0]                                        # call total silence zero energy
    return energy / group_size, entropy / group_size           # per neuron, to compare sizes
```

### Equations

- `P(word) = exp(-V_N(K)) / Z_N`
- `P_N(K) = binomial(N, K) exp(-V_N(K)) / Z_N`
- Per neuron: `s = ln binomial(N, K) / N`, `energy = V_N(K) / N`
- Silence has zero energy, so `P(silence) = 1 / Z`, and its logarithm gives the free energy without extra assumptions
- Heat capacity diverges when `d2s / d(energy)2 -> 0`

### Model

- One potential value per possible spike count; every cell is treated as interchangeable

## How is this paper novel?

- The inverse problem becomes analytically solvable, giving a direct "thermodynamics" from one measured histogram
- Shows that even this identity-blind model has a very singular structure
- The same count term later appears inside the K-pairwise model of the [PLoS paper](https://doi.org/10.1371/journal.pcbi.1003408)

## List of experiments

- **Co-spiking:** distribution of the active count for groups of cells, data vs independent cells
- **Pairwise correlations:** their distribution compared with the significance threshold of the recording
- **Scaling:** is energy per neuron, at a fixed active fraction, well behaved as `1/N` goes to zero?
- **Thermodynamics:** entropy vs energy for several group sizes and the extrapolation
- **Silence:** probability of no spikes and the implied free energy per neuron against group size

### Why the results come out this way

```mermaid
flowchart TD
    A["Weak correlations in almost all pairs"] --> B["Groups co-spike far more than independent cells"]
    B --> C["Heavy tail in active count"]
    C --> D["Energy rises slowly with activity"]
    D --> E["Entropy approaches energy"]
    F["Silence stays probable as N grows"] --> G["Free energy per neuron near zero"]
    G --> E
    E --> H["Diverging heat capacity expected"]
```

- **Co-spiking is far more common than for independent cells.** Why: pairwise correlations are small but significant in almost all pairs (authors' framing; independent baseline). The paper does not say what causes the correlations
- **A smooth entropy-energy curve emerges as groups grow.** The authors note this is not obvious, because measured correlations cannot be scaled down with `N` as theoretical models do. No mechanism is given
- **The curve approaches unit slope.** Why it should is not explained. The supporting argument is that silence stays so probable that energy and entropy nearly cancel, which requires an unusual state of the network (authors' explanation)
- **Alternative reading ruled out:** a near-zero-entropy frozen state, as in the random energy model, conflicts with the clearly non-zero entropy per neuron (authors' explanation)

- In the paper: Figure 3 shows entropy vs energy per neuron and Figure 4 the probability of silence ([arXiv](https://arxiv.org/abs/1207.6319)). Not copied: arXiv non-exclusive licence

### Ablation Studies

- None; the only comparison is with independent cells

### Efficiency analysis

- Closed-form solution, so no Monte Carlo or iterative fitting is needed

## Preliminaries

### Maximum entropy principle

- Choose the distribution that reproduces selected measurements and is otherwise as random as possible

### Entropy vs energy plot

- Counts how many states exist at each level of improbability; a straight line of slope 1 means rarity and number cancel exactly

## GPU hours

- Not mentioned

## Key takeaways

- A single population statistic already carries a strong signature of collective behaviour
- The probability of silence is a simple, well sampled quantity that bears on criticality without any model
- The model ignores cell identity, so it cannot say which cells cooperate

## What I still do not understand?

- How different would the result be for groups chosen by cell type or distance instead of at random?
- Would a few latent common inputs produce the same near-cancellation?
- How sensitive is the unit slope to bin width and to the choice of movie?

## Ideas to pursue

- Use the count-only model as a cheap baseline before any richer population model
- Repeat for other bin widths and stimuli and see when the cancellation breaks
- Compute the same curve for active-unit counts in sparse artificial network layers

## Similar papers

- [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://doi.org/10.1371/journal.pcbi.1003408)
- [Thermodynamics and signatures of criticality in a network of neurons](https://doi.org/10.1073/pnas.1514188112)
- [Weak pairwise correlations imply strongly correlated network states in a neural population](https://arxiv.org/abs/q-bio/0512013)
- [Are biological systems poised at criticality?](https://arxiv.org/abs/1012.2242)
