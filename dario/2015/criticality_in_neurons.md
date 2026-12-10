# [Thermodynamics and signatures of criticality in a network of neurons](https://doi.org/10.1073/pnas.1514188112)

## Meta

* Journal   - PNAS 112(37) (preprint: [arXiv 1407.5946](https://arxiv.org/abs/1407.5946))
* Year      - 2015
* Author    - IST Austria, ENS Paris, Institut de la Vision, Princeton University, CUNY (Gašper Tkačik, Thierry Mora, Olivier Marre, Dario Amodei, Stephanie E. Palmer, Michael J. Berry II, William Bialek)
* Code      - Not mentioned
* Slides    - 
* One liner - Treating log-probability as energy, a patch of retina looks poised at an unusual critical point: less probable activity patterns are more numerous in almost exact compensation.
* Model     - K-pairwise maximum entropy models, plus direct counting of activity patterns
* Datasets  - Up to 160 salamander retinal ganglion cells watching natural movies; checkerboard and full-field flicker controls (preprint appendix)
* Baselines - Independent neurons; models with correlations scaled up or down

## What problem does it solve?

- Note based on the full preprint (v1) plus the PMC page of the published version
- Neurons are not independent, so how should the collective activity of a whole population be summarised?
- Statistical mechanics says large systems have a "thermodynamic limit"; does a real neural network show one, and where in parameter space does it sit?

## How does it solve it?

### Argument and method flow

1. Define the energy of a spike pattern as minus its log-probability relative to the most likely pattern
2. Count how many patterns lie below each energy; the log of that count is the entropy `S(E)`
3. Estimate `S(E)` twice: by counting patterns in the data, and from maximum entropy models
4. Look at entropy per neuron against energy per neuron as the group grows
5. Rescale the model by a fictitious temperature and compute heat capacity
6. Challenge the result with alternative explanations

### Flow diagram

```mermaid
flowchart TD
    A["Spike patterns of N retinal cells"] --> B["Energy of pattern = minus log probability"]
    B --> C["Direct count of patterns below each energy"]
    A --> D["Fit K-pairwise model"]
    D --> E["Model density of states and heat capacity"]
    C --> F["Entropy vs energy per neuron as N grows"]
    E --> F
    F --> G["Near unit slope: signature of criticality"]
    G --> H["Controls: data amount, correlation strength, stimulus"]
```

### Algorithm

```python
def entropy_energy_curve(spike_words, group_size):
    neurons = random_neurons(group_size)
    counts = count_each_pattern(spike_words[:, neurons])       # 20 ms spike/silence words
    probability = counts / counts.sum()
    energy = -log(probability / probability.max())             # most common pattern gets energy 0
    for energy_limit in energy_grid:
        # cumulative count, so no histogram binning along the energy axis is needed
        entropy = log(number_of_patterns(energy < energy_limit))
        yield energy_limit / group_size, entropy / group_size  # per neuron, to compare group sizes

def heat_capacity(model_energy, temperature):
    # temperature 1 is the fitted retina; other values scale every model parameter together
    words = metropolis_sample(lambda word: model_energy(word) / temperature)
    return variance(model_energy(word) for word in words) / temperature ** 2

def correlation_rescaled_model(strength):
    # strength 0: independent cells, 1: the real data, 2: doubled interactions
    couplings, synchrony = strength * pair_coupling, strength * synchrony_potential
    # refit the biases so spike rates stay fixed and only the correlations change
    biases = solve_biases_matching_spike_rates(couplings, synchrony)
    return energy_model(biases, couplings, synchrony)
```

### Equations

- `E(word) = -ln[P(word) / P(most likely word)]`
- `S(E) = ln(number of words with energy below E)`
- Typical energy at temperature 1: `dS/dE = 1`
- Heat capacity: `C(T) = variance(E) / T^2`
- If `S = E` over a range, the second and all higher derivatives of `S` vanish

### Model

- `P(word) = exp(-E) / Z`, `E` made of per-cell biases, pairwise couplings and a potential `V(K)` on the number of spiking cells
- Fitted and validated in the companion [PLoS paper](https://doi.org/10.1371/journal.pcbi.1003408)

## How is this paper novel?

- Builds entropy against energy directly from recorded neurons, without needing a model for that part
- Reports a critical point of an unusual kind: the balance holds over a wide range of probabilities, not only near the typical one
- Tests whether the signature survives changes in data amount, correlation strength and stimulus

## List of experiments

- **Direct counting:** entropy vs energy per neuron over many random groups, extrapolated to infinite size
- **Model-based:** the same relation from maximum entropy models of growing groups
- **Heat capacity:** peak height and position against temperature and group size, with an independent-neuron reference
- **Correlation strength:** entropy, density of states and heat capacity for rescaled correlations
- **Limited data:** heat capacity from models trained on fractions of the recording
- **Other stimuli:** the same analysis for checkerboard and full-field flicker movies
- **Shuffled surrogate:** probability of silence when each cell's movie repeats are permuted independently

### Why the results come out this way

```mermaid
flowchart TD
    A["Spikes are sparse"] --> B["More spikes means less probable pattern"]
    C["More ways to arrange more spikes"] --> D["Trade-off between rarity and number"]
    B --> D
    E["Correlations at the measured strength"] --> F["Trade-off nearly balances"]
    D --> F
    F --> G["No single typical probability"]
    G --> H["Large variance of log probability"]
    H --> I["Heat capacity peak near temperature 1"]
    J["Weaker or stronger correlations"] --> K["Balance breaks"]
    L["Adaptation (hypothesis)"] -.-> E
```

- **Entropy approaches energy as groups grow.** The biological cause is not established. The authors suggest that anatomy and adaptation tune correlation strength to this point (authors' explanation, offered as a prediction to test)
- **The heat capacity peak sharpens and moves toward the real network's temperature.** Why: this restates the balance, since heat capacity is the variance of log-probability (authors' explanation)
- **Independent neurons do not reproduce it.** Why: even with the real spread of spike rates they cannot produce the observed repeats of patterns or the faster-than-linear growth of heat capacity (ablation)
- **Stronger correlations break the balance.** Why: activity collapses onto a few prototype patterns, as in an associative memory (authors' explanation; ablation)
- **Weaker correlations break it too.** Why: the system approaches independent neurons (ablation)
- **Not an overfitting artefact:** the peak survives training on small fractions of the data (ablation)
- **Not just stimulus statistics:** signatures appear for very different movies, and a surrogate where cells respond independently to the movie gets silence wrong (preprint appendix; ablation)
- **Hidden fluctuating inputs would not remove the puzzle.** Why: such models can be mathematically identical to interacting ones, but the input distribution would then need the same fine tuning (authors' explanation)

- In the paper: Figures 3, 4 and 5 show entropy vs energy, the heat capacity peak, and the effect of rescaling correlations ([arXiv](https://arxiv.org/abs/1407.5946)). Not copied: neither the preprint nor the PNAS open access licence is Creative Commons

### Ablation Studies

- Interaction terms scaled from off to doubled, at fixed spike rates
- Training data reduced to fractions of the recording
- Natural movie replaced by artificial stimulus ensembles
- Repeat labels shuffled per cell

### Efficiency analysis

- Direct counting covers less of the curve as groups grow, so models and extrapolation fill the gap
- Wang-Landau sampling for the density of states, cross-checked against the heat capacity route

## Preliminaries

### Thermodynamic limit

- As the number of units grows, entropy per unit becomes a smooth function of energy per unit

### Critical point

- Parameters where fluctuations become anomalously large; here, the spread of log-probabilities across patterns

## GPU hours

- Not mentioned

## Key takeaways

- Any probability distribution over many variables can be given a thermodynamics, with no physical temperature needed
- The retina's patterns have no typical probability, which gives a code with a wide dynamic range of surprise
- That is not an efficient code in the usual sense (authors' statement)
- Possible benefits such as sensitivity to inputs are speculation; the authors say decisive tests are still needed

## What I still do not understand?

- How much of the signature would any system with unobserved fluctuating inputs show? The authors note that broad input distributions may give it generically
- Does adaptation really restore the critical state after the input statistics change?
- How reliable is extrapolation to infinite size for a patch with a finite number of cells?

## Ideas to pursue

- Switch stimulus statistics abruptly and track the heat capacity peak during adaptation
- Run the same analysis on simulated independent-encoding neurons driven by one latent variable
- Apply entropy-energy plots to activations or token distributions of trained neural networks

## Similar papers

- [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://doi.org/10.1371/journal.pcbi.1003408)
- [The simplest maximum entropy model for collective behavior in a neural network](https://arxiv.org/abs/1207.6319)
- [Are biological systems poised at criticality?](https://arxiv.org/abs/1012.2242)
- [Mapping a complete neural population in the retina](https://doi.org/10.1523/JNEUROSCI.0723-12.2012)
