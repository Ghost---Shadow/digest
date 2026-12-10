# [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://doi.org/10.1371/journal.pcbi.1003408)

## Meta

* Journal   - PLoS Computational Biology 10(1) (preprint: [arXiv 1306.3061](https://arxiv.org/abs/1306.3061))
* Year      - 2014
* Author    - IST Austria, Institut de la Vision, Princeton University, Weizmann Institute (Gašper Tkačik, Olivier Marre, Dario Amodei, Elad Schneidman, William Bialek, Michael J. Berry II)
* Code      - Not mentioned
* Slides    - 
* One liner - Maximum entropy models, with one extra constraint on how many cells spike together, describe the joint activity of up to 120 retinal neurons and expose clustered, redundant, very uneven population codes.
* Model     - Pairwise (Ising) and "K-pairwise" maximum entropy models
* Datasets  - 160 salamander retinal ganglion cells watching a 19 s natural movie repeated 297 times ([released dataset](https://doi.org/10.15479/AT:ISTA:61))
* Baselines - Independent-neuron model, pairwise model

## What problem does it solve?

- `N` neurons have `2^N` spike/silence patterns, so beyond about 20 cells their probabilities cannot be measured by counting
- Pairwise maximum entropy models worked for 10 to 15 retinal cells; unclear whether they still work above 100
- If they do, what collective behaviour does a large population show?

## How does it solve it?

### Experimental flow

1. Record ganglion cells with a 252-channel multi-electrode array while a fish-tank movie plays; keep 160 stable cells
2. Cut time into 20 ms bins: each cell is `+1` (spiked) or `-1` (silent)
3. Fit the least structured distribution that matches each cell's spike rate, every pairwise correlation and, for K-pairwise, the distribution of how many cells fire together
4. Test on held-out movie repeats and on statistics that were never fitted
5. Read the fitted model as a statistical physics system: energy minima, entropy, coincidences, predictability

### Flow diagram

```mermaid
flowchart TD
    A["Retina watches repeated natural movie"] --> B["Binary spike words in 20 ms bins"]
    B --> C["Measure spike rates, pair correlations, count of active cells"]
    C --> D["Fit K-pairwise model with Monte Carlo"]
    D --> E["Check on held-out repeats and unfitted statistics"]
    E --> F["Energy basins"]
    E --> G["Entropy and coincidence probability"]
    E --> H["Predict one cell from all the others"]
```

### Algorithm

```python
spike_words = bin_spikes(recording, bin_ms=20)          # +1 spiked, -1 silent, per neuron per bin
# hold out whole repeats: bins inside one repeat are not independent, the movie drives them
train_words, test_words = split_by_movie_repeat(spike_words, test_repeats=20)
targets = (spike_rates(train_words),
           pairwise_correlations(train_words),
           active_count_histogram(train_words))         # how often exactly K cells fire together

def energy(word):                                       # low energy means probable word
    active_count = number_of_spiking_cells(word)
    return -(cell_bias @ word
             + 0.5 * word @ pair_coupling @ word
             + synchrony_potential[active_count])       # the extra "K" term

while not matches_within_data_error(model_statistics, targets):
    samples = monte_carlo_sample(energy)                # summing over all 2^N words is impossible
    # update parameters one at a time, choosing the one that most improves a likelihood bound
    greedy_parameter_update(samples, targets)           # sampling noise also acts as mild regularization

def energy_basin(word):                                 # which stable pattern does this word belong to?
    while some_single_cell_flip_lowers(energy, word):
        word = apply_that_flip(word)
    return word                                         # a local energy minimum

def spike_probability_from_others(word, neuron):        # no movie frame is ever used
    energy_gap = energy(with_silent(word, neuron)) - energy(with_spike(word, neuron))
    return sigmoid(energy_gap)
```

### Equations

- `P(word) = exp(-H(word)) / Z`
- `H = - sum_i h_i s_i - 1/2 sum_ij J_ij s_i s_j - V(K)`, with `K` the number of spiking cells
- Multi-information: `I_N = entropy(independent model) - entropy(K-pairwise model)`

### Model

- Pairwise model has about `N^2 / 2` parameters; the synchrony term adds only about `N`
- Entropy comes from integrating the model's heat capacity, cross-checked with Wang-Landau sampling and the probability of silence

## How is this paper novel?

- Fits and validates maximum entropy models on more than 100 simultaneously analysed real neurons
- K-pairwise: a cheap global constraint that repairs the pairwise model at large `N`
- Uses the model without the stimulus, so any structure found is something a downstream brain area could also find

## List of experiments

- **Fit quality:** do model spike rates and correlations match the data within bootstrap error bars?
- **Overfitting:** log-likelihood on held-out versus training repeats, across group sizes
- **Synchrony:** probability of `K` co-spiking cells and of total silence, data vs independent vs pairwise
- **Unfitted statistics:** three-cell correlations and the distribution of energies, pairwise vs K-pairwise
- **Effective field:** does a cell's spike probability follow the model's parameter-free prediction from the other cells?
- **Basins:** how many appear as `N` grows, and do they recur across movie repeats and different subgroups?
- **Capacity and surprise:** entropy, and the chance that two random time bins show the same word
- **Redundancy:** correlation between a cell's predicted and observed firing over time

### Why the results come out this way

```mermaid
flowchart TD
    A["Weak but widespread correlations"] --> B["Effects add up across many cells"]
    B --> C["Independent model misses co-spiking"]
    B --> D["Pairs alone miss population-wide activity level"]
    D --> E["Constrain active-cell count"]
    E --> F["Unfitted statistics predicted better"]
    G["Couplings of both signs"] --> H["Frustration"]
    H --> I["Many local energy minima"]
    I --> J["Same basin recurs on repeated stimulus"]
    B --> K["Cells constrain each other"]
    K --> L["One cell is predictable from the rest"]
```

- **The independent model fails even for small groups.** Why: correlations are weak per pair but shared by most pairs, so they add up (authors' explanation; independent vs pairwise comparison)
- **The pairwise model degrades as groups grow, especially for silence and large co-spiking events.** Why: something about global activity is not captured by rates and pairs. The authors suggest it could act like an inhibitory interneuron with near-global connections, but treat this as interpretation only (authors' explanation)
- **Adding the count constraint also improves three-cell correlations, although it says nothing about which cells fire.** The paper gives no firm reason
- **Three-cell prediction error does not grow with `N`.** Why: larger groups cover more of the connected patch, leaving fewer hidden neurons to create apparent higher-order effects (authors' suggested explanation)
- **Many energy basins appear in larger groups.** Why: positive and negative couplings cannot all be satisfied at once, which creates many local minima (authors' explanation)
- **Predicting a cell from the others gets better with more cells.** Why: the population response is redundant, so other cells already carry what this cell would say (authors' explanation; group size sweep)
- **Identical words recur far more often than independent cells would allow.** Why: probability is spread very unevenly; silence is unusually likely and active words also span a wide range (authors' explanation)
- **No overfitting.** Why: the constraints are low-order statistics that the long recording estimates tightly (authors' explanation; held-out test)

![Synchrony in data and models](figures/collective_behavior_retina_fig5.png)

- Red is data, gray assumes independent cells, black is pairwise: the pairwise curve separates from the data as groups grow, which motivates the extra count term
- Credit: Figure 5 from Tkačik, Marre, Amodei, Schneidman, Bialek and Berry, CC BY, [PLoS Comput Biol](https://doi.org/10.1371/journal.pcbi.1003408)

![Predicting one cell from the rest](figures/collective_behavior_retina_fig15.png)

- One cell's firing (red) is increasingly recovered from other cells alone as more of them are included
- Credit: Figure 15 from Tkačik, Marre, Amodei, Schneidman, Bialek and Berry, CC BY, [PLoS Comput Biol](https://doi.org/10.1371/journal.pcbi.1003408)

### Ablation Studies

- **Constraint sets:** rates only, rates plus pairs, plus active-cell count
- **Group size:** 30 random subgroups at each size from 10 to 120
- **Sampler:** same vs random starting states, to confirm Monte Carlo burn-in

### Efficiency analysis

- Parameter count of pairwise vs K-pairwise models
- Counting-based entropy estimators compared with model-based ones, to find where counting stops being reliable

## Preliminaries

### Maximum entropy model

- The distribution that matches chosen measured averages and otherwise assumes as little as possible; it has the same form as a Boltzmann distribution

### Metastable state

- A pattern whose energy rises if any single cell is flipped; patterns that slide downhill to it form its basin

## GPU hours

- Not mentioned

## Key takeaways

- Weak pairwise correlations still give strong collective behaviour, because there are many of them
- One global statistic (how many cells are active) adds much of what pairs miss
- The population code is redundant and clustered, which allows error correction
- A good fit does not show that the couplings are real synapses or that the retina is in equilibrium (authors' caveat)

## What I still do not understand?

- What circuit produces the global activity constraint?
- Do energy basins correspond to distinct visual features? The models never look at the stimulus
- The data are one long movie experiment; how much do basins and entropy change with other stimuli or retinas?

## Ideas to pursue

- Add a latent common-input variable and see whether it replaces the count term
- Decode movie content from basin identity and compare with decoding from raw words
- Add time-lagged constraints, since bins are treated as independent snapshots

## Similar papers

- [Thermodynamics and signatures of criticality in a network of neurons](https://doi.org/10.1073/pnas.1514188112)
- [The simplest maximum entropy model for collective behavior in a neural network](https://arxiv.org/abs/1207.6319)
- [Weak pairwise correlations imply strongly correlated network states in a neural population](https://arxiv.org/abs/q-bio/0512013)
- [Low error discrimination using a correlated population code](https://doi.org/10.1152/jn.00564.2011)
- [Mapping a complete neural population in the retina](https://doi.org/10.1523/JNEUROSCI.0723-12.2012)
