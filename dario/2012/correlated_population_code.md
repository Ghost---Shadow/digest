# [Low error discrimination using a correlated population code](https://doi.org/10.1152/jn.00564.2011)

## Meta

* Journal   - Journal of Neurophysiology 108(4):1069-1088
* Year      - 2012
* Author    - Princeton University, Max Planck Institute for Biological Cybernetics (Greg Schwartz, Jakob Macke, Dario Amodei, Hanlin Tang, Michael J. Berry II)
* Code      - Not mentioned
* Slides    - 
* One liner - Reading retinal activity with near zero error needs decoders that account for correlations between cells, and their advantage appears only in large populations.
* Model     - Maximum likelihood decoders (independent, mixture, pairwise maximum entropy)
* Datasets  - 162 salamander retinal ganglion cells from 12 retinas; flashed black shapes, 36 equal-area ones used in most analyses, 150 repeats each
* Baselines - Cell-count decoder, independent (linear) decoder, optimal linear classifier, tempotron

## What problem does it solve?

- Cells that see the same stimulus have correlated responses; how much does ignoring this cost a downstream reader?
- Earlier studies used small populations, where the cost may look negligible
- Can a linear readout reach the very low error rates that behaviour needs?

## How does it solve it?

### Experimental flow

1. Flash shapes for 500 ms with a grey screen between them
2. Describe each cell's response: spike or not in a 100 ms window, spike counts, several time bins, or first-spike latency
3. Task: detect one target shape among the others while keeping a 99% hit rate
4. Compare decoders by false-alarm rate with cross-validation
5. Pool cells across retinas to reach large populations; compare simultaneous with shuffled trials to isolate noise correlation

### Flow diagram

```mermaid
flowchart TD
    A["Flashed shapes"] --> B["Ganglion cell responses"]
    B --> C["Response code: binary, counts, bins, latency"]
    C --> D["Independent linear decoder"]
    C --> E["Mixture decoder keeps signal correlation"]
    C --> F["Pairwise maximum entropy decoder"]
    D --> G["False alarms at fixed hit rate"]
    E --> G
    F --> G
    G --> H["Vary population size and distracter count"]
```

### Algorithm

```python
fired = spike_count(trials, start_ms=100, stop_ms=200) > 0     # one yes/no per cell per trial

def prob_if_cells_independent(response, spike_probability):
    return product(where(response, spike_probability, 1 - spike_probability))

for target in shapes:
    distracters = [shape for shape in shapes if shape != target]
    p_target = firing_fraction(train, target)                  # one number per cell
    p_any_distracter = firing_fraction(train, distracters)

    def independent_score(response):
        # ignores that cells co-vary across distracters, so it reduces to a weighted sum of cells
        return log(prob_if_cells_independent(response, p_target)
                   / prob_if_cells_independent(response, p_any_distracter))

    def mixture_score(response):
        # average over shapes AFTER multiplying over cells: this keeps signal correlation
        distracter_prob = mean(prob_if_cells_independent(response, firing_fraction(train, shape))
                               for shape in distracters)
        return log(prob_if_cells_independent(response, p_target) / distracter_prob)

    def max_entropy_score(response):
        # one model of all responses, pairs included, learned without knowing which shape was shown
        return log(prob_if_cells_independent(response, p_target)
                   / pairwise_max_entropy_model.prob(response))

    for score in (independent_score, mixture_score, max_entropy_score):
        threshold = value_keeping_target_hits(score, hit_rate=0.99)   # targets are rare, so fix hits
        false_alarm_rate = fraction_above(score(distracter_test_trials), threshold)
```

### Equations

- Independent decoder: target if `sum_i w_i * fired_i >= threshold`, `w_i = log[p_i (1 - q_i)] - log[q_i (1 - p_i)]` (`p_i`, `q_i`: firing probability of cell `i` for target and distracters)
- Mixture: `P(response | distracter) = mean over shapes of product over cells of P(cell response | shape)`
- Maximum entropy: `P(response) = exp(sum_i h_i r_i + sum_ij J_ij r_i r_j) / Z`

### Model

- Mixture decoder needs shape labels for every training trial, so the authors treat it as an ideal reference, not as biology

## How is this paper novel?

- Shows that the cost of ignoring correlations depends strongly on population size
- Finds that precise timing and correlation interact: the timing code pays off through nonlinear readout
- Proposes a plausible readout: pairwise terms learned without labels, computed by dendritic nonlinearities

## List of experiments

- **Cell count, independent, mixture:** false-alarm rate for each target shape
- **Population size:** how the linear vs nonlinear gap changes with the number of cells
- **Number of distracters:** how error depends on the size of the stimulus set
- **Decision boundaries:** visualised in a reduced response space
- **Response codes:** burst, multi-spike, several time windows, first-spike latency with added timing jitter
- **Noise correlation:** simultaneous vs shuffled trials within recorded patches
- **Other readouts:** optimal linear classifier, tempotron (a spike-timing linear readout), maximum entropy decoder

### Why the results come out this way

```mermaid
flowchart TD
    A["Cells share stimulus drive"] --> B["Signal correlation"]
    B --> C["Cell pairs grow much faster than cells"]
    C --> D["Correlation negligible in small groups, large in big ones"]
    B --> E["Flat boundary cannot separate target from distracters"]
    E --> F["Linear decoders level off"]
    E --> G["Curved boundary of mixture decoder succeeds"]
    H["First spike latency"] --> I["Gain realised mainly by nonlinear readout"]
    G --> I
    J["Latencies assumed independent"] --> K["Max entropy decoder trails mixture"]
```

- **Total spike count discriminates poorly.** Why: the shapes share area and contrast, so identity lies in which cells fire (authors' explanation)
- **Linear and nonlinear decoders match in small groups but not large ones.** Why: pairs, and so total correlation, grow faster than the number of cells (authors' explanation; population size sweep)
- **Nonlinear beats linear.** Why: a hyperplane cannot separate the overlapping clouds of target and distracter responses, while a curved boundary can (authors' explanation)
- **Latency helps the nonlinear decoder far more than the linear one.** The authors call it a beneficial interaction with signal correlation but give no detailed mechanism
- **The best linear classifier improves on the independent one but still trails.** Why: a weighted sum cannot express the structure that correlations impose (authors' explanation; ablation of the nonlinearity)
- **The tempotron gives little gain.** Why: the task probably exceeds its capacity (authors' suggestion, not tested)
- **Maximum entropy with latency falls short of the mixture decoder.** Why: mostly the assumption that latencies are independent, since a hybrid with full spiking statistics and independent latencies does about the same (ablation)
- **Noise correlation matters about as much as signal correlation in recorded patches.** No reason given, and the authors warn against extrapolating from small patches

- In the paper: Figure 6 shows error against population size, Figure 7 the decision boundaries, Figure 12 the maximum entropy decoder and a dendritic implementation ([free full text](https://europepmc.org/articles/PMC3424080)). Not copied: American Physiological Society copyright

### Ablation Studies

- **Signal correlation:** mixture vs independent
- **Noise correlation:** simultaneous vs shuffled
- **Latency statistics:** hybrid decoder with independent latencies
- **Linear weights:** analytic independent weights vs optimised weights

### Efficiency analysis

- Which decoders need labelled trials, and which can be learned from the response statistics alone

## Preliminaries

### Signal vs noise correlation

- Signal: cells co-vary because they respond to the same stimuli. Noise: they co-vary across repeats of one stimulus

### Maximum likelihood decoder

- Choose the answer under which the observed response is most probable

## GPU hours

- Not mentioned

## Key takeaways

- Coarse properties can be read from total spikes; fine shape identity needs cell identity, timing and correlations
- Conclusions about correlations from small populations may not carry over to large ones
- Pairwise terms capture much of the benefit without knowing stimulus labels

## What I still do not understand?

- Large populations were pooled across retinas, so what do noise correlations do at that scale?
- Do real downstream neurons implement the pairwise dendritic terms?
- How does the result hold for natural images or when the task is not one target against many?

## Ideas to pursue

- Compare with small neural network decoders trained on the same responses
- Learn which pairs matter and prune the rest of the couplings
- Repeat with a single large simultaneous recording to measure noise correlation effects directly

## Similar papers

- [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://doi.org/10.1371/journal.pcbi.1003408)
- [Mapping a complete neural population in the retina](https://doi.org/10.1523/JNEUROSCI.0723-12.2012)
- [Weak pairwise correlations imply strongly correlated network states in a neural population](https://arxiv.org/abs/q-bio/0512013)
- [High-Fidelity Coding with Correlated Neurons](https://arxiv.org/abs/1307.3591)
