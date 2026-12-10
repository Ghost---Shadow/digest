# [Correlations and the Structure of the Population Code in a Dense Patch of Retina](https://www.nmi.de/fileadmin/media/Fotos_Bereiche/Bereich_P._Jones/MEA2008_Proceedings.pdf)

## Meta

* Journal   - Proceedings of the 6th International Meeting on Substrate-Integrated Microelectrodes (MEA Meeting), p. 197
* Year      - 2008
* Author    - Princeton University (Dario Amodei, Greg Schwartz, Michael Berry)
* Code      - Not mentioned
* Slides    - 
* One liner - Ising models of more than 30 neighbouring retinal ganglion cells sort the population's responses into repeatable classes.
* Model     - Fully connected Ising (pairwise maximum entropy) models
* Datasets  - Salamander retina on a 60-channel array; natural scenes, random checkerboards, geometric shapes
* Baselines - Ising models of simulated networks

## What problem does it solve?

- Note based on the abstract only (the 2-page proceedings entry, read in full)
- Pairwise Ising models had described small groups of ganglion cells well; do they work for larger, densely packed groups?
- Do the model's preferred activity states mean something about the stimulus?

## How does it solve it?

1. Fabricate dense arrays with 30 um electrode spacing (60 channels used here; a 252-channel array built for larger models)
2. Record salamander ganglion cells under three kinds of stimulus
3. Fit an Ising model for each stimulus type
4. Find the energy basins (groups of firing patterns that drain to the same likely state) and the average stimulus that triggers each
5. Check that basins repeat across presentations and survive removing data
6. Compare noise correlations with stimulus correlations

### Flow diagram

```mermaid
flowchart TD
    A["Dense array on salamander retina"] --> B["Spike trains of 30+ neighbouring cells"]
    B --> C["Fit Ising model per stimulus type"]
    C --> D["Find energy basins"]
    D --> E["Average stimulus for each basin"]
    D --> F["Repeatability and data-removal checks"]
    C --> G["Noise versus stimulus correlations"]
```

### Algorithm

```python
def classify_population_responses(spike_words, stimulus_frames):
    # spike_words: one on/off vector per time bin (bin width is not stated)
    # Ising model: the least-assuming distribution matching firing rates and pairwise correlations
    ising_model = fit_ising_model(spike_words)

    stimuli_by_basin = {}
    for spike_word, frame in zip(spike_words, stimulus_frames):
        # Roll downhill in energy (energy = minus log-probability) to the nearest likely pattern
        # The abstract names basins but not the search method; single-cell flips are my assumption
        basin = descend_to_local_energy_minimum(ising_model, spike_word)
        stimuli_by_basin.setdefault(basin, []).append(frame)

    # If a basin is a feature class, its triggering stimuli should share something
    return {basin: average(frames) for basin, frames in stimuli_by_basin.items()}
```

### Equations

- Not written out in the entry. Standard form: `P(pattern) proportional to exp(sum(field_i * spike_i) + sum(coupling_ij * spike_i * spike_j))`

### Model

- One field per cell (its firing tendency) and one coupling per pair

## How is this paper novel?

- Pushes pairwise models to larger, densely clustered groups
- Reads the model's energy basins as the retina's own response classes
- Pairs the analysis with custom dense arrays
- In the paper: Figure 1 shows the 60-channel array and Figure 2 the 252-channel array ([proceedings](https://www.nmi.de/fileadmin/media/Fotos_Bereiche/Bereich_P._Jones/MEA2008_Proceedings.pdf))

## List of experiments

- **Model scale:** accuracy of Ising models for more than 30 cells, one per stimulus type (the entry states the aim but reports no accuracy)
- **Landscape comparison:** the data model's probability landscape versus that of models from simulated networks
- **Repeatability:** do the same basins appear on repeated showings of a video
- **Robustness:** do the basins survive removing part of the data
- **Correlation sources:** noise correlations versus stimulus correlations and their roles in the code

### Why the results come out this way

```mermaid
flowchart LR
    A["Cells are correlated, partly beyond the shared stimulus"] --> B["Ising couplings shape an energy landscape"]
    B --> C["Many patterns drain into the same basin"]
    C --> D["Classes repeat across trials and survive data removal"]
```

- **Basins are repeatable and robust.** The entry gives no reason; grouping nearby patterns would absorb single-cell trial-to-trial noise (my reading)
- **Noise correlations are small but significant, and matter to the model.** The entry gives no reason for their size or origin

### Ablation Studies

- Removing part of the data and checking whether the basin structure holds

### Efficiency analysis

- Not mentioned

## Preliminaries

### Noise versus stimulus correlation

- Stimulus correlation: two cells fire together because they see the same input
- Noise correlation: they still co-vary across repeats of an identical input

## GPU hours

- Not mentioned

## Key takeaways

- The population's states fall into reproducible classes, so a downstream reader could use the class rather than the exact pattern
- Stimulus alone does not explain all of the correlation
- This is a short conference entry, so the evidence is only asserted

## What I still do not understand?

- How accurate the models were at this size
- What the comparison with simulated networks showed (not reported)
- Which time bin was used, and how much the basins depend on it

## Ideas to pursue

- Test whether basin labels decode the stimulus better than raw patterns
- Refit without couplings and see which basins disappear

## Similar papers

- [Ising Models for >40 Ganglion Cells in a Dense Patch of Salamander Retina](https://www.yumpu.com/en/document/view/9941139/conference-program-and-abstracts-cosyne)
- [Weak pairwise correlations imply strongly correlated network states in a neural population](https://arxiv.org/abs/q-bio/0512013)
- [Spin glass models for a network of real neurons](https://arxiv.org/abs/0912.5409)
- [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1003408)
