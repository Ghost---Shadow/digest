# [Ising Models for >40 Ganglion Cells in a Dense Patch of Salamander Retina](https://www.yumpu.com/en/document/view/9941139/conference-program-and-abstracts-cosyne)

## Meta

* Journal   - Cosyne 2008 program and abstracts, poster II-88 (p. 207)
* Year      - 2008
* Author    - Princeton University (Dario Amodei, Greg Schwartz, Michael Berry)
* Code      - Not mentioned
* Slides    - 
* One liner - Plan and setup for testing pairwise Ising models on more than 40 neighbouring retinal ganglion cells.
* Model     - Fully connected Ising (pairwise maximum entropy) models
* Datasets  - Salamander retina on a 60-channel array; natural scenes, random checkerboards, geometric shapes
* Baselines - Ising models of simulated networks (energy landscape comparison)

## What problem does it solve?

- Note based on the abstract only
- Fully connected Ising models had been shown to work for up to 40 ganglion cells
- Do they still work for more, and could patches of about 200 correlated cells sit near a critical point?

## How does it solve it?

1. Record densely clustered ganglion cells with a 60-channel array (30 um spacing)
2. Fit Ising models for each of three stimulus types
3. Examine the model's energy landscape and compare with simulated networks
4. Compare energy-basin identity with shape identity using mutual information
5. Shuffle each cell's spike train across repeats to separate noise from stimulus correlations
6. Build a 240-channel array for still larger models

### Flow diagram

```mermaid
flowchart TD
    A["Spikes from 40+ neighbouring cells"] --> B["Fit Ising model per stimulus type"]
    B --> C["Energy basins"]
    C --> D["Mutual information with shape shown"]
    A --> E["Shuffle each cell across repeats"]
    E --> F["Noise versus stimulus correlation"]
    B --> G["Compare landscape with simulated networks"]
```

### Algorithm

```python
def shuffle_across_repeats(spikes):  # spikes[cell][repeat] = spike train for the same movie
    # Each cell keeps its own response to the stimulus, but cells no longer share a trial,
    # so only stimulus-driven correlation is left
    return [random_permutation(repeats_of_one_cell) for repeats_of_one_cell in spikes]


def basin_tells_shape(ising_model, spike_words, shapes_shown):
    # Basin: the likely firing pattern a response rolls down into on the model's energy landscape
    basins = [nearest_energy_basin(ising_model, word) for word in spike_words]
    # Mutual information: how much knowing the basin narrows down which shape was shown
    return mutual_information(basins, shapes_shown)
```

### Equations

- Not written out in the abstract

### Model

- Ising model: spike or silence per cell, with pairwise couplings fitted to measured correlations

## How is this paper novel?

- Goes past the cell count previously tested
- Checks whether basins carry stimulus meaning rather than only fitting statistics
- In the paper: one figure shows the 60-channel array ([program](https://www.yumpu.com/en/document/view/9941139/conference-program-and-abstracts-cosyne))

## List of experiments

- **Scale:** Ising models for more than 40 cells under three stimulus types
- **Landscape:** energy landscape versus those of simulated networks
- **Meaning of basins:** mutual information between basin and geometric shape
- **Correlation sources:** shuffled versus unshuffled spike trains

### Why the results come out this way

- The abstract reports no findings, only methods and fabrication progress, so there is no cause to explain

### Ablation Studies

- Shuffling spike trains removes noise correlations while keeping stimulus-driven ones

### Efficiency analysis

- Not mentioned

## Preliminaries

### Energy basin

- Energy is minus the log-probability of a pattern (up to a constant); a basin collects patterns that lead downhill to the same local minimum

## GPU hours

- Not mentioned

## Key takeaways

- An early, forward-looking version of the group's large-population Ising work
- The questions (basins as classes, noise correlations, criticality) are set out before results

## What I still do not understand?

- What the models showed above 40 cells (not reported here)
- How the 240-channel array relates to the 252-channel one in the MEA Meeting entry of the same year

## Ideas to pursue

- Check whether basin-to-shape information grows or saturates as cells are added
- Repeat the shuffle control per cell pair to find which pairs drive noise correlations

## Similar papers

- [Correlations and the Structure of the Population Code in a Dense Patch of Retina](https://www.nmi.de/fileadmin/media/Fotos_Bereiche/Bereich_P._Jones/MEA2008_Proceedings.pdf)
- [Ising models for networks of real neurons](https://arxiv.org/abs/q-bio/0611072)
- [Weak pairwise correlations imply strongly correlated network states in a neural population](https://arxiv.org/abs/q-bio/0512013)
- [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1003408)
