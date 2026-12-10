# [Multi-electrode array recording from salamander retinal ganglion cells](https://doi.org/10.15479/AT:ISTA:61)

## Meta

* Journal   - IST Austria research data (dataset, CC0)
* Year      - 2017
* Author    - Princeton University, IST Austria, Weizmann Institute (Olivier Marre, Gašper Tkačik, Dario Amodei, Elad Schneidman, William Bialek, Michael J. Berry II)
* Code      - Not mentioned
* Slides    - 
* One liner - Binary spike words from 160 retinal ganglion cells watching the same natural movie many times.
* Model     - None (dataset)
* Datasets  - 160 cells, 297 repeats of a 19 s movie, 20 ms bins
* Baselines - None (dataset)

## What problem does it solve?

- Releases the preprocessed recording behind [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://doi.org/10.1371/journal.pcbi.1003408), so population coding analyses can be repeated or extended
- This note is from the repository metadata and that paper's methods; I did not open the data files

## How does it solve it?

### Collection and preprocessing (from the paper)

1. Isolate a tiger salamander retina and place the ganglion cell side on a multi-electrode array
2. Show a grayscale movie of fish and water plants at 30 frames per second, repeated 297 times
3. Sort spikes with software built for the dense array; 234 cells pass waveform and refractory checks
4. Keep the 160 whose firing is most stable across repeats
5. Mark each 20 ms bin as 1 if the cell spiked at least once, else 0

### Flow diagram

```mermaid
flowchart LR
    A["Salamander retina"] --> B["Multi-electrode array"]
    M["Repeated natural movie"] --> A
    B --> C["Spike sorting and quality checks"]
    C --> D["Keep most stable cells"]
    D --> E["Binary 20 ms words"]
    E --> F["mat file and zipped text file"]
```

![Stimulus, spike raster and binary words](figures/retina_mea_dataset_fig1.png)

- Top to bottom: movie frames, spikes of 120 cells, and a zoom showing the spike/silence coding (the paper draws silence as `-1`)
- Credit: Figure 1 from Tkačik, Marre, Amodei, Schneidman, Bialek and Berry, CC BY, [PLoS Comput Biol](https://doi.org/10.1371/journal.pcbi.1003408)

### Algorithm

```python
words = zeros((movie_repeats, neurons, time_bins))
for repeat, neuron, time_bin in every_index(words):
    # 20 ms was chosen because correlations between cells are most prominent at that time scale
    words[repeat, neuron, time_bin] = 1 if spiked_at_least_once(repeat, neuron, time_bin) else 0
```

### Format

- `.mat` array: repeats x neurons x time
- Zipped `.txt` array: neurons x samples
- Both files are small (a few MB in total)

## How is this paper novel?

- Many cells from one densely sampled patch, with enough repeats to separate stimulus-driven structure from trial-to-trial variation

## List of experiments

- None (dataset)

### Why the results come out this way

- None (dataset); see the analysis note for the paper that used it

### Ablation Studies

- None (dataset)

### Efficiency analysis

- None (dataset)

## Preliminaries

### Spike word

- The vector saying which cells spiked in one time bin

## GPU hours

- Not mentioned

## Key takeaways

- A ready-made benchmark for population models, free to reuse under CC0
- Binning discards spike counts above one and timing within a bin
- Bins within a repeat are not independent, so split train and test by whole repeats

## What I still do not understand?

- Whether cell positions, receptive fields or movie frames are available anywhere; the description mentions only the binary arrays
- How the `.txt` samples axis orders repeats and time

## Ideas to pursue

- Train a small autoregressive or masked transformer on the words and compare held-out likelihood with K-pairwise models
- Test whether learned latent states match the paper's energy basins

## Similar papers

- [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://doi.org/10.1371/journal.pcbi.1003408)
- [Thermodynamics and signatures of criticality in a network of neurons](https://doi.org/10.1073/pnas.1514188112)
- [The simplest maximum entropy model for collective behavior in a neural network](https://arxiv.org/abs/1207.6319)
- [Mapping a complete neural population in the retina](https://doi.org/10.1523/JNEUROSCI.0723-12.2012)
