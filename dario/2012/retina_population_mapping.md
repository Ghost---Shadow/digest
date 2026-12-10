# [Mapping a complete neural population in the retina](https://doi.org/10.1523/JNEUROSCI.0723-12.2012)

## Meta

* Journal   - The Journal of Neuroscience 32(43):14859-14873
* Year      - 2012
* Author    - Princeton University, Columbia University, Washington University in St. Louis (Olivier Marre, Dario Amodei, Nikhil Deshmukh, Kolia Sadeghi, Frederick Soo, Timothy E. Holy, Michael J. Berry II)
* Code      - Not mentioned
* Slides    - 
* One liner - A large, dense electrode array plus mostly automated spike sorting records nearly all ganglion cells in a patch of salamander retina at once.
* Model     - Mostly automated spike-sorting algorithm (details not in the abstract)
* Datasets  - Over 200 simultaneously recorded salamander retinal ganglion cells
* Baselines - Not mentioned

## What problem does it solve?

- Note based on the abstract only
- Understanding how a local circuit jointly encodes information needs simultaneous recordings from nearly all the relevant neurons

## How does it solve it?

### Experimental flow

1. Record with a large and dense multielectrode array
2. Assign spikes to cells with a mostly automated sorting algorithm
3. Estimate what fraction of the ganglion cells over the array were captured, using labeling and imaging
4. Check how completely the receptive fields cover visual space
5. Map the spatial arrangement of cell types

### Flow diagram

```mermaid
flowchart TD
    A["Dense multielectrode array"] --> C["Hundreds of overlapping ganglion cells at once"]
    B["Mostly automated spike sorting"] --> C
    C --> D["Labeling and imaging estimate completeness"]
    C --> E["Receptive field coverage of visual space"]
    D --> F["Near-complete population"]
    E --> F
    F --> G["Spatial layout of cell types"]
    F --> H["Cells with no measurable receptive field"]
```

- Companion papers by the same group that cite this work describe a 252-electrode array with 30 µm spacing ([arXiv 1207.6319](https://arxiv.org/abs/1207.6319)), covering a `450 x 450` µm patch with about 200 ganglion cells ([arXiv 1306.3061](https://arxiv.org/abs/1306.3061))

### Algorithm

- Not written: the abstract does not describe the sorting algorithm

## How is this paper novel?

- Near-complete sampling of one local population, where partial samples leave gaps
- Identifies a group of ganglion cells that respond reliably to natural and artificial stimuli but have no measurable receptive field

## List of experiments

- **Completeness:** fraction of ganglion cells over the array that were recorded
- **Coverage:** how fully the recorded receptive fields tile a region of visual space
- **Organization:** spatial layout of different cell types
- **Unmapped cells:** reliability of responses in cells with no measurable receptive field

### Why the results come out this way

```mermaid
flowchart TD
    A["Dense electrodes and automated sorting"] --> B["Nearly all cells captured"]
    B --> C["Cell type layouts can be mapped"]
    B --> D["Unusual cells are not lost from the sample"]
    D --> E["Group without measurable receptive field"]
```

- **Nearly complete recording.** Why: the combination of array density and automated sorting (authors' explanation, from the abstract)
- **A new group of cells becomes visible.** Why: near-completeness is what allowed it (authors' explanation, from the abstract)
- **Why those cells have no measurable receptive field:** the abstract gives no reason

- In the paper: figures were not accessible to me. Europe PMC lists the licence as CC BY-NC-SA, so nothing is copied

### Ablation Studies

- Not mentioned in the abstract

### Efficiency analysis

- Not mentioned in the abstract

## Preliminaries

### Multielectrode array

- A grid of electrodes under the tissue; each spike is seen on several neighbouring electrodes, and sorting assigns it to a cell

### Receptive field

- The region of visual space where stimuli change a cell's firing

## GPU hours

- Not mentioned

## Key takeaways

- Population questions need dense sampling, not just many cells
- A reliable response does not imply a measurable receptive field
- This recording method underlies the group's later population modelling

## What I still do not understand?

- How the spike sorter works and how much manual checking it needs
- How errors in overlapping spikes were measured
- What the cells without receptive fields respond to

## Ideas to pursue

- Read the full text for the sorting method and its validation
- Characterise the unmapped cells with models fitted to natural movies

## Similar papers

- [Multi-electrode array recording from salamander retinal ganglion cells](https://doi.org/10.15479/AT:ISTA:61)
- [Searching for Collective Behavior in a Large Network of Sensory Neurons](https://doi.org/10.1371/journal.pcbi.1003408)
- [Low error discrimination using a correlated population code](https://doi.org/10.1152/jn.00564.2011)
