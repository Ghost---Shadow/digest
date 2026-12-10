# [Recording a large population of retinal cells with a 252 electrode array and automated spike sorting](https://www.frontiersin.org/10.3389/conf.fnins.2010.03.00156/event_abstract)

## Meta

* Journal   - Frontiers in Neuroscience conference abstract, COSYNE 2010 poster (doi: 10.3389/conf.fnins.2010.03.00156)
* Year      - 2010
* Author    - Princeton University, Washington University in St. Louis (Olivier Marre, Dario Amodei, Frederick Soo, Timothy E. Holy, Michael Berry)
* Code      - Not mentioned
* Slides    - 
* One liner - An iterative template-matching algorithm sorts spikes from a 252-electrode retina recording automatically.
* Model     - Spatiotemporal spike templates fitted with a cost function
* Datasets  - Salamander retina ganglion cell layer; surrogate data with an added artificial template
* Baselines - Not mentioned

## What problem does it solve?

- Note based on the abstract only
- Seeing collective retinal behavior is thought to need more than 100 neurons recorded at once, covering a large part of visual space
- A 252-electrode array records them, but sorting that many channels by hand is impractical

## How does it solve it?

1. Find candidate spike times in the raw data
2. Cluster spikes using the minima and maxima on neighbouring electrodes
3. Extract each cluster's template (its shape over time and electrodes) by least squares
4. Match templates back to the raw data, letting amplitude vary
5. Subtract the other templates' contributions, re-cluster, refine templates
6. Repeat until no new template appears

### Flow diagram

```mermaid
flowchart TD
    A["Raw 252-electrode voltage"] --> B["Candidate spike times"]
    B --> C["Cluster by minima and maxima on neighbouring electrodes"]
    C --> D["Least-squares template per cluster"]
    D --> E["Fit templates to raw data with variable amplitude"]
    E --> F["Subtract other templates and re-cluster"]
    F --> G{"New templates found?"}
    G -- "yes" --> D
    G -- "no" --> H["Spike times per cell"]
```

### Algorithm

```python
def sort_spikes(raw_voltage):
    candidate_times = detect_spikes(raw_voltage)
    # Neighbouring electrodes see the same spike, so their dips and peaks help tell cells apart
    clusters = cluster_by_minima_and_maxima(raw_voltage, candidate_times)
    templates = fit_templates_least_squares(clusters)

    while True:
        spikes = []
        for template, time, amplitude in best_matches(raw_voltage, templates):
            # Cost keeps amplitude near 1 and discourages piling up spikes,
            # because heavily overlapping spikes are unlikely
            gain = fit_improvement(raw_voltage, spikes, template, time, amplitude)
            if gain > amplitude_and_sparseness_cost(amplitude):
                spikes.append((template, time, amplitude))

        # Removing the other cells' signals leaves a cleaner view of each one
        clusters = recluster_after_subtracting_others(raw_voltage, spikes, templates)
        new_templates = fit_templates_least_squares(clusters)
        if not has_new_template(new_templates, templates):
            return spikes
        templates = new_templates
```

### Equations

- Not written out in the abstract

### Model

- The recording is explained as a sum of scaled templates placed at spike times, plus what is left over

## How is this paper novel?

- Automates sorting for an array too large to sort by hand
- Alternates template finding and fitting, so overlaps resolved in one round improve the templates in the next
- The array is about as dense as the cells, so each spike appears on several electrodes

## List of experiments

- **Surrogate test:** add an artificial template to recorded data and measure what fraction of its events the algorithm recovers
- **Real data:** apply the pipeline to salamander ganglion cell layer recordings

### Why the results come out this way

```mermaid
flowchart LR
    A["Dense array: a cell appears on several electrodes"] --> B["Distinct spatiotemporal template"]
    B --> C["Template extracted successfully"]
    C --> D["Amplitude-flexible fit with sparseness cost"]
    D --> E["Most of that cell's events recovered"]
```

- **Recovery is high once the template is extracted.** The stated result is conditional on extraction succeeding (authors' result); the abstract gives no separate reason, and matching a known multi-electrode shape is the likely cause (my reading)
- **Iterating gives better templates and fits.** Subtracting other cells' contributions cleans each cluster (authors' explanation)
- **How often extraction fails** is not reported, so the overall yield cannot be judged from the abstract

### Ablation Studies

- Not mentioned

### Efficiency analysis

- Not mentioned (no running time reported)

## Preliminaries

### Spike sorting

- Assigning each recorded voltage spike to the neuron that fired it

### Template matching

- Slide each cell's known waveform over the data and keep the placements that explain the signal best

## GPU hours

- Not mentioned

## Key takeaways

- Large dense arrays only pay off if sorting is automatic
- Overlapping spikes are handled by fitting templates jointly with the raw signal, not by clustering snippets alone

## What I still do not understand?

- How many cells were recovered (not in the abstract)
- How sensitive the result is to the cost function's weights
- How a single artificial template represents small or rare cells

## Ideas to pursue

- Inject many surrogate templates with varying size and firing rate, and map when extraction fails
- Ablate the iteration and the sparseness cost separately

## Similar papers

- [Mapping a Complete Neural Population in the Retina](https://www.jneurosci.org/content/32/43/14859)
- [Multi-electrode array recording from salamander retinal ganglion cells](https://research-explorer.ista.ac.at/record/5562)
- [Physical Principles for Scalable Neural Recording](https://www.frontiersin.org/journals/computational-neuroscience/articles/10.3389/fncom.2013.00137/full)
- [Network-Scale Electrophysiology (PhD thesis)](https://dataspace.princeton.edu/handle/88435/dsp013f462544k)
