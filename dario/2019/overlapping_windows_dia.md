# [Improving Precursor Selectivity in Data-Independent Acquisition Using Overlapping Windows](https://doi.org/10.1007/s13361-018-2122-8)

## Meta

* Journal   - Journal of The American Society for Mass Spectrometry 30:669-684
* Year      - 2019
* Author    - Stanford University, University of Washington, Northeastern University (Dario Amodei, Jarrett Egertson (equal contribution), Brendan X. MacLean, ..., Parag Mallick, Michael J. MacCoss)
* Code      - Demultiplexing in Skyline and ProteoWizard `msconvert` (data: Panorama Public, PXD011910)
* Slides    - 
* One liner - Shift every other scan cycle by half a window, then solve a small linear system to learn which half each fragment came from.
* Model     - Non-negative least squares demultiplexing (Lawson-Hanson); Q-Exactive mass spectrometer
* Datasets  - Six-protein bovine digest diluted into yeast background; yeast grown with and without rapamycin, plus a `tor1` deletion strain
* Baselines - 20 m/z non-overlapping windows, 10 m/z non-overlapping windows (half the mass range), data-dependent acquisition (DDA)

## What problem does it solve?

- Data-independent acquisition (DIA) fragments everything inside wide mass windows, so each spectrum mixes many peptides
- Interfering fragments hurt both detection and quantification
- Narrower windows fix this but cost mass range, speed or sensitivity; the authors' earlier multiplexing method (MSX) needs particular hardware and extra fill time

## How does it solve it?

### Experimental flow

1. Run one cycle of 20 windows of 20 m/z, then the next cycle shifted by 10 m/z, and alternate
2. A fragment from the left half of a window shows up in one neighbouring shifted window, from the right half in the other
3. Solve for the intensity belonging to each 10 m/z region
4. Benchmark against 20 m/z (negative control) and 10 m/z (target to match) on a dilution series
5. Apply to the yeast proteasome under rapamycin

### Flow diagram

```mermaid
flowchart TD
    A["Cycle 1: 20 windows, 20 m/z wide"] --> C["Alternate cycles"]
    B["Cycle 2: same windows shifted by 10 m/z"] --> C
    C --> D["Fragment appears in a pattern across scans"]
    D --> E["Linear system: scans by 10 m/z regions"]
    E --> F["Non-negative least squares"]
    F --> G["Intensity per 10 m/z region"]
    G --> H["Cleaner chromatograms"]
    H --> I["Peptide detection and quantification"]
```

![Overlapping window schemes](figures/overlapping_windows_dia_fig1.png)

An interfering precursor (dashed) looks like a normal peak with fixed wide windows, but turns spiky when alternate cycles are shifted, because only every other scan catches it.

Figure 1 from Amodei et al. 2019, [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), cropped, [source](https://doi.org/10.1007/s13361-018-2122-8)

### Algorithm

```python
from scipy.optimize import nnls

def demultiplex(scan_number, fragment_chromatogram, window_of_scan, region_edges):
    # Use about two cycles of neighbouring scans: enough to see every region
    # from both a shifted and an unshifted window.
    neighbour_scans = range(scan_number - 20, scan_number + 20)

    # Design matrix: 1 if that scan's isolation window covers that 10 m/z region.
    covers = [[1 if window_of_scan[s].contains(region) else 0 for region in region_edges]
              for s in neighbour_scans]

    # The peptide is still eluting while scans are taken, so interpolate each
    # reading to the time of the scan being solved.
    readings = [interpolate_to(fragment_chromatogram, s, scan_number) for s in neighbour_scans]

    covers, readings = add_regularization_row(covers, readings)  # keeps the system solvable

    # Ion intensities cannot be negative.
    intensity_per_region, _ = nnls(covers, readings)
    return intensity_per_region
```

The paper solves all fragments together as a matrix equation and uses extra shortcuts (described in its supplement, not read) to work on small blocks. The code above is a one-fragment sketch.

### Equations

- `design_matrix * region_intensities = observed_scan_intensities`, with `region_intensities >= 0`
- `bias = |log2(calibration_factor * measured_intensity / true_amount)|`

### Model

- A "demultiplexing region" is the smallest m/z slice the overlap pattern can tell apart: here 10 m/z, 41 of them from 490 to 900

## How is this paper novel?

- Gets the selectivity of narrower windows by moving the windows, not by narrowing them
- No change in cycle time, resolution or (almost) mass range, since only window positions differ
- Should work on any quadrupole ion trap or time-of-flight instrument capable of DIA
- Computation is released inside widely used open tools

## List of experiments

- **Selectivity:** one peptide with a co-isolated oxidized form; total extracted ion signal over the whole run for spiked peptides, as a proxy for interference
- **Detection:** how many spiked bovine peptides are detected at each dilution (mProphet at 1% FDR)
- **Quantification:** lower limit of quantification from the dilution series (MSstats), using top 3/5/7 fragments or the precursor (MS1) signal
- **Accuracy and reproducibility:** bias and coefficient of variation across three replicates
- **Wider range:** repeat over 500-900 m/z
- **Biology:** change in proteasome-related proteins under rapamycin, overlap DIA vs DDA

### Why the results come out this way

```mermaid
flowchart LR
    A["Alternate cycles offset by half a window"] --> B["Each half has its own on-off pattern"]
    B --> C["Wrong-half signal assigned elsewhere"]
    C --> D["Fewer interfering peaks"]
    D --> E["Better detection and lower quantification limit than 20 m/z"]
    F["All ions of the 20 m/z window still collected"] --> G["Dynamic range unchanged"]
    H["Intensity changes between scans"] --> I["Residual interference"]
    G --> J["Slightly short of true 10 m/z windows"]
    I --> J
```

![Interference removed by demultiplexing](figures/overlapping_windows_dia_fig3.png)

Same peptide: 10 m/z is clean (a), 20 m/z has an interfering green fragment (b), overlap alone makes it spiky (c), demultiplexing removes it (d).

Figure 3 (panels a-d) from Amodei et al. 2019, [CC BY 4.0](http://creativecommons.org/licenses/by/4.0/), cropped, [source](https://doi.org/10.1007/s13361-018-2122-8)

- **Selectivity better than 20 m/z, similar to 10 m/z.** Why: demultiplexing removes signal that came from the other half of the window `(authors' explanation)`, shown by the chromatograms above
- **More peptides detected and lower quantification limits than 20 m/z.** Why: spurious peaks and chemical noise are gone, so weak peptides rise above interference `(authors' explanation)`
- **Still a bit worse than 10 m/z.** Why: the instrument still physically collects the full 20 m/z of ions, and the equations assume neighbouring scans see the same intensity, which smoothing only partly corrects `(authors' explanation)`
- **Reproducibility possibly slightly worse** (reported as not statistically significant). Why: the quadrupole transmits unevenly across a window, and overlap samples one peptide at two different positions in it `(authors' explanation, a hypothesis)`
- **That loss is not from the computation.** Why: variability is similar with and without demultiplexing `(ablation)`
- **Accuracy not reduced.** The paper gives no reason
- **DIA shows more consistent proteasome changes than DDA** despite fewer peptides per protein. No mechanism given; probably more selective, systematic fragment measurements `(my reading)`

### Ablation Studies

- **Overlap without demultiplexing:** separates the effect of shifting windows from the effect of solving the system
- **Number of fragments summed, and MS1 vs MS2 quantification:** does the ranking of window schemes depend on it?

### Efficiency analysis

- Demultiplexing run time for a set number of fragments and spectra, and loss of mass range from the shift

## Preliminaries

### Precursor selectivity

- How much of a fragment spectrum comes from the intended peptide rather than others that passed through the same window

### Non-negative least squares

- Find the closest fit to the readings while forcing every unknown to be zero or more

## GPU hours

- Not mentioned

## Key takeaways

- A cheap change in acquisition plus a standard solver buys selectivity "for free"
- The gain depends on sample complexity: simple samples have little interference to remove
- It cannot restore dynamic range lost to collecting a wide window
- Residual errors matter most when the interference is far stronger than the target, or peaks are narrow and cycles long

## What I still do not understand?

- How is the regularization row defined and weighted? It is only mentioned in the main text
- The text calls UBA1 "ubiquitin" and UBI4 the E1 ligase, then mentions "UBI1". The names look mixed up
- Does the proteasome core increase survive a dedicated follow-up? The authors say more studies are needed

## Ideas to pursue

- Overlaps of one third, or windows that step continuously, which the authors say the same linear method can handle
- Fit the elution profile jointly with the region intensities to remove the equal-intensity assumption
- Benchmark on newer quadrupoles with flatter transmission to test the reproducibility hypothesis

## Similar papers

- [Multiplexed MS/MS for improved data-independent acquisition](https://doi.org/10.1038/nmeth.2528)
- [Building high-quality assay libraries for SWATH MS](https://doi.org/10.1038/nprot.2015.015)
- [A cross-platform toolkit for mass spectrometry and proteomics](https://doi.org/10.1038/nbt.2377)
- [Conserved eukaryotic internal retention time standards](https://doi.org/10.1074/mcp.O114.042267)
