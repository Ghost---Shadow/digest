# [Identification of a Set of Conserved Eukaryotic Internal Retention Time Standards for Data-independent Acquisition Mass Spectrometry](https://doi.org/10.1074/mcp.O114.042267)

## Meta

* Journal   - Molecular & Cellular Proteomics 14(10):2800-2813
* Year      - 2015
* Author    - Johns Hopkins University, ETH Zurich, University of Zurich, Stanford University, Cedars-Sinai (Sarah J. Parker, Hannes Rost, George Rosenberger, ..., Dario Amodei, ..., Jennifer E. Van Eyk, Ruedi Aebersold)
* Code      - https://github.com/msproteomicstools, implemented in OpenSWATH and Skyline (data: PeptideAtlas PASS00724)
* Slides    - 
* One liner - Use peptides that nearly every eukaryotic sample already contains as clocks for retention time, instead of spiking synthetic ones into every run.
* Model     - Linear fit from measured retention time to the iRT scale, with a peak-quality filter and outlier removal
* Datasets  - Human (HEK293), yeast and mouse smooth muscle cell lysates; two fractionated human sets from PRIDE; SWATH-MS gold standard with 340 isotope-labeled peptides
* Baselines - Synthetic spiked-in iRT peptides (called SiRT here)

## What problem does it solve?

- Targeted DIA analysis needs to know when each peptide should leave the chromatography column
- The standard fix, synthetic iRT reference peptides, costs money in every injection
- Runs without them, including archived data, cannot be aligned or used to build libraries

## How does it solve it?

### Experimental flow

1. Take peptides seen in both a yeast and a human library and cross them with the 500 most common tryptic sequences in Swiss-Prot
2. Add common trypsin self-digestion peptides, giving 113 "common iRT" (CiRT) peptides with averaged iRT values
3. Use the full list to align shotgun libraries; hand-pick 14 strong, well-spread ones for SWATH files
4. Automate the picking: filter weak peaks, remove outliers, require coverage across the gradient
5. Compare against synthetic standards on alignment, identification and quantification

### Flow diagram

```mermaid
flowchart TD
    A["Yeast and human libraries aligned with synthetic iRT"] --> C["Shared peptides"]
    B["Most common tryptic peptides in Swiss-Prot"] --> C
    C --> D["113 CiRT peptides with iRT values"]
    D --> E["Align shotgun libraries"]
    D --> F["Find anchors in a SWATH run"]
    F --> G["Drop weak peaks and outliers"]
    G --> H["Linear map between iRT and run time"]
    E --> I["Assay library"]
    H --> J["Search near the predicted time and score"]
    I --> J
```

- In the paper: Figure 1 shows how the peptide list is derived and used ([MCP](https://doi.org/10.1074/mcp.O114.042267))

### Algorithm

```python
def calibrate_run(swath_run, candidate_anchor_peptides, library_irt):
    peaks = find_peak_groups(swath_run, candidate_anchor_peptides)

    # An endogenous peptide may be weak or absent, and then a wrong peak gets picked.
    # Score peak shape quality without using retention time, which is not known yet.
    peaks = [p for p in peaks if quality_score(p) > minimum_quality]

    # Remaining false peaks fall off the straight line, so remove them one at a time
    # (jackknife; largest-residual and RANSAC were also implemented).
    # The stopping threshold here is illustrative: the paper does not state one.
    while fit_r_squared(peaks, library_irt) < target_r_squared:
        peaks = remove_worst_point(peaks, library_irt)

    # A line fitted to only part of the gradient extrapolates badly.
    require(bins_covered(peaks, total_bins=10) >= 8)
    return fit_line(measured_times(peaks), [library_irt[p.peptide] for p in peaks])
```

### Equations

- `irt = slope * measured_retention_time + intercept` (the map used both ways)
- `quantification_error = 1 - (log2_intensity_step[x] - log2_intensity_step[x + 1])`, zero when a twofold dilution reads as exactly twofold

### Model

- CiRT examples come from actin, heat shock proteins, HSP82, a ribosomal protein, GSP1, 14-3-3, an ADP/ATP translocase and trypsin

## How is this paper novel?

- Retention time standards that are already inside the sample, across human, mouse and yeast
- Lets old data acquired without standards be aligned and merged into larger libraries
- An automatic anchor selector, so users can supply their own candidate lists for other sample types

## List of experiments

- **Library alignment:** five data sets (single lysates and fractionated sets); prediction error against synthetic standards and fit quality per fraction
- **SWATH prediction:** predicted minus observed time for confidently identified peptides in human, yeast and mouse runs
- **Identification agreement:** same raw files aligned both ways; which peptides are found and whether intensities match
- **Expanded library:** merge archived human data with the group's own and count peptides and proteins quantified
- **Quantitative accuracy:** twofold dilution series of 340 heavy peptides in human and yeast lysate, both alignment methods
- **Robustness:** add false candidates (reversed-sequence assays or shuffled iRT values) up to a tenfold excess; fit error, accuracy and recall with and without the filter
- **Manual vs automatic:** all 113 candidates with automatic selection against the 14 hand-picked

### Why the results come out this way

```mermaid
flowchart LR
    A["Conserved, abundant proteins"] --> B["Anchors present in most samples"]
    B --> C["Alignment comparable to synthetic standards"]
    D["Retention time is one score among several"] --> E["Small time errors rarely change identifications"]
    E --> C
    F["Weak or absent anchor"] --> G["Wrong peak chosen"]
    G --> H["Bad linear fit"]
    I["Quality filter plus outlier removal"] --> J["False anchors discarded"]
    J --> K["Fit stays stable among many false candidates"]
```

- **Common peptides align about as well as synthetic ones.** Why: they are conserved, readily observed and spread along the gradient, the same properties the synthetic set was designed for `(authors' explanation)`
- **Time prediction differs by method, with neither consistently better.** The differences between human, yeast and mouse samples are not explained
- **Quantification is unaffected by those differences.** Why: OpenSWATH combines several independent peak scores, and most mismatches are at low intensity where identification is less certain `(authors' explanation)`
- **SWATH files need a curated list, libraries do not.** Why: extracting from a mixed spectrum needs an unambiguous high-signal peak, otherwise the anchor is misassigned `(authors' explanation)`
- **The automatic filter withstands heavy noise.** Why: false peaks mostly have poor quality scores and are removed before fitting `(ablation)`, with vs without filter
- **Merged library finds more.** Why: it holds many more assays to search for `(my reading)`; its slightly looser time prediction may reflect mixed labs and fractionation methods `(my reading)`

- In the paper: Figure 6 shows fit error with and without filtering as false candidates are added ([MCP](https://doi.org/10.1074/mcp.O114.042267))

### Ablation Studies

- **Peak-quality filter on vs off** under increasing numbers of false candidates
- **Outlier removal variants:** iterative jackknife, largest residual, RANSAC

### Efficiency analysis

- No run time analysis. The motivation is the saved cost of synthetic standards

## Preliminaries

### iRT (indexed retention time)

- A unitless scale defined by 11 synthetic peptides; any run that measures a few known anchors can be mapped onto it

### Decoys

- Deliberately false assays, used to see whether a method can tell real signals from chance ones

## GPU hours

- Not mentioned

## Key takeaways

- The sample can be its own calibration standard if you pick the right proteins
- Anchor quality matters more than anchor count in complex spectra
- Not universal: non-tryptic digests, modification enrichments or pull-downs may lack these peptides
- The authors still suggest spiking synthetic standards into a few runs to confirm the endogenous iRT values for an experiment

## What I still do not understand?

- The text and the Figure 5 legend seem to assign the dilution slopes to different lysates
- The paper reports statistically significant differences in time error, yet calls the methods comparable. How large a difference would matter?
- Do modified forms of actin or HSP peptides shift under stress conditions and bias the fit?

## Ideas to pursue

- Replace the fixed anchor list with anchors chosen per organism from public data
- Fit a monotone non-linear map for long or non-standard gradients and compare with the line
- Use the same quality-then-outlier recipe to calibrate ion mobility or mass error

## Similar papers

- [Building high-quality assay libraries for SWATH MS](https://doi.org/10.1038/nprot.2015.015) (cites this work for endogenous standards)
- [Using iRT, a normalized retention time](https://doi.org/10.1002/pmic.201100463)
- [OpenSWATH](https://doi.org/10.1038/nbt.2841)
- [Overlapping windows in data-independent acquisition](https://doi.org/10.1007/s13361-018-2122-8)
