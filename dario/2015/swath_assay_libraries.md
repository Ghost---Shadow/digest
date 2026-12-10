# [Building high-quality assay libraries for targeted analysis of SWATH MS data](https://doi.org/10.1038/nprot.2015.015)

## Meta

* Journal   - Nature Protocols 10(3):426-441
* Year      - 2015
* Author    - ETH Zurich, University of Mainz, HKUST, Stanford University, University of Washington (Olga T. Schubert, Ludovic C. Gillet, Ben C. Collins, ..., Dario Amodei, ..., Brendan MacLean, Ruedi Aebersold)
* Code      - `msproteomicstools` Python package, with TPP, ProteoWizard and OpenMS tools
* Slides    - 
* One liner - Step-by-step recipe that turns ordinary discovery proteomics runs into a trusted "lookup library" for finding peptides in SWATH data.
* Model     - No learned model of its own: search engines (X!Tandem, Comet), statistical rescoring (PeptideProphet, iProphet), error estimation (MAYU), spectrum library builder (SpectraST)
* Datasets  - Three discovery-mode runs from a yeast osmotic shock time course on a TripleTOF 5600+ (ProteomeXchange PXD001126)
* Baselines - Three peak-picking converters: ProteinPilot, msconvert, qtofpeakpicker

## What problem does it solve?

- SWATH records fragments from every peptide in wide mass windows, so spectra are mixtures
- Peptides are found by searching for a known pattern, so the analysis is only as good as the reference library
- Building such a library has many tools and file formats, and errors at any step carry into the results

## How does it solve it?

### Experimental flow

1. Pick samples that cover the biology of interest (optionally fractionate), spike in retention time reference peptides
2. Acquire fragment spectra in data-dependent mode, ideally on the same instrument type and collision energy as the SWATH runs
3. Convert and centroid the raw files, using peak areas for intensities
4. Search with two engines, combine the scores, and cap protein false discovery rate at 1%
5. Build a spectral library, move retention times to the unitless iRT scale, merge repeats into consensus spectra
6. Keep the most informative fragments per peptide and export as table or TraML, with decoys if the software needs them
7. Load into Skyline, OpenSWATH, Spectronaut or PeakView

### Flow diagram

```mermaid
flowchart TD
    A["Representative samples plus reference peptides"] --> B["Discovery runs (data-dependent)"]
    B --> C["Centroided spectra"]
    C --> D["Two database searches"]
    D --> E["Combined scores, protein FDR control"]
    E --> F["Spectral library with iRT times"]
    F --> G["Optional: split spectra far apart in time"]
    G --> H["Consensus spectrum per precursor"]
    F --> H
    H --> I["Assay library: precursor, fragments, intensities, iRT"]
    I --> J["Targeted extraction from SWATH runs"]
```

- In the paper: Figure 1 shows the full tool pipeline, Figure 2 the splitting of identifications with distant elution times ([Nature Protocols](https://doi.org/10.1038/nprot.2015.015))

### Algorithm

```python
def build_assay_library(discovery_raw_files, protein_database, swath_windows):
    # Peak areas gave intensities closest to what SWATH later measures.
    spectra = [centroid_by_peak_area(raw_file) for raw_file in discovery_raw_files]

    # Two different search engines catch matches that one alone would miss.
    # Reversed "decoy" proteins show how often wrong matches score well.
    matches = combine_scores(xtandem_search(spectra, protein_database),
                             comet_search(spectra, protein_database))
    cutoff = score_cutoff_for_protein_fdr(matches, max_fdr=0.01)
    confident_matches = [m for m in matches if m.score >= cutoff]

    # Run times differ between runs and columns; map them to one iRT scale
    # using reference peptides spiked into every sample.
    library = convert_retention_times_to_irt(confident_matches)

    # The same sequence at very different times may be different molecules,
    # so do not average them together.
    groups = split_by_irt_gap(group_by_precursor(library), max_gap_irt=2)
    consensus = [average_spectra(group) for group in groups]

    assays = []
    for entry in consensus:
        fragments = [f for f in entry.fragments
                     if 350 <= f.mz <= 2000                        # small fragments are unspecific
                     and not in_precursor_window(f, swath_windows)  # unbroken precursors interfere
                     and mass_error(f) <= 0.05]
        # Same count for every peptide so that later scores are comparable.
        assays.append((entry.precursor, entry.irt, most_intense(fragments, count=6)))
    return add_decoy_assays(assays)  # needed by OpenSWATH to estimate its own error rate
```

### Equations

- `collision_energy = 0.0625 * precursor_mz - 3.5` (setting for a doubly charged peptide, ramped +-15 V)
- `irt = slope * measured_retention_time + intercept`, fitted on the reference peptides; the fit should have `R^2 > 0.95`

### Model

- An "assay" is a set of coordinates: precursor mass and charge, top fragment masses, their relative intensities and the iRT value

## How is this paper novel?

- One openly accessible, end-to-end pipeline with commands, checkpoints and troubleshooting, scaling from one run to organism-wide libraries
- Splits identifications with distant elution times instead of merging them
- Spells out where library errors can enter, and which of them can propagate into SWATH results
- Dario Amodei's part: automated library import into Skyline (with P. Mallick and B. MacLean)

## List of experiments

- **Converters:** across replicate runs, how reproducible are fragment intensities, how well do they match SWATH intensities, and how many peptides and proteins are identified
- **Error rate vs data size:** probability cutoff needed for a given false discovery rate in the small yeast set vs a published human set built from 331 runs
- **Consensus vs best single spectrum:** which represents the fragmentation pattern more accurately
- **Case study:** build the library from three yeast runs and report its size at transition, precursor, peptide and protein level

### Why the results come out this way

```mermaid
flowchart LR
    A["Library spectra match the SWATH instrument and processing"] --> B["Relative intensities agree"]
    B --> C["Intensity score identifies peptides reliably"]
    D["Chimeric library spectrum"] --> E["Fragments do not elute together in SWATH"]
    E --> F["Error tends to be rejected"]
    G["Clean spectrum, wrong sequence"] --> H["Fragments do elute together"]
    H --> I["Error carries into SWATH results"]
    J["Many more runs and spectra"] --> K["More chances for wrong matches"]
    K --> L["Stricter cutoff needed"]
```

- **Peak-area centroiding does better than the other converters.** The main text reports that algorithms extract intensities differently but gives no mechanism there. Likely: area uses the whole peak, so it is less noisy than apex height `(my reading)`
- **Larger data sets need a stricter cutoff.** Why: wrong matches pile up as spectra accumulate while true proteins saturate. The paper states the requirement, the saturation explanation is `(my reading)`
- **Consensus spectra are preferred over the best replicate.** Why: averaging repeated observations suppresses chance noise `(my reading)`, the paper only states that consensus is more accurate
- **Some library errors are harmless, others are not.** Why: co-elution in SWATH filters mixed spectra but not a clean spectrum given the wrong name. The authors say which type dominates has not been studied `(authors' explanation)`
- **Merging distant elution times damages assays.** Why: they may be different modified forms or conformations, so averaging yields wrong intensities and times `(authors' explanation)`
- **Bigger libraries find more peptides but need tighter FDR control.** Why: a larger search space produces more false hits `(authors' explanation)`

### Ablation Studies

- No formal ablations. Closest: swap the peak-picking converter, and split vs unsplit consensus library

### Efficiency analysis

- Time needed for each stage (acquisition, conversion, search, library, assay export) as a function of sample count and library size

## Preliminaries

### Data-dependent vs data-independent (SWATH) acquisition

- Dependent: fragment the most intense precursors one at a time, clean spectra but hit-or-miss
- SWATH: fragment everything in a series of wide windows, complete but mixed spectra

### iRT

- A unitless retention time scale anchored by reference peptides, so times transfer between instruments and labs

## GPU hours

- Not applicable; runs on a Windows PC

## Key takeaways

- Match instrument and collision settings between library and measurement; intensities are part of the identification evidence
- Retention time is a coordinate, so normalize it and spike references into every sample
- Presence in a library does not mean a peptide will be detected
- Protein-level FDR must be controlled on the whole combined data set

## What I still do not understand?

- Which dominates in real data: mixed spectra or clean spectra with the wrong sequence?
- How much does the choice of a two iRT unit gap for splitting affect results on other chromatography setups?
- How close can predicted spectra get to the empirical ones the protocol prefers?

## Ideas to pursue

- Inject deliberately wrong library entries of both error types and measure which survive SWATH scoring
- Compare libraries built from learned fragment and retention time predictors against measured ones
- Replace the fixed top-six rule with per-peptide fragment selection by interference

## Similar papers

- [A cross-platform toolkit for mass spectrometry and proteomics](https://doi.org/10.1038/nbt.2377)
- [Conserved eukaryotic internal retention time standards](https://doi.org/10.1074/mcp.O114.042267)
- [Overlapping windows in data-independent acquisition](https://doi.org/10.1007/s13361-018-2122-8)
- [Targeted data extraction of DIA spectra (SWATH)](https://doi.org/10.1074/mcp.O111.016717)
- [OpenSWATH](https://doi.org/10.1038/nbt.2841)
