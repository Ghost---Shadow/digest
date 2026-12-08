# [A cross-platform toolkit for mass spectrometry and proteomics](https://doi.org/10.1038/nbt.2377)

## Meta

* Journal   - Nature Biotechnology 30(10):918-920 ([PMC author manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC3471674/))
* Year      - 2012
* Author    - Vanderbilt, University of Washington, USC and others (Matthew C. Chambers, Brendan Maclean, Robert Burke, Dario Amodei, ..., Michael MacCoss, David L. Tabb, Parag Mallick)
* Code      - ProteoWizard Toolkit 3.0, open source under Apache 2.0
* Slides    - 
* One liner - Open-source C++ libraries and tools that give one data access interface to both open and vendor mass spectrometry formats.
* Model     - Not applicable (software toolkit)
* Datasets  - Not mentioned
* Baselines - Not mentioned (no benchmarks); contrasted with earlier open-format and vendor-specific converters

## What problem does it solve?

- Proteomics data comes in many file formats, including proprietary vendor formats
- Common algorithms (digestion, mass calculation, isotope deconvolution) are reimplemented again and again, with errors
- Analysis methods are hard to compare and validate
- Early converters needed instrument control libraries, so people without the instrument could not convert files
- Processing during export (e.g. centroiding) can distort comparisons between platforms

## How does it solve it?

### Layered library design

1. **Data layer:** one interface over all sources; maps HUPO-PSI standard elements (mzML, mzIdentML, TraML) to C++ structures
2. **Utility layer:** shared low-level code (binary-to-text encoding, XML parsing, maths)
3. **Analysis layer:** proteomics modules (peptide mass, in silico digestion from FASTA, chemical formulas, isotope envelopes)
4. Each library depends only on lower levels, so interfaces stay stable
5. **Plug-in reader adapters** translate each open or vendor format into the common structures

### Vendor access

- AB SCIEX, Agilent, Bruker, Thermo Fisher Scientific and Waters allowed the ProteoWizard Software Foundation to distribute their reader libraries
- Developers therefore do not need access to an instrument to work with its data

### Algorithm (conceptual use of the data layer)

```python
reader = pick_adapter(path)          # vendor or open format
ms_data = reader.read(path)          # common, mzML-like structure
for spectrum in ms_data.spectra:
    analyze(spectrum)                # same code for every vendor
write(ms_data, format="mzML")
```

### Model

- No ML model
- Modern C++; builds with GCC (Linux), MSVC (Windows) and Xcode (OS X)
- Common Language Infrastructure bindings (C#, IronPython, Visual Basic); R access through `mzR`

## How is this paper novel?

- Described by the authors as the first non-commercial, unified data access interface for proteomics
- Ships vendor reader libraries separately from instrument control software
- Permissive licence, usable in academic and commercial work
- Continuous integration and automated testing, which the authors note is uncommon in academic software

## List of experiments

- No quantitative experiments, benchmarks, download counts or code-size figures in the article
- The evidence is the tools and projects built on the libraries:

| Group | Tools |
|---|---|
| Conversion | `msConvert`, `msConvertGUI`, `idConvert` |
| Visualization | `msPicture`, `seeMS` |
| Data access | `msAccess`, `msCat`, `idCat`, `msPicture` |
| Analysis | `peekaboo`, `msPrefix` |
| Utilities | `chainsaw` |

- **Skyline:** targeted proteomics, described as becoming the standard tool
- **Topograph:** protein turnover from metabolic labeling time courses
- The data layer has also been used in metabolomics

### Ablation Studies

- None.

### Efficiency analysis

- Not mentioned.

## Preliminaries

### Mass spectrometry proteomics

- Proteins are digested into peptides and the instrument records spectra of mass-to-charge ratio against intensity
- "In silico digestion" predicts those peptides from a protein sequence database (FASTA)

### Open formats

- `mzML` holds raw spectra, `mzIdentML` identifications and `TraML` transition lists; these come from HUPO-PSI

## GPU hours

- Not applicable.

## Key takeaways

- A stable data access layer lets researchers write analysis code once for every instrument vendor
- Getting vendors to allow redistribution of their libraries was as important as the engineering
- Inclusion as a ProteoWizard Project requires open development, non-restrictive licensing, tests and CI
- A very early (pre-ML) Dario Amodei co-authorship; he is fourth author, listed at Stanford's Canary Center

## What I still do not understand?

- What did each author, including Dario, contribute? Only the first three are marked as equal contributors
- How large is the speed or fidelity difference between reading vendor files directly and converting first?

## Ideas to pursue

- Use `msConvert` to turn public raw files into mzML and build an ML-ready spectrum dataset
- Reuse the layered adapter design for other fields with many vendor formats
- The authors' planned standard interfaces for peak picking, isotope deconvolution and precursor estimation could serve as slots for learned models

## Similar papers

- Nothing else in this set is about mass spectrometry
- [Skyline: an open source document editor for creating and analyzing targeted proteomics experiments](https://doi.org/10.1093/bioinformatics/btq054)
- [mzML - a community standard for mass spectrometry data](https://doi.org/10.1074/mcp.R110.000133)
