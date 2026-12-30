<div align="center">

# kaisetsu

**Refinement with explanations**

A Rietveld, PDF, and MEM analysis program that tells you what it is changing and how to read the result.<br>
(*kaisetsu* is Japanese for "explanation".)

[日本語](README.md) | English | [中文](README.zh.md)

[![Release](https://img.shields.io/github/v/release/kinjo-tohoku/kaisetsu?label=release)](https://github.com/kinjo-tohoku/kaisetsu/releases/latest)
[![CI](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml/badge.svg)](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**[Download for Windows](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)**<br>
Free, no admin rights required, MIT licensed

![Automatic refinement of the bundled fluorapatite sample using Data → First refinement (wizard)](docs/images/demo_en.gif)

Bundled fluorapatite sample, Ca5(PO4)3F (lab Cu Kα). The calculated curve pulls into alignment from Rwp 71.7% down to 8.4% in 10 to 20 seconds (clip sped up).<br>
Observed points, calculated curve, and difference trace above; refinement log and χ² history below.

</div>

## Reading the log from the clip

When you are new to Rietveld refinement, hand-editing input files or waiting for the diffractometer PC is frustrating enough — yet the hardest moment usually comes after the fit finishes, when numbers appear on screen and there is nobody at the next desk to tell you whether they make sense.

Here is the actual log kaisetsu produced for the run above (per-iteration lines and some stages are left out):

```text
[Scale and background] done: variables 13  Rwp = 23.172%  χ² = 17.100
[Lattice parameters and peak positions] done: variables 16  Rwp = 10.775%  χ² = 3.700
[Peak widths U, V, X, Y] done: variables 21  Rwp = 9.251%  χ² = 2.729
  Recipe 'Standard', stage 'Try without Kα2': No improvement without Kα2 (Rwp 9.25% → 29.15%). Continuing with Kα2
[Atomic coordinates] done: variables 33  Rwp = 8.740%  χ² = 2.441
[Displacement parameters] done: variables 40  Rwp = 8.435%  χ² = 2.277
  Recipe 'Standard', stage 'Check the structure parameters': The refined atomic coordinates and displacement parameters are determined by these data
  Recipe 'Standard', stage 'Try asymmetry': Refining the asymmetry SH/L does not improve the fit (Rwp 8.44% → 8.43%; residual decrease +0.22%, required 2.91%). Continuing with the value in the instrument settings
  How far the data determine the result: These data determine the lattice parameter values and the structure parameters that were refined
    Phase Fluorapatite
      Lattice parameters: determined (standard uncertainties within 0.00048% of the lengths)
      Atomic coordinates: determined (Ca1, Ca2, P, O1, O2, O3)
      Displacement parameters: determined (Ca1, Ca2, P, O1, O2, O3, F)
Done: Rwp = 8.435%  χ² = 2.277
Le Bail (no structure) Rwp = 7.39%. The difference from the Rietveld 8.44% is small; the remaining residual reflects the limits of the peak shape and background
Note: h0: the reflection at 33.06° is stronger in the observation than in the calculation (residual 6% of the strongest peak). Suspect the occupancies, preferred orientation, or overlap with a second phase
```

You can follow which stage moved Rwp the most. Trials along the way (dropping Kα2, refining the asymmetry) are adopted only when the fit improves, and the log gives the reason when they are not. At the end, three things are reported:

- **How far the data determine the result**: for each phase, whether the lattice parameters, atomic coordinates and displacement parameters were determined by the data, or could not be determined and were put back to their starting values and fixed. With data of poor counting statistics the report reads, for example, "These data determine the phase fractions and lattice parameters only".
- **Automatic Le Bail comparison**: compares your Rietveld result against a structure-free fit (7.39%) so you can tell whether the remaining residual comes from the crystal structure or from the peak shape and background.
- **Peak-by-peak hints**: flags reflections that still disagree with the calculation and suggests what to look at next.

## Try it on your own PC

Install kaisetsu on Windows and start right away — even if you do not have your own diffraction pattern yet. Practice datasets, including the fluorapatite sample in the clip, are bundled with the app.

1. Run the [Windows installer](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe) and launch kaisetsu (no administrator rights needed).
2. Open **Data → First refinement (wizard)** and pick three things: your measured pattern, a CIF, and the instrument.
3. Let it run. kaisetsu steps automatically through scale and background → lattice parameters → peak widths → atomic coordinates → displacement parameters.

See [Getting started](docs/user-guide/en/getting-started.md) for a full walkthrough (also available inside the app by pressing `F1`). For Windows security warnings or installing on macOS and Linux, see [Installation](docs/user-guide/en/install.md). To switch the interface to English on first launch, choose **View → "言語 / Language / 语言" → English** and restart.

## What kaisetsu can do

Once you are past your first refinement, kaisetsu stays useful for day-to-day lab analysis:

- **Direct instrument-file import**: reads Rigaku (`.ras` / `.rasx` / `.asc`), Bruker (`.raw`), PANalytical (`.xrdml`), GSAS, RIETAN, FullProf, plain-text formats (`.xy` / `.csv`, etc.), and CIF files with powder data (pdCIF) as they are.
- **Rietveld refinement**: laboratory X-ray, synchrotron, constant-wavelength neutron and TOF neutron data. Multi-phase mixtures with weight fractions, preferred orientation, surface roughness, anisotropic peak broadening, and soft restraints on distances and angles.
- **Structure-free fits**: Le Bail and Pawley refinements when you only want lattice parameters and peak shapes, or when the structure is not yet known.
- **Checking the result**: lists unexplained peaks and broad bumps together with their d-spacings, and re-solves from different starting values and correction models to see whether the same answer comes back.
- **Thorough automatic search**: tries preferred orientation, surface roughness, absorption, more background terms and similar corrections one at a time, and keeps only those that improve the fit significantly.
- **Magnetic and modulated structures**: for neutron data, reads magnetic structures from magCIF and refines the moments. Modulated structures with one modulation vector (positional modulation, spin-density waves, helices) are handled as well.
- **PDF and MEM**: PDF (pair distribution function) refinement, and MEM electron and nuclear densities (viewable in VESTA).
- **Data series**: sequential refinement of temperature scans and similar series, and lattice parameters for many files in one go.
- **Scripting and languages**: run the same engine from the command line or Python; interface available in Japanese, English, and Simplified Chinese.

The ideas behind the program, what the standard recipe does, and what has been checked are described in [Introduction to kaisetsu](docs/introduction.md) (in Japanese).

## Validation

To check that the numbers hold up, kaisetsu is benchmarked against GSAS-II (5.7.4) on the same public datasets using the same refinement sequence. For PbSO4:

| Data | kaisetsu (Rwp) | GSAS-II (Rwp) |
|---|---|---|
| X-ray | 9.86% | 10.03% |
| Neutron | 4.34% | 4.35% |

Lattice parameters and atomic coordinates agree within three standard uncertainties in both datasets. In addition, PDF refinements are compared with `diffpy.pdffit2` and the PDFgui solutions, MEM densities with the results of the Dysnomia examples, and magnetic structures with FullProf. For 208 public patterns of mixtures of known composition, the median difference between the refined and the weighed phase fractions is 0.5 wt% for one sample and 1.0 wt% for the other. The comparisons are listed in [Introduction to kaisetsu](docs/introduction.md) and the validation notes live in [docs/validation](docs/validation) (both in Japanese). Over 1500 automated tests run on every change.

## What it cannot do yet

- **No phase identification**: kaisetsu does not search a database to tell you what is in your sample. Bring your own CIF — the free [COD](https://www.crystallography.net/cod/) is a good place to start.
- **No internal-standard option**: there is no way yet to hold the lattice parameters of a standard mixed into the sample fixed and to determine the peak-position correction from it.
- **No automatic restraints**: kaisetsu tells you when a bond length has changed a lot, but restraints are specified by you.
- **Structures it cannot handle**: composite crystals and modulated structures with two or more modulation vectors.
- **No non-Windows installers**: macOS and Linux users install via Python (see [Installation](docs/user-guide/en/install.md)).
- **No Bruker `.brml` support**: export to `.raw` or `.xy` first.
- **Still version 0.1**: if a result looks off, please report it in [Issues](https://github.com/kinjo-tohoku/kaisetsu/issues).

## Command line, Python, and docs

- Command line in English: section 7h of [Getting started](docs/user-guide/en/getting-started.md)
- Command-line usage, Python scripting, and running from source: [Developer guide](docs/developer.md) (in Japanese)
- Plans and design notes: [ROADMAP](docs/ROADMAP.md) (in Japanese)

## License

Free and open source under the MIT license ([LICENSE](LICENSE)), including commercial use. Licenses of bundled libraries are listed in `THIRD_PARTY_LICENSES.txt` in the distribution, and sources for the sample datasets are in [data/public/README.md](data/public/README.md).
