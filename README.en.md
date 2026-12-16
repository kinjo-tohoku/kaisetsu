<div align="center">

# kaisetsu

**Powder diffraction refinement, explained as it runs.**

A Rietveld, PDF, and MEM analysis program that tells you what it is changing and how to read the result.<br>
(*kaisetsu* is Japanese for "explanation".)

[日本語](README.md) | English | [中文](README.zh.md)

[![Release](https://img.shields.io/github/v/release/kinjo-tohoku/kaisetsu?label=release)](https://github.com/kinjo-tohoku/kaisetsu/releases/latest)
[![CI](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml/badge.svg)](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**[Download for Windows](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)** — Free, no admin rights required, MIT licensed

![Automatic refinement of the bundled fluorapatite sample using Data → First refinement (wizard)](docs/images/demo_en.gif)

Bundled fluorapatite sample, Ca5(PO4)3F (lab Cu Kα). The calculated curve pulls into alignment from Rwp 71.7% down to 8.4% in a little over a minute (clip sped up).<br>
Observed points, calculated curve, and difference trace above; refinement log and χ² history below.

</div>

## Reading the log from the clip

When you are new to Rietveld refinement, hand-editing input files or waiting for the diffractometer PC is frustrating enough — yet the hardest moment usually comes after the fit finishes, when numbers appear on screen and there is nobody at the next desk to tell you whether they make sense.

Here is the actual log kaisetsu produced for the run above:

```text
[Scale and background] done: variables 13  Rwp = 23.172%  χ² = 17.100
[Lattice parameters and peak positions] done: variables 16  Rwp = 10.775%  χ² = 3.700
[Peak widths U, V, X, Y] done: variables 21  Rwp = 9.251%  χ² = 2.729
[Atomic coordinates] done: variables 33  Rwp = 8.740%  χ² = 2.441
[Displacement parameters] done: variables 40  Rwp = 8.435%  χ² = 2.277
Done: Rwp = 8.435%  χ² = 2.277
Le Bail (no structure) Rwp = 7.39%. The difference from the Rietveld 8.44% is small; the remaining residual reflects the limits of the peak shape and background
Note: h0: the reflection at 33.06° is stronger in the observation than in the calculation (residual 6% of the strongest peak). Suspect the occupancies, preferred orientation, or overlap with a second phase
```

You can follow which stage moved Rwp the most, and once the refinement settles, two checks run on their own:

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

- **Direct instrument-file import**: reads Rigaku (`.ras` / `.rasx` / `.asc`), Bruker (`.raw`), PANalytical (`.xrdml`), GSAS, RIETAN, FullProf, and plain-text formats (`.xy` / `.csv`, etc.) as they are.
- **Rietveld refinement**: multi-phase mixtures with weight fractions, preferred orientation, surface roughness, and anisotropic peak broadening.
- **Structure-free fits**: Le Bail and Pawley refinements when you only want lattice parameters and peak shapes, or when the structure is not yet known.
- **Residual inspection**: lists unexplained peaks and broad bumps together with their d-spacings.
- **Beyond Rietveld**: PDF (pair distribution function), MEM electron densities (viewable in VESTA), TOF neutron data, and data series such as temperature scans.
- **Scripting and languages**: run the same engine from the command line or Python; interface available in Japanese, English, and Simplified Chinese.

## Validation

To check that the numbers hold up, kaisetsu is benchmarked against GSAS-II (5.7.4) on the same public datasets using the same refinement sequence. For PbSO4:

| Data | kaisetsu (Rwp) | GSAS-II (Rwp) |
|---|---|---|
| X-ray | 9.86% | 10.03% |
| Neutron | 4.34% | 4.35% |

Lattice parameters and atomic coordinates agree within three standard uncertainties in both datasets. PDF refinements are validated against `diffpy.pdffit2`. Full validation notes live in [docs/validation](docs/validation) (in Japanese), and over 900 automated tests run on every change.

## What it cannot do yet

- **No phase identification**: kaisetsu does not search a database to tell you what is in your sample. Bring your own CIF — the free [COD](https://www.crystallography.net/cod/) is a good place to start.
- **No non-Windows installers**: macOS and Linux users install via Python (see [Installation](docs/user-guide/en/install.md)).
- **No Bruker `.brml` support**: export to `.raw` or `.xy` first.
- **No magnetic structures**: not supported yet.
- **Still version 0.1**: if a result looks off, please report it in [Issues](https://github.com/kinjo-tohoku/kaisetsu/issues).

## Command line, Python, and docs

- Command line in English: section 7h of [Getting started](docs/user-guide/en/getting-started.md)
- Command-line usage, Python scripting, and running from source: [Developer guide](docs/developer.md) (in Japanese)
- Plans and design notes: [ROADMAP](docs/ROADMAP.md) (in Japanese)

## License

Free and open source under the MIT license ([LICENSE](LICENSE)), including commercial use. Licenses of bundled libraries are listed in `THIRD_PARTY_LICENSES.txt` in the distribution, and sources for the sample datasets are in [data/public/README.md](data/public/README.md).
