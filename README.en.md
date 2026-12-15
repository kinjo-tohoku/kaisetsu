<div align="center">

# kaisetsu

**Pick your data and a CIF. Then just watch.**

A Rietveld refinement program for powder diffraction that explains what it is doing as it goes.
(*kaisetsu* is Japanese for "explanation".)

[![Release](https://img.shields.io/github/v/release/kinjo-tohoku/kaisetsu?label=release)](https://github.com/kinjo-tohoku/kaisetsu/releases/latest)
[![CI](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml/badge.svg)](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

### [Download for Windows](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)

Free. No administrator rights needed.

[日本語](README.md) | English | [中文](README.zh.md)

![The bundled sample being refined automatically by the "First refinement" wizard](docs/images/demo_en.gif)

The bundled sample (fluorapatite, laboratory Cu Kα) being refined. The clip is sped up; the real run takes a little over a minute.<br>
Watching Rwp go down is oddly satisfying.

</div>

## Is this you?

- You spent a whole day working out how to write the input file
- The analysis software lives on the instrument PC, and there is a queue
- The senior student who was going to teach you has graduated
- There is nobody nearby to ask "why won't my Rwp go down?"
- It ran, but you have no idea what it just did

If any of these sounds familiar, kaisetsu is probably for you.

## Three steps to start

1. **Install.** Run the [installer](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe).
2. **Pick.** In "Data → First refinement (wizard)", choose three things: your measured pattern, a CIF, and the instrument.
3. **Watch.** It works through scale and background → lattice parameters → peak widths → atomic coordinates → displacement parameters on its own.

No data of your own yet? Practice samples are included (the clip above uses one of them).

- How to use it: [Getting started](docs/user-guide/en/getting-started.md) (also inside the program: press F1)
- Install warnings, macOS and Linux: [Installation](docs/user-guide/en/install.md)
- Language: View → "言語 / Language / 语言" → English, then restart

## It explains itself

kaisetsu does not just print numbers. The log says what is being refined and how to read the result. For the run in the clip it says:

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

The last two lines are the point. After the fit, kaisetsu checks how low Rwp would go without any structural model, and tells you whether what is left comes from the structure or from the peak shape. If a peak does not fit, it tells you what to suspect next.

## What it can do

- **Read instrument files as they are**: Rigaku (.ras / .rasx / .asc), Bruker (.raw), PANalytical (.xrdml), GSAS, RIETAN, FullProf, plain text (.xy / .csv and others)
- **Rietveld refinement**: mixtures of two or more phases with weight fractions, preferred orientation, surface roughness, anisotropic peak broadening
- **When the structure is unknown**: Le Bail / Pawley fits for lattice parameters and peak shape only
- **Inspect what is left**: a list of unexplained peaks and broad bumps, with d-spacings
- **Beyond Rietveld**: PDF (pair distribution function), MEM electron densities (viewable in VESTA), TOF neutron data, data series such as temperature scans
- **Batch work**: the same calculations from the command line and from Python
- **Japanese, English and Simplified Chinese** interface
- **Free**, under the MIT license, including commercial use

## What it cannot do yet

Better to say so up front.

- No phase identification (finding out what is in the sample). You bring the CIF; the free [COD](https://www.crystallography.net/cod/) is a good place to look
- No installer outside Windows (it installs from Python; see [Installation](docs/user-guide/en/install.md))
- Bruker .brml files are not read (export to .raw or .xy)
- No magnetic structures
- It is still version 0.1. If a result looks wrong, please report it in [Issues](https://github.com/kinjo-tohoku/kaisetsu/issues)

## Are the numbers right?

The same data are refined with the same steps in GSAS-II (5.7.4) and compared. For the public PbSO4 data:

| | kaisetsu Rwp | GSAS-II Rwp |
|---|---|---|
| X-ray | 9.86% | 10.03% |
| Neutron | 4.34% | 4.35% |

Lattice parameters and atomic coordinates agree within three standard uncertainties in both cases. PDF fits are compared with diffpy.pdffit2. The records are in [docs/validation](docs/validation) (in Japanese), and more than 900 automated tests run on every change.

## Command line and Python

```
kaisetsu-cli --lang en refine sample.kaisetsu.json --csv pattern.csv --cif refined.cif
kaisetsu-cli --lang en search sample.kaisetsu.json
kaisetsu-cli --help
```

`kaisetsu-cli` comes with the Windows installer (`kaisetsu` when installed from Python). The logs, notes and summaries follow `--lang` (or `KAISETSU_LANG=en`); the column names of exported CSV files are the same in every language. Scripting from Python is described in the [developer notes](docs/developer.md) (in Japanese).

## License

MIT ([LICENSE](LICENSE)). Licenses of the bundled libraries are in `THIRD_PARTY_LICENSES.txt` in the distribution; the sources of the sample data are listed in [data/public/README.md](data/public/README.md).
