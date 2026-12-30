# Getting started — Rietveld analysis with kaisetsu

You can also read this guide inside the program (Help → "User guide", or F1).

**About the English interface.** The whole interface — menus, dialogs, messages, the refinement log, notes and
summaries — is available in English; how to switch is described in section 7e. This guide uses the labels of the
English interface.

## 1. Setting up

On Windows, run the installer and start kaisetsu from the Start menu ([Installation](install.md)).
To run from source:

```powershell
git clone https://github.com/kinjo-tohoku/kaisetsu
cd kaisetsu
uv sync --extra gui
uv run kaisetsu-gui --lang en
```

You can also drive kaisetsu from Python scripts without the GUI (see `examples/refine_pbso4.py`).

## 2. What you need

| Item | Format | Example |
|---|---|---|
| Powder diffraction data | Text with 2–3 columns (.xy/.xye/.txt/.csv: 2θ, intensity[, σ]; header lines are skipped; exports with a decimal comma such as `10,05(Tab)183,167` and quoted CSV written by Excel such as `10.00,"1,234"` are also read), Rigaku .ras/.rasx/.asc (including intensity-only files; when a file holds several scans the first one is loaded and the log says so), PANalytical .xrdml, Bruker .raw (RAW1.01 and others), GSAS formats (.gsa, .fxye, .raw, …; ISIS ALT as well), RIETAN-FP .int (GENERAL / IGOR / "points start step"), FullProf .dat (free format and the D1A/D2B format), Z-Rietveld .histogramIgor, pdCIF (CIFs from COD or Acta Cryst. E that contain powder data; the same CIF can also be used for the phase) | `data/public/fap/FAP.XRA` |
| Crystal structure | CIF (lattice parameters, space group, atomic coordinates) | `data/public/fap/fluorapatite_COD9001232.cif` |
| Instrument | Target (Cu, …) or wavelength, geometry (reflection or transmission), rough peak widths | choose a preset |

Where to get CIFs: COD (crystallography.net, free), ICSD (if your lab has a licence), the Materials
Project, supplementary material of papers. CIFs exported from VESTA can be read too. A space group (symbol
or symmetry operations), lattice parameters and atomic coordinates are enough. Some COD CIFs have no
element-symbol column or use labels such as `La0`; they are read as they are. Bruker .brml is not supported;
export .raw or xy/txt from the instrument software.

Notes on hand-written CIFs: write coordinates as decimals (`1/3` is read as 0.333333 with a warning; `?`
stops the reading). Three-digit coordinates from a table in a paper (0.333, 0.667) are recognised as special
positions and moved onto 1/3, 2/3. For space groups with two origin choices and no symmetry operations in the
file (Fd-3m, Pnnn, I41/amd, P4/nmm, …), the origin is guessed from the multiplicities in the CIF
(`_atom_site_symmetry_multiplicity`) or from interatomic distances, and a warning is shown. If the guess is
wrong, add `:1` or `:2` to the symbol (ICSD's `F d -3 m S` / `Z` are understood as well). Warnings are also
shown when the multiplicities after reading do not match those in the CIF, or when a duplicated label had to
be renamed.

### Sample data to try first

`data/public/` contains public practice data and CIFs (sources are listed in the README.md in that folder).
In the installer and zip versions, they are copied to "Documents\kaisetsu\サンプルデータ" (sample data) the
first time a file dialog opens; pick them from there (nothing is saved inside the install folder, which is
replaced by updates). Selecting the data and the CIF in the wizard is all you need.

| Folder | Sample and instrument | Instrument preset to choose | Expected |
|---|---|---|---|
| `fap/` | Fluorapatite, laboratory Cu Kα (Bragg-Brentano) | Lab X-ray Cu Kα (monochromator) | Try this first. Rwp 8–9% |
| `lab6/` | LaB6, Bruker D8 .raw, Cu Kα | Lab X-ray Cu Kα (Ni filter), radius 250 mm | With surface roughness, Rwp 4% |
| `garnet/` | Y3(Fe,Al)5O12, D1A neutrons 1.909 Å | Neutron, wavelength 1.909, Debye-Scherrer | Also refines mixed-site occupancies. Rwp 4%, about 2 minutes |
| `nac/` | NAC + CaF2, synchrotron 11-BM 0.4139 Å | Other, wavelength 0.413909, polarization 0.99, Debye-Scherrer | Two phases. Many points, so it takes longer |
| `pbso4/` | PbSO4, Cu Kα and D1A neutrons | Lab X-ray Cu Kα (monochromator) / neutron | The data used for the comparison with GSAS-II |
| `baclo4/` | Ba(ClO4)2, PANalytical Cu Kα1 (pdCIF: data and phase in the same CIF) | Lab X-ray Cu Kα (monochromator), without Kα2 | The standard recipe turns an amorphous bump into a hump. Rwp 7% (published 6%) |

### Specifying the radiation (Cu Kα and others)

In the "Instrument and sample" dialog (toolbar "Instrument", Ctrl+I; it also opens automatically when data
are loaded), choose the **target** (Cu / Co / Cr / Fe / Mo / Ag) in the "Radiation" box and the Kα1 and
Kα2 wavelengths are filled in. For synchrotron or neutron data choose "Other" and type the wavelength.
If you have a GSAS-II .instprm or a GSAS .prm / .inst file (instrument files distributed by APS 11-BM,
NIST BT-1 and others), "Load instrument file…" imports the wavelength, peak widths,
asymmetry and polarization. Z-Rietveld .zDiffractometer files can also be read (wavelength, zero point,
U, V, W, X, Y; asymmetry stays at its default). For .ras/.rasx/.xrdml files the target and wavelength stored
in the file are applied automatically. Typical polarization factors P: 0.5 with a Ni filter, 0.56 (Cu) with a
diffracted-beam graphite monochromator, 0.98–1.0 for synchrotrons.

For neutron samples made with isotopes (¹¹B LaB6 standards, ⁷Li battery materials, ⁶²Ni null-matrix alloys,
…), choose the isotope of each element with Data → "Neutron isotopes…" (scattering lengths from Sears 1992).
Natural B, Li, Cd, Gd and a few others absorb neutrons strongly, so such samples are usually made with
isotopes; calculating them with the natural values gives wrong intensities and pushes U negative. If neutron
data contain these elements with natural values, a note after the refinement tells you.

## 3. Your first refinement with the wizard

Open Data → "First refinement (wizard)…" and

1. choose the diffraction data file (the number of points and the 2θ range are shown);
2. choose the CIF (the space group and lattice parameters are shown). The phase is named after the name
   written in the CIF; when the CIF has only a database number (as COD files do), the formula (LaB6, …)
   becomes the name;
3. choose an instrument preset (Cu Kα Bragg-Brentano, synchrotron, neutron, …) and correct the wavelength
   if it differs. A line above the fields says whether the data file gave the wavelength (that value has
   been entered) or not (the fields are still at their defaults). For synchrotron or neutron data in a file
   without a wavelength, choose the right preset here;
4. choose Rietveld or Le Bail under "Analysis type". Rietveld calculates the intensities from the
   atomic coordinates in the CIF and refines the structure. Le Bail does not use the structure: it fits the
   intensity of each reflection to the data and determines only the lattice parameters and the peak shape
   (use it when the structure is unknown or doubtful, when the CIF has no atomic coordinates, or when you only
   want the lattice parameters first);
5. click "Finish".

The refinement then runs with the standard recipe, and the log shows Rwp and χ² after each stage.
If data or phases are already loaded when you click "Finish", you are asked whether to start a new project or
to add to the current one. To simply choose the data again, start a new project ("add" is only for adding a
second data set or phase to refine together).

```
[Scale and background]                   7 variables  Rwp = 40.3%  χ² = 66.5
[Lattice parameters and peak positions]  11 variables  Rwp = 24.7%  χ² = 25.1
[Peak width W]                           12 variables  Rwp = 16.8%  χ² = 11.6
[Peak widths U, V, X, Y]                 16 variables  Rwp = 12.6%  χ² = 6.5
[Atomic coordinates]                     27 variables  Rwp = 12.4%  χ² = 6.3
[Displacement parameters]                32 variables  Rwp = 9.9%   χ² = 4.0
```

The first stage, "Match initial peak widths to the data", compares the apparent width of the most
prominent peak (the one standing out most from its surroundings; broad amorphous humps do not count)
in the data and in the calculation, and rescales all width parameters if they differ by more than a
factor of 2 (for example when high-resolution data are read with the synchrotron preset; nothing is changed
within a factor of 2). The next stage, "Scan initial lattice parameters", varies the lattice parameters
from the CIF in fine steps over ±1% (the step is the peak width at the high-angle end) and starts from the
value where the calculated peaks overlap the observed ones. When the start is outside this valley, least
squares cannot move the lattice parameters in the right direction (with synchrotron-sharp peaks it gets stuck
at 0.6% off and diverges at 3%). If there is no valley inside ±1% (the peaks overlap nowhere, or the profile
only slopes towards the edge of the range), the range is widened to ±3%. For tetragonal, hexagonal and
orthorhombic cells each axis is scanned after the isotropic scan. With two or more phases, the phases are
scanned one at a time and the scale of every phase is refitted at each step, so that a minor phase is not
pulled onto the peaks of the main phase. This takes a few seconds and changes nothing
if the start is already right (the log then says that the initial values are best).
"Try without Kα2", after the peak widths, adopts the model without Kα2 if it improves Rwp by 0.3 points or
more (monochromatized data; nothing happens for synchrotron or neutron data). When it is adopted, peak widths
that had been fixed because they became negative with the Kα2 model are refined again. The radiation model is
decided first, and then the position-correction and bump trials follow.
If you know whether Kα2 is present, choose "yes" or "no" under "Is Kα2 present?" in the wizard: the
refinement then uses that model and this trial is skipped (the default is "not sure"). Kα2 is present if
high-angle peaks are split in two. It remains with a Ni filter or a diffracted-beam monochromator; an
incident-beam monochromator (Ge(111), for example) leaves Kα1 only.
"Lattice parameters and peak positions" first refines only the zero point; after the peak widths fit, "Choose the
peak-position correction" tries zero point only / sample displacement only / both from the same values and
chooses by χ². The main systematic error of flat-plate (Bragg-Brentano) samples is a height error of the
sample (Δ2θ ∝ cos θ); if only the zero point is refined, the lattice parameters absorb this error (a height
error of 0.15 mm shifts a by −200 ppm, which χ² does not reveal). If the difference is small, the option with
fewer variables is taken. Even when "both" fits best, if the zero point and the displacement are strongly
correlated (|ρ| ≥ 0.95: a narrow 2θ range or few reflections) the two cannot be told apart and the lattice
parameters drift, so the better single correction is taken (the log gives the reason). In the wizard you can
also fix the choice under "Peak-position correction" to "zero point only", "sample
displacement only" or "both" (choose "sample displacement only" if you want to keep a calibrated zero point).
For data with few counts (intensities that are raw integer counts, with at least one point in ten below
10 counts), the stage "Weights from the calculated pattern" comes next. The weight of each point in the least
squares is normally taken from the observed count (1/y). With few counts, the points that happened to count
low weigh more, the fitted curve comes out about one count too low, weak peaks are underestimated and the
displacement parameters come out too large. From this stage on, after the peak positions and widths fit, the
weights are taken from the calculated intensities instead (this matches the counting statistics; the R
factors are computed with the same weights). Points with zero counts are used as measurements when their
neighbours have only a few counts (a run of zeros far longer than the other runs of zeros is taken as an
unmeasured region filled with zeros and is left out). Points far above the calculated pattern, such as the
peaks of a phase that has not been entered, keep the weight from the observed count so that the fit is not
pulled towards them. Nothing changes for data with enough counts. In projects saved with version 0.1.27 or
earlier the zero-count points are still left out, so this stage is skipped (read the data file again to use
it).
The next stage, "Try residual bumps as background", looks for broad bumps left in the residual (from a glass
capillary or an amorphous component), adds Gaussian humps to the background, refines, and adopts them if Rwp
improves by 0.5 points or more (the log gives the centre and width). If a hump shrinks to 10 times the peak
width, it is fitting a peak misfit rather than a bump, and it is not adopted.
If no hump is adopted here, the trial is repeated after the atomic coordinates and displacement parameters
have been fitted (when you start from the CIF of a similar compound, for example, a bump can be hidden in
the residual until the structure fits).
The removal of Kα2, the humps and the common U_iso of light atoms adopted by the standard recipe are undone
together with the values by Ctrl+Z ("Undo last refinement").
For synchrotron data (λ < 1.2 Å) the asymmetry SH/L is refined as well. For laboratory X-ray and
constant-wavelength neutron data, the last trial, "Try asymmetry", refines SH/L after the structure has
been fitted and keeps it only if the fit improves significantly (the log gives the SH/L value and Rwp before
and after). If the refined value cannot be distinguished from 0, SH/L is set to 0 (no asymmetry). Asymmetry is the tail that low-angle peaks show on their low-angle side; if the value in the
instrument settings is smaller than the real one, the tail is absorbed as a peak shift and the lattice
parameters are biased (0.03–0.04% in real neutron examples). In the dialog of Refine →
"Refine with standard recipe…" you can choose automatic / refine / fixed (choose "fixed" to keep a value
calibrated with a standard). For phases whose scattering is
dominated by heavy atoms (for example O in PbSO4), the "displacement parameters" stage uses one common U_iso for
the light atoms (O, C, Li, …), because they cannot be determined individually (the log says so).
The following stage, "Check the structure parameters", looks site by site at whether the refined atomic
coordinates and displacement parameters were determined by the data. If a standard uncertainty is too large
(more than 0.05 Å for a coordinate, 0.005 Å² for a displacement parameter), the parameters of that site are
reset to their starting (CIF) values and fixed (the log says so). A displacement parameter above 0.15 Å²
(a value that wipes out the scattering of the site and absorbs preferred orientation or a missing phase)
and the undetermined lattice parameters of a minor phase (below 5 wt%) are reset as well. Rwp can rise
after the reset, because the reset values were absorbing a misfit; the log says so. A displacement parameter that is negative
with a small standard uncertainty is not reset (it is determined, but it is absorbing an error such as
absorption or surface roughness; the notes report it). With short measurements, small crystallites or many phases, structure parameters are usually not
determined; refining them lets the values drift to impossible ones and even distorts the phase fractions.
For such data the right use is to keep the CIF structure and read the phase fractions and lattice parameters.
The notes after a refinement also tell you when a short bond, such as those in PO4 or SO4, has changed by
0.08 Å or more from the structure as loaded. Oxygen atoms next to heavy atoms are poorly located by
X-rays, and a polyhedron can distort while Rwp stays good. In that case restrain the bond
lengths with Refine → "Restrain distances and angles (soft)".
At the end of the standard recipe, "How far the data determine the result" is shown. For each phase the
lattice parameters, atomic coordinates and displacement parameters are listed as "determined", "not
determined, so fixed at the starting values" or "not refined", with an overall conclusion at the top (for
example "These data determine the phase fractions and lattice parameters only"). Even with a small
standard uncertainty, a negative displacement parameter or a value stuck at its limit is listed as
"implausible values", and an atom whose short bonds changed considerably as "bond lengths changed
considerably". Lattice parameters with a standard uncertainty above 0.1% of the lengths are listed as
"only roughly determined". A phase whose fraction is
smaller than three times its standard uncertainty is reported as not shown to be present (this does not
mean that the phase is absent: a minor phase that is in the sample is reported this way when the counts are
too few). When a phase fraction has a standard uncertainty above 2 wt%, the phase fractions are called
"approximate". The same is said for data whose step is larger than the peak width (a point does not
necessarily fall on the top of a peak), with a note at the top. The standard uncertainties of the lattice
parameters cover only the counting statistics within the model; they do not include shifts from the zero
offset, the sample displacement or the choice of peak shape, so differences from literature values will be
larger. When strong
reflections do not fit (preferred orientation left in the data, for example) or the fit is poor (χ² above
9 and Rwp above 15%), a caveat is placed right below the conclusion. The same report is
included in the Summary and shown in the log panel. Use the values listed as "determined" when you report results.
If "Also run Le Bail (no structure)…" is ticked, the Rwp of a structure-free Le Bail fit (the lower limit
given by the profile and background alone) is shown at the end. A large difference from the Rietveld Rwp
suggests looking at the structural model (occupancies, preferred orientation, a second phase).
When even the Le Bail fit does not get below Rwp 20% (with χ² above 4), the calculated peak positions do
not match the observed ones. Adjusting the atoms will not help, so the message asks you to check whether
the CIF is the right one (phase, space group, lattice parameters), the radiation and wavelength of the
instrument, and whether a phase is missing.
When the analysis type is Le Bail, the phase is switched to the Le Bail method ("Le Bail" is shown in the phase
list), the coordinate and displacement-parameter stages are skipped, and the lattice parameters and peak widths
are refined while the reflection intensities are re-fitted to the data at each stage (no R_Bragg or structural
quantities are given). To continue with Rietveld afterwards, set the phase back to "Calculate from the
structure model (Rietveld)" in Data → "Phase settings…" and run the standard recipe (the lattice parameters
and peak widths start from the values found).
The notes ("Note:") after the refinement also list peaks that the phases cannot explain and candidate bumps
(Refine → "Inspect residuals (unindexed peaks, humps)…" turns them into excluded regions or humps).
A residual peak at the Kα2 or Kβ position of a strong reflection is reported as "the Kα2 line position"
rather than as an impurity candidate (add that line in Data → "Instrument and sample…", or check its
intensity ratio).

## 4. The main window

- **Plot**: black + are the observations, the red line the calculation, the blue line the difference
  (observed − calculated, shifted down), green ticks the Bragg reflections of each phase. Moving the mouse
  shows 2θ, the d-spacing and the observed and calculated intensities in the top-left corner. With the cursor
  on a peak, a second line shows the hkl, d-spacing and relative intensity (calculated intensity with the
  strongest reflection of the phase as 100) of the nearby reflections (with the phase name if there are several
  phases; up to four, nearest first, if they overlap). If the misfitting peaks are all 00l or h00, suspect
  preferred orientation; if they belong to no phase, suspect a second phase.
  Zoom with the wheel, select a range by right-dragging.
- **Parameter table** (right): name, value, refine flag and esd of every parameter. Red marks parameters being
  refined; grey marks parameters fixed by symmetry or constrained to other parameters. Values can be edited
  directly (press F5 to recalculate).
- **Filter**: narrow the table with part of a name or a glob (`*:cell:*`, `h0:inst:*`, `Pb`). "Check all shown" /
  "Uncheck all shown" switch the filtered entries on or off together.
- **Panel width**: drag the border between the table and the plot to change the width (it can be made as narrow
  as about 300 px on a notebook; the filter buttons wrap). Drag a panel's title to detach it as a separate
  window; hide panels from the "View" menu. The window size and panel layout are restored at the next start.
  On a screen narrower than 1500 px (a notebook), the structure view starts hidden and the χ² history shares
  the place of the parameter table as a tab (the χ² history is in front while refining, the table afterwards).
- **Log** (bottom): loading, the course of the refinement (χ² at each iteration), warnings (strongly correlated
  parameters, …).
- **Status bar**: Rp, Rwp, Rexp and χ² of the current histogram on the left. While refining, a moving bar with
  "refining: iteration n  χ² = …" appears on the right, and the red calculated line is updated at every
  iteration.
- **Toolbar**: Wizard, Load data, Add CIF, Instrument, Calc, Refine, Standard recipe, Stop, Save.

## 5. Refining by hand

1. Tick the parameters you want to refine in the parameter table.
2. Press F9 (Refine → "Run refinement").
3. When it has converged, check the log and the esd in the table. Esc stops the refinement. While it runs you
   cannot save, load, change the instrument or background, edit the table or change excluded regions (stop it
   first).
4. If you do not like the result, Ctrl+Z (Refine → "Undo last refinement") restores the values from before the
   refinement (press again to go back to the refined values). After you change the instrument, the background,
   the data range or the phase settings, or add data or a phase, Ctrl+Z is no longer available (it would also
   undo those changes). "Reset all to initial values" returns to the values
   at the time the data and CIF were loaded (or when the instrument or background was last set); it also removes
   the constraints added by the standard recipe (the common U_iso of light atoms). "Reset shown
   values to initial" in the parameter table resets only the filtered parameters.

The recommended order is: scale and background → lattice parameters and zero point (or sample height
displacement) → peak widths (W → U, V → X, Y) → atomic coordinates → displacement parameters (U_iso) → if
needed occupancies, preferred orientation, asymmetry. The "standard recipe" follows this order and in addition
chooses the peak-position correction (zero point / displacement / both), tries the model without Kα2 and uses a
common U_iso for light atoms automatically (each can be switched off in its dialog).
Refining many parameters at once easily diverges, so add them a few at a time.

In a polar space group (ZnO in P6₃mc, BaTiO3 in P4mm, LiNbO3 in R3c, …) the origin along the c axis (or
another direction) is not fixed by symmetry. If the coordinates of all atoms along that direction are refined,
the atoms drift together and the esds lose their meaning. The standard recipe keeps the coordinate of the
heaviest atom fixed to define the origin (this is reported in the log). When refining by hand, leave one of
them fixed as well.

### Two or more phases (mixtures, impurity phases)

1. Read the CIF of the main phase with the wizard and refine once (or "Load data" → "Add CIF").
2. Add the further phases with "Add CIF" on the toolbar. Each phase gets its scale factor `h0:<phase>:scale`
   (initial value 1). For a minor phase, first calculate with F5 to see its height, reduce the scale by hand and
   only then refine it; this is more stable.
3. Run the "standard recipe" with the target phase set to "All phases".
4. "Summary" (Refine → "Show summary") gives R_Bragg and the weight fraction (wt%) of each phase. The weight
   fractions follow Hill & Howard (1987), W_p = S_p M_p / Σ S_j M_j (M is the mass of the unit cell), and the ±
   values are propagated from the covariance of the last refinement (including the correlation between the
   scale factors of phases whose peaks overlap; they are not shown until the scale factors have been refined).

A large R_Bragg for a minor phase is normal (weak intensities are hard to separate from the background). Below
a few percent the weight fractions are not reliable. Preferred orientation, or microabsorption in mixtures of
heavy and light phases, biases the fractions systematically (microabsorption can be corrected with the particle
radius for the Brindley correction in Data → "Phase settings…", section 7a; X-rays only). You can try this with
the sample `data/public/nac/` (NAC + CaF2).

### Excluded regions and the fit range

Ranges you do not want to fit, such as peaks from the sample holder or unidentified impurity peaks, can be
excluded.

- **Shift + drag** on the plot turns that range into a red band (an excluded region). Drag the band to move it,
  drag its edges to resize it, right-click to remove it.
- To give numbers, use Data → "Fit range and excluded regions…" (Ctrl+E). The 2θ (TOF) range used for fitting
  can be changed here too (points outside are shown in grey). When the range changes, the domain of the
  background polynomial (Chebyshev) is rewritten for the new range (the curve itself does not change). If the
  domain stayed wider than the range, the background coefficients would be poorly determined and a correlation
  warning would appear.

Excluded points are used neither in the refinement nor in the R factors (and the difference curve is not drawn
there). Excluded regions are saved in the project file.

## 6. Reading the results

- **Rwp**: smaller is better, but there is a lower limit set by the counting statistics (Rexp). When
  χ² = (Rwp/Rexp)² approaches 1, the residual is essentially noise. For laboratory X-ray data a χ² of 2–5 is
  often perfectly adequate structurally.
- **R_Bragg / R_F** (Refine → "Show summary") measure the quality of the structural model and depend little on
  the background and the profile. A few percent is good.
- **esd** (estimated standard deviation) indicates the statistical uncertainty. For strongly correlated
  parameters (U, V, W, or the zero point and the sample displacement) the individual values mean little; the
  log warns about them. "No sensitivity to the data" means that changing the variable does not change the
  calculated pattern (for example because the peak width is cut to zero where it would be negative), so no esd
  can be given; fix it. "Only determined in combination" means a pair that cannot be separated when refined
  together, like the zero point and the sample height displacement; fix one of them.
- If peak-shape residuals remain in the difference curve, suspect the widths, the asymmetry or preferred
  orientation (platy or needle-like samples). If positions are off, suspect the lattice parameters, the zero
  point or the sample height.

## 7. Saving and exporting

- File → "Save project" saves everything (data, model, parameters, log, and the record behind the notes of
  the last refinement) to a `.kaisetsu.json` file. Notes such as "not converged" are still shown after
  reopening.
  When there are unsaved changes, the window title shows `*`, and on closing or opening another project you are
  asked whether to save ("Save" / "Don't save" / "Cancel"). Saving to a place that
  cannot be written (read-only, locked by OneDrive) gives an error; use "Save as…" with another place.
- "Export calculated pattern as CSV…", "Export reflection list as CSV…" and "Export phase as CIF (opens in
  VESTA)…" pass the results to other programs (Excel, VESTA, …). While a PDF is shown, the calculated-pattern
  export writes G(r). The CSV files are UTF-8 with a BOM, so they open directly in Excel. If a CSV exported
  earlier is still open in Excel and you export under the same name, a message says the file cannot be
  written: close it in Excel and try again, or export under a different name.
- "Export result as pdCIF (structure, data, calculated pattern; for publication)…" is for submitting a paper
  or reproducing the plot in other software. One CIF holds the refined structure (lattice parameters,
  coordinates, occupancies and displacement parameters with standard uncertainties), the observed intensity,
  weight, background and calculated intensity of every point, the fitted range and the excluded regions, the
  weight fractions of the phases, hkl and F² of every reflection, and the list of refined parameters and
  constraints. Rwp can be recomputed from the point table (points that were not fitted have weight 0). The
  chemical formula, Z and the information about the sample and the measurement are not included, so run
  checkCIF and add them before submitting. The standard uncertainties do not include the correlation between
  residuals or the dependence on the correction model (see 7j and 7k).
- "Save plot as image (PNG/SVG)…" saves the current plot. SVG can be edited in Illustrator or Inkscape.
- From the "View" menu you can show or hide the "Structure" panel (3D view of the phase; drag to rotate, wheel
  to zoom) and the "χ² history" panel (χ² at each iteration, with vertical lines between stages).

## 7a. Phase settings (Le Bail / Pawley, preferred-orientation axis, anisotropy)

Data → "Phase settings…" changes the following for each phase.

- **How reflection intensities are obtained**: "structural model" (ordinary Rietveld), "Le Bail" or "Pawley".
  Le Bail and Pawley do not use the structure and fit the intensity of each reflection to the data; use them to
  settle the lattice parameters and profile first, when the structure is unknown, or to produce the input
  (|F_obs|) for MEM. Pawley solves the intensities by least squares and therefore gives σ and the correlations
  of overlapping reflections (slow when there are many reflections).
  There are three ways into Le Bail: Le Bail as the analysis type in the wizard (from data and CIF in one go,
  section 3); Data → "Automatic Le Bail fit (lattice parameters and profile only)…" (batch processing of several
  files with a table/CSV of lattice parameters, section 7g); or setting the phase to the Le Bail method here and
  running the standard recipe or a refinement (to switch individual phases in a project that is already loaded:
  only one phase of a mixture as Le Bail, switching in the middle of a Rietveld refinement, …).
- **Preferred-orientation axis (hkl)**: the March-Dollase axis. For platy crystals the normal of the cleavage
  plane (001 for mica), for needles the direction of elongation. r is refined as `h0:<phase>:md_r` (typically
  r < 1 for plates, r > 1 for needles).
- **Anisotropic displacement parameters**: the ticked sites get U11–U23. Use them with good synchrotron or
  neutron data when peak-shape residuals remain with isotropic parameters. For laboratory X-rays isotropic
  parameters are normally sufficient.
- **Particle radius for the Brindley microabsorption correction**: if the weight fractions of a mixture of heavy
  and light phases are biased, enter the particle radius (μm) to correct it (X-rays only).
- **Anisotropic strain broadening (Stephens)**: when the peak width depends on the hkl direction (only some
  reflections are broad). The coefficients `h0:<phase>:S_HKL` are freed in the number allowed by the Laue group
  (2 for cubic, 4 for tetragonal, 6 for orthorhombic, …) and initialised from the isotropic `strain`.
- **Uniaxial anisotropic crystallite size**: for platy crystals (only the reflections of one plane are broad) or
  needles. The axis (hkl) is the plate normal or the needle direction. The size along the axis is
  `h0:<phase>:size_ax`, perpendicular to it `h0:<phase>:size` (size_ax < size for plates, size_ax > size for
  needles).
- **Spherical-harmonics texture**: when March-Dollase (one axis, one parameter) cannot remove the preferred
  orientation. Choose the maximum order L (even; 4 is a good start) and the coefficients of the harmonics allowed
  by the Laue group, `h0:<phase>:sh2_1`, `sh4_1`, …, start from 0 (no texture). When both are used, fix `md_r` to
  1. The texture index J shown in the summary is 1 for no texture and grows with stronger texture. Version 0.1.18
  changed how the combinations of harmonics (the basis) are chosen, so coefficients saved with older versions
  describe a different shape (a note appears when such a project is opened; reset them to 0 and refine again).
  It works for both flat plates (Bragg-Brentano) and capillaries (Debye-Scherrer) (the sample-orientation factor
  is absorbed into the coefficients).

## 7b. PDF (pair distribution function) analysis

If you have a G(r) file (.gr from PDFgetX2/X3, PDFgetN, xPDFsuite, or a two-column r, G text file):

1. Add the phase from a CIF (powder data are not needed).
2. Data → "Load PDF data G(r)…". Enter the radiation, Q_max (taken from the header if present), an initial
   Q_damp (0.03–0.07 for synchrotron X-rays, 0.01–0.03 for neutrons) and the fit range (r = 1.5–20 Å is a good
   start). By default the fit range ends at 30 Å (the computing time grows with the cube of r).
3. Refine → "Refine PDF with standard recipe…". The order is scale → lattice parameters → (particle
   diameter) → U and δ2 → Q_damp → atomic coordinates → final. With two or more phases, the scale stage
   refines the per-phase scales (the phase fractions). If you tick "Refine the diameter of spherical
   particles" for nanoparticles, Q_damp stays fixed (both damp the signal at large r and a single data set
   can hardly tell them apart), so enter the Q_damp determined with a standard sample such as Ni.
4. "Summary" gives Rw and χ². An Rw of 5–15% is typical (PDF values are larger than Rwp).

To try it, use Ni in `data/public/pdf/` (`Ni-xray.gr`, `Ni.cif`): Rw ≈ 7%, a ≈ 3.532 Å.

Parameters: `g0:pdf:scale|qdamp|qbroad` (data set) and `g0:<phase>:scale|delta1|delta2|sratio|spdiameter`
(phase). δ2 (Å²) is the correlated-motion correction that sharpens the near-neighbour peaks, about 2–3 near room
temperature. δ1 is for high temperatures and normally stays 0. spdiameter is the nanoparticle diameter (Å), 0
for bulk samples.

If you only have I(Q) (or total-scattering data in 2θ), Data → "Transform I(Q) to G(r)…" converts it with the
composition, the Q range and the container subtraction (the same ad hoc polynomial correction as PDFgetX3), and
you can add the result after looking at the preview. Q_max is cut automatically at the upper limit of the data
(about 7.9 Å⁻¹ for Cu Kα, about 17 Å⁻¹ for Mo Kα) and reported in the log. With Q_max below 10 Å⁻¹, termination
effects (truncation ripples) can bias the lattice parameters by a few hundred ppm and the displacement parameters
by about 10%; the notes after the refinement mention it. PDF needs Mo or Ag sources or synchrotron data.
Whether the Lorch window is used and the Q range are carried over to the fitting model, so the transformed G(r)
can be refined as it is. If a project holds both powder data and a PDF, both are refined together with the same
structural model (the residuals are concatenated).

## 7c. MEM electron or nuclear density and MPF

After a Rietveld refinement, Refine → "MEM density…".

1. Choose the histogram and the phase. The observed |F| come from the Rietveld partitioning (phases from the
   structural model) or, if the phase has been set to Pawley, from the Pawley intensities (with σ and
   correlations).
2. Grid spacing (default 0.1 Å; finer is smoother but slower). The numbers of grid points are filled in from the
   spacing and adjusted to fit the symmetry operations of the space group (points related by symmetry are then
   solved as one, which is faster; numbers that do not fit still work, but more slowly). For neutrons with
   negative scattering lengths (Ti,
   Mn, H, …) the two-channel method is used automatically (the density is split into a positive and a negative
   part, and the total of each is fixed at the value given by the composition). Nuclear densities are sharper
   than electron densities, so if C does not reach 1 and the message mentions the grid, use a finer spacing.
3. Run MEM. It takes seconds to tens of seconds until C (= χ²) reaches 1 (minutes for a low-symmetry phase with
   many reflections). Browse sections (perpendicular to the
   a, b or c axis) with the slider and check the positions and values of the maxima. If C cannot reach 1 because
   some F_obs are inconsistent with a positive density (a rough model, how overlapping reflections were divided,
   a coarse grid), the search stops when C no longer decreases and returns the solution with the smallest C,
   explaining why.
4. Export to CCP4 / XPLOR / VESTA grd to draw isosurfaces and sections in VESTA (export the CIF of the phase as
   well).
5. With one or more MPF cycles, overlapping reflections are re-partitioned with the MEM |F| and pattern fitting
   and MEM are alternated (it has converged when Rwp drops slightly below the Rietveld value). MPF always starts
   from the Rietveld partition, so the source of the observed |F| cannot be chosen.

To try it, use PbSO4 (as in `examples/mem_pbso4.py`): the largest maximum, about 700 e/Å³, is at Pb, followed by
S and O.

## 7f. TOF neutrons (J-PARC, SNS, ISIS)

Loading time-of-flight data (GSAS-format .gsa / .fxye whose BANK lines are not CONST, e.g. SLOG) opens the TOF
instrument dialog. If you received a GSAS-II .instprm from the instrument, load it with "read instrument file"
(otherwise DIFC and 2θ estimated from the header are filled in).
From a Z-Rietveld .zDiffractometer (J-PARC iMATERIA, SuperHRPD, …) the conversion coefficients c₀, c₁, c₂, the
bank angle and all of the Type0m profile (σ², γ, Alpha1/2, Beta1_0, Beta0_0/1, r01–r03) are imported, the profile
function is switched to "Z-Rietveld Type0m" and the pattern is calculated in the same form as Z-Rietveld (the
functional form was derived from the calculated curves of Z-Rietveld; the peak shapes agree within 0.05% for both
the BS 155° and SE 90° banks of iMATERIA, and the position definition is the same; details in section 8 of
docs/validation/phase7_tof.md).
For CeO2 on iMATERIA, the standard recipe with the values of the instrument file gives Rwp 8.1% on the BS bank
with a lattice parameter of 5.41223 Å (Z-Rietveld: 5.41197–5.41234 Å) and Rwp 6.2% on the SE bank.
The parameter names are `h0:inst:difc|difa|difb|zero|sig0|sig1|sig2|sigq|x|y|z`, plus
`alpha|beta0|beta1|betaq` for GSAS type 3 or
`zr_alpha1|zr_alpha2|zr_beta1|zr_beta0_0|zr_beta0_1|zr_r01|zr_r02|zr_r03` for Type0m (normally kept fixed as
instrument constants, as in Z-Rietveld).
The standard recipe works as it is (`zero` instead of the zero point; for GSAS type 3 the width `sig1` together
with `alpha`, `beta0`, `beta1`, then `sig0`, `sig2`, `x`, `y`; for Type0m `sig1` → `sig0`, `sig2`, `x`, `y`). For
GSAS type 3 on instruments whose rise is faster than the resolution, α ends near its upper limit of 10 and is
reported as "not determined"; this does no harm to the fit and can be left as it is.
J-PARC data with only a GSAS-II .instprm, or instrument files other than Type0m (Type0, Type2), are calculated
with GSAS type 3. Because the peak positions are defined differently, the lattice parameters then differ by about
10⁻⁴; if you need accurate lattice parameters, refine DIFC and the zero point again in this program with a
standard sample.
To try it, use `data/public/nac/PG3_22048.gsa` with `POWGEN_1066.instprm` and the phase `NAC.cif`.

- **Intensity units**: GSAS-format TOF data are divided by the bin width and handled as counts/μs (as in GSAS-II;
  needed for data such as SLOG whose bin width changes). x is moved to the bin centres, so there is one point
  fewer.
- **Several banks**: for files with several BANKs, choose a bank or "all banks" to add a histogram per bank (the
  instrument dialog appears for each bank; to refine them together, just tick `h0:`, `h1:`, … together in the
  parameter table). The numbers are those on the BANK lines of the file. From an .instprm that holds several
  banks, the bank with the same number (`#Bank 2:` etc.) is read.
- **Absorption**: enter μR of the vanadium can at λ = 1 Å ("Absorption μR" in the dialog, or
  `h0:sample:mu_r`). The correction is scaled with the wavelength of each reflection. Refine it for strongly
  absorbing samples (Cd, Gd, B, …) when long-d reflections come out too weak.
- **Extinction**: when the crystallites are large (several μm or more) and strong reflections are weaker than
  calculated, refine `h0:<phase>:ext` (the Sabine coefficient, in the same units as GSAS-II's Extinction). For
  laboratory X-rays it can normally stay 0.

## 7d. Sequential refinement of series (temperature, time)

Finish the refinement of the first data set, tick the parameters to refine, and open Data →
"Sequential refinement…". Choose several files and click "Run": they are refined in turn, each starting
from the previous result, and a table of Rwp, χ², notes and every parameter (with esd) appears (the first data
set always starts from the values in the main window). "Save as CSV"
passes it to a spreadsheet. The note column of the table and the CSV records unconverged fits (stopped
at the evaluation limit), re-scans of the lattice parameters, much worse fits than the previous data set (the next
data set then starts from the previous values) and reasons for failures.
"Stop" stops after the current data set.
The project in the main window does not change. To use the last data set and its result in the main window,
click "Apply result to main window" (it opens as an unsaved project, so save it under a name
if needed).
In scripts, `kaisetsu.refine.sequential.refine_sequence` does the same.

## 7e. Display language (Japanese, English, Chinese) and large data

- To switch the display language, choose View → "言語 / Language / 语言" → English (or 日本語 / 中文(简体))
  and restart kaisetsu. You can also start it with `kaisetsu-gui --lang en` (`--lang zh` for Chinese). Menus,
  dialogs, messages, the refinement log and notes, the summary and the peak lists of the residual inspection then
  use that language, and Help → "User guide" (F1) opens the guide in that language. On the command line use
  `kaisetsu-cli --lang en …` (or the environment variable `KAISETSU_LANG=en`). Log lines and notes stay in the
  project in the language they were written in. The column names of the exported CSV files (calculated pattern,
  reflection list, unexplained peaks: `two_theta`, `y_obs`, …) are the same in every language so that scripts
  can read them.
- Data with tens of thousands of points or more can be saved with `save_project(proj, path, external_arrays=True)`
  in a script: the arrays go into a .npz file of the same name (the JSON stays small). Load it with the same
  `load_project`.

## 7g. Automatic Le Bail fit (lattice parameters and profile only; several data sets, synchrotron micro-XRD)

Data → "Automatic Le Bail fit (lattice parameters and profile only)…". Enter the diffraction data (one or more
files) and the CIFs of the phases (several for several phases) and click "Run": the background, peak positions,
lattice parameters and peak widths are refined in turn with the structure-free Le Bail method, and the lattice
parameters with esd, the cell volume and Rwp are reported. For laboratory X-rays the "try without Kα2" step of the
standard recipe is included, so Kα1-only data (Ge(111) monochromator) read with a Kα1 + Kα2 preset are fitted with
Kα2 removed. Only the space group and the initial lattice parameters are taken from the CIF, so atomic coordinates
are not needed. Typical uses: checking lattice parameters after phase identification, preparing a Rietveld
refinement, and synchrotron micro-XRD (mapping) with a μm beam, where few grains make the intensities unreliable.
To Le Bail a single data set with the same flow as the wizard, choose it as the analysis type in the wizard
(section 3).
Several files (mapping, in-situ measurements) are processed in turn and can be saved with "Save as CSV"; "Open last
result in main window" shows the plot of the last result and lets you continue refining by hand.
In scripts, `kaisetsu.refine.lattice.refine_lattice` / `refine_lattice_batch` do the same.

Points to watch with data integrated from synchrotron area detectors:

- **Errors of the sample–detector distance and the wavelength correlate almost perfectly with the lattice
  parameters** (a sample-position error of 30 μm at a distance of 300 mm gives Δa/a = 10⁻⁴). The basic approach is
  to measure a standard (CeO2, LaB6) under the same conditions to calibrate the instrument, save it with
  "Instrument and sample" → "Save as template…" to a *.kaisetsu-inst.json file, use that template,
  and set "Peak-position correction" to "Fixed (use the calibrated template)". For absolute values place the standard
  at the same position as the sample or mix in an internal standard. Relative values (changes in mapping or in-situ
  measurements) are reliable to 10⁻⁵.
- **Wavelength**: the 0.5 Å of the synchrotron preset is a placeholder. Tick "Override wavelength"
  under instrument and sample and enter the calibrated value of the beamline (the wavelength determined with a
  standard) in Å. Without the tick the box only shows the wavelength of the selected instrument (preset, template or
  main window). An entered wavelength is treated as a single wavelength (no Kα2), so it is normally not ticked for
  laboratory X-ray data. If the data header contains a wavelength, it is shown in the log (it is not used
  automatically; it becomes the initial value when you tick the box).
  On the command line, use for example `--wavelength 0.41378`.
- With the peak-position correction set to "Sample–detector distance", sample:disp_y (Δ2θ ∝ sin 2θ) is
  refined. With few reflections or a narrow 2θ range it correlates with the lattice parameters and neither is
  determined; the notes then say so.
- "Peak widths" refines only the sample broadening (Lorentzian components X, Y) by default and keeps the
  instrumental U, V, W of the template. For an uncalibrated instrument choose "Also refine instrument widths"
  (the stage that matches the initial widths to the data and the asymmetry refinement for synchrotron data
  are included only in this mode). If the instrument widths are kept fixed and the apparent width is off by
  more than a factor of 2, a note tells you so.
- .chi and .xy files from Fit2D / Dioptas / pyFAI are read directly. If the intensities are normalised and not
  counts, the absolute esd values cannot be trusted (they are rescaled with χ², so relative values can be used).

## 7h. Using the command line (batch processing)

Projects saved from the GUI (`*.kaisetsu.json`) can also be refined from a terminal, for example to process many
data sets overnight or to keep the analysis procedure in a script.

- Installed with the installer: `kaisetsu-cli.exe` (from any folder as `kaisetsu-cli` if "add to PATH" was ticked
  during installation; otherwise `%LOCALAPPDATA%\Programs\kaisetsu\kaisetsu-cli.exe`).
- Installed with Python (`uv tool install` / `pip install`): `kaisetsu` or `python -m kaisetsu`.

```
kaisetsu-cli refine   sample.kaisetsu.json                 refine with the standard recipe, save as sample_refined.kaisetsu.json
kaisetsu-cli refine   sample.kaisetsu.json --csv out.csv --reflections refl.csv --cif out.cif
kaisetsu-cli calc     sample.kaisetsu.json --pdcif result.cif       structure, data and calculated pattern as pdCIF
kaisetsu-cli calc     sample.kaisetsu.json --unexplained peaks.csv   list of unexplained peaks (with d-spacings)
kaisetsu-cli refine   sample.kaisetsu.json --recipe current --cycles 20   only the currently ticked parameters
kaisetsu-cli search   sample.kaisetsu.json                 thorough automatic search (try candidates after the standard recipe, keep those that help)
kaisetsu-cli scan     sample.kaisetsu.json Si:Si:uiso      fix a value and refine the rest again (how well the value is determined)
kaisetsu-cli check    sample.kaisetsu.json                 re-refine from changed starting values and with changed corrections (reliability)
kaisetsu-cli calc     sample.kaisetsu.json                 R factors and notes without refining
kaisetsu-cli lattice  map_*.xy --cif CeO2.cif --inst bl.json --csv cells.csv   Le Bail lattice parameters (many data sets)
kaisetsu-cli sequence start.kaisetsu.json T100.xy T200.xy T300.xy --csv seq.csv   sequential refinement of a series
kaisetsu-cli presets                                      list of instrument presets (--preset cu, …)
kaisetsu-cli selftest                                     self test
```

The options of `refine` are the same as in the "standard recipe" dialog of the GUI (`--no-coordinates`,
`--no-adp`, `--occupancy`, `--position auto|zero|displacement|both` (default auto; `--displacement` is the same as
`--position displacement`), `--preferred-orientation`, `--roughness`, `--no-cell-scan`, `--no-kalpha2-trial`,
`--kalpha2 auto|yes|no` (whether Kα2 is present; with yes / no that model is used and no trial is made),
`--no-humps`, `--cycles`). For a project with PDF data only, the PDF procedure is run, which uses only
`--no-coordinates`, `--no-adp`, `--occupancy` and `--cycles`. If a refinement stopped at the evaluation limit without converging, a note ("Note:") is
printed even with `-q`. The input project is not overwritten; the result is saved to `--out` or
`<name>_refined.kaisetsu.json`. You can open the resulting project in the GUI to look at the plot.
The instrument for `lattice` is given as a template saved from the instrument settings of the GUI (.json), a
GSAS-II .instprm, a GSAS .prm, or a preset (`--preset cu`, `co`, `synchrotron`, `neutron`, or a number). If a
synchrotron wavelength differs, override it with for example `--wavelength 0.41378` (it becomes a single
wavelength).
`sequence` refines the parameters ticked in the project by default and re-scans the lattice parameters and retries
for data sets that fail. `--help` of each command lists all options. The exit code is 0 on success and 1 on failure.

To use kaisetsu directly from Python, `from kaisetsu.api import *` (see the script example in the README).

## 7i. Thorough automatic search (finding the corrections that help, after the standard recipe)

The standard recipe goes through fixed stages in a fixed order, so corrections that some samples need and
others do not, such as preferred orientation or surface roughness, are left for you to choose.
**Refine → Thorough automatic search** (toolbar **Auto search**, Ctrl+Shift+F9) tries such candidates one at a
time and keeps only the ones that help.

1. Load the data and the CIF. If you have already refined with the wizard or the standard recipe, the search
   can continue from there.
2. Open **Refine → Thorough automatic search** and press **Run**.
   - **Start**: choose "Start from the standard recipe" if nothing has been refined yet, or "Continue from the
     current state" if it has.
   - **Time limit**: when it is reached, the best state so far becomes the result (default 10 minutes).
     **Stop** does the same.
   - **Tried at the same time**: the number of candidates tried at once in separate processes. More is
     faster; the result does not change.
3. Each move tried appears as one row of the table. "Adopted" is the move taken in that round. "Passed" met
   the criterion, but there was a better move in the same round. "Rejected" means the improvement did not
   reach the criterion, or a physically impossible value appeared (a negative U, an undetermined variable
   and so on). The reason column shows the values of the newly refined variables, the reflections that
   improved most and strong correlations.
4. When it has finished, press **Apply result to main window**. The project in the main window does not
   change until you do. After applying, **Undo last refinement** (Ctrl+Z) returns to the state before the
   search. **Save record** writes the moves tried and the reasons to a text file.

The candidates are preferred orientation (March-Dollase, from both the plate side and the needle side for
each axis), peak asymmetry, surface roughness and its angular dependence, absorption, polarization,
extinction, the number of background terms, humps for broad bumps in the residual, and fixing variables that
cannot be determined. A move that adds variables is adopted only when the residual decreases by a
statistically significant amount (Hamilton's R-factor ratio test at the 1% level, counted with the effective
number of observations that allows for the correlation between neighbouring residuals) and by more than 3%
per added variable.

If the result says "The orientation direction cannot be identified", another axis, or the opposite side
(plates or needles), fits almost equally well. The orientation may only be absorbing another intensity
error (surface roughness, beam overspill, particle statistics).

For the bundled LaB6 (laboratory X-ray), the search goes from Rwp 7.80% after the standard recipe to 3.86% by
adopting surface roughness and its angular dependence (31 trials; 13 s with 8 at a time, 26 s one by one).

From the command line: `kaisetsu-cli search sample.kaisetsu.json` (`--budget seconds`, `--jobs number`,
`--initial current`).

## 7j. How well is a value determined (fix and re-refine)

The esd in the table assumes that the residuals are independent and that the minimum is parabolic. In a real
powder pattern neighbouring residuals are correlated, and some quantities (an occupancy and a displacement
parameter, for example) are determined only as a combination, so the esd can be narrower than the range over
which the value can really move. **Refine → How well is a value determined (fix and re-refine)** fixes the
chosen parameter at several values, refines the rest again and plots how much the residual increases.

1. Refine first, select the parameter in the table and open the menu (you can also choose it in the dialog).
   Fixed parameters can be chosen as well as refined ones (for example a site whose occupancy is fixed at 1).
2. Press **Run**. The scan width can be left empty (it starts from 8 times the esd and is widened
   automatically when the residual does not increase up to the ends).
3. In the plot the horizontal axis is the fixed value and the vertical axis the increase of the residual (%).
   Below the green dashed line is the "1σ-equivalent range"; below the red dashed line is the "range where the
   increase of the residual is not significant (1% level)". The blue band is the value ± esd.

The text below the plot says how many times the esd the 1σ-equivalent range is, and how much of that comes
from the correlation between residuals. If one side says "no increase within the scanned range", the data do
not determine the value in that direction. If the value with the smallest residual differs from the value
before the scan, the fixed value does not fit, or the refinement had stopped in another valley.

For the bundled LaB6 (after the thorough automatic search), the lattice parameter a = 4.156807 ± 0.000017 Å
has a 1σ-equivalent range of 4.156768–4.156846 Å (2.3 times the esd, the factor expected from the correlation
between residuals), and U_iso of La = 0.0126 ± 0.0017 Å² has 0.0105–0.0166 Å². For the preferred-orientation r,
which is fixed, the residual hardly changes anywhere between 0.94 and 1.07.

The project in the main window does not change. From the command line:
`kaisetsu-cli scan sample.kaisetsu.json LaB6:La:uiso --csv scan.csv`.

## 7k. Check how reliable the result is (re-refine from changed starting values and with changed corrections)

The esd is the width "near this minimum, assuming this model is right". **Refine → Check how reliable the
result is** takes these two assumptions apart and checks each by refining again.

- **Changed starting values**: every refined quantity is shifted at random, with 3 times its esd as the width,
  and refined again (8 runs by default). If all runs return to the same residual and the values agree within
  the esd, there is a single minimum. If some runs stop at a worse residual there is another minimum nearby;
  if some reach a better residual, the current solution is not the best (then **Apply better solution to main
  window** becomes available).
- **Changed correction models**: the refinement is repeated with one correction in use (preferred orientation,
  surface roughness, asymmetry, ...) dropped, and with one correction that is not in use added. Among the
  models whose residual is not significantly different from (or is better than) the current model, it reports
  how far the structural values (lattice parameters, coordinates, displacement parameters, occupancies,
  weight fractions) move.

Reading the result:

- A value reported as depending on the choice of corrections moves by much more than its esd. When you report
  it, state which corrections were used and treat the range as its uncertainty.
- For a correction reported as improving the fit significantly when added, check with the thorough automatic
  search (7i) whether to adopt it.
- If dropping a correction makes the residual significantly worse and a value changes strongly, that value
  rests on the correction. If the cause of the correction is unclear (is it really surface roughness?), the
  value is uncertain to the same extent.

For the bundled PbSO4 (laboratory X-ray) refined with the standard recipe, all 8 runs from changed starting
values return to the same solution. Dropping the asymmetry correction, which the standard recipe had adopted,
makes the residual significantly worse (Rwp 7.8 → 8.5%) and moves the lattice parameter b by 15 times its esd
(0.00005 Å): this value assumes that the asymmetry correction is right. Adding preferred orientation improves
the fit significantly (Rwp 7.7%) and moves z of the oxygen atom O2 by 5.6 times its esd (0.0013).

The project in the main window does not change. From the command line:
`kaisetsu-cli check sample.kaisetsu.json --record check.txt`.

## 7l. Restraining distances and angles (soft restraints)

With laboratory X-rays the positions of light atoms (oxygen, for example) next to heavy atoms are poorly
determined, and refinement can give chemically impossible bond distances. **Refine → Restrain distances and
angles (soft)** adds known bond distances and angles to the refinement as "target ± standard deviation". The
values are not fixed: they can move away from the target if the data say so strongly.

1. Choose the phase. The table lists the pairs of atoms that are close in the current structure (bond
   candidates) and the angles they form. "Maximum bond distance" changes the range of the candidates.
2. Tick the ones to use and enter the target and the standard deviation (σ). The target starts at the current
   value, so replace it with the literature value (for example S–O 1.48 Å in a sulfate ion). Typical σ values
   are 0.01–0.03 Å for distances and 1–3° for angles.
3. Press OK and refine again.

The summary of the result lists, for each restraint, the current value and its deviation from the target (in
units of σ), and gives the sum of squared residuals of the diffraction data and of the restraints separately.
The R factors such as Rwp do not include the restraints. A restraint that stays more than 3σ away from its
target appears in the notes of the result (the data do not agree with the restraint, or the target is wrong).
With "Weight of all restraints" at 1, one restraint weighs as much as one point of the diffraction data; a
larger value makes the restraints stronger.

Restraints make the standard uncertainties smaller, because each restraint counts as one more observation.
When you report the result, state the restraints with their targets and standard deviations (they are written
to the pdCIF).

In a script: `project.add_distance_restraint("PbSO4", "S", "O1", target=1.48, sigma=0.02)` and
`project.add_angle_restraint("PbSO4", "O1", "S", "O2", target=109.47, sigma=2.0)`.

## 7m. Refining a magnetic structure (neutrons)

Neutrons are scattered by magnetic moments as well as by nuclei, so the neutron pattern of a magnetically
ordered sample contains magnetic reflections in addition to the nuclear ones. kaisetsu reads a magnetic
structure described by a magnetic space group (a magCIF with magnetic symmetry operations and moments) and
refines the moments together with the nuclear structure.

1. Prepare a magCIF (.mcif) of the magnetic structure: a file with the table of magnetic symmetry operations
   and a table of moments given as components along the crystal axes (known structures from MAGNDATA on the
   Bilbao Crystallographic Server, candidates made with ISODISTORT, the magnetic-cell magCIF written by
   FullProf, …). Read it with **Data → Add phase from CIF**.
2. The parameter table shows the moment components `<phase>:<site>:mx|my|mz` (in μB). The components are
   along the crystal axes a, b and c, as in the magCIF. Components that symmetry fixes at zero or ties to
   another component are fixed or constrained automatically. The **Magnetic** button above the table shows
   only the moments.
3. Check the ion (valence) used for the magnetic form factor. When the element symbol in the CIF has no
   valence, a usual magnetic ion of that element is chosen (Mn2+ for Mn) and reported in the notes of the
   import. If it is different in your sample, choose another one in **Data → Magnetic form factors**. For
   rare earths the Landé g factor is set to the ground-state value of the ion.
   The table of coefficients covers the 3d transition metals (Sc–Cu), 4d (Y–Pd, neutral and 1+ only), the
   rare earths and the actinides (U–Am). Higher valences of 4d elements use the nearest valence in the
   table, and 5d elements (Ir, Os, …) are not in the table.
4. **Refine with standard recipe** contains a "Magnetic moments" stage only when a magnetic phase is in
   neutron data. When refining by hand, tick the moment components after the scale factor and the peak
   widths fit.
   Components that are zero in the model you read are not refined even when symmetry allows them (starting
   from zero the intensities do not change, so they cannot be determined; this is reported in the log). To
   test a canting of the moment, enter a small value and refine the component by hand.
5. **Refine → Show summary** lists the size of the moment of each site with its standard uncertainty and
   the components. **File → Export phase as CIF** writes a magCIF, and the pdCIF contains the magnetic
   symmetry operations and the table of moments.

Things to know:

- The magnetic intensity of a powder depends on the component of the moment perpendicular to the scattering
  vector. For a collinear magnetic structure in a tetragonal, hexagonal or trigonal crystal, the angle between
  the moment and the principal axis can be determined, but the direction around that axis cannot be determined
  from powder data. In a cubic crystal the direction of the moment cannot be determined.
- The size of the moment correlates with the magnetic form factor (valence) and with the scale factor.
  Checking the nuclear structure first with data measured above the ordering temperature lets the nuclear
  reflections fix the scale factor.
- Magnetic scattering is not added to X-ray data. A magnetic phase can be used in a joint X-ray and neutron
  refinement (the moments are determined by the neutron data only).
- This section is about commensurate magnetic structures described in the magnetic unit cell. Incommensurate
  magnetic structures (spin density waves, helices) are read as modulated structures (section 7n). A
  commensurate structure described with the nuclear cell and a propagation vector cannot be read. There is
  no function that generates candidate magnetic structures.
- MEM cannot be used for neutron data of a magnetic phase (the nuclear part cannot be separated from the
  observed intensities).

In a script: read with `Structure.from_cif("x.mcif")`, refine with `project.vary("<phase>:Mn1:mz")`, and get
the sizes and standard uncertainties with `project.moment_magnitudes("<phase>")`.

## 7n. Refining a modulated (incommensurate) structure: spin density waves, helices, charge density waves

In a modulated structure the atomic positions or the magnetic moments vary as a wave whose period does not
match the lattice. The pattern then shows satellite reflections (h k l) ± m q around the main reflections
(q is the modulation vector, m the order). kaisetsu refines modulated structures with one modulation vector,
described by a basic (average) structure and the amplitudes of the waves.

- Position modulation: for example the periodic lattice distortion that accompanies a charge density wave
  (CDW). The satellites appear with X-rays and with neutrons.
- Moment modulation: spin density waves (SDW, the size of the moment varies), helices and cycloids (the
  direction rotates). Magnetic satellites appear in neutron data.

1. Prepare a CIF of the modulated structure. It must contain the modulation vector, the superspace symmetry
   operations (written like `x1,x2,x3,x4+1/2`), the atoms of the basic structure and the Fourier coefficients
   of the modulation (msCIF items for positions, magCIF items for moments: files exported by JANA, candidates
   made with ISODISTORT, incommensurate magnetic structures from MAGNDATA, …). Read it with **Data → Add phase
   from CIF**. The phase list shows the modulation vector.
2. The parameter table shows the following. The **Modulation** button above the table shows only these.
   - `<phase>:mod:qx|qy|qz`: components of the modulation vector (reciprocal lattice units). Components
     fixed by symmetry are locked.
   - `<phase>:<site>:xc1|yc1|zc1|xs1|ys1|zs1`: amplitudes of the position modulation (fractional
     coordinates). c is the cosine wave, s the sine wave, and the number is the order of the harmonic.
   - `<phase>:<site>:mxc1|myc1|mzc1|mxs1|mys1|mzs1`: amplitudes of the moment modulation (μB, components
     along the crystal axes).

   Components that the site symmetry in the superspace group does not allow are fixed or constrained
   automatically.
3. **Refine with the standard procedure** contains the stages “Position modulation” and “Modulation vector”
   only when a modulated phase is present (moment modulations are refined in the “Magnetic moments” stage).
   Amplitudes that are zero in the model you read are not refined (satellite intensities depend on the square
   of the amplitude and do not start to change from zero). To explore another component, enter a small value
   and refine it by hand.
4. When the cursor is on a reflection in the plot, satellites are labelled like “(1 0 0) + q”. The **summary**
   lists the modulation vector and the amplitudes with standard uncertainties. The reflection list (CSV) and
   the pdCIF contain a column with the satellite order m.
5. The highest satellite order included in the calculation is the number of harmonics in the file (± q for
   one harmonic). When the amplitude is large and ± 2q satellites are visible, raise it with **Data →
   Satellite order**.

The modulation is written as in msCIF / magCIF. For the atom at the basic position r̄ in the unit cell L, with
x4 = q·(L + r̄):

```
position  r = L + r̄ + Σ_n [ C_n cos(2π n x4) + S_n sin(2π n x4) ]
moment    M = M0 + Σ_n [ Mc_n cos(2π n x4) + Ms_n sin(2π n x4) ]
```

A FullProf model written with a propagation vector k and Fourier coefficients (real part R, imaginary part I,
phase φ) is the same structure when k = q, R = Mc, I = Ms and φ = q·r̄.

Things to know:

- The superspace group of a magnetic modulation usually contains time reversal combined with a shift of half
  a period of the modulation (`x1,x2,x3,x4+1/2,-1`). Then only odd harmonics are allowed for the moments and
  only even harmonics (2q) for the positions, and the average moment (mx, my, mz) is fixed at zero. Magnetic
  satellites appear at ± q and those of the lattice distortion at ± 2q.
- Satellites are weak in powder data (often below 1% of the main reflections) and overlap with main
  reflections and other satellites. The split between cosine and sine and the differences between sites are
  poorly determined: look at the standard uncertainties and limit the number of refined variables.
- The sense of rotation of a helix (right- or left-handed) cannot be determined from powder data.
- A commensurate modulation whose vector has only the components 0 and 1/2 is treated as a structure in the
  magnetic unit cell (section 7m).
- Not read: structures with two or more modulation vectors, modulations of the occupancy and of the
  displacement parameters, sawtooth and crenel functions. There is no function that proposes superspace
  groups (the operations written in the CIF are used).
- Le Bail / Pawley, MEM and PDF cannot be used with a modulated phase. Preferred orientation and anisotropic
  broadening use the correction of the main reflection (h k l) for its satellites.

In a script, build the superspace group with `superspace_group`.

```python
from kaisetsu.api import AtomSite, Lattice, Structure, superspace_group

sg, mod = superspace_group(["x1,x2,x3,x4", "-x1,-x2,-x3,-x4"], q=[0, 0, 0.283])
nb = AtomSite("Nb", "Nb", [0, 0, 0.1], displacement_cos=[[0, 0, 0.01]], displacement_sin=[[0, 0, 0]])
st = Structure(Lattice.from_parameters([3.9, 3.9, 6.2, 90, 90, 90]), sg, [nb], modulation=mod)
```

## 8. Parameter naming

```
<phase>:cell:a|b|c|alpha|beta|gamma      lattice parameters (constrained by the crystal system automatically)
<phase>:<site>:x|y|z                     fractional coordinates (special-position constraints are automatic)
<phase>:<site>:occ, uiso, u11..u23       occupancy, displacement parameters
<phase>:<site>:mx|my|mz                  magnetic moment components (μB, along the crystal axes; magnetic phases only)
<phase>:mod:qx|qy|qz                     modulation vector components (reciprocal lattice units; modulated phases only)
<phase>:<site>:xc1|…|zs1, mxc1|…|mzs1    amplitudes of position / moment modulations (c = cos, s = sin, number = harmonic)
h0:inst:zero|u|v|w|x|y|sh_l|pol          instrument (h0 is the first data set; advanced: p, z)
h0:sample:displacement|transparency|disp_x|disp_y|mu_r   sample
h0:bkg:0,1,2,…                           background (Chebyshev coefficients; heights of fixed points for interpolation)
h0:hump0:center|fwhm|height              amorphous hump (centre, full width at half maximum, height)
h0:inst:kb_ratio                         intensity ratio of the Kβ line (when Kβ is enabled in the instrument settings)
h0:<phase>:scale|md_r|size|strain        scale, preferred-orientation r, crystallite size (μm), microstrain
g0:pdf:scale|qdamp|qbroad                PDF data set (g0 is the first G(r))
g0:<phase>:scale|delta1|delta2|sratio|spdiameter   PDF parameters of the phase
```

## 9. Troubleshooting

- **The background does not fit (rise at low angles, gentle undulations)**: increase the number of terms in
  Data → "Background…" (default 8 on loading, 12 in the wizard, 8–16 as a guide; with 13 public data sets, going
  from 8 to 16 terms improved 8 of them). The background is estimated automatically avoiding the peaks when data
  are loaded; ticking "Re-estimate the background from the observed pattern" after changing the number of terms
  recreates the initial values as well. If you change only the kind (Chebyshev or fixed points) without ticking it,
  the shape of the current background is kept. If the background starts to absorb the tails of the peaks where they are dense at high angles, reduce the
  number of terms.
- **Broad bumps from a glass capillary or an amorphous component**: the standard recipe (and the wizard) looks for
  broad bumps in the residual after the peak widths and tries Gaussian humps in the background (the log gives the
  centre and width when they are adopted). If a bump is not picked up automatically, enter the number, centres
  and widths under "Amorphous humps (Gaussian)" in Data → "Background…", or tick the bump in Refine → "Inspect
  residuals (unindexed peaks, humps)…" and click "Add selected humps to background". The hump parameters
  (`h0:hump0:center|fwhm|height`) are refined together with the background in the "scale and background" stage of
  the standard recipe. Increasing the Chebyshev terms to about 20 also absorbs bumps, but then the tails of the
  peaks are absorbed too, so humps are cleaner (test with a synthetic bump of 12° width added to PbSO4: 12 terms
  Rwp 28%, 20 terms 11%, hump 8%).
- **A note says the Gaussian width Γ_G² is negative somewhere**: the combination of U, V, W becomes negative in part
  of the data, and the Gaussian component is calculated as 0 there (the same treatment as GSAS-II). If the fit is
  good the harm is small, but U, V, W lose their meaning as instrument characteristics. If you need meaningful
  values, fix W or U, or enable Refine → "Constrain peak widths to be non-negative (penalty)" and refine again (Rwp
  can become worse with the constraint: 9.9% → 14% for the bundled PbSO4). The standard recipe fixes U at its
  initial value and retries when the width becomes negative, then V, and then W (at a minimum equivalent to a FWHM
  of 0.01°). For samples with almost Lorentzian peaks (such as the CaF2 among the Z-Rietveld samples) U, V and W
  all end up fixed and only X and Y are refined. The TOF σ² is treated in the same way. Only the Lorentzian width
  Γ_L (X, Y, Z) is fixed when it is still negative in the last stage (negative values in intermediate stages can
  disappear once coordinates and U are refined).
- **"Stopped at the evaluation limit, not converged"**: the refinement limits the number of iterations per stage,
  so with many variables or distant starting values it can stop at the limit. The values are the intermediate
  ones, so pressing "Run refinement" (F9) again continues from there. If the note keeps appearing, the refinement
  is diverging (next item) or variables that are only determined in combination are involved (the correlation
  notes in the log). This note also appears in the summary and in the notes of the command line. In sequential
  refinements the note column of the table and CSV says "unconverged (stopped at the evaluation limit)".
- **"Project saved with an old version"**: a project saved before v0.1.13, in which sites with
  translation-dependent special-position constraints (for example 8h (x, x+1/2, 0) in I4/mcm) may have had their
  coordinates shifted at every refinement. Read such phases again from the CIF (if the coordinates in the parameter
  table differ from the CIF, they are broken).
- **"kaisetsu error" appears, or saving/exporting fails**: the operation did not complete. A detailed log is in
  `%LOCALAPPDATA%\kaisetsu\log\kaisetsu.log` (macOS: `~/Library/Logs/kaisetsu/`).
- **Divergence (Rwp increases, values jump)**: go back with Ctrl+Z or "Reset all to initial values", "Fix all", and
  start again from the scale and background only. If the peak positions are far off, refine only the zero point or
  the lattice parameters first.
- **The lattice parameters do not move from their initial values / the calculated peaks stay off the observed
  ones**: the start is "outside the valley" and least squares cannot move it. The "scan the initial lattice
  parameters" stage of the standard recipe (and the wizard) searches ±1–3%. If the literature lattice parameters
  differ a lot from your sample (solid solutions, temperature), first determine them with Data → "Automatic Le Bail
  fit…" and put them into the phase settings, or run the standard recipe with the scan enabled.
- **You need absolute lattice parameters (separated from the sample displacement and zero point)**: the lattice
  parameters correlate strongly with the zero point (sample displacement). Refining the zero point first can lead
  to a false minimum where the zero point absorbs the lattice-parameter error and only the R factors look good
  (the CeO2 example in Aimi, Electrochemistry 94, 264 (2026)). The reliable way is an internal standard. Mix in
  about 1/5 by mass of Si (NIST SRM 640 series, a = 5.43118 Å) or similar, add Si as a second phase, refine the
  zero point (the sample displacement for flat plates) with the Si lattice parameter fixed, and only then refine the
  lattice parameters of the sample. For 3d transition-metal oxides, 1/5 of Si gives peaks of similar strength for
  both. The next best is to fix a calibration of the instrument (zero point and displacement determined with a
  standard).
- **Peaks too narrow or too broad**: set W (which acts at all angles) in the instrument settings to about the
  observed FWHM². For a laboratory Cu Kα instrument W ≈ 0.003–0.01 deg².
- **Intensity ratios do not match**: suspect preferred orientation (`h0:<phase>:md_r`; the axis is the plane of
  platy crystals), occupancies and U_iso, in this order. Put the cursor on a misfitting peak to check its hkl
  (section 4); if particular planes (00l, h00, …) are all too strong or too weak, it is preferred orientation, and
  that plane becomes the orientation axis in the phase settings.
- **U_iso of one site is conspicuously large (more than 4 times the others, B > 2.4 Å²)**: even with good R factors
  this is a sign that the space group of the starting model, or the element or occupancy of the site, is wrong
  (PbNiO3 solved in Pnma gives B = 3.9 Å² for O, but normal values in Pbn21; space groups in the literature are
  sometimes wrong). It appears in the notes after the refinement. Try other candidate space groups and compare Rwp
  and U_iso.
- **U_iso becomes negative**: typically the surface-roughness effect of strongly absorbing samples packed in a flat
  plate (reproducible with the LaB6 sample). Tick "Refine surface roughness (…)" in the "standard recipe", or refine
  `h0:sample:rough_a` (1 = no correction, smaller = rougher; b is fixed at 1). It also happens when the background
  is too high or the polarization factor is wrong. The notes after the refinement help too.
- **Refining an occupancy gives a huge esd**: the occupancy of a site that is fully occupied and not mixed cannot
  be separated from the scale factor. The occupancy stage of the "standard recipe" refines only mixed sites and
  partially occupied sites. For mixed sites the sum of occupancies is kept automatically (the species written
  later is the dependent one).
- **Bumps that are not peaks of the phase remain in the difference curve**: Refine → "Inspect residuals
  (unindexed peaks, humps)…" lists candidates for peaks that no reflection of the phases explains (impurities,
  sample holder) and broad bumps (amorphous components). Tick them and click "Exclude selected peaks" or "Add
  selected humps to background". Peaks at reflection positions whose intensity does not match ("intensity
  mismatch") should not be excluded; suspect occupancies, preferred orientation or a second phase. Nothing is
  excluded automatically (structural problems would otherwise be treated as foreign peaks). The candidates also
  appear in the notes after the refinement.
- **You want to look for a second phase (pass the unexplained peaks to other software)**: the table of the
  residual inspection shows the d-spacing of each peak (with the refined zero point and sample-position corrections
  removed). "Copy peak list" puts a tab-separated list (position, d-spacing, height, ratio to the maximum, nearby
  reflection) on the clipboard to paste into a spreadsheet or a search/match program. "Export peak list as CSV…"
  writes the same list to a file (on the command line `--unexplained peaks.csv`). The list also contains the
  "intensity mismatch" peaks with their type (a peak of a second phase can overlap a reflection of the phase).
  kaisetsu does not search for second phases automatically; add the CIF of the phase you found with "Add CIF".
- **You want a Le Bail fit (lattice parameters and peak shape without the structure)**: the easiest is Le Bail as
  the analysis type in the wizard. For several files use Data → "Automatic Le Bail fit…"; for a project that is
  already loaded, set the phase to the Le Bail method in Data → "Phase settings…" and run the "standard recipe"
  (section 7a).
- **The intensities do not match with Le Bail / Pawley**: Le Bail fits the integrated intensity (area) of each
  reflection to the data, so the intensities themselves always match. If they seem not to, the cause is elsewhere.
  (1) Only the peak heights differ → a width or shape problem; refine U, V, W, X, Y (and the asymmetry S/L, H/L).
  (2) The calculated peak positions are off → lattice parameters, zero point; if they stay off, use "scan the
  initial lattice parameters". (3) Observed peaks where no peak is calculated → wrong systematic absences of the
  space group or a second phase (Refine → "Inspect residuals…"). (4) Completely overlapping reflections cannot be
  separated by the data and share the intensity in the ratio of the initial values (the structure's ratio if they
  were made from the structure). Before v0.1.10, reflections just outside the data range (upper limit + 2°)
  received intensity from their tails only, grew by orders of magnitude and broke the whole Le Bail fit (Rwp of the
  standard recipe 10^14 % for PbSO4); updating fixes it. With a Le Bail phase, "Refine" repeats the intensity update
  and least squares until Rwp stops changing (at most 5 times).
- **Data should be Kα1-only but do not fit / adding Kα2 made it worse**: "try without Kα2" in the standard recipe
  compares both after the peak widths and takes the better one (the log says that Kα2 was removed, or that Kα2 was
  kept). To switch by hand, set the Kα2 intensity ratio in the instrument settings to 0.
- **U_iso of light atoms (O, C, Li) becomes negative or sticks to the lower limit −0.05**: for phases whose
  scattering is dominated by heavy atoms, the standard recipe uses a common U_iso for the light atoms from the
  start; otherwise it refines them individually and, if any site becomes negative or reaches the limit, makes them
  common and refines again (the log says so). Do the same when refining by hand. With laboratory X-rays the U_iso
  of light atoms next to heavy atoms cannot be determined individually. The standard recipe uses one common U_iso
  for the light atoms when heavy atoms account for 70% or more of the scattering power (the log says so). By hand,
  fix them at about 0.01 Å².
- **The CIF cannot be read**: a space-group symbol or symmetry operations are needed. Exporting it again from VESTA
  or similar often helps. Sites with `?` or empty coordinates stop the reading (write decimals).
- **The composition or multiplicities after reading differ from the paper**: look at the warnings on reading
  ("origin choice", "multiplicity does not match … of the CIF", "images are only … Å apart"). For a different origin
  choice add `:1` / `:2` to the symbol; for coordinates with too few digits add digits or write the symmetry
  operations into the CIF.
