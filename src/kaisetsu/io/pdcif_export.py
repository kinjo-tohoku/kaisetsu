"""精密化の結果を pdCIF(粉末回折の CIF)に書き出す。論文の投稿や、別の環境での図と R 因子の再現用。

1 つのファイルに次のデータブロックを入れる(GSAS-II の書き出しと同じ並び)。

- 全体のブロック: 作成したソフト、R 因子、変数・拘束の数、精密化の条件と拘束の一覧(本文)、
  ほかのブロックへの参照
- 相ごとのブロック: 格子定数・原子座標・占有率・変位パラメータ(標準不確かさ付き)、対称操作、
  距離・結合角のソフト拘束
- ヒストグラムごとのブロック: 放射線と波長、フィットの範囲と除外領域、背景・プロファイル・
  選択配向の関数、相の重量分率、点ごとの観測強度・重み・背景・計算強度、反射ごとの hkl と F²

点ごとの表から Rwp = √[Σw(y_o − y_c)² / Σw y_o²] を計算し直せる。フィットに使わなかった点(範囲の外、
除外領域)は重み 0 で書く。差 y_o − y_c は pdCIF に項目が無いので書かない(2 列の引き算で出せる)。

出典: IUCr の粉末回折の CIF 辞書 cif_pd.dic(B. H. Toby ほか、International Tables for
Crystallography Vol. G, 2006, 3.3 章)、Rietveld 精密化の報告の指針
(L. B. McCusker ほか, J. Appl. Cryst. 32, 36-50 (1999))。

化学式(_chemical_formula_sum)と Z は、式単位の取り方が決まらないので書かない。投稿の前に
checkCIF にかけ、足りない項目(試料・測定の情報)を補うこと。
"""

from __future__ import annotations

import datetime
import math
from pathlib import Path
from typing import TYPE_CHECKING

import gemmi
import numpy as np

from kaisetsu import __version__
from kaisetsu.pattern.instrument import CWInstrument
from kaisetsu.profile.background import ChebyshevBackground, InterpolatedBackground
from kaisetsu.refine.lattice import format_with_esd

if TYPE_CHECKING:
    from kaisetsu.refine.parameters import Parameter
    from kaisetsu.refine.project import HistogramEntry, Project

_ASCII = {
    "Å": "A",
    "°": "deg",
    "²": "^2",
    "³": "^3",
    "⁻": "-",
    "¹": "1",
    "μ": "u",
    "µ": "u",
    "×": "x",
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "θ": "theta",
    "λ": "lambda",
}


def _ascii(text: str) -> str:
    """CIF の本文に入れる文字列を ASCII にする(単位の記号は言い換え、それ以外は _)。"""
    out = "".join(_ASCII.get(ch, ch) for ch in text)
    return "".join(ch if ch.isascii() and (ch.isprintable() or ch == "\n") else "_" for ch in out)


def _block_name(text: str) -> str:
    safe = "".join(ch if (ch.isascii() and ch.isalnum()) or ch in "-_" else "_" for ch in text)
    return safe.strip("_") or "x"


def _esd(p: Parameter | None) -> float | None:
    if p is None or p.esd is None or not math.isfinite(p.esd) or p.esd <= 0.0:
        return None
    return float(p.esd)


def _value(project: Project, name: str, fallback: float, digits: int) -> str:
    """パラメータ name の値を「値(標準不確かさ)」の形で。パラメータが無ければ fallback。"""
    p = project.params[name] if name in project.params else None
    value = float(p.value) if p is not None else float(fallback)
    return format_with_esd(value, _esd(p), digits)


def _text_field(lines: list[str]) -> list[str]:
    """セミコロンで囲む本文(行頭の ; は本文の終わりと読まれるので空白を足す)。"""
    body = [(" " + ln if ln.startswith(";") else ln) for ln in lines]
    return [";", *body, ";"]


def _special_details(project: Project) -> list[str]:
    """精密化の条件・動かした変数・拘束の一覧(英語の本文)。"""
    lines = [
        f"Rietveld refinement with kaisetsu {__version__}",
        "(https://github.com/kinjo-tohoku/kaisetsu).",
        "Least squares on the powder profile. The weights are those given in",
        "_pd_proc_ls_weight; points outside the fitted range or inside an excluded",
        "region have weight 0 and are not used.",
        "Standard uncertainties come from the least-squares covariance matrix scaled",
        "by the reduced chi-square. They do not include the serial correlation of the",
        "residuals or the dependence on the choice of the correction model.",
        "",
        "Refined parameters (name, value(su), unit):",
    ]
    free = project.params.free()
    for p in free:
        unit = f"  {_ascii(p.unit)}" if p.unit else ""
        lines.append(f"  {_ascii(p.name)}  {format_with_esd(float(p.value), _esd(p), 6)}{unit}")
    if not free:
        lines.append("  (none)")
    ties = [p for p in project.params if p.tie is not None]
    lines += ["", "Constraints (dependent = offset + sum of coefficient * master):"]
    for p in ties:
        tie = p.tie
        assert tie is not None
        terms = " + ".join(
            f"{float(c):g} * {_ascii(m)}" for m, c in zip(tie.masters, tie.coeffs, strict=True)
        )
        offset = f"{float(tie.offset):g} + " if float(tie.offset) != 0.0 else ""
        lines.append(f"  {_ascii(p.name)} = {offset}{terms}")
    if not ties:
        lines.append("  (none)")
    if project.restraints:
        report = project.restraint_report()
        lines += [
            "",
            f"Restraints (weight factor {report.weight:g}; residual of each restraint is",
            "(calculated - target) / su; they are not included in the R factors):",
        ]
        for row in report.rows:
            r = row.restraint
            digits = 4 if r.kind == "distance" else 2
            lines.append(
                f"  {r.kind} {_ascii(r.phase)} {' - '.join(_ascii(a.text()) for a in r.atoms)}: "
                f"{row.value:.{digits}f} (target {r.target:.{digits}f}, su {r.sigma:g}, "
                f"deviation {row.deviation:+.2f} su)"
            )
        lines.append(
            f"  sum of squared deviations of the restraints: {report.ssq_restraints:.4g}; "
            f"of the diffraction data: {report.ssq_data:.6g}"
        )
    fit = project.last_fit
    if fit is not None:
        lines += [
            "",
            f"Last least-squares run: {fit.n_evaluations} function evaluations, "
            f"{'converged' if fit.success and not fit.hit_evaluation_limit else 'NOT converged'}.",
        ]
    return lines


def _overall(project: Project, date: str, ids: dict[str, str]) -> list[str]:
    rf = project.rfactors()["total"]
    n_ties = sum(1 for p in project.params if p.tie is not None)
    q = gemmi.cif.quote
    lines = [
        "data_" + _block_name(project.name or "kaisetsu") + "_overall",
        f"_audit_creation_method {q('kaisetsu ' + __version__)}",
        f"_audit_creation_date {date}",
        f"_computing_structure_refinement {q('kaisetsu ' + __version__)}",
        f"_pd_block_id {q(ids['overall'])}",
        "_pd_calc_method 'Rietveld Refinement'",
        "_refine_ls_matrix_type full",
        "_refine_ls_weighting_scheme sigma",
        "_refine_ls_weighting_details 'w = 1/sigma(Y_obs)^2'",
        f"_refine_ls_number_parameters {rf.n_params}",
        f"_refine_ls_number_restraints {len(project.restraints)}",
        f"_refine_ls_number_constraints {n_ties}",
        f"_refine_ls_goodness_of_fit_all {rf.gof:.4f}",
        f"_pd_proc_ls_prof_R_factor {rf.rp:.5f}",
        f"_pd_proc_ls_prof_wR_factor {rf.rwp:.5f}",
        f"_pd_proc_ls_prof_wR_expected {rf.rexp:.5f}",
        "_refine_special_details",
        *_text_field(_special_details(project)),
        "loop_",
        "_pd_phase_block_id",
        *[q(ids[f"phase:{name}"]) for name in project.phases],
        "loop_",
        "_pd_block_diffractogram_id",
        *[q(ids[f"hist:{i}"]) for i in range(len(project.histograms))],
    ]
    return lines


def _phase_block(project: Project, name: str, ids: dict[str, str]) -> list[str]:
    from kaisetsu.refine.lattice import _cell_result

    ph = project.phases[name]
    ph.sync()
    st = ph.structure
    lat = st.lattice
    sg = st.spacegroup
    q = gemmi.cif.quote
    volume = f"{lat.volume:.4f}"
    if project.histograms:
        try:
            cell = _cell_result(project, name, 0)
            volume = format_with_esd(cell.volume, cell.volume_esd, 4)
        except Exception:  # 体積の不確かさは付け足しなので、出せなくても書き出しは続ける
            pass
    lines = [
        "data_" + _block_name(project.name or "kaisetsu") + "_phase_" + _block_name(name),
        f"_pd_block_id {q(ids[f'phase:{name}'])}",
        f"_pd_phase_name {q(_ascii(name))}",
        f"_cell_length_a {_value(project, f'{name}:cell:a', lat.a, 6)}",
        f"_cell_length_b {_value(project, f'{name}:cell:b', lat.b, 6)}",
        f"_cell_length_c {_value(project, f'{name}:cell:c', lat.c, 6)}",
        f"_cell_angle_alpha {_value(project, f'{name}:cell:alpha', lat.alpha, 5)}",
        f"_cell_angle_beta {_value(project, f'{name}:cell:beta', lat.beta, 5)}",
        f"_cell_angle_gamma {_value(project, f'{name}:cell:gamma', lat.gamma, 5)}",
        f"_cell_volume {volume}",
        f"_space_group_IT_number {sg.number}",
        f"_space_group_name_H-M_alt {q(sg.hm)}",
        "loop_",
        "_space_group_symop_id",
        "_space_group_symop_operation_xyz",
    ]
    lines += [f"{i} {q(op.triplet)}" for i, op in enumerate(sg.operations, start=1)]
    lines += [
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_adp_type",
        "_atom_site_U_iso_or_equiv",
        "_atom_site_site_symmetry_multiplicity",
    ]
    mults = st.multiplicities()
    for s, m in zip(st.sites, mults, strict=True):
        x, y, z = (
            _value(project, f"{name}:{s.label}:{axis}", float(v), 6)
            for axis, v in zip("xyz", s.position, strict=True)
        )
        occ = _value(project, f"{name}:{s.label}:occ", s.occupancy, 4)
        if s.is_anisotropic:
            assert s.u_aniso is not None
            adp, u = "Uani", f"{lat.u_equivalent(s.u_aniso):.5f}"
        else:
            adp, u = "Uiso", _value(project, f"{name}:{s.label}:uiso", s.u_iso, 5)
        lines.append(f"{q(s.label)} {s.species} {x} {y} {z} {occ} {adp} {u} {m}")
    lines += _magnetic_loops(project, name)
    lines += _restraint_loops(project, name)
    aniso = [s for s in st.sites if s.is_anisotropic]
    if aniso:
        lines += ["loop_", "_atom_site_aniso_label"]
        lines += [f"_atom_site_aniso_U_{ij}" for ij in ("11", "22", "33", "12", "13", "23")]
        for s in aniso:
            assert s.u_aniso is not None
            # u_aniso の並びは U11, U22, U33, U12, U13, U23(`write_structure` と同じ)
            keys = ("u11", "u22", "u33", "u12", "u13", "u23")
            vals = [
                _value(project, f"{name}:{s.label}:{k}", float(v), 5)
                for k, v in zip(keys, s.u_aniso, strict=True)
            ]
            lines.append(f"{q(s.label)} " + " ".join(vals))
    return lines


def _magnetic_loops(project: Project, phase: str) -> list[str]:
    """磁気構造の相の、磁気対称操作(時間反転つき)とモーメントの表(magCIF の項目)。無ければ空。"""
    st = project.phases[phase].structure
    if not st.is_magnetic:
        return []
    q = gemmi.cif.quote
    sg = st.spacegroup
    lines: list[str] = []
    if sg.magnetic_name:
        lines.append(f"_space_group_magn.name_BNS {q(_ascii(sg.magnetic_name))}")
    lines += [
        "loop_",
        "_space_group_symop_magn_operation.id",
        "_space_group_symop_magn_operation.xyz",
    ]
    lines += [
        f"{i} {op.triplet},{op.time_reversal:+d}" for i, op in enumerate(sg.operations, start=1)
    ]
    lines += [
        "loop_",
        "_space_group_symop_magn_centering.id",
        "_space_group_symop_magn_centering.xyz",
        "1 x,y,z,+1",
        "loop_",
        "_atom_site_moment.label",
        "_atom_site_moment.crystalaxis_x",
        "_atom_site_moment.crystalaxis_y",
        "_atom_site_moment.crystalaxis_z",
    ]
    for s in st.sites:
        if s.moment is None:
            continue
        vals = [
            _value(project, f"{phase}:{s.label}:{tag}", float(v), 4)
            for tag, v in zip(("mx", "my", "mz"), s.moment, strict=True)
        ]
        lines.append(f"{q(s.label)} " + " ".join(vals))
    return lines


def _restraint_loops(project: Project, phase: str) -> list[str]:
    """相のソフト拘束の表(cif_core の _restr_distance_* と _restr_angle_*)。無ければ空。

    対称操作の符号 n_klm の n は、この相のブロックの _space_group_symop_id と同じ番号。
    """
    q = gemmi.cif.quote
    mine = [r for r in project.restraints if r.phase == phase]
    if not mine:
        return []
    st = project.phases[phase].structure
    lines: list[str] = []
    distances = [r for r in mine if r.kind == "distance"]
    if distances:
        lines += [
            "loop_",
            "_restr_distance_atom_site_label_1",
            "_restr_distance_atom_site_label_2",
            "_restr_distance_site_symmetry_1",
            "_restr_distance_site_symmetry_2",
            "_restr_distance_target",
            "_restr_distance_target_weight_param",
            "_restr_distance_diff",
        ]
        for r in distances:
            a, b = r.atoms
            lines.append(
                f"{q(a.label)} {q(b.label)} {a.code()} {b.code()} {r.target:.4f} {r.sigma:g} "
                f"{r.value(st) - r.target:.4f}"
            )
    angles = [r for r in mine if r.kind == "angle"]
    if angles:
        lines += ["loop_"]
        lines += [f"_restr_angle_atom_site_label_{k}" for k in (1, 2, 3)]
        lines += [f"_restr_angle_site_symmetry_{k}" for k in (1, 2, 3)]
        lines += ["_restr_angle_target", "_restr_angle_target_weight_param", "_restr_angle_diff"]
        for r in angles:
            a, b, c = r.atoms
            lines.append(
                f"{q(a.label)} {q(b.label)} {q(c.label)} {a.code()} {b.code()} {c.code()} "
                f"{r.target:.2f} {r.sigma:g} {r.value(st) - r.target:.2f}"
            )
    return lines


def _background_text(h: HistogramEntry) -> str:
    bg = h.background
    if isinstance(bg, ChebyshevBackground):
        text = f"Chebyshev polynomial of the first kind, {len(bg.coefficients)} terms"
    elif isinstance(bg, InterpolatedBackground):
        text = "linear interpolation between fixed points"
    else:
        text = type(bg).__name__
    if h.humps:
        text += f", plus {len(h.humps)} Gaussian hump(s)"
    return text


def _profile_text(h: HistogramEntry) -> str:
    if h.is_tof:
        return (
            "back-to-back exponentials convoluted with a pseudo-Voigt (GSAS TOF profile function 3)"
        )
    return (
        "pseudo-Voigt of Thompson, Cox & Hastings (1987) with the axial-divergence "
        "asymmetry of Finger, Cox & Jephcoat (1994)"
    )


def _orientation_text(project: Project, hist: int) -> str:
    h = project.histograms[hist]
    parts: list[str] = []
    for name, pc in h.contributions.items():
        r_name = f"h{hist}:{name}:md_r"
        r = float(project.params[r_name].value) if r_name in project.params else 1.0
        refined = r_name in project.params and project.params[r_name].vary
        if refined or abs(r - 1.0) > 1e-9:
            axis = " ".join(str(v) for v in pc.march_dollase_axis)
            r_text = _value(project, r_name, r, 4)
            parts.append(f"{_ascii(name)}: March-Dollase, axis ({axis}), r = {r_text}")
        if pc.sh_order:
            parts.append(f"{_ascii(name)}: spherical harmonics, order {pc.sh_order}")
    return "; ".join(parts) if parts else "none"


def _pattern_block(project: Project, hist: int, ids: dict[str, str]) -> list[str]:
    h = project.histograms[hist]
    res = project.calculate(hist)
    rf = project.rfactors()[h.name]
    q = gemmi.cif.quote
    x = np.asarray(h.data.x, dtype=np.float64)
    y = np.asarray(h.data.y, dtype=np.float64)
    assert h.data.weight is not None
    mask = h.mask()
    w = np.where(mask, np.maximum(np.asarray(h.data.weight, dtype=np.float64), 0.0), 0.0)
    unit = "us" if h.is_tof else "deg"
    excluded = (
        "; ".join(f"{lo:.4f} to {hi:.4f} {unit}" for lo, hi in h.excluded) if h.excluded else "none"
    )
    lines = [
        "data_" + _block_name(project.name or "kaisetsu") + f"_pattern_{hist}",
        f"_pd_block_id {q(ids[f'hist:{hist}'])}",
        "_pd_calc_method 'Rietveld Refinement'",
        f"_diffrn_radiation_probe {'neutron' if h.is_neutron else 'x-ray'}",
    ]
    inst = h.instrument
    if isinstance(inst, CWInstrument):
        rad = inst.radiation
        rows = [(1, rad.wavelength, 1.0)]
        if rad.wavelength2 is not None and rad.ratio2 > 0.0:
            rows.append((2, rad.wavelength2, rad.ratio2))
        if rad.wavelength3 is not None and rad.ratio3 > 0.0:
            rows.append((len(rows) + 1, rad.wavelength3, rad.ratio3))
        lines += [
            "loop_",
            "_diffrn_radiation_wavelength_id",
            "_diffrn_radiation_wavelength",
            "_diffrn_radiation_wavelength_wt",
        ]
        lines += [f"{k} {wl:.6f} {wt:.4f}" for k, wl, wt in rows]
        lines += [
            "_pd_meas_scan_method step",
            f"_pd_meas_2theta_range_min {x.min():.5f}",
            f"_pd_meas_2theta_range_max {x.max():.5f}",
            f"_pd_proc_2theta_range_min {max(h.x_min, float(x.min())):.5f}",
            f"_pd_proc_2theta_range_max {min(h.x_max, float(x.max())):.5f}",
        ]
    else:
        lines += ["_pd_meas_scan_method tof"]
    lines += [
        f"_pd_meas_number_of_points {len(x)}",
        f"_pd_proc_number_of_points {int(np.count_nonzero(w > 0))}",
        f"_pd_proc_info_excluded_regions {q(excluded)}",
        f"_pd_proc_ls_background_function {q(_background_text(h))}",
        f"_pd_proc_ls_profile_function {q(_profile_text(h))}",
        f"_pd_proc_ls_pref_orient_corr {q(_orientation_text(project, hist))}",
        f"_pd_proc_ls_prof_R_factor {rf.rp:.5f}",
        f"_pd_proc_ls_prof_wR_factor {rf.rwp:.5f}",
        f"_pd_proc_ls_prof_wR_expected {rf.rexp:.5f}",
        f"_refine_ls_goodness_of_fit_all {rf.gof:.4f}",
    ]
    fractions = project.phase_fractions(hist)
    lines += ["loop_", "_pd_phase_block_id", "_pd_phase_mass_%"]
    for name in h.contributions:
        if name in fractions:
            wf, esd = fractions[name]
            mass = format_with_esd(100.0 * wf, None if esd is None else 100.0 * esd, 2)
        else:
            mass = "?"  # Le Bail / Pawley の相は重量分率を出せない
        lines.append(f"{q(ids[f'phase:{name}'])} {mass}")
    lines += [
        "loop_",
        "_pd_meas_time_of_flight" if h.is_tof else "_pd_meas_2theta_scan",
        "_pd_meas_intensity_total",
        "_pd_proc_ls_weight",
        "_pd_proc_intensity_bkg_calc",
        "_pd_calc_intensity_total",
    ]
    yb = np.asarray(res.y_background, dtype=np.float64)
    yc = np.asarray(res.y_calc, dtype=np.float64)
    for k in range(len(x)):
        lines.append(f"{x[k]:.6f} {y[k]:.8g} {w[k]:.6g} {yb[k]:.8g} {yc[k]:.8g}")
    lines += [
        "loop_",
        "_refln_index_h",
        "_refln_index_k",
        "_refln_index_l",
        "_refln_d_spacing",
        "_refln_F_squared_calc",
        "_refln_F_squared_meas",
        "_refln_observed_status",
        "_pd_refln_phase_id",
    ]
    for name in h.contributions:
        rep = project.reflection_report(hist, name)
        pid = q(ids[f"phase:{name}"])
        for k in range(len(rep.hkl)):
            hh, kk, ll = (int(v) for v in rep.hkl[k])
            seen = bool(rep.observed[k])
            meas = f"{rep.f2_obs[k]:.6g}" if seen else "?"
            lines.append(
                f"{hh} {kk} {ll} {rep.d[k]:.6f} {rep.f2_calc[k]:.6g} {meas} "
                f"{'o' if seen else '<'} {pid}"
            )
    return lines


def write_pdcif(project: Project, path: str | Path) -> Path:
    """精密化の結果(構造、パターン、計算値、条件)を pdCIF に書き出す。

    粉末回折のヒストグラムがあるプロジェクトで使う(PDF だけのプロジェクトは書けない)。

    Raises:
        ValueError: ヒストグラムか相が無い
    """
    from kaisetsu.i18n import tr

    if not project.histograms or not project.phases:
        raise ValueError(tr("pdCIF には粉末回折のヒストグラムと相が要ります"))
    project.params.evaluate_ties()
    project.params.apply_all()
    date = datetime.date.today().isoformat()
    base = f"{date}|{_block_name(project.name or 'kaisetsu')}|kaisetsu"
    ids = {"overall": f"{base}|overall"}
    for name in project.phases:
        ids[f"phase:{name}"] = f"{base}|phase_{_block_name(name)}"
    for i in range(len(project.histograms)):
        ids[f"hist:{i}"] = f"{base}|pattern_{i}"
    lines = _overall(project, date, ids)
    for name in project.phases:
        lines += ["", *_phase_block(project, name, ids)]
    for i in range(len(project.histograms)):
        lines += ["", *_pattern_block(project, i, ids)]
    out = Path(path)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


__all__ = ["write_pdcif"]
