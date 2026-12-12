"""コードレビュー(2026-10-18、v0.1.15 への指摘)で採用した修正の回帰テスト(コア側)。

記録: docs/validation/review_2026-10-18.md
"""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PhaseContribution,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
    calculate_pattern,
)
from kaisetsu.crystal.cif import read_structure
from kaisetsu.crystal.lattice import CrystalSystem
from kaisetsu.errors import InvalidLatticeError, PatternSizeError
from kaisetsu.io.project import project_from_dict, project_to_dict
from kaisetsu.io.readers.gsas import read_gsas
from kaisetsu.io.readers.xy import parse_xy_text
from kaisetsu.pdf.data import PDFData, read_pdf_data
from kaisetsu.pdf.transform import TransformSettings, transform
from kaisetsu.refine import cell_scan as cell_scan_mod
from kaisetsu.refine.cell_scan import _scan_1d
from kaisetsu.refine.lattice import refine_lattice_batch
from kaisetsu.refine.lsq import refine_least_squares
from kaisetsu.refine.parameters import Parameter, ParameterSet
from kaisetsu.refine.pawley import _stable_inverse
from kaisetsu.refine.recipe import Recipe

ROOT = Path(__file__).resolve().parents[2]
_INST = dict(w=0.004, s_l=0.01, h_l=0.01, polarization=0.7)


def _ni_structure(a: float = 4.0) -> Structure:
    return Structure(
        Lattice.cubic(a),
        SpaceGroup.from_symbol("P m -3 m"),
        [AtomSite("Ni", "Ni", [0, 0, 0], u_iso=0.006)],
    )


def _ni_project(x: np.ndarray, y: np.ndarray) -> Project:
    inst = CWInstrument(Radiation.xray(1.5406), **_INST)
    proj = Project("ni")
    proj.add_phase(_ni_structure(), name="Ni")
    proj.add_histogram(PowderData(x, y), inst, SampleGeometry(), n_background=2)
    proj.phase_contribution(0, "Ni").scale = 40.0
    proj.build_parameters()
    return proj


# ---------------------------------------------------------------- H1
def test_gsas_const_scan_ending_exactly_at_180_deg_is_not_tof(tmp_path: Path) -> None:
    # 0〜180°、18001 点、刻み 1 centidegree(本体は 10 点だけ。x は BANK 行から決まる)
    body = "".join(f"{1:2d}{100:6d}" for _ in range(10))
    p = tmp_path / "wide.gsa"
    p.write_text(
        "title\nBANK 1 18001 1801 CONST 0.0 1.0 0 0 STD\n" + body + "\n", encoding="latin-1"
    )
    d = read_gsas(p)
    assert d.metadata["xunit"] == "two_theta_deg"  # 以前は tof_us(x が 100 倍)
    assert d.x[0] == pytest.approx(0.0) and d.x[1] == pytest.approx(0.01)
    # 本物の TOF(CONST、μs。2000 μs から 20 μs 刻みで 5000 点)は今までどおり TOF
    q = tmp_path / "tof.gsa"
    q.write_text(
        "title\nBANK 1 5000 500 CONST 2000.0 20.0 0 0 STD\n" + body + "\n", encoding="latin-1"
    )
    assert read_gsas(q).metadata["xunit"] == "tof_us"


# ---------------------------------------------------------------- H2
def test_cell_edit_survives_build_parameters() -> None:
    x = np.arange(20.0, 80.0, 0.05)
    proj = _ni_project(x, np.full_like(x, 100.0))
    p = proj.params["Ni:cell:a"]
    p.value = 4.05
    p.apply()
    assert proj.phases["Ni"].structure.lattice.a == pytest.approx(4.0)  # まだ同期前
    proj.reset_background(0, 3)  # build_parameters() が走る(以前はここで 4.0 に戻った)
    assert proj.params["Ni:cell:a"].value == pytest.approx(4.05)
    assert proj.phases["Ni"].structure.lattice.a == pytest.approx(4.05)


# ---------------------------------------------------------------- H3
def _mixed_site_project(occ: tuple[float, ...]) -> Project:
    species = ("Fe", "Ni", "Co")[: len(occ)]
    sites = [
        AtomSite(f"{sp}1", sp, [0, 0, 0], occupancy=o, u_iso=0.005)
        for sp, o in zip(species, occ, strict=True)
    ]
    st = Structure(Lattice.cubic(2.87), SpaceGroup.from_symbol("I m -3 m"), sites)
    x = np.arange(30.0, 90.0, 0.05)
    proj = Project("mix")
    proj.add_phase(st, name="A")
    proj.add_histogram(
        PowderData(x, np.full_like(x, 100.0)),
        CWInstrument(Radiation.xray(1.5406), **_INST),
        SampleGeometry(),
        n_background=2,
    )
    proj.build_parameters()
    return proj


def test_mixed_site_master_bounds_keep_dependent_occupancy_in_range() -> None:
    proj = _mixed_site_project((0.25, 0.25))
    m = proj.params["A:Fe1:occ"]
    d = proj.params["A:Ni1:occ"]
    assert d.tie is not None
    assert (m.min, m.max) == pytest.approx((0.0, 0.5))
    m.value = m.max
    proj.params.evaluate_ties()
    proj.params.apply_all()
    assert d.value == pytest.approx(0.0)  # 以前は主側の上限が 1 で、従属側が -0.5 になった
    assert proj.phases["A"].structure.sites[1].occupancy == pytest.approx(0.0)
    # 和が 1 を超える CIF(0.7 + 0.6)では従属側が 1 を超えないよう下限が付く
    m2 = _mixed_site_project((0.7, 0.6)).params["A:Fe1:occ"]
    assert (m2.min, m2.max) == pytest.approx((0.3, 1.0))


def test_mixed_site_three_species_out_of_range_is_diagnosed() -> None:
    proj = _mixed_site_project((0.4, 0.4, 0.2))
    proj.params["A:Fe1:occ"].value = 0.9
    proj.params["A:Ni1:occ"].value = 0.9
    proj.params.evaluate_ties()
    proj.params.apply_all()
    assert proj.params["A:Co1:occ"].value < 0.0
    assert any("A:Co1:occ" in n and "占有率の範囲" in n for n in proj.diagnostics())


# ---------------------------------------------------------------- M1
def test_lattice_validation_raises_invalid_lattice_error() -> None:
    assert issubclass(InvalidLatticeError, ValueError)
    with pytest.raises(InvalidLatticeError):
        Lattice(5.0, 5.0, 5.0, 130.0, 130.0, 130.0)
    with pytest.raises(InvalidLatticeError):
        Lattice(-1.0, 5.0, 5.0)


def test_least_squares_treats_invalid_lattice_as_bad_trial_point() -> None:
    ps = ParameterSet([Parameter("x", 0.0, vary=True, min=-5.0, max=5.0, step=1e-3)])
    raised = {"n": 0}

    def residual() -> np.ndarray:
        x = ps["x"].value
        if x > 1.0:
            raised["n"] += 1
            raise InvalidLatticeError("体積が正になりません")
        return np.full(20, math.exp(x) - math.exp(0.9))

    fit = refine_least_squares(ps, residual, max_cycles=50)
    assert raised["n"] >= 1  # 最初の Gauss-Newton 歩で x ≈ 1.46 を試して例外になる
    assert fit.success and ps["x"].value == pytest.approx(0.9, abs=1e-6)


# ---------------------------------------------------------------- M2
def test_scan_1d_restores_cell_when_rwp_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.arange(20.0, 80.0, 0.05)
    proj = _ni_project(x, np.full_like(x, 100.0))
    p = proj.params["Ni:cell:a"]
    calls = {"n": 0}

    def boom(project: Project, frozen: object = None) -> float:
        calls["n"] += 1
        if calls["n"] == 5:
            raise PatternSizeError("too big")
        return 0.3

    monkeypatch.setattr(cell_scan_mod, "analytic_rwp", boom)
    with pytest.raises(PatternSizeError):
        _scan_1d(proj, [p], 0.005, 6)
    assert p.value == pytest.approx(4.0)  # 以前は -1% の倍率のまま残った
    proj.phases["Ni"].sync()
    assert proj.phases["Ni"].structure.lattice.a == pytest.approx(4.0)


# ---------------------------------------------------------------- M3
def test_recipe_run_calls_step_started_for_every_step() -> None:
    x = np.arange(20.0, 80.0, 0.05)
    inst = CWInstrument(Radiation.xray(1.5406), **_INST)
    truth = calculate_pattern(
        x,
        [PhaseContribution(_ni_structure(), scale=40.0)],
        inst,
        SampleGeometry(),
        ChebyshevBackground([50.0, 0.0], 20.0, 80.0),
    )
    proj = _ni_project(x, truth.y_calc)
    rcp = Recipe("t")
    rcp.add("背景", ["h0:bkg:*"], max_cycles=2)
    rcp.add("スケール", ["h0:Ni:scale"], max_cycles=2)
    started: list[str] = []
    rcp.run(proj, step_started=lambda s: started.append(s.name))
    assert started == ["背景", "スケール"]


# ---------------------------------------------------------------- M4
def test_results_are_invalidated_when_model_changes() -> None:
    x = np.arange(20.0, 80.0, 0.05)
    proj = _ni_project(x, np.full_like(x, 100.0))
    proj.add_histogram(
        PowderData(x, np.full_like(x, 120.0)),
        proj.histograms[0].instrument,
        SampleGeometry(),
        n_background=2,
    )
    proj.calculate(0)
    proj.calculate(1)
    assert all(h.result is not None for h in proj.histograms)
    proj.reset_background(1, 4)  # build_parameters() を伴うモデルの変更
    assert all(h.result is None for h in proj.histograms)
    proj.calculate(0)
    proj.calculate(1)
    proj.restore({"h0:Ni:scale": 80.0})  # 値の復元でも捨てる
    assert all(h.result is None for h in proj.histograms)
    rwp_fresh = proj.rfactors()["total"].rwp  # result が無いので計算し直す
    proj.calculate(0)
    proj.calculate(1)
    assert proj.rfactors()["total"].rwp == pytest.approx(rwp_fresh)


# ---------------------------------------------------------------- M5
def test_start_le_bail_skips_histograms_without_the_phase() -> None:
    x = np.arange(20.0, 80.0, 0.05)
    proj = _ni_project(x, np.full_like(x, 100.0))
    proj.add_phase(_ni_structure(3.6), name="B")
    proj.add_histogram(
        PowderData(x, np.full_like(x, 100.0)),
        proj.histograms[0].instrument,
        SampleGeometry(),
        n_background=2,
        phases=["Ni"],
    )
    proj.start_le_bail("B")  # 以前は KeyError: 'B'
    assert set(proj.phases["B"].f2_tables) == {0}
    proj.calculate(1)


# ---------------------------------------------------------------- M6
def test_set_esd_uses_covariance_between_masters() -> None:
    ps = ParameterSet(
        [Parameter("a", 1.0, vary=True), Parameter("b", 1.0, vary=True), Parameter("s", 2.0)]
    )
    ps.tie("s", ["a", "b"], [1.0, 1.0], 0.0)
    ps.set_esd([1.0, 1.0])
    assert ps["s"].esd == pytest.approx(math.sqrt(2.0))  # 共分散なし: 対角だけ
    ps.set_esd([1.0, 1.0], [[1.0, -0.9], [-0.9, 1.0]])
    assert ps["s"].esd == pytest.approx(math.sqrt(0.2))  # c^T C c = 1 + 1 - 1.8
    ps.tie("s", ["a", "b"], [1.0, -1.0], 0.0)
    ps.set_esd([1.0, 1.0], [[1.0, -0.9], [-0.9, 1.0]])
    assert ps["s"].esd == pytest.approx(math.sqrt(3.8))  # 差なら負の相関で大きくなる
    ps.set_esd([1.0, 1.0], np.eye(3))  # 形が合わなければ対角だけに戻る
    assert ps["s"].esd == pytest.approx(math.sqrt(2.0))


# ---------------------------------------------------------------- その他: 相の名前
def test_add_phase_rejects_reserved_and_glob_names() -> None:
    bad_names = ("bkg", "h0", "g1", "hump", "hump2", "inst", "sample", "total")
    bad_names += ("Ni*", "a?b", "x[1]", " ")
    for bad in bad_names:
        proj = Project("n")
        with pytest.raises(ValueError, match="相の名前"):
            proj.add_phase(_ni_structure(), name=bad)
    proj = Project("ok")
    proj.add_phase(_ni_structure(), name="h0a")  # 予約語そのものだけを弾く
    proj.add_phase(_ni_structure(), name="LaB6")


# ---------------------------------------------------------------- その他: PDF の範囲
def test_add_pdf_rejects_reversed_r_range() -> None:
    r = np.arange(0.01, 20.0, 0.01)
    data = PDFData(r, np.zeros_like(r), None, name="g")
    proj = Project("p")
    proj.add_phase(_ni_structure(), name="Ni")
    with pytest.raises(ValueError, match="r_max は r_min より"):
        proj.add_pdf(data, r_min=15.0, r_max=5.0)
    assert proj.pdf_datasets == []


# ---------------------------------------------------------------- その他: 変換の Q 範囲
def test_transform_rejects_qmax_below_qmin() -> None:
    q = np.linspace(0.1, 10.0, 500)
    i = 1.0 + 0.1 * np.sin(q)
    with pytest.raises(ValueError, match="Q_min"):
        transform(q, i, TransformSettings(composition="Ni", qmin=2.0, qmax=1.5, qmaxinst=10.0))


# ---------------------------------------------------------------- その他: 行末コメント
def test_parse_xy_text_keeps_rows_with_trailing_comment() -> None:
    rows = ["# header", "2theta intensity", "10.00 100 # first point"]
    rows += [f"{10.0 + 0.02 * k:.2f} {100 + k}" for k in range(1, 60)]
    rows.append("11.20 99 5 extra words")
    d = parse_xy_text("\n".join(rows) + "\n", "t")
    assert len(d.x) == 61  # 以前は '#' を float にしようとして先頭の行を捨てていた
    assert d.y[0] == 100 and d.x[-1] == pytest.approx(11.20)


# ---------------------------------------------------------------- その他: PDF の短い行(再現せず)
def test_read_pdf_data_tolerates_a_short_row(tmp_path: Path) -> None:
    lines = ["# test"] + [f"{0.01 * k:.2f} {math.sin(0.01 * k):.4f}" for k in range(1, 50)]
    lines.insert(10, "0.5")  # 1 列だけの行(ブロックの区切りとして扱う。IndexError にはならない)
    p = tmp_path / "x.gr"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    d = read_pdf_data(p)
    assert len(d.r) >= 39


# ---------------------------------------------------------------- その他: CIF の占有率 > 1
def test_cif_occupancy_above_one_is_clamped_with_a_warning(tmp_path: Path) -> None:
    cif = (
        "data_test\n_cell_length_a 4.0\n_cell_length_b 4.0\n_cell_length_c 4.0\n"
        "_cell_angle_alpha 90\n_cell_angle_beta 90\n_cell_angle_gamma 90\n"
        "_symmetry_space_group_name_H-M 'P 1'\nloop_\n_atom_site_label\n_atom_site_type_symbol\n"
        "_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n_atom_site_occupancy\n"
        "Si1 Si 0 0 0 1.2\n"
    )
    p = tmp_path / "occ.cif"
    p.write_text(cif, encoding="utf-8")
    notes: list[str] = []
    st = read_structure(p, warnings=notes)
    assert st.sites[0].occupancy == pytest.approx(1.0)
    assert any("1 を超えている" in n for n in notes)


# ---------------------------------------------------------------- その他: f2_default の保存
def test_f2_default_round_trips_through_project_dict() -> None:
    x = np.arange(20.0, 80.0, 0.05)
    proj = _ni_project(x, np.full_like(x, 100.0))
    proj.phase_contribution(0, "Ni").f2_default = 3.5
    proj2 = project_from_dict(project_to_dict(proj))
    assert proj2.phase_contribution(0, "Ni").f2_default == pytest.approx(3.5)


# ---------------------------------------------------------------- その他: Pawley の共分散
def test_stable_inverse_handles_near_singular_matrix() -> None:
    assert np.allclose(_stable_inverse(np.diag([4.0, 0.25])), np.diag([0.25, 4.0]))
    near = np.array([[1.0, 1.0 - 1e-15], [1.0 - 1e-15, 1.0]])
    inv = _stable_inverse(near)
    assert np.all(np.isfinite(inv)) and np.allclose(inv, inv.T)
    assert np.abs(inv).max() < 10.0  # 特異方向を捨てる(np.linalg.inv は 1e15 の桁を返す)
    assert np.all(np.linalg.eigvalsh(inv) >= -1e-9)
    z = _stable_inverse(np.array([[0.0, 0.0], [0.0, 2.0]]))
    assert z[0, 0] == 0.0 and z[1, 1] == pytest.approx(0.5)


# ---------------------------------------------------------------- その他: 三方晶の判定
def test_constrained_trigonal_accepts_rounded_gamma() -> None:
    lat = Lattice(4.0, 4.0, 13.0, 90.0, 90.0, 119.999).constrained(CrystalSystem.TRIGONAL)
    assert lat.gamma == pytest.approx(120.0) and lat.c == pytest.approx(13.0)


# ---------------------------------------------------------------- その他: 一括処理の中止
def test_refine_lattice_batch_stops_when_cancelled() -> None:
    batch = refine_lattice_batch(
        ["nonexistent.xy"],
        [_ni_structure()],
        CWInstrument(Radiation.xray(1.5406), **_INST),
        cancel=lambda: True,
    )
    assert batch.results == []


# ---------------------------------------------------------------- その他: h5py
def test_h5py_is_not_a_dependency() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert not any(d.startswith("h5py") for d in cfg["project"]["dependencies"])
