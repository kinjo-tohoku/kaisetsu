"""自動の手順と点検(格子定数の走査、幅の点検、残差の点検、Le Bail 自動解析)のレビュー 2026-12-16。

RB-3: 走査を ±3% に広げたら、各軸の走査とログの刻みもその範囲のものにする
RB-4: 幅の点検は除外領域の内側を見ない
RB-5: 残差の点検は Kα2・Kβ の線の位置を知っている(未同定にしない、d はその線の波長で)
RB-6: Pawley の相があっても、走査のあとに |F|² の表が試した格子の値で残らない
RB-8: Le Bail 自動解析も、点数が少なすぎるファイルを通常の読み込みと同じく断る
RB-9: Le Bail 自動解析も、CIF の名前を相の名前に使える形に直す
RB-12: 走査のあと構造の格子が今の値と合っている、値を変えた格子定数の古い esd を残さない
CR-1: 従属側の占有率が範囲の外のまま保存したプロジェクトも開ける
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    CWInstrument,
    Lattice,
    Project,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
)
from kaisetsu.io.project import (
    clone_project,
    load_project,
    save_project,
    structure_from_dict,
    structure_to_dict,
)
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.refine import cell_scan
from kaisetsu.refine.cell_scan import CELL_SCAN_WIDE_SPAN, scan_all_cells, scan_cell, scan_step
from kaisetsu.refine.lattice import _load_structures, refine_lattice, refine_lattice_batch
from kaisetsu.refine.project import safe_phase_name
from kaisetsu.refine.residual import (
    ResidualFeatures,
    find_residual_features,
    observed_d_spacing,
    unexplained_peak_rows,
)
from kaisetsu.refine.width_check import n_penalty_rows, width_penalty, width_violations

ROOT = Path(__file__).resolve().parents[2]
LAB6_CIF = ROOT / "data" / "public" / "lab6" / "LaB6_COD1000055.cif"
PBSO4_CIF = ROOT / "data" / "public" / "pbso4" / "PbSO4-Wyckoff.cif"
#: 実験室級の幅(FWHM 約 0.1°)
LAB = {"u": 0.004, "v": -0.002, "w": 0.003, "x": 0.02, "y": 0.02}


def _cu(**widths: float) -> CWInstrument:
    return CWInstrument(Radiation.xray(1.54056, 1.5444, 0.5), **(widths or LAB))


def _synthetic(
    cif: Path, x: np.ndarray, *, peak: float = 20000.0, bkg: float = 50.0, seed: int = 1
) -> PowderData:
    """CIF の構造のままの合成パターン(Poisson 雑音つき)。"""
    sim = Project("sim")
    sim.add_phase(Structure.from_cif(str(cif)).copy(), name="P")
    sim.add_histogram(PowderData(x, np.ones_like(x)), _cu(), SampleGeometry(), n_background=2)
    sim.build_parameters()
    yb = sim.calculate(0).y_bragg
    y_true = peak * yb / yb.max() + bkg
    return PowderData(x, np.random.default_rng(seed).poisson(y_true).astype(np.float64))


def _project(cif: Path, data: PowderData, factors: dict[str, float] | None = None) -> Project:
    """合成データに、格子定数を factors 倍にずらした構造を付けたプロジェクト(相の名前は P)。"""
    proj = Project("fit")
    proj.add_phase(Structure.from_cif(str(cif)).copy(), name="P")
    proj.add_histogram(data, _cu(), SampleGeometry(), n_background=6)
    proj.build_parameters()
    for nm, f in (factors or {}).items():
        proj.params[f"P:cell:{nm}"].value *= f
    proj.params.evaluate_ties()
    proj.params.apply_all()
    return proj


# ----------------------------------------------------------------------
# RB-3
# ----------------------------------------------------------------------
def test_axis_scan_uses_the_widened_span() -> None:
    """a が +2%、b が −2% の斜方晶。等方の ±1% に谷が無く ±3% に広げたあと、各軸も ±1.5% で振る。

    以前は各軸が ±0.5% のままで、3 周しても a, b が 0.4% ずつ残った。
    """
    true = Structure.from_cif(str(PBSO4_CIF)).lattice
    data = _synthetic(PBSO4_CIF, np.arange(15.0, 80.0, 0.03))
    proj = _project(PBSO4_CIF, data, {"a": 1.02, "b": 0.98})
    r = scan_cell(proj, "P")
    assert r.adopted and "±3.0%" in r.message
    for nm, ref in (("a", true.a), ("b", true.b), ("c", true.c)):
        assert abs(proj.params[f"P:cell:{nm}"].value / ref - 1.0) < 1.5e-3, nm
    assert r.rwp_after < 0.5 * r.rwp_before


def test_log_step_is_the_one_of_the_widened_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    """点数の上限に掛かると ±3% の刻みは ±1% より粗い。ログと結果は実際に使った刻みを書く。"""
    monkeypatch.setattr(cell_scan, "CELL_SCAN_MAX_POINTS", 101)
    data = _synthetic(LAB6_CIF, np.arange(20.0, 100.0, 0.02))
    proj = _project(LAB6_CIF, data, {"a": 1.02})
    narrow, _ = scan_step(proj)
    wide, _ = scan_step(proj, CELL_SCAN_WIDE_SPAN)
    assert wide > 1.5 * narrow
    r = scan_cell(proj, "P")
    assert "±3.0%" in r.message
    assert r.step == pytest.approx(wide)
    assert f"刻み {100 * wide:.3f}%" in r.message


# ----------------------------------------------------------------------
# RB-6
# ----------------------------------------------------------------------
def test_scan_leaves_pawley_tables_as_they_were() -> None:
    """Pawley の相は走査の各点で強度を解き直す。終わったら表を走査前の状態に戻す。

    以前は最後に試した格子(+1% や +3%)で解いた値が残り、元の格子ではフィット範囲の外に
    中心がある反射(解き直されない)の |F|² が、試した格子での値のままになった。
    """
    # 79.87° の反射(222)はフィット範囲(〜79.5°)のすぐ外。格子を広げると範囲に入ってくる
    data = _synthetic(LAB6_CIF, np.arange(20.0, 79.5, 0.02))
    proj = _project(LAB6_CIF, data)
    proj.start_pawley("P")
    proj.build_parameters()
    proj.calculate(0)
    ph = proj.phases["P"]
    before = dict(ph.f2_tables[0])
    r = scan_cell(proj, "P")
    assert not r.adopted  # 初期値が正しいので格子は変えない
    after = ph.f2_tables[0]
    assert set(after) == set(before)
    for hkl, f2 in before.items():
        assert after[hkl] == pytest.approx(f2, rel=1e-6), hkl
    # 次の計算で解き直されない範囲外の反射も、走査前の値のまま
    proj.calculate(0)
    assert ph.f2_tables[0][(2, 2, 2)] == pytest.approx(before[(2, 2, 2)], rel=1e-6)


# ----------------------------------------------------------------------
# RB-12
# ----------------------------------------------------------------------
def test_scan_syncs_structure_lattice_and_drops_stale_esd() -> None:
    data = _synthetic(LAB6_CIF, np.arange(20.0, 100.0, 0.02))
    proj = _project(LAB6_CIF, data)
    proj.vary("h0:bkg:*", "h0:P:scale", "P:cell:a")
    proj.refine(max_cycles=6)
    assert proj.params["P:cell:a"].esd is not None
    scale_esd = proj.params["h0:P:scale"].esd
    assert scale_esd is not None
    # 収束した格子から 0.6% ずらして走査だけを走らせる
    a_true = proj.params["P:cell:a"].value
    proj.params["P:cell:a"].value = a_true * 1.006
    proj.params.evaluate_ties()
    proj.params.apply_all()
    results = scan_all_cells(proj)
    assert results[0].adopted
    a_now = proj.params["P:cell:a"].value
    assert abs(a_now / a_true - 1.0) < 1e-3
    # 構造の格子は今のパラメータの値(以前は最後に試した格子のまま要約に出た)
    lat = proj.phases["P"].structure.lattice
    assert lat.a == pytest.approx(a_now, rel=1e-12)
    assert lat.b == pytest.approx(a_now, rel=1e-12)
    phase_line = next(line for line in proj.summary().splitlines() if "P m -3 m" in line)
    assert f"a={a_now:.5f}" in phase_line
    # 値を変えた格子定数(拘束で連動する b, c も)の esd は消す。動かしていないものは残す
    for nm in ("a", "b", "c"):
        assert proj.params[f"P:cell:{nm}"].esd is None, nm
    assert proj.params["h0:P:scale"].esd == scale_esd


def test_scan_without_adoption_keeps_esd_and_lattice() -> None:
    data = _synthetic(LAB6_CIF, np.arange(20.0, 100.0, 0.02))
    proj = _project(LAB6_CIF, data)
    proj.vary("h0:bkg:*", "h0:P:scale", "P:cell:a")
    proj.refine(max_cycles=6)
    a, esd = proj.params["P:cell:a"].value, proj.params["P:cell:a"].esd
    r = scan_cell(proj, "P")
    assert not r.adopted
    assert proj.params["P:cell:a"].value == a and proj.params["P:cell:a"].esd == esd
    assert proj.phases["P"].structure.lattice.a == pytest.approx(a, rel=1e-12)


# ----------------------------------------------------------------------
# RB-4
# ----------------------------------------------------------------------
def _dip_between(lo_deg: float, hi_deg: float, u: float = 0.5) -> tuple[float, float, float]:
    """Γ_G² = U tan²θ + V tanθ + W が 2θ = lo〜hi の間だけ負になる U, V, W。"""
    t1, t2 = np.tan(np.radians(lo_deg / 2.0)), np.tan(np.radians(hi_deg / 2.0))
    return u, float(-u * (t1 + t2)), float(u * t1 * t2)


def test_width_check_skips_excluded_regions() -> None:
    """除外領域の内側だけで幅が負になるときは、違反にも罰則にもしない。"""
    x = np.arange(20.0, 80.0, 0.02)
    proj = _project(LAB6_CIF, PowderData(x, np.full_like(x, 100.0)))
    h = proj.histograms[0]
    inst = h.instrument
    assert isinstance(inst, CWInstrument)
    inst.u, inst.v, inst.w = _dip_between(41.0, 43.0)
    # 除外していなければ見つける
    v = width_violations(proj)
    assert [w.kind for w in v] == ["gauss"] and 40.9 < v[0].lo < v[0].hi < 43.1
    assert width_penalty(proj).max() > 0.0
    # 負の範囲を覆って除外すると、使う点のどこでも幅は正
    h.set_excluded([(40.5, 43.5)])
    assert width_violations(proj) == []
    pen = width_penalty(proj)
    assert len(pen) == n_penalty_rows(proj) and np.all(pen == 0.0)
    assert not any("Γ_G²" in note for note in proj.diagnostics())
    # 一部だけ除外したときは、残った側を知らせる
    h.set_excluded([(40.5, 42.0)])
    v = width_violations(proj)
    assert len(v) == 1 and 42.0 < v[0].lo < v[0].hi < 43.1


# ----------------------------------------------------------------------
# RB-5
# ----------------------------------------------------------------------
L1, L2, L3 = 1.54056, 1.5444, 1.39222
KA12 = Radiation.xray(L1, L2, 0.5)
Extra = Callable[[np.ndarray, Project], np.ndarray]


def _residual_project(
    true: Radiation, model: Radiation, extra: Extra | None = None
) -> tuple[Project, ResidualFeatures]:
    """放射線 true で作った LaB6 の合成データを、放射線 model のモデル(背景とスケールだけ
    合わせる)で見たプロジェクトと、その残差の点検結果。extra は真のパターンに足す強度。"""
    st = Structure.from_cif(str(LAB6_CIF))
    x = np.arange(20.0, 140.0, 0.02)
    sim = Project("sim")
    sim.add_phase(st.copy(), name="P")
    sim.add_histogram(
        PowderData(x, np.ones_like(x)), CWInstrument(true, **LAB), SampleGeometry(), n_background=2
    )
    sim.build_parameters()
    yb = sim.calculate(0).y_bragg
    gain = 5000.0 / yb.max()
    y_true = gain * yb + 30.0
    if extra is not None:
        y_true = y_true + gain * extra(x, sim)
    proj = Project("fit")
    proj.add_phase(st.copy(), name="P")
    proj.add_histogram(
        PowderData(x, np.random.default_rng(3).poisson(y_true).astype(np.float64)),
        CWInstrument(model, **LAB),
        SampleGeometry(),
        n_background=3,
    )
    proj.build_parameters()
    proj.vary("h0:bkg:*", "h0:P:scale")
    proj.refine(max_cycles=8)
    return proj, find_residual_features(proj, 0)


def _reflection_d(proj: Project, two_theta: float) -> float:
    """Kα1 の位置が two_theta にいちばん近い計算反射の d。"""
    pk = proj.calculate(0).peaks[0]
    return float(pk.d[int(np.argmin(np.abs(pk.two_theta - two_theta)))])


@pytest.mark.parametrize("model", [Radiation.xray(L1), replace(KA12, ratio2=0.0)])
def test_kalpha2_missing_from_the_model_is_not_an_unindexed_peak(model: Radiation) -> None:
    """Kα1 + Kα2 のデータを Kα1 だけのモデルで見る(線種の選び間違い、Kα2 なしの誤採用)。

    以前は Kα2 の残差が 9 本とも「相の反射で説明できないピーク」になり、除外の候補に出ていた。
    """
    proj, feats = _residual_project(KA12, model)
    assert len(feats.peaks) >= 5
    assert feats.unindexed == []
    for p in feats.peaks:
        assert p.line == "Kα2" and not p.line_modeled
        # 近い反射は親の反射(Kα1 の位置。残差の山より低角)、d はその反射の d(Kα2 の波長で計算)
        assert p.nearest_reflection is not None and p.nearest_reflection < p.position
        assert p.d == pytest.approx(_reflection_d(proj, p.nearest_reflection), rel=1e-3)
    notes = feats.notes()
    assert not any("説明できないピーク" in n for n in notes)
    assert any("Kα2 線の位置" in n and "入っていない" in n for n in notes)
    # 一覧では強度の不一致の側(第二相を探す対象ではない)
    assert {r["kind"] for r in unexplained_peak_rows([feats])} == {"misfit"}
    assert unexplained_peak_rows([feats], include_misfit=False) == []


def test_kalpha2_ratio_too_small_is_reported_as_the_line() -> None:
    _, feats = _residual_project(KA12, replace(KA12, ratio2=0.3))
    assert feats.peaks and feats.unindexed == []
    assert all(p.line == "Kα2" and p.line_modeled for p in feats.peaks)
    assert any("Kα2 線の強度比" in n for n in feats.notes())


def test_kbeta_missing_from_the_model_is_not_an_unindexed_peak() -> None:
    """Kβ が残ったデータ(フィルタが弱い)を Kβ なしのモデルで見る。"""
    proj, feats = _residual_project(Radiation.xray(L1, L2, 0.5, L3, 0.1), KA12)
    assert feats.peaks and feats.unindexed == []
    for p in feats.peaks:
        assert p.line == "Kβ" and not p.line_modeled
        # Kβ は親の反射より低角に出る。d は Kβ の波長で計算した親の反射の d
        assert p.nearest_reflection is not None and p.nearest_reflection > p.position + 1.0
        assert p.d == pytest.approx(_reflection_d(proj, p.nearest_reflection), rel=1e-3)
    assert any("Kβ 線の位置" in n for n in feats.notes())


def test_kalpha2_of_a_misfit_reflection_is_a_misfit() -> None:
    """強度の合わない反射は、Kα1 と Kα2 の両方の位置に残差が残る(高角では 2 本に分かれる)。

    以前は Kα2 の側が「相の反射で説明できないピーク」になり、d 値も Kα1 の波長で出ていた。
    """
    position: list[float] = []

    def extra(x: np.ndarray, sim: Project) -> np.ndarray:
        pk = sim.calculate(0).peaks[0]
        sel = np.where((pk.two_theta > 95.0) & (pk.two_theta < 125.0))[0]
        k = int(sel[int(np.argmax(pk.intensity_total[sel]))])
        position.append(float(pk.two_theta[k]))
        i0, i1 = pk.windows()[k]
        out = np.zeros_like(x)
        out[i0:i1] += 1.8 * pk.contributions[k]  # その反射だけ 2.8 倍
        return out

    proj, _ = _residual_project(KA12, KA12, extra)
    # 高角の反射は弱い(最強の 5%)ので、高さのしきい値を下げて Kα2 の側の残差まで拾う
    feats = find_residual_features(proj, 0, min_fraction=0.02)
    tt1 = position[0]
    d = _reflection_d(proj, tt1)
    tt2 = 2.0 * np.degrees(np.arcsin(L2 / (2.0 * d)))
    assert tt2 - tt1 > 3.0 * feats.fwhm  # 2 本に分かれている
    at_ka2 = [p for p in feats.peaks if abs(p.position - tt2) < 0.05]
    assert len(at_ka2) == 1
    p = at_ka2[0]
    assert not p.unindexed and p.line == ""
    # 近い反射はその反射の Kα1 の位置、d は Kα2 の波長で計算した値(= その反射の d)
    assert p.nearest_reflection == pytest.approx(tt1, abs=1e-6)
    assert p.d == pytest.approx(d, rel=2e-4)
    assert feats.unindexed == []


def test_impurity_peak_stays_unindexed_with_kalpha1_d() -> None:
    def extra(x: np.ndarray, sim: Project) -> np.ndarray:
        top = float(sim.calculate(0).y_bragg.max())
        s = 0.15 / 2.3548
        return np.asarray(0.12 * top * np.exp(-0.5 * ((x - 101.0) / s) ** 2))

    _, feats = _residual_project(KA12, KA12, extra)
    assert len(feats.unindexed) == 1
    p = feats.unindexed[0]
    assert abs(p.position - 101.0) < 0.05 and p.line == ""
    assert p.d == pytest.approx(L1 / (2.0 * np.sin(np.radians(p.position / 2.0))), rel=1e-9)


def test_observed_d_spacing_takes_the_wavelength_of_the_line() -> None:
    proj, _ = _residual_project(KA12, KA12)
    h = proj.histograms[0]
    pos = np.array([40.0, 100.0])
    d1 = observed_d_spacing(h, pos)
    d2 = observed_d_spacing(h, pos, L2)
    assert np.allclose(d2 / d1, L2 / L1, rtol=1e-12)


# ----------------------------------------------------------------------
# RB-8, RB-9(Le Bail 自動解析)
# ----------------------------------------------------------------------
def _lab6_file(path: Path, x: np.ndarray) -> Path:
    d = _synthetic(LAB6_CIF, x)
    np.savetxt(path, np.column_stack([d.x, d.y]), fmt="%.4f %.1f")
    return path


def test_refine_lattice_rejects_a_file_with_too_few_points(tmp_path: Path) -> None:
    """形式を読み違えた数十点のファイルは、通常の読み込みと同じ説明で失敗にする。

    以前は 20 点でも背景と格子定数を「精密化」して、成功として格子定数を返した。
    """
    path = _lab6_file(tmp_path / "short.xy", np.arange(29.0, 31.0, 0.1))
    res = refine_lattice(path, [LAB6_CIF], _cu(), SampleGeometry())
    assert not res.ok and res.cells == []
    assert "点しかありません" in res.message and "short.xy" in res.message
    batch = refine_lattice_batch([path], [LAB6_CIF], _cu(), SampleGeometry())
    assert [r.ok for r in batch.results] == [False]


def test_load_structures_makes_usable_phase_names() -> None:
    st = Structure.from_cif(str(LAB6_CIF))
    names = ["h0", "bkg", "La[B6]*", "a:b", "h0", ""]
    loaded = _load_structures([st] * len(names), names)
    got = [name for name, _ in loaded]
    # 空の名前は CIF の名前(無ければ phase6)。それも使える形になっている
    assert got[:5] == ["phase_h0", "phase_bkg", "La_B6__", "a_b", "phase_h0_2"]
    assert got[5] == safe_phase_name(st.name or "phase6")
    proj = Project("names")
    for name, s in loaded:
        proj.add_phase(s.copy(), name=name)  # 以前は h0 と bkg、La[B6]* で ValueError


def test_refine_lattice_accepts_a_cif_named_like_a_reserved_word(tmp_path: Path) -> None:
    """CIF のブロック名が h0 のような予約語でも、Le Bail 自動解析は相の名前を直して進める。"""
    st = Structure.from_cif(str(LAB6_CIF))
    st.name = "h0"
    data = _synthetic(LAB6_CIF, np.arange(20.0, 80.0, 0.02))
    res = refine_lattice(data, [st], _cu(), SampleGeometry(), widths="none", try_no_kalpha2=False)
    assert res.ok, res.message
    assert [c.phase for c in res.cells] == ["phase_h0"]
    assert res.cells[0].values["a"] == pytest.approx(st.lattice.a, abs=2e-3)


# ----------------------------------------------------------------------
# CR-1
# ----------------------------------------------------------------------
def _mixed_site_project() -> Project:
    """同じ座標に Fe / Ni / Co の 3 種が入った構造(占有率の和 1)。従属側は Co。"""
    sites = [
        AtomSite(f"{sp}1", sp, [0, 0, 0], occupancy=o, u_iso=0.005)
        for sp, o in (("Fe", 0.4), ("Ni", 0.4), ("Co", 0.2))
    ]
    st = Structure(Lattice.cubic(2.87), SpaceGroup.from_symbol("I m -3 m"), sites)
    x = np.arange(30.0, 90.0, 0.05)
    proj = Project("mix")
    proj.add_phase(st, name="A")
    proj.add_histogram(PowderData(x, np.full_like(x, 100.0)), _cu(), SampleGeometry())
    proj.build_parameters()
    return proj


def test_project_with_out_of_range_dependent_occupancy_can_be_reopened(tmp_path: Path) -> None:
    """3 種以上の混合サイトでは、主側 2 つが大きくなると従属側の占有率が負になる(上下限では
    守れない)。その状態で保存したプロジェクトも開けて、値はそのまま、診断が範囲外を知らせる。"""
    proj = _mixed_site_project()
    proj.params["A:Fe1:occ"].value = 0.9
    proj.params["A:Ni1:occ"].value = 0.9
    proj.params.evaluate_ties()
    proj.params.apply_all()
    assert proj.phases["A"].structure.sites[2].occupancy == pytest.approx(-0.8)
    path = save_project(proj, tmp_path / "mix.kaisetsu")
    back = load_project(path)  # 以前は ValueError(占有率は 0〜1 で指定してください)
    assert [s.occupancy for s in back.phases["A"].structure.sites] == pytest.approx(
        [0.9, 0.9, -0.8]
    )
    assert back.params["A:Co1:occ"].value == pytest.approx(-0.8)
    assert any("A:Co1:occ" in n and "占有率の範囲" in n for n in back.diagnostics())
    # 複製(逐次精密化や自動探索が使う)も同じ経路
    copy = clone_project(proj)
    assert copy.phases["A"].structure.sites[2].occupancy == pytest.approx(-0.8)
    # 構造の複製も、入力の検査をやり直さずにそのまま写す(以前は ValueError)
    st = proj.phases["A"].structure.copy()
    assert st.sites[2].occupancy == pytest.approx(-0.8)
    assert st.sites[2] is not proj.phases["A"].structure.sites[2]
    assert st.sites[2].position is not proj.phases["A"].structure.sites[2].position


def test_atom_site_still_rejects_an_out_of_range_occupancy_on_input() -> None:
    with pytest.raises(ValueError, match="占有率は 0〜1"):
        AtomSite("Co1", "Co", [0, 0, 0], occupancy=-0.8)


def test_structure_from_dict_still_rejects_a_non_numeric_occupancy() -> None:
    d = structure_to_dict(_mixed_site_project().phases["A"].structure)
    d["sites"][0]["occupancy"] = float("nan")
    with pytest.raises(ValueError, match="占有率が数値になっていません"):
        structure_from_dict(d)
