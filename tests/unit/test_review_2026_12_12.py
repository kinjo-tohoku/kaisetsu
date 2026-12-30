"""コードレビュー(2026-12-12)で見つかった不具合の回帰テスト(計算の核)。

記録: docs/validation/review_2026-12-12.md。ID はその表のもの(C = Codex、RC = 精密化の核)。
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PowderData,
    Project,
    Radiation,
    SpaceGroup,
    Structure,
)
from kaisetsu.io.export import write_reflections_csv
from kaisetsu.io.project import clone_project, load_project, save_project
from kaisetsu.pattern.histogram import PowderData as _PowderData
from kaisetsu.pdf.calculator import PDFPhase, calculate_pdf
from kaisetsu.pdf.data import PDFData
from kaisetsu.refine.project import HistogramEntry
from kaisetsu.refine.recipe import pdf_recipe, standard_recipe

assert _PowderData is PowderData


def _ni(a: float = 3.524) -> Structure:
    return Structure(
        Lattice.cubic(a),
        SpaceGroup.from_symbol("Fm-3m"),
        [AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)],
        name="Ni",
    )


def _nickel(
    end: float = 60.0, w: float = 0.004, kb: bool = False, start: float = 20.0, ka2: bool = False
) -> tuple[Project, HistogramEntry]:
    """Ni(Cu Kα1、定数背景 10)の計算パターンをそのまま観測にしたプロジェクト。"""
    p = Project()
    p.add_phase(_ni(), name="Ni")
    x = np.linspace(start, end, round((end - start) * 100) + 1)
    rad = Radiation.characteristic("Cu", kalpha2=ka2 or kb, kbeta=kb, ratio3=0.02)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(rad, w=w),
        background=ChebyshevBackground([10.0], start, end),
    )
    h.data.y[:] = p.calculate().y_calc
    return p, h


def _oxide() -> Structure:
    return Structure(
        Lattice.orthorhombic(5, 6, 7),
        SpaceGroup.from_symbol("P1"),
        [
            AtomSite("Pb", "Pb", [0, 0, 0], u_iso=0.008),
            AtomSite("O1", "O", [0.32, 0.11, 0.2], u_iso=0.005),
            AtomSite("O2", "O", [0.4, 0.56, 0.23], u_iso=0.015),
        ],
        name="oxide",
    )


def _rutile_project() -> tuple[Project, HistogramEntry]:
    st = Structure(
        Lattice.tetragonal(4.594, 2.959),
        SpaceGroup.from_symbol("P 42/m n m"),
        [
            AtomSite("Ti", "Ti", [0, 0, 0], u_iso=0.006),
            AtomSite("O", "O", [0.305, 0.305, 0], u_iso=0.008),
        ],
        name="rutile",
    )
    p = Project()
    p.add_phase(st, name="rutile")
    x = np.linspace(20.0, 80.0, 3001)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.01),
        background=ChebyshevBackground([20.0], 20.0, 80.0),
    )
    h.data.y[:] = p.calculate().y_calc
    return p, h


# ----------------------------------------------------------------------
# C-01: R_Bragg / R_F は観測できた反射だけで集計する
# ----------------------------------------------------------------------
def test_rfactors_use_observed_reflections_only(tmp_path: Path) -> None:
    # 鋭いピーク(窓 ±1° 未満)、範囲 20〜75°。220(76.4°)は余白 2° の中にあり反射の表には
    # 入るが、窓がデータに届かない。以前は F²_obs = 0 として R_F の分子に入り、完全に合った
    # データで R_F = 36% になっていた
    p, _h = _nickel(75.0, w=0.0004)
    rep = p.reflection_report()
    assert p.rfactors()["total"].rwp < 1e-12
    assert list(rep.observed) == [True, True, False]
    assert rep.r_f < 1e-9 and rep.r_bragg < 1e-9
    out = write_reflections_csv(p, 0, tmp_path / "refl.csv")
    with out.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0][-1] == "observed" and all(len(r) == len(rows[0]) for r in rows)
    i_fo, i_io = rows[0].index("F2_obs"), rows[0].index("I_obs")
    assert [r[-1] for r in rows[1:]] == ["1", "1", "0"]
    assert rows[3][i_fo] == "" and rows[3][i_io] == ""  # 観測していない反射は空欄
    assert float(rows[1][i_fo]) == pytest.approx(float(rows[1][rows[0].index("F2_calc")]))

    # 除外領域の中の反射(111)は I_obs = I_calc のまま分母を増やして R_Bragg を薄めていた。
    # 残る 200 の正味強度を 2 倍にしたら R_Bragg = |2I − I| / 2I = 0.5 のはず(以前は 0.24)
    p, h = _nickel()
    h.set_excluded([(20.0, 50.0)])
    h.data.y[:] = 10.0 + 2.0 * (h.data.y - 10.0)
    rep = p.reflection_report()
    assert list(rep.observed) == [False, True]
    assert rep.r_bragg == pytest.approx(0.5, abs=1e-6)


# ----------------------------------------------------------------------
# C-06: 反射を作る範囲はいちばん短い / 長い波長で決める
# ----------------------------------------------------------------------
def test_kbeta_peak_of_reflection_beyond_range_is_calculated() -> None:
    # Ni 220: Kα1 は 76.4°(範囲 20〜70° + 余白 2° の外)だが Kβ は 67.9° で範囲の中
    p, h = _nickel(70.0, kb=True)
    d220 = 3.524 / np.sqrt(8.0)
    assert h.effective_d_min() < d220
    near = np.abs(h.data.x - 67.934) < 0.1
    assert p.calculate().y_bragg[near].max() > 100.0


def test_reflection_just_below_data_start_contributes() -> None:
    # データが 44.55° から始まる。Ni 111 の Kα1 は 44.49°(データの外)、Kα2 は 44.61°(中)。
    # 低角側にも余白を取らないと反射そのものが作られず、Kα2 のピークと Kα1 の裾が消える
    full, _ = _nickel(60.0, ka2=True)
    y_full = full.calculate()
    p, h = _nickel(60.0, ka2=True, start=44.55)
    res = p.calculate()
    assert len(res.peaks[0].hkl) == 2  # 111 と 200
    ka2 = np.abs(h.data.x - 44.61) < 0.03
    ref = np.interp(h.data.x[ka2], y_full.x, y_full.y_bragg)
    assert res.y_bragg[ka2].max() > 100.0
    assert np.allclose(res.y_bragg[ka2], ref, rtol=1e-6)
    # 観測できたかどうかは Kα1 の中心で決める(データの外なので R 因子には入れない)
    assert list(p.reflection_report().observed) == [False, True]


# ----------------------------------------------------------------------
# C-08 / C-09: Pawley
# ----------------------------------------------------------------------
def test_pawley_reflection_recovers_from_zero() -> None:
    p, h = _nickel()
    p.start_pawley("Ni")
    f2_true = p.calculate().peaks[0].f2.copy()
    h.set_excluded([(20.0, 50.0)])
    # 除外領域の中の 111 はデータが無いので解かず、前の値のまま(範囲外の反射と同じ扱い。以前は
    # 0 にして、除外を解いても戻らなかった)
    assert p.calculate().peaks[0].f2[0] == pytest.approx(f2_true[0])
    h.set_excluded([])
    res = p.calculate()
    assert np.allclose(res.peaks[0].f2, f2_true, rtol=1e-8)
    assert p.rfactors()["total"].rwp < 1e-9
    # データの中で強度 0 と解けた反射は表に下限を残し、データが戻れば解き直せる
    y0 = h.data.y.copy()
    near = np.abs(h.data.x - res.peaks[0].two_theta[0]) < 1.0
    h.data.y[near] = 10.0  # 111 のピークを消す
    p.calculate()
    floor = p.phases["Ni"].f2_tables[0][(1, 1, 1)]
    assert 0.0 < floor < 1e-6 * f2_true.max()
    h.data.y[:] = y0
    assert np.allclose(p.calculate().peaks[0].f2, f2_true, rtol=1e-6)


@pytest.mark.parametrize("reverse", [False, True])
def test_two_pawley_phases_are_solved_together(reverse: bool) -> None:
    # 格子定数が 0.1% 違う 2 相(ピークが重なる)。相ごとに順に解くと先の相が強度を取り切り、
    # 相の順序で解が変わっていた(1 回目の Rwp 7% と 14%)。同時に解けば 1 回で厳密に合う
    p, h = _nickel(w=0.02)
    p.add_phase(_ni(3.528), name="alloy")
    p.restore({"h0:Ni:scale": 2.0, "h0:alloy:scale": 1.5})
    h.data.y[:] = p.calculate().y_calc
    p.restore({"h0:Ni:scale": 1.0, "h0:alloy:scale": 1.0})
    if reverse:
        h.contributions = dict(reversed(list(h.contributions.items())))
    for name in h.contributions:
        p.start_pawley(name)
    old = {n: p.phases[n].f2_tables[0][(1, 1, 1)] for n in ("Ni", "alloy")}
    p.calculate()
    assert p.rfactors()["total"].rwp < 1e-8
    new = {n: p.phases[n].f2_tables[0][(1, 1, 1)] for n in ("Ni", "alloy")}
    assert new["Ni"] / old["Ni"] == pytest.approx(2.0, rel=1e-6)
    assert new["alloy"] / old["alloy"] == pytest.approx(1.5, rel=1e-6)
    # 相ごとの解(強度の配列)も相の反射数と同じ長さで残る
    for name in ("Ni", "alloy"):
        sol = p.phases[name].pawley_solutions[0]
        assert len(sol.intensity) == 2 and np.all(sol.intensity > 0)


# ----------------------------------------------------------------------
# C-05 / C-23 / C-24: PDF
# ----------------------------------------------------------------------
def test_pdf_particle_diameter_starts_from_finite_value() -> None:
    r = np.arange(0.02, 20.0, 0.02)
    st = _ni()
    truth = calculate_pdf(r, [PDFPhase(st, spdiameter=35.0)], qmax=25.0).g_calc
    p = Project()
    p.add_phase(st.copy(), name="Ni")
    p.add_pdf(PDFData(r, truth), qmax=25.0)
    recipe = pdf_recipe(coordinates=False, adp=False, delta2=False, qdamp=False, spdiameter=True)
    fit = recipe.run(p)[-1]
    # 0(バルク)の隣は「直径 0 の粒子」で G(r) が全部 0 になり、Rw = 100% のまま止まっていた
    assert fit.success
    assert p.params["g0:Ni:spdiameter"].value == pytest.approx(35.0, abs=0.01)
    assert p.rfactors()["g0"].rwp < 1e-6
    assert any("spdiameter" in line and "から始めます" in line for line in p.log)


def test_pdf_pair_weights_follow_radiation() -> None:
    r = np.arange(0.02, 20.0, 0.02)
    p = Project()
    mgo = Structure(
        Lattice.cubic(4.2),
        SpaceGroup.from_symbol("Fm-3m"),
        [
            AtomSite("Mg", "Mg", [0, 0, 0], u_iso=0.005),
            AtomSite("O", "O", [0.5, 0.5, 0.5], u_iso=0.008),
        ],
    )
    p.add_phase(mgo, name="MgO")
    g = p.add_pdf(PDFData(r, np.ones_like(r)), "xray")
    xray = p.calculate_pdf().g_calc
    g.radiation = "neutron"
    p.build_parameters()
    neutron = p.calculate_pdf().g_calc
    fresh = clone_project(p).calculate_pdf().g_calc
    assert np.max(np.abs(neutron - xray)) > 1.0  # 対の重みが変わる
    assert np.allclose(neutron, fresh, atol=1e-12)


def test_le_bail_does_not_lock_pdf_scale() -> None:
    p, _h = _nickel()
    r = np.arange(0.02, 20.0, 0.02)
    p.add_pdf(PDFData(r, calculate_pdf(r, [PDFPhase(_ni())], qmax=25.0).g_calc), qmax=25.0)
    p.vary("g0:Ni:scale")
    p.start_le_bail("Ni", update=False)
    # 固定するのは抽出強度に含まれる粉末側のスケールだけ
    assert p.params["h0:Ni:scale"].locked and not p.params["h0:Ni:scale"].is_free
    assert not p.params["g0:Ni:scale"].locked and p.params.free_names() == ["g0:Ni:scale"]
    p.build_parameters()
    assert p.params["h0:Ni:scale"].locked and not p.params["g0:Ni:scale"].locked


# ----------------------------------------------------------------------
# C-07 / RC-5: ヤコビアン
# ----------------------------------------------------------------------
def test_tie_from_occupancy_to_cell_is_differentiated_numerically() -> None:
    p = Project()
    st = Structure(
        Lattice.orthorhombic(4.0, 5.0, 6.0),
        SpaceGroup.from_symbol("P m m m"),
        [
            AtomSite("Fe", "Fe", [0, 0, 0], occupancy=0.5, u_iso=0.01),
            AtomSite("Ni", "Ni", [0, 0, 0], occupancy=0.5, u_iso=0.01),
        ],
    )
    p.add_phase(st, "mix")
    x = np.linspace(20.0, 60.0, 2001)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x)),
        CWInstrument(Radiation.neutron(1.5)),
        background=ChebyshevBackground([1.0], 20.0, 60.0),
    )
    # Vegard 則のように、格子定数を占有率に連動させる: a = 3.9 + 0.2 occ(Fe)
    p.tie("mix:cell:a", "mix:Fe:occ", 0.2, 3.9)
    p.vary("mix:Fe:occ")

    def residual(t: float) -> np.ndarray:
        p.params.set_vector([t])
        return p.residuals()

    h.data.y[:] = 1.0 - residual(0.51)
    base = residual(0.5)
    jac = p.jacobian(base)[:, 0]
    ref = (residual(0.5 + 1e-5) - residual(0.5 - 1e-5)) / 2e-5
    residual(0.5)
    # 以前は強度の変化だけの解析列になり、ピーク位置の変化(列の 99.99%)が欠けていた
    assert np.linalg.norm(jac - ref) < 0.05 * np.linalg.norm(ref)
    fit = p.refine()
    assert fit.success and fit.values[0] == pytest.approx(0.51, abs=1e-5)


def test_jacobian_restores_values_exactly() -> None:
    p, _h = _rutile_project()
    # 0.1 の倍数でない値にしておく((v + h) − h が v に戻らない例)
    p.params["rutile:O:x"].value = 0.3049871234567
    p.params["h0:inst:zero"].value = 0.0123456789
    p.params.evaluate_ties()
    p.params.apply_all()
    p.vary("rutile:O:x", "rutile:cell:a", "rutile:cell:c", "h0:inst:zero", "h0:inst:w",
           "h0:rutile:scale", "h0:bkg:0", "rutile:Ti:uiso")  # fmt: skip
    before = p.snapshot()
    base = p.residuals()
    p.jacobian(base)
    assert p.snapshot() == before  # ビット単位で同じ


# ----------------------------------------------------------------------
# RC-1: 微分が 0 の変数は動かさない
# ----------------------------------------------------------------------
def test_structure_parameters_of_le_bail_phase_are_left_alone() -> None:
    p, h = _rutile_project()
    rng = np.random.default_rng(1)
    h.data.y[:] = h.data.y + rng.normal(0.0, 1.0, len(h.data.y))
    p.vary("rutile:O:x", "rutile:Ti:uiso", "rutile:O:uiso", "h0:rutile:scale", "h0:bkg:0")
    p.refine()
    structural = ["rutile:O:x", "rutile:O:y", "rutile:Ti:uiso", "rutile:O:uiso"]
    before = {n: p.params[n].value for n in structural}
    # 相を Le Bail にしても構造パラメータのチェックは残る(GUI の相の設定と同じ)
    p.start_le_bail("rutile")
    p.vary("rutile:cell:a", "h0:inst:w")
    fit = p.refine()
    assert fit.success
    assert {n: p.params[n].value for n in structural} == before  # 1 ビットも動かない
    assert {"rutile:O:x", "rutile:Ti:uiso", "rutile:O:uiso"} <= set(fit.insensitive)
    assert "rutile:cell:a" not in fit.insensitive and p.params["rutile:cell:a"].esd
    # フラグは戻してある(外したのは精密化の間だけ)
    assert p.params["rutile:O:x"].vary and p.params["rutile:O:x"].esd == 0.0
    # Rietveld に戻しても構造は壊れていない(以前は O の x が 5.9 になり Rwp 138%)
    p.stop_extraction("rutile")
    assert p.rfactors()["total"].rwp < 0.02


def test_parameter_without_effect_does_not_stall_the_fit() -> None:
    # Bragg-Brentano では disp_x は何もしない。以前は入れただけで ±4.95 を往復して収束しなかった
    p, h = _rutile_project()
    rng = np.random.default_rng(2)
    h.data.y[:] = h.data.y + rng.normal(0.0, 1.0, len(h.data.y))
    p.params["h0:rutile:scale"].value = 0.9
    p.params.apply_all()
    p.vary("h0:rutile:scale", "h0:sample:disp_x")
    fit = p.refine()
    assert fit.success and fit.insensitive == ["h0:sample:disp_x"]
    assert p.params["h0:sample:disp_x"].value == 0.0
    assert p.params["h0:rutile:scale"].value == pytest.approx(1.0, abs=2e-3)
    # 動かせる変数が 1 つも無いときは何もせずに返る
    p.fix_all()
    p.vary("h0:sample:disp_x")
    fit = p.refine()
    assert fit.success and fit.insensitive == ["h0:sample:disp_x"]
    assert p.params["h0:sample:disp_x"].value == 0.0


# ----------------------------------------------------------------------
# C-19: S/L と H/L の内訳
# ----------------------------------------------------------------------
def test_axial_divergence_split_is_kept(tmp_path: Path) -> None:
    p, h = _nickel()
    inst = h.instrument
    assert isinstance(inst, CWInstrument)
    inst.s_l, inst.h_l = 0.03, 0.005
    p.build_parameters()
    y = p.calculate().y_calc
    p.params.apply_all()  # 精密化の開始や復元で必ず通る
    assert (inst.s_l, inst.h_l) == pytest.approx((0.03, 0.005), abs=1e-15)
    q = load_project(save_project(p, tmp_path / "fcj.kaisetsu.json"))
    qi = q.histograms[0].instrument
    assert isinstance(qi, CWInstrument)
    assert (qi.s_l, qi.h_l) == pytest.approx((0.03, 0.005), abs=1e-15)
    assert np.max(np.abs(q.calculate().y_calc - y)) < 1e-9 * y.max()
    # 和を動かすと比を保つ。等しい装置は従来どおり等分
    p.params["h0:inst:sh_l"].value = 0.07
    p.params.apply_all()
    assert (inst.s_l, inst.h_l) == pytest.approx((0.06, 0.01))
    even = CWInstrument(Radiation.xray(1.5406), s_l=0.02, h_l=0.02)
    even.sh_l = 0.05
    assert even.s_l == 0.025 and even.h_l == 0.025
    zero = CWInstrument(Radiation.xray(1.5406))
    zero.sh_l = 0.02
    assert zero.s_l == 0.01 and zero.h_l == 0.01


# ----------------------------------------------------------------------
# C-25 / C-26 / RC-6 / RC-7: パラメータの作り直しと状態
# ----------------------------------------------------------------------
def test_limits_survive_rebuild_and_reload(tmp_path: Path) -> None:
    p, _h = _nickel()
    p.add_phase(_oxide(), name="oxide")
    recipe = standard_recipe()
    step = next(s for s in recipe.steps if s.name == "変位パラメータ")
    assert step.prepare is not None
    step.prepare(p, step)  # 重原子が支配する相の軽原子 U を共通化(共通の U は 0 以上)
    assert p.params["oxide:O2:uiso"].tie is not None
    assert p.params["oxide:O1:uiso"].min == 0.0
    p.set_range(0, 20.0, 55.0)  # モデルを作り直す操作
    assert p.params["oxide:O2:uiso"].tie is not None
    assert p.params["oxide:O1:uiso"].min == 0.0  # 以前は既定の −0.05 に戻っていた
    q = load_project(save_project(p, tmp_path / "limit.kaisetsu.json"))
    q.set_range(0, 21.0, 54.0)
    assert q.params["oxide:O1:uiso"].min == 0.0
    # 個別の U(共通化していない)は既定のまま
    assert p.params["oxide:Pb:uiso"].min == pytest.approx(-0.05)
    # limit は狭めるだけ
    par = p.params["oxide:Pb:uiso"]
    par.limit(lower=-1.0, upper=0.5)
    assert par.min == pytest.approx(-0.05) and par.max == 0.5
    p.build_parameters()
    assert p.params["oxide:Pb:uiso"].max == 0.5


def test_restore_clears_esd_of_dependents() -> None:
    p, h = _nickel()
    h.data.y[:] = h.data.y + np.sin(2.0 * h.data.x)
    p.vary("Ni:cell:a")
    p.refine()
    assert all(p.params[f"Ni:cell:{n}"].esd for n in "abc")
    p.restore({"Ni:cell:a": 3.53})
    assert [p.params[f"Ni:cell:{n}"].esd for n in "abc"] == [None, None, None]
    assert p.params["Ni:cell:b"].value == 3.53 and p.last_fit is None


def test_results_are_dropped_when_intensity_source_changes() -> None:
    p, h = _nickel()
    h.data.y[:] = 10.0 + 2.0 * (h.data.y - 10.0)  # 構造モデルでは強度が半分しか出ない
    rietveld = p.rfactors()["total"].rwp
    assert rietveld > 0.3
    p.start_le_bail("Ni")
    assert p.rfactors()["total"].rwp < 1e-6
    p.stop_extraction("Ni")
    assert p.rfactors()["total"].rwp == pytest.approx(rietveld)  # 以前は Le Bail の値のまま
    p.start_pawley("Ni")
    assert p.rfactors()["total"].rwp < 1e-6
    p.stop_extraction("Ni")
    p.le_bail_update()  # Le Bail 相が無ければ何もしないが、結果は捨てても同じ値になる
    assert p.rfactors()["total"].rwp == pytest.approx(rietveld)


def test_tie_writes_dependent_value_to_model() -> None:
    p, _h = _nickel()
    p.add_phase(_oxide(), name="oxide")
    st = p.phases["oxide"].structure
    before = p.rfactors()["total"].rwp
    p.tie("oxide:O2:uiso", "oxide:O1:uiso", 5.0)
    assert p.params["oxide:O2:uiso"].value == pytest.approx(0.025)
    assert st.site("O2").u_iso == pytest.approx(0.025)  # 表だけでなくモデルにも入る
    assert p.rfactors()["total"].rwp != before  # 計算し直している


def test_rebuild_clears_last_fit_and_new_background_terms_follow_flags() -> None:
    p, h = _nickel()
    h.data.y[:] = h.data.y + np.sin(2.0 * h.data.x)
    p.vary("h0:bkg:*", "h0:Ni:scale")
    p.refine()
    assert p.last_fit is not None
    p.reset_background(0, n_terms=4, estimate=False)
    assert p.last_fit is None  # 作り直す前のパラメータ集合の記録は残さない
    assert [p.params[f"h0:bkg:{k}"].vary for k in range(4)] == [True] * 4
    # 一部だけ動かしていたなら、増やした項は固定のまま(勝手に増やさない)
    p.fix("h0:bkg:3")
    p.reset_background(0, n_terms=6, estimate=False)
    assert [p.params[f"h0:bkg:{k}"].vary for k in range(6)] == [True] * 3 + [False] * 3


def test_tiny_negative_u_is_not_reported() -> None:
    p, _h = _nickel()
    p.params["Ni:Ni1:uiso"].value = -2e-5
    p.params.apply_all()
    assert not any("が負" in n for n in p.diagnostics())
    p.params["Ni:Ni1:uiso"].value = -1e-3
    p.params.apply_all()
    notes = [n for n in p.diagnostics() if "が負" in n]
    assert len(notes) == 1 and "-0.0010" in notes[0]


# ----------------------------------------------------------------------
# GM-3: Ctrl+Z は Kα2 の比とハンプも戻す
# ----------------------------------------------------------------------
def test_undo_restores_the_split_of_the_asymmetry_after_it_was_set_to_zero() -> None:
    """S/L ≠ H/L の装置で SH/L を 0 にしたあとで値を戻すと、S/L と H/L の比も元に戻る。

    以前は和が 0 になった時点で比が失われ、戻したあとの S/L と H/L が半分ずつになった。
    """
    from dataclasses import asdict

    from kaisetsu.refine.undo import UndoState

    p, h = _nickel()
    inst = h.instrument
    assert isinstance(inst, CWInstrument)
    inst.s_l, inst.h_l = 0.035, 0.005
    p.build_parameters()
    before = UndoState.capture(p)
    p.params["h0:inst:sh_l"].value = 0.0
    p.params.apply_all()
    assert (inst.s_l, inst.h_l) == (0.0, 0.0)
    before.restore(p)
    assert (inst.s_l, inst.h_l) == (pytest.approx(0.035), pytest.approx(0.005))
    assert set(asdict(inst)) == set(asdict(CWInstrument(inst.radiation)))  # 保存する値は増えない


def test_undo_state_restores_kalpha2_ratio_and_humps() -> None:
    from dataclasses import replace

    from kaisetsu.refine.undo import UndoState

    p, h = _nickel(ka2=True)
    p.add_hump(0, 40.0, 8.0, 50.0)
    before = UndoState.capture(p)
    y0 = p.calculate(0).y_calc.copy()
    # 標準手順がしうる変更: Kα2 を外す、ハンプを足す、値を動かす
    assert isinstance(h.instrument, CWInstrument)
    h.instrument.radiation = replace(h.instrument.radiation, ratio2=0.0)
    p.add_hump(0, 30.0, 6.0, 20.0)
    p.params["h0:hump0:height"].value = 80.0
    p.params["Ni:cell:a"].value = 3.53
    p.params.apply_all()
    after = UndoState.capture(p)
    before.restore(p)
    assert h.instrument.radiation.ratio2 == 0.5 and len(h.humps) == 1
    assert "h0:hump1:center" not in p.params
    assert np.allclose(p.calculate(0).y_calc, y0)
    # もう一度(やり直し)で戻す前の状態に
    after.restore(p)
    assert h.instrument.radiation.ratio2 == 0.0 and len(h.humps) == 2
    assert p.params["h0:hump0:height"].value == 80.0 and p.params["Ni:cell:a"].value == 3.53


# ----------------------------------------------------------------------
# GD(未解決だった件): Pawley で中心が範囲外の反射を解かない
# ----------------------------------------------------------------------
def test_pawley_leaves_reflections_outside_the_range_alone() -> None:
    """裾だけ見える反射(Ni 220 は 76.37°、データは 76.2° まで)の強度は決まらないので解かない。

    以前は範囲の端の余分な強度をその反射が吸い、|F|² が暴走した(後で Le Bail に切り替えると
    Rwp が 4 万 %)。
    """
    p, h = _nickel(end=76.2)
    h.data.y[-15:] += 50.0  # 端に余分な強度
    p.start_pawley("Ni")
    res = p.calculate(0)
    tbl = res.peaks[0]
    k = int(np.argmax(tbl.two_theta))
    assert tbl.two_theta[k] > 76.2
    table = p.phases["Ni"].f2_tables[0]
    key = tuple(int(v) for v in tbl.hkl[k])
    first = (1, 1, 1) if (1, 1, 1) in table else next(iter(table))
    assert table[key] < 10 * table[first]
    assert not np.isfinite(p.pawley_report(0, "Ni").sigma[k])
