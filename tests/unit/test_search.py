"""じっくり自動探索(`kaisetsu.refine.search`、ROADMAP Phase 8)。

採否の判定(Hamilton の比検定を有効データ数で)、評価の問題の一覧、手の当て方、説明(改善の多い
反射、配向の向きを特定できないときの注意)、探索の通し(合成 LaB6: 選択配向のあるデータでは配向を
採って r を取り戻し、無いデータでは何も採らない。実データの LaB6: 表面粗さ a のあと配向より b を
採る)。
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import CWInstrument, Project, Radiation, SampleGeometry, Structure
from kaisetsu.crystal import AtomSite, Lattice, SpaceGroup
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.pdf.data import PDFData
from kaisetsu.profile.background import ChebyshevBackground
from kaisetsu.refine.search import Assessment, Issue, Move, apply_move, assess, judge, propose
from kaisetsu.refine.search.criteria import f_critical, reduction
from kaisetsu.refine.search.engine import _adopt, auto_search
from kaisetsu.refine.search.moves import recheck_moves

ROOT = Path(__file__).resolve().parents[2]
LAB6_CIF = ROOT / "data" / "public" / "lab6" / "LaB6_COD1000055.cif"
LAB = {"u": 0.004, "v": -0.002, "w": 0.003, "x": 0.02, "y": 0.02}


def _a(
    ssq: float, n_free: int, *, n: int = 10000, dw: float = 2.0, hard: tuple[str, ...] = ()
) -> Assessment:
    issues = [Issue("neg_adp", t, True, f"{t} が負") for t in hard]
    return Assessment(ssq=ssq, n_obs=n, n_free=n_free, rwp=0.1, durbin_watson=dw, issues=issues)


# ---------------------------------------------------------------- 採否
def test_effective_number_of_observations() -> None:
    assert _a(1.0, 1, dw=2.0).n_eff == pytest.approx(10000)
    # ρ = 0.9(d = 0.2): n (1 − ρ)/(1 + ρ) = n / 19
    assert _a(1.0, 1, dw=0.2).n_eff == pytest.approx(10000 * 0.1 / 1.9)
    assert _a(1.0, 1, dw=3.0).rho == 0.0  # 負の相関は 0 に丸める


def test_f_critical() -> None:
    assert f_critical(1, 1000) == pytest.approx(6.66, abs=0.02)
    assert f_critical(3, 100) == pytest.approx(3.98, abs=0.02)


def test_adding_parameters_needs_a_significant_gain() -> None:
    # 残差が強く相関(d = 0.1、ρ = 0.95)した 2000 点: 有効データ数 51、1 変数に要る改善は約 18%
    before = _a(1000.0, 10, n=2000, dw=0.1)
    assert not judge(before, _a(900.0, 11, n=2000, dw=0.1)).accepted  # 11% 減は足りない
    assert judge(before, _a(800.0, 11, n=2000, dw=0.1)).accepted  # 25% 減
    # 相関の無い残差なら検定の閾値は 0.3% で、実用上の下限 3% が効く
    assert judge(_a(1000.0, 10, n=2000), _a(900.0, 11, n=2000)).accepted
    v = judge(_a(1000.0, 10), _a(985.0, 11))  # 1.5% 減: 有意だが実用上の下限に届かない
    assert not v.accepted and "実用上の下限" in v.reason
    assert not judge(_a(1000.0, 10), _a(950.0, 12)).accepted  # 2 変数で 5.3%(下限 6%)


def test_reasons_report_the_reduction_relative_to_the_residual_before() -> None:
    """理由の「残差 x% 減」は前の残差に対する減り。

    検定に使う比 (前 − 後)/後 のまま出すと、大きく良くなったときに 100% を超える。
    """
    v = judge(_a(1000.0, 10), _a(300.0, 11))  # Rwp でいえば 7.8 → 4.3% ほどの大きな改善
    assert v.accepted and v.gain == pytest.approx(7 / 3)  # 採否に使う比は変えない
    assert "残差 70.00% 減" in v.reason
    assert "必要 2.91%" in v.reason  # 基準の 3% も同じ換算(0.03 / 1.03)
    v = judge(_a(1000.0, 10), _a(985.0, 11))
    assert not v.accepted and "残差の減少 +1.50%" in v.reason
    v = judge(_a(1000.0, 11), _a(1010.0, 10), drop=True)
    assert "残差の増加 +1.00%" in v.reason
    assert reduction(0.0) == 0.0 and reduction(1.0) == pytest.approx(0.5)


def test_new_implausible_values_are_rejected_even_if_better() -> None:
    v = judge(_a(1000.0, 10), _a(500.0, 11, hard=("L:B1:uiso",)))
    assert not v.accepted and v.new_problems and "あり得ない" in v.reason


def test_removing_parameters_needs_a_resolved_problem() -> None:
    before = _a(1000.0, 10, dw=0.2, hard=("L:B1:uiso",))
    v = judge(before, _a(1002.0, 9, dw=0.2))  # 悪化 0.2%(有意でない)、問題が 1 つ解けた
    assert v.accepted and v.resolved == 1
    assert not judge(_a(1000.0, 10), _a(1001.0, 9)).accepted  # 解ける問題が無い
    assert not judge(before, _a(1200.0, 9, dw=0.2)).accepted  # 有意に悪くなる


def test_dropping_an_adopted_move_uses_the_threshold_for_adding_it() -> None:
    before = _a(1000.0, 11)
    # 1% 悪化: 今その変数を足すなら要る 3%(実用上の下限)に届かないのでやめる。問題は解けなくてよい
    v = judge(before, _a(1010.0, 10), drop=True)
    assert v.accepted and "やめても" in v.reason
    assert not judge(before, _a(1100.0, 10), drop=True).accepted  # 10% 悪化
    # 固定の手(drop でない)は問題が解けないと採らない
    assert not judge(before, _a(1010.0, 10)).accepted


def test_undetermined_blocks_only_newly_freed_parameters() -> None:
    def a(ssq: float, free: set[str], undetermined: tuple[str, ...] = ()) -> Assessment:
        issues = [Issue("undetermined", t, True, f"{t} が決まらない") for t in undetermined]
        return Assessment(ssq, 10000, len(free), 0.1, 2.0, issues, frozenset(free))

    before = a(1000.0, {"h0:inst:v", "L:cell:a"})
    # 前から動かしていた V が境目を越えただけなら止めない(残った問題として次の評価で扱う)
    v = judge(before, a(900.0, {"h0:inst:v", "L:cell:a", "h0:L:md_r"}, ("h0:inst:v",)))
    assert v.accepted
    # 新しく動かした変数が決まらないのは止める
    v = judge(before, a(900.0, {"h0:inst:v", "L:cell:a", "h0:L:md_r"}, ("h0:L:md_r",)))
    assert not v.accepted and "md_r" in v.reason


def test_choose_prefers_the_earlier_candidate_on_a_near_tie() -> None:
    from kaisetsu.refine.search.criteria import Verdict
    from kaisetsu.refine.search.engine import _choose, _Trial

    def t(key: str, ssq: float, resolved: int = 0) -> _Trial:
        return _Trial(Move("po", (key,)), None, _a(ssq, 11), Verdict(True, "", resolved, 0.1), 0.0)

    first, second = t("001", 1003.0), t("100", 1000.0)
    assert _choose([first, second]) is first  # 0.3% 差は僅差: 先に並んだ (001)
    assert _choose([t("001", 1010.0), second]) is second  # 1% 差なら小さい方
    assert _choose([second, t("x", 1100.0, resolved=1)]).verdict.resolved == 1  # 問題が解ける方


def test_po_axes_for_uniaxial_systems() -> None:
    from kaisetsu.crystal.lattice import CrystalSystem
    from kaisetsu.refine.search.moves import PO_AXES

    # 六方晶・三方晶の面内の軸は (001) とほぼ同じモデルになるので (001) だけ
    assert PO_AXES[CrystalSystem.HEXAGONAL] == ((0, 0, 1),)
    assert PO_AXES[CrystalSystem.TRIGONAL] == ((0, 0, 1),)
    assert PO_AXES[CrystalSystem.TETRAGONAL][0] == (0, 0, 1)


def test_same_size_move_needs_a_real_improvement() -> None:
    assert judge(_a(1000.0, 10), _a(990.0, 10)).accepted
    assert not judge(_a(1000.0, 10), _a(999.9, 10)).accepted


def _exact(n_free: int, *, ssq: float = 0.0, hard: tuple[str, ...] = ()) -> Assessment:
    """残差が 0(ssq を渡せば、丸めの誤差だけが残ったもの)の評価。"""
    return dataclasses.replace(_a(ssq, n_free, hard=hard), rwp=0.0 if ssq == 0.0 else 1e-14)


def test_judge_when_the_residual_before_is_exactly_zero() -> None:
    """雑音の無い計算データでは残差がちょうど 0 になる。割り算で落ちず、改善とも失敗ともしない。"""
    before = _exact(10)
    # 変数を足す: 完全一致のままでも、改善ではないので採らない
    v = judge(before, _exact(11))
    assert not v.accepted and v.gain == 0.0 and "改善が足りない(残差の減少 +0.00%" in v.reason
    assert not judge(before, _a(5.0, 11)).accepted
    # 変数の数が同じ
    v = judge(before, _exact(10))
    assert not v.accepted and v.gain == 0.0 and "良くならない" in v.reason
    assert judge(_exact(10, hard=("L:B:uiso",)), _exact(10)).accepted  # 問題が解けた
    assert not judge(before, _a(5.0, 10)).accepted
    # 変数を減らす: 完全一致のままなら増加 0、そうでなければ無限大
    for after in (_exact(9), _exact(9, ssq=1e-20)):
        v = judge(before, after, drop=True)
        assert v.accepted and "残差の増加 +0.00%" in v.reason
        assert judge(_exact(10, hard=("L:B:uiso",)), after).accepted
    for drop, before_drop in ((True, before), (False, _exact(10, hard=("L:B:uiso",)))):
        v = judge(before_drop, _a(5.0, 9), drop=drop)
        assert not v.accepted and "悪くなる" in v.reason and "nan" not in v.reason
    # あり得ない値が出たら、残差によらず採らない
    v = judge(before, _exact(11, hard=("L:B:uiso",)))
    assert not v.accepted and v.new_problems and v.gain == 0.0


def test_judge_when_the_residual_becomes_exactly_zero() -> None:
    """残差が 0 になった手は「計算が壊れた」ではなく、いちばん良い改善。"""
    before = _a(1000.0, 10)
    for n_free in (11, 10):
        v = judge(before, _exact(n_free))
        assert v.accepted and v.gain == float("inf") and "残差 100.00% 減" in v.reason
    v = judge(before, _exact(9), drop=True)
    assert v.accepted and "残差の増加 -100.00%" in v.reason
    assert judge(_a(1000.0, 10, hard=("L:B:uiso",)), _exact(9)).accepted
    # 前の残差も丸めの誤差だけなら、0 になっても改善とは数えない
    v = judge(_exact(10, ssq=1e-20), _exact(11))
    assert not v.accepted and v.gain == 0.0
    assert reduction(float("inf")) == 1.0


def test_judge_does_not_compare_two_perfect_fits() -> None:
    """完全一致どうしは、残っている丸めの誤差の大小を比べない。"""
    before = dataclasses.replace(_a(4e-13, 10), rwp=2e-8)
    for ssq, rwp in ((1e-14, 3e-9), (9e-13, 3e-8)):  # 小さくても大きくても
        after = dataclasses.replace(_a(ssq, 11), rwp=rwp)
        v = judge(before, after)
        assert not v.accepted and v.gain == 0.0
        v = judge(after, before, drop=True)
        assert v.accepted and "残差の増加 +0.00%" in v.reason
    assert not judge(before, _a(5.0, 9), drop=True).accepted


def test_a_loss_exactly_at_the_threshold_is_still_rejected() -> None:
    """3% ちょうどの悪化は「届かない」に入らない。

    割合を (後 − 前) / 前 で計算し直すと 0.029999999999999995 になり、丸めの差だけで採る側に変わる。
    """
    v = judge(_a(253.11, 11), _a(260.7033, 10), drop=True)
    assert not v.accepted and "やめると悪くなる(残差の増加 +3.00%" in v.reason
    assert judge(_a(253.11, 11), _a(260.70, 10), drop=True).accepted  # わずかに下回れば採る


@pytest.mark.parametrize("broken", [float("nan"), float("inf"), -1.0])
def test_judge_still_rejects_a_residual_that_is_not_a_number(broken: float) -> None:
    for before, after in ((1000.0, broken), (broken, 1000.0), (broken, 0.0), (0.0, broken)):
        for n_free in (9, 10, 11):
            v = judge(_a(before, 10), _a(after, n_free))
            assert not v.accepted and "計算が壊れた" in v.reason and np.isnan(v.gain)


def test_assessment_counts_the_pdf_that_is_refined_together() -> None:
    """粉末と PDF を一緒に解くプロジェクトでは、比べる残差も両方の和(最小二乗が減らす量)。

    以前は粉末だけを数えていたので、値を固定した走査が、PDF の合わなくなる点を「残差が最小」とした。
    """
    site = AtomSite("Ni", "Ni", [0, 0, 0], u_iso=0.005)
    nickel = Structure(Lattice.cubic(3.53), SpaceGroup.from_symbol("Fm-3m"), [site], name="Ni")
    proj = Project("joint")
    proj.add_phase(nickel, name="Ni")
    x = np.arange(30.0, 90.0, 0.05)
    proj.add_histogram(
        PowderData(x, 100.0 + 5.0 * np.sin(x)),
        CWInstrument(Radiation.characteristic("Cu"), w=0.01),
        n_background=2,
    )
    powder_only = assess(proj)
    r = np.arange(0.5, 12.0, 0.02)
    proj.add_pdf(PDFData(r, np.sin(r), np.full_like(r, 0.05)), "xray", qmax=25.0, r_max=11.0)
    joint, residuals = assess(proj), proj.residuals()
    assert joint.ssq == pytest.approx(float(residuals @ residuals))
    assert joint.n_obs == proj.n_fit_points() == len(residuals) > powder_only.n_obs
    assert joint.ssq > powder_only.ssq > 0.0


# ---------------------------------------------------------------- 合成データ
def _synthetic(*, po_r: float = 1.0, seed: int = 5) -> PowderData:
    sim = Project("sim")
    sim.add_phase(Structure.from_cif(str(LAB6_CIF)), name="L")
    x = np.arange(20.0, 110.0, 0.02)
    sim.add_histogram(
        PowderData(x, np.ones_like(x)),
        CWInstrument(Radiation.xray(1.54056, 1.5444, 0.5), **LAB),
        SampleGeometry(),
        n_background=2,
    )
    sim.build_parameters()
    pc = sim.histograms[0].contributions["L"]
    pc.march_dollase_axis = (1, 0, 0)
    sim.params["h0:L:md_r"].value = po_r
    sim.params.apply_all()
    y_peaks = sim.calculate(0).y_bragg
    y_true = 5000.0 * y_peaks / y_peaks.max() + 200.0 + 0.5 * x
    return PowderData(x, np.random.default_rng(seed).poisson(y_true).astype(np.float64))


def _project(data: PowderData) -> Project:
    proj = Project("fit")
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)), name="L")
    proj.add_histogram(
        data, CWInstrument(Radiation.xray(1.54056, 1.5444, 0.5), **LAB), SampleGeometry(),
        n_background=6,
    )  # fmt: skip
    return proj


def _refined(data: PowderData) -> Project:
    proj = _project(data)
    proj.vary("h0:bkg:*", "h0:L:scale", "L:cell:a", "h0:inst:zero", "h0:inst:w")
    proj.refine(max_cycles=20)
    return proj


def test_assess_lists_problems_and_residual_statistics() -> None:
    proj = _refined(_synthetic())
    a = assess(proj)
    assert a.n_free == len(proj.params.free()) and a.n_obs == len(proj.histograms[0].data.x)
    assert 1.5 < a.durbin_watson < 2.5  # 正しいモデル + ポアソン雑音: 残差は相関しない
    assert a.rwp == pytest.approx(proj.rfactors()["total"].rwp)
    assert not [i for i in a.issues if i.hard]
    proj.params["L:B:uiso"].value = -0.01  # 負の U を作る
    proj.params.apply_all()
    proj.invalidate_results()
    assert ("neg_adp", "L:B:uiso") in assess(proj).hard_keys


def test_propose_and_apply_moves() -> None:
    proj = _refined(_synthetic())
    moves = propose(proj, assess(proj))
    keys = {m.key for m in moves}
    # 立方晶の配向の軸の候補 3 つを板(r < 1)と針(r > 1)の両側から、非対称、背景の項
    for axis in ("(1, 0, 0)", "(1, 1, 1)", "(1, 1, 0)"):
        assert {f"po:0:L:{axis}:0.9", f"po:0:L:{axis}:1.1"} <= keys
    assert "asymmetry:0" in keys and "background:0:4" in keys and "extinction:0:L" in keys
    assert "roughness_b:0" not in keys  # 表面粗さ a を動かしていなければ b は出さない
    needle = next(m for m in moves if m.key == "po:0:L:(1, 1, 1):1.1")
    assert "選択配向 (111)、r = 1.1 から" in needle.title
    po = next(m for m in moves if m.key == "po:0:L:(1, 1, 1):0.9")
    assert "r = 0.9 から" in po.title
    apply_move(proj, po)
    assert proj.histograms[0].contributions["L"].march_dollase_axis == (1, 1, 1)
    assert proj.params["h0:L:md_r"].vary and proj.params["h0:L:md_r"].value == 0.9
    free = {p.name for p in proj.params.free()}
    apply_move(proj, Move("background", (0, 4)))
    bg = proj.histograms[0].background
    assert isinstance(bg, ChebyshevBackground) and bg.order == 10
    assert free <= {p.name for p in proj.params.free()}  # 他の vary は引き継ぐ
    assert proj.params["h0:bkg:9"].vary
    apply_move(proj, Move("fix", ("h0:inst:w",)))
    assert not proj.params["h0:inst:w"].vary


def test_roughness_b_is_tried_once_roughness_a_is_refined() -> None:
    proj = _refined(_synthetic())
    proj.params["h0:sample:rough_a"].value = 0.5
    proj.params.apply_all()
    proj.vary("h0:sample:rough_a")
    proj.invalidate_results()
    moves = propose(proj, assess(proj))  # 負の U が無くても出す(a を採ると負の U は解けている)
    mb = next(m for m in moves if m.key == "roughness_b:0")
    apply_move(proj, mb)
    assert proj.params["h0:sample:rough_b"].vary
    assert "roughness_b:0" not in {m.key for m in propose(proj, assess(proj))}


def test_drop_preferred_orientation_when_r_is_back_at_one() -> None:
    proj = _refined(_synthetic())
    name = "h0:L:md_r"
    apply_move(proj, Move("po", (0, "L", (1, 0, 0), 0.9)))
    proj.params[name].value = 0.998
    proj.params[name].esd = 3.0  # 立方晶で r が 1 に戻ると微分が消えて決まらない
    proj.params.apply_all()
    proj.invalidate_results()
    keys = {m.key for m in propose(proj, assess(proj))}
    assert "drop_po:0:L" in keys
    assert f"fix:{name}" not in keys  # やめる手と固定の手を重ねない
    proj.params[name].value = 0.8  # はっきり配向している
    proj.params[name].esd = 0.005
    assert "drop_po:0:L" not in {m.key for m in propose(proj, assess(proj))}
    apply_move(proj, Move("drop_po", (0, "L")))
    assert proj.params[name].value == 1.0 and not proj.params[name].vary


def test_hkl_label() -> None:
    from kaisetsu.refine.search.explain import hkl_label

    assert hkl_label((2, 2, 0)) == "(220)" and hkl_label((1, -1, 0)) == "(1-10)"
    assert hkl_label((10, 0, 0)) == "(10,0,0)"


def test_improvement_shares_point_at_the_reflection_that_got_better() -> None:
    from kaisetsu.io.project import clone_project
    from kaisetsu.refine.search.explain import improvement_shares, reflection_groups

    proj = _refined(_synthetic())
    after = clone_project(proj)
    after.histograms[0].result = after.calculate(0)
    owner, groups = reflection_groups(after, 0)
    labels = [g[0] for g in groups]
    assert labels[:3] == ["(100)", "(110)", "(111)"]
    assert "(221)+(300)" in labels  # d の等しい反射は 1 組(名前は並べ替える)
    # before は (110) の強度だけ 30% 低い: 改善はほぼ全部 (110)
    before = clone_project(proj)
    res = before.calculate(0)
    k = labels.index("(110)")
    sel = owner == k
    y = res.y_calc.copy()
    y[sel] -= 0.3 * (res.y_calc - res.y_background)[sel]
    res.y_calc = y
    before.histograms[0].result = res
    shares = improvement_shares(before, after)
    assert shares[0].label == "(110)" and shares[0].share > 0.95
    assert shares[0].position == pytest.approx(30.4, abs=0.2)


def test_po_ambiguity_note_when_another_direction_fits_as_well() -> None:
    from kaisetsu.io.project import clone_project
    from kaisetsu.refine.search.criteria import Verdict
    from kaisetsu.refine.search.engine import _po_ambiguity, _Trial

    proj = _refined(_synthetic())

    def t(axis: tuple[int, int, int], r0: float, r: float, ssq: float) -> _Trial:
        c = clone_project(proj)
        c.params["h0:L:md_r"].value = r
        move = Move("po", (0, "L", axis, r0))
        return _Trial(move, c, _a(ssq, 11), Verdict(True, "", 0, 0.1), 0.0)

    before = _a(1300.0, 10)
    best = t((1, 1, 1), 1.1, 1.23, 1000.0)
    near = t((1, 1, 0), 0.9, 0.75, 1004.0)  # 0.4% 差(1 変数の基準 3%): 区別できない
    near_too = t((1, 1, 0), 1.1, 0.75, 1004.0)  # 反対側から始めて同じ谷: 1 つにまとめる
    same = t((1, 1, 1), 0.9, 1.23, 1000.0)  # 同じ軸の同じ側(同じ谷)は比べない
    other_side = t((1, 1, 1), 0.9, 0.83, 1020.0)  # 同じ軸の板の側、2% 差
    far = t((1, 0, 0), 0.9, 0.95, 1100.0)  # 10% 差: 区別できる
    note = _po_ambiguity(best, [best, near, near_too, same, other_side, far], before)
    assert note is not None and "(111) r = 1.230" in note
    assert note.count("(110) r = 0.750") == 1 and "(111) r = 0.830" in note
    assert "(100)" not in note
    assert _po_ambiguity(best, [best, same, far], before) is None
    # 採った配向の残差がちょうど 0: 同じく 0 の向きとは区別できず、0 でない向きとは区別できる
    exact = dataclasses.replace(best, after=_exact(11))
    also_exact = dataclasses.replace(near, after=_exact(11, ssq=1e-20))
    note = _po_ambiguity(exact, [exact, also_exact, other_side, far], before)
    assert note is not None and "(110) r = 0.750" in note and "残差の差は 0.0% 以内" in note
    assert "(111) r = 0.830" not in note and "(100)" not in note
    assert _po_ambiguity(exact, [exact, near, other_side, far], before) is None


def test_value_note_names_the_shape_of_the_orientation() -> None:
    from kaisetsu.refine.search.engine import _value_note

    assert _value_note("h0:L:md_r", 0.749) == "h0:L:md_r = 0.749(板状)"
    assert _value_note("h0:L:md_r", 1.232) == "h0:L:md_r = 1.232(針状)"
    assert _value_note("h0:L:md_r", 1.0) == "h0:L:md_r = 1"
    assert _value_note("h0:inst:sh_l", 0.02) == "h0:inst:sh_l = 0.02"


def test_step_line_shows_the_notes() -> None:
    from kaisetsu.refine.search import SearchStep

    move = Move("asymmetry", (0,), "非対称")
    s = SearchStep(0, move, 0.05, 0.04, 10, 11, True, False, "理由", 1.0)
    assert "理由(" in s.line()
    s.notes = ("h0:inst:sh_l = 0.02", "改善の多い反射: (100) 21.4° 40%")
    assert "理由 [h0:inst:sh_l = 0.02; 改善の多い反射: (100) 21.4° 40%]" in s.line()


def test_adopt_keeps_the_callers_object_and_log() -> None:
    from kaisetsu.io.project import clone_project

    proj = _refined(_synthetic())
    proj.log.append("元のログ")
    other = clone_project(proj)
    other.params["L:cell:a"].value = 4.2
    other.log.append("試行のログ")
    keep = proj
    _adopt(proj, other)
    assert keep is proj and proj.params["L:cell:a"].value == 4.2
    assert proj.log[-2:] == ["元のログ", "試行のログ"]


@pytest.mark.slow
def test_search_adopts_preferred_orientation_and_recovers_r() -> None:
    proj = _project(_synthetic(po_r=0.75))
    lines: list[str] = []
    res = auto_search(proj, progress=lines.append, time_budget=300)
    titles = [s.move.title for s in res.adopted]
    assert any("選択配向 (100)" in t for t in titles), lines
    assert proj.histograms[0].contributions["L"].march_dollase_axis == (1, 0, 0)
    assert proj.params["h0:L:md_r"].value == pytest.approx(0.75, abs=0.03)
    assert res.final.rwp < res.initial.rwp
    assert "採った手" in res.summary()


@pytest.mark.slow
def test_cli_search(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from kaisetsu.cli import main
    from kaisetsu.io.project import load_project, save_project

    src = tmp_path / "po.kaisetsu.json"
    save_project(_project(_synthetic(po_r=0.75)), src)
    assert main(["search", str(src), "--initial", "current", "-q"]) == 1  # チェックが無い
    assert "--initial standard" in capsys.readouterr().out
    assert main(["search", str(src), "--budget", "300", "-q"]) == 0
    out = capsys.readouterr().out
    assert "じっくり自動探索の結果" in out and "選択配向 (100)" in out
    saved = load_project(tmp_path / "po_refined.kaisetsu.json")
    assert saved.params["h0:L:md_r"].value == pytest.approx(0.75, abs=0.03)


@pytest.mark.slow
def test_search_on_lab6_prefers_roughness_b_over_orientation() -> None:
    """実データの LaB6(GSAS-II チュートリアルの D8、`data/public/lab6`)。

    v0.1.19 は表面粗さ a のあと (110) の配向を採っていた(Rwp 3.99%)。a のあとに b も候補にすると、
    配向なしで 3.86% になり、そこに配向を足しても r は 1 に戻る(外部の検討 2026-12-14)。
    """
    from kaisetsu.api import read_powder_data
    from kaisetsu.pattern.presets import instrument_from_preset

    inst, smp = instrument_from_preset("cu-filter")
    proj = Project("lab6")
    raw = read_powder_data(ROOT / "data" / "public" / "lab6" / "LaB6_Jan2018.raw")
    proj.add_histogram(raw, inst, smp, n_background=12)
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)), name="LaB6")
    proj.build_parameters()
    res = auto_search(proj, time_budget=300)
    kinds = [s.move.kind for s in res.adopted]
    # b を足すと、a は値と標準不確かさが同じ大きさ(0.034)で「決まらない」の境目にある。そのあとに
    # a を固定する手が続くかどうかは、わずかな違いで変わる
    assert kinds[:2] == ["roughness", "roughness_b"], res.summary()
    assert all(s.move.kind == "fix" and "rough_a" in s.move.title for s in res.adopted[2:])
    assert res.final.rwp == pytest.approx(0.0386, abs=0.001)
    assert not proj.params["h0:LaB6:md_r"].vary
    # 通った手の説明: b と a の強い相関
    b_step = res.adopted[1]
    assert any("rough_a" in n and "相関" in n for n in b_step.notes), b_step.notes
    # 採った理由(残差の減少)とは別に、原因までは特定できていないことを結果の注意に出す
    caution = [n for n in res.notes if "強い相関" in n]
    assert len(caution) == 1 and "rough_b" in caution[0], res.notes
    assert "言い切れない" in caution[0] and caution[0] in res.summary()
    assert not any("配向の向きを特定できない" in n for n in res.notes)


@pytest.mark.slow
def test_search_adds_nothing_when_the_model_is_already_right() -> None:
    """配向の無いデータ: 配向・非対称・背景の項を試しても有意に良くならないので何も採らない。"""
    proj = _project(_synthetic(po_r=1.0))
    res = auto_search(proj, time_budget=300)
    assert not res.adopted, res.summary()
    assert "有意に良くならない" in res.stopped
    assert len(res.steps) >= 5  # 配向 3 軸・非対称・背景は試した


# ---------------------------------------------------------------- 点検が固定した値の動かし直し
def test_recheck_move_lists_the_site_parameters_the_check_fixed() -> None:
    """標準の手順の点検が固定した原子座標・変位パラメータだけを、動かし直す手にする。"""
    proj = _refined(_synthetic())
    assert recheck_moves(proj) == []
    proj.undetermined = {"L:B:uiso": 0.01, "L:La:uiso": 0.01, "L:cell:a": 0.001, "L:B:z": 0.1}
    proj.vary("L:B:z")  # 人が動かし直したものは対象にしない。格子定数も対象にしない
    (move,) = recheck_moves(proj)
    assert move.kind == "recheck" and move.args == (("L:B:uiso", "L:La:uiso"),)
    apply_move(proj, move)
    assert proj.params["L:B:uiso"].is_free and proj.params["L:La:uiso"].is_free


@pytest.mark.slow
def test_search_refines_again_what_the_check_fixed_once_orientation_is_adopted() -> None:
    """配向を採ったあとは、標準の手順の点検が固定した変位パラメータを動かし直す。

    配向を入れる前は、変位パラメータが強度のずれを吸って決まらず、点検が出発の値に固定する。
    配向を採ったあとも固定のままだと、探索の結果が CIF の値のままになる((001) 配向 r = 0.35 の
    合成データ、本当の値 0.015 Å²: 3 サイトとも 0.010 Å² で固定のままだった)。
    """
    from tests.unit.test_recipe_end_trials import SH_L_SETTING, _instrument

    def layered(u: float) -> Structure:
        return Structure(
            Lattice.hexagonal(4.264, 30.458),
            SpaceGroup.from_symbol("R -3 m:H"),
            [
                AtomSite("Sb", "Sb", [0, 0, 0.3988], u_iso=u),
                AtomSite("Te1", "Te", [0, 0, 0], u_iso=u),
                AtomSite("Te2", "Te", [0, 0, 0.2128], u_iso=u),
            ],
            name="S",
        )

    x = np.arange(12.0, 90.0, 0.03)
    sim = Project("sim")
    sim.add_phase(layered(0.015), name="S")
    sim.add_histogram(
        PowderData(x, np.ones_like(x)), _instrument(SH_L_SETTING), SampleGeometry(), n_background=2
    )
    sim.build_parameters()
    sim.histograms[0].contributions["S"].march_dollase_axis = (0, 0, 1)
    sim.params["h0:S:md_r"].value = 0.35
    sim.params.apply_all()
    sim.invalidate_results()
    y_peaks = sim.calculate(0).y_bragg
    y_true = 5000.0 * y_peaks / y_peaks.max() + 50.0
    data = PowderData(x, np.random.default_rng(3).poisson(y_true).astype(np.float64))
    proj = Project("fit")
    proj.add_phase(layered(0.010), name="S")
    proj.add_histogram(data, _instrument(SH_L_SETTING), SampleGeometry(), n_background=4)
    proj.build_parameters()
    lines: list[str] = []
    res = auto_search(proj, progress=lines.append, max_rounds=3, time_budget=600, jobs=1)
    titles = [s.move.title for s in res.adopted]
    assert any("選択配向 (001)" in t for t in titles), lines
    assert any("もう一度動かす" in t for t in titles), lines
    for name in ("S:Sb:uiso", "S:Te1:uiso", "S:Te2:uiso"):
        q = proj.params[name]
        assert q.is_free and q.value == pytest.approx(0.015, abs=0.005), (name, q.value, lines)
    assert not any(n.endswith(":uiso") for n in proj.undetermined)
    assert any("変位パラメータ: 決まりました(Sb、Te1、Te2)" in line for line in proj.reach_report())
