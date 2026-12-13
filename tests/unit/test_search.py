"""じっくり自動探索(`kaisetsu.refine.search`、ROADMAP Phase 8)。

採否の判定(Hamilton の比検定を有効データ数で)、評価の問題の一覧、手の当て方、探索の通し
(合成 LaB6: 選択配向のあるデータでは配向を採って r を取り戻し、無いデータでは何も採らない)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import CWInstrument, Project, Radiation, SampleGeometry, Structure
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.profile.background import ChebyshevBackground
from kaisetsu.refine.search import Assessment, Issue, Move, apply_move, assess, judge, propose
from kaisetsu.refine.search.criteria import f_critical
from kaisetsu.refine.search.engine import _adopt, auto_search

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


def test_new_implausible_values_are_rejected_even_if_better() -> None:
    v = judge(_a(1000.0, 10), _a(500.0, 11, hard=("L:B1:uiso",)))
    assert not v.accepted and v.new_problems and "あり得ない" in v.reason


def test_removing_parameters_needs_a_resolved_problem() -> None:
    before = _a(1000.0, 10, dw=0.2, hard=("L:B1:uiso",))
    v = judge(before, _a(1002.0, 9, dw=0.2))  # 悪化 0.2%(有意でない)、問題が 1 つ解けた
    assert v.accepted and v.resolved == 1
    assert not judge(_a(1000.0, 10), _a(1001.0, 9)).accepted  # 解ける問題が無い
    assert not judge(before, _a(1200.0, 9, dw=0.2)).accepted  # 有意に悪くなる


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
    # 立方晶の配向の軸の候補 3 つ、非対称、背景の項
    assert {"po:0:L:(1, 0, 0)", "po:0:L:(1, 1, 1)", "po:0:L:(1, 1, 0)"} <= keys
    assert "asymmetry:0" in keys and "background:0:4" in keys and "extinction:0:L" in keys
    po = next(m for m in moves if m.key == "po:0:L:(1, 1, 1)")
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
def test_search_adds_nothing_when_the_model_is_already_right() -> None:
    """配向の無いデータ: 配向・非対称・背景の項を試しても有意に良くならないので何も採らない。"""
    proj = _project(_synthetic(po_r=1.0))
    res = auto_search(proj, time_budget=300)
    assert not res.adopted, res.summary()
    assert "有意に良くならない" in res.stopped
    assert len(res.steps) >= 5  # 配向 3 軸・非対称・背景は試した
