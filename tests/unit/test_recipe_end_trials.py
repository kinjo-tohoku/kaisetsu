"""標準手順の終わりの試行と Kα2 の指定(2026-12-20)。

- 非対称 SH/L の試行: 実験室 X 線・定波長中性子では SH/L を装置の設定の値に固定していたが、
  実際の値がそれより大きいと低角のピークの裾が合わず、格子定数がずれる。構造を合わせたあとで
  動かしてみて、有意に良くなれば採る(docs/validation/analogue_start.md)。
- 構造を合わせたあとのこぶの再試行: 先の試行で採らなかったときだけ、もう一度試す。
- Kα2 の指定: 「ある」「ない」と分かっているときはそのとおりのモデルにして、試行はしない。
"""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import CWInstrument, Project, Radiation, SampleGeometry, Structure
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.refine.recipe import (
    KALPHA2_DEFAULT_RATIO,
    Recipe,
    kalpha2_radiation,
    standard_recipe,
)

ROOT = Path(__file__).resolve().parents[2]
LAB6_CIF = ROOT / "data" / "public" / "lab6" / "LaB6_COD1000055.cif"
WIDTHS = {"u": 0.004, "v": -0.003, "w": 0.004, "x": 0.02, "y": 0.02}
A_TRUE = Structure.from_cif(str(LAB6_CIF)).lattice.a
#: 装置の設定の SH/L(実験室 X 線のプリセットより小さめ)と、合成データの本当の値
SH_L_SETTING, SH_L_TRUE = 0.02, 0.08


def _instrument(sh_l: float, rad: Radiation | None = None) -> CWInstrument:
    return CWInstrument(rad or Radiation.xray(1.54056), s_l=0.5 * sh_l, h_l=0.5 * sh_l, **WIDTHS)


def _synthetic(
    sh_l: float,
    *,
    rad: Radiation | None = None,
    hump: bool = False,
    seed: int = 5,
    top: float = 20000.0,
) -> PowderData:
    """合成 LaB6(18〜80°、最大 top カウント、背景 30)。hump なら 40° に幅 10° のこぶを乗せる。"""
    x = np.arange(18.0, 80.0, 0.02)
    sim = Project("sim")
    sim.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    sim.add_histogram(
        PowderData(x, np.ones_like(x)), _instrument(sh_l, rad), SampleGeometry(), n_background=2
    )
    sim.build_parameters()
    y_peaks = sim.calculate(0).y_bragg
    y_true = top * y_peaks / y_peaks.max() + 30.0
    if hump:
        sigma = 10.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        y_true = y_true + 3000.0 * np.exp(-0.5 * ((x - 40.0) / sigma) ** 2)
    return PowderData(x, np.random.default_rng(seed).poisson(y_true).astype(np.float64))


def _project(data: PowderData, sh_l: float = SH_L_SETTING, rad: Radiation | None = None) -> Project:
    proj = Project("fit")
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    proj.add_histogram(data, _instrument(sh_l, rad), SampleGeometry(), n_background=4)
    proj.build_parameters()
    return proj


def _log_of(proj: Project, step: str) -> list[str]:
    return [line for line in proj.log if f"段階 '{step}'" in line]


# ---------------------------------------------------------------- 非対称の試行
def test_asymmetry_trial_adopts_a_larger_value_and_recovers_the_lattice() -> None:
    """装置の設定の SH/L が実際より小さいと、標準手順は最後に SH/L を動かして採る。

    以前のコード(SH/L は放射光でしか動かさない)では、同じデータで Rwp 24%、格子定数が
    −0.0021 Å(−0.05%)ずれたまま終わる(下の asymmetry=False と同じ結果)。
    """
    data = _synthetic(SH_L_TRUE)
    proj = _project(data)
    standard_recipe("*", "h0", humps=False, cell_scan=False).run(proj)
    p = proj.params["h0:inst:sh_l"]
    assert p.vary and p.value == pytest.approx(SH_L_TRUE, abs=0.005)
    assert any("非対称 SH/L を動かしました" in line for line in _log_of(proj, "非対称を試す"))
    assert abs(proj.params["L:cell:a"].value - A_TRUE) < 2e-4
    rwp_trial = proj.rfactors()["total"].rwp

    fixed = _project(data)
    standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False).run(fixed)
    assert not fixed.params["h0:inst:sh_l"].vary
    assert fixed.params["h0:inst:sh_l"].value == pytest.approx(SH_L_SETTING)
    assert abs(fixed.params["L:cell:a"].value - A_TRUE) > 1e-3
    assert rwp_trial < 0.5 * fixed.rfactors()["total"].rwp


def test_asymmetry_trial_keeps_the_setting_when_it_already_fits() -> None:
    """装置の設定の SH/L が合っていれば、試しても採らず、値も vary の旗も元のまま。"""
    proj = _project(_synthetic(SH_L_SETTING))
    standard_recipe("*", "h0", humps=False, cell_scan=False).run(proj)
    p = proj.params["h0:inst:sh_l"]
    assert not p.vary and p.value == pytest.approx(SH_L_SETTING)
    assert any("良くなりません" in line for line in _log_of(proj, "非対称を試す"))
    assert abs(proj.params["L:cell:a"].value - A_TRUE) < 2e-4


@pytest.mark.parametrize("truth", [0.0, 0.004])
def test_asymmetry_trial_sets_zero_when_the_peaks_have_no_asymmetry(truth: float) -> None:
    """ピークに非対称がほとんど無いデータでは、SH/L は 0 と区別できない。0 に固定して採る。

    「SH/L が決まらない」「下限の 0 に張り付いた」を理由に、合わない装置の設定の値(実験室 X 線の
    プリセットは 0.04)に戻していた(Rowles の試料 1a: Rwp 6.3%、0 にすれば 5.5%)。
    """
    setting = 0.05
    data = _synthetic(truth, top=8000.0, seed=6)
    proj = _project(data, sh_l=setting)
    standard_recipe("*", "h0", humps=False, cell_scan=False).run(proj)
    p = proj.params["h0:inst:sh_l"]
    lines = _log_of(proj, "非対称を試す")
    assert len(lines) == 1 and "0(非対称なし)にしました" in lines[0], lines
    assert not p.vary and p.value == 0.0
    inst = proj.histograms[0].instrument
    assert isinstance(inst, CWInstrument) and inst.s_l == inst.h_l == 0.0
    assert abs(proj.params["L:cell:a"].value - A_TRUE) < 2e-4

    fixed = _project(data, sh_l=setting)
    standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False).run(fixed)
    assert proj.rfactors()["total"].rwp < 0.9 * fixed.rfactors()["total"].rwp
    # 0 にしたあとでも、自分で動かし直せる(0 のところで微分が消えて止まらない)
    proj.vary("h0:inst:sh_l")
    column = [q.name for q in proj.params.free()].index("h0:inst:sh_l")
    assert np.linalg.norm(proj.jacobian(proj.residuals())[:, column]) > 0.0
    assert proj.refine().success


def test_zero_asymmetry_is_adopted_with_an_impossible_value_that_appears_without_it_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SH/L が 0 と区別できず、SH/L を動かさなくても出るあり得ない値もあるときも、0 にして採る。"""
    assess_module = importlib.import_module("kaisetsu.refine.search.assess")

    real = assess_module.assess
    calls = {"n": 0}

    def fake(project: Project) -> object:
        calls["n"] += 1
        result = real(project)
        if calls["n"] > 1:  # 試行、対照、SH/L = 0 のどれでも同じ問題が出る
            result.issues.append(
                assess_module.Issue("occ_range", "L:La:occ", True, "試験用のあり得ない値")
            )
        return result

    monkeypatch.setattr(assess_module, "assess", fake)
    proj = _project(_synthetic(0.0, top=8000.0, seed=6), sh_l=0.05)
    standard_recipe("*", "h0", humps=False, cell_scan=False).run(proj)
    p = proj.params["h0:inst:sh_l"]
    assert calls["n"] == 4  # 試行の前、試行のあと、対照、SH/L = 0
    assert not p.vary and p.value == 0.0
    lines = _log_of(proj, "非対称を試す")
    assert len(lines) == 1 and "0(非対称なし)にしました" in lines[0], lines
    assert "試験用のあり得ない値" in lines[0] and "非対称のせいではありません" in lines[0]


def test_asymmetry_trial_goes_back_to_the_setting_when_zero_gives_an_impossible_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SH/L = 0 にして解き直すと新しくあり得ない値が出るなら、装置の設定の値に戻す。"""
    assess_module = importlib.import_module("kaisetsu.refine.search.assess")

    real = assess_module.assess
    calls = {"n": 0}

    def fake(project: Project) -> object:
        calls["n"] += 1
        result = real(project)
        if calls["n"] == 3:  # SH/L = 0 に固定して解き直したあと
            result.issues.append(
                assess_module.Issue("occ_range", "L:La:occ", True, "試験用のあり得ない値")
            )
        return result

    monkeypatch.setattr(assess_module, "assess", fake)
    proj = _project(_synthetic(0.0, top=8000.0, seed=6), sh_l=0.05)
    standard_recipe("*", "h0", humps=False, cell_scan=False).run(proj)
    p = proj.params["h0:inst:sh_l"]
    assert calls["n"] == 3  # 試行の前、試行のあと、SH/L = 0
    assert not p.vary and p.value == pytest.approx(0.05)
    lines = _log_of(proj, "非対称を試す")
    assert len(lines) == 1 and "採りません" in lines[0] and "sh_l" in lines[0], lines


def test_asymmetry_trial_is_rejected_when_an_impossible_value_appears(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """あり得ない値(負の U など)が新しく出た試行は、残差が減っても採らずに元に戻す。"""
    # パッケージは同じ名前の関数を公開しているので、モジュールは名前で取り出す
    assess_module = importlib.import_module("kaisetsu.refine.search.assess")

    real = assess_module.assess
    calls = {"n": 0}

    def fake(project: Project) -> object:
        calls["n"] += 1
        result = real(project)
        if calls["n"] == 2:  # 試行のあとの評価に、前には無かった問題を 1 つ足す
            result.issues.append(
                assess_module.Issue("occ_range", "L:La:occ", True, "試験用のあり得ない値")
            )
        return result

    monkeypatch.setattr(assess_module, "assess", fake)
    proj = _project(_synthetic(SH_L_TRUE))
    standard_recipe("*", "h0", humps=False, cell_scan=False).run(proj)
    p = proj.params["h0:inst:sh_l"]
    # 試行の前、試行のあと、SH/L を動かさない対照(対照には問題が出ないので、試行のせい)
    assert calls["n"] == 3
    assert not p.vary and p.value == pytest.approx(SH_L_SETTING)
    lines = _log_of(proj, "非対称を試す")
    assert any("採りません" in line and "試験用のあり得ない値" in line for line in lines)
    # 対照の精密化のログは残さない(この段階の行は採否の 1 行だけ)
    assert len(lines) == 1


def test_asymmetry_trial_is_adopted_when_the_impossible_value_appears_without_it_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """あり得ない値が、SH/L を動かさない対照でも出るのなら、試行のせいではないので採る。

    以前のコードでは、試行のあとに新しく出たあり得ない値が 1 つでもあれば採らなかった。採らなくても
    最後の精密化で同じ値になるデータでは、合い方だけが悪いまま終わっていた(COD 2242532:
    Rwp 4.38%、採れば 2.5%)。
    """
    assess_module = importlib.import_module("kaisetsu.refine.search.assess")

    real = assess_module.assess
    calls = {"n": 0}

    def fake(project: Project) -> object:
        calls["n"] += 1
        result = real(project)
        if calls["n"] in (2, 3):  # 試行のあとと、対照のあとの両方に同じ問題を足す
            result.issues.append(
                assess_module.Issue("occ_range", "L:La:occ", True, "試験用のあり得ない値")
            )
        return result

    monkeypatch.setattr(assess_module, "assess", fake)
    data = _synthetic(SH_L_TRUE)
    proj = _project(data)
    standard_recipe("*", "h0", humps=False, cell_scan=False).run(proj)
    p = proj.params["h0:inst:sh_l"]
    assert calls["n"] == 3
    assert p.vary and p.value == pytest.approx(SH_L_TRUE, abs=0.005)
    lines = _log_of(proj, "非対称を試す")
    assert len(lines) == 1
    assert "非対称 SH/L を動かしました" in lines[0]
    assert "試験用のあり得ない値" in lines[0] and "非対称のせいではありません" in lines[0]
    assert abs(proj.params["L:cell:a"].value - A_TRUE) < 2e-4

    # 対照をはさんでも、採った結果は、対照の要らない普通の採用と同じになる
    monkeypatch.setattr(assess_module, "assess", real)
    plain = _project(data)
    standard_recipe("*", "h0", humps=False, cell_scan=False).run(plain)
    assert proj.snapshot() == plain.snapshot()


def test_asymmetry_trial_targets() -> None:
    """対象は、放射光でない定波長のヒストグラムの、固定されている SH/L だけ。"""
    data = _synthetic(SH_L_SETTING)
    lab = _project(data)
    names = [s.name for s in standard_recipe("*", "h0").steps_for(lab)]
    assert (
        names.index("変位パラメータ")
        < names.index("非対称を試す")
        < names.index("最終(全パラメータ)")
    )
    # 放射光は早い段階で動かす。最後の試行は段階ごと無い
    synchrotron = _project(data, rad=Radiation.xray(0.5))
    assert "非対称を試す" not in [s.name for s in standard_recipe("*", "h0").steps_for(synchrotron)]
    # 「動かす」「動かさない」を選んだときは試行を入れない
    for choice in (True, False):
        steps = standard_recipe("*", "h0", asymmetry=choice).steps
        assert "非対称を試す" not in [s.name for s in steps]
    # 対称性や拘束で動かせない SH/L は対象にしない
    lab.params["h0:inst:sh_l"].locked = True
    assert "非対称を試す" not in [s.name for s in standard_recipe("*", "h0").steps_for(lab)]


# ---------------------------------------------------------------- こぶの再試行
def test_hump_retry_is_skipped_when_the_first_trial_adopted_a_hump() -> None:
    proj = _project(_synthetic(SH_L_SETTING, hump=True))
    standard_recipe("*", "h0", cell_scan=False, asymmetry=False).run(proj)
    assert len(proj.histograms[0].humps) == 1
    assert any("ハンプにしました" in line for line in _log_of(proj, "残差のこぶを背景に試す"))
    retry = _log_of(proj, "残差のこぶを背景に試す(構造を合わせたあと)")
    assert len(retry) == 1 and "先の段階でハンプを採ったので飛ばします" in retry[0]


def test_hump_retry_tries_the_hump_when_none_was_adopted_before() -> None:
    """先の試行が無い(または採らなかった)ときは、構造のあとの段階がこぶを試して採る。"""
    proj = _project(_synthetic(SH_L_SETTING, hump=True))
    recipe = Recipe("t")
    recipe.add("スケールと背景", ["h0:bkg:*", "h0:L:scale"], 10)
    recipe.add("残差のこぶを背景に試す(構造を合わせたあと)", [], 10, kind="hump_retry")
    recipe.run(proj)
    assert len(proj.histograms[0].humps) == 1
    retry = _log_of(proj, "残差のこぶを背景に試す(構造を合わせたあと)")
    assert any("ハンプにしました" in line for line in retry)
    # 同じ Recipe をもう一度回しても、前の実行の「採った」は持ち越さない(こぶはもう無い)
    recipe.run(proj)
    assert len(proj.histograms[0].humps) == 1
    assert "残差に広いこぶは無い" in proj.log[-1] or "ハンプ" in proj.log[-1]


# ---------------------------------------------------------------- Kα2 の指定
def test_kalpha2_choice_decides_the_steps() -> None:
    def kinds(**kw: object) -> list[str]:
        return [s.kind for s in standard_recipe("*", "h0", **kw).steps]  # type: ignore[arg-type]

    assert "kalpha2_trial" in kinds() and "kalpha2_trial" in kinds(kalpha2="auto")
    for answer, kind in (("yes", "kalpha2_on"), ("no", "kalpha2_off")):
        got = kinds(kalpha2=answer)
        assert got[0] == kind and "kalpha2_trial" not in got
        # 答えがあるときは、古い引数 try_no_kalpha2 より優先する
        assert "kalpha2_trial" not in kinds(kalpha2=answer, try_no_kalpha2=True)
    legacy = kinds(try_no_kalpha2=False)
    assert not [k for k in legacy if k.startswith("kalpha2")]
    with pytest.raises(ValueError, match="kalpha2"):
        standard_recipe("*", "h0", kalpha2="maybe")  # type: ignore[arg-type]


def test_kalpha2_radiation() -> None:
    doublet = Radiation.xray(1.54056, 1.5444, 0.5)
    single = kalpha2_radiation(doublet, "no")
    assert single.ratio2 == 0.0 and single.wavelength2 == pytest.approx(1.5444)
    assert kalpha2_radiation(single, "yes").ratio2 == pytest.approx(KALPHA2_DEFAULT_RATIO)
    # 変える所が無ければ同じものを返す
    assert kalpha2_radiation(doublet, "yes") is doublet
    assert kalpha2_radiation(doublet, "auto") is doublet
    assert kalpha2_radiation(single, "no") is single
    only_ka1 = Radiation.xray(1.54056)
    assert kalpha2_radiation(only_ka1, "yes") is only_ka1
    neutron = Radiation.neutron(1.8)
    assert kalpha2_radiation(neutron, "no") is neutron


def test_kalpha2_answer_sets_the_model_and_logs_it() -> None:
    data = _synthetic(SH_L_SETTING)
    proj = _project(data, rad=Radiation.xray(1.54056, 1.5444, 0.5))
    inst = proj.histograms[0].instrument
    assert isinstance(inst, CWInstrument)

    def run(kind: str, name: str) -> str:
        Recipe("t").add(name, [], 1, kind=kind).run(proj)
        return proj.log[-1]

    assert "Kα2 なしのモデルにしました(h0)" in run("kalpha2_off", "Kα2 なしにする")
    assert inst.radiation.ratio2 == 0.0
    assert "何も変えません" in run("kalpha2_off", "Kα2 なしにする")
    assert "Kα2 ありのモデルにしました(h0" in run("kalpha2_on", "Kα2 ありにする")
    assert inst.radiation.ratio2 == pytest.approx(KALPHA2_DEFAULT_RATIO)
    assert "Kα2 なしは試しません" in run("kalpha2_on", "Kα2 ありにする")
    # Kα2 の波長を持たない装置では「ある」にできないので、装置の設定を案内する
    proj = _project(data)
    assert "Kα2 の波長がありません(h0)" in run("kalpha2_on", "Kα2 ありにする")
    assert proj.histograms[0].instrument.radiation.wavelength2 is None  # type: ignore[union-attr]


def test_kalpha2_answer_is_not_overridden_by_the_fit() -> None:
    """Kα1 だけの合成データでも、「ある」と答えたら Kα2 ありのまま(試行で外さない)。

    「わからない」(既定)なら、同じデータで Kα2 なしを試して採る。
    """
    data = _synthetic(SH_L_SETTING)  # Kα1 だけ
    opts: dict[str, bool] = {
        "coordinates": False,
        "adp": False,
        "humps": False,
        "cell_scan": False,
        "asymmetry": False,
    }
    doublet = Radiation.xray(1.54056, 1.5444, 0.5)
    auto = _project(data, rad=doublet)
    standard_recipe("*", "h0", **opts).run(auto)  # type: ignore[arg-type]
    assert auto.histograms[0].instrument.radiation.ratio2 == 0.0  # type: ignore[union-attr]
    yes = _project(data, rad=doublet)
    standard_recipe("*", "h0", kalpha2="yes", **opts).run(yes)  # type: ignore[arg-type]
    assert yes.histograms[0].instrument.radiation.ratio2 == pytest.approx(0.5)  # type: ignore[union-attr]
    assert not _log_of(yes, "Kα2 なしを試す")
    no = _project(data, rad=doublet)
    standard_recipe("*", "h0", kalpha2="no", **opts).run(no)  # type: ignore[arg-type]
    assert no.histograms[0].instrument.radiation.ratio2 == 0.0  # type: ignore[union-attr]
    assert no.rfactors()["total"].rwp == pytest.approx(auto.rfactors()["total"].rwp, rel=0.05)


# ---------------------------------------------------------------- 非対称: ヒストグラムごと
def test_asymmetry_trial_judges_each_histogram_separately() -> None:
    """ヒストグラムが 2 つあれば、SH/L は 1 つずつ試して 1 つずつ採否を決める。

    以前はまとめて動かしてまとめて判定したので、片方で SH/L が決まらない・効かないだけで、
    効いている方の分まで捨てていた(15〜50°、50〜100°、100〜140° の 3 本に分けて測った実データ)。
    """
    proj = Project("fit")
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    for true_sh_l, seed in ((SH_L_TRUE, 5), (SH_L_SETTING, 6)):
        data = _synthetic(true_sh_l, seed=seed)
        proj.add_histogram(data, _instrument(SH_L_SETTING), SampleGeometry(), n_background=4)
    proj.build_parameters()
    standard_recipe("*", "h*", humps=False, cell_scan=False).run(proj)
    first, second = proj.params["h0:inst:sh_l"], proj.params["h1:inst:sh_l"]
    assert first.vary and first.value == pytest.approx(SH_L_TRUE, abs=0.005)
    assert not second.vary and second.value == pytest.approx(SH_L_SETTING)
    lines = _log_of(proj, "非対称を試す")
    assert sum("非対称 SH/L を動かしました(h0:" in line for line in lines) == 1
    assert sum("良くなりません" in line or "採りません" in line for line in lines) == 1


# ---------------------------------------------------------------- 構造の点検
def _low_count(peak: float, seed: int = 5) -> PowderData:
    """合成 LaB6 を、最強ピーク peak カウント・背景 30 カウントにしたもの(統計の足りないデータ)。"""
    full = _synthetic(SH_L_SETTING, seed=seed)
    x = np.asarray(full.x)
    sim = Project("sim")
    sim.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    sim.add_histogram(
        PowderData(x, np.ones_like(x)), _instrument(SH_L_SETTING), SampleGeometry(), n_background=2
    )
    sim.build_parameters()
    y_peaks = sim.calculate(0).y_bragg
    y_true = peak * y_peaks / y_peaks.max() + 30.0
    return PowderData(x, np.random.default_rng(seed).poisson(y_true).astype(np.float64))


def test_structure_check_keeps_parameters_the_data_determine() -> None:
    proj = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False).run(proj)
    lines = _log_of(proj, "構造のパラメータを点検する")
    assert len(lines) == 1 and "このデータで決まっています" in lines[0]
    assert proj.params["L:B:z"].vary and proj.params["L:B:uiso"].vary


def test_structure_check_reverts_parameters_the_data_cannot_determine() -> None:
    """統計の足りないデータでは、決まらない座標と変位パラメータを CIF の値に戻して固定する。

    以前のコードでは同じデータで B の U_iso が −0.05 ± 0.04 Å²、z の標準不確かさが 0.08 Å の
    まま終わる(人はこういうデータでは構造を固定する。docs/validation/analogue_start.md 7 節)。
    """
    proj = _project(_low_count(60.0), sh_l=SH_L_SETTING)
    start = {name: proj.params[name].value for name in ("L:B:z", "L:B:uiso", "L:La:uiso")}
    standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False).run(proj)
    for name, value in start.items():
        assert not proj.params[name].vary
        assert proj.params[name].value == pytest.approx(value)
    lines = _log_of(proj, "構造のパラメータを点検する")
    assert any("変位パラメータのうち、このデータで決まらないもの" in line for line in lines)
    assert any("原子座標のうち、このデータで決まらないもの" in line for line in lines)
    assert not [n for n in proj.diagnostics() if "負" in n]
    # 点検を外せば、以前と同じく動かしたままになる
    free = _project(_low_count(60.0), sh_l=SH_L_SETTING)
    standard_recipe(
        "*", "h0", humps=False, cell_scan=False, asymmetry=False, structure_check=False
    ).run(free)
    assert free.params["L:B:z"].vary and free.params["L:B:uiso"].vary
    # 構造を動かさない手順にも点検は入る(量の少ない相の格子定数を見るため)。外すこともできる
    assert "構造のパラメータを点検する" in [
        s.name for s in standard_recipe("*", "h0", coordinates=False, adp=False).steps
    ]
    assert "構造のパラメータを点検する" not in [
        s.name for s in standard_recipe("*", "h0", structure_check=False).steps
    ]


def test_structure_check_uses_a_default_when_the_cif_has_no_displacement_parameter() -> None:
    """CIF に変位パラメータが無い(0 で始まる)ときは、0 に戻さず既定の値を入れる。"""
    from kaisetsu.refine.recipe import STRUCTURE_CHECK_U_DEFAULT

    proj = _project(_low_count(60.0), sh_l=SH_L_SETTING)
    for name in ("L:B:uiso", "L:La:uiso"):
        proj.params[name].value = 0.0
    proj.params.apply_all()
    standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False).run(proj)
    for name in ("L:B:uiso", "L:La:uiso"):
        assert not proj.params[name].vary
        assert proj.params[name].value == pytest.approx(STRUCTURE_CHECK_U_DEFAULT)


def test_structure_check_leaves_a_well_determined_negative_displacement_parameter() -> None:
    """標準不確かさが小さいのに負の変位パラメータは「決まらない」のではないので、戻さない。

    吸収や表面粗さのような別の系統誤差を吸っている値で、出発の値に戻すと合い方が大きく悪くなる
    (5 K の Rb2ReCl6 の実験室 X 線: Re の U_iso = −0.0018 ± 0.0004 Å² を戻すと Rwp 11.05 → 11.46%)。
    """
    proj = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    recipe = standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False)
    recipe.steps = [s for s in recipe.steps if s.kind != "structure_check"]
    recipe.run(proj)
    p = proj.params["L:B:uiso"]
    assert p.vary and p.esd is not None and p.esd < 0.005
    p.value = -0.004  # 標準不確かさ(約 0.0014)の 3 倍ほど負
    proj.params.apply_all()
    check = Recipe("t").add("構造のパラメータを点検する", [], 5, kind="structure_check")
    check.run(proj, reset=False)
    assert proj.params["L:B:uiso"].vary
    assert "このデータで決まっています" in proj.log[-1]


# ---------------------------------------------------------------- 結合の長さの注意
def test_bond_drift_note() -> None:
    """短い結合(S–O など)の長さが読み込み時から大きく変わったら、結果の注意に出す。"""
    from kaisetsu.refine.project import BOND_DRIFT_WARN

    cif = ROOT / "data" / "public" / "pbso4" / "PbSO4-Wyckoff.cif"
    proj = Project("b")
    proj.add_phase(Structure.from_cif(str(cif)), name="P")
    proj.build_parameters()

    def bond_notes() -> list[str]:
        return [n for n in proj.diagnostics() if "短い結合" in n]

    assert bond_notes() == []
    oxygen = next(p for p in proj.params if p.name.startswith("P:O") and p.name.endswith(":x"))
    # 少しの変化(0.01 Å 程度)では出さない
    oxygen.value += 0.001
    proj.params.apply_all()
    assert bond_notes() == []
    oxygen.value += 0.03  # a ≈ 8.5 Å なので約 0.25 Å
    proj.params.apply_all()
    notes = bond_notes()
    assert len(notes) == 1 and "相 P" in notes[0] and "S" in notes[0] and "→" in notes[0]
    assert BOND_DRIFT_WARN < 0.2
    # Le Bail の相(構造を使わない)では見ない
    proj.phases["P"].le_bail = True
    assert bond_notes() == []


# ---------------------------------------------------------------- どこまで決まったか
def test_reach_report_says_how_far_the_data_determine_the_result() -> None:
    """標準手順の最後に、どこまでを結果として読んでよいかを言う(要約とログにも出る)。"""
    good = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    assert good.reach_report() == []  # 精密化の前は何も言わない
    standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False).run(good)
    report = good.reach_report()
    assert "動かした構造のパラメータまで決まりました" in report[0]
    assert any(line.strip().startswith("格子定数: 決まりました") for line in report)
    assert any("原子座標: 決まりました(B)" in line for line in report)
    assert any("変位パラメータ: 決まりました(La、B)" in line for line in report)
    assert any(line.startswith("どこまで決まったか: ") for line in good.log)
    assert "どこまで決まったか:" in good.summary()

    poor = _project(_low_count(60.0), sh_l=SH_L_SETTING)
    standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False).run(poor)
    report = poor.reach_report()
    assert "格子定数の値までです" in report[0] and "決まらない" in report[0]
    assert any("原子座標: 決まらなかったので出発の値に固定しました(B)" in line for line in report)
    assert any(
        "変位パラメータ: 決まらなかったので出発の値に固定しました(La、B)" in line for line in report
    )
    # 固定されたものを人が動かし直したら、「固定した」とは言わない(今の状態で言う)
    poor.vary("L:B:z")
    assert not any("原子座標: 決まらなかった" in line for line in poor.reach_report())


def test_reach_report_flags_a_phase_whose_fraction_is_within_its_uncertainty() -> None:
    """標準不確かさの 2 倍より小さい割合の相は、「有るとは言い切れない」と言う。"""
    proj = Project("fit")
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    diamond = ROOT / "data" / "public" / "cif" / "diamond.cif"
    proj.add_phase(Structure.from_cif(str(diamond)), name="D")  # データには入っていない相
    proj.add_histogram(
        _synthetic(SH_L_SETTING), _instrument(SH_L_SETTING), SampleGeometry(), n_background=4
    )
    proj.build_parameters()
    standard_recipe(
        "*", "h0", humps=False, cell_scan=False, asymmetry=False, coordinates=False, adp=False
    ).run(proj)
    w, e = proj.phase_fractions(0)["D"]
    assert e is not None and w < 2.0 * e
    report = proj.reach_report()
    assert "相の割合と格子定数" in report[0]
    assert any("相 D の割合は" in line and "有るとは言い切れません" in line for line in report)
    assert not any("相 L の割合は" in line for line in report)
