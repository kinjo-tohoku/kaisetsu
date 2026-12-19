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
    sh_l: float, *, rad: Radiation | None = None, hump: bool = False, seed: int = 5
) -> PowderData:
    """合成 LaB6(18〜80°、最大 2 万カウント、背景 30)。hump なら 40° に幅 10° のこぶを乗せる。"""
    x = np.arange(18.0, 80.0, 0.02)
    sim = Project("sim")
    sim.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    sim.add_histogram(
        PowderData(x, np.ones_like(x)), _instrument(sh_l, rad), SampleGeometry(), n_background=2
    )
    sim.build_parameters()
    y_peaks = sim.calculate(0).y_bragg
    y_true = 20000.0 * y_peaks / y_peaks.max() + 30.0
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
    assert calls["n"] == 2
    assert not p.vary and p.value == pytest.approx(SH_L_SETTING)
    lines = _log_of(proj, "非対称を試す")
    assert any("採りません" in line and "試験用のあり得ない値" in line for line in lines)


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
