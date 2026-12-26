"""標準手順の「残差のこぶを背景に試す」: ガラスキャピラリのような広いこぶを背景のハンプにして採る。

合成 LaB6(最大 3000、背景 20)に幅 10° のガウスのこぶ(高さ 900)を乗せたデータで、
(1) 標準手順がこぶを見つけてハンプを採用し雑音だけが残ること、(2) こぶの無いデータでは
ハンプを足さないこと、(3) 人が「背景の設定」で足したハンプが「スケールと背景」で動くこと、
(4) 試行がエラーになったとき・候補が 1 つずつ外れたときの扱いを確かめる。
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import CWInstrument, Project, Radiation, SampleGeometry, Structure
from kaisetsu.errors import PatternSizeError
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.refine import recipe as recipe_mod
from kaisetsu.refine.recipe import Recipe, standard_recipe
from kaisetsu.refine.residual import ResidualFeatures

ROOT = Path(__file__).resolve().parents[2]
LAB6_CIF = ROOT / "data" / "public" / "lab6" / "LaB6_COD1000055.cif"
HUMP_CENTER, HUMP_FWHM, HUMP_HEIGHT = 40.0, 10.0, 900.0


def _widths() -> dict[str, float]:
    return {"u": 0.004, "v": -0.003, "w": 0.004, "x": 0.02, "y": 0.02}


def _synthetic(with_hump: bool, seed: int = 3) -> PowderData:
    st = Structure.from_cif(str(LAB6_CIF))
    truth = CWInstrument(Radiation.xray(1.54056, 1.5444, 0.5), **_widths())
    x = np.arange(20.0, 75.0, 0.02)
    sim = Project("sim")
    sim.add_phase(st.copy(), name="L")
    sim.add_histogram(PowderData(x, np.ones_like(x)), truth, SampleGeometry(), n_background=2)
    sim.build_parameters()
    y_peaks = sim.calculate(0).y_bragg
    y_true = 3000.0 * y_peaks / y_peaks.max() + 20.0 + 0.3 * x
    if with_hump:
        sigma = HUMP_FWHM / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        y_true = y_true + HUMP_HEIGHT * np.exp(-0.5 * ((x - HUMP_CENTER) / sigma) ** 2)
    y = np.random.default_rng(seed).poisson(y_true).astype(np.float64)
    return PowderData(x, y)


def _project(data: PowderData, n_background: int = 4) -> Project:
    proj = Project("fit")
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    proj.add_histogram(
        data,
        CWInstrument(Radiation.xray(1.54056, 1.5444, 0.5), **_widths()),
        SampleGeometry(),
        n_background=n_background,
    )
    proj.build_parameters()
    return proj


def _recipe(**kw: bool) -> object:
    return standard_recipe("*", "h0", coordinates=False, adp=False, try_no_kalpha2=False, **kw)


def _hump_values(proj: Project) -> dict[str, float]:
    return {q.name.split(":")[-1]: q.value for q in proj.params if ":hump0:" in q.name}


def test_hump_trial_adopts_glass_hump() -> None:
    proj = _project(_synthetic(with_hump=True))
    _recipe().run(proj)  # type: ignore[attr-defined]
    assert any("背景のガウスのハンプにしました" in line for line in proj.log)
    hv = _hump_values(proj)
    assert abs(hv["center"] - HUMP_CENTER) < 1.0
    assert abs(hv["fwhm"] - HUMP_FWHM) < 2.0
    assert abs(hv["height"] - HUMP_HEIGHT) < 0.2 * HUMP_HEIGHT
    assert proj.rfactors()["total"].chi2 < 1.6  # 雑音だけが残る
    # 採用したハンプは以後の段階でも動く(最終段階で自由のまま)
    assert all(q.vary for q in proj.params if ":hump0:" in q.name)


def test_hump_trial_leaves_clean_data_alone() -> None:
    proj = _project(_synthetic(with_hump=False))
    _recipe().run(proj)  # type: ignore[attr-defined]
    assert not any(":hump" in q.name for q in proj.params)
    assert any("広いこぶは無いので飛ばします" in line for line in proj.log) or any(
        "ハンプにしても良くなりません" in line for line in proj.log
    )
    assert proj.rfactors()["total"].chi2 < 1.6


def test_manual_hump_is_refined_in_background_step() -> None:
    """「背景の設定」で粗く足したハンプが、標準手順で正しい位置・幅に動く(以前は動かなかった)。"""
    proj = _project(_synthetic(with_hump=True))
    proj.add_hump(0, HUMP_CENTER - 3.0, HUMP_FWHM * 0.6, 0.5 * HUMP_HEIGHT)
    _recipe(humps=False).run(proj)  # type: ignore[attr-defined]
    hv = _hump_values(proj)
    assert abs(hv["center"] - HUMP_CENTER) < 1.0
    assert abs(hv["fwhm"] - HUMP_FWHM) < 2.0
    assert proj.rfactors()["total"].chi2 < 1.6


# ---------------------------------------------------------------- 試行がうまくいかないとき
def _background_fitted(proj: Project) -> Project:
    proj.vary("h0:bkg:*", "h0:L:scale")
    proj.refine(max_cycles=10)
    return proj


def _run_trial(proj: Project, kind: str) -> list[str]:
    """試行の段階だけを走らせ、手順がログに足した行を返す。"""
    recipe = Recipe("標準")
    recipe.add("試行", [], 10, kind=kind)
    recipe.run(proj, reset=False)
    return recipe.messages


@pytest.mark.parametrize(
    ("kind", "error", "goes_on"),
    [
        ("hump_trial", "こぶをハンプにする試行でエラー(大きすぎます)", "ハンプ無しのまま進めます"),
        ("kalpha2_trial", "Kα2 なしの試行でエラー(大きすぎます)", "Kα2 ありのまま進めます"),
    ],
    ids=["hump", "kalpha2"],
)
def test_a_trial_that_fails_reports_only_the_error(
    kind: str, error: str, goes_on: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """試行の精密化がエラーになったら、そのことだけを伝える。

    以前は、エラーの行に続けて「良くなりません(Rwp 69.04% → inf%)」とも出ていた。
    """
    proj = _background_fitted(_project(_synthetic(with_hump=True)))
    before = proj.snapshot()

    def fail(**_kw: object) -> object:
        raise PatternSizeError("大きすぎます")

    monkeypatch.setattr(proj, "refine", fail)
    lines = _run_trial(proj, kind)
    assert len(lines) == 1 and error in lines[0] and goes_on in lines[0]
    assert "inf" not in lines[0] and "良くなりません" not in lines[0]
    # モデルは試行の前のまま
    assert proj.snapshot() == before and proj.histograms[0].humps == []
    inst = proj.histograms[0].instrument
    assert isinstance(inst, CWInstrument) and inst.radiation.ratio2 == 0.5


def _with_false_bumps(monkeypatch: pytest.MonkeyPatch, centers: tuple[float, ...]) -> None:
    """残差の点検が、本物のこぶの前に centers のにせのこぶも挙げるようにする。"""
    real = recipe_mod.find_residual_features

    def find(project: Project, hist: int = 0, **kw: float) -> ResidualFeatures:
        feats = real(project, hist, **kw)
        false = [dataclasses.replace(feats.humps[0], center=c) for c in centers]
        return dataclasses.replace(feats, humps=[*false, feats.humps[0]])

    monkeypatch.setattr(recipe_mod, "find_residual_features", find)


def _shrink_first_hump(proj: Project, monkeypatch: pytest.MonkeyPatch, times: int) -> None:
    """精密化のたびに、先頭のハンプの幅が下限まで縮むようにする(times 回まで。あとは本物)。"""
    real = proj.refine
    calls = {"n": 0}

    def refine(**kw: object) -> object:
        calls["n"] += 1
        if calls["n"] > times:
            return real(**kw)  # type: ignore[arg-type]
        width = proj.params["h0:hump0:fwhm"]
        width.value = width.min
        width.apply()
        proj.invalidate_results()
        return object()

    monkeypatch.setattr(proj, "refine", refine)


def test_every_remaining_bump_gets_its_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """にせのこぶが 1 回に 1 つずつ外れても、最後に残った本物のこぶまで試す。

    以前はやり直しが 1 回だけだったので、2 回続けて 1 つずつ外れると、残ったこぶを試さないまま
    「良くなりません(Rwp … → inf%)」と報告していた。
    """
    _with_false_bumps(monkeypatch, (25.0, 65.0))
    proj = _background_fitted(_project(_synthetic(with_hump=True)))
    _shrink_first_hump(proj, monkeypatch, times=2)
    lines = _run_trial(proj, "hump_trial")
    assert len(lines) == 2
    assert "25.0" in lines[0] and "65.0" in lines[0] and "ハンプにはしません" in lines[0]
    assert "背景のガウスのハンプにしました" in lines[1]
    assert len(proj.histograms[0].humps) == 1
    assert abs(proj.histograms[0].humps[0].center - HUMP_CENTER) < 1.0


def test_when_every_bump_shrinks_no_hump_is_added(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_false_bumps(monkeypatch, (25.0, 65.0))
    proj = _background_fitted(_project(_synthetic(with_hump=True)))
    _shrink_first_hump(proj, monkeypatch, times=99)
    lines = _run_trial(proj, "hump_trial")
    assert len(lines) == 1 and "ハンプにはしません" in lines[0]
    assert proj.histograms[0].humps == []
