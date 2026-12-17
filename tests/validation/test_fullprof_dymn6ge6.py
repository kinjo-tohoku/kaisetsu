"""実測の非整合の磁気回折データでの FullProf との比較: DyMn6Ge6(11 K、DMC、FullProf の例題 dy)。

円錐らせん(c 軸の向きの強磁性の成分 + ab 面内のらせん、伝播ベクトル (0, 0, 0.165))で、Dy と Mn の
両方が秩序する。FullProf の結果は `uv run python validation/fullprof/dymn6ge6_refinement.py` が
validation/reference/dymn6ge6_fullprof.json に書く。

- 反射ごとの計算強度の比較は、参照値だけで走る。FullProf は円錐の模型(Jbt = 5)、kaisetsu は
  超空間群 P62′2′(00γ) と Fourier 係数で書く。平均のモーメントが乗る主反射と、らせんの衛星反射の
  両方を比べる。
- 精密化の比較は、データ(dy.dat)が FullProf Suite の例題なのでリポジトリには無く、FullProf Suite が
  入っている計算機でだけ走る。
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from kaisetsu.reflections.modulated import modulated_magnetic_f2
from tests.conftest import load_reference

pytestmark = pytest.mark.validation

SCRIPT = Path(__file__).resolve().parents[2] / "validation" / "fullprof" / "dymn6ge6_refinement.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("dymn6ge6_refinement", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ratio_scatter(ref: dict[str, Any], structure: Any) -> tuple[float, float, float]:
    """FullProf の計算強度 / (多重度 × F² × Lorentz 因子 × CORR) のばらつき。

    2θ のなめらかな因子を除いてから測る。

    吸収の補正など 2θ だけで決まる因子は反射の種類によらないので、sin²θ の 3 次式で除く。
    戻り値は (全体の標準偏差, 最大のずれ, 主反射だけの標準偏差)。
    """
    rows = ref["reflections"]
    hkl = np.array([r["hkl"] for r in rows])
    order = np.array([r["m"] for r in rows])
    f2 = modulated_magnetic_f2(structure, hkl, order) / 100.0
    theta = np.radians([r["two_theta"] for r in rows]) / 2
    lorentz = 1.0 / (2.0 * np.sin(theta) ** 2 * np.cos(theta))
    i_calc = np.array([r["i_calc"] for r in rows])
    mult = np.array([r["multiplicity"] for r in rows])
    corr = np.array([r["corr"] for r in rows])
    ratio = i_calc / (mult * f2 * lorentz * corr)
    s2 = np.sin(theta) ** 2
    residual = ratio / np.polyval(np.polyfit(s2, ratio, 3), s2) - 1.0
    return float(residual.std()), float(np.abs(residual).max()), float(residual[order == 0].std())


def test_reflection_intensities_match_fullprof_for_main_and_satellite_reflections() -> None:
    """磁気の計算強度が、主反射(平均のモーメント)でも衛星(らせん)でも FullProf と同じ。

    同じ 2θ にある別の種類の反射の比が揃うので、円錐の模型から Fourier 係数への直し方(Dy と Mn の
    符号の関係、Mn の位相の約束)、6 回軸と 2 回軸による像の係数、希土類の磁気形状因子が合っている。
    """
    ref = load_reference("dymn6ge6_fullprof")
    script = _script()
    st = script.fullprof_model(ref)
    assert st.spacegroup.n_operations == 12 and st.modulation is not None
    assert len(st.expand()) == 13  # Dy 1、Mn 6、Ge 2 + 2 + 2
    orders = [r["m"] for r in ref["reflections"]]
    assert orders.count(0) >= 25 and len(orders) - orders.count(0) >= 60
    scatter, worst, main_only = _ratio_scatter(ref, st)
    assert scatter < 3e-3 and worst < 1e-2 and main_only < 5e-4
    # Mn の位相の符号を逆にすると合わない(約束の確認になっている)
    flipped = script._structure(
        (ref["cell"]["a"][0], ref["cell"]["c"][0]),
        ref["k_z"][0],
        ref["mn"]["z"][0],
        ref["ge3_z"][0],
        ref["b_overall"][0],
        script.cone_components(ref["dy"]["moment"][0], ref["dy"]["cone_angle"][0]),
        script.cone_components(
            ref["mn"]["moment"][0], ref["mn"]["cone_angle"][0], -ref["mn"]["phase"][0]
        ),
    )
    assert _ratio_scatter(ref, flipped)[0] > 0.05


def test_cone_model_parameters_follow_the_site_symmetry() -> None:
    """円錐らせんの模型の自由度: Dy は平均と円のらせんの振幅、Mn は平均と面内の 4 成分。"""
    from kaisetsu.api import Project

    ref = load_reference("dymn6ge6_fullprof")
    project = Project("p")
    project.add_phase(_script().fullprof_model(ref), name="D")
    ps = project.params

    def free(site: str) -> list[str]:
        return [
            p.name.rsplit(":", 1)[1]
            for p in ps
            if p.name.startswith(f"D:{site}:m") and not p.locked and p.tie is None
        ]

    assert free("Dy") == ["mz", "mxc1"]
    assert free("Mn") == ["mz", "mxc1", "myc1", "mxs1", "mys1"]
    # 射影しても FullProf の値のまま(模型が超空間群の対称性を満たしている)
    dy = ref["dy"]
    amplitude = dy["moment"][0] * math.sin(math.radians(dy["cone_angle"][0]))
    assert ps["D:Dy:mxc1"].value == pytest.approx(amplitude, abs=1e-9)
    assert ps["D:Dy:mys1"].value == pytest.approx(2 * amplitude / math.sqrt(3.0), abs=1e-9)
    assert not ps["D:mod:qz"].locked and ps["D:mod:qx"].locked and ps["D:mod:qy"].locked


@pytest.mark.slow
def test_refinement_of_measured_data_agrees_with_fullprof() -> None:
    script = _script()
    files = script.example_files()
    if files is None:
        pytest.skip("FullProf Suite の例題 dy がありません(KAISETSU_FULLPROF_DIR)")
    ref = load_reference("dymn6ge6_fullprof")
    mine = script.refine_with_kaisetsu(ref, files[1])
    assert mine["rwp"] < 0.05 and mine["chi2"] < ref["chi2"]
    # モーメントの大きさ(FullProf の標準不確かさの 2 倍以内)
    for site in ("dy", "mn"):
        value, esd = ref[site]["moment"]
        assert abs(mine[site]["moment"] - value) < 2 * esd, site
    # 円錐の半頂角(Dy)。FullProf は負の角度で書いている(らせんの振幅の符号)
    dy_cone = math.degrees(math.atan2(abs(mine["dy"]["helix"][0]), mine["dy"]["m0"][0]))
    assert abs(dy_cone - abs(ref["dy"]["cone_angle"][0])) < 2 * ref["dy"]["cone_angle"][1]
    # Dy と Mn の平均のモーメントは逆向き(フェリ磁性)
    assert mine["dy"]["m0"][0] > 0 > mine["mn"]["m0"][0]
    mn_m0 = ref["mn"]["moment"][0] * math.cos(math.radians(ref["mn"]["cone_angle"][0]))
    assert abs(mine["mn"]["m0"][0] - mn_m0) < 3 * mine["mn"]["m0"][1]
    # Mn のらせんの位相(0.5 を法として)。低角のピークの形の扱いで 0.004 ほど動く
    phase = ref["mn"]["phase"][0] % 0.5
    assert abs(mine["mn"]["phase"] % 0.5 - phase) < 0.008
    # 変調ベクトル。低角の衛星の位置で決まるので、非対称の補正の模型で 0.001 ほど動く
    # (補正なしで精密化すると 0.1650 になり、FullProf の 0.1651(4) と合う)
    assert abs(mine["k_z"][0] - ref["k_z"][0]) < 0.002
    assert 0.0 < mine["k_z"][1] < 0.001
    assert abs(mine["mn_z"][0] - ref["mn"]["z"][0]) < 4 * max(mine["mn_z"][1], ref["mn"]["z"][1])
