"""実測の磁気回折データでの FullProf との比較: Ho2BaNiO5(1.4 K、D1B、FullProf の例題 hobk3)。

希土類(Ho3+)と 3d(Ni2+)の両方が磁気秩序する例。FullProf の結果は
`uv run python validation/fullprof/ho2banio5_refinement.py` が
validation/reference/ho2banio5_fullprof.json に書く。

- 反射ごとの計算強度の比較は、参照値だけで走る。FullProf は核の単位胞 + 伝播ベクトル (1/2, 0, 1/2)、
  kaisetsu は磁気の単位胞 2a × b × 2c と磁気空間群の操作 32 個で書く。
- 精密化の比較は、データ(hobk.dat、D1B 形式)が FullProf Suite の例題なのでリポジトリには無く、
  FullProf Suite が入っている計算機でだけ走る。データは tools/d1b_to_xye.py の読み込みで直す。
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from kaisetsu.api import Radiation
from kaisetsu.reflections.magnetic import magnetic_structure_factor_squared
from kaisetsu.reflections.structure_factor import powder_structure_factor_squared
from tests.conftest import load_reference

pytestmark = pytest.mark.validation

SCRIPT = Path(__file__).resolve().parents[2] / "validation" / "fullprof" / "ho2banio5_refinement.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ho2banio5_refinement", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reflection_intensities_match_fullprof_for_nuclear_and_magnetic() -> None:
    """FullProf の計算強度 / (多重度 × ローレンツ因子 × kaisetsu の F²)が、全部の反射で同じ定数。

    核の反射も磁気の反射も同じ定数なので、磁気の単位胞への書き直し(反並進と時間反転の割り当て)、
    モーメントの大きさの絶対値、希土類の磁気形状因子が FullProf と同じ。
    """
    ref = load_reference("ho2banio5_fullprof")
    st = _script().fullprof_model(ref)
    assert st.spacegroup.n_operations == 32
    assert int(np.sum(st.spacegroup.time_reversals < 0)) == 16
    rows = ref["reflections"]
    # 核の単位胞の指数(磁気反射は半整数)→ 磁気の単位胞 2a × b × 2c の指数
    hkl = np.array(
        [[round(2 * r["index"][0]), round(r["index"][1]), round(2 * r["index"][2])] for r in rows]
    )
    magnetic = np.array([r["magnetic"] for r in rows])
    assert np.all((hkl[magnetic, 0] % 2 == 1) & (hkl[magnetic, 2] % 2 == 1))  # k = (1/2, 0, 1/2)
    f2 = powder_structure_factor_squared(st, hkl, Radiation.neutron(ref["wavelength"]))
    theta = np.radians([r["two_theta"] for r in rows]) / 2
    lorentz = 1.0 / (np.sin(theta) * np.sin(2 * theta))
    i_calc = np.array([r["i_calc"] for r in rows])
    mult = np.array([r["multiplicity"] for r in rows])
    # 測定範囲の端(89.8°)にかかる反射は、FullProf の計算強度が範囲内の分だけになるので外す
    inside = np.array([r["two_theta"] for r in rows]) < 88.0
    strong = (i_calc > 0.01 * i_calc.max()) & inside
    assert np.count_nonzero(strong & magnetic) >= 10 and np.count_nonzero(strong & ~magnetic) >= 10
    ratio = i_calc[strong] / (mult[strong] * lorentz[strong] * f2[strong])
    nuclear_ratio = float(np.median(ratio[~magnetic[strong]]))
    # 核: 同じ定数(FullProf の出力の桁の範囲)
    np.testing.assert_allclose(ratio[~magnetic[strong]], nuclear_ratio, rtol=2e-3)
    # 磁気: 同じ定数。Ho3+ の磁気形状因子の係数の取り方(FullProf はまとめた係数)の分だけ幅を見る
    np.testing.assert_allclose(ratio[magnetic[strong]], nuclear_ratio, rtol=8e-3)
    # 磁気反射の強度は磁気散乱だけ(核の構造因子は 0)
    mag_only = magnetic_structure_factor_squared(st, hkl[magnetic])
    np.testing.assert_allclose(f2[magnetic], mag_only, rtol=1e-9, atol=1e-9 * f2.max())


@pytest.mark.slow
def test_ho2banio5_refinement_matches_fullprof() -> None:
    ref = load_reference("ho2banio5_fullprof")
    script = _script()
    files = script.example_files()
    if files is None:
        pytest.skip("FullProf Suite の例題 hobk3 がありません(KAISETSU_FULLPROF_DIR)")
    mine = script.refine_with_kaisetsu(ref, files[1])
    # モーメント(a の向き、c の向き、大きさ): 両方の標準不確かさを合わせた 3σ 以内
    for site, name in (("Ho", "HO"), ("Ni", "NI")):
        for k in (0, 2, 3):
            sigma = math.hypot(ref["moments_esd"][name][k], mine["moments_esd"][site][k])
            assert abs(mine["moments"][site][k] - ref["moments"][name][k]) < 3 * sigma, (site, k)
    assert mine["moments_esd"]["Ho"][3] < 0.1 and mine["moments_esd"]["Ni"][3] < 0.15
    # 座標: 3σ 以内
    for value, esd, name, k in (
        (*mine["ho_z"], "HO", 2),
        (*mine["o1_y"], "O1", 1),
        (*mine["o1_z"], "O1", 2),
    ):
        sigma = math.hypot(esd, ref["atoms_esd"][name][k])
        assert abs(value - ref["atoms"][name][k]) < 3 * sigma, (name, k)
    for k in range(3):
        assert mine["nuclear_cell"][k] == pytest.approx(ref["nuclear_cell"][k], rel=5e-4)
    # 合い方は FullProf(Rwp 5.1%)と同じくらい
    assert mine["rwp"] < 0.06
