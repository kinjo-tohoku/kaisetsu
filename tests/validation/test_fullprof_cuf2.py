"""実測の磁気回折データでの FullProf との比較: CuF2(1 K、D1A、FullProf の例題 cuf1k)。

FullProf の結果は `uv run python validation/fullprof/cuf2_refinement.py` が
validation/reference/cuf2_fullprof.json に書く。データ(cuf1k.dat)は FullProf Suite の例題なので
リポジトリには無く、FullProf Suite が入っている計算機でだけ精密化のテストが走る。

CuF2 は単斜晶で、磁気の単位胞は 2a × b × 2c。FullProf は核の単位胞 + 伝播ベクトル (1/2, 0, 1/2)、
kaisetsu は磁気の単位胞と磁気空間群の操作で書く。
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from kaisetsu.api import AtomSite, Lattice, SpaceGroup, Structure
from tests.conftest import load_reference

pytestmark = pytest.mark.validation

SCRIPT = Path(__file__).resolve().parents[2] / "validation" / "fullprof" / "cuf2_refinement.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("cuf2_refinement", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_magnetic_cell_operations_reproduce_the_moments_listed_by_fullprof() -> None:
    """磁気の単位胞の操作で Cu を展開すると、FullProf の P1 の magCIF と同じ位置・向きになる。"""
    ref = load_reference("cuf2_fullprof")
    ops = _script().magnetic_operations(ref["copper_in_magnetic_cell"])
    sg = SpaceGroup.from_magnetic_symops(ops)
    assert sg.n_operations == 16 and int(np.sum(sg.time_reversals < 0)) == 8
    # 核の単位胞の並進 a、c は時間反転を伴い(反並進)、a + c は伴わない
    theta = {op.triplet: op.time_reversal for op in sg.operations}
    assert (theta["x+1/2,y,z"], theta["x,y,z+1/2"], theta["x+1/2,y,z+1/2"]) == (-1, -1, 1)
    a, b, c, _al, beta, _ga = ref["nuclear_cell"]
    st = Structure(
        Lattice.from_parameters([2 * a, b, 2 * c, 90.0, beta, 90.0]),
        sg,
        [AtomSite("Cu", "Cu2+", [0, 0, 0], moment=[0.0, 1.0, 0.0])],
    )
    ex = st.expand()
    mine = {
        tuple(round(float(v), 4) % 1.0 for v in pos): round(float(m[1]))
        for pos, m in zip(ex.positions, ex.moments, strict=True)
    }
    theirs = {
        tuple(round(float(v), 4) % 1.0 for v in cu["position"]): int(cu["sign"])
        for cu in ref["copper_in_magnetic_cell"]
    }
    assert len(theirs) == 8 and mine == theirs
    np.testing.assert_allclose(ex.moments[:, [0, 2]], 0.0, atol=1e-12)  # b 軸の向きだけ


@pytest.mark.slow
def test_cuf2_refinement_matches_fullprof() -> None:
    ref = load_reference("cuf2_fullprof")
    script = _script()
    files = script.example_files()
    if files is None:
        pytest.skip("FullProf Suite の例題 cuf1k がありません(KAISETSU_FULLPROF_DIR)")
    mine = script.refine_with_kaisetsu(ref, files[1])
    project = mine["project"]
    # モーメント: FullProf 0.757(10) μB。両方の標準不確かさを合わせた 3σ 以内
    sigma = math.hypot(ref["moment_b_esd"], mine["moment_b_esd"])
    assert 0.005 < mine["moment_b_esd"] < 0.03
    assert abs(abs(mine["moment_b"]) - ref["moment_b"]) < 3 * sigma
    assert mine["moment_size"] == pytest.approx(abs(mine["moment_b"]), abs=1e-9)
    # モデルで 0 の成分(a、c の向き)は動かさない
    assert not project.params["CuF2:Cu:mx"].vary and not project.params["CuF2:Cu:mz"].vary
    assert any("はモデルで 0 なので動かしません" in line for line in project.log)
    # F の座標: 4σ 以内
    for k in range(3):
        s = math.hypot(ref["f_position_esd"][k], mine["f_position_esd"][k])
        assert abs(mine["f_position"][k] - ref["f_position"][k]) < 4 * s, k
    # 格子定数: 相対 10⁻³ 以内(ピーク位置の補正のモデルが違い、5 × 10⁻⁴ ほどずれる)、β は 0.01° 以内
    for k in range(3):
        assert mine["nuclear_cell"][k] == pytest.approx(ref["nuclear_cell"][k], rel=1e-3)
    assert mine["nuclear_cell"][4] == pytest.approx(ref["nuclear_cell"][4], abs=0.01)
    # 異方的な歪み広がりを入れていない分、FullProf(Rwp 5.3%)より合い方は粗い
    assert mine["rwp"] < 0.08 and mine["chi2"] < 9.0
