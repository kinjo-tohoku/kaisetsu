"""変調構造(非整合を含む): 超空間の対称操作、構造因子、反射の一覧、CIF、精密化のパラメータ。

式の独立な確認は 2 つ。(1) 整合な q で原子を全部並べた明示的なスーパーセルの構造因子(ふつうの
構造因子の関数)と比べる。(2) 3 次元の対称操作を実空間の原子の並びに掛けると、内部座標を
t′ = ε t + τ − q·v にずらした同じ構造になることを確かめる。
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    CWInstrument,
    Lattice,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
)
from kaisetsu.crystal.cif import read_structure, write_structure
from kaisetsu.crystal.modulation import (
    Modulation,
    expand_modulation,
    parse_superspace_operation,
    superspace_group,
    superspace_triplets,
    wave_constraint_projector,
)
from kaisetsu.io.project import clone_project
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.reflections.magnetic import magnetic_structure_factor_squared
from kaisetsu.reflections.modulated import (
    generate_modulated_reflections,
    modulated_magnetic_f2,
    modulated_powder_f2,
    modulated_structure_factor_parts,
    satellite_suffix,
)
from kaisetsu.reflections.structure_factor import structure_factor_parts

#: c 軸の向きのスピン密度波(q = (0, 0, γ))を許す直方晶の磁気の超空間群。θ = +1 の操作を並べ、
#: 中心化で時間反転と x4 の半周期の並進の組を足す
SDW_OPS = [
    "x1,x2,x3,x4,+1",
    "-x1,-x2,x3,x4,+1",
    "x1,-x2,-x3,-x4+1/2,+1",
    "-x1,x2,-x3,-x4+1/2,+1",
    "-x1,-x2,-x3,-x4,+1",
    "x1,x2,-x3,-x4,+1",
    "-x1,x2,x3,x4+1/2,+1",
    "x1,-x2,x3,x4+1/2,+1",
]
SDW_CENTERINGS = ["x1,x2,x3,x4,+1", "x1,x2,x3,x4+1/2,-1"]


def _wave(cos: np.ndarray | None, sin: np.ndarray | None, x: float) -> np.ndarray:
    out = np.zeros(3)
    if cos is None or sin is None:
        return out
    for n in range(len(cos)):
        arg = 2 * np.pi * (n + 1) * x
        out = out + cos[n] * np.cos(arg) + sin[n] * np.sin(arg)
    return out


# ---------------------------------------------------------------------------
# 超空間の対称操作
# ---------------------------------------------------------------------------
def test_parse_superspace_operation() -> None:
    op = parse_superspace_operation("-x1, x2+1/2, -x3, -x4+1/2")
    assert op.op.triplet == "-x,y+1/2,-z"
    assert (op.epsilon, op.tau, op.time_reversal, op.mixing) == (-1, 0.5, 1, (0, 0, 0))
    magnetic = parse_superspace_operation("x1,x2,x3,x4+1/2,-1")
    assert (magnetic.epsilon, magnetic.tau, magnetic.time_reversal) == (1, 0.5, -1)
    # 小数の並進も、符号まで分数と同じに読む(以前は -0.25 を「-0」と「.25」に分けて +0.25 と読んだ)
    for text in ("x1-0.25,x2,x3,-0.25+x4", "x1-1/4,x2,x3,x4-1/4", "x1-.25,x2,x3,x4 - .25"):
        shifted = parse_superspace_operation(text)
        np.testing.assert_allclose(shifted.op.trans, [0.75, 0.0, 0.0])
        assert shifted.tau == 0.75
    # q に有理数の成分がある設定: x4 の式に x1〜x3 が整数の係数で混ざる
    mixed = parse_superspace_operation("-x1,-x2,x3,-x1+x4")
    assert (mixed.epsilon, mixed.mixing) == (1, (-1, 0, 0))


@pytest.mark.parametrize(
    "text",
    [
        "x1,x2,x3",
        "x1,x2,x3,2x4",
        "x1,x2,x3+x4,x4",
        "x1,x2,x3,x4,2",
        "x1,x2,,x4",
        "x1x2,x2,x3,x4",  # 項のあいだに符号が無い
        "x1,x2,x3,x4 1/2",
    ],
)
def test_parse_superspace_operation_rejects_bad_text(text: str) -> None:
    with pytest.raises(ValueError):
        parse_superspace_operation(text)


def test_superspace_group_orders_tau_like_the_space_group() -> None:
    ops = ["x1,x2,x3,x4", "x1,-x2,x3,x4+1/2", "-x1,-x2,-x3,-x4", "-x1,x2,-x3,-x4+1/2"]
    sg, mod = superspace_group(ops, [0.21, 0.0, 0.137], max_order=2)
    assert sg.n_operations == 4 and mod.max_order == 2 and not mod.time_reversal_shift
    by_triplet = dict(zip([o.triplet for o in sg.operations], mod.taus(sg), strict=True))
    assert by_triplet["x,-y,z"] == pytest.approx(0.5)
    assert by_triplet["-x,-y,-z"] == pytest.approx(0.0)
    eps = dict(zip([o.triplet for o in sg.operations], mod.epsilons(sg), strict=True))
    assert eps["x,-y,z"] == 1 and eps["-x,-y,-z"] == -1
    # 書き出した操作から同じ群に戻る
    again, mod2 = superspace_group(superspace_triplets(sg, mod), mod.q)
    assert again.n_operations == 4
    np.testing.assert_allclose(mod2.taus(again), mod.taus(sg))


def test_superspace_group_rejects_inconsistent_operations() -> None:
    # 鏡映 2 回で x4 が 2/3 ずれる(恒等操作に x4 の並進が付いてしまう)
    with pytest.raises(ValueError, match="複数"):
        superspace_group(["x1,x2,x3,x4", "x1,-x2,x3,x4+1/3"], [0.2, 0.0, 0.1])
    # q を ±q に移さない操作
    with pytest.raises(ValueError, match="移りません"):
        superspace_group(
            ["x1,x2,x3,x4", "-x2,x1,x3,x4", "-x1,-x2,x3,x4", "x2,-x1,x3,x4"], [0.2, 0.0, 0.1]
        )
    # x4 の向きが q と合わない
    with pytest.raises(ValueError, match="合いません"):
        superspace_group(["x1,x2,x3,x4", "-x1,-x2,-x3,x4"], [0.2, 0.0, 0.1])
    # 整合(成分が 0 か 1/2)
    with pytest.raises(ValueError, match="整合"):
        superspace_group(["x1,x2,x3,x4", "-x1,-x2,x3,x4"], [0.5, 0.0, 0.5])


def test_superspace_group_from_generators() -> None:
    """生成元だけから、全部の操作と x4 の並進が決まる。"""
    # 6 回軸(x4 の 1/6 周期の並進)と、a 軸に沿った 2 回軸(時間反転つき): P62′2′(00γ)
    sg, mod = superspace_group(
        ["x1-x2,x1,x3,x4+1/6,+1", "x1-x2,-x2,-x3,-x4+1/2,-1"], [0.0, 0.0, 0.165]
    )
    assert sg.n_operations == 12 and int(np.sum(sg.time_reversals < 0)) == 6
    tau = dict(zip([o.triplet for o in sg.operations], mod.taus(sg), strict=True))
    assert tau["-x,-y,z"] == pytest.approx(0.5)  # 6 回軸の 3 乗
    assert tau["-y,x-y,z"] == pytest.approx(1 / 3)
    # 全部の操作を書いたときと同じ群
    full, mod_full = superspace_group(superspace_triplets(sg, mod, magnetic=True), mod.q)
    assert [o.triplet for o in full.operations] == [o.triplet for o in sg.operations]
    np.testing.assert_allclose(mod_full.taus(full), mod.taus(sg), atol=1e-6)
    # 時間反転と x4 の半周期の並進の組も生成元に書ける
    gray, mod_gray = superspace_group(
        ["-x1,-x2,-x3,-x4", "x1,x2,x3,x4+1/2,-1"], [0.0, 0.1, 0.283], max_order=1
    )
    assert gray.n_operations == 2 and mod_gray.time_reversal_shift
    # x4 の並進が無理数的だと群が閉じない
    with pytest.raises(ValueError, match="超空間群"):
        superspace_group(["x1,x2,x3,x4", "x1-x2,x1,x3,x4+0.123"], [0.0, 0.0, 0.165])


def test_time_reversal_with_half_shift_is_kept_as_a_flag() -> None:
    sg, mod = superspace_group(SDW_OPS, [0.0, 0.0, 0.283], centerings=SDW_CENTERINGS)
    assert sg.n_operations == 8 and mod.time_reversal_shift
    assert not sg.has_time_reversal  # θ = +1 の操作を残す
    lat = Lattice.from_parameters([4.2, 5.1, 6.3, 90, 90, 90])
    # モーメントは奇数次だけ、変位は偶数次だけ
    for harmonic, moment_free, displacement_free in ((1, 1, 0), (2, 0, 6), (3, 1, 0)):
        pm = wave_constraint_projector(sg, mod, [0, 0, 0], harmonic, lattice=lat, magnetic=True)
        pd = wave_constraint_projector(sg, mod, [0.3, 0.2, 0.1], harmonic, lattice=lat)
        assert round(float(np.trace(pm))) == moment_free
        assert round(float(np.trace(pd))) == displacement_free
    # (0, 0, 0) で許されるのは c 軸の向きの余弦の波だけ
    pm = wave_constraint_projector(sg, mod, [0, 0, 0], 1, lattice=lat, magnetic=True)
    np.testing.assert_allclose(
        pm @ np.array([0.3, 0.5, 1.2, 0.4, 0.6, 0.9]), [0, 0, 1.2, 0, 0, 0], atol=1e-12
    )
    # 書き出すと 16 個(θ = ±1 の対)になり、読み直すと同じ群に戻る
    texts = superspace_triplets(sg, mod, magnetic=True)
    assert len(texts) == 16 and "x1,x2,x3,x4+1/2,-1" in texts
    again, mod2 = superspace_group(texts, mod.q)
    assert again.n_operations == 8 and mod2.time_reversal_shift


def test_same_operation_with_two_shifts_is_rejected() -> None:
    with pytest.raises(ValueError, match="複数"):
        superspace_group(["x1,x2,x3,x4", "x1,x2,x3,x4+1/2"], [0.0, 0.0, 0.283])


# ---------------------------------------------------------------------------
# 構造因子: 明示的なスーパーセルとの比較
# ---------------------------------------------------------------------------
def test_structure_factors_match_an_explicit_supercell() -> None:
    # 周期の短いスーパーセル(11 倍)では、9 次の衛星が ∓2 次と同じ位置に重なって 5e-6 の差が出る
    # (整合な構造の本物の効果)。23 倍なら重なるのは 21 次以上で、差は丸めの大きさになる
    n_cells = 23
    cell = [4.0, 5.0, 6.0, 90.0, 97.0, 90.0]
    p1 = SpaceGroup.from_symbol("P 1")
    q = np.array([0.0, 0.0, 3.0 / n_cells])
    sites = [
        AtomSite(
            "Fe",
            "Fe3+",
            [0.1, 0.2, 0.3],
            u_iso=0.004,
            moment=[0.3, 0.0, 0.2],
            displacement_cos=[[0.02, 0.01, 0.015], [0.004, 0.0, -0.003]],
            displacement_sin=[[-0.01, 0.02, 0.005], [0.0, 0.002, 0.001]],
            moment_cos=[[1.5, 0.2, -0.4]],
            moment_sin=[[0.3, 1.1, 0.6]],
        ),
        AtomSite(
            "O",
            "O",
            [0.6, 0.7, 0.15],
            u_iso=0.006,
            displacement_cos=[[0.0, 0.012, 0.0]],
            displacement_sin=[[0.008, 0.0, -0.01]],
        ),
    ]
    modulated = Structure(
        Lattice.from_parameters(cell), p1, sites, modulation=Modulation(q, max_order=2)
    )
    super_sites = []
    for site in sites:
        for cell_index in range(n_cells):
            base = site.position + np.array([0, 0, cell_index])
            x4 = float(q @ base) + 0.137  # 強度は内部座標の原点 t によらない
            pos = base + _wave(site.displacement_cos, site.displacement_sin, x4)
            moment = None
            if site.moment is not None:
                moment = site.moment + _wave(site.moment_cos, site.moment_sin, x4)
            super_sites.append(
                AtomSite(
                    f"{site.label}{cell_index}",
                    site.species,
                    [pos[0], pos[1], pos[2] / n_cells],
                    u_iso=site.u_iso,
                    moment=moment,
                )
            )
    supercell = Structure(
        Lattice.from_parameters([cell[0], cell[1], cell[2] * n_cells, *cell[3:]]), p1, super_sites
    )
    hkl = np.random.default_rng(0).integers(-3, 4, size=(40, 3))
    for m in (0, 1, -1, 2, -2):
        sat = np.full(len(hkl), m)
        hkl_super = np.column_stack([hkl[:, 0], hkl[:, 1], n_cells * hkl[:, 2] + 3 * m])
        for rad in (Radiation.xray(1.5406), Radiation.neutron(1.5)):
            a, b = modulated_structure_factor_parts(modulated, hkl, sat, rad)
            a_sup, b_sup = structure_factor_parts(supercell, hkl_super, rad)
            f_sup = np.abs(a_sup + 1j * b_sup) / n_cells
            np.testing.assert_allclose(np.abs(a + 1j * b), f_sup, atol=1e-9 * f_sup.max())
        mag = modulated_magnetic_f2(modulated, hkl, sat)
        mag_sup = magnetic_structure_factor_squared(supercell, hkl_super) / n_cells**2
        np.testing.assert_allclose(mag, mag_sup, atol=1e-9 * mag_sup.max())
        if m:
            assert mag_sup.max() > 0.01 and f_sup.max() > 0.1  # 衛星に強度がある


# ---------------------------------------------------------------------------
# 対称操作による変換: 実空間の不変性、等価な反射、消滅則
# ---------------------------------------------------------------------------
def _atoms_at(st: Structure, t0: float, cells: tuple[int, int, int]) -> list[Any]:
    """整合な近似の q で並べた全部の原子の (サイト番号, 位置, モーメントの直交成分)。"""
    assert st.modulation is not None
    ex = st.expand()
    waves = expand_modulation(st, ex)
    out = []
    for a in range(len(ex)):
        for shift in itertools.product(*(range(n) for n in cells)):
            basic = ex.positions[a] + np.array(shift)
            x4 = np.array([st.modulation.q @ basic + t0])
            out.append(
                (
                    int(ex.site_index[a]),
                    basic + waves.displacements_at(x4)[a, 0],
                    ex.moments[a] + waves.moments_at(x4)[a, 0],
                )
            )
    return out


def _same_structure(set_a: list[Any], set_b: list[Any], cells: Any, lat: Lattice) -> bool:
    size = np.array(cells, dtype=float)
    used = np.zeros(len(set_b), dtype=bool)
    pos_b = np.array([p for _, p, _ in set_b])
    for kind, p, m in set_a:
        d = pos_b - p
        d -= np.round(d / size) * size
        dist = np.linalg.norm(lat.cartesian(d), axis=1)
        j = int(np.argmin(np.where(used, np.inf, dist)))
        if dist[j] > 1e-6 or set_b[j][0] != kind or np.linalg.norm(set_b[j][2] - m) > 1e-6:
            return False
        used[j] = True
    return True


SYMMETRY_CASES: dict[str, dict[str, Any]] = {
    # 単斜 P2/m(α0γ)0s: 鏡映に x4 の半周期の並進
    "P2/m(a0g)0s": {
        "cell": [5.0, 6.0, 7.0, 90.0, 100.0, 90.0],
        "ops": ["x1,x2,x3,x4", "x1,-x2,x3,x4+1/2", "-x1,-x2,-x3,-x4", "-x1,x2,-x3,-x4+1/2"],
        "q": [1 / 5, 0.0, 1 / 7],
        "cells": (5, 1, 7),
        "sites": [
            ("A", "Fe", [0.12, 0.21, 0.33], None),
            ("B", "O", [0.4, 0.0, 0.1], None),  # 鏡映面の上
        ],
    },
    # 磁気: 時間反転つきの鏡映
    "Pmm2(00g) magnetic": {
        "cell": [4.0, 5.0, 6.0, 90.0, 90.0, 90.0],
        "ops": [
            "x1,x2,x3,x4,+1",
            "-x1,x2,x3,x4+1/2,-1",
            "x1,-x2,x3,x4,+1",
            "-x1,-x2,x3,x4+1/2,-1",
        ],
        "q": [0.0, 0.0, 2 / 9],
        "cells": (1, 1, 9),
        "sites": [
            ("M", "Mn2+", [0.13, 0.22, 0.1], [0.2, 0.1, 0.3]),
            ("S", "Mn2+", [0.0, 0.3, 0.4], [0.3, 0.2, 0.1]),  # 鏡映面 x = 0 の上
        ],
    },
    # 正方 P4(00γ)q: 4 回軸に x4 の 1/4 周期の並進
    "P4(00g)q": {
        "cell": [5.0, 5.0, 7.0, 90.0, 90.0, 90.0],
        "ops": ["x1,x2,x3,x4", "-x2,x1,x3,x4+1/4", "-x1,-x2,x3,x4+1/2", "x2,-x1,x3,x4+3/4"],
        "q": [0.0, 0.0, 3 / 8],
        "cells": (1, 1, 8),
        "sites": [
            ("A", "Fe", [0.15, 0.27, 0.2], None),
            ("C", "O", [0.0, 0.0, 0.4], None),  # 4 回軸の上
        ],
    },
    # q = (1/2, 0, γ): 2 回軸で q → q − a*、鏡映で q → −q + a*(x4 の式に x1 が混ざる)
    "P112/m(1/2 0 g)": {
        "cell": [5.0, 6.0, 7.0, 90.0, 90.0, 100.0],
        "ops": ["x1,x2,x3,x4", "-x1,-x2,x3,-x1+x4", "-x1,-x2,-x3,-x4", "x1,x2,-x3,x1-x4"],
        "q": [0.5, 0.0, 2 / 9],
        "cells": (2, 1, 9),
        "sites": [
            ("A", "Fe", [0.12, 0.21, 0.33], None),
            ("B", "O", [0.4, 0.15, 0.0], None),  # 鏡映面の上
            ("C", "O", [0.0, 0.5, 0.3], None),  # 2 回軸の上
        ],
    },
    # 同じ q で、x4 の並進と時間反転つき
    "P112'/m(1/2 0 g) magnetic": {
        "cell": [5.0, 6.0, 7.0, 90.0, 90.0, 100.0],
        "ops": [
            "x1,x2,x3,x4,+1",
            "-x1,-x2,x3,-x1+x4+1/2,-1",
            "-x1,-x2,-x3,-x4,+1",
            "x1,x2,-x3,x1-x4+1/2,-1",
        ],
        "q": [0.5, 0.0, 2 / 9],
        "cells": (2, 1, 9),
        "sites": [
            ("M", "Mn2+", [0.13, 0.22, 0.1], [0.2, 0.1, 0.3]),
            ("S", "Mn2+", [0.3, 0.1, 0.0], [0.3, 0.2, 0.1]),  # 鏡映面の上
        ],
    },
}


def _symmetry_case(name: str) -> Structure:
    case = SYMMETRY_CASES[name]
    sg, mod = superspace_group(case["ops"], case["q"], max_order=1)
    rng = np.random.default_rng(5)
    sites = []
    for label, species, xyz, moment in case["sites"]:
        extra: dict[str, Any] = {}
        if moment is not None:
            extra = {
                "moment": moment,
                "moment_cos": np.round(rng.uniform(-1, 1, (1, 3)), 2),
                "moment_sin": np.round(rng.uniform(-1, 1, (1, 3)), 2),
            }
        sites.append(
            AtomSite(
                label,
                species,
                xyz,
                u_iso=0.005,
                displacement_cos=np.round(rng.uniform(-0.02, 0.02, (1, 3)), 4),
                displacement_sin=np.round(rng.uniform(-0.02, 0.02, (1, 3)), 4),
                **extra,
            )
        )
    return Structure(Lattice.from_parameters(case["cell"]), sg, sites, modulation=mod)


@pytest.mark.parametrize("name", list(SYMMETRY_CASES))
def test_symmetry_operations_shift_the_internal_coordinate(name: str) -> None:
    st = _symmetry_case(name)
    mod, sg, lat = st.modulation, st.spacegroup, st.lattice
    assert mod is not None
    cells = SYMMETRY_CASES[name]["cells"]
    eps, tau = mod.epsilons(sg), mod.taus(sg)
    t0 = 0.083
    base = _atoms_at(st, t0, cells)
    for k, op in enumerate(sg.operations):
        det = round(float(np.linalg.det(op.rot)))
        moved = []
        for kind, pos, moment in base:
            m_lat = np.linalg.solve(lat.orthogonalization_matrix, moment)
            m_new = lat.cartesian(op.time_reversal * det * (op.rot @ m_lat))
            moved.append((kind, op.rot @ pos + op.trans, m_new))
        target = _atoms_at(st, eps[k] * t0 + tau[k] - mod.q @ op.trans, cells)
        assert _same_structure(moved, target, cells, lat), op.triplet


@pytest.mark.parametrize("name", list(SYMMETRY_CASES))
def test_equivalent_reflections_and_absences(name: str) -> None:
    st = _symmetry_case(name)
    mod, sg, lat = st.modulation, st.spacegroup, st.lattice
    assert mod is not None
    eps, mixing = mod.epsilons(sg), mod.mixing(sg)
    rad = Radiation.neutron(1.5)
    refl = generate_modulated_reflections(st, 1.4, magnetic=st.is_magnetic)
    assert refl.satellite is not None and np.any(refl.satellite != 0)
    f2 = modulated_powder_f2(st, refl.hkl, refl.satellite, rad)
    listed = set()
    for i, (h, m) in enumerate(zip(refl.hkl, refl.satellite, strict=True)):
        images = np.array(
            [[*(h @ op.rot + m * mixing[k]), eps[k] * m] for k, op in enumerate(sg.operations)]
        )
        images = np.concatenate([images, -images])
        listed.update(tuple(int(v) for v in row) for row in images)
        # 多重度 = 等価な (H, m) の数
        assert refl.multiplicity[i] == len({tuple(row) for row in images.tolist()})
        if i % 7 == 0:
            vals = modulated_powder_f2(st, images[:, :3], images[:, 3], rad)
            np.testing.assert_allclose(vals, f2[i], atol=1e-9 * f2.max())
    # 一覧に無い候補(消えると判定したもの)の強度は 0
    cand = np.array(
        [
            c
            for c in itertools.product(range(-3, 4), range(-3, 4), range(-3, 4), (-1, 0, 1))
            if c not in listed and c != (0, 0, 0, 0)
        ]
    )
    if len(cand):
        d = 1.0 / np.sqrt(lat.inverse_d_squared(cand[:, :3] + cand[:, 3:4] * mod.q))
        cand = cand[d >= 1.4 * (1 + 1e-9)]
    if len(cand):
        dropped = modulated_powder_f2(st, cand[:, :3], cand[:, 3], rad)
        assert dropped.max() < 1e-9 * f2.max()


def test_site_symmetry_constrains_the_wave() -> None:
    # 鏡映面 y = 0 の上、鏡映に x4 の半周期の並進(P2/m(α0γ)0s): 第 1 高調波は鏡映で符号が変わる
    # ので、変位は b 軸の向きだけ。第 2 高調波は面内だけ
    sg, mod = superspace_group(SYMMETRY_CASES["P2/m(a0g)0s"]["ops"], [0.21, 0.0, 0.137])
    lat = Lattice.from_parameters([5.0, 6.0, 7.0, 90.0, 100.0, 90.0])
    first = wave_constraint_projector(sg, mod, [0.4, 0.0, 0.1], 1, lattice=lat)
    second = wave_constraint_projector(sg, mod, [0.4, 0.0, 0.1], 2, lattice=lat)
    np.testing.assert_allclose(np.diag(first), [0, 1, 0, 0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(np.diag(second), [1, 0, 1, 1, 0, 1], atol=1e-12)
    general = wave_constraint_projector(sg, mod, [0.12, 0.21, 0.33], 1, lattice=lat)
    np.testing.assert_allclose(general, np.eye(6), atol=1e-12)


def test_reflections_of_a_group_with_time_reversal_shift() -> None:
    sg, mod = superspace_group(SDW_OPS, [0.0, 0.0, 0.283], centerings=SDW_CENTERINGS, max_order=2)
    st = Structure(
        Lattice.from_parameters([4.2, 5.1, 6.3, 90, 90, 90]),
        sg,
        [
            AtomSite(
                "Cr1",
                "Cr3+",
                [0, 0, 0],
                u_iso=0.004,
                moment_cos=[[0, 0, 1.2]],
                moment_sin=[[0, 0, 0]],
            ),
            AtomSite(
                "O1",
                "O",
                [0.3, 0.2, 0.1],
                u_iso=0.006,
                displacement_cos=[[0, 0, 0], [0.01, 0.0, 0.02]],
                displacement_sin=[[0, 0, 0], [0.0, 0.01, 0.0]],
            ),
        ],
        modulation=mod,
    )
    neutron = generate_modulated_reflections(st, 1.2, magnetic=True)
    xray = generate_modulated_reflections(st, 1.2, magnetic=False)
    assert neutron.satellite is not None and xray.satellite is not None
    # X 線(核の散乱)は偶数次だけ
    assert set(np.abs(xray.satellite).tolist()) == {0, 2}
    assert set(np.abs(neutron.satellite).tolist()) == {0, 1, 2}
    f2 = modulated_powder_f2(st, neutron.hkl, neutron.satellite, Radiation.neutron(1.5))
    odd = neutron.satellite % 2 != 0
    assert f2[odd].max() > 0.5  # 磁気の衛星
    # 奇数次に核の散乱は無い: モーメントを消すと奇数次は 0
    cr = st.sites[0]
    assert cr.moment_cos is not None
    cr.moment_cos[:] = 0.0
    f2_nuclear = modulated_powder_f2(st, neutron.hkl, neutron.satellite, Radiation.neutron(1.5))
    assert f2_nuclear[odd].max() < 1e-12
    assert f2_nuclear[~odd & (neutron.satellite != 0)].max() > 1e-3  # 2 次の核の衛星


def test_satellite_positions_follow_the_modulation_vector() -> None:
    st = _symmetry_case("P4(00g)q")
    assert st.modulation is not None
    refl = generate_modulated_reflections(st, 1.5)
    assert refl.satellite is not None
    vec = refl.hkl + refl.satellite[:, None] * st.modulation.q
    np.testing.assert_allclose(refl.d, 1.0 / np.sqrt(st.lattice.inverse_d_squared(vec)))
    assert np.all(np.diff(refl.d) <= 1e-12)  # d の降順
    assert satellite_suffix(0) == "" and satellite_suffix(1) == " + q"
    assert satellite_suffix(-2) == " − 2q"


# ---------------------------------------------------------------------------
# CIF
# ---------------------------------------------------------------------------
def _cdw_structure() -> Structure:
    sg, mod = superspace_group(
        SYMMETRY_CASES["P2/m(a0g)0s"]["ops"], [0.21, 0.0, 0.137], max_order=2
    )
    return Structure(
        Lattice.from_parameters([5.0, 6.0, 7.0, 90, 100, 90]),
        sg,
        [
            AtomSite(
                "Nb1",
                "Nb",
                [0.12, 0.21, 0.33],
                u_iso=0.004,
                displacement_cos=[[0.02, 0.01, 0.015], [0.004, 0.0, 0.002]],
                displacement_sin=[[-0.01, 0.02, 0.005], [0.0, 0.003, 0.0]],
            ),
            AtomSite(
                "Se1",
                "Se",
                [0.4, 0.0, 0.1],
                u_aniso=[0.005, 0.006, 0.004, 0.0, 0.001, 0.0],
                displacement_cos=[[0.0, 0.01, 0.0]],
                displacement_sin=[[0.0, 0.02, 0.0]],
            ),
        ],
        name="CDW test",
        modulation=mod,
    )


def _sdw_structure(amplitude: float = 1.2, qz: float = 0.283) -> Structure:
    sg, mod = superspace_group(
        SDW_OPS, [0.0, 0.0, qz], centerings=SDW_CENTERINGS, name="Pmmm1'(00g)ss0s"
    )
    return Structure(
        Lattice.from_parameters([4.2, 5.1, 6.3, 90, 90, 90]),
        sg,
        [
            AtomSite(
                "Cr1",
                "Cr3+",
                [0, 0, 0],
                u_iso=0.004,
                moment_cos=[[0, 0, amplitude]],
                moment_sin=[[0, 0, 0]],
            ),
            AtomSite("O1", "O", [0.31, 0.22, 0.13], u_iso=0.006),
        ],
        name="SDW test",
        modulation=mod,
    )


@pytest.mark.parametrize("kind", ["cdw", "sdw", "mixing"])
def test_cif_round_trip(kind: str, tmp_path: Path) -> None:
    if kind == "cdw":
        st, rad = _cdw_structure(), Radiation.xray(1.5406)
    elif kind == "sdw":
        st, rad = _sdw_structure(), Radiation.neutron(1.5)
    else:
        st, rad = _symmetry_case("P112'/m(1/2 0 g) magnetic"), Radiation.neutron(1.5)
    path = tmp_path / "m.cif"
    write_structure(st, path)
    back = read_structure(path)
    assert back.modulation is not None and st.modulation is not None
    np.testing.assert_allclose(back.modulation.q, st.modulation.q, atol=1e-6)
    assert back.modulation.time_reversal_shift == st.modulation.time_reversal_shift
    assert back.spacegroup.n_operations == st.spacegroup.n_operations
    magnetic = st.is_magnetic and rad.is_neutron
    refl = generate_modulated_reflections(st, 1.0, magnetic=magnetic)
    again = generate_modulated_reflections(back, 1.0, magnetic=magnetic)
    assert refl.satellite is not None and again.satellite is not None
    np.testing.assert_array_equal(refl.hkl, again.hkl)
    np.testing.assert_array_equal(refl.satellite, again.satellite)
    f2 = modulated_powder_f2(st, refl.hkl, refl.satellite, rad)
    f2_back = modulated_powder_f2(back, refl.hkl, refl.satellite, rad)
    np.testing.assert_allclose(f2_back, f2, atol=1e-6 * f2.max())
    text = path.read_text(encoding="utf-8")
    assert "_cell_modulation_dimension 1" in text
    if kind == "cdw":
        assert "_space_group_symop_ssg_operation_algebraic" in text
        assert "_atom_site_displace_Fourier_param_cos" in text
        assert back.modulation.max_order == 2  # 高調波の数
    else:
        assert "_space_group_symop_magn_ssg_operation.algebraic" in text
        assert "_atom_site_moment_Fourier_param.cos" in text
    if kind == "sdw":
        assert back.spacegroup.magnetic_name == "Pmmm1'(00g)ss0s"
        assert back.sites[0].moment is not None and not np.any(back.sites[0].moment)


OLD_STYLE_MCIF = """data_test
_cell_length_a 4.2
_cell_length_b 5.1
_cell_length_c 6.3
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_cell_modulation_dimension 1
loop_
_cell_wave_vector_seq_id
_cell_wave_vector_x
_cell_wave_vector_y
_cell_wave_vector_z
1 0 0 0.283(2)
loop_
_space_group_symop.magn_ssg_id
_space_group_symop.magn_ssg_operation_algebraic
1 x1,x2,x3,x4,+1
2 -x1,-x2,-x3,-x4,+1
loop_
_space_group_symop.magn_ssg_centering_id
_space_group_symop.magn_ssg_centering_algebraic
1 x1,x2,x3,x4,+1
2 x1,x2,x3,x4+1/2,-1
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Mn1 Mn 0.1 0.2 0.3 1 0.005
O1 O 0.4 0.1 0.2 1 0.006
loop_
_atom_site_Fourier_wave_vector_seq_id
_atom_site_Fourier_wave_vector_x
_atom_site_Fourier_wave_vector_y
_atom_site_Fourier_wave_vector_z
1 0 0 0.849
2 0 0 0.283
loop_
_atom_site_moment_Fourier_atom_site_label
_atom_site_moment_Fourier_axis
_atom_site_moment_Fourier_wave_vector_seq_id
_atom_site_moment_Fourier_param_cos
_atom_site_moment_Fourier_param_sin
Mn1 x 2 1.5(1) 0.0
Mn1 y 2 0.0 2.0(1)
Mn1 z 2 0.5 0.0
Mn1 z 1 0.2 0.1
"""


def test_cif_reads_older_tag_spellings_and_wave_vector_table(tmp_path: Path) -> None:
    """波数の番号を成分で定義した表(q1_coeff なし)と、古い磁気のタグの書き方。"""
    path = tmp_path / "old.mcif"
    path.write_text(OLD_STYLE_MCIF, encoding="utf-8")
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    mod = st.modulation
    assert mod is not None and mod.time_reversal_shift
    np.testing.assert_allclose(mod.q, [0, 0, 0.283])
    mn = st.site("Mn1")
    assert mn.moment_cos is not None and mn.moment_sin is not None
    # 番号 2 が第 1 高調波、番号 1 が第 3 高調波(0.849 = 3 × 0.283)
    np.testing.assert_allclose(mn.moment_cos, [[1.5, 0.0, 0.5], [0, 0, 0], [0, 0, 0.2]])
    np.testing.assert_allclose(mn.moment_sin, [[0.0, 2.0, 0.0], [0, 0, 0], [0, 0, 0.1]])
    assert mod.max_order == 3
    assert mn.magnetic_form == "Mn2+"  # 価数の無い Mn は表にあるイオンを選んで知らせる
    assert any("Mn2+" in n for n in notes)


#: 位置の変調の項(ラベル、軸、波数の番号)と係数(余弦、正弦)の表を後ろに付けて使う、対称操作が
#: 恒等操作だけの msCIF。項は Nb1 の z と Te1 の x
TERMS_AND_COEFFICIENTS_HEAD = """data_test
_cell_length_a 4.2
_cell_length_b 5.1
_cell_length_c 6.3
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_cell_modulation_dimension 1
_space_group_ssg_name 'P1(00g)'
loop_
_cell_wave_vector_seq_id
_cell_wave_vector_x
_cell_wave_vector_y
_cell_wave_vector_z
1 0 0 0.283
loop_
_space_group_symop_ssg_id
_space_group_symop_ssg_operation_algebraic
1 'x1,x2,x3,x4'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
_atom_site_U_iso_or_equiv
Nb1 Nb 0.1 0.2 0.3 1 0.005
Te1 Te 0.4 0.1 0.2 1 0.006
loop_
_atom_site_Fourier_wave_vector_seq_id
_atom_site_Fourier_wave_vector_x
_atom_site_Fourier_wave_vector_y
_atom_site_Fourier_wave_vector_z
1 0 0 0.283
"""
TERM_LOOP = """loop_
_atom_site_displace_Fourier_id
_atom_site_displace_Fourier_atom_site_label
_atom_site_displace_Fourier_axis
_atom_site_displace_Fourier_wave_vector_seq_id
"""
COEFFICIENT_LOOP = """loop_
_atom_site_displace_Fourier_param_id
_atom_site_displace_Fourier_param_cos
_atom_site_displace_Fourier_param_sin
"""


def _terms_and_coefficients_structure() -> Structure:
    """TERMS_AND_COEFFICIENTS_HEAD に Nb1 z (0, 0.039)、Te1 x (−0.013, 0) を付けたのと同じ構造。"""
    sg, mod = superspace_group(["x1,x2,x3,x4"], [0.0, 0.0, 0.283], name="P1(00g)")
    return Structure(
        Lattice.from_parameters([4.2, 5.1, 6.3, 90, 90, 90]),
        sg,
        [
            AtomSite(
                "Nb1",
                "Nb",
                [0.1, 0.2, 0.3],
                u_iso=0.005,
                displacement_cos=[[0.0, 0.0, 0.0]],
                displacement_sin=[[0.0, 0.0, 0.039]],
            ),
            AtomSite(
                "Te1",
                "Te",
                [0.4, 0.1, 0.2],
                u_iso=0.006,
                displacement_cos=[[-0.013, 0.0, 0.0]],
                displacement_sin=[[0.0, 0.0, 0.0]],
            ),
        ],
        modulation=mod,
    )


def _assert_terms_and_coefficients(st: Structure) -> None:
    """係数が Nb1 の z (0, 0.039)、Te1 の x (−0.013, 0) で、|F|² が手で組んだ構造と同じ。"""
    nb, te = st.site("Nb1"), st.site("Te1")
    assert nb.displacement_cos is not None and nb.displacement_sin is not None
    assert te.displacement_cos is not None and te.displacement_sin is not None
    np.testing.assert_array_equal(nb.displacement_cos, [[0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(nb.displacement_sin, [[0.0, 0.0, 0.039]])
    np.testing.assert_array_equal(te.displacement_cos, [[-0.013, 0.0, 0.0]])
    np.testing.assert_array_equal(te.displacement_sin, [[0.0, 0.0, 0.0]])
    rad = Radiation.xray(1.5406)
    # 衛星反射 (0 0 1) + q。係数を行の順で入れ違えると 3.82258656 になる
    one = modulated_powder_f2(st, np.array([[0, 0, 1]]), np.array([1]), rad)
    assert one[0] == pytest.approx(33.65415375, rel=1e-8)
    expected = _terms_and_coefficients_structure()
    refl = generate_modulated_reflections(expected, 1.0)
    assert refl.satellite is not None and np.any(refl.satellite != 0)
    f2 = modulated_powder_f2(st, refl.hkl, refl.satellite, rad)
    f2_expected = modulated_powder_f2(expected, refl.hkl, refl.satellite, rad)
    np.testing.assert_allclose(f2, f2_expected, rtol=1e-12, atol=1e-12 * f2_expected.max())


@pytest.mark.parametrize(
    "terms", ["a Nb1 z 1\nb Te1 x 1\n", "b Te1 x 1\na Nb1 z 1\n"], ids=["terms a b", "terms b a"]
)
@pytest.mark.parametrize(
    "coefficients",
    ["a 0 0.039\nb -0.013 0\n", "b -0.013 0\na 0 0.039\n"],
    ids=["coefficients a b", "coefficients b a"],
)
def test_cif_matches_coefficients_to_terms_by_id(
    terms: str, coefficients: str, tmp_path: Path
) -> None:
    """項と係数が別の loop_ にあるときは ID で対応づける。どちらの表の行の順も結果を変えない。"""
    path = tmp_path / "split.cif"
    path.write_text(
        TERMS_AND_COEFFICIENTS_HEAD + TERM_LOOP + terms + COEFFICIENT_LOOP + coefficients,
        encoding="utf-8",
    )
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    assert notes == []
    assert st.modulation is not None
    np.testing.assert_allclose(st.modulation.q, [0, 0, 0.283])
    _assert_terms_and_coefficients(st)


def test_cif_matches_moment_coefficients_to_terms_by_id(tmp_path: Path) -> None:
    """モーメントの変調(magCIF、ドットのタグ)も同じ。ID は引用符の有無によらず同じものとみなす。"""
    head = OLD_STYLE_MCIF.split("loop_\n_atom_site_moment_Fourier_atom_site_label")[0]
    assert "_atom_site_moment_Fourier" not in head
    path = tmp_path / "split.mcif"
    path.write_text(
        head
        + """loop_
_atom_site_moment_Fourier.id
_atom_site_moment_Fourier.atom_site_label
_atom_site_moment_Fourier.axis
_atom_site_moment_Fourier.wave_vector_seq_id
m1 Mn1 x 2
m2 Mn1 y 2
'm 3' Mn1 z 2
m4 Mn1 z 1
loop_
_atom_site_moment_Fourier_param.id
_atom_site_moment_Fourier_param.cos
_atom_site_moment_Fourier_param.sin
m4 0.2 0.1
"m 3" 0.5 0.0
'm1' 1.5(1) 0.0
m2 0.0 2.0(1)
""",
        encoding="utf-8",
    )
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    mn = st.site("Mn1")
    assert mn.moment_cos is not None and mn.moment_sin is not None
    # OLD_STYLE_MCIF(1 つの loop_)と同じ値
    np.testing.assert_allclose(mn.moment_cos, [[1.5, 0.0, 0.5], [0, 0, 0], [0, 0, 0.2]])
    np.testing.assert_allclose(mn.moment_sin, [[0.0, 2.0, 0.0], [0, 0, 0], [0, 0, 0.1]])
    assert not any("ID" in n for n in notes)


NO_ID_TERM_LOOP = TERM_LOOP.replace("_atom_site_displace_Fourier_id\n", "")
NO_ID_COEFFICIENT_LOOP = COEFFICIENT_LOOP.replace("_atom_site_displace_Fourier_param_id\n", "")
ONE_LOOP_WITH_BOTH_IDS = TERM_LOOP + COEFFICIENT_LOOP.replace("loop_\n", "")


#: 項の表(ID が a, b)と、ID の列がある係数の表の見出し
TERMS_A_B = TERM_LOOP + "a Nb1 z 1\nb Te1 x 1\n"
NO_ID_LINK = "ID(…Fourier_id と …Fourier_param_id)がありません"


@pytest.mark.parametrize(
    ("tables", "reason"),
    [
        pytest.param(
            TERMS_A_B + COEFFICIENT_LOOP + "a 0 0.039\na -0.013 0\n",
            "2 回以上ある: a",
            id="coefficient id twice",
        ),
        pytest.param(
            TERM_LOOP + "a Nb1 z 1\na Te1 x 1\n" + COEFFICIENT_LOOP + "a 0 0.039\nb -0.013 0\n",
            "2 回以上ある: a",
            id="term id twice",
        ),
        pytest.param(
            TERMS_A_B + COEFFICIENT_LOOP + "a 0 0.039\n",
            "係数の表に無い ID: b",
            id="term without coefficient",
        ),
        pytest.param(
            TERMS_A_B + COEFFICIENT_LOOP + "a 0 0.039\nb -0.013 0\nc 0.01 0\n",
            "係数の表にだけある ID: c",
            id="coefficient without term",
        ),
        pytest.param(
            TERMS_A_B + COEFFICIENT_LOOP + "x 0 0.039\ny -0.013 0\n",
            "係数の表に無い ID: a, b",
            id="same number of rows but other ids",
        ),
        pytest.param(
            TERMS_A_B + COEFFICIENT_LOOP + "a 0 0.039\n? -0.013 0\n",
            "ID が空の行がある",
            id="empty id",
        ),
        pytest.param(
            TERMS_A_B + NO_ID_COEFFICIENT_LOOP + "0 0.039\n-0.013 0\n",
            NO_ID_LINK,
            id="no id column in the coefficient loop",
        ),
        pytest.param(
            NO_ID_TERM_LOOP + "Nb1 z 1\nTe1 x 1\n" + NO_ID_COEFFICIENT_LOOP + "0 0.039\n-0.013 0\n",
            NO_ID_LINK,
            id="no id column in either loop",
        ),
        pytest.param(
            ONE_LOOP_WITH_BOTH_IDS + "a Nb1 z 1 b 0 0.039\nb Te1 x 1 a -0.013 0\n",
            "同じ行の 2 つの ID が違う: a / b, b / a",
            id="one loop with two different ids in a row",
        ),
    ],
)
def test_cif_does_not_fall_back_to_row_order_for_broken_ids(
    tables: str, reason: str, tmp_path: Path
) -> None:
    """項と係数の対応が ID で決まらない表は、行の順で読まずに、読まなかったことを知らせる。"""
    path = tmp_path / "broken.cif"
    path.write_text(TERMS_AND_COEFFICIENTS_HEAD + tables, encoding="utf-8")
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    # 基本構造と変調ベクトルは読む。位置の変調は 1 つも入れない
    assert st.modulation is not None
    np.testing.assert_allclose(st.modulation.q, [0, 0, 0.283])
    for site in st.sites:
        assert site.displacement_cos is None and site.displacement_sin is None
    refused = [n for n in notes if "位置の変調は読みませんでした" in n]
    assert len(refused) == 1 and reason in refused[0]
    assert not any("変調の表(Fourier 係数)がありません" in n for n in notes)


ONE_LOOP_NO_IDS = NO_ID_TERM_LOOP + NO_ID_COEFFICIENT_LOOP.replace("loop_\n", "")
#: 項の ID だけがある 1 つの表(このプログラムの書き出しと同じ)
ONE_LOOP_TERM_ID = TERM_LOOP + NO_ID_COEFFICIENT_LOOP.replace("loop_\n", "")


@pytest.mark.parametrize(
    "tables",
    [
        pytest.param(ONE_LOOP_NO_IDS + "Te1 x 1 -0.013 0\nNb1 z 1 0 0.039\n", id="no ids"),
        pytest.param(ONE_LOOP_TERM_ID + "1 Nb1 z 1 0 0.039\n2 Te1 x 1 -0.013 0\n", id="term id"),
        pytest.param(
            ONE_LOOP_WITH_BOTH_IDS + "a Nb1 z 1 a 0 0.039\nb Te1 x 1 b -0.013 0\n", id="both ids"
        ),
    ],
)
def test_cif_reads_terms_and_coefficients_in_one_loop(tables: str, tmp_path: Path) -> None:
    """項と係数が 1 つの loop_ に並んだ表は、同じ行をそのまま対応づける(ID は無くてもよい)。"""
    path = tmp_path / "one.cif"
    path.write_text(TERMS_AND_COEFFICIENTS_HEAD + tables, encoding="utf-8")
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    assert notes == []
    _assert_terms_and_coefficients(st)


def test_cif_reads_a_single_term_written_without_a_loop(tmp_path: Path) -> None:
    """項が 1 つだけで、loop_ を使わずに項目を並べた書き方。"""
    path = tmp_path / "pairs.cif"
    path.write_text(
        TERMS_AND_COEFFICIENTS_HEAD
        + """_atom_site_displace_Fourier_atom_site_label Nb1
_atom_site_displace_Fourier_axis z
_atom_site_displace_Fourier_wave_vector_seq_id 1
_atom_site_displace_Fourier_param_cos 0
_atom_site_displace_Fourier_param_sin 0.039
""",
        encoding="utf-8",
    )
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    assert notes == []
    nb, te = st.site("Nb1"), st.site("Te1")
    assert nb.displacement_cos is not None and nb.displacement_sin is not None
    np.testing.assert_array_equal(nb.displacement_cos, [[0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(nb.displacement_sin, [[0.0, 0.0, 0.039]])
    assert te.displacement_cos is None and te.displacement_sin is None


def test_cif_reads_a_wave_vector_table_with_omitted_zero_columns(tmp_path: Path) -> None:
    """波数の表で 0 の成分の列(ここでは x と y)が省かれた書き方。番号 2 が第 1 高調波。"""
    full = """_atom_site_Fourier_wave_vector_x
_atom_site_Fourier_wave_vector_y
_atom_site_Fourier_wave_vector_z
1 0 0 0.849
2 0 0 0.283
"""
    assert OLD_STYLE_MCIF.count(full) == 1
    path = tmp_path / "omitted.mcif"
    path.write_text(
        OLD_STYLE_MCIF.replace(full, "_atom_site_Fourier_wave_vector_z\n1 0.849\n2 0.283\n"),
        encoding="utf-8",
    )
    mn = read_structure(path).site("Mn1")
    assert mn.moment_cos is not None and mn.moment_sin is not None
    np.testing.assert_allclose(mn.moment_cos, [[1.5, 0.0, 0.5], [0, 0, 0], [0, 0, 0.2]])
    np.testing.assert_allclose(mn.moment_sin, [[0.0, 2.0, 0.0], [0, 0, 0], [0, 0, 0.1]])


@pytest.mark.parametrize(
    "subsystems",
    [
        "_cell_subsystems_number 2\n",
        "loop_\n_cell_subsystem_description\n_cell_subsystem_matrix_W_1_1\n"
        "_cell_subsystem_matrix_W_4_4\n'1-st subsystem' 1 1\n'2-nd subsystem' 1 0\n",
    ],
    ids=["number of subsystems", "table of W matrices"],
)
def test_cif_refuses_composite_crystals(subsystems: str, tmp_path: Path) -> None:
    """複合結晶は、原子の座標が部分構造ごとの格子なので、1 つの格子の変調構造としては読まない。"""
    path = tmp_path / "composite.cif"
    path.write_text(
        TERMS_AND_COEFFICIENTS_HEAD
        + subsystems
        + ONE_LOOP_NO_IDS
        + "Nb1 z 1 0 0.039\nTe1 x 1 -0.013 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="複合結晶"):
        read_structure(path)


CIF_WITHOUT_OPERATIONS = """data_test
_cell_length_a 4.2
_cell_length_b 5.1
_cell_length_c 6.3
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'P -1'
loop_
_cell_wave_vector_seq_id
_cell_wave_vector_x
_cell_wave_vector_y
_cell_wave_vector_z
{vectors}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Mn1 Mn 0.1 0.2 0.3
"""


def test_cif_refuses_two_modulation_vectors_and_notes_missing_operations(tmp_path: Path) -> None:
    two = tmp_path / "two.cif"
    two.write_text(
        CIF_WITHOUT_OPERATIONS.format(vectors="1 0 0 0.283\n2 0.1 0 0"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="2 本"):
        read_structure(two)
    one = tmp_path / "one.cif"
    one.write_text(CIF_WITHOUT_OPERATIONS.format(vectors="1 0 0 0.283"), encoding="utf-8")
    notes: list[str] = []
    st = read_structure(one, warnings=notes)
    assert st.modulation is None  # 基本構造だけ読む
    assert any("超空間の対称操作" in n for n in notes)


# ---------------------------------------------------------------------------
# 精密化のパラメータ
# ---------------------------------------------------------------------------
def _project(st: Structure, rad: Radiation, step: float = 0.05) -> Project:
    x = np.arange(8.0, 90.0, step)
    project = Project("mod")
    project.add_phase(st, name="P")
    project.add_histogram(
        PowderData(x, np.ones_like(x)),
        CWInstrument(rad, u=0.01, v=-0.01, w=0.02, x=0.0, y=0.0),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=2,
    )
    project.build_parameters()
    return project


def test_project_parameters_follow_the_superspace_symmetry() -> None:
    project = _project(_cdw_structure(), Radiation.xray(1.5406))
    ps = project.params
    # q = (α, 0, γ): b* 成分は 0 に固定
    assert ps["P:mod:qy"].locked and not ps["P:mod:qx"].locked and not ps["P:mod:qz"].locked
    # 一般位置: 6 成分とも自由。鏡映面の上: 第 1 高調波は b 軸の向きだけ
    for tail in ("xc1", "yc1", "zc1", "xs1", "ys1", "zs1", "xc2", "zs2"):
        assert not ps[f"P:Nb1:{tail}"].locked
    assert not ps["P:Se1:yc1"].locked and not ps["P:Se1:ys1"].locked
    for tail in ("xc1", "zc1", "xs1", "zs1"):
        assert ps[f"P:Se1:{tail}"].locked and ps[f"P:Se1:{tail}"].value == 0.0
    # 値を変えると構造に入り、パターンが変わる
    before = project.calculate(0).y_calc.copy()
    ps["P:Nb1:zc1"].value = 0.03
    ps.apply_all()
    wave = project.phases["P"].structure.site("Nb1").displacement_cos
    assert wave is not None and wave[0, 2] == pytest.approx(0.03)
    assert np.max(np.abs(project.calculate(0).y_calc - before)) > 0
    table = project.calculate(0).peaks[0]
    assert table.satellite is not None and np.any(table.satellite == 2)
    summary = project.summary()
    assert "変調ベクトル q" in summary and "Nb1 の位置の変調" in summary


def test_rational_component_of_q_stays_fixed() -> None:
    project = _project(_symmetry_case("P112/m(1/2 0 g)"), Radiation.xray(1.5406))
    ps = project.params
    assert ps["P:mod:qx"].locked and ps["P:mod:qx"].value == pytest.approx(0.5)
    assert ps["P:mod:qy"].locked and not ps["P:mod:qz"].locked


def test_average_moment_is_fixed_to_zero_with_time_reversal_shift() -> None:
    project = _project(_sdw_structure(), Radiation.neutron(2.4))
    ps = project.params
    for tail in ("mx", "my", "mz"):
        assert ps[f"P:Cr1:{tail}"].locked and ps[f"P:Cr1:{tail}"].value == 0.0
    free = [p.name for p in ps if p.name.startswith("P:Cr1:m") and not p.locked]
    assert free == ["P:Cr1:mzc1"]
    assert "Cr1 のモーメントの変調" in project.summary()


def test_jacobian_of_modulation_parameters_matches_finite_differences() -> None:
    project = _project(_cdw_structure(), Radiation.xray(1.5406))
    ps = project.params
    names = ["P:mod:qz", "P:Nb1:zc1", "P:Se1:ys1", "P:Nb1:xs2"]
    for p in ps:
        p.vary = p.name in names
    base = project.residuals()
    jac = project.jacobian(base)
    free = [p.name for p in ps.free()]
    for name in names:
        p = ps[name]
        value, step = p.value, 1e-6
        p.value = value + step
        ps.apply_all()
        plus = project.residuals()
        p.value = value - step
        ps.apply_all()
        minus = project.residuals()
        p.value = value
        ps.apply_all()
        numeric = (plus - minus) / (2 * step)
        column = jac[:, free.index(name)]
        scale = np.max(np.abs(numeric))
        assert scale > 0
        # q は数値微分(前進差分)の列、Fourier 係数は強度だけを計算し直す列
        tolerance = 5e-3 if name.startswith("P:mod:") else 1e-4
        np.testing.assert_allclose(column, numeric, atol=tolerance * scale)


def test_project_round_trip_keeps_the_modulation() -> None:
    for st, rad in (
        (_cdw_structure(), Radiation.xray(1.5406)),
        (_sdw_structure(), Radiation.neutron(2.4)),
    ):
        project = _project(st, rad)
        copy = clone_project(project)
        mod, mod2 = st.modulation, copy.phases["P"].structure.modulation
        assert mod is not None and mod2 is not None
        np.testing.assert_allclose(mod2.q, mod.q)
        assert mod2.max_order == mod.max_order
        assert mod2.time_reversal_shift == mod.time_reversal_shift
        np.testing.assert_allclose(
            copy.calculate(0).y_calc, project.calculate(0).y_calc, rtol=1e-10, atol=1e-12
        )


def test_methods_that_cannot_use_a_modulated_phase_say_so() -> None:
    from kaisetsu.pdf.data import PDFData

    project = _project(_cdw_structure(), Radiation.xray(1.5406))
    with pytest.raises(ValueError, match="Le Bail"):
        project.start_le_bail("P")
    r = np.arange(1.0, 10.0, 0.05)
    with pytest.raises(ValueError, match="PDF"):
        project.add_pdf(PDFData(r, np.zeros_like(r)))


def test_reflection_exports_carry_the_satellite_order(tmp_path: Path) -> None:
    from kaisetsu.io.export import write_reflections_csv
    from kaisetsu.io.pdcif_export import write_pdcif

    project = _project(_cdw_structure(), Radiation.xray(1.5406))
    report = project.reflection_report(0, "P")
    assert report.satellite is not None and len(report.satellite) == len(report.hkl)
    csv = write_reflections_csv(project, 0, tmp_path / "refl.csv").read_text(encoding="utf-8-sig")
    header = csv.splitlines()[0].split(",")
    assert header[:5] == ["phase", "h", "k", "l", "m"]
    orders = {int(line.split(",")[4]) for line in csv.splitlines()[1:]}
    assert orders == {-2, -1, 0, 1, 2}
    text = write_pdcif(project, tmp_path / "out.cif").read_text(encoding="utf-8")
    assert "_refln_index_m_1" in text and "_cell_wave_vector_x" in text
    assert "_space_group_symop_ssg_operation_algebraic" in text
    assert "_atom_site_displace_Fourier_param_cos" in text


def test_tof_pattern_contains_satellites() -> None:
    """TOF でも衛星反射が入り、位置は H + m q の d で決まる。"""
    from kaisetsu.pattern.tof import TOFInstrument

    st = _cdw_structure()
    assert st.modulation is not None
    tof = np.arange(3000.0, 20000.0, 8.0)
    inst = TOFInstrument(difc=3000.0, two_theta=90.0)
    project = Project("tof")
    project.add_phase(st, name="P")
    project.add_histogram(PowderData(tof, np.ones_like(tof)), inst, n_background=2)
    project.build_parameters()
    table = project.calculate(0).peaks[0]
    assert table.satellite is not None and np.any(table.satellite != 0)
    vec = table.hkl + table.satellite[:, None] * st.modulation.q
    np.testing.assert_allclose(table.d, 1.0 / np.sqrt(st.lattice.inverse_d_squared(vec)))
    np.testing.assert_allclose(table.two_theta, inst.position(table.d))
    satellites = table.satellite != 0
    assert table.intensity[satellites].max() > 0
    # 振幅を消すと衛星の強度が消える
    for site in st.sites:
        for wave in (site.displacement_cos, site.displacement_sin):
            assert wave is not None
            wave[:] = 0.0
    project.build_parameters()
    flat = project.calculate(0).peaks[0]
    assert flat.satellite is not None
    assert flat.f2[flat.satellite != 0].max() < 1e-20 * flat.f2.max()


def test_mem_refuses_a_modulated_phase() -> None:
    from kaisetsu.mem.mpf import observed_structure_factors

    project = _project(_cdw_structure(), Radiation.xray(1.5406))
    with pytest.raises(ValueError, match="MEM を使えません"):
        observed_structure_factors(project, 0, "P")
