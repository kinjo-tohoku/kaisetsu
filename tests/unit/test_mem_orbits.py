"""MEM を非対称単位の点で解く経路(run_mem の variables='asymmetric')。

対称操作で移り合う格子点を 1 つの変数にまとめ、観測した独立反射の F だけを直接足す。
単位胞の全部の格子点を変数にして FFT で解く経路('cell')と、同じ解になることを確かめる。
時間の比較は docs/validation/phase6_mem.md 5.5 節。
"""

from __future__ import annotations

import numpy as np
import pytest

from kaisetsu.crystal import AtomSite, Lattice, SpaceGroup, Structure
from kaisetsu.mem import MEMInput, grid_requirements, run_mem, symmetric_grid
from kaisetsu.mem.core import (
    _choose_model,
    _grid_orbits,
    _Model,
    _OrbitModel,
    _symmetry_generators,
)
from kaisetsu.reflections.hkl import generate_reflections
from kaisetsu.reflections.structure_factor import structure_factors
from kaisetsu.scattering import Radiation
from kaisetsu.scattering.xray import XrayScatteringFactors
from tests.unit.test_mem import _nacl, _rutile, _synthetic_input


def _quartz_input(grid: tuple[int, int, int] = (24, 24, 24)) -> MEMInput:
    """対称心の無い例: P3₁21 の合成 F(X 線、d ≥ 1.0 Å)。F は複素数。"""
    st = Structure(
        Lattice.hexagonal(4.9134, 5.4052),
        SpaceGroup.from_symbol("P 31 2 1"),
        [
            AtomSite("Si", "Si", [0.4697, 0.0, 0.0], u_iso=0.02),
            AtomSite("O", "O", [0.4135, 0.2669, 0.1191], u_iso=0.04),
        ],
    )
    refl = generate_reflections(st.lattice, st.spacegroup, 1.0)
    f = structure_factors(
        st, refl.hkl, Radiation.xray(0.5), anomalous=dict.fromkeys(st.species_list(), 0j)
    )
    sigma = np.maximum(0.02 * np.abs(f), 0.001 * np.abs(f).max())
    noise = np.random.default_rng(0).normal(0, 1, len(f)) * sigma
    f_obs = f + noise * (f / np.maximum(np.abs(f), 1e-9))
    ex = st.expand()
    xt = XrayScatteringFactors()
    electrons = np.array([float(xt.f0(sp, 0.0)) for sp in ex.species])[ex.species_index]
    f000 = float(np.sum(electrons * ex.occupancy))
    return MEMInput(st.lattice, st.spacegroup, refl.hkl, f_obs, sigma, f000, grid)


def _with_group(inp: MEMInput, st: Structure, d_min: float) -> MEMInput:
    """最後の 3 本を G 拘束の群にする。"""
    mult = generate_reflections(st.lattice, st.spacegroup, d_min).multiplicity.astype(np.int64)
    n = len(inp.hkl)
    idx = np.array([n - 3, n - 2, n - 1])
    g_obs = float(np.sum(mult[idx] * np.abs(inp.f_obs[idx]) ** 2))
    inp.overlap_groups = [(idx, g_obs, 0.02 * g_obs, mult[idx])]
    return inp


def _inputs() -> dict[str, MEMInput]:
    nacl, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    grouped, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    rutile, _ = _synthetic_input(_rutile(), 0.8, (16, 16, 12), 0.01)
    return {
        "nacl": nacl,
        "nacl_group": _with_group(grouped, _nacl(), 1.0),
        "rutile": rutile,
        "quartz": _quartz_input(),
    }


@pytest.mark.parametrize("name", ["nacl", "nacl_group", "rutile", "quartz"])
def test_orbit_model_equals_cell_model(name: str) -> None:
    """対称な密度では、F・目的関数・勾配が単位胞全体のモデルと丸めの範囲で一致する。"""
    inp = _inputs()[name]
    full = _Model(inp)
    model, note = _choose_model(inp, None, "asymmetric")
    assert isinstance(model, _OrbitModel) and note == ""
    assert model.n < full.n and int(model.counts.sum()) == full.n
    assert (model.basis_im is None) == (name != "quartz")
    rng = np.random.default_rng(1)
    m_orbit = np.abs(rng.normal(1.0, 0.4, model.n)) * model.prior_masses(inp.f000, None)
    m_cell = model.expand(m_orbit)
    assert float(m_cell.sum()) == pytest.approx(float(m_orbit.sum()), rel=1e-12)
    f_orbit = model.f_calc_eq(m_orbit)
    f_cell = full.f_calc_independent(m_cell)
    scale = float(np.abs(f_cell).max())
    assert np.abs(f_orbit - f_cell).max() < 1e-11 * scale
    assert model.chi2(f_orbit) == pytest.approx(full.chi2(full.f_calc_eq(m_cell)), rel=1e-10)
    d_orbit, g_orbit = model.data_terms(m_orbit)
    d_cell, g_cell = full.data_terms(m_cell)
    assert d_orbit == pytest.approx(d_cell, rel=1e-10)
    # 軌道の質量についての勾配は、その軌道の点の質量についての勾配と同じ値
    # (対称な密度では、軌道の中のどの点でも同じ)
    assert np.abs(g_cell - g_orbit[model.inv]).max() < 1e-9 * float(np.abs(g_cell).max())
    # 差分とも合う
    direction = rng.standard_normal(model.n)
    direction /= np.linalg.norm(direction)
    h = 1e-6 * float(np.linalg.norm(m_orbit))
    plus, _ = model.data_terms(m_orbit + h * direction)
    minus, _ = model.data_terms(m_orbit - h * direction)
    assert float(g_orbit @ direction) == pytest.approx((plus - minus) / (2 * h), rel=1e-5)
    # λ の初期値の見積もりも同じ
    assert model.observed_power() == pytest.approx(full.observed_power(), rel=1e-10)


@pytest.mark.parametrize(
    ("symbol", "grid"),
    [
        ("P -1", (10, 12, 14)),
        ("P 21/c", (12, 16, 20)),
        ("P n m a", (16, 12, 20)),
        ("P42/mnm", (16, 16, 12)),
        ("P 31 2 1", (12, 12, 18)),
        ("P 63/m m c", (12, 12, 16)),
        ("R -3 c:H", (12, 12, 36)),
        ("F m -3 m", (16, 16, 16)),
        ("F d -3 m:2", (16, 16, 16)),
    ],
)
def test_orbits_equal_brute_force_over_all_operations(
    symbol: str, grid: tuple[int, int, int]
) -> None:
    """生成元から作った軌道が、全部の操作を総当たりで掛けたものと同じ。"""
    sg = SpaceGroup.from_symbol(symbol)
    generators = _symmetry_generators(sg)
    assert generators is not None and len(generators) <= 6
    orbits = _grid_orbits(sg, grid)
    assert orbits is not None
    inv, counts = orbits
    g = np.asarray(grid, dtype=np.int64)
    n = int(np.prod(g))
    ijk = np.stack(np.unravel_index(np.arange(n), grid), axis=1)
    rep = np.arange(n)
    for r, t in zip(sg.rotations, sg.translations, strict=True):
        frac = (ijk / g) @ np.asarray(r, dtype=np.float64).T + np.asarray(t, dtype=np.float64)
        j = np.rint(frac * g).astype(np.int64) % g
        rep = np.minimum(rep, (j[:, 0] * g[1] + j[:, 1]) * g[2] + j[:, 2])
    _unique, expected = np.unique(rep, return_inverse=True)
    assert np.array_equal(inv, np.asarray(expected).ravel())
    assert int(counts.sum()) == n and int(counts.max()) <= len(sg.rotations)


def test_symmetric_grid_fits_the_operations() -> None:
    """symmetric_grid は、回転で混ざる軸の点数をそろえ、並進の分母の倍数にする。"""
    cubic = SpaceGroup.from_symbol("F d -3 m:2")  # 並進に 1/4 がある
    assert symmetric_grid(cubic, (45, 45, 31)) == (48, 48, 48)
    quartz = SpaceGroup.from_symbol("P 31 2 1")  # a = b、c は 3 の倍数(偶数にもするので 6)
    assert symmetric_grid(quartz, (45, 43, 31)) == (46, 46, 36)
    assert symmetric_grid(quartz, (45, 43, 31), even=False) == (45, 45, 33)
    pnma = SpaceGroup.from_symbol("P n m a")  # 軸は混ざらない。1/2 の並進だけ
    assert symmetric_grid(pnma, (45, 31, 53)) == (46, 32, 54)
    assert symmetric_grid(cubic, (600, 600, 600), maximum=512) == (512, 512, 512)
    divisor, label = grid_requirements(cubic)
    assert divisor == (4, 4, 4) and len(set(label)) == 1
    for sg, grid in ((cubic, (48, 48, 48)), (quartz, (46, 46, 36)), (pnma, (46, 32, 54))):
        assert _grid_orbits(sg, grid) is not None
    assert _grid_orbits(cubic, (46, 46, 46)) is None  # 1/4 の並進で格子点が格子点に移らない
    assert _grid_orbits(quartz, (46, 46, 32)) is None


def _relative_difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).sum() / np.abs(a).sum())


@pytest.mark.parametrize("name", ["nacl", "nacl_group", "rutile"])
def test_same_density_either_way(name: str) -> None:
    """2 つの経路で、同じ密度に収束する(既定は非対称単位)。"""
    inp = _inputs()[name]
    cell = run_mem(inp, variables="cell")
    auto = run_mem(inp)
    assert cell.variables == "cell" and auto.variables == "asymmetric"
    assert "収束" in cell.message and "収束" in auto.message
    assert auto.chi2 == pytest.approx(cell.chi2, abs=0.03)
    assert _relative_difference(cell.density, auto.density) < 5e-3
    assert np.abs(auto.f_calc - cell.f_calc).max() < 5e-3 * float(np.abs(cell.f_calc).max())
    assert float(auto.density.sum()) == pytest.approx(float(cell.density.sum()), rel=1e-4)


@pytest.mark.slow
def test_same_density_either_way_without_inversion_centre() -> None:
    """対称心の無い空間群(F が複素数)でも同じ。"""
    inp = _quartz_input()
    cell = run_mem(inp, variables="cell")
    auto = run_mem(inp)
    assert auto.variables == "asymmetric"
    assert "収束" in cell.message and "収束" in auto.message
    assert _relative_difference(cell.density, auto.density) < 5e-3
    # 密度は空間群の対称性を持つ(3₁ のらせん: (x, y, z) → (-y, x-y, z+1/3))
    n1, n2, n3 = auto.density.shape
    i, j, k = 5, 3, 2
    assert auto.density[i, j, k] == pytest.approx(
        auto.density[(-j) % n1, (i - j) % n2, (k + n3 // 3) % n3], rel=1e-12
    )


def test_same_density_either_way_two_channel() -> None:
    """中性子の 2 チャンネル(Ti の散乱長が負)でも同じ。総量も守られる。"""
    inp, _ = _synthetic_input(_rutile(), 0.8, (26, 26, 16), 0.01, neutron=True)
    cell = run_mem(inp, variables="cell")
    auto = run_mem(inp)
    assert auto.variables == "asymmetric" and auto.density_negative is not None
    assert "収束" in cell.message and "収束" in auto.message
    assert _relative_difference(cell.density, auto.density) < 5e-3
    voxel = inp.lattice.volume / auto.density.size
    assert float(auto.density_negative.sum() * voxel) == pytest.approx(inp.f000_negative, rel=1e-9)
    assert float(auto.density.sum() * voxel) == pytest.approx(inp.f000, rel=1e-9)


def test_grid_that_does_not_fit_falls_back_and_says_which_grid_would() -> None:
    """格子点数が対称操作に合わないときは、単位胞全体で解いて、合う点数を伝える。"""
    inp, _ = _synthetic_input(_nacl(), 1.0, (16, 16, 18), 0.02)
    res = run_mem(inp, max_outer=6)
    assert res.variables == "cell"
    assert "(18, 18, 18)" in res.message, res.message
    with pytest.raises(ValueError, match="対称操作に合いません"):
        run_mem(inp, variables="asymmetric")
    with pytest.raises(ValueError, match="variables"):
        run_mem(inp, variables="orbit")


def test_prior_without_the_symmetry_uses_the_whole_cell() -> None:
    """事前分布が対称でなければ単位胞全体で解く。対称な事前分布なら非対称単位で解けて、同じ解。"""
    inp, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    rng = np.random.default_rng(0)
    lumpy = 1.0 + 0.2 * rng.random(inp.grid)
    assert run_mem(inp, prior=lumpy, max_outer=4).variables == "cell"
    with pytest.raises(ValueError, match="対称性"):
        run_mem(inp, prior=lumpy, variables="asymmetric")
    # 対称な事前分布: 一様な事前分布で解いた密度をなまらせたもの
    first = run_mem(inp)
    prior = first.density**0.5
    cell = run_mem(inp, prior=prior, variables="cell")
    auto = run_mem(inp, prior=prior)
    assert auto.variables == "asymmetric"
    assert _relative_difference(cell.density, auto.density) < 5e-3


def test_zspa_runs_on_the_asymmetric_unit() -> None:
    """ZSPA も非対称単位で同じ解になる(更新の式は格子点ごとの式と同じ)。"""
    inp, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    cell = run_mem(inp, method="zspa", zspa_lambda=0.1, zspa_max_iter=300, variables="cell")
    auto = run_mem(inp, method="zspa", zspa_lambda=0.1, zspa_max_iter=300)
    assert auto.variables == "asymmetric"
    assert auto.chi2 == pytest.approx(cell.chi2, rel=1e-6)
    assert _relative_difference(cell.density, auto.density) < 1e-8
