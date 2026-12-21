"""中性子の 2 チャンネル MEM(負の散乱長): 正と負の密度の総量を、組成の値に固定して解く。

2026-12 までは総量を拘束せず、正と負のチャンネルの積を事前分布の積に固定していた。両方の
チャンネルに同じ背景が乗って総量が組成の値より大きくなり(ルチルで 38.9 と 22.6。組成の値は
23.2 と 6.9)、核密度のピークの高さが Dysnomia の約 1/3.5 になっていた
(docs/validation/phase6_mem.md 5.2 節)。
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from kaisetsu.mem import MEMInput, MEMResult, run_mem
from kaisetsu.scattering.neutron import NeutronScatteringLengths
from tests.unit.test_mem import _nacl, _rutile, _synthetic_input

GRID = (26, 26, 16)


@pytest.fixture(scope="module")
def solved() -> tuple[MEMInput, MEMResult]:
    """合成のルチル(中性子、Ti の散乱長が負)を、間隔 0.18 Å の格子で解いたもの。"""
    inp, _ = _synthetic_input(_rutile(), 0.8, GRID, 0.01, neutron=True)
    return inp, run_mem(inp)


def test_channel_totals_are_the_composition_values(solved: tuple[MEMInput, MEMResult]) -> None:
    """正のチャンネルの総量は T⁺、負のチャンネルの総量は T⁻(以前は 38.9 と 22.6 のように増えた)。"""
    inp, res = solved
    assert "収束" in res.message, res.message
    assert res.chi2 == pytest.approx(1.0, abs=0.05)
    assert res.density_negative is not None
    voxel = inp.lattice.volume / res.density.size
    negative = res.density_negative
    positive = res.density + negative
    assert np.all(positive >= 0) and np.all(negative >= 0)
    assert float(negative.sum() * voxel) == pytest.approx(inp.f000_negative, rel=1e-9)
    assert float(positive.sum() * voxel) == pytest.approx(inp.f000 + inp.f000_negative, rel=1e-9)


def test_no_background_common_to_both_channels(solved: tuple[MEMInput, MEMResult]) -> None:
    """同じ場所に正と負の両方が乗らない。

    以前の式では、どの格子点でも積が事前分布の積(τ⁺ τ⁻)に等しく、原子の無い所では両方が
    sqrt(τ⁺ τ⁻) だった。総量を固定すると、積はその 10⁻⁹ 倍ほどに下がる。
    """
    inp, res = solved
    assert res.density_negative is not None
    negative = res.density_negative
    positive = res.density + negative
    tau = math.sqrt((inp.f000 + inp.f000_negative) * inp.f000_negative) / inp.lattice.volume
    assert float(np.minimum(positive, negative).max()) < 0.01 * tau


def test_coarse_grid_stops_and_names_the_grid() -> None:
    """格子が粗くて鋭い核密度を表せないときは、λ を上げ続けずに止まり、格子のことを言う。"""
    inp, _ = _synthetic_input(_rutile(), 0.8, 16, 0.01, neutron=True)
    seen: list[float] = []
    res = run_mem(inp, progress=lambda _i, lam, _c: seen.append(lam))
    assert res.chi2 > 3.0
    assert "格子点の間隔" in res.message, res.message
    assert len(seen) < 12
    # 総量は届かないときも守られる
    assert res.density_negative is not None
    voxel = inp.lattice.volume / res.density.size
    assert float(res.density_negative.sum() * voxel) == pytest.approx(inp.f000_negative, rel=1e-9)


@pytest.mark.slow
def test_plateau_near_the_target_stops_the_search() -> None:
    """目標の近く(C = 1.5)で下げ止まるときも、探索を止める。

    以前は「下げ止まり」を C が目標の 3 倍より大きいときしか見ておらず、λ を 10³⁸ まで上げて
    探索の上限に達していた。
    """
    inp, _ = _synthetic_input(_rutile(), 0.8, (24, 24, 16), 0.01, neutron=True)
    seen: list[float] = []
    res = run_mem(inp, progress=lambda _i, lam, _c: seen.append(lam))
    assert 1.05 < res.chi2 < 3.0
    assert "下がらない" in res.message, res.message
    assert "格子点の間隔" in res.message
    assert len(seen) < 15
    assert max(seen) < 1.0e12


@pytest.mark.slow
def test_peak_height_is_the_true_nuclear_density() -> None:
    """核密度のピークの高さが、真の値 b / (2πU)^(3/2) に近い(以前は約 1/3.5)。

    Ti は格子点の上(原点)にあるので、格子点の値をそのまま比べる。球の中の総量は散乱長。
    """
    st = _rutile()
    inp, _ = _synthetic_input(st, 0.8, 32, 0.01, neutron=True)
    res = run_mem(inp)
    assert res.chi2 == pytest.approx(1.0, abs=0.05)
    table = NeutronScatteringLengths()
    b_ti = float(table.scattering_length("Ti").real)
    b_o = float(table.scattering_length("O").real)
    true_peak = b_ti / (2.0 * math.pi * st.site("Ti").u_iso) ** 1.5
    assert true_peak < -400.0
    assert float(res.density[0, 0, 0]) == pytest.approx(true_peak, rel=0.15)
    assert res.integrate_sphere([0, 0, 0], 0.5) == pytest.approx(b_ti, rel=0.05)
    assert res.integrate_sphere([0.305, 0.305, 0], 0.5) == pytest.approx(b_o, rel=0.05)


def test_two_channel_without_negative_total_is_one_channel() -> None:
    """負の散乱長の総量が 0 なのに 2 チャンネルを指定したら、1 チャンネルで解く。"""
    inp, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    one = run_mem(inp, max_outer=15)
    forced = run_mem(replace(inp, two_channel=True), max_outer=15)
    assert forced.density_negative is None
    assert np.array_equal(forced.density, one.density)
