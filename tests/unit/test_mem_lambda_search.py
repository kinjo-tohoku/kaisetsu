"""MEM の λ の探索: Dysnomia の例題との突き合わせ(2026-12-21)で見つかった問題の直し。

密度そのものは Dysnomia と合っていた(記録は docs/validation/phase6_mem.md)。直したのは、
誤差の大きいデータや F000 の σ の指定で λ の探索が外れる場合。
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from kaisetsu.mem import MEMInput, run_mem
from kaisetsu.mem.core import _next_lambda
from kaisetsu.reflections.hkl import generate_reflections
from kaisetsu.reflections.structure_factor import structure_factors
from kaisetsu.scattering import Radiation
from kaisetsu.scattering.xray import XrayScatteringFactors
from tests.unit.test_mem import _rutile, _synthetic_input


def _noisy_rutile(relative: float, grid: tuple[int, int, int] = (16, 16, 12)) -> MEMInput:
    """ルチルの合成 F(X 線、d ≥ 0.8 Å)に、どの反射にも同じ相対誤差の σ を付けたもの。"""
    st = _rutile()
    refl = generate_reflections(st.lattice, st.spacegroup, 0.8)
    f = structure_factors(
        st, refl.hkl, Radiation.xray(0.5), anomalous=dict.fromkeys(st.species_list(), 0j)
    )
    sigma = np.maximum(relative * np.abs(f), 0.05)
    f_obs = f + np.random.default_rng(0).normal(0, 1, len(f)) * sigma
    ex = st.expand()
    xt = XrayScatteringFactors()
    b = np.array([float(xt.f0(sp, 0.0)) for sp in ex.species])[ex.species_index]
    f000 = float(np.sum(b * ex.occupancy))
    return MEMInput(st.lattice, st.spacegroup, refl.hkl, f_obs, sigma, f000, grid)


def test_lambda_search_does_not_run_past_the_target() -> None:
    """目標を通り越したあと、同じ向きに走り続けない。

    一様な密度での C が目標の 30 倍に満たないデータ(相対誤差 20%)で、λ の初期値が小さいと、
    探索の最初の平らな部分の 2 点で割線を引いて λ を 100 倍ずつ上げ続け(3.4 × 10⁴¹ まで)、
    C = 24.6 のほぼ一様な密度を「λ の探索が上限に達しました」と返していた。
    """
    seen: list[float] = []
    res = run_mem(_noisy_rutile(0.2), lam0=5e-6, progress=lambda _i, lam, _c: seen.append(lam))
    assert "収束" in res.message, res.message
    assert res.chi2 == pytest.approx(1.0, abs=0.03)
    assert max(seen) < 1.0e4
    assert res.density.max() > 50.0 * res.density.min()  # 一様ではない


def test_next_lambda_uses_the_secant_from_either_side() -> None:
    """割線を使う条件は傾きの符号。目標の下側から λ を下げながら近づくときも割線を使う。

    以前は下側からは必ず典型の傾き(−1.7)で刻み、付属の PbSO4(実際の傾き −0.71)で外側の
    反復が 5 回余計にかかっていた。
    """

    def secant(points: list[tuple[float, float]]) -> float:
        (x1, y1), (x2, y2) = points
        return math.exp(x2 - y2 * (x2 - x1) / (y2 - y1))

    below = [(math.log(0.572), math.log(0.748)), (math.log(0.483), math.log(0.844))]
    assert _next_lambda(below, below, None, 0.483, 1.0) == pytest.approx(secant(below))
    above = [(math.log(0.30), math.log(1.60)), (math.log(0.34), math.log(1.46))]
    assert _next_lambda(above, above, 0.34, None, 1.0) == pytest.approx(secant(above))


def test_next_lambda_does_not_keep_going_past_the_target() -> None:
    """直近の点がもう目標を通り越していたら、同じ向きへは進まない(打ち切りの点でも)。"""
    flat = [(math.log(5e-6), math.log(26.0)), (math.log(3.4e-5), math.log(25.9))]
    crossed = [*flat, (math.log(0.34), math.log(3.95)), (math.log(34.0), math.log(0.268))]
    # 収束した点は最初の平らな 2 点だけ。その割線は λ を上げる向きだが、直近の点は C < 目標
    lam = _next_lambda(crossed, flat, None, None, 1.0)
    assert lam < 34.0
    assert lam == pytest.approx(34.0 * math.exp(-math.log(0.268) / -1.7))
    # 打ち切りの点の C > 目標は当てにならないので、その点から λ を下げる提案は止めない
    truncated_above = [(math.log(0.2), math.log(0.37)), (math.log(0.18), math.log(1.07))]
    converged = [truncated_above[0]]
    assert _next_lambda(truncated_above, converged, None, 0.2, 1.0) < 0.18


def test_small_sigma_f000_does_not_stop_the_search() -> None:
    """F000 の σ を小さく指定しても、λ の初期値の見積もりが狂わない。

    以前は (000) の項が見積もりの和を支配して λ が小さすぎる所から始まり、「λ を大きくしても
    C が下がらない」の判定にかかって、C が数千のまま 0.3 秒で返っていた。
    """
    inp, _ = _synthetic_input(_rutile(), 0.8, 16, 0.01)
    res = run_mem(replace(inp, sigma_f000=1.0e-6 * inp.f000))
    assert "収束" in res.message, res.message
    assert res.chi2 == pytest.approx(1.0, abs=0.03)


def test_prior_is_returned_when_the_data_do_not_constrain_the_density() -> None:
    """一様な密度でもう C が目標以下なら、探索せずにそう言って一様な密度を返す。"""
    inp = _noisy_rutile(0.2)
    loose = replace(inp, sigma=100.0 * inp.sigma)
    res = run_mem(loose)
    assert "事前分布" in res.message and "上限に達しました" not in res.message
    assert res.chi2 < 1.0 and res.lam == 0.0
    assert res.density.max() == pytest.approx(res.density.min(), rel=1e-9)
