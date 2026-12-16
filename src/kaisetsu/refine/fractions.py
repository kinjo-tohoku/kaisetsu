"""多相混合物の重量分率と、その誤差の伝播に使う微分。

重量分率は Hill & Howard, J. Appl. Cryst. 20, 467 (1987) の W_p ∝ S_p (ZMV)_p。スケール因子が
1/V を陽に含むこのプログラムの定義では

    W_p = S_p M_p / Σ_j S_j M_j        (M は単位胞の質量)

になる。微小吸収の補正は Brindley, Phil. Mag. 36, 347 (1945)、Taylor & Matulis,
J. Appl. Cryst. 24, 14 (1991) の W_p ∝ S_p M_p / τ_p。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from kaisetsu.profile.corrections import brindley_factor

FloatArray = npt.NDArray[np.float64]

#: τ_p は混合物の平均の線吸収係数(= 重量分率)に依存するので、この回数だけ代入を繰り返す
BRINDLEY_ITERATIONS = 6
#: 中心差分の刻み(値に対する比)
DIFF_STEP = 1.0e-6


@dataclass(frozen=True)
class Microabsorption:
    """Brindley の微小吸収補正に使う相ごとの量(並びはスケール因子と同じ)。

    Attributes:
        mu: 線吸収係数 μ_p [1/cm]
        volume: 単位胞の体積 V_p [Å³](密度 ρ_p ∝ M_p / V_p を作るのに使う)
        radius: 粒子半径 R_p [cm]
    """

    mu: FloatArray
    volume: FloatArray
    radius: FloatArray


def _normalized(raw: FloatArray) -> FloatArray:
    total = float(raw.sum())
    return raw / total if total > 0 else np.zeros_like(raw)


def weight_fractions(
    scales: npt.ArrayLike, masses: npt.ArrayLike, micro: Microabsorption | None = None
) -> FloatArray:
    """スケール因子 S_p と単位胞の質量 M_p から重量分率 W_p を求める(和が 0 以下なら全部 0)。

    micro を与えると W_p ∝ S_p M_p / τ_p、τ_p = τ((μ_p − μ̄) R_p)。μ̄ は体積分率
    (∝ W_p / ρ_p ∝ W_p V_p / M_p)で平均した線吸収係数で、W_p に依存するので
    `BRINDLEY_ITERATIONS` 回の代入で決める。
    """
    s = np.asarray(scales, dtype=np.float64)
    m = np.asarray(masses, dtype=np.float64)
    raw = s * m
    if micro is not None:
        tau = np.ones_like(raw)
        for _ in range(BRINDLEY_ITERATIONS):
            w = _normalized(raw / tau)
            vol = np.divide(w * micro.volume, m, out=np.zeros_like(w), where=m > 0)
            vtot = float(vol.sum())
            mu_bar = float(vol @ micro.mu) / vtot if vtot > 0 else 0.0
            tau = brindley_factor((micro.mu - mu_bar) * micro.radius)
        raw = raw / tau
    return _normalized(raw)


def _central_difference(
    function: Callable[[FloatArray], FloatArray], values: FloatArray
) -> FloatArray:
    """function の values についての微分(行が出力、列が values)。"""
    n = len(values)
    jac = np.zeros((n, n))
    typical = float(np.max(np.abs(values))) if n else 0.0
    for j in range(n):
        h = DIFF_STEP * max(abs(float(values[j])), 1.0e-3 * typical)
        if h <= 0:
            continue
        plus, minus = values.copy(), values.copy()
        plus[j] += h
        minus[j] -= h
        jac[:, j] = (function(plus) - function(minus)) / (2.0 * h)
    return jac


def fraction_jacobians(
    scales: npt.ArrayLike, masses: npt.ArrayLike, micro: Microabsorption | None = None
) -> tuple[FloatArray, FloatArray]:
    """重量分率の微分 (∂W_i/∂S_j, ∂W_i/∂M_j)。誤差の伝播 C_W = J C Jᵀ に使う。

    補正が無ければ T = Σ_j S_j M_j として

        ∂W_i/∂S_j = (δ_ij − W_i) M_j / T,    ∂W_i/∂M_j = (δ_ij − W_i) S_j / T

    微小吸収の補正を入れると、τ_p が重量分率そのものに依存して閉じた式にならないので、
    `weight_fractions` を中心差分で微分する(補正が無いときも同じ計算で、上の式との差は相対
    10⁻⁹ 程度)。線吸収係数と単位胞の体積は定数として扱う。
    """
    s = np.array(scales, dtype=np.float64)
    m = np.array(masses, dtype=np.float64)
    by_scale = _central_difference(lambda v: weight_fractions(v, m, micro), s)
    by_mass = _central_difference(lambda v: weight_fractions(s, v, micro), m)
    return by_scale, by_mass
