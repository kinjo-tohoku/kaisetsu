"""中性子の磁気構造因子。

非偏極中性子の磁気散乱は、磁気構造因子ベクトル

    F_M(h) = p Σ_j occ_j f_j(s) T_j(h) m_j exp(2πi h·x_j)        [fm]

のうち、散乱ベクトルに垂直な成分だけが効く:

    F_M⊥ = F_M − (ê·F_M) ê        |F_M⊥|² = |F_M|² − |ê·F_M|²        ê = Q/|Q|

和は単位胞内の全原子(磁気対称操作で展開済み)にわたる。m_j は磁気モーメント [μB](直交座標の
成分)、f_j は磁気形状因子、p = γ r_e / 2 = 2.695 fm/μB、T_j は温度因子(核と同じ)。粉末の強度は
核と磁気の単純な和 |F_N|² + |F_M⊥|² に比例する(非偏極では干渉項が消える)。

F_M(−h) = F_M(h)* なので |F_M⊥(−h)|² = |F_M⊥(h)|²。磁気空間群の操作で移り合う反射も
|F_M⊥|² が等しいので、核と同じ多重度が使える。

出典: G. L. Squires, Introduction to the Theory of Thermal Neutron Scattering (1978) 7 章、
式 (7.36)〜(7.42)。J. Rodríguez-Carvajal, Physica B 192, 55-69 (1993)(粉末の磁気構造解析)。
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.structure import ExpandedAtoms, Structure
from kaisetsu.scattering.magnetic import MAGNETIC_SCATTERING_LENGTH, magnetic_form_factor

FloatArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]

TWO_PI2 = 2.0 * math.pi**2


def magnetic_structure_factors(
    structure: Structure,
    hkl: npt.ArrayLike,
    *,
    expanded: ExpandedAtoms | None = None,
    form_override: Mapping[str, npt.ArrayLike] | None = None,
    chunk: int = 2048,
) -> ComplexArray:
    """磁気構造因子ベクトル F_M (N, 3) [fm](直交座標の成分)。

    Args:
        form_override: イオンの名前 → 磁気形状因子の値(スカラーか (N,) の配列)。検証用に、
            表の代わりに別のプログラムの値を使う
    """
    h = np.atleast_2d(np.asarray(hkl, dtype=np.int64))
    ex = expanded if expanded is not None else structure.expand()
    n = len(h)
    out = np.zeros((n, 3), dtype=np.complex128)
    magnetic = ex.magnetic_form_index >= 0 if len(ex.magnetic_form_index) else np.zeros(0, bool)
    # モーメントが 0 の原子は寄与しない(磁気形状因子も要らない)
    magnetic = magnetic & np.any(ex.moments != 0.0, axis=1) if magnetic.any() else magnetic
    if n == 0 or not magnetic.any():
        return out
    inv_d2 = structure.lattice.inverse_d_squared(h)
    s = 0.5 * np.sqrt(inv_d2)
    idx = np.nonzero(magnetic)[0]
    form = np.zeros((n, len(idx)))
    cache: dict[tuple[str, float], FloatArray] = {}
    for j, a in enumerate(idx):
        ion = ex.magnetic_forms[int(ex.magnetic_form_index[a])]
        if form_override is not None and ion in form_override:
            form[:, j] = np.asarray(form_override[ion], dtype=np.float64)
            continue
        key = (ion, float(ex.lande_g[a]))
        if key not in cache:
            cache[key] = magnetic_form_factor(ion).value(s, key[1])
        form[:, j] = cache[key]
    pos = ex.positions[idx]
    occ = ex.occupancy[idx]
    mom = ex.moments[idx]
    aniso = ex.is_anisotropic[idx]
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        hh = h[sl].astype(np.float64)
        t = np.exp(-TWO_PI2 * np.outer(inv_d2[sl], ex.u_iso[idx]))
        if aniso.any():
            t_aniso = np.exp(-np.einsum("ni,aij,nj->na", hh, ex.beta[idx], hh))
            t = np.where(aniso[None, :], t_aniso, t)
        phase = np.exp(2j * math.pi * (hh @ pos.T))
        w = occ[None, :] * form[sl] * t * phase  # (n, Na)
        out[sl] = w @ mom
    return np.asarray(MAGNETIC_SCATTERING_LENGTH * out, dtype=np.complex128)


def magnetic_structure_factor_squared(
    structure: Structure,
    hkl: npt.ArrayLike,
    *,
    expanded: ExpandedAtoms | None = None,
    form_override: Mapping[str, npt.ArrayLike] | None = None,
    chunk: int = 2048,
) -> FloatArray:
    """反射 hkl (N, 3) の |F_M⊥|² (N,) [fm²](散乱ベクトルに垂直な成分の強度)。"""
    h = np.atleast_2d(np.asarray(hkl, dtype=np.int64))
    f = magnetic_structure_factors(
        structure, h, expanded=expanded, form_override=form_override, chunk=chunk
    )
    if len(h) == 0:
        return np.zeros(0)
    # 散乱ベクトルの向き(直交座標): Q = (A⁻¹)ᵀ h。A の列が a, b, c
    a_inv = np.linalg.inv(structure.lattice.orthogonalization_matrix)
    q = h.astype(np.float64) @ a_inv
    norm = np.linalg.norm(q, axis=1)
    e = q / np.where(norm > 0.0, norm, 1.0)[:, None]
    parallel = np.einsum("ni,ni->n", e, f)
    total = np.sum(np.abs(f) ** 2, axis=1)
    return np.asarray(np.maximum(total - np.abs(parallel) ** 2, 0.0), dtype=np.float64)


__all__ = ["magnetic_structure_factor_squared", "magnetic_structure_factors"]
