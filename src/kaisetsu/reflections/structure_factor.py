"""構造因子 F(hkl) の計算。

    F(h) = Σ_j occ_j f_j(s, λ) T_j(h) exp(2πi h·x_j)

和は単位胞内の全原子(対称展開済み)にわたる。
    - f_j: X 線では f0(s) + f' + i f''、中性子では散乱長 b [fm]
    - T_j: 温度因子。等方性 exp(-8π^2 U s^2) = exp(-2π^2 U / d^2)、
      異方性 exp(-h^T β h), β_ij = 2π^2 a*_i a*_j U^{ij}
    - s = sinθ/λ = 1/(2d)

出典: Giacovazzo Ch. 3.2; Pecharsky & Zavalij 式 2.90-2.100。
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.atoms import normalize_species, split_species
from kaisetsu.crystal.lattice import Lattice
from kaisetsu.crystal.structure import ExpandedAtoms, Structure
from kaisetsu.scattering.neutron import NeutronScatteringLengths
from kaisetsu.scattering.radiation import Radiation
from kaisetsu.scattering.xray import TableName, XrayScatteringFactors

FloatArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]

TWO_PI2 = 2.0 * math.pi**2


def species_scattering_factors(
    species: tuple[str, ...],
    s: FloatArray,
    radiation: Radiation,
    *,
    xray_table: TableName = "it1992",
    anomalous: Mapping[str, complex] | None = None,
    f0_override: Mapping[str, npt.ArrayLike] | None = None,
    override: Mapping[str, npt.ArrayLike] | None = None,
) -> ComplexArray:
    """散乱種ごとの散乱因子 (N_refl, N_species)。

    Args:
        species: 散乱種のラベル
        s: sinθ/λ [Å^-1] (N_refl,)
        radiation: 放射線
        xray_table: f0 のテーブル
        anomalous: 散乱種 → f' + i f'' の上書き(検証用)。None なら Cromer-Liberman で計算。
        f0_override: 散乱種 → f0 配列 (N_refl,) の上書き(検証用)。
        override: 散乱種 → 散乱因子そのもの(スカラーまたは (N_refl,) 配列、複素数可)の上書き。
            X 線・中性子どちらでも使える(他の上書きより優先)。
    """
    n = len(s)
    out = np.zeros((n, len(species)), dtype=np.complex128)
    if radiation.is_neutron:
        table = NeutronScatteringLengths()
        for j, sp in enumerate(species):
            # 散乱種のラベルに無ければ元素記号で引く(同位体の選択は元素ごと。"B3+" にも
            # ¹¹B を効かせる)
            key = sp if override is not None and sp in override else None
            if override is not None and key is None:
                try:
                    el = split_species(normalize_species(sp))[0]
                except ValueError:
                    el = ""  # "11B" など同位体のラベルそのもの: 元素では引かない
                key = el if el in override else None
            if override is not None and key is not None:
                out[:, j] = np.asarray(override[key], dtype=np.complex128)
            else:
                out[:, j] = table.scattering_length(sp)
        return out
    xr = XrayScatteringFactors(xray_table)
    for j, sp in enumerate(species):
        if override is not None and sp in override:
            out[:, j] = np.asarray(override[sp], dtype=np.complex128)
            continue
        if f0_override is not None and sp in f0_override:
            f0 = np.asarray(f0_override[sp], dtype=np.float64)
        else:
            f0 = xr.f0(sp, s)
        if anomalous is not None and sp in anomalous:
            fa = complex(anomalous[sp])
        else:
            fa = xr.anomalous(sp, radiation.wavelength)
        out[:, j] = f0 + fa
    return out


def _temperature_factors(ex: ExpandedAtoms, hkl: FloatArray, inv_d2: FloatArray) -> FloatArray:
    """温度因子 T_j(h)(反射 × 原子)。異方性の原子は exp(−h^T β h)、ほかは exp(−2π² U / d²)。"""
    aniso = ex.is_anisotropic
    t_iso = np.exp(-TWO_PI2 * np.outer(inv_d2, ex.u_iso))  # (n, Na)
    if not aniso.any():
        return np.asarray(t_iso)
    t_aniso = np.exp(-np.einsum("ni,aij,nj->na", hkl, ex.beta, hkl))
    return np.asarray(np.where(aniso[None, :], t_aniso, t_iso))


def structure_factor_parts(
    structure: Structure,
    hkl: npt.ArrayLike,
    radiation: Radiation,
    *,
    expanded: ExpandedAtoms | None = None,
    xray_table: TableName = "it1992",
    anomalous: Mapping[str, complex] | None = None,
    f0_override: Mapping[str, npt.ArrayLike] | None = None,
    override: Mapping[str, npt.ArrayLike] | None = None,
    chunk: int = 2048,
) -> tuple[ComplexArray, ComplexArray]:
    """構造因子を散乱因子の実部と虚部の寄与 (A, B) に分けて返す。F = A + iB。

        A(h) = Σ_j occ_j Re(f_j) T_j exp(2πi h·x_j)
        B(h) = Σ_j occ_j Im(f_j) T_j exp(2πi h·x_j)

    X 線では Re f = f0 + f'、Im f = f''(中性子では散乱長の実部・虚部)。occ、T は実数なので
    F(-h) = conj(A) + i conj(B) となり、Friedel 対の |F|² の平均は |A|² + |B|² になる
    (`powder_structure_factor_squared`)。
    """
    h = np.atleast_2d(np.asarray(hkl, dtype=np.int64))
    ex = expanded if expanded is not None else structure.expand()
    inv_d2 = structure.lattice.inverse_d_squared(h)
    s = 0.5 * np.sqrt(inv_d2)
    f_species = species_scattering_factors(
        ex.species,
        s,
        radiation,
        xray_table=xray_table,
        anomalous=anomalous,
        f0_override=f0_override,
        override=override,
    )

    n = len(h)
    a = np.empty(n, dtype=np.complex128)
    b = np.empty(n, dtype=np.complex128)
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        hh = h[sl].astype(np.float64)
        f_atom = f_species[sl][:, ex.species_index]  # (n, Na)
        t = _temperature_factors(ex, hh, inv_d2[sl])
        phase = np.exp(2j * math.pi * (hh @ ex.positions.T))  # (n, Na)
        w = ex.occupancy[None, :] * t * phase
        a[sl] = np.sum(f_atom.real * w, axis=1)
        b[sl] = np.sum(f_atom.imag * w, axis=1)
    return a, b


#: `powder_f2_derivatives` が微分する量(CIF の U_ij の並び)
_UIJ = {"u11": (0, 0), "u22": (1, 1), "u33": (2, 2), "u12": (0, 1), "u13": (0, 2), "u23": (1, 2)}


@dataclass
class F2Derivatives:
    """粉末の |F|² の、構造の量による微分(`powder_f2_derivatives`)。"""

    #: (サイトの添字, 量の名前) → 反射ごとの微分。量は x, y, z, occ と、uiso または u11〜u23
    sites: dict[tuple[int, str], FloatArray]
    #: 反射ごとの 1/d² と、∂|F|²/∂(1/d²)(散乱因子と、等方性の温度因子を通る分)
    inv_d2: FloatArray
    by_inv_d2: FloatArray
    #: 逆格子の軸の長さ a*, b*, c* と、∂|F|²/∂(ln a*_i)(反射, 3)(異方性の温度因子を通る分)
    reciprocal: FloatArray
    by_reciprocal: FloatArray

    def f2_change(self, lattice: Lattice, hkl: npt.ArrayLike) -> FloatArray:
        """格子だけを lattice に少し変えたときの |F|² の変化(1 次)。"""
        rec = lattice.reciprocal
        axes = np.array([rec.a, rec.b, rec.c])
        return np.asarray(
            self.by_inv_d2 * (lattice.inverse_d_squared(hkl) - self.inv_d2)
            + self.by_reciprocal @ np.log(axes / self.reciprocal)
        )


def _form_factor_slopes(
    species: tuple[str, ...],
    s: FloatArray,
    radiation: Radiation,
    *,
    xray_table: TableName,
    override: Mapping[str, npt.ArrayLike] | None,
) -> FloatArray:
    """散乱種ごとの ∂f/∂(1/d²)(反射 × 散乱種)。X 線の f0 だけが角度による(1/d² = 4 s²)。"""
    out = np.zeros((len(s), len(species)))
    if radiation.is_neutron:
        return out
    xr = XrayScatteringFactors(xray_table)
    for j, sp in enumerate(species):
        if override is None or sp not in override:
            out[:, j] = 0.25 * xr.f0_slope(sp, s)
    return out


def powder_f2_derivatives(
    structure: Structure,
    hkl: npt.ArrayLike,
    radiation: Radiation,
    *,
    sites: Collection[int] | None = None,
    xray_table: TableName = "it1992",
    anomalous: Mapping[str, complex] | None = None,
    override: Mapping[str, npt.ArrayLike] | None = None,
    chunk: int = 2048,
) -> F2Derivatives:
    """粉末の |F|²(`powder_structure_factor_squared` の核の部分)を、サイトの量と格子で微分する。

    |F|² = |A|² + |B|²(A、B は `structure_factor_parts`)の微分は 2 Re(A* ∂A + B* ∂B)。
    u_j = T_j exp(2πi h·x_j)、Z_j = 2 (A* Re f_j + B* Im f_j) u_j とすると、サイトの像 j
    (x_j = R_j x + t_j)の和で

        ∂|F|²/∂occ  = Σ_j Re Z_j
        ∂|F|²/∂x_α  = −2π Σ_j occ_j (h R_j)_α Im Z_j
        ∂|F|²/∂U_iso = −(2π²/d²) Σ_j occ_j Re Z_j
        ∂|F|²/∂U_αβ = −2π² m_αβ Σ_j occ_j g_α g_β Re Z_j

    (g = (h_i a*_i) R_j。m_αβ は対角で 1、ほかは 2)。

    特殊位置では、許される向きの変位について、同じ像を作るどの操作でも同じ値になる。

    格子は、1/d²(f0 と等方性の温度因子)と、逆格子の軸の長さ(異方性の β_ij = 2π² a*_i a*_j U_ij)を
    通して効く(原子の分率座標は変えない)。

    Args:
        sites: 微分するサイトの添字。None なら全部

    出典: Giacovazzo『Fundamentals of Crystallography』2.7 節(構造因子の微分)
    """
    h = np.atleast_2d(np.asarray(hkl, dtype=np.int64))
    ex = structure.expand()
    inv_d2 = structure.lattice.inverse_d_squared(h)
    s = 0.5 * np.sqrt(inv_d2)
    f_species = species_scattering_factors(
        ex.species, s, radiation, xray_table=xray_table, anomalous=anomalous, override=override
    )
    slopes = _form_factor_slopes(ex.species, s, radiation, xray_table=xray_table, override=override)
    rec = structure.lattice.reciprocal
    astar = np.array([rec.a, rec.b, rec.c])
    rot = structure.spacegroup.rotations[ex.op_index].astype(np.float64)  # (Na, 3, 3)
    wanted = range(structure.n_sites) if sites is None else sorted(sites)
    images = {i: np.flatnonzero(ex.site_index == i) for i in wanted}
    out: dict[tuple[int, str], FloatArray] = {}
    n = len(h)
    by_inv_d2 = np.empty(n)
    by_reciprocal = np.zeros((n, 3))
    aniso = np.flatnonzero(ex.is_anisotropic)
    # 等方性の温度因子の ∂(ln T)/∂(1/d²)(異方性の原子は 0)
    iso_slope = np.where(ex.is_anisotropic, 0.0, -TWO_PI2 * ex.u_iso)

    def put(site: int, name: str, sl: slice, values: FloatArray) -> None:
        out.setdefault((site, name), np.zeros(n))[sl] = values

    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        hh = h[sl].astype(np.float64)
        f_atom = f_species[sl][:, ex.species_index]
        u = _temperature_factors(ex, hh, inv_d2[sl]) * np.exp(2j * math.pi * (hh @ ex.positions.T))
        w = ex.occupancy[None, :] * u
        a = np.sum(f_atom.real * w, axis=1)
        b = np.sum(f_atom.imag * w, axis=1)
        z = 2.0 * (a.conj()[:, None] * f_atom.real + b.conj()[:, None] * f_atom.imag) * u
        f_slope = slopes[sl][:, ex.species_index]
        by_inv_d2[sl] = np.sum(
            2.0 * f_slope * (a.conj()[:, None] * w).real + iso_slope * ex.occupancy * z.real, axis=1
        )
        if aniso.size:
            # ∂(h^T β h)/∂(ln a*_i) = 2 h_i (β h)_i
            bh = np.einsum("aij,nj->nai", ex.beta[aniso], hh)
            weight = -2.0 * ex.occupancy[aniso] * z.real[:, aniso]
            by_reciprocal[sl] = hh * np.einsum("na,nai->ni", weight, bh)
        for i, idx in images.items():
            occ = float(structure.sites[i].occupancy)
            re, im = z.real[:, idx], z.imag[:, idx]
            total = re.sum(axis=1)
            put(i, "occ", sl, total)
            hr = np.einsum("ni,aij->naj", hh, rot[idx])
            grad = -2.0 * math.pi * occ * np.einsum("na,naj->nj", im, hr)
            for k, nm in enumerate("xyz"):
                put(i, nm, sl, grad[:, k])
            if not structure.sites[i].is_anisotropic:
                put(i, "uiso", sl, -TWO_PI2 * occ * inv_d2[sl] * total)
                continue
            g = np.einsum("ni,aij->naj", hh * astar, rot[idx])
            for nm, (p, q) in _UIJ.items():
                m = 1.0 if p == q else 2.0
                put(i, nm, sl, -TWO_PI2 * m * occ * np.sum(re * g[:, :, p] * g[:, :, q], axis=1))
    return F2Derivatives(out, inv_d2, by_inv_d2, astar, by_reciprocal)


def structure_factors(
    structure: Structure,
    hkl: npt.ArrayLike,
    radiation: Radiation,
    *,
    expanded: ExpandedAtoms | None = None,
    xray_table: TableName = "it1992",
    anomalous: Mapping[str, complex] | None = None,
    f0_override: Mapping[str, npt.ArrayLike] | None = None,
    override: Mapping[str, npt.ArrayLike] | None = None,
    chunk: int = 2048,
) -> ComplexArray:
    """反射 hkl (N, 3) の構造因子 F (N,) を返す。

    X 線では電子単位、中性子では fm 単位。
    """
    a, b = structure_factor_parts(
        structure,
        hkl,
        radiation,
        expanded=expanded,
        xray_table=xray_table,
        anomalous=anomalous,
        f0_override=f0_override,
        override=override,
        chunk=chunk,
    )
    return np.asarray(a + 1j * b, dtype=np.complex128)


def powder_structure_factor_squared(
    structure: Structure,
    hkl: npt.ArrayLike,
    radiation: Radiation,
    *,
    expanded: ExpandedAtoms | None = None,
    xray_table: TableName = "it1992",
    anomalous: Mapping[str, complex] | None = None,
    f0_override: Mapping[str, npt.ArrayLike] | None = None,
    override: Mapping[str, npt.ArrayLike] | None = None,
    magnetic_form_override: Mapping[str, npt.ArrayLike] | None = None,
    chunk: int = 2048,
) -> FloatArray:
    """粉末の反射強度に使う |F|²: Friedel 対 (hkl) と (-h-k-l) の |F|² の平均。

    中性子で、構造に磁気モーメントがあれば、磁気散乱 |F_M⊥|² を足す(非偏極中性子では核と
    磁気の干渉項が消えるので単純な和。`kaisetsu.reflections.magnetic`)。

    粉末では hkl と -h-k-l が同じ 2θ に重なり、ラウエ群の多重度は両方を数える。
    非中心対称構造では異常分散(f'')のため |F(h)|² ≠ |F(-h)|²(Friedel 則の破れ)なので、
    代表 1 本の |F|² に多重度を掛けると代表の選び方で強度が変わる。平均は

        (|F(h)|² + |F(-h)|²) / 2 = |A|² + |B|²

    (A、B は `structure_factor_parts`)。中心対称構造では A、B の位相が揃うので |F|² と同じ。
    出典: Giacovazzo『Fundamentals of Crystallography』3.5(異常分散と Friedel 則)、
    IUCr Online Dictionary "Friedel's law"。GSAS-II 5.7.4 の粉末の分岐は代表 1 本の |F|² を
    使う(GSASIIstrMath.py の StructureFactor2。平均形はコメントアウトされている)ので、
    非中心対称の X 線では GSAS-II と 1% 程度ずれることがある(レビュー 2026-10-17 #2)。
    """
    a, b = structure_factor_parts(
        structure,
        hkl,
        radiation,
        expanded=expanded,
        xray_table=xray_table,
        anomalous=anomalous,
        f0_override=f0_override,
        override=override,
        chunk=chunk,
    )
    f2 = np.asarray(np.abs(a) ** 2 + np.abs(b) ** 2, dtype=np.float64)
    if radiation.is_neutron and structure.is_magnetic:
        from kaisetsu.reflections.magnetic import magnetic_structure_factor_squared

        f2 = f2 + magnetic_structure_factor_squared(
            structure, hkl, expanded=expanded, form_override=magnetic_form_override, chunk=chunk
        )
    return f2
