"""変調構造(非整合構造を含む)の反射と構造因子。

散乱ベクトル Q = H + m q(H は主反射の指数、m は衛星反射の次数、q は変調ベクトル)での構造因子は、
内部座標 x についての 1 周期の積分で書ける(`kaisetsu.crystal.modulation` の記法):

    F(H, m) = Σ_μ occ_μ f_μ(Q) T_μ(Q) e^{2πi H·r̄_μ} ∫₀¹ exp{2πi [Q·u_μ(x) + m x]} dx

μ は単位胞の中の全部の原子(対称操作で展開したもの)、u_μ(x) は変位の変調。変位の変調が無ければ
積分は m = 0 で 1、それ以外で 0 になり、ふつうの構造因子に戻る。磁気構造因子(ベクトル)は
積分の中にモーメント M_μ(x) = M0_μ + (変調分)を掛ける:

    F_M(H, m) = p Σ_μ occ_μ f_μ(Q) T_μ(Q) e^{2πi H·r̄_μ} ∫₀¹ M_μ(x) exp{2πi [Q·u_μ(x) + m x]} dx

余弦・正弦の振幅 Mc、Ms だけの変調では、1 次の衛星の振幅は (Mc ± i Ms) / 2 になる(スピン密度波は
Ms = 0、らせんは Mc ⟂ Ms)。積分は等間隔の点の和で計算する(周期関数なので少ない点で収束する)。

対称操作 g = ({R|v}, ε, τ)(x4 の式に混ざる x1〜x3 の係数を n とする。q が一般の向きなら n = 0)に
ついて F(H, m) = e^{2πi (H·v + m τ)} F(H R + m n, ε m) なので、(H R + m n, ε m) = (H, m) で
H·v + m τ が整数でない反射は消える。粉末では (H, m) と (H R + m n, ε m)、(−H, −m) が同じ位置に
重なる。

出典: S. van Smaalen, Incommensurate Crystallography (2007) 2 章(構造因子)、3 章(超空間群と
反射条件)。磁気: J. Rodríguez-Carvajal, Physica B 192, 55 (1993)(伝播ベクトルと Fourier 係数)。
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.modulation import ModulatedAtoms, expand_modulation
from kaisetsu.crystal.structure import ExpandedAtoms, Structure
from kaisetsu.errors import PatternSizeError
from kaisetsu.i18n import tr
from kaisetsu.reflections.hkl import MAX_HKL_CANDIDATES, ReflectionList, generate_reflections
from kaisetsu.reflections.structure_factor import (
    powder_structure_factor_squared,
    species_scattering_factors,
)
from kaisetsu.scattering import Radiation
from kaisetsu.scattering.magnetic import MAGNETIC_SCATTERING_LENGTH, magnetic_form_factor
from kaisetsu.scattering.xray import TableName

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
ComplexArray = npt.NDArray[np.complex128]

TWO_PI2 = 2.0 * math.pi**2
#: 内部座標の積分の点の数の既定値(変位が大きいとき・高調波が多いときは増やす)
GRID_POINTS = 32


def _grid(structure: Structure, mod_atoms: ModulatedAtoms, order: int) -> FloatArray:
    """積分の点 x(等間隔)。衛星の次数と高調波の数に応じて点を増やす。"""
    n = max(GRID_POINTS, 16 * (order + mod_atoms.n_harmonics))
    return np.arange(n, dtype=np.float64) / n


def _prepare(
    structure: Structure,
    hkl: npt.ArrayLike,
    satellite: npt.ArrayLike,
    expanded: ExpandedAtoms | None,
) -> tuple[FloatArray, IntArray, FloatArray, ExpandedAtoms, ModulatedAtoms, FloatArray]:
    mod = structure.modulation
    if mod is None:
        raise ValueError(tr("この構造には変調がありません"))
    h = np.atleast_2d(np.asarray(hkl, dtype=np.float64))
    m = np.asarray(satellite, dtype=np.int64).reshape(-1)
    if len(m) != len(h):
        raise ValueError(tr("hkl と衛星反射の次数の数が合いません"))
    ex = expanded if expanded is not None else structure.expand()
    mod_atoms = expand_modulation(structure, ex)
    q_vec = h + m[:, None] * mod.q[None, :]
    x = _grid(structure, mod_atoms, int(np.max(np.abs(m))) if len(m) else 0)
    return h, m, q_vec, ex, mod_atoms, x


def _temperature(ex: ExpandedAtoms, q_vec: FloatArray, inv_d2: FloatArray) -> FloatArray:
    t = np.exp(-TWO_PI2 * np.outer(inv_d2, ex.u_iso))
    if ex.is_anisotropic.any():
        t_aniso = np.exp(-np.einsum("ni,aij,nj->na", q_vec, ex.beta, q_vec))
        t = np.where(ex.is_anisotropic[None, :], t_aniso, t)
    return np.asarray(t, dtype=np.float64)


def _modulation_integrals(
    q_vec: FloatArray,
    m: IntArray,
    mod_atoms: ModulatedAtoms,
    x: FloatArray,
    atoms: IntArray,
    weights: FloatArray | None = None,
) -> ComplexArray:
    """∫ w(x) exp{2πi [Q·u(x) + m x]} dx を、反射 × 原子について計算する。

    weights が None なら w = 1 で (n, Na)、(Na, Nt, 3) を渡せばベクトルの重みで (n, Na, 3)。
    """
    u = mod_atoms.displacements_at(x)[atoms]  # (Na, Nt, 3)
    carrier = np.exp(2j * np.pi * np.outer(m, x))  # (n, Nt)
    out_shape = (len(q_vec), len(atoms)) if weights is None else (len(q_vec), len(atoms), 3)
    out = np.zeros(out_shape, dtype=np.complex128)
    moving = np.any(u != 0.0, axis=(1, 2))
    for j in range(len(atoms)):
        if moving[j]:
            wave = np.exp(2j * np.pi * (q_vec @ u[j].T)) * carrier  # (n, Nt)
        else:
            wave = carrier
        if weights is None:
            out[:, j] = wave.mean(axis=1)
        else:
            out[:, j, :] = (wave @ weights[j]) / len(x)
    return out


def modulated_structure_factor_parts(
    structure: Structure,
    hkl: npt.ArrayLike,
    satellite: npt.ArrayLike,
    radiation: Radiation,
    *,
    expanded: ExpandedAtoms | None = None,
    xray_table: TableName = "it1992",
    anomalous: Mapping[str, complex] | None = None,
    f0_override: Mapping[str, npt.ArrayLike] | None = None,
    override: Mapping[str, npt.ArrayLike] | None = None,
) -> tuple[ComplexArray, ComplexArray]:
    """変調構造の構造因子を、散乱因子の実部と虚部の寄与 (A, B) に分けて返す(F = A + iB)。"""
    h, m, q_vec, ex, mod_atoms, x = _prepare(structure, hkl, satellite, expanded)
    inv_d2 = structure.lattice.inverse_d_squared(q_vec)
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
    f_atom = f_species[:, ex.species_index]
    atoms = np.arange(len(ex), dtype=np.int64)
    integral = _modulation_integrals(q_vec, m, mod_atoms, x, atoms)
    phase = np.exp(2j * math.pi * (h @ ex.positions.T))
    w = ex.occupancy[None, :] * _temperature(ex, q_vec, inv_d2) * phase * integral
    a = np.sum(f_atom.real * w, axis=1)
    b = np.sum(f_atom.imag * w, axis=1)
    return np.asarray(a, dtype=np.complex128), np.asarray(b, dtype=np.complex128)


def modulated_magnetic_structure_factors(
    structure: Structure,
    hkl: npt.ArrayLike,
    satellite: npt.ArrayLike,
    *,
    expanded: ExpandedAtoms | None = None,
    form_override: Mapping[str, npt.ArrayLike] | None = None,
) -> ComplexArray:
    """変調構造の磁気構造因子ベクトル F_M (N, 3) [fm](直交座標の成分)。"""
    h, m, q_vec, ex, mod_atoms, x = _prepare(structure, hkl, satellite, expanded)
    n = len(h)
    out = np.zeros((n, 3), dtype=np.complex128)
    magnetic = ex.magnetic_form_index >= 0 if len(ex.magnetic_form_index) else np.zeros(0, bool)
    if n == 0 or not magnetic.any():
        return out
    idx = np.nonzero(magnetic)[0]
    inv_d2 = structure.lattice.inverse_d_squared(q_vec)
    s = 0.5 * np.sqrt(inv_d2)
    # モーメント M(x) = M0 + 変調分 (Na, Nt, 3)
    # {1′|0 0 0 ½} のある群では平均のモーメントは 0(変調の奇数次の高調波だけ)
    mod = structure.modulation
    paired = mod is not None and mod.time_reversal_shift
    base = np.zeros_like(ex.moments) if paired else ex.moments
    moments = base[idx][:, None, :] + mod_atoms.moments_at(x)[idx]
    integral = _modulation_integrals(q_vec, m, mod_atoms, x, idx, moments)  # (n, Na, 3)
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
    t = _temperature(ex, q_vec, inv_d2)[:, idx]
    phase = np.exp(2j * math.pi * (h @ ex.positions[idx].T))
    w = ex.occupancy[idx][None, :] * form * t * phase  # (n, Na)
    out = np.einsum("na,nac->nc", w, integral)
    return np.asarray(MAGNETIC_SCATTERING_LENGTH * out, dtype=np.complex128)


def modulated_magnetic_f2(
    structure: Structure,
    hkl: npt.ArrayLike,
    satellite: npt.ArrayLike,
    *,
    expanded: ExpandedAtoms | None = None,
    form_override: Mapping[str, npt.ArrayLike] | None = None,
) -> FloatArray:
    """変調構造の |F_M⊥|² (N,) [fm²](散乱ベクトル H + m q に垂直な成分の強度)。"""
    mod = structure.modulation
    if mod is None:
        raise ValueError(tr("この構造には変調がありません"))
    h = np.atleast_2d(np.asarray(hkl, dtype=np.float64))
    m = np.asarray(satellite, dtype=np.int64).reshape(-1)
    f = modulated_magnetic_structure_factors(
        structure, h, m, expanded=expanded, form_override=form_override
    )
    if len(h) == 0:
        return np.zeros(0)
    q_vec = h + m[:, None] * mod.q[None, :]
    cart = q_vec @ np.linalg.inv(structure.lattice.orthogonalization_matrix)
    norm = np.linalg.norm(cart, axis=1)
    e = cart / np.where(norm > 0.0, norm, 1.0)[:, None]
    parallel = np.einsum("ni,ni->n", e, f)
    total = np.sum(np.abs(f) ** 2, axis=1)
    return np.asarray(np.maximum(total - np.abs(parallel) ** 2, 0.0), dtype=np.float64)


def modulated_powder_f2(
    structure: Structure,
    hkl: npt.ArrayLike,
    satellite: npt.ArrayLike,
    radiation: Radiation,
    *,
    expanded: ExpandedAtoms | None = None,
    xray_table: TableName = "it1992",
    anomalous: Mapping[str, complex] | None = None,
    f0_override: Mapping[str, npt.ArrayLike] | None = None,
    override: Mapping[str, npt.ArrayLike] | None = None,
    magnetic_form_override: Mapping[str, npt.ArrayLike] | None = None,
) -> FloatArray:
    """変調構造の粉末の反射強度に使う |F|²((H, m) と (−H, −m) の平均)。

    中性子で磁気モーメントがあれば |F_M⊥|² を足す(`powder_structure_factor_squared` と同じ)。
    """
    ex = expanded if expanded is not None else structure.expand()
    a, b = modulated_structure_factor_parts(
        structure,
        hkl,
        satellite,
        radiation,
        expanded=ex,
        xray_table=xray_table,
        anomalous=anomalous,
        f0_override=f0_override,
        override=override,
    )
    f2 = np.asarray(np.abs(a) ** 2 + np.abs(b) ** 2, dtype=np.float64)
    if radiation.is_neutron and structure.is_magnetic:
        f2 = f2 + modulated_magnetic_f2(
            structure, hkl, satellite, expanded=ex, form_override=magnetic_form_override
        )
    return f2


def generate_modulated_reflections(
    structure: Structure,
    d_min: float,
    d_max: float = math.inf,
    *,
    magnetic: bool = False,
    max_candidates: int = MAX_HKL_CANDIDATES,
) -> ReflectionList:
    """変調構造の独立な反射 (H, m)(主反射 m = 0 と衛星 |m| ≤ max_order)を d の降順で作る。

    粉末で重なる反射((H R + m n, ε m) と (−H, −m)。n = q R − ε q)は 1 本にまとめて多重度を
    付ける。消える反射(H·v + m τ が整数でない)は落とす。magnetic が真なら、時間反転を伴わない
    純粋な並進による消滅だけで落とす(磁気反射を残す)。時間反転と x4 の半周期の並進の組
    {1′|0 0 0 ½} がある群では、核の散乱は偶数次、磁気の散乱は奇数次にしか出ないので、偶数次は
    核の消滅則、奇数次は磁気の消滅則で落とす(磁気を計算しないなら奇数次は全部落とす)。
    """
    mod = structure.modulation
    if mod is None:
        raise ValueError(tr("この構造には変調がありません"))
    if d_min <= 0:
        raise ValueError(tr("d_min は正でなければなりません: {d_min}", d_min=d_min))
    lat, sg = structure.lattice, structure.spacegroup
    order = int(mod.max_order)
    q = mod.q
    # |H_i| ≤ a_i / d_min + |m q_i|
    limits = [
        math.floor(length / d_min * (1.0 + 1e-12) + order * abs(qi)) + 1
        for length, qi in zip((lat.a, lat.b, lat.c), q, strict=True)
    ]
    n_cand = math.prod(2 * v + 1 for v in limits) * (2 * order + 1)
    if n_cand > max_candidates:
        raise PatternSizeError(
            tr(
                "hkl の候補が {n:.2e} 個になり上限 {limit:.1e} 個を超えました"
                "(a, b, c = {a:.2f}, {b:.2f}, {c:.2f} Å、"
                "d_min = {d_min:.3f} Å)。格子定数が発散しているか、データ範囲に対して"
                "格子が大きすぎます。格子定数を確かめるか、2θ(d_min)の範囲を狭めてください",
                n=n_cand,
                limit=max_candidates,
                a=lat.a,
                b=lat.b,
                c=lat.c,
                d_min=d_min,
            )
        )
    axes = [np.arange(-v, v + 1, dtype=np.int64) for v in limits]
    sat = np.arange(-order, order + 1, dtype=np.int64)
    grid = np.stack(np.meshgrid(*axes, sat, indexing="ij"), axis=-1).reshape(-1, 4)
    q_vec = grid[:, :3] + grid[:, 3:4] * q[None, :]
    inv_d2 = lat.inverse_d_squared(q_vec)
    keep = (inv_d2 <= 1.0 / d_min**2 * (1.0 + 1e-12)) & (inv_d2 > 1e-12)
    if math.isfinite(d_max):
        keep &= inv_d2 >= 1.0 / d_max**2 * (1.0 - 1e-12)
    cand = grid[keep]
    empty = ReflectionList(
        np.zeros((0, 3), dtype=np.int64),
        np.zeros(0),
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
    )
    if len(cand) == 0:
        return empty
    eps = mod.epsilons(sg)
    mixing = mod.mixing(sg)
    tau = mod.taus(sg)
    rots = sg.rotations
    trans = sg.translations
    span = 2 * (max(limits) + order * int(np.abs(mixing).max(initial=0)) + 1) + 1

    def key(h4: IntArray) -> IntArray:
        shifted = h4 + np.array([span // 2] * 3 + [order], dtype=np.int64)
        base = np.array([span**2 * (2 * order + 1), span * (2 * order + 1), 2 * order + 1, 1])
        return np.asarray(shifted @ base, dtype=np.int64)

    paired = mod.time_reversal_shift
    odd = cand[:, 3] % 2 != 0
    own = key(cand)
    best = own.copy()
    orbit = [own]
    absent = np.zeros(len(cand), dtype=bool)
    identity = np.eye(3, dtype=np.int64)
    for k in range(len(rots)):
        image = np.concatenate(
            [cand[:, :3] @ rots[k] + cand[:, 3:4] * mixing[k], eps[k] * cand[:, 3:4]], axis=1
        )
        image_key = key(image)
        orbit.append(image_key)
        orbit.append(key(-image))
        np.maximum(best, image_key, out=best)
        np.maximum(best, key(-image), out=best)
        same = image_key == own
        frac = cand[:, :3] @ trans[k] + cand[:, 3] * tau[k]
        off = np.abs(frac - np.round(frac)) > 1e-6
        if magnetic:
            pure = np.array_equal(rots[k], identity) and sg.operations[k].time_reversal == 1
            if pure:
                absent |= same & off
            elif paired:
                absent |= same & off & ~odd
        else:
            absent |= same & off
    if paired and not magnetic:
        absent |= odd
    np.maximum(best, key(-cand), out=best)
    orbit.append(key(-cand))
    is_rep = (own == best) & ~absent
    # 多重度 = 軌道の中の相異なる (H, m) の数
    images = np.stack(orbit, axis=1)[is_rep]
    images.sort(axis=1)
    mult = 1 + np.count_nonzero(np.diff(images, axis=1) != 0, axis=1)
    reps = cand[is_rep]
    d = 1.0 / np.sqrt(lat.inverse_d_squared(reps[:, :3] + reps[:, 3:4] * q[None, :]))
    if len(reps) == 0:
        return empty
    order_idx = np.lexsort((-reps[:, 3], -reps[:, 2], -reps[:, 1], -reps[:, 0], -d))
    return ReflectionList(
        reps[order_idx, :3].copy(),
        d[order_idx],
        mult[order_idx].astype(np.int64),
        reps[order_idx, 3].copy(),
    )


def phase_reflections(
    structure: Structure, d_min: float, d_max: float = math.inf, *, magnetic: bool = False
) -> ReflectionList:
    """相の独立な反射。変調構造なら衛星反射つき、そうでなければふつうの反射の一覧。"""
    if structure.modulation is not None:
        return generate_modulated_reflections(structure, d_min, d_max, magnetic=magnetic)
    return generate_reflections(
        structure.lattice, structure.spacegroup, d_min, d_max, magnetic=magnetic
    )


def phase_powder_f2(
    structure: Structure,
    hkl: npt.ArrayLike,
    satellite: npt.ArrayLike | None,
    radiation: Radiation,
    *,
    xray_table: TableName = "it1992",
    anomalous: Mapping[str, complex] | None = None,
    override: Mapping[str, npt.ArrayLike] | None = None,
) -> FloatArray:
    """相の粉末の |F|²。変調構造なら (H, m) ごと、そうでなければふつうの構造因子。"""
    if structure.modulation is not None:
        sat = np.zeros(len(np.atleast_2d(hkl)), dtype=np.int64) if satellite is None else satellite
        return modulated_powder_f2(
            structure,
            hkl,
            sat,
            radiation,
            xray_table=xray_table,
            anomalous=anomalous,
            override=override,
        )
    return powder_structure_factor_squared(
        structure, hkl, radiation, xray_table=xray_table, anomalous=anomalous, override=override
    )


def satellite_suffix(order: int) -> str:
    """衛星反射の次数を、主反射の指数のあとに付ける文字にする。

    +1 → ' + q'、−2 → ' − 2q'、0 → ''。
    """
    if order == 0:
        return ""
    return (" + " if order > 0 else " − ") + (str(abs(order)) if abs(order) != 1 else "") + "q"
