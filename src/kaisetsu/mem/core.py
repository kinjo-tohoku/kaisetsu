"""最大エントロピー法(MEM)による電子密度・核密度の再構成。

単位胞を n1 × n2 × n3 の格子点に分け、各点の「質量」m_i(電子数、中性子では fm)を未知数とする。
構造因子は F_c(h) = Σ_i m_i exp(2πi h·x_i)(FFT で計算)。

情報エントロピー   S = Σ_i [m_i - τ_i - m_i ln(m_i / τ_i)]   (τ_i: 事前分布。既定は一様。
                   Skilling の形。総量が固定なら -Σ m ln(m/τ) と定数差)
F 拘束            C_F = (1/N_F) Σ_h |F_obs(h) - F_c(h)|² / σ²(h)
G 拘束(任意)    重なって分離できない反射の群 g について、群の強度和だけを拘束する
                   C_G = (1/N_G) Σ_g (G_obs,g - Σ_{h∈g} m_h |F_c(h)|²)² / σ_g²   (m_h: 多重度)
                   全体の C = (N_F C_F + N_G C_G) / (N_F + N_G)。Dysnomia の G 拘束と同じ考え方
F000 の規格化は (000) 反射を小さな σ で観測値に含めて扱う。

解法:
    - "lbfgs"(既定): Q = -S + (λ/2) N_F C を L-BFGS で最小化し、C = 1 になるよう λ を外側で
      割線法・二分法で探索する(Dysnomia と同じく制限記憶 BFGS)。変数は v = 2 sqrt(m)
      (m = v²/4 ≥ 0 が自動で満たされ、エントロピーの 2 階微分 (1/2) ln(m/τ) + 1 が
      m の 1/m より条件数が良い)。
    - "zspa": Sakata-Sato の 0 次単一ピクセル近似の反復
      m_i' = τ_i exp[(λ F000 / N_F) Σ_h (F_obs - F_c) / σ² exp(-2πi h·x_i)]
      (事前分布は前の反復の密度)。
      教科書どおりの方法で、lbfgs の検算用。

対称性: 独立反射を全対称操作で展開して格子に置く。操作 x' = R x + t に対し
F(hR) = F(h) exp(-2πi h·t)、Friedel 対 F(-h) = F(h)*。
事前分布が一様で観測が対称なら密度も対称になる。

変数の取り方(run_mem の variables):
    - 'asymmetric': 対称操作で移り合う格子点(軌道)を 1 つの変数にまとめ、観測した独立反射の
      F だけを、反射 × 軌道の表との積で出す(_OrbitModel)。格子点数(symmetric_grid)と事前分布が
      対称操作に合うことが要る。表が大きくて遅くなるときは、'auto' なら 'cell' にする。
    - 'cell': 単位胞の全部の格子点を変数にし、FFT で全部のフーリエ係数を出して、反射の分だけ
      使う(_Model)。格子点数や事前分布が対称性に合わなくても解ける。
    解は同じ(対称な密度に限っても、最大エントロピーの解は変わらない)。既定の 'auto' は、
    使えるときに 'asymmetric' を選ぶ。中性子のルチルの例題(128×128×64、反射 46 本、P4₂/mnm)で
    変数が 1/15、目的関数 1 回が約 1/70 になる。

負の散乱長(中性子)には 2 チャンネル MEM を使う(密度を正と負に分けて別々に規格化する
考え方は Sakata, Uno, Takata & Howard 1993)。m = m⁺ - m⁻(m± ≥ 0)と置き、
    S = -Σ m⁺ ln(m⁺/τ⁺) - Σ m⁻ ln(m⁻/τ⁻)
を、Σ m⁺ = T⁺(正の散乱長の和)、Σ m⁻ = T⁻(負の散乱長の和の大きさ)、C = 1 の下で最大にする。
観測が決めるのは差 m⁺ - m⁻ だけで、それぞれのチャンネルにどれだけ入れるかは決めない。
そこを組成から分かる総量で決める。停留条件から m⁺ m⁻ / (τ⁺ τ⁻) は場所によらない定数になり、
その定数は 2 つの総量で決まる(ルチルの例題で 7 × 10⁻¹⁰。原子の無い所では両方がほぼ 0)。
変数は v± = 2 sqrt(a±)、m± = T± a± / Σ a±(総量は厳密に守られ、解の所で
エントロピーの 2 階微分が単位行列になる)。
Dysnomia の L-BFGS の結果はこの形を満たしていて(m⁺ m⁻ が一定)、同じ格子で解いた密度が合う
(docs/validation/phase6_mem.md 5.2 節)。Dysnomia の ZSPA の結果は、総量で割った密度の
エントロピーの和を使った形((m⁺)^(1/T⁺) (m⁻)^(1/T⁻) が一定)で、ピークの高さが 1 割ほど違う。

2026-12 までは総量を拘束せず、m⁺ + m⁻ をエントロピーだけで決めていた(m⁺ m⁻ = τ⁺ τ⁻。
Gull & Skilling の正負エントロピー)。τ± = T±/N と置いても総量は T± にならず
(ルチルの例題で 38.9 と 22.6。組成の値は 23.2 と 6.9)、両方のチャンネルに同じ背景が乗って、
核密度のピークが Dysnomia の約 1/3.5 の高さになっていた。

出典: M. Sakata & M. Sato, Acta Cryst. A46, 263 (1990); D. M. Collins, Nature 298, 49 (1982);
      S. Kumazawa, Y. Kubota, M. Takata, M. Sakata & Y. Ishibashi, J. Appl. Cryst. 26, 453 (1993);
      M. Sakata, T. Uno, M. Takata & C. J. Howard, J. Appl. Cryst. 26, 159 (1993)(2 チャンネル);
      K. Momma, T. Ikeda, A. A. Belik & F. Izumi, Powder Diffr. 28, 184 (2013)(Dysnomia)。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.optimize import minimize

from kaisetsu.crystal.lattice import Lattice
from kaisetsu.crystal.spacegroup import SpaceGroup
from kaisetsu.i18n import tr

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
ComplexArray = npt.NDArray[np.complex128]


@dataclass
class MEMInput:
    """MEM の入力。

    Attributes:
        lattice, spacegroup: 単位胞と空間群
        hkl: 独立反射 (n, 3)
        f_obs: 観測構造因子(位相付き、複素数)(n,)
        sigma: |F_obs| の標準偏差 (n,)。inf なら拘束に使わず N_F にも数えない
            (測定範囲外の反射など。値は f_obs に残す)
        f000: F(000) = 単位胞の全電子数(中性子では散乱長の和 [fm])
        grid: 格子点数 (n1, n2, n3)。各軸で 2 max|h| + 1 以上(全等価反射で見る)
        sigma_f000: F000 の σ(既定は f000 × 1e-4)。大きくすると総量がずれる(1% で、総電子数
            76 のルチルが 79.5 になる)。ずっと小さくしても解けるが、λ の探索の回数が増える。
            2 チャンネルでは総量を厳密に守るので効かない
        two_channel: 2 チャンネル MEM(負の散乱長用)。None なら f000_negative > 0 のとき真。
            真でも f000_negative が 0 なら 1 チャンネルで解く(負のチャンネルに入れるものが無い)
        f000_negative: 2 チャンネルのとき、負の散乱長の和の大きさ T⁻ = |Σ b_neg|(正の和は
            T⁺ = f000 + f000_negative)。正と負のチャンネルの総量をこの 2 つの値に固定して解く。
            組成(占有率を含む)から決まる値を入れる。鋭い核密度を格子点の上の正の量で表すので、
            格子が粗いと C が目標に届かない(原子の U が (格子点の間隔 / 2)² より小さいとき)
        overlap_groups: G 拘束の群のリスト。各要素は (hkl の添字の配列, G_obs, σ_G, 多重度の配列)。
            群に入った反射は F 拘束から外れる(位相は f_obs のものを初期の参考にしない)
    """

    lattice: Lattice
    spacegroup: SpaceGroup
    hkl: IntArray
    f_obs: ComplexArray
    sigma: FloatArray
    f000: float
    grid: tuple[int, int, int] = (64, 64, 64)
    sigma_f000: float | None = None
    two_channel: bool | None = None
    f000_negative: float = 0.0
    overlap_groups: list[tuple[IntArray, float, float, IntArray]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.hkl = np.atleast_2d(np.asarray(self.hkl, dtype=np.int64))
        self.f_obs = np.asarray(self.f_obs, dtype=np.complex128).ravel()
        self.sigma = np.asarray(self.sigma, dtype=np.float64).ravel()
        if not (len(self.hkl) == len(self.f_obs) == len(self.sigma)):
            raise ValueError(tr("hkl, f_obs, sigma の長さが一致しません"))
        if np.any(self.sigma <= 0) or np.any(np.isnan(self.sigma)):
            raise ValueError(tr("σ は正でなければなりません"))
        if self.two_channel is None:
            self.two_channel = self.f000_negative > 0
        # 格子は全等価反射(h R)を折り返さずに置ける大きさが必要。独立反射の |h| だけでは、
        # 三方晶・六方晶などで等価反射の成分(−h−k など)が大きくなる分を見落とす
        if len(self.hkl):
            heq = np.einsum("nj,mjk->nmk", self.hkl, self.spacegroup.rotations)
            hmax = np.abs(heq).reshape(-1, 3).max(axis=0)
        else:
            hmax = np.zeros(3, dtype=int)
        for k in range(3):
            if self.grid[k] < 2 * int(hmax[k]) + 1:
                raise ValueError(
                    tr(
                        "格子点数 {grid} が粗すぎます(軸 {axis}: 2×{hmax}+1 以上が必要)",
                        grid=self.grid,
                        axis=k,
                        hmax=int(hmax[k]),
                    )
                )


@dataclass
class MEMResult:
    """MEM の結果。density は e/Å³(中性子では fm/Å³)。"""

    density: FloatArray
    lattice: Lattice
    spacegroup: SpaceGroup
    chi2: float
    entropy: float
    lam: float
    n_iter: int
    hkl: IntArray
    f_obs: ComplexArray
    f_calc: ComplexArray
    history: list[tuple[float, float]] = field(default_factory=list)
    elapsed: float = 0.0
    message: str = ""
    density_negative: FloatArray | None = None
    #: history の各 (λ, C) について、使える C とみなしたか。目標から遠い λ では L-BFGS が収束したか
    #: (偽なら反復予算で打ち切った途中の値)、目標の近くでは C が落ち着くか上限の反復まで解いた値
    #: なので、いつも真。zspa では空
    history_converged: list[bool] = field(default_factory=list)
    #: 入力の σ(|F_obs|)。inf は観測していない反射(測定範囲の外)。None なら全部を観測として扱う
    sigma: FloatArray | None = None
    #: 解くときに変数にした点。'asymmetric'(非対称単位の点。反射を直接足す)か 'cell'
    #: (単位胞の全部の格子点。FFT)。run_mem の variables
    variables: str = "cell"

    @property
    def grid(self) -> tuple[int, int, int]:
        n = self.density.shape
        return (int(n[0]), int(n[1]), int(n[2]))

    def r_factor(self) -> float:
        """R_F = Σ||F_obs| - |F_calc|| / Σ|F_obs|(F000 と、観測していない σ = ∞ の反射を除く)。

        σ = ∞ の反射は拘束に入らず、F_obs にはモデルの計算値が入っているだけなので、数えると
        MEM が合わせていない反射のずれが R_F に混じった(レビュー 2026-12-16 MI-4)。
        """
        fo = np.abs(self.f_obs)
        fc = np.abs(self.f_calc)
        if self.sigma is not None:
            observed = np.isfinite(self.sigma)
            fo, fc = fo[observed], fc[observed]
        s = float(np.sum(fo))
        return float(np.sum(np.abs(fo - fc)) / s) if s > 0 else float("nan")

    def fractional_coordinates(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        n1, n2, n3 = self.grid
        return (np.arange(n1) / n1, np.arange(n2) / n2, np.arange(n3) / n3)

    def maxima(
        self, n: int = 10, min_separation: float = 0.5, *, negative: bool = False
    ) -> list[tuple[FloatArray, float]]:
        """密度の極大(分率座標, 値)を大きい順に返す。min_separation [Å] より近いものはまとめる。

        極大は、隣の 26 点(単位胞の端は反対側につながる)のどれよりも低くなく、少なくとも 1 点より
        高い格子点。値の大きさと距離だけで選ぶと、広い山の斜面の点が、低い原子より先に並ぶ。頂上が
        格子点の間にあって同じ高さの点が隣り合うときは、min_separation で 1 つにまとまる。

        negative=True なら負の極小(2 チャンネル MEM の負の散乱長の原子: Ti、Mn、Li、H など)を
        深い順に返す(値は負。レビュー 2026-12-12 PM-8)。
        """
        rho = -self.density if negative else self.density
        n1, n2, n3 = self.grid
        peak = rho >= maximum_filter(rho, size=3, mode="wrap")
        peak &= rho > np.maximum(minimum_filter(rho, size=3, mode="wrap"), 0.0)
        candidates = np.flatnonzero(peak)
        order = candidates[np.argsort(-rho.ravel()[candidates], kind="stable")]
        out: list[tuple[FloatArray, float]] = []
        sign = -1.0 if negative else 1.0
        for flat in order:
            if len(out) >= n:
                break
            i, j, k = np.unravel_index(int(flat), rho.shape)
            x = np.array([i / n1, j / n2, k / n3])
            close = False
            for xo, _ in out:
                d = x - xo
                d -= np.round(d)
                if float(self.lattice.distance(np.zeros(3), d)) < min_separation:
                    close = True
                    break
            if not close:
                out.append((x, sign * float(rho[i, j, k])))
        return out

    def integrate_sphere(self, center: npt.ArrayLike, radius: float) -> float:
        """中心 center(分率)・半径 radius [Å] の球内の積分値(電子数など)。"""
        n1, n2, n3 = self.grid
        c = np.asarray(center, dtype=np.float64).reshape(3)
        i, j, k = np.meshgrid(np.arange(n1), np.arange(n2), np.arange(n3), indexing="ij")
        frac = np.stack([i / n1, j / n2, k / n3], axis=-1).reshape(-1, 3) - c
        frac -= np.round(frac)
        cart = self.lattice.cartesian(frac)
        inside = np.einsum("ij,ij->i", cart, cart) <= radius * radius
        voxel = self.lattice.volume / (n1 * n2 * n3)
        return float(np.sum(self.density.ravel()[inside]) * voxel)


# ----------------------------------------------------------------------
# 反射の展開
# ----------------------------------------------------------------------
def expand_reflections(
    spacegroup: SpaceGroup,
    hkl: IntArray,
    values: ComplexArray,
    grid: tuple[int, int, int],
    tol: float = 1e-3,
) -> tuple[IntArray, ComplexArray, IntArray]:
    """独立反射を全等価反射(Friedel 対込み)に展開し、FFT 格子上の平坦な添字に写す。

    Returns:
        flat_index: 各等価反射の格子添字 (M,)
        values_eq: 対応する F (M,)
        owner: どの独立反射から来たか (M,)
    """
    rots = spacegroup.rotations
    trans = spacegroup.translations
    n1, n2, n3 = grid
    idx_list: list[int] = []
    val_list: list[complex] = []
    owner_list: list[int] = []
    for r, (h, f) in enumerate(zip(hkl, values, strict=True)):
        heq = np.einsum("j,mjk->mk", h, rots)  # h R
        ph = np.exp(-2j * math.pi * (trans @ h))  # exp(-2πi h·t)
        feq = f * ph
        allh = np.concatenate([heq, -heq])
        allf = np.concatenate([feq, np.conj(feq)])
        seen: dict[tuple[int, int, int], complex] = {}
        for hh, ff in zip(allh, allf, strict=True):
            key = (int(hh[0]), int(hh[1]), int(hh[2]))
            prev = seen.get(key)
            if prev is None:
                seen[key] = complex(ff)
            elif abs(prev - ff) > tol * max(abs(ff), 1.0):
                raise ValueError(
                    tr(
                        "反射 {hkl} の位相が対称性と矛盾しています"
                        "({key}: {previous:.3g} と {value:.3g})",
                        hkl=tuple(int(v) for v in h),
                        key=key,
                        previous=prev,
                        value=ff,
                    )
                )
        for (a, b, c), ff in seen.items():
            idx_list.append(((a % n1) * n2 + (b % n2)) * n3 + (c % n3))
            val_list.append(ff)
            owner_list.append(r)
    return (
        np.asarray(idx_list, dtype=np.int64),
        np.asarray(val_list, dtype=np.complex128),
        np.asarray(owner_list, dtype=np.int64),
    )


# ----------------------------------------------------------------------
# 本体
# ----------------------------------------------------------------------
class _Model:
    """格子・観測の前処理と、目的関数・勾配の計算。"""

    def __init__(self, inp: MEMInput) -> None:
        self.inp = inp
        self.grid = inp.grid
        self.n = int(np.prod(inp.grid))
        hkl = np.vstack([np.zeros((1, 3), dtype=np.int64), inp.hkl])
        f = np.concatenate([[complex(inp.f000)], inp.f_obs])
        s000 = inp.sigma_f000 if inp.sigma_f000 is not None else max(abs(inp.f000) * 1e-4, 1e-6)
        sig = np.concatenate([[s000], inp.sigma])
        idx, vals, owner = expand_reflections(inp.spacegroup, hkl, f, inp.grid)
        if len(np.unique(idx)) != len(idx):
            raise ValueError(
                tr(
                    "格子点数 {grid} が粗すぎます(等価反射が同じ格子点に折り返されます)",
                    grid=inp.grid,
                )
            )
        counts = np.bincount(owner, minlength=len(hkl)).astype(np.float64)
        self.idx = idx
        self.f_obs_eq = vals
        self.owner = owner
        self.n_refl = len(hkl)  # 反射数(F000 込み)
        # 独立反射ごとの重み 1/σ² を等価反射の数で割って配る(σ = inf は重み 0)
        with np.errstate(divide="ignore"):
            self.w_eq = (1.0 / sig[owner] ** 2) / counts[owner]
        constrained = np.isfinite(sig)
        self.hkl_all = hkl
        self.owner_first = np.array(
            [int(np.nonzero(owner == r)[0][0]) for r in range(len(hkl))], dtype=np.int64
        )
        self.counts = counts
        # G 拘束: 群に入った反射は F 拘束の重みを 0 にする(添字は F000 の分 1 ずれる)
        self.groups: list[tuple[IntArray, float, float, FloatArray]] = []
        for idx_r, g_obs, sig_g, mult in inp.overlap_groups:
            r_idx = np.asarray(idx_r, dtype=np.int64) + 1
            self.w_eq[np.isin(owner, r_idx)] = 0.0
            constrained[r_idx] = False
            self.groups.append(
                (r_idx, float(g_obs), float(sig_g), np.asarray(mult, dtype=np.float64))
            )
        self.n_groups = len(self.groups)
        # N_F = F 拘束に実際に入る反射の数(σ = inf と G 拘束の群に入った反射は除く)
        self.n_f = int(np.count_nonzero(constrained))

    def group_terms(self, fc_eq: ComplexArray) -> tuple[float, list[float]]:
        """Σ_g w_g r_g² と各群の残差 r_g = G_obs - Σ m_h |F_c|²。

        |F_c|² は等価反射の平均(密度が対称なら全部同じ値)。勾配と厳密に整合させるため。
        """
        total = 0.0
        resid: list[float] = []
        f2_all = fc_eq.real**2 + fc_eq.imag**2
        for r_idx, g_obs, sig_g, mult in self.groups:
            f2 = np.array([float(np.mean(f2_all[self.owner == r])) for r in r_idx])
            r_g = g_obs - float(np.sum(mult * f2))
            resid.append(r_g)
            total += (r_g / sig_g) ** 2
        return total, resid

    def group_gradient(self, fc_eq: ComplexArray, resid: list[float]) -> FloatArray:
        """∂/∂m_i Σ_g w_g r_g² = -4 N Re[ifftn(A2)]_i、A2[h] = (w_g r_g m_h / count_h) F_c(h)*。"""
        if not self.groups:
            return np.zeros(self.n)
        coef = np.zeros(len(self.idx), dtype=np.complex128)
        for (r_idx, _g_obs, sig_g, mult), r_g in zip(self.groups, resid, strict=True):
            w_g = 1.0 / (sig_g * sig_g)
            for r, m_h in zip(r_idx, mult, strict=True):
                sel = self.owner == r
                coef[sel] += (w_g * r_g * m_h / self.counts[r]) * np.conj(fc_eq[sel])
        a = np.bincount(self.idx, weights=coef.real, minlength=self.n) + 1j * np.bincount(
            self.idx, weights=coef.imag, minlength=self.n
        )
        g = np.fft.ifftn(a.reshape(self.grid)).real.ravel()
        return np.asarray(-4.0 * self.n * g)

    def chi2_total(self, fc_eq: ComplexArray) -> float:
        """C = (N_F C_F + N_G C_G) / (N_F + N_G)。"""
        d = self.f_obs_eq - fc_eq
        c_f = float(np.sum(self.w_eq * (d.real**2 + d.imag**2)))
        c_g, _ = self.group_terms(fc_eq)
        return (c_f + c_g) / max(self.n_f + self.n_groups, 1)

    def f_calc_eq(self, m: FloatArray) -> ComplexArray:
        f = self.n * np.fft.ifftn(m.reshape(self.grid))
        return np.asarray(f.ravel()[self.idx])

    def chi2(self, fc: ComplexArray) -> float:
        return self.chi2_total(fc)

    def data_gradient(self, fc: ComplexArray) -> FloatArray:
        """∂/∂m_i Σ_h w_h |F_o - F_c|² = -2 N Re[ifftn(A)]_i, A[h] = w_h (F_o - F_c)*。"""
        coef = self.w_eq * np.conj(self.f_obs_eq - fc)
        a = np.bincount(self.idx, weights=coef.real, minlength=self.n) + 1j * np.bincount(
            self.idx, weights=coef.imag, minlength=self.n
        )
        g = np.fft.ifftn(a.reshape(self.grid)).real.ravel()
        return np.asarray(-2.0 * self.n * g)

    def f_calc_independent(self, m: FloatArray) -> ComplexArray:
        fc = self.f_calc_eq(m)
        return np.asarray(fc[self.owner_first])

    # --- run_mem が _OrbitModel と同じ呼び方で使う部分 ---
    #: 変数にしている点('cell' = 単位胞の全部の格子点)
    variables = "cell"

    @property
    def n_grid(self) -> int:
        """単位胞の格子点の数。"""
        return self.n

    def data_terms(self, m: FloatArray) -> tuple[float, FloatArray]:
        """Σ w |F_o - F_c|²(+ G 拘束)と、その m についての勾配。

        F 拘束と G 拘束の勾配は係数を足してから 1 回の FFT で出す
        (-2 N Re[ifftn(A)] - 4 N Re[ifftn(A2)] = -2 N Re[ifftn(A + 2 A2)])。
        """
        fc = self.f_calc_eq(m)
        d = self.f_obs_eq - fc
        data = float(np.sum(self.w_eq * (d.real**2 + d.imag**2)))
        coef = self.w_eq * np.conj(d)
        if self.groups:
            g_val, resid = self.group_terms(fc)
            data += g_val
            for (r_idx, _g_obs, sig_g, mult), r_g in zip(self.groups, resid, strict=True):
                w_g = 1.0 / (sig_g * sig_g)
                for r, m_h in zip(r_idx, mult, strict=True):
                    sel = self.owner == r
                    coef[sel] += (2.0 * w_g * r_g * m_h / self.counts[r]) * np.conj(fc[sel])
        a = np.bincount(self.idx, weights=coef.real, minlength=self.n) + 1j * np.bincount(
            self.idx, weights=coef.imag, minlength=self.n
        )
        g = np.fft.ifftn(a.reshape(self.grid)).real.ravel()
        return data, np.asarray(-2.0 * self.n * g)

    def expand(self, m: FloatArray) -> FloatArray:
        """変数の質量を、単位胞の格子点ごとの質量にする(ここではそのまま)。"""
        return m

    def prior_masses(self, total: float, prior: FloatArray | None) -> FloatArray:
        """事前分布を、総量 total に規格化した質量にする(prior が None なら一様)。"""
        if prior is None:
            return np.full(self.n, total / self.n)
        p = np.maximum(np.asarray(prior, dtype=np.float64).ravel(), 1e-12)
        return np.asarray(p * (total / float(np.sum(p))))

    def observed_power(self) -> float:
        """Σ |F_obs|² / σ²(λ の初期値の見積もり用)。

        (000) は入れない。F000 の σ を小さく指定すると (000) の項が和を支配して λ が小さすぎる
        所から始まり、C が動かないうちに「λ を大きくしても C が下がらない」の判定にかかって
        止まっていた(σ = 10⁻⁶ F000 で C = 7997 のまま 0.3 秒で返る)。
        G 拘束の群に入った反射は F 拘束の重みが 0 なので、群の分は (G_obs/σ_G)² で数える
        (全部の反射が群に入っていると、F の和が 0 になる)。
        """
        rest = self.owner != 0
        fo2 = float(np.sum(self.w_eq[rest] * np.abs(self.f_obs_eq[rest]) ** 2))
        fo2 += sum((g_obs / sig_g) ** 2 for _r, g_obs, sig_g, _m in self.groups if sig_g > 0)
        if fo2 <= 0.0:
            fo2 = float(np.sum(self.w_eq * np.abs(self.f_obs_eq) ** 2))
        return fo2


#: 非対称単位の点と反射の表(_OrbitModel の基底)に使う記憶の上限 [バイト]。超えるときは
#: 単位胞全体の FFT で解く
_BASIS_MAX_BYTES = 2**30
#: 表の要素数(反射 × 軌道。複素数なら 2 倍)が格子点数のこの倍より多いときは、直接足すより
#: FFT の方が速いので FFT で解く。目的関数 1 回は、直接の和が 2 × 要素数 × 0.1〜0.5 ns、
#: FFT の経路が格子点 1 個あたり約 300 ns(128×128×64、中性子のルチルで測った値)
_DIRECT_COST_RATIO = 100.0
#: 表を作る手間は 反射 × 格子点 × 約 20 ns。反射がこれより多いと、作る時間が解く時間に対して
#: 無視できなくなるので FFT で解く
_DIRECT_MAX_REFLECTIONS = 2000


def grid_requirements(spacegroup: SpaceGroup) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """空間群の対称操作で格子点が格子点に移るための、格子点数の条件。

    操作 x' = R x + t を格子の添字で書くと j'_k = Σ_l (n_k R_kl / n_l) j_l + n_k t_k。
    整数になるには、(1) 回転で混ざる軸どうしの点数が等しく、(2) 各軸の点数が並進 t_k の分母の
    倍数であることが要る。

    Returns:
        (各軸の点数が倍数でなければならない数, 各軸の組の番号。同じ番号の軸は点数を等しくする)
    """
    label = [0, 1, 2]
    divisor = [1, 1, 1]
    for r, t in zip(spacegroup.rotations, spacegroup.translations, strict=True):
        for k in range(3):
            den = Fraction(float(t[k])).limit_denominator(48).denominator
            divisor[k] = math.lcm(divisor[k], den)
            for other in range(3):
                if other != k and round(float(r[k][other])) != 0:
                    lo, hi = sorted((label[k], label[other]))
                    label = [lo if v == hi else v for v in label]
    for k in range(3):
        divisor[k] = math.lcm(*(divisor[j] for j in range(3) if label[j] == label[k]))
    return (divisor[0], divisor[1], divisor[2]), (label[0], label[1], label[2])


def _grid_matches_symmetry(spacegroup: SpaceGroup, grid: tuple[int, int, int]) -> bool:
    """対称操作で、格子点が格子点に移るか。"""
    g = np.asarray(grid, dtype=np.float64)
    for r, t in zip(spacegroup.rotations, spacegroup.translations, strict=True):
        rr = np.asarray(r, dtype=np.float64) * g[:, None] / g[None, :]
        tt = np.asarray(t, dtype=np.float64) * g
        if np.max(np.abs(rr - np.rint(rr))) > 1e-6 or np.max(np.abs(tt - np.rint(tt))) > 1e-6:
            return False
    return True


def symmetric_grid(
    spacegroup: SpaceGroup,
    grid: tuple[int, int, int],
    *,
    even: bool = True,
    maximum: int | None = None,
) -> tuple[int, int, int]:
    """grid 以上の点数で、空間群の対称操作に合う格子点数(run_mem が非対称単位で解ける数)。

    even が真なら各軸を偶数にする。maximum を超えるときは、条件に合う範囲で maximum 以下に下げる。
    条件に合う数が作れなければ grid をそのまま返す。
    """
    divisor, label = grid_requirements(spacegroup)
    out = [int(v) for v in grid]
    for k in range(3):
        step = math.lcm(divisor[k], 2) if even else divisor[k]
        want = max(out[j] for j in range(3) if label[j] == label[k])
        n = -(-want // step) * step
        if maximum is not None and n > maximum:
            n = max((maximum // step) * step, step)
        out[k] = n
    result = (out[0], out[1], out[2])
    return result if _grid_matches_symmetry(spacegroup, result) else grid


def _grid_orbits(
    spacegroup: SpaceGroup, grid: tuple[int, int, int]
) -> tuple[IntArray, IntArray] | None:
    """格子点を、空間群の操作で移り合うもの(軌道)にまとめる。

    Returns:
        (各格子点の軌道の番号 (N,), 各軌道の点の数 (A,))。格子点数が対称操作に合わない
        (操作で格子点が格子点に移らない)ときは None。
    """
    if not _grid_matches_symmetry(spacegroup, grid):
        return None
    generators = _symmetry_generators(spacegroup)
    if generators is None:
        return None
    g = np.asarray(grid, dtype=np.float64)
    n1, n2, n3 = (int(v) for v in grid)
    n = n1 * n2 * n3
    j1 = np.arange(n1, dtype=np.int64)[:, None, None]
    j2 = np.arange(n2, dtype=np.int64)[None, :, None]
    j3 = np.arange(n3, dtype=np.int64)[None, None, :]
    # 生成元ごとに、格子点の移り先の番号を作る(x' = R x + t を格子の添字で)
    images: list[IntArray] = []
    for k in generators:
        rr = np.rint(
            np.asarray(spacegroup.rotations[k], dtype=np.float64) * g[:, None] / g[None, :]
        )
        tt = np.rint(np.asarray(spacegroup.translations[k], dtype=np.float64) * g)
        ri, ti = rr.astype(np.int64), tt.astype(np.int64)
        a, b, c = (
            (ri[axis, 0] * j1 + ri[axis, 1] * j2 + ri[axis, 2] * j3 + ti[axis]) % grid[axis]
            for axis in range(3)
        )
        images.append(((a * n2 + b) * n3 + c).ravel())
    # 軌道の番号を、移り先の小さい方の番号に寄せていく。生成元だけで全部の操作を尽くせる
    # (どの生成元でも番号が変わらなくなれば、軌道の中で番号が 1 つになっている)。
    # rep = rep[rep] で、番号をたどる長さを毎回半分にする
    rep = np.arange(n, dtype=np.int64)
    for _ in range(4 * 64):
        before = rep
        rep = rep.copy()
        for image in images:
            np.minimum(rep, rep[image], out=rep)
        rep = rep[rep]
        if np.array_equal(rep, before):
            break
    else:
        return None
    is_first = rep == np.arange(n, dtype=np.int64)
    inv = (np.cumsum(is_first) - 1)[rep]
    return inv, np.bincount(inv).astype(np.int64)


def _symmetry_generators(spacegroup: SpaceGroup) -> list[int] | None:
    """空間群の操作の組を生成する、少数の操作の番号。組が群として閉じていなければ None。

    操作を順に見て、それまでの生成元で作れないものを生成元に足す。格子点の軌道を作るとき、
    全部の操作(面心立方で 192 個)を格子点全体に掛けなくて済む。
    """
    rots = [np.rint(np.asarray(r, dtype=np.float64)).astype(np.int64) for r in spacegroup.rotations]
    trans = [np.asarray(t, dtype=np.float64) for t in spacegroup.translations]

    def key(r: IntArray, t: FloatArray) -> tuple[tuple[int, ...], tuple[int, ...]]:
        # 並進は 1/48 の単位で 1 を法として比べる(空間群の並進の分母は 2、3、4、6、8 まで)
        return (
            tuple(int(v) for v in r.ravel()),
            tuple(round(float(v) * 48.0) % 48 for v in t),
        )

    keys = [key(r, t) for r, t in zip(rots, trans, strict=True)]
    known = set(keys)
    eye = np.eye(3, dtype=np.int64)
    identity = key(eye, np.zeros(3))
    if identity not in known:
        return None
    generators: list[int] = []
    have: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[IntArray, FloatArray]] = {
        identity: (eye, np.zeros(3))
    }
    for i, k in enumerate(keys):
        if k in have:
            continue
        generators.append(i)
        have = {identity: (eye, np.zeros(3))}
        frontier = [identity]
        while frontier:
            r_a, t_a = have[frontier.pop()]
            for gen in generators:
                r_c = r_a @ rots[gen]
                t_c = r_a @ trans[gen] + t_a
                k_c = key(r_c, t_c)
                if k_c not in known:
                    return None
                if k_c not in have:
                    have[k_c] = (r_c, t_c)
                    frontier.append(k_c)
        if len(have) == len(known):
            break
    return generators


def _inversion_at_origin(spacegroup: SpaceGroup) -> bool:
    """原点に対称心があるか(あれば、軌道の位相因子の和は実数になる)。"""
    for r, t in zip(spacegroup.rotations, spacegroup.translations, strict=True):
        tf = np.asarray(t, dtype=np.float64)
        if np.array_equal(np.rint(np.asarray(r)), -np.eye(3)) and np.allclose(tf, np.rint(tf)):
            return True
    return False


class _OrbitModel:
    """非対称単位の点を変数にし、要る反射の F だけを直接足す目的関数・勾配。

    密度が空間群の対称性を持つとき、対称操作で移り合う格子点(軌道 a、点の数 μ_a)の質量は等しい。
    軌道の質量の和 M_a を未知数にすると

        F(h) = Σ_a M_a C[h, a]、  C[h, a] = (1/μ_a) Σ_{i ∈ a} exp(2πi h·x_i)
        S    = Σ_a [M_a - T_a - M_a ln(M_a / T_a)]   (T_a = 軌道の事前分布の和)

    と、単位胞全体を変数にしたときと同じ形になる(M/T は格子点ごとの m/τ に等しい)。
    v = 2 sqrt(M) の空間は、全体の v の空間のうち対称な部分と距離が同じなので、L-BFGS の道筋も
    同じになる。等価反射の残差は独立反射の残差と大きさが同じなので、F 拘束は独立反射だけを
    重み 1/σ² で数えればよい。

    MEM が使うのは観測した独立反射の F だけなので、C を表(反射 × 軌道)にして行列の積で出す。
    単位胞全体の FFT(格子点数だけの係数を出して、そのうち反射の分だけを使う)より、反射が
    少なく対称性が高いほど速い。Dysnomia はこの形(非対称単位の密度と、独立反射の直接の和)で
    解いている(docs/validation/phase6_mem.md 5.5 節)。

    原点に対称心があれば C は実数。無ければ実部と虚部を別の表で持つ。
    """

    variables = "asymmetric"

    def __init__(self, full: _Model, inv: IntArray, counts: IntArray, real: bool) -> None:
        self.grid = full.grid
        self._n_grid = full.n
        self.inv = inv
        self.counts = counts.astype(np.float64)
        self.n = len(counts)
        self.n_refl = full.n_refl
        self.n_f = full.n_f
        self.groups = full.groups
        self.n_groups = full.n_groups
        self.f_obs = np.asarray(full.f_obs_eq[full.owner_first])
        # 等価反射に配った重みを独立反射に戻す(1/σ²。σ = inf と G 拘束の群の反射は 0)
        self.w = np.bincount(full.owner, weights=full.w_eq, minlength=full.n_refl)
        self.basis_re, self.basis_im = self._basis(full.hkl_all, real)

    @property
    def n_grid(self) -> int:
        """単位胞の格子点の数。"""
        return self._n_grid

    def _basis(self, hkl: IntArray, real: bool) -> tuple[FloatArray, FloatArray | None]:
        """C[h, a] の実部と虚部(real なら虚部は作らない)。

        平面波 exp(2πi h·x) は 3 軸の積に分かれるので、格子点ごとの値は三角関数なしで出せる。
        """
        n1, n2, n3 = self.grid
        axes = [np.arange(n, dtype=np.float64) / n for n in (n1, n2, n3)]
        re = np.empty((len(hkl), self.n))
        im = None if real else np.empty((len(hkl), self.n))
        for k, h in enumerate(hkl):
            e1, e2, e3 = (np.exp(2j * math.pi * float(h[i]) * axes[i]) for i in range(3))
            wave = (e1[:, None, None] * e2[None, :, None] * e3[None, None, :]).ravel()
            re[k] = np.bincount(self.inv, weights=wave.real, minlength=self.n)
            if im is not None:
                im[k] = np.bincount(self.inv, weights=wave.imag, minlength=self.n)
        re /= self.counts
        if im is not None:
            im /= self.counts
            if float(np.max(np.abs(im))) < 1e-12:
                im = None
        return re, im

    def f_calc_eq(self, m: FloatArray) -> ComplexArray:
        """独立反射の F(h) = Σ_a M_a C[h, a]((000) が先頭)。"""
        re = self.basis_re @ m
        if self.basis_im is None:
            return np.asarray(re.astype(np.complex128))
        return np.asarray(re + 1j * (self.basis_im @ m))

    def f_calc_independent(self, m: FloatArray) -> ComplexArray:
        return self.f_calc_eq(m)

    def _adjoint(self, coef: ComplexArray) -> FloatArray:
        """Re Σ_h coef_h C[h, a]。"""
        out = coef.real @ self.basis_re
        if self.basis_im is not None:
            out -= coef.imag @ self.basis_im
        return np.asarray(out)

    def group_terms(self, fc: ComplexArray) -> tuple[float, list[float]]:
        """Σ_g w_g r_g² と各群の残差 r_g = G_obs - Σ m_h |F_c|²。"""
        total = 0.0
        resid: list[float] = []
        f2_all = fc.real**2 + fc.imag**2
        for r_idx, g_obs, sig_g, mult in self.groups:
            r_g = g_obs - float(np.sum(mult * f2_all[r_idx]))
            resid.append(r_g)
            total += (r_g / sig_g) ** 2
        return total, resid

    def _group_coefficients(self, fc: ComplexArray, resid: list[float]) -> ComplexArray:
        """G 拘束の勾配の係数 c_h = w_g r_g m_h F_c(h)*(勾配は -4 Re Σ_h c_h C[h, a])。"""
        coef = np.zeros(self.n_refl, dtype=np.complex128)
        for (r_idx, _g_obs, sig_g, mult), r_g in zip(self.groups, resid, strict=True):
            coef[r_idx] += (r_g / (sig_g * sig_g)) * mult * np.conj(fc[r_idx])
        return coef

    def group_gradient(self, fc: ComplexArray, resid: list[float]) -> FloatArray:
        """∂/∂M_a Σ_g w_g r_g²。"""
        if not self.groups:
            return np.zeros(self.n)
        return -4.0 * self._adjoint(self._group_coefficients(fc, resid))

    def data_gradient(self, fc: ComplexArray) -> FloatArray:
        """∂/∂M_a Σ_h w_h |F_o - F_c|² = -2 Re Σ_h w_h (F_o - F_c)* C[h, a]。"""
        coef: ComplexArray = np.asarray(self.w * np.conj(self.f_obs - fc), dtype=np.complex128)
        return -2.0 * self._adjoint(coef)

    def chi2_total(self, fc: ComplexArray) -> float:
        """C = (N_F C_F + N_G C_G) / (N_F + N_G)。"""
        d = self.f_obs - fc
        c_f = float(np.sum(self.w * (d.real**2 + d.imag**2)))
        c_g, _ = self.group_terms(fc)
        return (c_f + c_g) / max(self.n_f + self.n_groups, 1)

    def chi2(self, fc: ComplexArray) -> float:
        return self.chi2_total(fc)

    def data_terms(self, m: FloatArray) -> tuple[float, FloatArray]:
        """Σ w |F_o - F_c|²(+ G 拘束)と、その M についての勾配(行列の積 2 回)。"""
        fc = self.f_calc_eq(m)
        d = self.f_obs - fc
        data = float(np.sum(self.w * (d.real**2 + d.imag**2)))
        coef: ComplexArray = np.asarray(self.w * np.conj(d), dtype=np.complex128)
        if self.groups:
            g_val, resid = self.group_terms(fc)
            data += g_val
            coef = coef + 2.0 * self._group_coefficients(fc, resid)
        return data, -2.0 * self._adjoint(coef)

    def expand(self, m: FloatArray) -> FloatArray:
        """軌道の質量を、単位胞の格子点ごとの質量にする(軌道の点に等分する)。"""
        return np.asarray((m / self.counts)[self.inv])

    def prior_masses(self, total: float, prior: FloatArray | None) -> FloatArray:
        """事前分布を、総量 total に規格化した軌道ごとの質量にする(prior が None なら一様)。"""
        if prior is None:
            return np.asarray(total * self.counts / self._n_grid)
        p = np.maximum(np.asarray(prior, dtype=np.float64).ravel(), 1e-12)
        t = np.bincount(self.inv, weights=p, minlength=self.n)
        return np.asarray(t * (total / float(np.sum(t))))

    def observed_power(self) -> float:
        """Σ |F_obs|² / σ²(λ の初期値の見積もり用。_Model.observed_power と同じ数え方)。"""
        fo2 = float(np.sum(self.w[1:] * np.abs(self.f_obs[1:]) ** 2))
        fo2 += sum((g_obs / sig_g) ** 2 for _r, g_obs, sig_g, _m in self.groups if sig_g > 0)
        if fo2 <= 0.0:
            fo2 = float(np.sum(self.w * np.abs(self.f_obs) ** 2))
        return fo2


def _choose_model(
    inp: MEMInput, prior: FloatArray | None, variables: str
) -> tuple[_Model | _OrbitModel, str]:
    """変数の取り方を決めてモデルを作る。2 つ目は、結果の文に足す注意(無ければ空)。"""
    if variables not in ("auto", "asymmetric", "cell"):
        raise ValueError(tr("variables は 'auto', 'asymmetric', 'cell' のいずれかです"))
    full = _Model(inp)
    if variables == "cell":
        return full, ""
    orbits = _grid_orbits(inp.spacegroup, inp.grid)
    if orbits is None:
        better = symmetric_grid(inp.spacegroup, inp.grid, even=False)
        reason = tr(
            "格子点数 {grid} が空間群の対称操作に合いません({better} なら合います)",
            grid=inp.grid,
            better=better,
        )
        if variables == "asymmetric":
            raise ValueError(reason)
        # 遅い方で解くことになるので、速くなる格子点数を伝える
        note = tr(
            "(格子点数 {grid} が空間群の対称操作に合わないので、単位胞の全部の点を変数にして"
            "解きました。{better} にすると、対称性を使って速く解けます)",
            grid=inp.grid,
            better=better,
        )
        return full, note if better != inp.grid else ""
    inv, counts = orbits
    if prior is not None:
        p = np.maximum(np.asarray(prior, dtype=np.float64).ravel(), 1e-12)
        mean = (np.bincount(inv, weights=p, minlength=len(counts)) / counts)[inv]
        if float(np.max(np.abs(p - mean))) > 1e-9 * float(np.max(p)):
            if variables == "asymmetric":
                raise ValueError(tr("事前分布が空間群の対称性を持っていません"))
            return full, ""
    real = _inversion_at_origin(inp.spacegroup)
    parts = 1 if real else 2
    elements = full.n_refl * len(counts) * parts
    fits = (
        8 * elements <= _BASIS_MAX_BYTES
        and elements <= _DIRECT_COST_RATIO * full.n
        and full.n_refl * parts <= _DIRECT_MAX_REFLECTIONS
    )
    if not fits and variables == "auto":
        return full, ""
    return _OrbitModel(full, inv, counts, real), ""


def _entropy(m: FloatArray, tau: FloatArray) -> tuple[float, FloatArray]:
    """S = Σ [m - τ - m ln(m/τ)] と ∂S/∂m = -ln(m/τ)。"""
    safe = np.maximum(m, 1e-300)
    ln = np.log(safe / tau)
    return float(np.sum(m - tau - m * ln)), -ln


def _two_channel_masses(
    x: FloatArray, t_pos: float, t_neg: float
) -> tuple[FloatArray, FloatArray, float, float]:
    """2 チャンネルの変数 x = (v⁺, v⁻) から m⁺、m⁻ と倍率 k± = T± / Σ(v±²/4) を返す。

    m± = k± v±²/4。総量は Σ m⁺ = T⁺、Σ m⁻ = T⁻ に厳密に規格化される。
    """
    n = len(x) // 2
    ap = 0.25 * x[:n] * x[:n]
    an = 0.25 * x[n:] * x[n:]
    kp = t_pos / max(float(np.sum(ap)), 1e-300)
    kn = t_neg / max(float(np.sum(an)), 1e-300)
    return ap * kp, an * kn, kp, kn


def _entropy_two_channel(
    mp: FloatArray, mn: FloatArray, tau_p: FloatArray, tau_n: FloatArray
) -> tuple[float, FloatArray, FloatArray]:
    """S = -Σ m⁺ ln(m⁺/τ⁺) - Σ m⁻ ln(m⁻/τ⁻) と ln(m⁺/τ⁺)、ln(m⁻/τ⁻)。

    Σ m± = Σ τ± = T± のとき Skilling の形 Σ [m - τ - m ln(m/τ)] と同じ値になる。
    """
    ln_p = np.log(np.maximum(mp, 1e-300) / tau_p)
    ln_n = np.log(np.maximum(mn, 1e-300) / tau_n)
    s_val = -float(np.dot(mp, ln_p) + np.dot(mn, ln_n))
    return s_val, ln_p, ln_n


def run_mem(
    inp: MEMInput,
    *,
    method: str = "lbfgs",
    target_chi2: float = 1.0,
    lam0: float | None = None,
    max_outer: int = 25,
    max_inner: int = 2000,
    chi2_tol: float = 0.02,
    prior: FloatArray | None = None,
    zspa_lambda: float = 0.05,
    zspa_max_iter: int = 3000,
    parametrization: str = "sqrt",
    variables: str = "auto",
    progress: Callable[[int, float, float], None] | None = None,
) -> MEMResult:
    """MEM を実行する。

    Args:
        inp: 入力
        method: 'lbfgs' か 'zspa'
        target_chi2: 目標の C(通常 1)
        lam0: lbfgs の λ の初期値(None なら自動)
        max_outer: λ の探索回数の上限
        max_inner: 1 回の λ での L-BFGS 反復回数の目安。目標から遠い λ では 1/5 で打ち切り、
            近づいたら(目標の 1/3〜3 倍)C が落ち着くまで続ける(上限はこの 8 倍)。
            打ち切った C は λ に対して単調でないので、λ を挟む区間(lo / hi)と上限到達時に
            返す解には収束した内側の結果だけを使い、打ち切りの点は次の λ の外挿にだけ使う
        chi2_tol: |C - target| / target の収束判定
        prior: 事前分布(格子と同じ形、正)。None なら一様
        zspa_lambda, zspa_max_iter: zspa 法の刻みと反復上限
        parametrization: 1 チャンネルの変数。'sqrt'(既定、v = 2 sqrt(m))、'bounded'(m に下限)、
            'log'(u = ln m)。2 チャンネルでは無視される(正と負のそれぞれを sqrt の変数にし、
            総量を規格化で守る)
        variables: 何を変数にするか。'asymmetric' は非対称単位の点(対称操作で移り合う格子点を
            1 つにまとめたもの)を変数にし、観測した独立反射の F だけを直接足す(_OrbitModel)。
            'cell' は単位胞の全部の格子点を変数にし、FFT で F を出す。解は同じ。'auto'(既定)は、
            格子点数が対称操作に合い(symmetric_grid)、反射 × 点の表が記憶と手間の上限に収まる
            ときに 'asymmetric'、それ以外は 'cell'。'asymmetric' を指定すると、表が上限を超えても
            そのまま解き、格子点数か事前分布が対称操作に合わないときは例外にする
        progress: (外側反復, λ, C) で呼ばれる
    """
    t0 = time.perf_counter()
    note = ""
    if method == "zspa" and inp.overlap_groups:
        # ZSPA の更新は F 拘束の勾配だけを使うので、G 拘束(重なった反射の強度の和)は目的関数に
        # 入るだけで密度を動かさない(レビュー 2026-12-12 C-12)。G 拘束があれば L-BFGS で解く
        method = "lbfgs"
        note = tr("(ZSPA は G 拘束に対応していないので L-BFGS で解きました)")
    # 負の散乱長の総量が 0 なら負のチャンネルに入れるものが無いので、1 チャンネルで解く
    two = bool(inp.two_channel) and inp.f000_negative > 0
    f_neg = float(inp.f000_negative) if two else 0.0
    f_pos = inp.f000 + f_neg
    if f_pos <= 0:
        raise ValueError(
            tr(
                "F000(正の散乱の合計)が 0 以下です。散乱長がすべて負の元素だけの相(Ti、Mn、V など"
                "の中性子)は、正の密度が無いので MEM で扱えません"
            )
        )
    if prior is not None and np.asarray(prior).size != int(np.prod(inp.grid)):
        raise ValueError(tr("prior の形が格子と一致しません"))
    model, model_note = _choose_model(inp, prior, variables)
    note += model_note
    # n は変数にした点の数(単位胞の全部の格子点か、非対称単位の点)。質量もこの点ごとに持つ
    n = model.n
    tau_pos = model.prior_masses(f_pos, prior)
    tau_neg = model.prior_masses(f_neg, None) if two else None

    history: list[tuple[float, float]] = []
    history_converged: list[bool] = []
    voxel = inp.lattice.volume / model.n_grid

    if method == "zspa":
        if two:
            raise ValueError(
                tr("zspa 法は 1 チャンネルのみです(2 チャンネルは lbfgs を使ってください)")
            )
        m, chi2, n_iter, msg = _run_zspa(
            model, tau_pos, zspa_lambda, zspa_max_iter, target_chi2, history, progress
        )
        lam = history[-1][0]  # 行き過ぎるたびに半分にするので、最後に採った反復の値
        s_val, _ = _entropy(m, tau_pos)
        fc = model.f_calc_independent(m)
        return MEMResult(
            density=(model.expand(m) / voxel).reshape(inp.grid),
            lattice=inp.lattice,
            spacegroup=inp.spacegroup,
            chi2=chi2,
            entropy=s_val,
            lam=lam,
            n_iter=n_iter,
            hkl=inp.hkl,
            f_obs=inp.f_obs,
            f_calc=fc[1:],
            history=history,
            elapsed=time.perf_counter() - t0,
            message=msg + model_note,
            sigma=inp.sigma,
            variables=model.variables,
        )
    if method != "lbfgs":
        raise ValueError(tr("method は 'lbfgs' か 'zspa' です"))

    if parametrization not in ("sqrt", "bounded", "log"):
        raise ValueError(tr("parametrization は 'sqrt', 'bounded', 'log' のいずれかです"))
    use_log = parametrization == "log" and not two
    use_sqrt = parametrization == "sqrt" and not two

    def to_m(x: FloatArray) -> FloatArray:
        """変数から正味の質量(2 チャンネルでは m⁺ - m⁻)。"""
        if two:
            mp, mn, _kp, _kn = _two_channel_masses(x, f_pos, f_neg)
            return np.asarray(mp - mn)
        if use_log:
            return np.exp(x)
        if use_sqrt:
            return 0.25 * x * x
        return x

    data_terms = model.data_terms

    def objective_two(x: FloatArray, lam: float) -> tuple[float, FloatArray]:
        # m± = T± a± / Σ a±(a = v²/4)。∂Q/∂a_j = (T/Σa) (G_j - Σ_i G_i m_i / T)、G = ∂Q/∂m。
        # G の定数(エントロピーの +1)は引き算で消える
        assert tau_neg is not None
        mp, mn, kp, kn = _two_channel_masses(x, f_pos, f_neg)
        s_val, ln_p, ln_n = _entropy_two_channel(mp, mn, tau_pos, tau_neg)
        data, gd = data_terms(mp - mn)
        gp = ln_p + 0.5 * lam * gd
        gn = ln_n - 0.5 * lam * gd
        gp -= float(np.dot(gp, mp)) / f_pos
        gn -= float(np.dot(gn, mn)) / f_neg
        grad = np.concatenate([gp * (0.5 * kp) * x[:n], gn * (0.5 * kn) * x[n:]])
        return -s_val + 0.5 * lam * data, grad

    def objective(x: FloatArray, lam: float) -> tuple[float, FloatArray]:
        if two:
            return objective_two(x, lam)
        m_eff = to_m(x)
        s_val, gs = _entropy(m_eff, tau_pos)
        data, gd = data_terms(m_eff)
        val = -s_val + 0.5 * lam * data
        grad = -gs + 0.5 * lam * gd
        if use_log:
            grad = grad * m_eff  # ∂Q/∂u = m ∂Q/∂m
        elif use_sqrt:
            grad = grad * 0.5 * x  # ∂Q/∂v = (v/2) ∂Q/∂m
        return val, grad

    if two:
        assert tau_neg is not None
        x = np.concatenate([2.0 * np.sqrt(tau_pos), 2.0 * np.sqrt(tau_neg)])
        bounds = None
    elif use_log:
        x = np.log(tau_pos)
        bounds = None
    elif use_sqrt:
        x = 2.0 * np.sqrt(tau_pos)
        bounds = None
    else:
        x = tau_pos.copy()
        bounds = [(1e-12 * f_pos / model.n_grid, None)] * n
    if lam0 is None:
        lam0 = 2.0 * f_pos / max(model.observed_power(), 1e-30)
    lam = lam0

    def chi2_of(xk: FloatArray) -> float:
        return model.chi2(model.f_calc_eq(to_m(xk)))

    # 目標から遠い λ の予算と、近い λ で「C が落ち着いた」と見なす判定。
    # 近い λ では settle_window 反復ごとに C を測り、変化が settle_tol 以下なら止める
    # (max_inner 反復あたり chi2_tol × _SETTLE_RATE の変化率。上限は _HARD_CAP_FACTOR × max_inner)
    far_budget = max(max_inner // 5, 100)
    settle_window = max(max_inner // _SETTLE_WINDOW_DIV, 100)
    settle_tol = _SETTLE_RATE * chi2_tol * target_chi2 * settle_window / max_inner
    hard_cap = _HARD_CAP_FACTOR * max_inner
    lo: float | None = None  # C > target となった最大の λ(収束した内側の結果だけ)
    hi: float | None = None  # C < target となった最小の λ(同上)
    pts: list[tuple[float, float]] = []  # (log λ, log C)。打ち切りの点も含む(外挿用)
    pts_conv: list[tuple[float, float]] = []  # 収束した点だけ(挟んだ区間の中の割線法用)
    chi2 = float("nan")
    n_iter = 0
    msg = ""
    near_target = False
    # 出発の密度(事前分布。普通は一様)でもう C が目標以下なら、データは密度の形を決めていない。
    # 以前は λ を下げ続けて「λ の探索が上限に達しました」と出ていた
    flat_chi2 = chi2_of(x)
    max_outer_run = max_outer
    if flat_chi2 <= (1.0 + chi2_tol) * target_chi2:
        chi2 = flat_chi2
        lam = 0.0
        max_outer_run = 0
        history.append((0.0, chi2))
        history_converged.append(True)
        msg = tr(
            "事前分布(一様な密度)のままで C = {chi2:.3g} と、目標 {target} 以下です。観測の誤差が"
            "大きく、データは密度の形を決めていません。事前分布をそのまま返します",
            chi2=chi2,
            target=target_chi2,
        )
    # 目標に最も近かった (|log(C/目標)|, λ, C, x)。探索が上限に達したときはこれを返す。
    # 収束した解を優先し、1 つも無いときだけ打ち切りの解から選ぶ
    best_conv: tuple[float, float, float, FloatArray] | None = None
    best_any: tuple[float, float, float, FloatArray] | None = None
    # C が最小の (C, λ, x)。目標に届かないと分かったとき(_plateau)に返す
    best_low: tuple[float, float, FloatArray] | None = None
    for outer in range(max_outer_run):
        if two:
            # m は v の定数倍で変わらない。倍率を 1(Σ v²/4 = T)に戻して、数の大きさを保つ
            _mp, _mn, kp0, kn0 = _two_channel_masses(x, f_pos, f_neg)
            x = np.concatenate([x[:n] * math.sqrt(kp0), x[n:] * math.sqrt(kn0)])
        # 途中で打ち切った C は λ について単調でなく、lo / hi に入れると割線法・二分法が
        # 偶然「目標を少し超えた」打ち切りの点に縮んだまま探索上限に達する(予算を 400 に
        # 減らした実験と macOS の CI、2026-10-17)。遠い λ では小さな予算で動かし(C は
        # 外挿にだけ使う)、一度目標の近くに入ったら以後は C が落ち着くまで解く
        if near_target:
            x, used, status0, _settled = _minimize_at_lambda(
                objective, x, lam, bounds, max_iter=hard_cap, window=settle_window,
                settle_tol=settle_tol, settle_relative=False, chi2_of=chi2_of,
            )  # fmt: skip
            # C が落ち着くか上限(hard_cap)まで解いた結果は、使える最良の C として扱う
            converged = True
        else:
            x, used, status0, _settled = _minimize_at_lambda(
                objective, x, lam, bounds, max_iter=far_budget,
                window=max(far_budget // 4, 25), settle_tol=0.01, settle_relative=True,
                chi2_of=chi2_of,
            )  # fmt: skip
            converged = status0
        n_iter += used
        chi2 = chi2_of(x)
        history.append((lam, chi2))
        history_converged.append(converged)
        dist = abs(math.log(max(chi2, 1e-300) / target_chi2))
        if best_any is None or dist < best_any[0]:
            best_any = (dist, lam, chi2, x.copy())
        if converged and (best_conv is None or dist < best_conv[0]):
            best_conv = (dist, lam, chi2, x.copy())
        if best_low is None or chi2 < best_low[0]:
            best_low = (chi2, lam, x.copy())
        if progress is not None:
            progress(outer + 1, lam, chi2)
        if converged and abs(chi2 - target_chi2) <= chi2_tol * target_chi2:
            msg = tr(
                "収束: C = {chi2:.4f}(λ = {lam:.3g}、外側反復 {n} 回)",
                chi2=chi2,
                lam=lam,
                n=outer + 1,
            )
            break
        # 目標の近くまで来てから止まる場合もある(C が 1.4 で下げ止まる、など)。目標の近くでは
        # C が落ち着くまで解いているので、その解が 3 つ続けて下がらなければ同じく届かない。
        # 以前は遠い λ のときしか見ておらず、λ を 10³⁸ まで上げ続けて探索の上限に達していた
        # (合成のルチル、中性子、格子点の間隔 0.19 Å: 80 秒かけて C = 1.44)
        stuck_far = not near_target and chi2 > 3.0 * target_chi2
        stuck_near = (
            near_target
            and chi2 > (1.0 + chi2_tol) * target_chi2
            and len(history_converged) >= 3
            and all(history_converged[-3:])
        )
        if (stuck_far or stuck_near) and _plateau(history):
            # λ を上げても C が下がらない: 目標には届かない。C が最小の解を返す
            chi2, lam, x = best_low
            msg = tr(
                "λ を大きくしても C が {chi2:.3g} から下がらないので探索を止めました(目標 "
                "{target})。正の密度と矛盾する F_obs が混じっています(粗いモデルの位相、"
                "重なった反射の分け方、粗い格子など)。C が最小の解を返します",
                chi2=chi2,
                target=target_chi2,
            )
            if two:
                msg += tr(
                    "。負の散乱長がある中性子のデータでは、正と負の密度の総量を組成の値に"
                    "固定して解くので、格子が粗いと鋭い核密度を表せません。格子点の間隔を"
                    "細かくしてください"
                )
            break
        near_target = near_target or dist < math.log(3.0)
        pt = (math.log(lam), math.log(max(chi2, 1e-300)))
        pts.append(pt)
        if converged:
            pts_conv.append(pt)
            # 区間が λ の 0.5% より狭くなってもまだ目標に入らないなら、反対側の端の C は
            # 過渡値だった(C は λ の 0.5% で 1% しか変わらない)。その端を捨てて外挿に戻る
            if chi2 > target_chi2:
                lo = lam if lo is None else max(lo, lam)
                if hi is not None and hi <= lo * (1.0 + _BRACKET_MIN_RATIO):
                    hi = None
            else:
                hi = lam if hi is None else min(hi, lam)
                if lo is not None and hi <= lo * (1.0 + _BRACKET_MIN_RATIO):
                    lo = None
        lam = _next_lambda(pts, pts_conv, lo, hi, target_chi2)
    else:
        if max_outer_run == 0:
            best_conv = (0.0, lam, chi2, x.copy())
            note_kept = msg
        else:
            note_kept = ""
        # 打ち切りの C は λ について単調でなく、最後の λ が最良とは限らない(GitHub Actions
        # の Windows で同じ入力が C = 0.93 で終わった)。収束した解のうち目標に最も近いものを返す
        best = best_conv if best_conv is not None else best_any
        assert best is not None
        _, lam, chi2, x = best
        msg = note_kept or tr(
            "λ の探索が上限に達しました。目標 {target} に最も近い C = {chi2:.4f}"
            "(λ = {lam:.3g})の解を返します",
            target=target_chi2,
            chi2=chi2,
            lam=lam,
        )
    density_negative: FloatArray | None = None
    if two:
        assert tau_neg is not None
        mp, mn, _kp, _kn = _two_channel_masses(x, f_pos, f_neg)
        s_val, _ln_p, _ln_n = _entropy_two_channel(mp, mn, tau_pos, tau_neg)
        m_eff = mp - mn
        density_negative = (model.expand(mn) / voxel).reshape(inp.grid)
    else:
        m_eff = to_m(x)
        s_val, _ = _entropy(m_eff, tau_pos)
    fc = model.f_calc_independent(m_eff)
    return MEMResult(
        density=(model.expand(m_eff) / voxel).reshape(inp.grid),
        lattice=inp.lattice,
        spacegroup=inp.spacegroup,
        chi2=chi2,
        entropy=s_val,
        lam=lam,
        n_iter=n_iter,
        hkl=inp.hkl,
        f_obs=inp.f_obs,
        f_calc=fc[1:],
        history=history,
        elapsed=time.perf_counter() - t0,
        message=msg + note,
        density_negative=density_negative,
        history_converged=history_converged,
        sigma=inp.sigma,
        variables=model.variables,
    )


def _minimize_at_lambda(
    objective: Callable[[FloatArray, float], tuple[float, FloatArray]],
    x0: FloatArray,
    lam: float,
    bounds: list[tuple[float, None]] | None,
    *,
    max_iter: int,
    window: int,
    settle_tol: float | None,
    settle_relative: bool,
    chi2_of: Callable[[FloatArray], float],
) -> tuple[FloatArray, int, bool, bool]:
    """1 つの λ で Q = -S + (λ/2) N_F C を L-BFGS で最小化する(x0 を温かい初期値にする)。

    終了は 3 通り: L-BFGS が収束(status 0)、window 反復ごとに測る C の変化が settle_tol 以下
    (settle_relative なら |Δ log C|)になった(C が落ち着いた)、反復数が max_iter に達した(打ち切り)。
    C は L-BFGS の各反復後に呼ばれる callback で測り、落ち着いたら StopIteration で止める
    (記憶を捨てて区切り直すより速く、止める位置も細かい)。

    Returns:
        (x, 使った反復数, L-BFGS が収束したか, C が落ち着いたか)
    """
    x = np.asarray(x0, dtype=np.float64)
    used = 0
    abnormal = 0
    count = 0
    c_prev: float | None = None
    settled = False

    def callback(xk: FloatArray) -> None:
        nonlocal count, c_prev, settled
        count += 1
        if settle_tol is None or count % window:
            return
        c_now = chi2_of(xk)
        if c_prev is not None:
            if settle_relative:
                diff = abs(math.log(max(c_now, 1e-300) / max(c_prev, 1e-300)))
            else:
                diff = abs(c_now - c_prev)
            if diff <= settle_tol:
                settled = True
                raise StopIteration
        c_prev = c_now

    while True:
        res: Any = minimize(
            objective,
            x,
            args=(lam,),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            callback=callback,
            options={
                "maxiter": max(max_iter - used, 1),
                "ftol": 1e-13,
                "gtol": 1e-8,
                "maxcor": 15,
            },
        )
        x = np.asarray(res.x, dtype=np.float64)
        used += max(int(res.nit), 1)
        status = int(res.status)
        if status == 0 or settled or used >= max_iter:
            return x, used, status == 0, settled
        if status == 2:
            # 線形探索の失敗(丸めの違いで起きる)。記憶を捨てて同じ点から数回やり直す
            abnormal += 1
            if abnormal > 3:
                return x, used, False, False
            continue
        return x, used, False, False


#: 目標の近くの λ で「C が落ち着いた」と見なす判定: max_inner 反復あたり chi2_tol × _SETTLE_RATE
#: の変化率を、max_inner / _SETTLE_WINDOW_DIV 反復の窓ごとに測る。内側の反復の上限は
#: _HARD_CAP_FACTOR × max_inner
_SETTLE_RATE = 0.5
_SETTLE_WINDOW_DIV = 4
_HARD_CAP_FACTOR = 8
#: d log C / d log λ の典型値(目標の近く。ルチル・NaCl の合成データで -1.7〜-1.9)。
#: 収束した点が目標の近くに 1 つしか無いときの外挿に使う
_TYPICAL_SLOPE = -1.7
#: 挟んだ区間 [lo, hi] がこの比より狭くなってもまだ目標に入らなければ、矛盾する端を捨てる
_BRACKET_MIN_RATIO = 0.005
#: 割線の傾きの推定に使う点は、目標の 1/30〜30 倍の範囲にある収束した点だけ
#: (λ が小さすぎて密度が事前分布のままの点では C が飽和していて傾きが浅く出る)
_INFORMATIVE = math.log(30.0)
#: 目標に届かない(正の密度と矛盾する F_obs が混じっている)とみなす判定: C が目標の 3 倍より
#: 大きいまま、λ を _PLATEAU_LAMBDA_RATIO 倍以上にしても C の減りが _PLATEAU_RTOL 未満、が 2 回
#: 続く。目標に届く入力では λ を 10 倍にすると C は数十分の 1 になる(傾き −1.7)ので紛れない。
#: 以前は λ を 1e41 まで上げ続けて上限に達し、「収束した解のうち目標に最も近いもの」を返していたが、
#: 大きな λ の解は予算内に収束と判定されにくく、計算機によっては λ がほぼ 0 の平らな密度
#: (C = 6450)が選ばれた(GitHub Actions の Windows、PbSO4 の粗いモデル、2026-12-13)。判定は
#: 収束の判定(計算機で揺れる)を使わず、C の値だけで行う
_PLATEAU_RTOL = 0.01
_PLATEAU_LAMBDA_RATIO = 10.0


def _plateau(history: list[tuple[float, float]]) -> bool:
    """直近 3 回の (λ, C) で、λ を増やしても C がほとんど下がらないことが 2 回続いたか。"""
    if len(history) < 3:
        return False
    (l1, c1), (l2, c2), (l3, c3) = history[-3:]
    return (
        l2 >= _PLATEAU_LAMBDA_RATIO * l1
        and l3 >= _PLATEAU_LAMBDA_RATIO * l2
        and c2 > (1.0 - _PLATEAU_RTOL) * c1
        and c3 > (1.0 - _PLATEAU_RTOL) * c2
    )


def _next_lambda(
    pts: list[tuple[float, float]],
    pts_conv: list[tuple[float, float]],
    lo: float | None,
    hi: float | None,
    target: float,
) -> float:
    """次の λ。log C は log λ についてほぼ直線なので割線法で外挿し、挟めたら区間の中に収める。

    pts は全部の (log λ, log C)(打ち切りの点も含む)、pts_conv は収束した点だけ。
    傾きは、目標の近く(1/30〜30 倍)の収束した点が 2 つあればその割線、1 つなら典型値
    _TYPICAL_SLOPE でその点から、無ければ(遠い λ の段階)直近 2 点の割線で外挿する。
    挟めている(lo / hi がある)ときは割線の点が区間の内側ならそれを使い、外れたら二分(幾何平均)する。
    """
    log_t = math.log(target)
    x_last = pts[-1][0]
    good = [p for p in pts_conv if abs(p[1] - log_t) < _INFORMATIVE]
    xs: float | None = None
    # 割線を使うのは、傾き d(log C)/d(log λ) が負のとき。以前は「C が下がった」(y2 < y1)で
    # 判定していて、目標の下側から λ を下げながら近づくときは必ず典型の傾きに落ちていた
    # (付属の PbSO4: 実際の傾き −0.71 に対し −1.7 で刻み、0.748 → 0.844 → 0.910 → 0.950 →
    # 0.973 → 0.986 と外側 5 回。割線なら次の 1 回で届く)
    if len(good) >= 2:
        (x1, y1), (x2, y2) = good[-2], good[-1]
        if abs(x2 - x1) > 1e-12 and (y2 - y1) * (x2 - x1) < 0.0:
            xs = x2 + (log_t - y2) * (x2 - x1) / (y2 - y1)
    if xs is None and good:
        x2, y2 = good[-1]
        xs = x2 + (log_t - y2) / _TYPICAL_SLOPE
    if xs is None and len(pts) >= 2:
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        if abs(x2 - x1) > 1e-12 and (y2 - y1) * (x2 - x1) < 0.0:
            xs = x2 + (log_t - y2) * (x2 - x1) / (y2 - y1)
    if lo is not None and hi is not None:
        # 挟んだ区間の内側なら割線の点を使う(端からの余裕は取らない: 区間が広いと余裕の分だけ
        # 目標の近くの点を捨てて二分に落ち、λ が 100 分の 1 まで飛ぶ)。外れたら二分
        if xs is not None and math.log(lo) < xs < math.log(hi):
            return math.exp(xs)
        return math.sqrt(lo * hi)
    if xs is None:
        # 傾きが取れないときは 10 倍刻み(C > 目標なら λ を増やす)
        x_next = x_last + (math.log(10.0) if pts[-1][1] > log_t else -math.log(10.0))
    else:
        x_next = x_last + max(min(xs - x_last, math.log(100.0)), -math.log(100.0))
    # 直近の点がもう目標を通り越しているなら、同じ向きへは進まない。C は λ について単調に
    # 減るので、C < 目標の点から λ を上げても、C > 目標の点から λ を下げても、目標から離れる。
    # 収束した点だけで割線を引くと、探索の最初の平らな部分の 2 点が選ばれて、目標を通り越した
    # あとも λ を 100 倍ずつ上げ続けることがあった(合成のルチル、相対誤差 20%: λ が
    # 3.4 × 10⁴¹ まで上がり、C = 24.6 のほぼ一様な密度を返した)。打ち切りの点の C は収束した
    # C より大きいので、「打ち切りで C < 目標」は当てになる。「打ち切りで C > 目標」は当てに
    # ならない(収束させると目標より下のことがある)ので、収束した点のときだけ見る
    y_last = pts[-1][1]
    passed_below = y_last < log_t and x_next > x_last
    passed_above = y_last > log_t and x_next < x_last and pts[-1] in pts_conv
    if passed_below or passed_above:
        x_next = x_last + (log_t - y_last) / _TYPICAL_SLOPE
    return math.exp(x_next)


def _run_zspa(
    model: _Model | _OrbitModel,
    tau: FloatArray,
    lam: float,
    max_iter: int,
    target: float,
    history: list[tuple[float, float]],
    progress: Callable[[int, float, float], None] | None,
) -> tuple[FloatArray, float, int, str]:
    """Sakata-Sato の 0 次単一ピクセル近似。事前分布は前の反復の密度。"""
    f000 = float(np.sum(tau))
    m = tau.copy()
    fc = model.f_calc_eq(m)
    chi2 = model.chi2(fc)
    history.append((lam, chi2))
    for it in range(1, max_iter + 1):
        # Σ_h w_h (F_o - F_c) e^{-2πi h x} の実部 = -(1/2) × data_gradient
        corr = -0.5 * model.data_gradient(fc)
        expo = (lam * f000 / max(model.n_f, 1)) * corr
        expo -= expo.max()  # オーバーフロー防止(規格化で消える)
        m_new = m * np.exp(expo)
        m_new *= f000 / float(np.sum(m_new))
        fc_new = model.f_calc_eq(m_new)
        chi2_new = model.chi2(fc_new)
        if chi2_new > chi2:
            lam *= 0.5  # 行き過ぎたら刻みを半分に
            if lam < 1e-8:
                return m, chi2, it, tr("刻みが小さくなりすぎました")
            continue
        m, fc, chi2 = m_new, fc_new, chi2_new
        history.append((lam, chi2))
        if progress is not None and it % 50 == 0:
            progress(it, lam, chi2)
        if chi2 <= target:
            return m, chi2, it, tr("収束: C = {chi2:.4f}(反復 {n} 回)", chi2=chi2, n=it)
    return m, chi2, max_iter, tr("反復上限: C = {chi2:.4f}", chi2=chi2)
