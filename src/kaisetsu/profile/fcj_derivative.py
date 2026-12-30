"""ピークの形(FCJ 非対称の pseudo-Voigt)の微分を、反射ごとの係数を掛けて足し込む numba の核。

パターンのピークの部分 y(x) = Σ_p I_p Ω(x; θ_p, Γ_p, η_p, s) をパラメータ q で微分すると

    ∂y/∂q = Σ_p [ ∂I_p/∂q Ω + I_p ( ∂θ_p/∂q ∂Ω/∂θ + ∂Γ_p/∂q ∂Ω/∂Γ + ∂η_p/∂q ∂Ω/∂η
                                    + ∂s/∂q ∂Ω/∂s ) ]

になる(θ: 2θ の位置、Γ と η: TCH の全 FWHM と混合比、s: 軸発散 S/L と H/L、Ω: 面積 1 の形)。
Ω とその 4 つの微分はパラメータによらないので、反射ごとに 1 回だけ計算し、パラメータの数だけ
係数を掛けて足す。パラメータごとにパターンを計算し直す差分より、列が多いほど速い。

Ω は `kaisetsu.profile.fcj_batch` の置換法と同じ求積の和 Ω = Σ_k w_k pV(x − δ_k)(Σ w_k = 1)で、
pV の微分は式で、求積点 δ_k と重み w_k の微分は点の式の中心差分で求める(点は 1 本あたり数十個
なので安い)。

反射をいくつかの組に分け、組ごとに反射の順で足してから、組の順に合計する。組の分け方はデータと列の
数だけで決めるので、結果はスレッドの数が違ってもビットまで同じになる。

出典: pV は P. Thompson, D. E. Cox & J. B. Hastings, J. Appl. Cryst. 20, 79-83 (1987)、非対称は
    L. W. Finger, D. E. Cox & A. P. Jephcoat, J. Appl. Cryst. 27, 892-900 (1994)。
"""

from __future__ import annotations

import math
from functools import cache

import numba as nb
import numpy as np
import numpy.typing as npt

from kaisetsu.profile.fcj_batch import _fcj_weight, _gauss_cutoff
from kaisetsu.threads import point_shares, run_shares

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

#: 係数の並び(`add_peak_derivatives` の coef の最後の軸)
INTENSITY, POSITION, FWHM, ETA, ASYMMETRY = range(5)

#: 求積の 1 区間の節点の数の候補。中心では、非対称の広がり S とピーク幅 Γ から
#: `_NODES_LEAST` + `_NODES_PER_WIDTH` × S/Γ 以上のものを選ぶ
_SIZES = (4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
_SIZES_ARR = np.array(_SIZES, dtype=np.int64)
_NODES_LEAST = 8.0
_NODES_PER_WIDTH = 4.0
#: 裾の節点の数と、その表の行
_TAIL_NODES = 4
_TAIL_ROW = _SIZES.index(_TAIL_NODES)
#: 求積点と重みの微分に使う中心差分の刻み: ピーク位置 [deg]、軸発散(今の値に対する割合)
_POSITION_STEP = 1.0e-4
_ASYMMETRY_STEP = 1.0e-3
#: 反射を分ける組の数の下限と上限。その間で、組ごとの和を置く場所(要素の数)が目安に収まる数にする。
#: 下限の組数でも場所が上限を超えるときは、組を減らす
_CHUNKS = (8, 48)
_CHUNK_ELEMENTS = 1_000_000
_CHUNK_ELEMENTS_MAX = 20_000_000

_LN2 = 0.6931471805599453
_GAUSS_HEIGHT = 0.9394372786996513  # 2 sqrt(ln2 / π)
_MAGIC = 6755399441055744.0  # 1.5 × 2^52


@cache
def _tables() -> tuple[FloatArray, FloatArray]:
    """Gauss-Legendre 則の表(区間 [-1, 1]。行 = `_SIZES`、列 = 節点)。"""
    m = max(_SIZES)
    tab_x = np.zeros((len(_SIZES), m))
    tab_w = np.zeros((len(_SIZES), m))
    for i, n in enumerate(_SIZES):
        tab_x[i, :n], tab_w[i, :n] = np.polynomial.legendre.leggauss(n)
    return tab_x, tab_w


@nb.njit(cache=True, error_model="numpy")
def _exp(x: float) -> float:
    """exp(x)(x ≤ 0)。-700 より小さければ 0。

    `math.exp` の呼び出しはまとめて計算する命令にならないので、多項式で計算する(相対誤差は
    2⁻⁵² の数倍)。x = k ln2 + r(|r| ≤ ln2 / 2)と分け、e^r を 13 次まで展開して 2^k を掛ける。
    """
    t = x * 1.4426950408889634 + _MAGIC
    k = t - _MAGIC
    r = x - k * 6.93147180369123816490e-01
    r = r - k * 1.90821492927058770002e-10
    p = 1.0 / 6227020800.0
    p = p * r + 1.0 / 479001600.0
    p = p * r + 1.0 / 39916800.0
    p = p * r + 1.0 / 3628800.0
    p = p * r + 1.0 / 362880.0
    p = p * r + 1.0 / 40320.0
    p = p * r + 1.0 / 5040.0
    p = p * r + 1.0 / 720.0
    p = p * r + 1.0 / 120.0
    p = p * r + 1.0 / 24.0
    p = p * r + 1.0 / 6.0
    p = p * r + 0.5
    p = p * r + 1.0
    p = p * r + 1.0
    bits = (np.float64(t).view(np.int64) << 52) + (1023 << 52)
    return 0.0 if x < -700.0 else p * np.int64(bits).view(np.float64)


@nb.njit(cache=True, error_model="numpy")
def _quadrature(
    pk: float, s_l: float, h_l: float, tab_x: FloatArray, tab_w: FloatArray, n: int,
    delta: FloatArray, weight: FloatArray,
) -> None:  # fmt: skip
    """位置 pk のピークの求積点 δ_k と、和を 1 にした重み w_k(どちらも長さ 2 n)。

    `fcj_batch._batch_kernel` の置換法と同じ: δ = 2θ − S u²、u ∈ [0, u_infl] ∪ [u_infl, 1]。
    非対称が無ければ、重みは 1 点目だけ(ほかは 0)。
    """
    rad = math.pi / 180.0
    cos2t = math.cos(pk * rad)
    sin2t = math.sin(pk * rad)
    apb = s_l + h_l
    amb = s_l - h_l
    arg = math.sqrt(1.0 + apb * apb) * cos2t
    if abs(arg) <= 1.0:
        tpm = math.acos(arg) / rad
    else:
        tpm = 0.0 if arg > 0.0 else 180.0
    infl = pk
    if amb != 0.0 and s_l != 0.0 and h_l != 0.0:
        arg = math.sqrt(1.0 + amb * amb) * cos2t
        if abs(arg) <= 1.0:
            infl = math.acos(arg) / rad
    span = pk - tpm
    if apb <= 0.0 or span == 0.0:
        for j in range(2 * n):
            delta[j] = pk
            weight[j] = 0.0
        weight[0] = 1.0
        return
    span_infl = abs(infl - tpm)
    u_infl = math.sqrt(min(max((pk - infl) / span, 0.0), 1.0))
    small = min(s_l, h_l)
    total = 0.0
    for panel in range(2):
        ua, ub = (0.0, u_infl) if panel == 0 else (u_infl, 1.0)
        half = 0.5 * (ub - ua)
        mid = 0.5 * (ub + ua)
        for k in range(n):
            j = panel * n + k
            u = mid + half * tab_x[k]
            d = pk - span * u * u
            delta[j] = d
            if half > 0.0:
                g = _fcj_weight(
                    d, pk, tpm, span_infl, cos2t, cos2t * cos2t, sin2t * sin2t, apb, small
                )
                weight[j] = tab_w[k] * half * g * u
            else:
                weight[j] = 0.0
            total += weight[j]
    for j in range(2 * n):
        weight[j] /= total


@nb.njit(cache=True, error_model="numpy")
def _lorentz_terms(
    dx: float, f2: float, w: float, wd: float, dw: float
) -> tuple[float, float, float]:
    """1 / (Γ² + 4 dx²) = v として、(w v, v (dw + 8 wd dx v), w v²)。

    ローレンツ項 L = (2Γ/π) v の重み付きの値、位置の微分、幅の微分に使う 3 つの量。
    """
    v = 1.0 / (f2 + 4.0 * dx * dx)
    wv = w * v
    return wv, v * (dw + 8.0 * wd * dx * v), wv * v


@nb.njit(cache=True, error_model="numpy")
def _add_tail(
    xs: FloatArray, d: FloatArray, w: FloatArray, wd: FloatArray, dw: FloatArray,
    fwhm: float, eta: float, g0: FloatArray, g1: FloatArray, g2: FloatArray, g3: FloatArray,
) -> None:  # fmt: skip
    """裾の点に、求積点 4 つの分の Ω、∂Ω/∂θ、∂Ω/∂Γ、∂Ω/∂η(g0〜g3)を足す。

    ガウス項は無視できるので、ローレンツ項だけを計算する。w: 重み、wd: w × ∂δ/∂θ、dw: ∂w/∂θ。
    """
    f2 = fwhm * fwhm
    lc = 2.0 * fwhm / math.pi
    ec = eta * lc
    ig = 1.0 / fwhm
    d0, d1, d2, d3 = d[0], d[1], d[2], d[3]
    w0, w1, w2, w3 = w[0], w[1], w[2], w[3]
    p0, p1, p2, p3 = wd[0], wd[1], wd[2], wd[3]
    q0, q1, q2, q3 = dw[0], dw[1], dw[2], dw[3]
    for i in range(xs.shape[0]):
        x = xs[i]
        a0, b0, c0 = _lorentz_terms(x - d0, f2, w0, p0, q0)
        a1, b1, c1 = _lorentz_terms(x - d1, f2, w1, p1, q1)
        a2, b2, c2 = _lorentz_terms(x - d2, f2, w2, p2, q2)
        a3, b3, c3 = _lorentz_terms(x - d3, f2, w3, p3, q3)
        sv = a0 + a1 + a2 + a3
        g0[i] += ec * sv
        g1[i] += ec * (b0 + b1 + b2 + b3)
        g2[i] += ec * (ig * sv - 2.0 * fwhm * (c0 + c1 + c2 + c3))
        g3[i] += lc * sv


@nb.njit(cache=True, error_model="numpy")
def _add_centre(
    xs: FloatArray, d: float, w: float, wd: float, dw: float, fwhm: float, eta: float,
    g0: FloatArray, g1: FloatArray, g2: FloatArray, g3: FloatArray, sc: FloatArray,
) -> None:  # fmt: skip
    """中心に近い点に、求積点 1 つの分を足す(`_add_tail` にガウス項も入れたもの)。"""
    m = xs.shape[0]
    f2 = fwhm * fwhm
    lc = 2.0 * fwhm / math.pi
    ig = 1.0 / fwhm
    k2 = 4.0 * _LN2 / f2
    gc = _GAUSS_HEIGHT * ig
    e1 = 1.0 - eta
    for i in range(m):
        dx = xs[i] - d
        sc[i] = -k2 * dx * dx
    for i in range(m):
        sc[i] = _exp(sc[i])
    for i in range(m):
        dx = xs[i] - d
        v = 1.0 / (f2 + 4.0 * dx * dx)
        lor = lc * v
        gau = gc * sc[i]
        pv = eta * lor + e1 * gau
        slope = 8.0 * eta * dx * lor * v + 2.0 * k2 * e1 * dx * gau  # −∂pV/∂x
        g0[i] += w * pv
        g1[i] += dw * pv + wd * slope
        g2[i] += w * (
            eta * lor * (ig - 2.0 * fwhm * v) + e1 * gau * ig * (2.0 * k2 * dx * dx - 1.0)
        )
        g3[i] += w * (lor - gau)


@nb.njit(cache=True, error_model="numpy")
def _peak_shapes(
    xs: FloatArray, pk: float, fwhm: float, eta: float, s_l: float, h_l: float,
    ds: float, dh: float, edge: float, tab_x: FloatArray, tab_w: FloatArray, t: int, n: int,
    g0: FloatArray, g1: FloatArray, g2: FloatArray, g3: FloatArray, g4: FloatArray,
) -> None:  # fmt: skip
    """1 本のピークの、面積 1 の形 Ω とその微分を作る。

    g0〜g4 は順に Ω、∂Ω/∂θ、∂Ω/∂Γ、∂Ω/∂η、軸発散を (ds, dh) の向きに動かした微分。g4 は長さが 0
    なら作らない。中心は表の t 行目(1 区間 n 点)、裾は `_TAIL_NODES` 点の求積で計算する。edge は
    非対称の広がりの端(2φ_min)。

    この関数は並列の核の中に展開されるので、中で呼ぶ核は 1 か所ずつにして、コンパイルの時間を
    短くしている。
    """
    size = xs.shape[0]
    # 裾: ガウス項が無視でき、非対称の広がり S より 3 倍以上離れた点。形がなめらかなので、少ない点の
    # 求積で足りる
    reach = _gauss_cutoff(eta) * fwhm + 3.0 * abs(pk - edge)
    ca = int(np.searchsorted(xs, pk - reach))
    cb = int(np.searchsorted(xs, pk + reach))
    sc = np.empty(cb - ca)
    q = np.empty((6, 2 * max(n, _TAIL_NODES)))
    with_s = g4.shape[0] > 0
    spare = np.empty((3, size if with_s else 0))
    for turn in range(2 if with_s else 1):
        # 1 回目は位置、2 回目は軸発散を動かす。2 回目は微分だけを使い、ほかは捨てる
        if turn == 0:
            a0, a1, a2, a3 = g0, g1, g2, g3
            dp, e = _POSITION_STEP, 0.0
        else:
            a0, a1, a2, a3 = spare[0], g4, spare[1], spare[2]
            dp, e = 0.0, _ASYMMETRY_STEP * (s_l + h_l)
        for i in range(size):
            a0[i] = 0.0
            a1[i] = 0.0
            a2[i] = 0.0
            a3[i] = 0.0
        for part in range(2):
            row, m = (t, n) if part == 0 else (_TAIL_ROW, _TAIL_NODES)
            for k in range(3):
                f = 0.0 if k == 0 else (1.0 if k == 1 else -1.0)
                _quadrature(
                    pk + f * dp, s_l + f * e * ds, h_l + f * e * dh, tab_x[row], tab_w[row], m,
                    q[2 * k], q[2 * k + 1],
                )  # fmt: skip
            d, w, wd, dw = q[0], q[1], q[2], q[3]
            scale = 0.5 / (dp + e)
            for k in range(2 * m):
                wd[k] = w[k] * scale * (q[2, k] - q[4, k])
                dw[k] = scale * (q[3, k] - q[5, k])
            # 中心は 1 点ずつ全部の範囲、裾は 4 点ずつまとめて左右の 2 か所
            for k in range(2 * m if part == 0 else m):
                if part == 0:
                    if w[k] != 0.0:
                        _add_centre(
                            xs[ca:cb], d[k], w[k], wd[k], dw[k], fwhm, eta,
                            a0[ca:cb], a1[ca:cb], a2[ca:cb], a3[ca:cb], sc,
                        )  # fmt: skip
                    continue
                j = 4 * (k // 2)
                if w[j] != 0.0:
                    lo, hi = (0, ca) if k % 2 == 0 else (cb, size)
                    _add_tail(
                        xs[lo:hi], d[j : j + 4], w[j : j + 4], wd[j : j + 4], dw[j : j + 4],
                        fwhm, eta, a0[lo:hi], a1[lo:hi], a2[lo:hi], a3[lo:hi],
                    )  # fmt: skip


@nb.njit(cache=True, error_model="numpy", nogil=True)
def _sum_chunks(
    begin: int,
    end: int,
    x: FloatArray,
    pos: FloatArray,
    fwhm: FloatArray,
    eta: FloatArray,
    i0: IntArray,
    i1: IntArray,
    s_l: float,
    h_l: float,
    ds: float,
    dh: float,
    with_asymmetry: bool,
    edge: FloatArray,
    tab_idx: IntArray,
    sizes: IntArray,
    tab_x: FloatArray,
    tab_w: FloatArray,
    coef: FloatArray,
    bounds: IntArray,
    lo: IntArray,
    first: IntArray,
    store: FloatArray,
) -> None:
    """begin 〜 end − 1 番目の組の和 Σ_p Σ_s coef[p, c, s] × (反射 p の形 s)を、store に作る。

    組 k の反射は bounds[k] 〜 bounds[k + 1] − 1。和の置き場所は store[first[k] : first[k + 1]] で、
    列 × 点(点 lo[k] から)の順に並ぶ。
    """
    n_col = coef.shape[1]
    for k in range(begin, end):
        width = (first[k + 1] - first[k]) // n_col
        if width == 0:
            continue
        store[first[k] : first[k + 1]] = 0.0
        g0, g1, g2, g3 = np.empty(width), np.empty(width), np.empty(width), np.empty(width)
        g4 = np.empty(width if with_asymmetry else 0)
        for p in range(bounds[k], bounds[k + 1]):
            a, b = i0[p], i1[p]
            m = b - a
            if m <= 0:
                continue
            t = tab_idx[p]
            _peak_shapes(
                x[a:b], pos[p], fwhm[p], eta[p], s_l, h_l, ds, dh, edge[p], tab_x, tab_w,
                t, sizes[t], g0[:m], g1[:m], g2[:m], g3[:m], g4[:m],
            )  # fmt: skip
            for c in range(n_col):
                c0, c1, c2, c3 = coef[p, c, 0], coef[p, c, 1], coef[p, c, 2], coef[p, c, 3]
                o = first[k] + c * width + a - lo[k]
                row = store[o : o + m]
                if c0 != 0.0 or c1 != 0.0 or c2 != 0.0 or c3 != 0.0:
                    for i in range(m):
                        row[i] += c0 * g0[i] + c1 * g1[i] + c2 * g2[i] + c3 * g3[i]
                c4 = coef[p, c, 4]
                if with_asymmetry and c4 != 0.0:
                    for i in range(m):
                        row[i] += c4 * g4[i]


@nb.njit(cache=True, error_model="numpy", nogil=True)
def _merge_chunks(
    begin: int, end: int, n_share: int, rows: FloatArray, lo: IntArray, first: IntArray,
    store: FloatArray,
) -> None:  # fmt: skip
    """組ごとの和を、組の順に rows に足す(点の範囲を n_share に分けた begin 〜 end − 1 番目)。

    どの点にも 1 つの分担だけが組の順に足すので、値は分け方によらない。
    """
    n_col, nx = rows.shape
    xa, xb = begin * nx // n_share, end * nx // n_share
    for k in range(lo.shape[0]):
        width = (first[k + 1] - first[k]) // n_col
        a, b = max(lo[k], xa), min(lo[k] + width, xb)
        for c in range(n_col if b > a else 0):
            o = first[k] + c * width + a - lo[k]
            src, dst = store[o : o + b - a], rows[c, a:b]
            for i in range(b - a):
                dst[i] += src[i]


def _chunks(
    start: IntArray, stop: IntArray, cost: FloatArray, n_chunk: int, n_col: int
) -> tuple[IntArray, IntArray, IntArray]:
    """反射(窓のあるものだけ)を、手間の合計がほぼ同じ組に分ける。

    Returns:
        (組の境目, 組ごとの最初の点, 組ごとの和の置き場所の始まり)。空の組は作らない
    """
    total = np.cumsum(cost)
    marks = float(total[-1]) * np.arange(1, n_chunk) / n_chunk
    cuts = np.unique(np.searchsorted(total, marks, side="right"))
    begin = np.concatenate([[0], cuts[(cuts > 0) & (cuts < len(cost))]]).astype(np.int64)
    lo = np.minimum.reduceat(start, begin)
    width = np.maximum.reduceat(stop, begin) - lo
    first = np.concatenate([[0], np.cumsum(n_col * width)]).astype(np.int64)
    return np.append(begin, len(cost)), lo, first


#: 組ごとの和の置き場所の使い回し。大きな配列を毎回確保すると、最初に触るときの時間が
#: (スレッドの数だけ取り合いになって)計算そのものと同じくらいかかる
_spare: list[FloatArray] = []


def _borrow(size: int) -> FloatArray:
    """長さが size 以上の配列(中身は不定)。使い終わったら `_give_back` で戻す。"""
    try:
        store = _spare.pop()
    except IndexError:
        store = np.empty(0)
    return store if store.size >= size else np.empty(size)


def _give_back(store: FloatArray) -> None:
    """`_borrow` の配列を、次に使えるように取っておく(大きすぎるものは捨てる)。"""
    if not _spare and store.size <= 4 * _CHUNK_ELEMENTS:
        _spare.append(store)


def _asymmetry_edge(pos: FloatArray, s_l: float, h_l: float) -> FloatArray:
    """非対称の広がりの端 2φ_min [deg](FCJ94 式 (4))。軸発散が 0 なら pos。"""
    if not (s_l > 0.0 or h_l > 0.0):
        return pos
    arg = math.sqrt(1.0 + (s_l + h_l) ** 2) * np.cos(np.radians(pos))
    edge = np.degrees(np.arccos(np.clip(arg, -1.0, 1.0)))
    return np.asarray(np.where(np.abs(arg) <= 1.0, edge, np.where(arg > 0, 0.0, 180.0)))


def add_peak_derivatives(
    rows: FloatArray,
    x: FloatArray,
    position: FloatArray,
    fwhm: FloatArray,
    eta: FloatArray,
    start: IntArray,
    stop: IntArray,
    s_l: float,
    h_l: float,
    coef: FloatArray,
    direction: tuple[float, float] | None = None,
) -> None:
    """rows[c] に、列 c の ∂y/∂q(反射の分)を足す。

    Args:
        rows: (列の数, 点の数)。足し込む先
        x: 2θ [deg](昇順)
        position, fwhm, eta: 反射ごとのピークの位置 [deg]、全 FWHM [deg]、混合比
        start, stop: 反射ごとの計算の窓 x[start : stop](長さ 0 なら計算しない)
        s_l, h_l: 軸発散 S/L、H/L
        coef: (反射, 列, 5)。順に ∂I/∂q、I ∂θ/∂q、I ∂Γ/∂q、I ∂η/∂q、I ∂s/∂q
        direction: 軸発散を動かす向き(q が 1 増えたときの S/L と H/L の増え方)。5 つ目の係数は
            この向きの微分に掛かる。None なら 5 つ目は使わない。軸発散が 0 の点では使えない
    """
    used = np.flatnonzero(stop > start)
    if used.size == 0 or rows.shape[0] == 0:
        return
    pos, gam, mix = position[used], fwhm[used], eta[used]
    i0, i1 = start[used], stop[used]
    amounts = np.ascontiguousarray(coef[used])
    tab_x, tab_w = _tables()
    edge = _asymmetry_edge(pos, s_l, h_l)
    spread = np.abs(pos - edge)
    need = np.ceil(_NODES_LEAST + _NODES_PER_WIDTH * spread / gam).astype(np.int64)
    idx = np.minimum(np.searchsorted(_SIZES_ARR, need), len(_SIZES) - 1).astype(np.int64)
    ds, dh = direction if direction is not None else (0.0, 0.0)
    n_col = rows.shape[0]
    length = (i1 - i0).astype(np.float64)
    # 1 組の和は、窓の幅 + 組の受け持つ範囲の分の場所を取る
    share = n_col * (float(length.mean()) + len(x) / _CHUNKS[1])
    n_chunk = int(np.clip(_CHUNK_ELEMENTS / share, *_CHUNKS))
    n_chunk = max(min(n_chunk, int(_CHUNK_ELEMENTS_MAX / share), len(pos)), 1)
    # 手間: 裾は 1 点ずつ、中心は節点の数だけ指数関数を計算する。それに列の数だけの足し算
    step = max(float(x[-1] - x[0]) / max(len(x) - 1, 1), 1e-12)
    core = np.minimum(length, (10.0 * gam + 6.0 * spread) / step)
    cost = length * (2.0 + 0.3 * n_col) + core * _SIZES_ARR[idx]
    bounds, lo, first = _chunks(i0, i1, cost, n_chunk, n_col)
    store = _borrow(int(first[-1]))

    def work(begin: int, end: int) -> None:
        _sum_chunks(
            begin, end, x, pos, gam, mix, i0, i1, s_l, h_l, ds, dh, direction is not None, edge,
            idx, _SIZES_ARR, tab_x, tab_w, amounts, bounds, lo, first, store,
        )  # fmt: skip

    run_shares(work, len(lo))
    n_share = point_shares(len(x))
    run_shares(
        lambda begin, end: _merge_chunks(begin, end, n_share, rows, lo, first, store), n_share
    )
    _give_back(store)


__all__ = ["ASYMMETRY", "ETA", "FWHM", "INTENSITY", "POSITION", "add_peak_derivatives"]
