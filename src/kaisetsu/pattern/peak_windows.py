"""反射ごとの寄与(ピークの窓の中の値)を、1 本につないだ配列のまま足し込む numba のループ。

パターン計算は反射ごとの寄与を「平らな配列 + 反射ごとの開始位置と長さ」で受け取る
(`kaisetsu.profile.fcj_batch.fcj_profile_batch`)。それを反射 1 本ずつ Python で切り出して足すと、
反射の数だけ配列の確保とコピーが起きる。ここの関数は同じ足し算を同じ順序(波長 → 反射 → 点)で
行うので、結果は Python のループとビットまで同じになる。

内側のループは、窓を切り出してから 0 始まりの添字で回す。`y[a + j] += values[o + j]` のように
添字に足し算がある書き方では、コンパイルされたコードが 1 点ずつの足し算になり(まとめて足す命令に
ならない)、同じ足し算に 2.7 倍の時間がかかる。どちらの書き方でも、点ごとの演算と順序は同じ。
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@nb.njit(cache=True)
def add_windows(
    y: FloatArray, values: FloatArray, offsets: IntArray, starts: IntArray, lengths: IntArray
) -> None:
    """反射 p の寄与 values[offsets[p] : offsets[p] + lengths[p]] を y[starts[p] : ...] に足す。"""
    for p in range(starts.shape[0]):
        n = lengths[p]
        if n > 0:
            ys = y[starts[p] : starts[p] + n]
            vs = values[offsets[p] : offsets[p] + n]
            for j in range(n):
                ys[j] += vs[j]


@nb.njit(cache=True)
def merge_windows(
    flat: FloatArray,
    flat_offsets: IntArray,
    union_start: IntArray,
    current_start: IntArray,
    current_stop: IntArray,
    count: IntArray,
    values: FloatArray,
    offsets: IntArray,
    starts: IntArray,
    lengths: IntArray,
) -> None:
    """1 つの波長成分の寄与を、全波長を合わせた寄与 flat に足し込む(波長の順に 1 回ずつ呼ぶ)。

    flat は 0 で初期化してあり、反射 p の分は flat[flat_offsets[p] :] に、点 union_start[p] から
    並ぶ(全波長の窓を覆う範囲)。演算は、反射ごとに配列を作り直していたときと同じにしてある:
    最初の成分はそのまま写し、2 つ目からは「0 の配列に、それまでの和を足し、新しい成分を足す」。
    """
    for p in range(starts.shape[0]):
        n = lengths[p]
        if n <= 0:
            continue
        a = starts[p]
        base = flat_offsets[p] - union_start[p]
        part = values[offsets[p] : offsets[p] + n]
        new = flat[base + a : base + a + n]
        if count[p] == 0:
            for j in range(n):
                new[j] = part[j]
            current_start[p] = a
            current_stop[p] = a + n
        else:
            old = flat[base + current_start[p] : base + current_stop[p]]
            for i in range(old.shape[0]):
                old[i] = 0.0 + old[i]
            for j in range(n):
                new[j] += part[j]
            current_start[p] = min(current_start[p], a)
            current_stop[p] = max(current_stop[p], a + n)
        count[p] += 1


@nb.njit(cache=True)
def assemble_windows(
    dy: FloatArray,
    ratio: FloatArray,
    flat: FloatArray,
    flat_offsets: IntArray,
    window_start: IntArray,
    window_stop: IntArray,
) -> None:
    """dy[窓] += ratio[p] × (反射 p の寄与)を反射の順に(ratio が 0 か有限でない反射は飛ばす)。"""
    for p in range(ratio.shape[0]):
        r = ratio[p]
        if r == 0.0 or not math.isfinite(r):
            continue
        a = window_start[p]
        n = window_stop[p] - a
        if n > 0:
            ds = dy[a : a + n]
            fs = flat[flat_offsets[p] : flat_offsets[p] + n]
            for j in range(n):
                ds[j] += r * fs[j]


@nb.njit(cache=True, nogil=True)
def assemble_columns(
    begin: int,
    end: int,
    n_share: int,
    rows: FloatArray,
    ratio: FloatArray,
    flat: FloatArray,
    flat_offsets: IntArray,
    window_start: IntArray,
    window_stop: IntArray,
) -> None:
    """何本かの列について rows[c][窓] += ratio[c, p] × (反射 p の寄与)を、反射の順にまとめて行う。

    点の範囲を n_share に分けた begin 〜 end − 1 番目だけを計算する(`kaisetsu.threads.run_shares`)。
    どの点にも 1 つの分担だけが反射の順に足すので、列ごとに `assemble_windows` を呼ぶのとビットまで
    同じになる。寄与の配列は列の数だけ読み直さず、1 回だけ読む(大きな配列では読む時間が効く)。
    """
    n_col, nx = rows.shape
    for k in range(begin, end):
        xa, xb = k * nx // n_share, (k + 1) * nx // n_share
        for p in range(window_start.shape[0]):
            lo = max(window_start[p], xa)
            hi = min(window_stop[p], xb)
            if hi <= lo:
                continue
            o = flat_offsets[p] + lo - window_start[p]
            fs = flat[o : o + hi - lo]
            for c in range(n_col):
                r = ratio[c, p]
                if r == 0.0 or not math.isfinite(r):
                    continue
                ds = rows[c, lo:hi]
                for j in range(hi - lo):
                    ds[j] += r * fs[j]
