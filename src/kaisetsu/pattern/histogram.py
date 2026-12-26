"""粉末回折データ(1 ヒストグラム)。"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from kaisetsu.i18n import tr

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

#: 0 カウントの点を「本当に 0 個数えた点」とみなす条件: 両隣の正の値(片側 3 個まで)の中央値が
#: この値より小さい。平均 5 カウントの所で 0 が出る確率は 0.7% なので、まわりがそれより高いのに
#: 0 の点は、測っていない点(検出器の継ぎ目、範囲の外を 0 で埋めたもの)として今までどおり外す
ZERO_COUNT_NEIGHBOUR_MAX = 5.0
#: 0 カウントの点の分散(カウントの 2 乗)。重みは 1/max(y, 1)(TOPAS の既定と同じ)
ZERO_COUNT_VARIANCE = 1.0
#: 0 が続く区間を「測っていない所」とみなす長さ: `ZERO_RUN_MIN` 点以上で、ほかの 0 の並びの
#: いちばん長いもの(+1)の `ZERO_RUN_FACTOR` 倍より長い。数えた結果の 0 の並びの長さは、まわりの
#: 並びと同じ程度になる(平均 μ カウントの所で N 点続く確率は exp(−μN)。平均 2 カウントで
#: 10 点続く確率は 2×10⁻⁹)。範囲の外や検出器の継ぎ目を 0 で埋めた区間だけが、けた違いに長い
ZERO_RUN_MIN = 10
ZERO_RUN_FACTOR = 5.0


def is_count_data(y: npt.ArrayLike) -> bool:
    """強度が 0 以上の整数だけか(規格化や割り算をしていない、数えたままの値)。"""
    v = np.asarray(y, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    return bool(len(v) and np.all(v >= 0.0) and np.all(v == np.rint(v)) and np.any(v > 0.0))


def poisson_weights(y: npt.ArrayLike) -> FloatArray:
    """σ の無い強度から、計数統計の重み 1/σ² を作る。

    正の強度は 1/y。0 以下の点は重み 0(フィットにも R 因子にも使わない)。ただし強度が数えたままの
    整数で、まわりも数カウントしかない所の 0 は、測った結果の 0 なので、分散 1 の点として入れる。
    0 の点を全部外すと、残るのは 1 カウント以上の点だけになり、背景が実際より高く見積もられる
    (平均 0.3 カウントの背景で、0 を外した残りの平均は 1.2)。弱い高角の反射がそのぶん弱く見え、
    変位パラメータが大きい側に偏る(Rowles の最大 100 カウントのデータで、U_iso が基準の 3〜5 倍。
    docs/validation/rowles_qpa.md 8 節)。

    0 を入れる条件を「まわりも数カウント」に限るのは、十分なカウントのあるデータで 0 が並んで
    いるのは測っていない点だから(`ZERO_COUNT_NEIGHBOUR_MAX`)。まわりが数カウントでも、ほかの
    0 の並びよりけた違いに長く 0 が続く区間は、測っていない所を 0 で埋めたものなので外す
    (`_padded_zero_runs`)。
    """
    v = np.asarray(y, dtype=np.float64).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(v > 0, 1.0 / np.maximum(v, 1e-300), 0.0)
    zero = np.flatnonzero(v == 0.0)
    positive = np.flatnonzero(v > 0)
    if not len(zero) or not len(positive) or not is_count_data(v):
        return np.asarray(w, dtype=np.float64)
    # 0 の点ごとに、左右の正の値を 3 個ずつ(端では有るだけ)取って中央値を見る
    at = np.searchsorted(positive, zero)
    pick = at[:, None] + np.arange(-3, 3)[None, :]
    valid = (pick >= 0) & (pick < len(positive))
    near = np.where(valid, v[positive[np.clip(pick, 0, len(positive) - 1)]], np.nan)
    counted = np.nanmedian(near, axis=1) < ZERO_COUNT_NEIGHBOUR_MAX
    w[zero[counted]] = 1.0 / ZERO_COUNT_VARIANCE
    w[_padded_zero_runs(v)] = 0.0
    return np.asarray(w, dtype=np.float64)


def _padded_zero_runs(v: FloatArray) -> BoolArray:
    """0 が続く区間のうち、測っていない所を 0 で埋めたとみなす区間の点を真にした配列。

    0 の並びを長い順に並べ、`ZERO_RUN_MIN` 点以上で、次に長い並び(+1)の `ZERO_RUN_FACTOR` 倍
    より長い所を境にして、それより長い並びを全部、埋めた区間とみなす(範囲の両端と継ぎ目の
    ように、いくつあってもよい)。カウントの少ないデータで、測定範囲の外を 0 で埋めたファイルを
    読むと、その 0 が全部「0 個数えた点」になり、背景がそこへ引き下げられる。
    """
    out = np.zeros(len(v), dtype=bool)
    is_zero = np.concatenate(([False], v == 0.0, [False]))
    edges = np.flatnonzero(np.diff(is_zero.astype(np.int8)))
    starts, stops = edges[0::2], edges[1::2]
    lengths = stops - starts
    if not len(lengths):
        return out
    order = np.argsort(lengths, kind="stable")[::-1]
    ranked = lengths[order].astype(np.float64)
    following = np.append(ranked[1:], 0.0)
    gap = np.flatnonzero((ranked >= ZERO_RUN_MIN) & (ranked > ZERO_RUN_FACTOR * (following + 1.0)))
    if len(gap):
        for j in order[: gap[-1] + 1]:
            out[starts[j] : stops[j]] = True
    return out


@dataclass
class PowderData:
    """観測パターン。

    Attributes:
        x: 2θ [deg] か、TOF のデータでは飛行時間 [μs](昇順)
        y: 強度(カウント)
        weight: 最小二乗の重み 1/σ^2。σ 不明なら計数統計(`poisson_weights`)を仮定する。
        name: 表示名
        metadata: 読み込み元の情報
    """

    x: FloatArray
    y: FloatArray
    weight: FloatArray | None = None
    name: str = ""
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float64).ravel()
        self.y = np.asarray(self.y, dtype=np.float64).ravel()
        if self.x.shape != self.y.shape:
            raise ValueError(tr("x と y の長さが一致しません"))
        if len(self.x) < 2:
            raise ValueError(tr("データ点が少なすぎます"))
        if not np.all(np.isfinite(self.x)):
            # NaN は比較が全部偽になるので、下の単調増加の検査を素通りする
            raise ValueError(tr("x(2θ)に数値でない値(NaN / inf)があります"))
        if np.any(np.diff(self.x) <= 0):
            raise ValueError(tr("x(2θ)は単調増加でなければなりません"))
        if self.weight is None:
            self.weight = poisson_weights(self.y)
        else:
            self.weight = np.asarray(self.weight, dtype=np.float64).ravel()
            if self.weight.shape != self.x.shape:
                raise ValueError(tr("weight の長さが x と一致しません"))
        # 数値でない強度・重み(2 次元検出器の積分でマスクされた点の NaN など)は、重み 0 にして
        # フィットにも R 因子にも使わない。そのまま通すと χ² も Rwp も NaN になる(レビュー
        # 2026-12-12 GM-13 / IO-7)。強度は 0 に置き換え、何点あったかを metadata に残す
        bad = ~np.isfinite(self.y) | ~np.isfinite(self.weight) | (self.weight < 0)
        if bad.any():
            self.y = np.where(np.isfinite(self.y), self.y, 0.0)
            self.weight = np.where(bad, 0.0, self.weight)
            self.metadata["n_nonfinite"] = int(np.count_nonzero(bad))

    def __len__(self) -> int:
        return len(self.x)

    @property
    def sigma(self) -> FloatArray:
        """標準偏差 σ(重み 0 の点は inf)。"""
        assert self.weight is not None
        with np.errstate(divide="ignore"):
            return np.asarray(np.where(self.weight > 0, 1.0 / np.sqrt(self.weight), np.inf))

    @property
    def step(self) -> float:
        """平均ステップ幅(x と同じ単位。2θ なら deg、TOF なら μs)。"""
        return float((self.x[-1] - self.x[0]) / (len(self.x) - 1))

    def mask_range(self, x_min: float | None = None, x_max: float | None = None) -> BoolArray:
        m = np.ones(len(self.x), dtype=bool)
        if x_min is not None:
            m &= self.x >= x_min
        if x_max is not None:
            m &= self.x <= x_max
        return m

    def cropped(self, x_min: float | None = None, x_max: float | None = None) -> PowderData:
        m = self.mask_range(x_min, x_max)
        assert self.weight is not None
        return PowderData(self.x[m], self.y[m], self.weight[m], self.name, dict(self.metadata))
