"""粉末回折の反射リスト生成。

d_min 以上の全ての格子点 hkl を列挙し、ラウエ群で等価なものを 1 つにまとめ(代表 hkl)、
多重度を数え、消滅則で F = 0 となる反射を除く。

代表 hkl は等価反射のうち (h, k, l) を辞書式に比較して最大のもの。
多重度 = |ラウエ群| / |hkl を不変に保つ回転の数|。

出典: Pecharsky & Zavalij, Ch. 2.9 (多重度), Giacovazzo Ch. 3 (消滅則)
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.lattice import Lattice
from kaisetsu.crystal.spacegroup import SpaceGroup
from kaisetsu.errors import PatternSizeError
from kaisetsu.i18n import tr

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

#: hkl の候補(全格子点 (2h+1)(2k+1)(2l+1))の上限。格子定数が発散したときに
#: メモリを使い尽くす前に止める(2e7 で int64 の格子が 480 MB)
MAX_HKL_CANDIDATES = 20_000_000
BoolArray = npt.NDArray[np.bool_]

#: 候補がこの数以下なら、箱の中の代表の反射と多重度を覚えておいて使い回す(`_box_representatives`)。
#: 精密化では同じ空間群・同じ箱で何千回も頼まれる。これより大きい箱では、先に d の範囲で絞ってから
#: 代表を選ぶ(箱全体で選ぶと作業用の配列が大きくなる)
CANDIDATE_CACHE_MAX_BOX = 2_000_000
#: 覚えておく箱の数と、行数の合計の上限(1 行 32 バイト)。古いものから捨てる
_BOX_CACHE_ENTRIES = 64
_BOX_CACHE_ROWS = 4_000_000
#: 鍵は (空間群の操作の中身, hmax, kmax, lmax, 消滅する反射も含めるか, 磁気反射を残すか)
_BoxKey = tuple[bytes, int, int, int, bool, bool]
_box_cache: OrderedDict[_BoxKey, tuple[IntArray, IntArray]] = OrderedDict()
_box_cache_lock = threading.Lock()


@dataclass(frozen=True)
class ReflectionList:
    """独立反射のリスト(d の降順)。"""

    hkl: IntArray
    d: FloatArray
    multiplicity: IntArray
    #: 変調構造の衛星反射の次数 m(散乱ベクトルは hkl + m q。主反射は 0)。変調構造でなければ None
    satellite: IntArray | None = None

    def __post_init__(self) -> None:
        n = len(self.hkl)
        if self.d.shape != (n,) or self.multiplicity.shape != (n,):
            raise ValueError(tr("hkl, d, multiplicity の長さが一致しません"))
        if self.satellite is not None and self.satellite.shape != (n,):
            raise ValueError(tr("hkl, d, multiplicity の長さが一致しません"))

    def __len__(self) -> int:
        return len(self.hkl)

    @property
    def h(self) -> IntArray:
        return self.hkl[:, 0]

    @property
    def k(self) -> IntArray:
        return self.hkl[:, 1]

    @property
    def l(self) -> IntArray:
        return self.hkl[:, 2]

    def two_theta(self, wavelength: float) -> FloatArray:
        """2θ [deg]。到達不能な反射は NaN。"""
        s = wavelength / (2.0 * self.d)
        with np.errstate(invalid="ignore"):
            return np.asarray(np.degrees(2.0 * np.arcsin(np.where(s <= 1.0, s, np.nan))))

    def subset(self, mask: npt.ArrayLike) -> ReflectionList:
        m = np.asarray(mask)
        return ReflectionList(self.hkl[m], self.d[m], self.multiplicity[m])

    def index_of(self, h: int, k: int, l: int) -> int:
        """格納されている代表 hkl と完全に一致する行の添字。無ければ -1。

        等価な別の hkl は見つからない。代表に写してから探すには `canonical_hkl` を使う。
        """
        match = np.where(np.all(self.hkl == np.array([h, k, l]), axis=1))[0]
        return int(match[0]) if len(match) else -1

    def __repr__(self) -> str:
        if len(self) == 0:
            return "ReflectionList(empty)"
        return f"ReflectionList(n={len(self)}, d={self.d.max():.4f}..{self.d.min():.4f} Å)"


def _hkl_key(hkl: IntArray, base: int, offset: int) -> IntArray:
    """(h, k, l) を辞書式順序を保つ整数に符号化する。"""
    return (hkl[:, 0] + offset) * base * base + (hkl[:, 1] + offset) * base + (hkl[:, 2] + offset)


def canonical_hkl(spacegroup: SpaceGroup, hkl: npt.ArrayLike) -> IntArray:
    """各 hkl をラウエ群における代表 hkl((h,k,l) 辞書式最大)に写す。"""
    h = np.atleast_2d(np.asarray(hkl, dtype=np.int64))
    # 位取りは回転像も含めた最大の成分で決める(六方晶の h + k などは入力の最大を超えるので、
    # 入力だけで決めると桁が繰り上がって順序が狂う。DeepSeek レビュー 2026-10-17 #2)
    images = [h @ rot for rot in spacegroup.laue_rotations]
    hmax = max((int(np.abs(im).max()) for im in images if im.size), default=0)
    base = 2 * hmax + 1
    best = h.copy()
    best_key = _hkl_key(h, base, hmax)
    for hr in images:
        key = _hkl_key(hr, base, hmax)
        better = key > best_key
        best[better] = hr[better]
        best_key = np.where(better, key, best_key)
    return best


def generate_reflections(
    lattice: Lattice,
    spacegroup: SpaceGroup,
    d_min: float,
    d_max: float = math.inf,
    include_absent: bool = False,
    max_candidates: int = MAX_HKL_CANDIDATES,
    magnetic: bool = False,
) -> ReflectionList:
    """d_min ≤ d ≤ d_max の独立反射を生成する。

    Args:
        lattice: 格子
        spacegroup: 空間群
        d_min: 最小面間隔 [Å]
        d_max: 最大面間隔 [Å](既定は無限大)
        include_absent: 真なら消滅則で消える反射も含める(Le Bail 等で使うことは無いが検証用)
        max_candidates: hkl の候補の上限。超えたら `PatternSizeError`(格子定数の発散)
        magnetic: 真なら磁気反射も残す(核の消滅則ではなく、磁気の格子の中心化による消滅だけで
            落とす。`SpaceGroup.is_absent_magnetic`)。中性子で磁気モーメントのある構造に使う
    """
    if d_min <= 0:
        raise ValueError(tr("d_min は正でなければなりません: {d_min}", d_min=d_min))
    # |h| ≤ a/d_min(h = a·s, |s| = 1/d のコーシー・シュワルツ)。採否の判定(下の keep)と
    # 同じ相対誤差を見込む(a/d_min がちょうど整数のとき端の反射が候補から落ちないように)
    hmax = math.floor(lattice.a / d_min * (1.0 + 1e-12))
    kmax = math.floor(lattice.b / d_min * (1.0 + 1e-12))
    lmax = math.floor(lattice.c / d_min * (1.0 + 1e-12))
    n_cand = (2 * hmax + 1) * (2 * kmax + 1) * (2 * lmax + 1)
    if n_cand > max_candidates:
        raise PatternSizeError(
            tr(
                "hkl の候補が {n:.2e} 個になり上限 {limit:.1e} 個を超えました"
                "(a, b, c = {a:.2f}, {b:.2f}, {c:.2f} Å、"
                "d_min = {d_min:.3f} Å)。格子定数が発散しているか、データ範囲に対して"
                "格子が大きすぎます。格子定数を確かめるか、2θ(d_min)の範囲を狭めてください",
                n=n_cand,
                limit=max_candidates,
                a=lattice.a,
                b=lattice.b,
                c=lattice.c,
                d_min=d_min,
            )
        )
    empty = ReflectionList(
        np.zeros((0, 3), dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64)
    )
    m = max(hmax, kmax, lmax)
    limit_min = 1.0 / d_min**2 * (1.0 + 1e-12)
    limit_max = 1.0 / d_max**2 * (1.0 - 1e-12) if math.isfinite(d_max) else None
    if n_cand <= CANDIDATE_CACHE_MAX_BOX:
        # 代表の反射と多重度は空間群と候補の箱だけで決まるので覚えておき、格子定数で変わる
        # d の範囲の判定だけをやり直す。判定は行ごとに独立なので、絞る順番を入れ替えても
        # 残る反射とその並びは変わらない
        cand, cand_mult = _box_representatives(
            spacegroup, hmax, kmax, lmax, include_absent, magnetic
        )
        inv_d2 = lattice.inverse_d_squared(cand)
        keep = inv_d2 <= limit_min
        if limit_max is not None:
            keep &= inv_d2 >= limit_max
        hkl = cand[keep]
        mult = cand_mult[keep]
        if len(hkl) == 0:
            return empty
    else:
        grid = _box_points(hmax, kmax, lmax)
        inv_d2 = lattice.inverse_d_squared(grid)
        keep = inv_d2 <= limit_min
        if limit_max is not None:
            keep &= inv_d2 >= limit_max
        hkl_all = grid[keep]
        if len(hkl_all) == 0:
            return empty
        hkl, mult = _representatives(hkl_all, spacegroup, m, include_absent, magnetic)

    d = lattice.d_spacing(hkl)
    order = np.lexsort((-hkl[:, 2], -hkl[:, 1], -hkl[:, 0], -d))
    return ReflectionList(hkl[order], d[order], mult[order].astype(np.int64))


def _box_points(hmax: int, kmax: int, lmax: int) -> IntArray:
    """|h| ≤ hmax、|k| ≤ kmax、|l| ≤ lmax の格子点(000 を除く)。"""
    hr = np.arange(-hmax, hmax + 1, dtype=np.int64)
    kr = np.arange(-kmax, kmax + 1, dtype=np.int64)
    lr = np.arange(-lmax, lmax + 1, dtype=np.int64)
    grid = np.stack(np.meshgrid(hr, kr, lr, indexing="ij"), axis=-1).reshape(-1, 3)
    return np.asarray(grid[np.any(grid != 0, axis=1)], dtype=np.int64)


def _representatives(
    points: IntArray, spacegroup: SpaceGroup, m: int, include_absent: bool, magnetic: bool
) -> tuple[IntArray, IntArray]:
    """格子点の集まりから、代表の反射(消滅則で消えるものを除く)と多重度を取り出す。

    m は位取りに使う指数の上限(候補の箱の max(hmax, kmax, lmax))。どの判定も行ごとに独立で、
    ほかの行に何があるかによらない。
    """
    base = 2 * m + 1
    own_key = _hkl_key(points, base, m)
    best_key = own_key.copy()
    stabilizer = np.zeros(len(points), dtype=np.int64)
    laue = spacegroup.laue_rotations
    for rot in laue:
        hr_ = points @ rot
        stabilizer += np.all(hr_ == points, axis=1)
        np.maximum(best_key, _hkl_key(hr_, base, m), out=best_key)
    is_rep = own_key == best_key
    hkl = points[is_rep]
    mult = len(laue) // stabilizer[is_rep]

    if not include_absent:
        absent = spacegroup.is_absent_magnetic(hkl) if magnetic else spacegroup.is_absent(hkl)
        present = ~absent
        hkl = hkl[present]
        mult = mult[present]
    return hkl, np.asarray(mult, dtype=np.int64)


def _box_representatives(
    spacegroup: SpaceGroup,
    hmax: int,
    kmax: int,
    lmax: int,
    include_absent: bool,
    magnetic: bool,
) -> tuple[IntArray, IntArray]:
    """候補の箱の中の代表の反射と多重度。空間群と箱が同じなら前に求めたものを返す。

    返す配列は書き換えられない(覚えているものそのものなので)。
    """
    key: _BoxKey = (spacegroup.operations_key, hmax, kmax, lmax, include_absent, magnetic)
    with _box_cache_lock:
        hit = _box_cache.get(key)
        if hit is not None:
            _box_cache.move_to_end(key)
    if hit is not None:
        return hit
    hkl, mult = _representatives(
        _box_points(hmax, kmax, lmax), spacegroup, max(hmax, kmax, lmax), include_absent, magnetic
    )
    hkl.flags.writeable = False
    mult.flags.writeable = False
    with _box_cache_lock:
        _box_cache[key] = (hkl, mult)
        rows = sum(len(v[0]) for v in _box_cache.values())
        while len(_box_cache) > 1 and (
            len(_box_cache) > _BOX_CACHE_ENTRIES or rows > _BOX_CACHE_ROWS
        ):
            _, dropped = _box_cache.popitem(last=False)
            rows -= len(dropped[0])
    return hkl, mult
