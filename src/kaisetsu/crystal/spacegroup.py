"""空間群と対称操作。

対称操作のテーブルは gemmi(MPL-2.0)から取得し、等価位置・多重度・消滅則・
ラウエ等価反射・サイト対称の計算はこのモジュールで NumPy により行う。

出典:
    - International Tables for Crystallography Vol. A(空間群表)
    - Giacovazzo, *Fundamentals of Crystallography*, Ch. 1(対称操作)、Ch. 3(消滅則)
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property

import gemmi
import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.lattice import CrystalSystem, Lattice
from kaisetsu.i18n import tr

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_DEN = float(gemmi.Op.DEN)  # gemmi は回転・並進を 1/24 単位の整数で持つ

#: 格子を与えないときの、同じ位置とみなす分率座標の許容差(成分ごと)
FRACTIONAL_TOL = 1e-4
#: 格子を与えたときの、同じ位置とみなす直交座標の距離の許容差 [Å]。
#: 3 桁に丸めた (0.333, 0.667, z) は 1/3, 2/3 から 0.002 Å 程度(a ≈ 3 Å)しか離れていない。
DISTANCE_TOL = 0.01

#: `SpaceGroup.equivalent_positions` の結果を覚えておく数(古いものから捨てる)。1 件は等価位置の
#: 数 × 32 バイトと鍵で、192 個の一般位置でも 6 kB ほど
_POSITION_CACHE_SIZE = 8192
#: 鍵は (操作の中身, 座標のバイト列, 許容差, 格子定数)。どれも 1 ビットまで同じときだけ当たる
_PositionKey = tuple[
    bytes, bytes, float | None, tuple[float, float, float, float, float, float] | None
]
_position_cache: OrderedDict[_PositionKey, tuple[FloatArray, IntArray]] = OrderedDict()
#: 格子だけが違う呼び出しのために覚えておくもの。鍵は (操作の中身, 座標のバイト列, 許容差)、
#: 値は (等価位置, 操作の添字, 残した像と全部の像との差, その「重なる」の判定)。
#: 1 件は 等価位置の数 × 操作の数 × 25 バイト(4a と 192 個の操作で 19 kB)
_SiteKey = tuple[bytes, bytes, float | None]
_SiteGrouping = tuple[FloatArray, IntArray, FloatArray, BoolArray]
_site_cache: OrderedDict[_SiteKey, _SiteGrouping] = OrderedDict()
_SITE_CACHE_SIZE = 4096
#: 覚えておく差と判定の合計の上限と、1 件の上限 [バイト]。古いものから捨てる
_SITE_CACHE_BYTES = 64_000_000
_SITE_CACHE_ENTRY_BYTES = 2_000_000
_site_cache_bytes = 0
_position_cache_lock = threading.Lock()


#: `SpaceGroup.laue_orbits` の結果。鍵は (操作の中身, 反射の一覧)。反射の一覧が同じ間は使い回す
_LAUE_ORBIT_CACHE_SIZE = 16
_LaueOrbits = tuple[tuple[IntArray, FloatArray], ...]
_laue_orbit_cache: OrderedDict[tuple[bytes, bytes], _LaueOrbits] = OrderedDict()


def _remember_grouping(
    key: _SiteKey,
    positions: FloatArray,
    index: IntArray,
    differences: FloatArray,
    close_rows: BoolArray,
) -> None:
    """等価位置を選んだときの差と判定を覚える(`SpaceGroup.equivalent_positions`)。"""
    global _site_cache_bytes
    size = differences.nbytes + close_rows.nbytes
    if size > _SITE_CACHE_ENTRY_BYTES:
        return
    with _position_cache_lock:
        old = _site_cache.pop(key, None)
        if old is not None:
            _site_cache_bytes -= old[2].nbytes + old[3].nbytes
        _site_cache[key] = (positions, index, differences, close_rows)
        _site_cache_bytes += size
        while len(_site_cache) > 1 and (
            len(_site_cache) > _SITE_CACHE_SIZE or _site_cache_bytes > _SITE_CACHE_BYTES
        ):
            _, dropped = _site_cache.popitem(last=False)
            _site_cache_bytes -= dropped[2].nbytes + dropped[3].nbytes


def forget_equivalent_positions() -> None:
    """`SpaceGroup.equivalent_positions` と `laue_orbits` が覚えている結果を全部捨てる。

    覚えていてもいなくても返る値は同じ。メモリを空けたいときと、テストで両方の経路を比べる
    ときに使う。
    """
    global _site_cache_bytes
    with _position_cache_lock:
        _position_cache.clear()
        _site_cache.clear()
        _laue_orbit_cache.clear()
        _site_cache_bytes = 0


@dataclass(frozen=True, eq=False)
class SymOp:
    """対称操作 x' = R x + t(分率座標に作用)。

    time_reversal は磁気空間群の時間反転(+1 か −1)。磁気モーメントだけに効き、原子の位置と
    変位パラメータには関係しない。等しいかどうかの判定にも入れない(R と t だけで比べる)。
    """

    rot: IntArray
    trans: FloatArray
    time_reversal: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "rot", np.asarray(self.rot, dtype=np.int64).reshape(3, 3))
        object.__setattr__(self, "trans", np.asarray(self.trans, dtype=np.float64).reshape(3))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SymOp):
            return NotImplemented
        dt = self.trans - other.trans
        dt -= np.round(dt)
        return bool(np.array_equal(self.rot, other.rot) and np.all(np.abs(dt) < 1e-9))

    def __hash__(self) -> int:
        # 並進は入れない。等しいかどうかは差が 1e-9 未満かで決めるので、値を丸めて使うと、丸めの
        # 境目や 0 と 1 をまたぐ所で、等しい操作のハッシュが食い違う。同じ回転の操作は格子中心化の
        # 分(4 つまで)しか無いので、集合や辞書の速さには響かない
        return hash(self.rot.tobytes())

    @classmethod
    def from_gemmi(cls, op: gemmi.Op) -> SymOp:
        rot = np.asarray(op.rot, dtype=np.float64) / _DEN
        if not np.allclose(rot, np.round(rot)):
            raise ValueError(tr("整数でない回転行列は扱えません: {triplet}", triplet=op.triplet()))
        return cls(np.round(rot).astype(np.int64), np.asarray(op.tran, dtype=np.float64) / _DEN)

    @classmethod
    def from_triplet(cls, triplet: str) -> SymOp:
        """'x,1/2-y,z' 形式の文字列から構築する。"""
        return cls.from_gemmi(gemmi.Op(triplet))

    def to_gemmi(self) -> gemmi.Op:
        op = gemmi.Op()
        op.rot = [[int(v * _DEN) for v in row] for row in self.rot]
        op.tran = [round(v * _DEN) for v in self.trans]
        return op

    @property
    def triplet(self) -> str:
        """'x,-y+1/2,z' 形式の表記。"""
        return self.to_gemmi().triplet()

    def apply(self, xyz: npt.ArrayLike) -> FloatArray:
        """分率座標 (..., 3) に作用させる。"""
        x = np.asarray(xyz, dtype=np.float64)
        return np.asarray(x @ self.rot.T + self.trans)

    def apply_to_hkl(self, hkl: npt.ArrayLike) -> IntArray:
        """反射指数 (..., 3) に作用させる(h' = h R)。"""
        h = np.asarray(hkl, dtype=np.int64)
        return np.asarray(h @ self.rot)

    def transform_moment(self, moment: npt.ArrayLike) -> FloatArray:
        """磁気モーメントを変換する: M' = θ det(R) R M。

        M は格子ベクトルを基底にした成分(m = Σ M_i a_i)。モーメントは軸性ベクトルなので、
        反転や鏡映のような非固有回転(det R = −1)では符号が変わる。θ は時間反転。
        出典: D. B. Litvin, Magnetic Group Tables(IUCr, 2013)1 章。
        """
        det = round(float(np.linalg.det(self.rot)))
        m = np.asarray(moment, dtype=np.float64)
        return np.asarray(self.time_reversal * det * (m @ self.rot.T))

    def transform_uij(self, u: FloatArray) -> FloatArray:
        """異方性変位テンソル U^{ij}(3x3, 反変成分)を変換する: U' = R U R^T。"""
        return np.asarray(self.rot @ u @ self.rot.T)

    def __repr__(self) -> str:
        return f"SymOp({self.triplet!r})"


class SpaceGroup:
    """空間群。

    `operations` には格子中心化を含む全ての対称操作(一般位置の数と同じ)が入る。
    """

    def __init__(self, ops: gemmi.GroupOps, sg: gemmi.SpaceGroup | None = None) -> None:
        self._gemmi_ops = ops
        # gemmi の型スタブは None を返さないことになっているが、表に無い操作の組では None
        self._gemmi_sg: gemmi.SpaceGroup | None = (
            sg if sg is not None else gemmi.find_spacegroup_by_ops(ops)
        )
        self._ops: tuple[SymOp, ...] = tuple(SymOp.from_gemmi(op) for op in ops)
        if not self._ops:
            raise ValueError(tr("対称操作が 1 つもありません"))
        #: 磁気空間群の名前(magCIF の BNS 記号など。磁気でなければ空)
        self.magnetic_name = ""

    # ------------------------------------------------------------------
    # 構築
    # ------------------------------------------------------------------
    @classmethod
    def from_symbol(cls, symbol: str) -> SpaceGroup:
        """Hermann-Mauguin 記号(例 'P n m a', 'Pnma', 'Fd-3m', 'R -3 c:H')から構築する。"""
        sg = gemmi.find_spacegroup_by_name(symbol)
        if sg is None:
            raise ValueError(
                tr(
                    "空間群記号を解釈できません: {symbol!r}。"
                    "例: 'P n m a', 'Fd-3m', 'P 63/m m c', 'R -3 c:H'",
                    symbol=symbol,
                )
            )
        return cls(sg.operations(), sg)

    @classmethod
    def from_number(cls, number: int) -> SpaceGroup:
        """国際番号(1-230)から構築する。設定は gemmi の既定(通常は標準設定)。"""
        sg = gemmi.find_spacegroup_by_number(number)
        if sg is None:
            raise ValueError(tr("空間群番号は 1〜230 で指定してください: {number}", number=number))
        return cls(sg.operations(), sg)

    @classmethod
    def from_symops(cls, triplets: Iterable[str]) -> SpaceGroup:
        """CIF の _space_group_symop_operation_xyz のリストから構築する。

        生成元だけが与えられた場合は群を閉じて補完する。
        """
        ops = gemmi.GroupOps([gemmi.Op(t) for t in triplets])
        ops.add_missing_elements()
        return cls(ops)

    @classmethod
    def from_gemmi(cls, sg: gemmi.SpaceGroup) -> SpaceGroup:
        return cls(sg.operations(), sg)

    @classmethod
    def from_magnetic_symops(
        cls, operations: Iterable[str], centerings: Iterable[str] = (), name: str = ""
    ) -> SpaceGroup:
        """magCIF の磁気対称操作("x,y,z,+1"、"-x,y+1/2,-z,-1" など)から構築する。

        4 つ目の項が時間反転(+1 / −1)。centerings は中心化の並進(反並進は −1 を付けて書く。
        `_space_group_symop_magn_centering.xyz`)で、operations の各操作と掛け合わせる。
        原子の位置には時間反転を無視した操作が効くので、反並進のある群(BNS の IV 型)では、
        磁気の単位胞が核の単位胞の何倍かになっている。

        時間反転だけの操作(1′)を含む群(常磁性の灰色群)は、モーメントが 0 になるので扱わない。
        """

        def parse(text: str) -> tuple[SymOp, int]:
            parts = [p.strip() for p in str(text).split(",")]
            try:
                if len(parts) < 4:
                    raise ValueError(text)
                theta = int(float(parts[3]))
                if theta not in (1, -1):
                    raise ValueError(text)
                return SymOp.from_triplet(",".join(parts[:3])), theta
            except (ValueError, RuntimeError):
                raise ValueError(
                    tr(
                        "磁気対称操作を解釈できません: {text!r}"
                        "('x,y,z,+1' のように、4 つ目に時間反転の +1 か -1 を書きます)",
                        text=text,
                    )
                ) from None

        base = [parse(t) for t in operations]
        cens = [parse(t) for t in centerings] or [(SymOp.from_triplet("x,y,z"), 1)]
        if not base:
            raise ValueError(tr("対称操作が 1 つもありません"))
        known: dict[tuple[bytes, tuple[int, ...]], int] = {}
        listed: list[SymOp] = []
        for cen, cen_theta in cens:
            if not np.array_equal(cen.rot, np.eye(3, dtype=np.int64)):
                raise ValueError(
                    tr("中心化の操作は並進だけにしてください: {triplet}", triplet=cen.triplet)
                )
            for op, theta in base:
                full = SymOp(op.rot, (op.trans + cen.trans) % 1.0)
                key = _op_key(full)
                if known.setdefault(key, theta * cen_theta) != theta * cen_theta:
                    raise ValueError(_gray_group_error())
                listed.append(full)
        ops = gemmi.GroupOps([op.to_gemmi() for op in listed])
        ops.add_missing_elements()
        sg = cls(ops)
        sg._assign_time_reversals(known)
        sg.magnetic_name = str(name)
        return sg

    def _assign_time_reversals(self, known: dict[tuple[bytes, tuple[int, ...]], int]) -> None:
        """操作ごとの時間反転を割り当てる。書かれていない操作は、書かれた操作の積から決める。"""
        table = dict(known)
        by_key = {_op_key(op): op for op in self._ops}
        missing = [k for k in by_key if k not in table]
        while missing:
            before = len(table)
            items = [(by_key[k], t) for k, t in table.items() if k in by_key]
            for a, ta in items:
                for b, tb in items:
                    c = SymOp(a.rot @ b.rot, (a.rot @ b.trans + a.trans) % 1.0)
                    key = _op_key(c)
                    if table.setdefault(key, ta * tb) != ta * tb:
                        raise ValueError(_gray_group_error())
            missing = [k for k in by_key if k not in table]
            if len(table) == before and missing:
                raise ValueError(tr("磁気対称操作から群を閉じられません(操作が足りません)"))
        self._ops = tuple(SymOp(op.rot, op.trans, table[_op_key(op)]) for op in self._ops)
        self.__dict__.pop("time_reversals", None)
        self.__dict__.pop("operations_key", None)
        # 積どうしが食い違わないか(θ が群の準同型になっているか)。全部の組 a·b を配列でまとめて
        # 作り、積の操作の θ が θ_a θ_b になっているかを見る(F 格子の立方晶は 192 × 192 組)
        rots, trans, theta = self.rotations, self.translations, self.time_reversals
        codes = _op_codes(rots, trans)
        order = np.argsort(codes)
        prod_rot = np.einsum("aij,bjk->abik", rots, rots).reshape(-1, 3, 3)
        prod_trans = (np.einsum("aij,bj->abi", rots, trans) + trans[:, None, :]).reshape(-1, 3)
        prod_codes = _op_codes(prod_rot, prod_trans)
        pos = np.clip(np.searchsorted(codes[order], prod_codes), 0, len(codes) - 1)
        if not np.array_equal(codes[order][pos], prod_codes):
            raise ValueError(tr("磁気対称操作から群を閉じられません(操作が足りません)"))
        if not np.array_equal(theta[order][pos], np.outer(theta, theta).ravel()):
            raise ValueError(_gray_group_error())

    # ------------------------------------------------------------------
    # 基本情報
    # ------------------------------------------------------------------
    @property
    def gemmi_spacegroup(self) -> gemmi.SpaceGroup | None:
        return self._gemmi_sg

    @property
    def number(self) -> int:
        """国際番号。表にない操作集合の場合は 0。"""
        return int(self._gemmi_sg.number) if self._gemmi_sg is not None else 0

    @property
    def symbol(self) -> str:
        """Hermann-Mauguin 記号(設定記号付き、例 'F d -3 m:1')。"""
        return str(self._gemmi_sg.xhm()) if self._gemmi_sg is not None else "?"

    @property
    def hm(self) -> str:
        return str(self._gemmi_sg.hm) if self._gemmi_sg is not None else "?"

    @property
    def hall(self) -> str:
        return str(self._gemmi_sg.hall) if self._gemmi_sg is not None else "?"

    @property
    def crystal_system(self) -> CrystalSystem:
        """晶系。gemmi の表に無い操作の組(B 2/m、原点をずらした P -1 など)では回転部から決める。"""
        if self._gemmi_sg is None:
            return self._crystal_system_from_rotations()
        return CrystalSystem(self._gemmi_sg.crystal_system_str())

    def _crystal_system_from_rotations(self) -> CrystalSystem:
        """ラウエ群の固有回転の位数(トレース)から晶系を決める。

        固有回転(det = +1)のトレースは位数 1, 2, 3, 4, 6 でそれぞれ 3, −1, 0, 1, 2。
        6 回軸があれば六方晶、3 回回転が 8 個(4 本の 3 回軸)なら立方晶、3 回軸があれば三方晶、
        4 回軸があれば正方晶、2 回軸が 3 本なら直方晶、1 本なら単斜晶、無ければ三斜晶
        (International Tables Vol. A, Section 2.1.2 の晶系の定義)。
        """
        rots = self.laue_rotations
        det = np.round(np.linalg.det(rots)).astype(np.int64)
        traces = np.trace(rots[det > 0], axis1=1, axis2=2)
        n6 = int(np.sum(traces == 2))
        n4 = int(np.sum(traces == 1))
        n3 = int(np.sum(traces == 0))
        n2 = int(np.sum(traces == -1))
        if n6:
            return CrystalSystem.HEXAGONAL
        if n3 >= 8:
            return CrystalSystem.CUBIC
        if n3:
            return CrystalSystem.TRIGONAL
        if n4:
            return CrystalSystem.TETRAGONAL
        if n2 >= 3:
            return CrystalSystem.ORTHORHOMBIC
        if n2:
            return CrystalSystem.MONOCLINIC
        return CrystalSystem.TRICLINIC

    def monoclinic_unique_axis(self) -> str:
        """単斜晶の unique 軸('a'、'b'、'c')。

        gemmi で群が特定できればそれ、できなければ 2 回軸(固有回転でトレース −1)の向きから
        決める。以前は群が特定できないと b と決め打ちし、c unique の設定で γ の代わりに β を
        動かしていた(レビュー 2026-12-12 CR-12)。
        """
        gsg = self._gemmi_sg
        if gsg is not None:
            try:
                ax = str(gsg.monoclinic_unique_axis())
            except Exception:
                ax = ""
            if ax in ("a", "b", "c"):
                return ax
        for r in self.laue_rotations:
            if round(float(np.linalg.det(r))) > 0 and round(float(np.trace(r))) == -1:
                d = np.round(np.diag(r)).astype(np.int64)
                if int(np.count_nonzero(d == 1)) == 1:
                    return "abc"[int(np.argmax(d))]
        return "b"

    @property
    def laue_class(self) -> str:
        if self._gemmi_sg is None:
            raise ValueError(tr("既知の空間群に対応しない対称操作のためラウエ群を決められません"))
        return str(self._gemmi_sg.laue_str())

    @property
    def point_group(self) -> str:
        if self._gemmi_sg is None:
            raise ValueError(tr("既知の空間群に対応しない対称操作のため点群を決められません"))
        return str(self._gemmi_sg.point_group_hm())

    @property
    def centering(self) -> str:
        """格子中心化の記号(P, A, B, C, I, F, R, H)。"""
        return str(self._gemmi_ops.find_centering())

    @property
    def is_centrosymmetric(self) -> bool:
        return bool(self._gemmi_ops.is_centrosymmetric())

    @property
    def operations(self) -> tuple[SymOp, ...]:
        """全対称操作(中心化を含む)。"""
        return self._ops

    @property
    def n_operations(self) -> int:
        return len(self._ops)

    @cached_property
    def rotations(self) -> IntArray:
        """全操作の回転部 (N, 3, 3)。"""
        return np.stack([op.rot for op in self._ops])

    @cached_property
    def translations(self) -> FloatArray:
        """全操作の並進部 (N, 3)。"""
        return np.stack([op.trans for op in self._ops])

    @cached_property
    def time_reversals(self) -> IntArray:
        """全操作の時間反転 (N,)。磁気空間群でなければ全部 +1。"""
        return np.array([op.time_reversal for op in self._ops], dtype=np.int64)

    @cached_property
    def operations_key(self) -> bytes:
        """操作の中身(回転・並進・時間反転)をそのまま並べたバイト列。

        操作の並びが 1 ビットまで同じ空間群どうしでだけ等しくなる。空間群だけで決まる計算の結果
        (等価位置、反射の候補)を覚えておくときの鍵に使う。
        """
        return (
            self.rotations.tobytes() + self.translations.tobytes() + self.time_reversals.tobytes()
        )

    @cached_property
    def polar_axes(self) -> tuple[int, ...]:
        """原点が対称性で決まらない軸(0 = a、1 = b、2 = c)。

        全部の操作の回転部分が軸の向きを変えない(R e_i = e_i)とき、全部の原子をその軸に沿って
        同じだけずらしても同じ構造になる(極性の空間群。P1 は 3 軸とも、Pm は鏡映面内の 2 軸、
        P2₁ は b 軸、P6₃mc・P4mm・R3c(六方軸)は c 軸)。その軸の座標は原子どうしの差だけが
        決まるので、精密化ではどれか 1 つを固定する。

        軸に沿わない極性の向き(菱面体軸で書いた R3 の [111])は含めない。
        出典: International Tables for Crystallography A (2016) 1.6.2 節(極性の点群)、
        8 章の各空間群の "origin" の記述。
        """
        eye = np.eye(3, dtype=np.int64)
        return tuple(
            i for i in range(3) if all(np.array_equal(op.rot[:, i], eye[:, i]) for op in self._ops)
        )

    @property
    def has_time_reversal(self) -> bool:
        """時間反転を伴う操作(θ = −1)があるか。"""
        return bool(np.any(self.time_reversals < 0))

    @cached_property
    def laue_rotations(self) -> IntArray:
        """ラウエ群(点群 + 反転)の相異なる回転行列 (M, 3, 3)。反射の等価性判定に使う。"""
        rots = np.concatenate([self.rotations, -self.rotations])
        uniq = np.unique(rots.reshape(len(rots), 9), axis=0)
        return uniq.reshape(-1, 3, 3)

    # ------------------------------------------------------------------
    # 反射に関する操作
    # ------------------------------------------------------------------
    def is_absent(self, hkl: npt.ArrayLike) -> BoolArray:
        """消滅則により F(hkl) = 0 となる反射を判定する(ベクトル化)。

        操作 (R, t) について h R = h かつ h·t が整数でないなら消滅
        (Giacovazzo 3.3 節)。中心化による消滅もこの判定に含まれる。
        """
        h = np.atleast_2d(np.asarray(hkl, dtype=np.int64))
        absent = np.zeros(len(h), dtype=bool)
        for rot, trans in zip(self.rotations, self.translations, strict=True):
            same = np.all(h @ rot == h, axis=1)
            if not same.any():
                continue
            phase = h @ trans
            frac = np.abs(phase - np.round(phase))
            absent |= same & (frac > 1e-6)
        return absent

    def is_absent_magnetic(self, hkl: npt.ArrayLike) -> BoolArray:
        """磁気構造の反射の一覧から落としてよい反射(核も磁気も必ず 0 になるもの)。

        核の消滅則は時間反転を無視した全操作で決まるが、反並進(並進 + 時間反転)で核が消える
        反射は、磁気反射が出る場所である。らせん・映進による磁気の消滅はモーメントの向きに
        よるので、ここでは時間反転を伴わない純粋な並進(磁気の格子の中心化)による消滅だけを
        落とす。残した反射のうち実際に 0 のものは、構造因子の計算で 0 になる。
        """
        h = np.atleast_2d(np.asarray(hkl, dtype=np.int64))
        absent = np.zeros(len(h), dtype=bool)
        eye = np.eye(3, dtype=np.int64)
        for op in self._ops:
            if op.time_reversal != 1 or not np.array_equal(op.rot, eye):
                continue
            phase = h @ op.trans
            absent |= np.abs(phase - np.round(phase)) > 1e-6
        return absent

    def laue_equivalents(self, hkl: npt.ArrayLike) -> IntArray:
        """1 つの hkl に対しラウエ群で等価な反射の集合 (m, 3) を返す(重複なし)。"""
        h = np.asarray(hkl, dtype=np.int64).reshape(3)
        eq = np.einsum("j,mjk->mk", h, self.laue_rotations)
        return np.unique(eq, axis=0)

    def laue_orbits(self, hkl: npt.ArrayLike) -> _LaueOrbits:
        """反射の一覧 (n, 3) のそれぞれについて、ラウエ群で等価な反射の集合。

        等価な反射の数 m が同じものをまとめて、(反射の添字 (k,), 等価な反射 (k, m, 3)) の並びで
        返す。等価な反射の並びは `laue_equivalents` と同じ。値は実数の配列(掛け算にそのまま使う)で、
        書き換えられない(同じ一覧には同じ配列を返す)。
        """
        h = np.atleast_2d(np.asarray(hkl, dtype=np.int64))
        key = (self.operations_key, h.tobytes())
        with _position_cache_lock:
            hit = _laue_orbit_cache.get(key)
            if hit is not None:
                _laue_orbit_cache.move_to_end(key)
                return hit
        eq = np.einsum("nj,mjk->nmk", h, self.laue_rotations)
        # 辞書式の順序を保つ整数にして並べ、同じものを 1 つにする
        off = int(np.abs(eq).max(initial=0))
        base = 2 * off + 1
        code = ((eq[:, :, 0] + off) * base + eq[:, :, 1] + off) * base + eq[:, :, 2] + off
        order = np.argsort(code, axis=1, kind="stable")
        code = np.take_along_axis(code, order, axis=1)
        eq = np.take_along_axis(eq, order[:, :, None], axis=1)
        first = np.ones(code.shape, dtype=bool)
        first[:, 1:] = code[:, 1:] != code[:, :-1]
        count = first.sum(axis=1)
        groups: list[tuple[IntArray, FloatArray]] = []
        for m in np.unique(count):
            idx = np.flatnonzero(count == m)
            members = eq[idx][first[idx]].reshape(len(idx), int(m), 3).astype(np.float64)
            idx.flags.writeable = False
            members.flags.writeable = False
            groups.append((idx, members))
        out = tuple(groups)
        with _position_cache_lock:
            _laue_orbit_cache[key] = out
            while len(_laue_orbit_cache) > _LAUE_ORBIT_CACHE_SIZE:
                _laue_orbit_cache.popitem(last=False)
        return out

    def reflection_multiplicity(self, hkl: npt.ArrayLike) -> int:
        """粉末回折における反射多重度。"""
        return len(self.laue_equivalents(hkl))

    # ------------------------------------------------------------------
    # 原子位置に関する操作
    # ------------------------------------------------------------------
    def equivalent_positions(
        self, xyz: npt.ArrayLike, tol: float | None = None, *, lattice: Lattice | None = None
    ) -> tuple[FloatArray, IntArray]:
        """等価位置の集合と、それぞれを生成した操作の添字を返す。

        Args:
            tol: 同じ位置とみなす許容差。lattice を与えたときは直交座標の距離 [Å]
                (既定 `DISTANCE_TOL` = 0.01 Å)、与えないときは分率座標の成分ごとの差
                (既定 `FRACTIONAL_TOL` = 1e-4)。
            lattice: 格子。与えると距離を Å で評価するので、六方晶の (−y, x−y, z) のように
                成分の誤差が足し合わさる操作でも、丸めた座標(0.333, 0.667)を正しく扱える。

        Returns:
            positions: (m, 3)。単位胞内 [0, 1) に還元した相異なる位置。
            op_index: (m,)。positions[i] = ops[op_index[i]](xyz) となる最初の操作の添字。
        """
        x = np.asarray(xyz, dtype=np.float64).reshape(3)
        # 結果は操作・座標・許容差・格子だけで決まる。精密化では、動いていないサイトについて同じ
        # 計算を何千回も頼まれるので(操作が 192 個の群では 1 回が 3.7 万組の距離)、入力が 1 ビット
        # まで同じなら前の結果を返す
        key: _PositionKey = (
            self.operations_key,
            x.tobytes(),
            tol,
            None
            if lattice is None
            else (lattice.a, lattice.b, lattice.c, lattice.alpha, lattice.beta, lattice.gamma),
        )
        site_key: _SiteKey = key[:3]
        with _position_cache_lock:
            hit = _position_cache.get(key)
            if hit is not None:
                _position_cache.move_to_end(key)
            grouping = None if lattice is None or hit is not None else _site_cache.get(site_key)
            if grouping is not None:
                _site_cache.move_to_end(site_key)
        if hit is not None:
            return hit[0].copy(), hit[1].copy()
        found: tuple[FloatArray, IntArray] | None = None
        if grouping is not None:
            # 格子だけが違う(格子定数が動いた)。像の座標と差は格子によらないので、前に残した像の
            # 行について「重なる」の判定が前と同じなら、残る像も前と同じになる(下の選び方は、
            # 残した像の行しか使わない)。残した像の数 × 操作の数の距離で済む
            positions, index, differences, close_rows = grouping
            if np.array_equal(_within_tolerance(differences, tol, lattice), close_rows):
                found = positions, index
        if found is None:
            pos = (self.rotations @ x + self.translations) % 1.0
            pos = np.where(pos > 1.0 - 1e-9, 0.0, pos)  # 丸め誤差で 1.0 になった成分を 0 に
            d = pos[:, None, :] - pos[None, :, :]
            d -= np.round(d)
            close = _within_tolerance(d, tol, lattice)
            taken = np.zeros(len(pos), dtype=bool)
            keep: list[int] = []
            for i in range(len(pos)):
                if taken[i]:
                    continue
                keep.append(i)
                taken |= close[i]
            index = np.array(keep, dtype=np.int64)
            positions = pos[index].reshape(-1, 3)
            found = positions, index
            if lattice is not None:
                _remember_grouping(site_key, positions, index, d[index], close[index])
        with _position_cache_lock:
            _position_cache[key] = found
            while len(_position_cache) > _POSITION_CACHE_SIZE:
                _position_cache.popitem(last=False)
        return found[0].copy(), found[1].copy()

    def multiplicity(
        self, xyz: npt.ArrayLike, tol: float | None = None, *, lattice: Lattice | None = None
    ) -> int:
        """サイト多重度(単位胞あたりの等価原子数)。

        tol と lattice の意味は `equivalent_positions` と同じ。
        """
        return len(self.equivalent_positions(xyz, tol, lattice=lattice)[0])

    def site_symmetry(
        self, xyz: npt.ArrayLike, tol: float | None = None, *, lattice: Lattice | None = None
    ) -> tuple[SymOp, ...]:
        """位置 xyz を(格子並進を除いて)不変に保つ操作の集合(サイト対称群)。

        操作の像と元の位置のずれ R x + t − x − n(n は最も近い格子並進)が許容差以内なら
        不変とみなす。tol と lattice の意味は `equivalent_positions` と同じで、lattice を
        与えると |M (R x + t − x − n)| [Å] で判定する(レビュー 2026-10-17 物理 #1)。
        """
        mask = self._site_symmetry_mask(np.asarray(xyz, dtype=np.float64).reshape(3), tol, lattice)
        return tuple(op for op, m in zip(self._ops, mask, strict=True) if m)

    def symmetrized_position(
        self, xyz: npt.ArrayLike, tol: float | None = None, *, lattice: Lattice | None = None
    ) -> FloatArray:
        """許容差の範囲で特殊位置に乗せ直した座標を返す。

        サイト対称群 H の像の平均 (1/|H|) Σ (R x + t − n) は、x を H の不変アフィン部分空間へ
        射影した点(並進を含む不変点。例: y = x/2 + 1/2)。一般位置ならそのまま返る。
        """
        x = np.asarray(xyz, dtype=np.float64).reshape(3)
        mask = self._site_symmetry_mask(x, tol, lattice)
        imgs = self.rotations[mask] @ x + self.translations[mask]
        imgs -= np.round(imgs - x)
        return np.asarray(imgs.mean(axis=0))

    def _site_symmetry_mask(
        self, x: FloatArray, tol: float | None, lattice: Lattice | None
    ) -> BoolArray:
        d = self.rotations @ x + self.translations - x
        d -= np.round(d)
        return _within_tolerance(d, tol, lattice)

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return f"SpaceGroup({self.symbol!r}, number={self.number}, n_ops={self.n_operations})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpaceGroup):
            return NotImplemented
        if self.n_operations != other.n_operations:
            return False
        return bool(
            np.array_equal(self.rotations, other.rotations)
            and np.allclose(self.translations, other.translations)
            and np.array_equal(self.time_reversals, other.time_reversals)
        )

    def __hash__(self) -> int:
        return hash((self.number, self.n_operations))


def _op_key(op: SymOp) -> tuple[bytes, tuple[int, ...]]:
    """操作を見分ける鍵(回転と、単位胞に寄せた並進。時間反転は入れない)。"""
    den = int(_DEN)
    return op.rot.tobytes(), tuple(round(float(v) * den) % den for v in op.trans)


def _op_codes(rots: IntArray, trans: FloatArray) -> IntArray:
    """操作 (N 個) を 1 つの整数で表す(`_op_key` と同じく、回転と単位胞に寄せた並進で見分ける)。"""
    den = int(_DEN)
    r = (rots.reshape(-1, 9) + 4) @ (9 ** np.arange(9, dtype=np.int64))
    t = np.mod(np.rint(trans * den).astype(np.int64), den) @ (den ** np.arange(3, dtype=np.int64))
    return np.asarray(r * den**3 + t, dtype=np.int64)


def _gray_group_error() -> str:
    return tr(
        "時間反転だけが違う操作の組があります(常磁性の灰色群、または操作の書き間違い)。"
        "モーメントの並んだ磁気構造の磁気空間群を指定してください"
    )


def _within_tolerance(d: FloatArray, tol: float | None, lattice: Lattice | None) -> BoolArray:
    """格子並進を除いた差ベクトル d (..., 3) が許容差以内かを返す。

    lattice があれば直交座標の距離 sqrt(dᵀ G d) [Å] を tol(既定 DISTANCE_TOL)と比べ、
    無ければ分率座標の成分ごとに tol(既定 FRACTIONAL_TOL)と比べる。
    """
    if lattice is None:
        t = FRACTIONAL_TOL if tol is None else tol
        return np.asarray(np.all(np.abs(d) < t, axis=-1))
    t = DISTANCE_TOL if tol is None else tol
    dist2 = np.einsum("...i,ij,...j->...", d, lattice.metric_tensor, d)
    return np.asarray(dist2 < t * t)


def _same_position(p: FloatArray, q: FloatArray, tol: float) -> bool:
    d = p - q
    d -= np.round(d)
    return bool(np.all(np.abs(d) < tol))


def unique_positions(positions: Sequence[FloatArray] | FloatArray, tol: float = 1e-4) -> FloatArray:
    """周期境界を考慮して重複を除いた位置の配列 (m, 3) を返す。"""
    kept: list[FloatArray] = []
    for p in np.asarray(positions, dtype=np.float64).reshape(-1, 3):
        pm = p % 1.0
        if not any(_same_position(pm, q, tol) for q in kept):
            kept.append(pm)
    return np.array(kept).reshape(-1, 3)
