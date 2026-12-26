"""変調構造(非整合構造を含む)の (3+1) 次元の記述。

基本構造(平均構造)の原子 μ が単位胞 L で持つ位置とモーメントを、内部座標 x̄4 = q·(L + r̄_μ) + t の
周期 1 の関数(変調関数)で書く:

    r = L + r̄_μ + u_μ(x̄4)          u_μ(x) = Σ_n [C_n cos(2π n x) + S_n sin(2π n x)]
    M = M0_μ + Σ_n [Mc_n cos(2π n x) + Ms_n sin(2π n x)]

q は変調ベクトル(逆格子の成分)。q が無理数の成分を持てば非整合で、どの単位胞も同じ構造に
ならない。変位の変調が電荷密度波(CDW)に伴う周期的な格子歪み、モーメントの変調がスピン密度波
(SDW、振幅の変調)やらせん・サイクロイド(Mc ⟂ Ms)。

対称性は超空間群で書く。基本構造の対称操作 {R|v}(磁気なら時間反転 θ も)ごとに、内部座標の変換

    x4′ = ε x4 + n·x + τ        ε = ±1、n = q R − ε q(整数のベクトル)、τ は x4 の並進

が付く。q が一般の向きなら n = 0(q R = ±q)。q に有理数の成分があると(q = (½, 0, γ) など)、
操作が q を ε q + 逆格子ベクトルに移して n ≠ 0 になる(x4 の式に x1〜x3 が混ざる)。
対称操作で位置 r̄ の原子から移った原子の変調関数は、τ′ = τ + n·r̄ として

    u′(x) = R u(ε (x − τ′))          M′(x) = θ det(R) R M(ε (x − τ′))

になる(u は分率座標、M は格子ベクトルを基底にした成分)。複素数の係数 U_n = C_n + i S_n
(u = Re Σ U_n e^{−2πi n x})で書くと

    U_n′ = R U_n e^{2πi n τ′}            (ε = +1)
    U_n′ = R conj(U_n) e^{2πi n τ′}      (ε = −1)

構造因子は F(H, m) = e^{2πi (H·v + m τ)} F(H R + m n, ε m) を満たす(等価な反射と消滅則)。

磁気の超空間群には、時間反転と x4 の半周期の並進を組にした操作 {1′|0 0 0 ½} を含むものが多い
(伝播ベクトル 1 本のスピン密度波・らせんはふつうこれを持つ)。この操作があると、モーメントは
奇数次の高調波だけ(平均のモーメントは 0)、変位は偶数次の高調波だけになり、磁気の衛星は奇数次、
核の衛星は偶数次にしか出ない。このとき基本構造の操作ごとに (ε, τ, θ) と (ε, τ + ½, −θ) の
2 つがあるので、θ = +1 の方を `SpaceGroup` の操作として持ち、`Modulation.time_reversal_shift`
を真にする(θ = +1 の操作だけで群になる)。

ここで扱うのは変調ベクトル 1 本の変調。q の成分が全部 0 か ½ の整合な変調は、ε が決まらないので
扱わない(磁気の単位胞で書く)。

出典: S. van Smaalen, Incommensurate Crystallography (2007) 2・3 章。T. Janssen, A. Janner,
A. Looijenga-Vos, P. M. de Wolff, International Tables for Crystallography C (2006) 9.8 節。
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.spacegroup import SpaceGroup, SymOp, _op_key, _within_tolerance
from kaisetsu.i18n import tr

if TYPE_CHECKING:
    from kaisetsu.crystal.atoms import AtomSite
    from kaisetsu.crystal.structure import ExpandedAtoms, Structure

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
ComplexArray = npt.NDArray[np.complex128]

#: q R = ε q + (整数のベクトル) の判定の許容差(逆格子の成分)
_Q_TOL = 1e-6


@dataclass
class Modulation:
    """変調ベクトルと、基本構造の対称操作ごとの内部座標 x4 の並進。

    Attributes:
        q: 変調ベクトル (3,)(逆格子の成分)
        tau: 操作ごとの x4 の並進 (操作の数,)(`SpaceGroup.operations` と同じ並び。0〜1)
        max_order: 計算に入れる衛星反射の次数の上限(m = −max_order … max_order)
        time_reversal_shift: 時間反転と x4 の半周期の並進を組にした操作 {1′|0 0 0 ½} を含むか
    """

    q: FloatArray
    tau: FloatArray = field(default_factory=lambda: np.zeros(0))
    max_order: int = 1
    time_reversal_shift: bool = False

    def __post_init__(self) -> None:
        self.q = np.asarray(self.q, dtype=np.float64).reshape(3)
        self.tau = np.mod(np.asarray(self.tau, dtype=np.float64).reshape(-1), 1.0)
        if not np.all(np.isfinite(self.q)) or not np.any(np.abs(self.q) > 1e-9):
            raise ValueError(tr("変調ベクトル q は 0 でない数値にしてください: {q}", q=self.q))
        if self.max_order < 1:
            raise ValueError(tr("衛星反射の次数の上限は 1 以上にしてください"))

    def copy(self) -> Modulation:
        return Modulation(self.q.copy(), self.tau.copy(), self.max_order, self.time_reversal_shift)

    def allows_harmonic(self, harmonic: int, *, magnetic: bool) -> bool:
        """第 harmonic 高調波の変調が許されるか({1′|0 0 0 ½} があると、モーメントは奇数次、
        変位は偶数次だけ)。"""
        if not self.time_reversal_shift:
            return True
        return (harmonic % 2 == 1) if magnetic else (harmonic % 2 == 0)

    def _epsilon_and_mixing(self, spacegroup: SpaceGroup) -> tuple[IntArray, IntArray]:
        """操作ごとの ε と n = q R − ε q(整数)。"""
        q_rot = np.einsum("j,njk->nk", self.q, spacegroup.rotations.astype(np.float64))
        d_plus, d_minus = q_rot - self.q, q_rot + self.q
        n_plus, n_minus = np.round(d_plus), np.round(d_minus)
        plus = np.all(np.abs(d_plus - n_plus) < _Q_TOL, axis=1)
        minus = np.all(np.abs(d_minus - n_minus) < _Q_TOL, axis=1)
        if not np.all(plus | minus):
            bad = spacegroup.operations[int(np.argmin(plus | minus))]
            raise ValueError(
                tr(
                    "変調ベクトル q = {q} は、対称操作 {op} で ±q(+ 逆格子ベクトル)に移りません。"
                    "q の向きを対称性に合うものにするか、対称性を下げてください",
                    q=np.round(self.q, 5).tolist(),
                    op=bad.triplet,
                )
            )
        # どちらの符号でも合う操作は、逆格子ベクトルを足さずに合う方(n = 0)にする
        both = plus & minus
        zero_plus = ~np.any(n_plus, axis=1)
        zero_minus = ~np.any(n_minus, axis=1)
        if np.any(both & ~(zero_plus ^ zero_minus)):
            raise ValueError(
                tr(
                    "変調ベクトル q = {q} は整合です(成分が 0 か 1/2)。整合な変調は、磁気の単位胞"
                    "(超格子)の構造として書いてください",
                    q=np.round(self.q, 5).tolist(),
                )
            )
        use_plus = plus & (~both | zero_plus)
        eps = np.where(use_plus, 1, -1).astype(np.int64)
        mixing = np.where(use_plus[:, None], n_plus, n_minus).astype(np.int64)
        return eps, mixing

    def epsilons(self, spacegroup: SpaceGroup) -> IntArray:
        """操作ごとの ε(q R = ε q + n)。どれかの操作が q をそう移さなければ ValueError。"""
        return self._epsilon_and_mixing(spacegroup)[0]

    def mixing(self, spacegroup: SpaceGroup) -> IntArray:
        """操作ごとの n = q R − ε q (操作の数, 3)(整数。q が一般の向きなら全部 0)。"""
        return self._epsilon_and_mixing(spacegroup)[1]

    def taus(self, spacegroup: SpaceGroup) -> FloatArray:
        """操作ごとの τ(指定が無ければ全部 0)。数が合わなければ ValueError。"""
        n = spacegroup.n_operations
        if len(self.tau) == 0:
            return np.zeros(n)
        if len(self.tau) != n:
            raise ValueError(
                tr(
                    "x4 の並進 τ の数({given})が対称操作の数({n})と合いません",
                    given=len(self.tau),
                    n=n,
                )
            )
        return self.tau

    def validate(self, spacegroup: SpaceGroup) -> None:
        """ε と τ が群の積と合うか(超空間群になっているか)を確かめる。

        g1 g2 では ε = ε1 ε2、τ = ε1 τ2 + τ1 + n1·v2(1 を法として)。
        """
        from kaisetsu.crystal.spacegroup import _op_codes

        eps, mixing = self._epsilon_and_mixing(spacegroup)
        tau = self.taus(spacegroup)
        rots, trans = spacegroup.rotations, spacegroup.translations
        codes = _op_codes(rots, trans)
        order = np.argsort(codes)
        prod_rot = np.einsum("aij,bjk->abik", rots, rots).reshape(-1, 3, 3)
        prod_trans = (np.einsum("aij,bj->abi", rots, trans) + trans[:, None, :]).reshape(-1, 3)
        pos = np.clip(
            np.searchsorted(codes[order], _op_codes(prod_rot, prod_trans)), 0, len(codes) - 1
        )
        cross = np.einsum("ai,bi->ab", mixing.astype(np.float64), trans)
        expected = (eps[:, None] * tau[None, :] + tau[:, None] + cross).ravel()
        diff = np.abs(tau[order][pos] - expected)
        diff = np.minimum(np.mod(diff, 1.0), 1.0 - np.mod(diff, 1.0))
        if np.any(diff > 1e-6):
            raise ValueError(
                tr("対称操作ごとの x4 の並進が、操作の積と合いません(超空間群になっていません)")
            )

    def allowed_q(self, spacegroup: SpaceGroup) -> FloatArray:
        """対称性で許される q への射影行列 P (3, 3)(許される q は P q = q。今の ε を保つ向き)。"""
        eps = self.epsilons(spacegroup)
        rots = spacegroup.rotations.astype(np.float64)
        # q R = ε q  ⇔  q (ε R) = q。行ベクトル q への作用の平均
        return np.asarray(np.mean(eps[:, None, None] * rots, axis=0).T, dtype=np.float64)


#: 1 つの項: 符号、数、変数。数は分数、小数、整数の順に試す(整数を先に試すと、0.25 が「0」と
#: 「.25」に分かれて、2 つ目に符号が付かない)
_TERM = re.compile(r"([+-]?)(\d+/\d+|\d*\.\d+|\d+)?\*?(x[1-4])?")


def _parse_linear(text: str) -> tuple[list[int], Fraction]:
    """'x1+1/2'、'-x4'、'x3-1/4'、'x1-0.25' を (x1〜x4 の係数, 定数) にする。"""
    coeff = [0, 0, 0, 0]
    const = Fraction(0)
    body = text.replace(" ", "").lower()
    if not body:
        raise ValueError(text)
    pos = 0
    while pos < len(body):
        m = _TERM.match(body, pos)
        if m is None or m.end() == pos:
            raise ValueError(text)
        if pos > 0 and not m.group(1):
            raise ValueError(text)  # 2 つ目からの項には符号が要る('x1x2' は読み違い)
        sign = -1 if m.group(1) == "-" else 1
        number, var = m.group(2), m.group(3)
        if number is None and var is None:
            raise ValueError(text)
        value = Fraction(number) if number is not None else Fraction(1)
        if var is None:
            const += sign * value
        else:
            if value.denominator != 1:
                raise ValueError(text)
            coeff[int(var[1]) - 1] += sign * int(value)
        pos = m.end()
    return coeff, const


@dataclass(frozen=True)
class SuperSymOp:
    """超空間の対称操作(3 次元の操作、ε、τ、時間反転、x4 の式の x1〜x3 の係数 n)。"""

    op: SymOp
    epsilon: int
    tau: float
    time_reversal: int = 1
    mixing: tuple[int, int, int] = (0, 0, 0)


def parse_superspace_operation(text: str) -> SuperSymOp:
    """'x1,x2,x3+1/2,x4+1/2'、'-x1,-x2,x3,-x4,-1'(5 つ目は時間反転)を読む。

    q に有理数の成分がある設定では、x4 の式に x1〜x3 が整数の係数で混ざる('-x1,-x2,x3,-x1+x4')。
    """
    parts = [p.strip() for p in str(text).split(",")]
    try:
        if len(parts) not in (4, 5):
            raise ValueError(text)
        theta = 1
        if len(parts) == 5:
            theta = int(float(parts[4]))
            if theta not in (1, -1):
                raise ValueError(text)
        rows = [_parse_linear(p) for p in parts[:4]]
    except (ValueError, ZeroDivisionError):
        raise ValueError(
            tr(
                "超空間の対称操作を解釈できません: {text!r}"
                "('x1,x2,x3,x4+1/2' のように書きます。磁気なら 5 つ目に +1 か -1)",
                text=text,
            )
        ) from None
    for coeff, _const in rows[:3]:
        if coeff[3] != 0:
            raise ValueError(tr("x1〜x3 に x4 が混ざる操作は扱えません: {text}", text=text))
    coeff4, const4 = rows[3]
    if coeff4[3] not in (1, -1):
        raise ValueError(tr("x4 の式の x4 の係数は 1 か -1 にしてください: {text}", text=text))
    rot = np.array([c[:3] for c, _ in rows[:3]], dtype=np.int64)
    trans = np.array([float(c % 1) for _, c in rows[:3]], dtype=np.float64)
    return SuperSymOp(
        SymOp(rot, trans),
        int(coeff4[3]),
        float(const4 % 1),
        theta,
        (int(coeff4[0]), int(coeff4[1]), int(coeff4[2])),
    )


#: 並進と x4 の並進を整数に直すときの分母。1〜16 の最小公倍数なので、1/3 や 1/6 が割り切れる
#: (1e-6 の刻みでは 1/3 を 3 回足しても 0 に戻らず、積で群が閉じない)
_UNIT = 720_720
#: 生成元から作る群の操作の数の上限(中心化と時間反転の対を含む。これを超えたら群になっていない)
_MAX_GROUP_ORDER = 1000


def _close_group(ops: list[SuperSymOp]) -> list[SuperSymOp]:
    """操作の積で閉じるまで操作を足す(生成元だけでも、全部の操作でも同じ群になる)。

    g1 g2(g2 を先に掛ける)は R = R1 R2、v = R1 v2 + v1、ε = ε1 ε2、n = ε1 n2 + n1 R2、
    τ = ε1 τ2 + τ1 + n1·v2、θ = θ1 θ2。並進と τ は 1 を法として比べる。
    """
    identity = SuperSymOp(SymOp(np.eye(3, dtype=np.int64), np.zeros(3)), 1, 0.0, 1)

    def encode(group: list[SuperSymOp]) -> IntArray:
        rows = [
            [
                *o.op.rot.ravel(),
                *(np.round(np.mod(o.op.trans, 1.0) * _UNIT).astype(np.int64) % _UNIT),
                o.epsilon,
                round((o.tau % 1.0) * _UNIT) % _UNIT,
                o.time_reversal,
                *o.mixing,
            ]
            for o in group
        ]
        return np.unique(np.array(rows, dtype=np.int64), axis=0)

    table = encode([identity, *ops])
    while True:
        rot = table[:, :9].reshape(-1, 3, 3)
        trans = table[:, 9:12] / _UNIT
        eps, tau, theta, mix = table[:, 12], table[:, 13] / _UNIT, table[:, 14], table[:, 15:18]
        n = len(table)
        prod_rot = np.einsum("aij,bjk->abik", rot, rot).reshape(n * n, 9)
        prod_trans = (np.einsum("aij,bj->abi", rot, trans) + trans[:, None, :]).reshape(n * n, 3)
        prod_mix = (
            eps[:, None, None] * mix[None, :, :] + np.einsum("ai,bij->abj", mix, rot)
        ).reshape(n * n, 3)
        prod_tau = (
            eps[:, None] * tau[None, :] + tau[:, None] + np.einsum("ai,bi->ab", mix, trans)
        ).ravel()
        product = np.column_stack(
            [
                prod_rot,
                np.round(np.mod(prod_trans, 1.0) * _UNIT).astype(np.int64) % _UNIT,
                np.outer(eps, eps).ravel(),
                np.round(np.mod(prod_tau, 1.0) * _UNIT).astype(np.int64) % _UNIT,
                np.outer(theta, theta).ravel(),
                prod_mix,
            ]
        ).astype(np.int64)
        merged = np.unique(np.vstack([table, product]), axis=0)
        if len(merged) == n:
            break
        if len(merged) > _MAX_GROUP_ORDER:
            raise ValueError(
                tr("対称操作ごとの x4 の並進が、操作の積と合いません(超空間群になっていません)")
            )
        table = merged
    return [
        SuperSymOp(
            SymOp(row[:9].reshape(3, 3).copy(), row[9:12] / _UNIT),
            int(row[12]),
            float(row[13] / _UNIT),
            int(row[14]),
            (int(row[15]), int(row[16]), int(row[17])),
        )
        for row in table
    ]


def _same_x4(a: SuperSymOp, b: SuperSymOp, shift: float = 0.0) -> bool:
    """x4 の並進が(shift だけずらして)1 を法として同じか。"""
    d = (a.tau - b.tau - shift) % 1.0
    return min(d, 1.0 - d) < 1e-6


def superspace_group(
    operations: Iterable[str],
    q: npt.ArrayLike,
    *,
    centerings: Iterable[str] = (),
    max_order: int = 1,
    name: str = "",
) -> tuple[SpaceGroup, Modulation]:
    """超空間の対称操作の一覧から、基本構造の空間群と `Modulation` を作る。

    操作は生成元だけ書けばよい(全部書いてもよい。操作の積で閉じるまで足す)。centerings(中心化の
    並進。magCIF の `_space_group_symop_magn_ssg_centering.algebraic`)があれば operations の各操作と
    掛け合わせる。
    5 つ目の項(時間反転)が 1 つでもあれば磁気の群にする。時間反転と x4 の半周期の並進の組
    'x1,x2,x3,x4+1/2,-1' を含む群は、θ = +1 の操作を残して `time_reversal_shift` を真にする。
    """
    texts = [str(t) for t in operations]
    center_texts = [str(t) for t in centerings]
    base = [parse_superspace_operation(t) for t in texts]
    if not base:
        raise ValueError(tr("対称操作が 1 つもありません"))
    centers = [parse_superspace_operation(t) for t in center_texts]
    for c, text in zip(centers, center_texts, strict=True):
        if (
            not np.array_equal(c.op.rot, np.eye(3, dtype=np.int64))
            or c.epsilon != 1
            or any(c.mixing)
        ):
            raise ValueError(tr("中心化の並進として解釈できません: {text}", text=text))
    magnetic = any(len(t.split(",")) == 5 for t in texts + center_texts)
    members: dict[object, list[SuperSymOp]] = {}
    for product in _close_group([*base, *centers]):
        members.setdefault(_op_key(product.op), []).append(product)
    counts = {len(v) for v in members.values()}
    paired = counts == {2} and all(
        a.epsilon == b.epsilon and a.time_reversal == -b.time_reversal and _same_x4(a, b, 0.5)
        for a, b in members.values()
    )
    if counts != {1} and not paired:
        raise ValueError(
            tr(
                "同じ操作に x4 の並進や時間反転の違うものが複数あります(時間反転と x4 の半周期の"
                "並進の組 'x1,x2,x3,x4+1/2,-1' による対だけ扱えます)"
            )
        )
    chosen = {
        key: next(m for m in found if m.time_reversal == 1) if paired else found[0]
        for key, found in members.items()
    }
    if magnetic:
        sg = SpaceGroup.from_magnetic_symops(
            [f"{p.op.triplet},{p.time_reversal:+d}" for p in chosen.values()], name=name
        )
    else:
        sg = SpaceGroup.from_symops([p.op.triplet for p in chosen.values()])
    by_key = chosen
    if len(by_key) != sg.n_operations:
        raise ValueError(
            tr(
                "超空間の対称操作は全部書いてください(書かれた操作 {given} 個、群の操作 {n} 個)",
                given=len(by_key),
                n=sg.n_operations,
            )
        )
    tau = np.array([by_key[_op_key(op)].tau for op in sg.operations])
    mod = Modulation(np.asarray(q, dtype=np.float64), tau, max_order, paired)
    eps, mixing = mod._epsilon_and_mixing(sg)
    for op, e, n in zip(sg.operations, eps, mixing, strict=True):
        given = by_key[_op_key(op)]
        if given.epsilon != int(e) or given.mixing != tuple(int(v) for v in n):
            raise ValueError(
                tr(
                    "操作 {op} の x4 の式(x4 の係数 {given}、x1〜x3 の係数 {mixing})が、"
                    "変調ベクトル q = {q} と合いません",
                    op=op.triplet,
                    given=given.epsilon,
                    mixing=list(given.mixing),
                    q=np.round(mod.q, 5).tolist(),
                )
            )
    mod.validate(sg)
    return sg, mod


def superspace_triplets(
    spacegroup: SpaceGroup, modulation: Modulation, *, magnetic: bool = False
) -> list[str]:
    """操作を 'x1,x2,x3,x4' の書き方にする(磁気なら時間反転つき)。CIF への書き出し用。

    `time_reversal_shift` の群は、操作ごとに (τ, θ) と (τ + ½, −θ) の 2 つを書く。
    """
    eps, mixing = modulation._epsilon_and_mixing(spacegroup)
    tau = modulation.taus(spacegroup)
    paired = modulation.time_reversal_shift
    with_theta = (
        magnetic or paired or spacegroup.has_time_reversal or bool(spacegroup.magnetic_name)
    )
    out = []
    for shift, flip in ((0.0, 1), (0.5, -1)) if paired else ((0.0, 1),):
        for op, e, t, n in zip(spacegroup.operations, eps, tau, mixing, strict=True):
            xyz = op.triplet.replace("x", "x1").replace("y", "x2").replace("z", "x3")
            frac = Fraction(float(t) + shift).limit_denominator(24) % 1
            terms = [(int(c), f"x{k + 1}") for k, c in enumerate(n) if c] + [(int(e), "x4")]
            x4 = ""
            for c, var in terms:
                sign = "-" if c < 0 else ("+" if x4 else "")
                x4 += sign + (str(abs(c)) if abs(c) != 1 else "") + var
            if frac:
                x4 += f"+{frac.numerator}/{frac.denominator}"
            text = f"{xyz},{x4}"
            if with_theta:
                text += f",{op.time_reversal * flip:+d}"
            out.append(text)
    return out


@dataclass
class ModulatedAtoms:
    """展開した原子ごとの変調関数の係数(`ExpandedAtoms` と同じ並び)。

    Attributes:
        displacement: (Na, N, 3) 複素数。変位 u(x) = Re Σ_n U_n e^{−2πi n x}(分率座標)
        moment: (Na, N, 3) 複素数。モーメントの変調 Re Σ_n M_n e^{−2πi n x}(直交座標 [μB])
    """

    displacement: ComplexArray
    moment: ComplexArray

    @property
    def n_harmonics(self) -> int:
        return int(self.displacement.shape[1])

    def displacements_at(self, x: FloatArray) -> FloatArray:
        """内部座標 x (Nt,) での変位 (Na, Nt, 3)(分率座標)。"""
        return _evaluate(self.displacement, x)

    def moments_at(self, x: FloatArray) -> FloatArray:
        """内部座標 x (Nt,) でのモーメントの変調分 (Na, Nt, 3)(直交座標 [μB])。"""
        return _evaluate(self.moment, x)


def _evaluate(coef: ComplexArray, x: FloatArray) -> FloatArray:
    n = np.arange(1, coef.shape[1] + 1)
    wave = np.exp(-2j * np.pi * np.outer(n, x))  # (N, Nt)
    return np.asarray(np.einsum("anc,nt->atc", coef, wave).real, dtype=np.float64)


def site_wave_coefficients(site: AtomSite, n_harmonics: int) -> tuple[ComplexArray, ComplexArray]:
    """サイトの Fourier 係数を複素数 U_n = C_n + i S_n にする(高調波の数を n_harmonics にそろえる)。

    戻り値は (変位 (N, 3) 分率座標, モーメント (N, 3) 結晶軸の向きの成分 [μB])。
    """
    u = np.zeros((n_harmonics, 3), dtype=np.complex128)
    m = np.zeros((n_harmonics, 3), dtype=np.complex128)
    if site.displacement_cos is not None and site.displacement_sin is not None:
        k = len(site.displacement_cos)
        u[:k] = site.displacement_cos + 1j * site.displacement_sin
    if site.moment_cos is not None and site.moment_sin is not None:
        k = len(site.moment_cos)
        m[:k] = site.moment_cos + 1j * site.moment_sin
    return u, m


def n_harmonics_of(structure: Structure) -> int:
    """構造の中でいちばん多い高調波の数(変調の無い構造は 0)。"""
    n = 0
    for s in structure.sites:
        for arr in (s.displacement_cos, s.moment_cos):
            if arr is not None:
                n = max(n, len(arr))
    return n


def expand_modulation(
    structure: Structure, expanded: ExpandedAtoms | None = None, tol: float | None = None
) -> ModulatedAtoms:
    """単位胞の中の全部の原子の変調関数の係数を、対称操作で作る。

    像に重なる全部の操作で係数を変換して平均する。特殊位置では複数の操作が同じ像を作るので、
    平均はサイト対称で許される変調への射影になる。{1′|0 0 0 ½} のある群で許されない高調波
    (変位の奇数次、モーメントの偶数次)は 0 にする。
    """
    from kaisetsu.crystal.spacegroup import DISTANCE_TOL

    mod = structure.modulation
    if mod is None:
        raise ValueError(tr("この構造には変調がありません"))
    ex = expanded if expanded is not None else structure.expand()
    sg, lat = structure.spacegroup, structure.lattice
    n_h = max(n_harmonics_of(structure), 1)
    eps, mixing = mod._epsilon_and_mixing(sg)
    tau = mod.taus(sg)
    rots = sg.rotations.astype(np.float64)
    dets = np.round(np.linalg.det(rots))
    theta = sg.time_reversals.astype(np.float64)
    lengths = np.array([lat.a, lat.b, lat.c])
    order = np.arange(1, n_h + 1)
    disp = np.zeros((len(ex), n_h, 3), dtype=np.complex128)
    mom = np.zeros((len(ex), n_h, 3), dtype=np.complex128)
    a_mat = lat.orthogonalization_matrix
    use_tol = DISTANCE_TOL if tol is None else tol
    for i, site in enumerate(structure.sites):
        if not (site.has_displacement_wave or site.has_moment_wave):
            continue
        u, m = site_wave_coefficients(site, n_h)
        m_lat = m / lengths[None, :]  # 格子ベクトルを基底にした成分
        # e^{2πi n τ′}、τ′ = τ + n·r̄: (操作, 高調波)
        phase = np.exp(2j * np.pi * np.outer(tau + mixing @ site.position, order))
        # ε = −1 の操作では係数の複素共役を使う
        u_eps = np.where(eps[:, None, None] > 0, u[None], np.conj(u)[None])
        m_eps = np.where(eps[:, None, None] > 0, m_lat[None], np.conj(m_lat)[None])
        u_all = np.einsum("oij,onj->oni", rots, u_eps) * phase[:, :, None]
        m_all = (
            np.einsum("oij,onj->oni", rots, m_eps) * (phase * (theta * dets)[:, None])[:, :, None]
        )
        all_pos = rots @ site.position + sg.translations
        for a in np.nonzero(ex.site_index == i)[0]:
            d = all_pos - ex.positions[a]
            d -= np.round(d)
            mask = _within_tolerance(d, use_tol, lat)
            disp[a] = u_all[mask].mean(axis=0)
            mom[a] = m_all[mask].mean(axis=0) @ a_mat.T
    if mod.time_reversal_shift:
        disp[:, order % 2 == 1] = 0.0
        mom[:, order % 2 == 0] = 0.0
    return ModulatedAtoms(disp, mom)


def wave_constraint_projector(
    spacegroup: SpaceGroup,
    modulation: Modulation,
    xyz: npt.ArrayLike,
    harmonic: int,
    *,
    lattice: object,
    magnetic: bool = False,
    tol: float | None = None,
) -> FloatArray:
    """サイトの第 harmonic 高調波の係数 (cos x, y, z, sin x, y, z) に許される成分への射影 (6, 6)。

    サイト対称の操作(位置を動かさない操作)g ごとに、係数は U = R U e^{2πi n τ}(ε = +1)、
    U = R conj(U) e^{2πi n τ}(ε = −1)を満たす。これを (Re U, Im U) の実 6 次元への線形な作用に
    して平均する。magnetic が真ならモーメント(θ det(R) が掛かる。係数は格子ベクトルの成分)。
    """
    if not modulation.allows_harmonic(harmonic, magnetic=magnetic):
        return np.zeros((6, 6))
    pos = np.asarray(xyz, dtype=np.float64)
    ops = spacegroup.site_symmetry(pos, tol, lattice=lattice)  # type: ignore[arg-type]
    index = {_op_key(op): k for k, op in enumerate(spacegroup.operations)}
    eps, mixing = modulation._epsilon_and_mixing(spacegroup)
    tau = modulation.taus(spacegroup) + mixing @ pos
    proj = np.zeros((6, 6))
    for op in ops:
        k = index[_op_key(op)]
        rot = op.rot.astype(np.float64)
        if magnetic:
            rot = rot * (op.time_reversal * round(float(np.linalg.det(op.rot))))
        ang = 2.0 * np.pi * harmonic * tau[k]
        c, s = np.cos(ang), np.sin(ang)
        e = float(eps[k])
        # U′ = (c + i s) R (Re U + i e Im U): 実部 = c R Re − s e R Im、虚部 = s R Re + c e R Im
        block = np.block([[c * rot, -s * e * rot], [s * rot, c * e * rot]])
        proj += block
    return np.asarray(proj / len(ops), dtype=np.float64)
