"""中性子の磁気形状因子。

磁性イオンの不対電子の広がりによる、磁気散乱振幅の角度依存。双極子近似で

    f(s) = ⟨j0⟩(s) + (2/g − 1) ⟨j2⟩(s)        s = sinθ/λ = 1/(2d) [Å⁻¹]

    ⟨j0⟩(s) = A exp(−a s²) + B exp(−b s²) + C exp(−c s²) + D
    ⟨j2⟩(s) = [A exp(−a s²) + B exp(−b s²) + C exp(−c s²) + D] s²

g はランデの g 因子(スピンだけなら g = 2 で ⟨j2⟩ の項は消える。3d 遷移金属は軌道が凍結している
ので通常 g = 2、希土類は J の基底状態の g)。

出典: P. J. Brown, "Magnetic form factors", International Tables for Crystallography Vol. C
(2006), 4.4.5 節、式 (4.4.5.2)・(4.4.5.3) と表 4.4.5.1〜4.4.5.8(係数 A, a, B, b, C, c, D)。

イオンの名前は 'Mn2+'(陽イオン)、'Mn0'(中性の原子)。価数の書かれていない元素記号 'Mn' は
「価数が分からない」の意味で、`resolve_magnetic_ion` がその元素のよくある磁性イオンを選ぶ。

係数の表は `kaisetsu.scattering.tables.brown_magnetic`(3d の Sc〜Cu、4d の Y〜Pd の中性と 1 価、
希土類、アクチノイドの U〜Am)。Ce3+ と Pr3+ は ⟨j2⟩ の係数が無く、双極子近似の全体をまとめた係数
(g 因子を変えても変わらない)。表に無いイオン(5d の Ir、Os など)は
`register_magnetic_form_factor` で登録する。その元素の係数が 1 つも無ければ ValueError になる。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import gemmi
import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.atoms import split_species
from kaisetsu.i18n import tr
from kaisetsu.scattering.tables.brown_magnetic import BROWN_MAGNETIC

FloatArray = npt.NDArray[np.float64]

#: 磁気散乱長の係数 p = γ r_e / 2 [fm/μB](γ = 1.91304273 は中性子の磁気回転比、
#: r_e = 2.8179403262 fm は古典電子半径)。1 μB のモーメントが f = 1 で散乱する振幅
#: 出典: G. L. Squires, Introduction to the Theory of Thermal Neutron Scattering (1978) 式 (7.9)
MAGNETIC_SCATTERING_LENGTH = 0.5 * 1.91304273 * 2.8179403262


@dataclass(frozen=True)
class MagneticFormFactor:
    """磁気形状因子の係数。

    j0 と j2 は (A, a, B, b, C, c, D) の 7 個。j2 が None なら ⟨j2⟩ の項は 0 とする。
    """

    j0: tuple[float, ...]
    j2: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for name, c in (("j0", self.j0), ("j2", self.j2)):
            if c is not None and len(c) != 7:
                raise ValueError(
                    tr("磁気形状因子の {name} の係数は 7 個です(A, a, B, b, C, c, D)", name=name)
                )

    @staticmethod
    def _series(c: tuple[float, ...], s2: FloatArray) -> FloatArray:
        a1, b1, a2, b2, a3, b3, d = c
        return np.asarray(a1 * np.exp(-b1 * s2) + a2 * np.exp(-b2 * s2) + a3 * np.exp(-b3 * s2) + d)

    def j0_value(self, s: npt.ArrayLike) -> FloatArray:
        """⟨j0⟩(s)。"""
        s2 = np.asarray(s, dtype=np.float64) ** 2
        return self._series(self.j0, s2)

    def j2_value(self, s: npt.ArrayLike) -> FloatArray:
        """⟨j2⟩(s)(係数が無ければ 0)。"""
        s2 = np.asarray(s, dtype=np.float64) ** 2
        if self.j2 is None:
            return np.zeros_like(s2)
        return np.asarray(self._series(self.j2, s2) * s2)

    def value(self, s: npt.ArrayLike, lande_g: float = 2.0) -> FloatArray:
        """f(s) = ⟨j0⟩ + (2/g − 1) ⟨j2⟩。"""
        if not lande_g > 0.0:
            raise ValueError(tr("ランデの g 因子は正の数にしてください: {g}", g=lande_g))
        weight = 2.0 / lande_g - 1.0
        f = self.j0_value(s)
        if weight != 0.0:
            f = f + weight * self.j2_value(s)
        return np.asarray(f, dtype=np.float64)


_TABLE: dict[str, MagneticFormFactor] = {
    ion: MagneticFormFactor(j0, j2) for ion, (j0, j2) in BROWN_MAGNETIC.items()
}

#: 価数の書かれていない元素記号に使う、その元素のよくある磁性イオンの価数(酸化物・ハロゲン化物で
#: 多いもの。金属・合金では中性 'Fe0' などを選び直す)。ここに無い元素と、その価数が表に無い元素
#: (4d は中性と 1 価だけ)は、表にある価数のいちばん小さい陽イオンになる
_USUAL_CHARGE: dict[str, int] = {
    "Ti": 3, "V": 3, "Cr": 3, "Mn": 2, "Fe": 3, "Co": 2, "Ni": 2, "Cu": 2,
    "Ce": 3, "Pr": 3, "Nd": 3, "Sm": 3, "Eu": 2, "Gd": 3, "Tb": 3, "Dy": 3,
    "Ho": 3, "Er": 3, "Tm": 3, "Yb": 3, "U": 4, "Np": 4, "Pu": 3, "Am": 3,
}  # fmt: skip

_NEUTRAL_RE = re.compile(r"^([A-Z][a-z]?)0$")


def parse_ion(ion: str) -> tuple[str, int | None] | None:
    """'Mn2+' → ('Mn', 2)、'Mn0' → ('Mn', 0)、'Mn' → ('Mn', None)。元素として読めなければ None。"""
    text = ion.strip()
    m = _NEUTRAL_RE.match(text)
    if m:
        return m.group(1), 0
    try:
        element, charge = split_species(text)
    except ValueError:
        return None
    if charge == 0:
        return element, None
    return element, charge


def _key(ion: str) -> str:
    parsed = parse_ion(ion)
    if parsed is None:
        return ion.strip()
    element, charge = parsed
    if charge is None:
        return element
    if charge == 0:
        return f"{element}0"
    return f"{element}{abs(charge)}{'+' if charge > 0 else '-'}"


def register_magnetic_form_factor(
    ion: str, j0: tuple[float, ...], j2: tuple[float, ...] | None = None
) -> MagneticFormFactor:
    """イオンの磁気形状因子の係数を登録する(表に無いイオン、別の表の値を使うとき)。"""
    ff = MagneticFormFactor(tuple(float(v) for v in j0), None if j2 is None else tuple(j2))
    _TABLE[_key(ion)] = ff
    return ff


def has_magnetic_form_factor(ion: str) -> bool:
    return _key(ion) in _TABLE


def known_magnetic_ions() -> tuple[str, ...]:
    """係数のあるイオンの名前。"""
    return tuple(sorted(_TABLE))


def magnetic_ions_of(element: str) -> tuple[str, ...]:
    """元素 element の、係数のあるイオンの名前(価数の小さい順)。"""
    found: list[tuple[int, str]] = []
    for name in _TABLE:
        parsed = parse_ion(name)
        if parsed is not None and parsed[0] == element and parsed[1] is not None:
            found.append((parsed[1], name))
    return tuple(name for _charge, name in sorted(found))


def resolve_magnetic_ion(ion: str) -> str | None:
    """イオンの名前か元素記号 ion に使う、表の中のイオンの名前。使えるものが無ければ None。

    - 同じ名前が表にあればそれ。
    - 価数が書かれていなければ、その元素のよくある磁性イオン、無ければ価数のいちばん小さい
      陽イオン、それも無ければ中性。
    - 書かれた価数が表に無ければ、表にあるいちばん近い価数(同じ近さなら小さい方)。
    """
    key = _key(ion)
    if key in _TABLE:
        return key
    parsed = parse_ion(ion)
    if parsed is None:
        return None
    element, charge = parsed
    names = magnetic_ions_of(element)
    if not names:
        return None
    charges: dict[str, int] = {}
    for name in names:
        known = parse_ion(name)
        if known is not None and known[1] is not None:
            charges[name] = known[1]
    if charge is None:
        usual = _USUAL_CHARGE.get(element)
        for name, c in charges.items():
            if c == usual:
                return name
        positive = [name for name, c in charges.items() if c > 0]
        return positive[0] if positive else names[0]
    return min(charges, key=lambda name: (abs(charges[name] - charge), charges[name]))


def magnetic_form_factor(ion: str) -> MagneticFormFactor:
    """イオン(例 'Mn2+')の磁気形状因子。表に無ければ `resolve_magnetic_ion` の選ぶイオンのもの。

    その元素の係数が 1 つも無ければ ValueError。
    """
    key = resolve_magnetic_ion(ion)
    if key is None:
        raise ValueError(
            tr(
                "磁気形状因子の係数がありません: {ion}。サイトの磁気形状因子のイオン"
                "(例 Mn2+、Fe3+)を係数のあるものにするか、係数を登録してください",
                ion=ion,
            )
        )
    return _TABLE[key]


def default_lande_g(ion: str) -> float:
    """イオンのランデの g 因子の既定値。

    希土類(4f¹〜4f¹³)とアクチノイドのイオン(5f¹〜5f¹³)は、フント則の基底状態 ²ˢ⁺¹L_J の
    g_J = 3/2 + [S(S+1) − L(L+1)] / [2 J(J+1)]。それ以外(3d など。軌道が凍結している)と、
    J = 0 の f⁶(Sm2+、Eu3+)は 2。中性('Ho0'。金属)の希土類は、金属の中での 4f 電子の数
    (Eu と Yb は 2 価、ほかは 3 価のイオンと同じ)で数える。アクチノイドは 2 価以上のイオンだけ
    (ラッセル–サンダース結合の値。中間結合によるずれと、金属での遍歴性は入っていない)。

    出典: J. Jensen and A. R. Mackintosh, Rare Earth Magnetism (1991) 1.2 節、表 1.1。
    """
    parsed = parse_ion(ion)
    if parsed is None:
        return 2.0
    element, charge = parsed
    if charge is None:
        return 2.0
    z = int(gemmi.Element(element).atomic_number)
    if 58 <= z <= 70:
        if charge == 0:
            charge = 2 if element in ("Eu", "Yb") else 3
        core = 54  # Xe の殻の外で、5d・6s は先に抜ける
    elif 91 <= z <= 102:
        core = 86  # Rn の殻の外で、6d・7s は先に抜ける
    else:
        return 2.0
    if charge < 2:
        return 2.0
    n = z - core - charge  # f 電子の数
    if not 1 <= n <= 13:
        return 2.0
    spin = n / 2.0 if n <= 7 else (14 - n) / 2.0
    m = n if n <= 7 else n - 7
    orbital = m * (7 - m) / 2.0
    total = abs(orbital - spin) if n < 7 else orbital + spin
    if total == 0.0:
        return 2.0
    return 1.5 + (spin * (spin + 1.0) - orbital * (orbital + 1.0)) / (2.0 * total * (total + 1.0))


__all__ = [
    "MAGNETIC_SCATTERING_LENGTH",
    "MagneticFormFactor",
    "default_lande_g",
    "has_magnetic_form_factor",
    "known_magnetic_ions",
    "magnetic_form_factor",
    "magnetic_ions_of",
    "parse_ion",
    "register_magnetic_form_factor",
    "resolve_magnetic_ion",
]
