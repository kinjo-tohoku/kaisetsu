"""原子サイト。

分率座標・占有率・原子変位パラメータ(ADP)を保持する。
ADP の慣例は CIF と同じ: U_iso [Å^2]、異方性は U^{ij} [Å^2](逆格子基底に関する反変成分)、
温度因子 T = exp(-2π^2 Σ_ij h_i h_j a*_i a*_j U^{ij})。

出典: Trueblood et al., Acta Cryst. A52, 770-781 (1996)(ADP の表記法)。
"""

from __future__ import annotations

import copy as _copy
import math
import re
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from kaisetsu.i18n import tr

FloatArray = npt.NDArray[np.float64]

EIGHT_PI2 = 8.0 * math.pi**2

_SPECIES_RE = re.compile(r"^([A-Z][a-z]?)(?:([+-])?(\d*)([+-])?)?$")


def split_species(species: str) -> tuple[str, int]:
    """散乱種のラベルを (元素記号, 電荷) に分ける。

    'Pb2+', 'Pb+2', 'O2-', 'O-2', 'Fe', 'H1-' などを受け付ける。
    """
    s = species.strip()
    m = _SPECIES_RE.match(s)
    if not m:
        raise ValueError(_species_error(species))
    el, sign1, digits, sign2 = m.groups()
    sign = sign1 or sign2
    if (sign1 and sign2) or (digits and not sign):
        raise ValueError(_species_error(species))
    if not sign:
        return el, 0
    n = int(digits) if digits else 1
    return el, n if sign == "+" else -n


def _species_error(species: str) -> str:
    return tr(
        "散乱種のラベルを解釈できません: {species!r}(例: 'Pb2+', 'O2-', 'Fe')", species=species
    )


def normalize_species(species: str) -> str:
    """ラベルを CIF 流の表記('Pb2+', 'O2-', 'Fe')に正規化する。"""
    el, q = split_species(species)
    if q == 0:
        return el
    return f"{el}{abs(q)}{'+' if q > 0 else '-'}"


@dataclass
class AtomSite:
    """結晶学的に独立な原子サイト。

    Attributes:
        label: サイト名(例 'Pb1')
        species: 散乱種(例 'Pb2+', 'O')。X 線の原子散乱因子の選択に使う。
            中性子では元素記号部分のみ使う。
        position: 分率座標 (3,)
        occupancy: 占有率(0-1)。サイト多重度は含めない。
        u_iso: 等方性変位パラメータ U_iso [Å^2]
        u_aniso: 異方性変位パラメータ (U11, U22, U33, U12, U13, U23) [Å^2]。None なら等方性。
        moment: 磁気モーメント (mx, my, mz) [μB]。結晶軸 a, b, c の向きの単位ベクトルに沿った成分
            (magCIF の _atom_site_moment.crystalaxis_x, y, z と同じ)。None なら非磁性。
        magnetic_form: 磁気形状因子を引くイオンの名前(例 'Mn2+')。None なら species を使う。
        lande_g: ランデの g 因子(磁気形状因子の ⟨j2⟩ の項の重み。スピンだけなら 2)。
        displacement_cos, displacement_sin: 変位の変調の Fourier 係数 (N, 3)(分率座標。N は高調波の
            数)。位置は r̄ + Σ_n [cos_n cos(2π n x̄4) + sin_n sin(2π n x̄4)]、x̄4 = q·r̄ + t
            (変調構造の CIF の _atom_site_displace_Fourier_param_cos / _sin と同じ)。
            None なら変調なし。
        moment_cos, moment_sin: 磁気モーメントの変調の Fourier 係数 (N, 3) [μB](結晶軸の向きの成分。
            magCIF の _atom_site_moment_Fourier_param.cos / .sin と同じ)。モーメントは
            moment + Σ_n [cos_n cos(2π n x̄4) + sin_n sin(2π n x̄4)]。
    """

    label: str
    species: str
    position: FloatArray
    occupancy: float = 1.0
    u_iso: float = 0.0
    u_aniso: FloatArray | None = field(default=None)
    moment: FloatArray | None = field(default=None)
    magnetic_form: str | None = None
    lande_g: float = 2.0
    displacement_cos: FloatArray | None = field(default=None)
    displacement_sin: FloatArray | None = field(default=None)
    moment_cos: FloatArray | None = field(default=None)
    moment_sin: FloatArray | None = field(default=None)

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64).reshape(3)
        self.species = normalize_species(self.species)
        self._check_waves("displacement_cos", "displacement_sin")
        self._check_waves("moment_cos", "moment_sin")
        if self.moment_cos is not None and self.moment is None:
            # 変調だけのモーメント(スピン密度波、らせん): 平均のモーメントは 0
            self.moment = np.zeros(3)
        if self.moment is not None:
            self.moment = np.asarray(self.moment, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(self.moment)):
                raise ValueError(
                    tr(
                        "{label}: 磁気モーメントが数値になっていません {values}",
                        label=self.label,
                        values=self._fmt(self.moment),
                    )
                )
        if self.u_aniso is not None:
            self.u_aniso = np.asarray(self.u_aniso, dtype=np.float64).reshape(6)
        # CIF の '1/3' や '?' は gemmi が NaN で返す。NaN のまま通すと多重度が群の位数になり
        # |F|² が NaN になって精密化の途中で分かりにくく失敗する(レビュー 2026-10-17 物理 #4)
        if not np.all(np.isfinite(self.position)):
            raise ValueError(
                tr(
                    "{label}: 分率座標が数値になっていません {values}。"
                    "'1/3' や '?' ではなく 0.333333 のように小数で書いてください",
                    label=self.label,
                    values=self._fmt(self.position),
                )
            )
        if not math.isfinite(self.occupancy):
            raise ValueError(
                tr(
                    "{label}: 占有率が数値になっていません({occupancy})。"
                    "0 以上 1 以下の小数で書いてください",
                    label=self.label,
                    occupancy=self.occupancy,
                )
            )
        if not 0.0 <= self.occupancy <= 1.0 + 1e-9:
            raise ValueError(
                tr(
                    "{label}: 占有率は 0〜1 で指定してください: {occupancy}",
                    label=self.label,
                    occupancy=self.occupancy,
                )
            )
        if not math.isfinite(self.u_iso):
            raise ValueError(
                tr(
                    "{label}: U_iso が数値になっていません({u_iso})。"
                    "0.01 のように小数で書いてください",
                    label=self.label,
                    u_iso=self.u_iso,
                )
            )
        if self.u_aniso is not None and not np.all(np.isfinite(self.u_aniso)):
            raise ValueError(
                tr(
                    "{label}: 異方性変位パラメータが数値になっていません "
                    "{values}。小数で書いてください",
                    label=self.label,
                    values=self._fmt(self.u_aniso),
                )
            )

    @staticmethod
    def _fmt(values: FloatArray) -> str:
        return "(" + ", ".join("?" if not math.isfinite(v) else f"{v:g}" for v in values) + ")"

    @property
    def element(self) -> str:
        return split_species(self.species)[0]

    @property
    def charge(self) -> int:
        return split_species(self.species)[1]

    @property
    def is_anisotropic(self) -> bool:
        return self.u_aniso is not None

    @property
    def is_magnetic(self) -> bool:
        return self.moment is not None

    def _check_waves(self, cos_name: str, sin_name: str) -> None:
        """Fourier 係数の組を (N, 3) の配列にそろえる(片方だけなら、もう片方は 0)。"""
        c, s = getattr(self, cos_name), getattr(self, sin_name)
        if c is None and s is None:
            return
        given = [
            None if v is None else np.atleast_2d(np.asarray(v, dtype=np.float64)) for v in (c, s)
        ]
        shape = next(a.shape for a in given if a is not None)
        arrays: list[FloatArray] = [np.zeros(shape) if a is None else a for a in given]
        ok = all(a.ndim == 2 and a.shape == shape and a.shape[1] == 3 for a in arrays)
        if not ok or not all(np.all(np.isfinite(a)) for a in arrays):
            raise ValueError(
                tr(
                    "{label}: 変調の Fourier 係数は「高調波の数 × 3」の数値にしてください",
                    label=self.label,
                )
            )
        setattr(self, cos_name, arrays[0])
        setattr(self, sin_name, arrays[1])

    @property
    def has_displacement_wave(self) -> bool:
        """変位の変調(Fourier 係数)を持つか。"""
        return self.displacement_cos is not None

    @property
    def has_moment_wave(self) -> bool:
        """磁気モーメントの変調(Fourier 係数)を持つか。"""
        return self.moment_cos is not None

    @property
    def magnetic_ion(self) -> str:
        """磁気形状因子を引くイオンの名前(指定が無ければ散乱種)。"""
        return self.magnetic_form or self.species

    @property
    def b_iso(self) -> float:
        """B_iso = 8π^2 U_iso [Å^2]。"""
        return EIGHT_PI2 * self.u_iso

    def u_matrix(self) -> FloatArray:
        """U^{ij} を対称 3x3 行列で返す。等方性サイトでは例外(U_iso を使うこと)。"""
        if self.u_aniso is None:
            raise ValueError(
                tr("{label} は等方性サイトです。u_iso を使ってください", label=self.label)
            )
        u11, u22, u33, u12, u13, u23 = (float(v) for v in self.u_aniso)
        return np.array([[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]])

    def copy(self) -> AtomSite:
        """複製。入力の検査はやり直さない。

        精密化で 0〜1 の外に出た占有率(3 種以上の混合サイトの従属側)を持つサイトを複製すると、
        作り直すときの検査で ValueError になっていた(レビュー 2026-12-16 CR-1)。
        """
        out = _copy.copy(self)
        out.position = self.position.copy()
        if self.u_aniso is not None:
            out.u_aniso = self.u_aniso.copy()
        if self.moment is not None:
            out.moment = self.moment.copy()
        for name in ("displacement_cos", "displacement_sin", "moment_cos", "moment_sin"):
            value = getattr(self, name)
            if value is not None:
                setattr(out, name, value.copy())
        return out

    def __repr__(self) -> str:
        x, y, z = self.position
        if self.u_aniso is not None:
            adp = f"u_aniso={np.array2string(self.u_aniso, precision=4)}"
        else:
            adp = f"u_iso={self.u_iso:.4f}"
        return (
            f"AtomSite({self.label!r}, {self.species!r}, ({x:.4f}, {y:.4f}, {z:.4f}), "
            f"occ={self.occupancy:.3f}, {adp})"
        )
