"""中性子の束縛コヒーレント散乱長 b [fm]。

出典: V. F. Sears, Neutron News 3(3), 26-37 (1992)。
散乱長は角度に依存しない(点核)。磁気散乱は扱わない(将来)。
単位は fm (10^-15 m)。GSAS や FullProf の 10^-12 cm 単位とは 10 倍の関係。
"""

from __future__ import annotations

import logging

from kaisetsu.crystal.atoms import normalize_species, split_species
from kaisetsu.i18n import tr
from kaisetsu.scattering.tables import SEARS1992
from kaisetsu.scattering.tables.isotopes import SEARS1992_ISOTOPES

log = logging.getLogger(__name__)

#: 天然の組成のままでは中性子をよく吸収する元素(σ_abs が数十〜数万 barn)のうち、同位体の表に
#: 吸収の小さい同位体があるもの。中性子の試料はふつう同位体で作る(Sm・Eu・Dy は表に同位体が
#: 無く、案内しても選べないので入れない。Gemini のレビュー 2026-12-13)
STRONG_ABSORBERS = ("B", "Li", "Cd", "Gd")


def isotope_element(label: str) -> str:
    """同位体のラベル("11B"、"D")の元素記号。同位体でなければそのまま返す。"""
    key = label.strip()
    if key == "D":
        return "H"
    return key.lstrip("0123456789") or key


def isotopes_of(element: str) -> list[str]:
    """表にある element の同位体のラベル(質量数の順)。"""
    found = [k for k in SEARS1992_ISOTOPES if isotope_element(k) == element]
    return sorted(found, key=lambda k: int(k[: len(k) - len(element)] or 0))


class NeutronScatteringLengths:
    """中性子散乱長テーブル(Sears 1992。元素と、よく使う同位体)。"""

    @staticmethod
    def _row(key: str) -> tuple[float, float, float]:
        return SEARS1992[key] if key in SEARS1992 else SEARS1992_ISOTOPES[key]

    def resolve(self, species: str) -> str:
        key = species.strip()
        if key in SEARS1992 or key in SEARS1992_ISOTOPES:  # 'D'、'11B' などの同位体もそのまま
            return key
        key = normalize_species(species)
        if key in SEARS1992:
            return key
        el, _ = split_species(key)
        if el in SEARS1992:
            return el
        raise KeyError(tr("中性子散乱長テーブルに {species!r} がありません", species=species))

    def scattering_length(self, species: str) -> complex:
        """束縛コヒーレント散乱長 b_c [fm](複素数。吸収の強い核種では虚部あり)。"""
        re_, im_, _ = self._row(self.resolve(species))
        return complex(re_, im_)

    def absorption_cross_section(self, species: str) -> float:
        """吸収断面積 σ_abs [barn](2200 m/s, λ = 1.798 Å)。"""
        return self._row(self.resolve(species))[2]

    def __repr__(self) -> str:
        return "NeutronScatteringLengths(Sears1992)"
