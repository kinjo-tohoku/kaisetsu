"""コードレビュー(2026-12-12)CR-1: International Tables(1992)の Ru4+ / Bi5+ の係数の誤り。

記録: docs/validation/review_2026-12-12.md。
"""

from __future__ import annotations

import numpy as np
import pytest

from kaisetsu.crystal.atoms import split_species
from kaisetsu.scattering.tables import IT1992
from kaisetsu.scattering.xray import XrayScatteringFactors

#: 高角でも中性原子と大きく違って当然のイオン(電子の数が倍・半分)
EXPECTED_DIFFERENT = ("H1-", "Be2+")


def test_ions_approach_neutral_atoms_at_high_angle() -> None:
    """外側の電子だけが違うので、sinθ/λ = 1.0〜1.5 Å⁻¹ ではイオンと中性原子が 3% 以内。"""
    sf = XrayScatteringFactors("it1992")
    s = np.array([1.0, 1.25, 1.5])
    bad = []
    for key in IT1992:
        try:
            el, q = split_species(key)
        except ValueError:
            continue
        if q == 0 or el not in IT1992 or key in EXPECTED_DIFFERENT:
            continue
        rel = float(np.max(np.abs(sf.f0(key, s) - sf.f0(el, s)) / sf.f0(el, s)))
        if rel > 0.03:
            bad.append((key, round(rel, 3)))
    assert bad == []


@pytest.mark.parametrize(("ion", "electrons"), [("Ru4+", 40), ("Bi5+", 78)])
def test_replaced_ions_keep_their_electron_count(ion: str, electrons: int) -> None:
    sf = XrayScatteringFactors("it1992")
    assert sf.f0(ion, np.array([0.0]))[0] == pytest.approx(electrons, abs=0.05)
