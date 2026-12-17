"""磁気構造因子の GSAS-II 突き合わせ(GSASIIstrMath.MagStructureFactor2)。

参照値は `uv run python validation/gsas2/magnetic_reference.py`。

- GSAS-II の磁気 F² は (10⁻¹² cm)² 単位で、定数 γ r_e / 2 を 0.2695 × 10⁻¹² cm/μB に丸めている。
  こちらは fm² 単位で 2.69542 fm/μB なので、100 × (2.69542 / 2.695)² を掛けて比べる。
- 磁気形状因子は GSAS-II が使った値をそのまま渡す(係数の表の違いを比較に混ぜない)。
- F² を比べるのは軸が直交するケースだけ。斜交軸(単斜・六方)では GSAS-II 5.7.4 の値が
  手計算と合わない(六方晶の a 軸向きの強磁性で (100) の磁気の因子が 0 になる。正しくは
  sin² 30° = 1/4)。記録は docs/validation/magnetic_structure.md、斜交軸の式の確認は
  tests/unit/test_magnetic.py の手計算のテスト。
- 反射の一覧(本数、d、多重度)は全部のケースで比べる。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from kaisetsu.api import AtomSite, Lattice, SpaceGroup, Structure
from kaisetsu.reflections.hkl import generate_reflections
from kaisetsu.reflections.magnetic import magnetic_structure_factor_squared
from kaisetsu.scattering.magnetic import MAGNETIC_SCATTERING_LENGTH, magnetic_form_factor
from tests.conftest import load_reference

pytestmark = pytest.mark.validation

ORTHOGONAL = ("MnF2", "orthorhombic_general", "tetragonal_general", "cubic_general")
OBLIQUE = ("monoclinic_general", "hexagonal_ferromagnet_a", "hexagonal_general")

#: GSAS-II の (10⁻¹² cm)² と丸めた定数から、fm² と CODATA の定数への換算
G2_TO_FM2 = 100.0 * (MAGNETIC_SCATTERING_LENGTH / 2.695) ** 2


def _case(name: str) -> dict[str, Any]:
    ref = load_reference("magnetic_structure_factors")
    return next(c for c in ref["cases"] if c["name"] == name)


def _structure(case: dict[str, Any]) -> Structure:
    sg = SpaceGroup.from_magnetic_symops(case["operations"])
    sites = [
        AtomSite(label, ion, xyz, u_iso=u, moment=moment)
        for label, ion, xyz, u, moment in case["atoms"]
    ]
    return Structure(Lattice.from_parameters(case["cell"]), sg, sites)


def _form_override(case: dict[str, Any]) -> dict[str, np.ndarray]:
    """GSAS-II が使った磁気形状因子(イオンの書き方を 'Mn+2' から 'Mn2+' に直す)。"""
    out = {}
    for ion, values in zip(case["form_factor_ions"], case["form_factor"], strict=True):
        element, _, charge = ion.partition("+")
        out[f"{element}{charge}+"] = np.asarray(values, dtype=np.float64)
    return out


@pytest.mark.parametrize("name", ORTHOGONAL)
def test_magnetic_f2_matches_gsas2_in_orthogonal_cells(name: str) -> None:
    case = _case(name)
    assert case["orthogonal"]
    st = _structure(case)
    expected = np.asarray(case["f2_magnetic"]) * G2_TO_FM2
    f2 = magnetic_structure_factor_squared(st, case["hkl"], form_override=_form_override(case))
    assert np.count_nonzero(expected > 1e-6 * expected.max()) >= 10
    np.testing.assert_allclose(f2, expected, rtol=1e-10, atol=1e-12 * expected.max())


@pytest.mark.parametrize("name", ORTHOGONAL + OBLIQUE)
def test_magnetic_form_factor_matches_gsas2(name: str) -> None:
    """同梱の表の磁気形状因子(g = 2)が、GSAS-II が同じ反射で使った値と 2 × 10⁻³ 以内で合う。

    GSAS-II の表とは係数の丸めや版が少し違う(差の最大は Co2+ の 1.4 × 10⁻³)。
    """
    case = _case(name)
    s = 0.5 / np.asarray(case["d"])
    for ion, values in _form_override(case).items():
        np.testing.assert_allclose(magnetic_form_factor(ion).value(s), values, atol=2e-3)


@pytest.mark.parametrize("name", ORTHOGONAL)
def test_magnetic_f2_with_the_bundled_table_matches_gsas2(name: str) -> None:
    """表の磁気形状因子で通しで計算した磁気 F² も、GSAS-II と 0.5% 以内(形状因子の表の差の分)。"""
    case = _case(name)
    expected = np.asarray(case["f2_magnetic"]) * G2_TO_FM2
    f2 = magnetic_structure_factor_squared(_structure(case), case["hkl"])
    np.testing.assert_allclose(f2, expected, rtol=5e-3, atol=5e-3 * expected.max())


@pytest.mark.parametrize("name", ORTHOGONAL + OBLIQUE)
def test_magnetic_reflection_list_matches_gsas2(name: str) -> None:
    """磁気の消滅則で残る反射の本数、d、多重度(代表の hkl の選び方は違ってよい)。"""
    case = _case(name)
    st = _structure(case)
    d_ref = np.asarray(case["d"])
    refl = generate_reflections(st.lattice, st.spacegroup, float(d_ref.min()) - 1e-9, magnetic=True)
    assert len(refl) == len(d_ref)
    mine = sorted(zip(np.round(refl.d, 6), refl.multiplicity.tolist(), strict=True))
    theirs = sorted(zip(np.round(d_ref, 6), case["multiplicity"], strict=True))
    np.testing.assert_allclose([m[0] for m in mine], [t[0] for t in theirs], atol=2e-6)
    assert int(refl.multiplicity.sum()) == int(np.sum(case["multiplicity"]))

    # 同じ d に多重度の違う反射が重なると並びが入れ替わりうるので、d ごとの多重度の合計で比べる
    def per_d(pairs: list[tuple[Any, Any]]) -> dict[float, int]:
        out: dict[float, int] = {}
        for d, m in pairs:
            key = round(float(d), 4)
            out[key] = out.get(key, 0) + int(m)
        return out

    assert per_d(mine) == per_d(theirs)
