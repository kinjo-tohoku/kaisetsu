"""磁気構造因子の FullProf 突き合わせ(FullProf.2k 8.50 の .out の反射の表)。

参照値は `uv run python validation/fullprof/magnetic_reference.py`。

- FullProf の磁気 F² は (10⁻¹² cm)² 単位、こちらは fm² なので 100 で割って比べる。定数 γ r_e / 2 は
  FullProf も丸めていない値で、比は 1 になる(GSAS-II は 0.2695 に丸めている)。
- 磁気形状因子は両方とも自分の表の係数を使う(同じ出典の係数なので、表の写し間違いも分かる)。
- ケースごとに 2 通り: "p1"(磁気原子を全部並べる。式だけの比較)と "sym"(サイト 1 つと全部の
  対称操作。対称操作によるモーメントの変換も FullProf に任せる)。
- 斜交軸(単斜・六方)も比べる。六方晶の a 軸向きの強磁性は、GSAS-II 5.7.4 が手計算と合わなかった例。
- 希土類の Ho3+・Nd3+ は、FullProf が双極子近似の全体をまとめた係数(JHO3、JND3)、こちらが
  ⟨j0⟩ + (2/g − 1)⟨j2⟩ なので、係数の当てはめの違いの分(F² の最大の 0.5% 以内)だけ違う。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from kaisetsu.api import AtomSite, Lattice, SpaceGroup, Structure
from kaisetsu.crystal.atoms import split_species
from kaisetsu.reflections.magnetic import magnetic_structure_factor_squared
from kaisetsu.scattering.magnetic import magnetic_form_factor
from kaisetsu.scattering.tables.brown_magnetic import BROWN_MAGNETIC
from tests.conftest import load_reference

pytestmark = pytest.mark.validation

#: 3d、Ce3+(まとめた係数 J)、金属の Fe、U4+(g = 2 として ⟨j0⟩ だけ): 丸めの範囲で一致するケース
EXACT = (
    "MnF2",
    "orthorhombic_general",
    "tetragonal_general",
    "cubic_general",
    "monoclinic_general",
    "hexagonal_ferromagnet_a",
    "hexagonal_general",
    "monoclinic_Ce3+",
    "tetragonal_Fe0",
    "cubic_U4+",
)
#: FullProf は J の係数、こちらは ⟨j0⟩ と ⟨j2⟩ の係数を使うケース
DIPOLE = ("hexagonal_Ho3+", "orthorhombic_Nd3+")
MODES = ("p1", "sym")


def _case(name: str, mode: str) -> dict[str, Any]:
    ref = load_reference("magnetic_fullprof")
    return next(c for c in ref["cases"] if c["name"] == name and c["mode"] == mode)


def _structure(case: dict[str, Any]) -> Structure:
    sg = SpaceGroup.from_magnetic_symops(case["operations"])
    sites = []
    for label, ion, xyz, u, moment in case["atoms"]:
        element = ion[:-1] if ion.endswith("0") else split_species(ion)[0]
        site = AtomSite(label, element, xyz, u_iso=u, moment=moment, magnetic_form=ion)
        site.lande_g = float(case["lande_g"])
        sites.append(site)
    return Structure(Lattice.from_parameters(case["cell"]), sg, sites)


def _f2(case: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(kaisetsu の |F_M⊥|²、FullProf の F²、FullProf の出力の丸めの幅)。単位は (10⁻¹² cm)²。"""
    mine = magnetic_structure_factor_squared(_structure(case), case["hkl"]) / 100.0
    return mine, np.asarray(case["f2"]), np.asarray(case["f2_resolution"])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", EXACT)
def test_magnetic_f2_matches_fullprof(name: str, mode: str) -> None:
    case = _case(name, mode)
    mine, theirs, resolution = _f2(case)
    assert len(theirs) > 100 and np.count_nonzero(theirs > 0.01 * theirs.max()) > 50
    # 丸めの幅 + F² の最大の 3 × 10⁻⁶(Scale と CORR の桁)
    assert np.all(np.abs(mine - theirs) <= resolution + 3e-6 * theirs.max())
    big = theirs > 0.05 * theirs.max()
    assert np.mean(mine[big] / theirs[big]) == pytest.approx(1.0, abs=2e-5)  # 定数の違いが無い


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", DIPOLE)
def test_rare_earth_dipole_form_factor_is_close_to_fullprof(name: str, mode: str) -> None:
    case = _case(name, mode)
    mine, theirs, _resolution = _f2(case)
    assert np.max(np.abs(mine - theirs)) < 5e-3 * theirs.max()
    big = theirs > 0.05 * theirs.max()
    assert np.mean(mine[big] / theirs[big]) == pytest.approx(1.0, abs=0.01)


def test_hexagonal_ferromagnet_follows_the_sine_squared_rule_in_fullprof_too() -> None:
    """六方晶の a 軸向きの強磁性: (100) と (010) の磁気 F² の比が sin² 30° / sin² 90° = 1/4。"""
    case = _case("hexagonal_ferromagnet_a", "sym")
    f2 = {tuple(h): v for h, v in zip(case["hkl"], case["f2"], strict=True)}
    # 同じ d なので磁気形状因子は共通。FullProf の「P -1」の一覧にある方の符号で引く
    f100 = f2.get((1, 0, 0), f2.get((-1, 0, 0)))
    f010 = f2.get((0, 1, 0), f2.get((0, -1, 0)))
    assert f100 is not None and f010 is not None
    assert f100 / f010 == pytest.approx(0.25, abs=1e-4)


def test_bundled_table_matches_the_fullprof_table_for_every_ion() -> None:
    """同梱の表の 97 イオン全部で、係数が FullProf の内部の表(出力に小数 4 桁で出る)と同じ。

    ⟨j0⟩ と ⟨j2⟩ のあるイオンは FullProf の ⟨j0⟩(M…)と、Ce3+・Pr3+ はまとめた係数(J…)と比べる。
    """
    table = load_reference("magnetic_fullprof")["form_factor_table"]
    assert set(table) == set(BROWN_MAGNETIC) and len(table) == 97
    for ion, entry in table.items():
        j0, j2 = BROWN_MAGNETIC[ion]
        assert entry["symbol"].startswith("J" if j2 is None else "M"), ion
        np.testing.assert_allclose(j0, entry["coefficients"], atol=6e-5, err_msg=ion)


@pytest.mark.parametrize("name", EXACT + DIPOLE)
def test_form_factor_coefficients_match_fullprof(name: str) -> None:
    """FullProf が出力に書く磁気形状因子の係数(小数 4 桁)が、同梱の表と同じ。"""
    case = _case(name, "sym")
    ((symbol, coefficients),) = case["form_factor_coefficients"].items()
    assert symbol == case["fullprof_type"]
    ion = case["atoms"][0][1]
    ff = magnetic_form_factor(ion)
    if symbol.startswith("J") and ff.j2 is not None:
        return  # FullProf はまとめた係数 J、こちらは ⟨j0⟩ と ⟨j2⟩(係数どうしは比べられない)
    np.testing.assert_allclose(ff.j0, coefficients, atol=6e-5)
