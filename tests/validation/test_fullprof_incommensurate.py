"""非整合の磁気構造(スピン密度波、らせん、サイクロイド)の磁気 F² の FullProf 突き合わせ。

参照値は `uv run python validation/fullprof/incommensurate_reference.py`(FullProf.2k の .out の
反射の表から F² = Icalc / (Scale × 多重度 × Lorentz 因子))。

- FullProf は伝播ベクトル k と Fourier 係数で書く: m_lj = R_j cos{2π(k·R_l + φ_j)} +
  I_j sin{2π(k·R_l + φ_j)}。こちらは変調関数 M_j(x) = Mc_j cos(2πx) + Ms_j sin(2πx)、
  x = q·(R_l + r_j) で書くので、R = Mc、I = Ms、φ_j = q·r_j が同じ構造になる。
- FullProf の磁気 F² は (10⁻¹² cm)² 単位、こちらは fm² なので 100 で割って比べる。尺度は合わせない。
- 斜交軸(単斜・六方)、モーメントと q が一般の向きのケース、原子 2 個で振幅と位相が違うケース
  (正弦の係数の符号の約束が違えば合わない)を含む。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from kaisetsu.api import AtomSite, Lattice, SpaceGroup, Structure
from kaisetsu.crystal.modulation import Modulation
from kaisetsu.reflections.modulated import modulated_magnetic_f2
from tests.conftest import load_reference

pytestmark = pytest.mark.validation

CASES = (
    "sdw_longitudinal",
    "sdw_general",
    "helix",
    "cycloid_elliptical",
    "monoclinic_two_atoms",
    "hexagonal_inplane",
)


def _reference() -> dict[str, Any]:
    ref = load_reference("incommensurate_fullprof")
    assert isinstance(ref, dict)
    return ref


def _structure(case: dict[str, Any], sine_sign: float = 1.0) -> Structure:
    sites = [
        AtomSite(
            label,
            ion,
            xyz,
            u_iso=u_iso,
            moment_cos=[cos],
            moment_sin=[[sine_sign * v for v in sin]],
        )
        for label, _symbol, ion, xyz, u_iso, cos, sin in case["atoms"]
    ]
    return Structure(
        Lattice.from_parameters(case["cell"]),
        SpaceGroup.from_symbol("P 1"),
        sites,
        modulation=Modulation(np.array(case["k"])),
    )


def _case(name: str) -> dict[str, Any]:
    by_name = {c["name"]: c for c in _reference()["cases"]}
    assert set(by_name) == set(CASES)
    case = by_name[name]
    assert isinstance(case, dict)
    return case


@pytest.mark.parametrize("name", CASES)
def test_satellite_f2_matches_fullprof(name: str) -> None:
    case = _case(name)
    hkl = np.array(case["hkl"])
    sat = np.array(case["satellite"])
    fullprof = np.array(case["f2"])
    resolution = np.array(case["f2_resolution"])  # Icalc の印字の桁
    assert len(hkl) > 300 and set(sat.tolist()) == {-1, 1}
    mine = modulated_magnetic_f2(_structure(case), hkl, sat) / 100.0
    np.testing.assert_allclose(mine, fullprof, atol=2e-6 * fullprof.max() + 2 * resolution.max())
    strong = fullprof > 0.05 * fullprof.max()
    ratio = mine[strong] / fullprof[strong]
    assert abs(ratio.mean() - 1.0) < 5e-6 and ratio.std() < 5e-6


def test_reflection_positions_match_fullprof() -> None:
    """衛星反射の d(H + m q から)が FullProf の表の d と合う。"""
    for name in CASES:
        case = _case(name)
        st = _structure(case)
        assert st.modulation is not None
        vec = np.array(case["hkl"]) + np.array(case["satellite"])[:, None] * st.modulation.q
        d = 1.0 / np.sqrt(st.lattice.inverse_d_squared(vec))
        np.testing.assert_allclose(d, np.array(case["d"]), atol=2e-6)


def test_sine_sign_convention_is_checked_by_the_two_atom_case() -> None:
    """正弦の係数の符号を逆にすると、原子 2 個のケースは合わなくなる(約束の確認になっている)。"""
    case = _case("monoclinic_two_atoms")
    hkl, sat = np.array(case["hkl"]), np.array(case["satellite"])
    fullprof = np.array(case["f2"])
    flipped = modulated_magnetic_f2(_structure(case, sine_sign=-1.0), hkl, sat) / 100.0
    strong = fullprof > 0.05 * fullprof.max()
    assert (flipped[strong] / fullprof[strong]).std() > 0.1
