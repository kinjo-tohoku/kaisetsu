"""単位胞質量・密度と、多相の重量分率。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import CWInstrument, PowderData, Project, Radiation
from kaisetsu.crystal.cif import read_structure
from kaisetsu.refine.fractions import Microabsorption, fraction_jacobians, weight_fractions


def test_cell_mass_and_density(diamond_cif: Path, pbso4_cif: Path) -> None:
    dia = read_structure(diamond_cif)
    assert dia.cell_mass() == pytest.approx(8 * 12.011, rel=1e-3)
    assert dia.density() == pytest.approx(3.52, abs=0.02)
    pbso4 = read_structure(pbso4_cif)
    assert pbso4.cell_mass() == pytest.approx(4 * 303.26, rel=1e-3)
    assert pbso4.density() == pytest.approx(6.3, abs=0.2)


def test_phase_fractions(diamond_cif: Path, pbso4_cif: Path) -> None:
    proj = Project()
    proj.add_phase(read_structure(diamond_cif), name="C")
    proj.add_phase(read_structure(pbso4_cif), name="PbSO4")
    x = np.arange(10.0, 60.0, 0.05)
    y = np.full_like(x, 100.0)
    proj.add_histogram(
        PowderData(x, y, 1 / y), CWInstrument(Radiation.xray(1.5406)), n_background=2
    )
    proj.params["h0:C:scale"].value = 2.0
    proj.params["h0:PbSO4:scale"].value = 1.0
    fr = proj.phase_fractions(0)
    m_c = 8 * 12.011
    m_p = 4 * 303.26
    w_c = 2.0 * m_c / (2.0 * m_c + m_p)
    assert fr["C"][0] == pytest.approx(w_c, rel=1e-3)
    assert fr["PbSO4"][0] == pytest.approx(1 - w_c, rel=1e-3)
    assert sum(w for w, _ in fr.values()) == pytest.approx(1.0)
    # 標準不確かさは直近の精密化の共分散から出す(test_phase_fraction_esd.py)。精密化の前は無い
    assert fr["C"][1] is None
    assert fr["PbSO4"][1] is None
    assert "重量分率" in proj.summary()


def test_site_masses_sum_to_cell_mass(pbso4_cif: Path) -> None:
    st = read_structure(pbso4_cif)
    occupancy = np.array([s.occupancy for s in st.sites])
    assert float(occupancy @ st.site_masses()) == pytest.approx(st.cell_mass(), rel=1e-12)


def _micro() -> Microabsorption:
    return Microabsorption(
        mu=np.array([150.0, 2400.0, 600.0]),
        volume=np.array([160.0, 121.0, 80.0]),
        radius=np.array([5.0e-4, 2.0e-4, 0.0]),
    )


def test_weight_fractions_formula() -> None:
    s = np.array([2.0, 1.0, 0.3])
    m = np.array([96.0, 1213.0, 400.0])
    w = weight_fractions(s, m)
    assert w == pytest.approx(s * m / np.sum(s * m), rel=1e-14)
    assert float(np.sum(weight_fractions(s, m, _micro()))) == pytest.approx(1.0)
    # 吸収の強い相(2 番目)は、補正すると重量分率が上がる
    assert weight_fractions(s, m, _micro())[1] > w[1]
    assert np.all(weight_fractions([0.0, 0.0, 0.0], m) == 0.0)


@pytest.mark.parametrize("micro", [None, _micro()], ids=["plain", "brindley"])
def test_fraction_jacobians(micro: Microabsorption | None) -> None:
    """微分は式どおりで、重量分率の和が 1 なので列ごとの和は 0(C_W の行の和が 0 になる)。"""
    s = np.array([2.0, 1.0, 0.3])
    m = np.array([96.0, 1213.0, 400.0])
    by_scale, by_mass = fraction_jacobians(s, m, micro)
    assert np.max(np.abs(by_scale.sum(axis=0) * s)) < 1e-9
    assert np.max(np.abs(by_mass.sum(axis=0) * m)) < 1e-9
    if micro is None:
        total = float(np.sum(s * m))
        w = s * m / total
        reduced = np.eye(3) - w[:, None]
        assert by_scale == pytest.approx(reduced * m[None, :] / total, rel=1e-7, abs=1e-12)
        assert by_mass == pytest.approx(reduced * s[None, :] / total, rel=1e-7, abs=1e-14)
    else:
        # スケール因子を全部同じ比で変えても重量分率は変わらない
        assert np.max(np.abs(by_scale @ s)) < 1e-9


def test_fraction_jacobians_with_zero_scale() -> None:
    """スケール因子が 0 の相があっても微分が取れる(刻みを他の相の大きさから決める)。"""
    s = np.array([1.0, 0.0])
    m = np.array([100.0, 300.0])
    by_scale, _ = fraction_jacobians(s, m)
    assert by_scale[1, 1] == pytest.approx(m[1] / (s[0] * m[0]), rel=1e-6)
    assert by_scale[0, 1] == pytest.approx(-m[1] / (s[0] * m[0]), rel=1e-6)
