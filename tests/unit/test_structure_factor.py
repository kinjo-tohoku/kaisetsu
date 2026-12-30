from dataclasses import replace

import numpy as np
import pytest

from kaisetsu.crystal import AtomSite, Lattice, SpaceGroup, Structure
from kaisetsu.reflections import generate_reflections, structure_factors
from kaisetsu.reflections.structure_factor import (
    powder_f2_derivatives,
    powder_structure_factor_squared,
)
from kaisetsu.scattering import NeutronScatteringLengths, Radiation, XrayScatteringFactors

NEUTRON = Radiation.neutron(1.5)


def _nacl() -> Structure:
    return Structure(
        Lattice.cubic(5.64),
        SpaceGroup.from_symbol("Fm-3m"),
        [AtomSite("Na", "Na", [0, 0, 0]), AtomSite("Cl", "Cl", [0.5, 0.5, 0.5])],
        name="NaCl",
    )


def test_nacl_neutron_analytic() -> None:
    st = _nacl()
    nt = NeutronScatteringLengths()
    b_na, b_cl = nt.scattering_length("Na").real, nt.scattering_length("Cl").real
    f = structure_factors(st, [[2, 0, 0], [1, 1, 1], [2, 2, 0], [3, 1, 1]], NEUTRON)
    assert f[0].real == pytest.approx(4 * (b_na + b_cl))
    assert f[1].real == pytest.approx(4 * (b_na - b_cl))
    assert f[2].real == pytest.approx(4 * (b_na + b_cl))
    assert f[3].real == pytest.approx(4 * (b_na - b_cl))
    assert np.allclose(f.imag, 0.0)


def test_diamond_basis_extinction_and_ratios() -> None:
    st = Structure(
        Lattice.cubic(3.567), SpaceGroup.from_symbol("Fd-3m"), [AtomSite("C", "C", [0, 0, 0])]
    )
    f2 = (
        np.abs(
            structure_factors(st, [[1, 1, 1], [2, 2, 0], [2, 2, 2], [4, 0, 0], [3, 1, 1]], NEUTRON)
        )
        ** 2
    )
    b = NeutronScatteringLengths().scattering_length("C").real
    assert f2[0] == pytest.approx(32 * b**2)
    assert f2[1] == pytest.approx(64 * b**2)
    assert f2[2] == pytest.approx(0.0, abs=1e-9)  # 222 は基底で消える
    assert f2[3] == pytest.approx(64 * b**2)
    assert f2[4] == pytest.approx(32 * b**2)


def test_isotropic_debye_waller() -> None:
    u = 0.02
    st = Structure(
        Lattice.cubic(4.0),
        SpaceGroup.from_symbol("Pm-3m"),
        [AtomSite("Fe", "Fe", [0, 0, 0], u_iso=u)],
    )
    hkl = np.array([[1, 0, 0], [2, 0, 0], [2, 2, 2]])
    f = structure_factors(st, hkl, NEUTRON).real
    b = NeutronScatteringLengths().scattering_length("Fe").real
    d = st.lattice.d_spacing(hkl)
    assert np.allclose(f, b * np.exp(-2 * np.pi**2 * u / d**2))


def test_anisotropic_equals_isotropic_when_equivalent() -> None:
    u = 0.015
    # 立方晶: U11=U22=U33=U, 非対角 0
    iso = Structure(
        Lattice.cubic(4.0),
        SpaceGroup.from_symbol("P1"),
        [AtomSite("Fe", "Fe", [0.1, 0.2, 0.3], u_iso=u)],
    )
    ani = Structure(
        Lattice.cubic(4.0),
        SpaceGroup.from_symbol("P1"),
        [AtomSite("Fe", "Fe", [0.1, 0.2, 0.3], u_aniso=[u, u, u, 0, 0, 0])],
    )
    hkl = generate_reflections(iso.lattice, iso.spacegroup, 1.0).hkl
    assert np.allclose(structure_factors(iso, hkl, NEUTRON), structure_factors(ani, hkl, NEUTRON))
    # 六方晶: 等方性に相当する U^{ij} は U12 = U/2
    lat = Lattice.hexagonal(3.0, 5.0)
    iso_h = Structure(
        lat, SpaceGroup.from_symbol("P1"), [AtomSite("Fe", "Fe", [0.1, 0.2, 0.3], u_iso=u)]
    )
    ani_h = Structure(
        lat,
        SpaceGroup.from_symbol("P1"),
        [AtomSite("Fe", "Fe", [0.1, 0.2, 0.3], u_aniso=[u, u, u, u / 2, 0, 0])],
    )
    hkl = generate_reflections(lat, iso_h.spacegroup, 1.0).hkl
    assert np.allclose(
        structure_factors(iso_h, hkl, NEUTRON), structure_factors(ani_h, hkl, NEUTRON)
    )


def test_laue_equivalents_have_equal_magnitude(pbso4_cif) -> None:
    st = Structure.from_cif(str(pbso4_cif))
    xray = Radiation.characteristic("Cu", kalpha2=False)
    for hkl in ([1, 2, 1], [2, 1, 1], [3, 1, 2]):
        eq = st.spacegroup.laue_equivalents(hkl)
        f = structure_factors(st, eq, xray)
        assert np.allclose(np.abs(f), np.abs(f[0]))
    # 占有率は線形に効く
    st2 = st.copy()
    st2.sites[0].occupancy = 0.5
    f_full = structure_factors(st, [[2, 0, 0]], NEUTRON)
    f_half = structure_factors(st2, [[2, 0, 0]], NEUTRON)
    st_no_pb = st.copy()
    st_no_pb.sites[0].occupancy = 0.0
    f_none = structure_factors(st_no_pb, [[2, 0, 0]], NEUTRON)
    assert f_half == pytest.approx(0.5 * (f_full + f_none))


def test_xray_uses_form_factor_and_anomalous() -> None:
    st = Structure(
        Lattice.cubic(4.0), SpaceGroup.from_symbol("Pm-3m"), [AtomSite("Fe", "Fe", [0, 0, 0])]
    )
    xray = Radiation.characteristic("Cu", kalpha2=False)
    hkl = np.array([[1, 0, 0], [2, 2, 0]])
    f = structure_factors(st, hkl, xray)
    xr = XrayScatteringFactors()
    s = 1.0 / (2.0 * st.lattice.d_spacing(hkl))
    expected = xr.f0("Fe", s) + xr.anomalous("Fe", xray.wavelength)
    assert np.allclose(f, expected)
    # 異常分散の上書き
    f2 = structure_factors(st, hkl, xray, anomalous={"Fe": 0j})
    assert np.allclose(f2, xr.f0("Fe", s))
    # f0 の上書き
    f3 = structure_factors(st, hkl, xray, anomalous={"Fe": 0j}, f0_override={"Fe": [10.0, 5.0]})
    assert np.allclose(f3, [10.0, 5.0])


# ---------------------------------------------------------------- 微分
CU = Radiation.characteristic("Cu")
_DERIVATIVE_CASES = {
    # 一般位置。異方性と、占有率が 1 でない等方性のサイト
    "P21/c": (
        Structure(
            Lattice.monoclinic(5.1, 7.3, 9.2, 101.0),
            SpaceGroup.from_symbol("P 1 21/c 1"),
            [
                AtomSite("Pb", "Pb", [0.10, 0.22, 0.31], u_aniso=np.array(
                    [0.006, 0.009, 0.004, 0.001, -0.001, 0.0005])),
                AtomSite("O", "O", [0.40, 0.05, 0.70], u_iso=0.01, occupancy=0.8),
            ],
        ),
        CU,
        1.1,
    ),
    # 中心対称でなく f'' が効く(Friedel 対の平均)。六方軸の特殊位置
    "P63mc": (
        Structure(
            Lattice.hexagonal(3.25, 5.21),
            SpaceGroup.from_symbol("P 63 m c"),
            [
                AtomSite("Zn", "Zn", [1 / 3, 2 / 3, 0.0], u_aniso=np.array(
                    [0.007, 0.007, 0.009, 0.0035, 0.0, 0.0])),
                AtomSite("O", "O", [1 / 3, 2 / 3, 0.382], u_iso=0.006),
            ],
        ),
        CU,
        0.8,
    ),
    "P42/mnm、中性子": (
        Structure(
            Lattice.tetragonal(4.594, 2.959),
            SpaceGroup.from_symbol("P42/mnm"),
            [
                AtomSite("Ti", "Ti", [0, 0, 0], u_aniso=np.array(
                    [0.006, 0.006, 0.005, -0.0004, 0.0, 0.0])),
                AtomSite("O", "O", [0.305, 0.305, 0], u_iso=0.008, occupancy=0.95),
            ],
        ),
        NEUTRON,
        0.7,
    ),
}  # fmt: skip


def _five_point(values: list[np.ndarray], h: float) -> np.ndarray:
    """2h, h, -h, -2h での値から、1 階微分(5 点の中心差分)。"""
    return (8.0 * (values[1] - values[2]) - (values[0] - values[3])) / (12.0 * h)


@pytest.mark.parametrize("case", _DERIVATIVE_CASES)
def test_f2_derivatives_match_finite_differences(case: str) -> None:
    """座標・占有率・U の微分が、対称性の拘束の範囲で差分と合うこと。"""
    from kaisetsu.api import Project

    st, rad, d_min = _DERIVATIVE_CASES[case]
    hkl = generate_reflections(st.lattice, st.spacegroup, d_min).hkl
    table = powder_f2_derivatives(st, hkl, rad)
    proj = Project("d")
    proj.add_phase(st.copy(), name="P")
    params = proj.build_parameters()
    moved = proj.phases["P"].structure
    labels = [s.label for s in moved.sites]
    names = [q.name for q in params if q.tie is None and not q.locked and ":cell:" not in q.name]
    assert len(names) >= 6
    for name in names:
        expected = np.zeros(len(hkl))
        for q in params:
            c = proj._linear_dependence(q.name, {name: 0}).get(name, 0.0)
            if c:
                _phase, site, tag = q.name.split(":")
                expected += c * table.sites[labels.index(site), tag]
        value, h, values = params[name].value, 1e-5, []
        for k in (2, 1, -1, -2):
            params[name].value = value + k * h
            params.evaluate_ties()
            params.apply_all()
            values.append(powder_structure_factor_squared(moved, hkl, rad))
        params[name].value = value
        params.evaluate_ties()
        params.apply_all()
        num = _five_point(values, h)
        assert np.abs(expected - num).max() < 1e-8 * max(np.abs(num).max(), 1.0), name


@pytest.mark.parametrize("case", _DERIVATIVE_CASES)
def test_f2_change_with_the_lattice(case: str) -> None:
    st, rad, d_min = _DERIVATIVE_CASES[case]
    hkl = generate_reflections(st.lattice, st.spacegroup, d_min).hkl
    table = powder_f2_derivatives(st, hkl, rad, sites=())
    assert table.sites == {}
    for name in ("a", "b", "c", "alpha", "beta", "gamma"):
        h = 1e-5
        by_formula, values = [], []
        for k in (2, 1, -1, -2):
            other = st.copy()
            other.lattice = replace(st.lattice, **{name: getattr(st.lattice, name) + k * h})
            by_formula.append(table.f2_change(other.lattice, hkl))
            values.append(powder_structure_factor_squared(other, hkl, rad))
        num = _five_point(values, h)
        err = np.abs(_five_point(by_formula, h) - num).max()
        assert err < 1e-6 * np.abs(num).max(), (name, err)


def test_f2_derivatives_do_not_depend_on_chunks_and_respect_overrides() -> None:
    st, rad, d_min = _DERIVATIVE_CASES["P21/c"]
    hkl = generate_reflections(st.lattice, st.spacegroup, d_min).hkl
    whole = powder_f2_derivatives(st, hkl, rad)
    pieces = powder_f2_derivatives(st, hkl, rad, chunk=7)
    for key, values in whole.sites.items():
        assert np.allclose(values, pieces.sites[key], rtol=1e-12)
    assert np.allclose(whole.by_inv_d2, pieces.by_inv_d2, rtol=1e-12)
    assert np.allclose(whole.by_reciprocal, pieces.by_reciprocal, rtol=1e-12)
    # 散乱因子を定数に差し替えると、1/d² には温度因子だけを通して効く
    fixed = powder_f2_derivatives(st, hkl, rad, override={"Pb": 80.0 + 1j, "O": 8.0})
    other = st.copy()
    other.lattice = replace(st.lattice, b=st.lattice.b + 1e-6)
    change = powder_structure_factor_squared(other, hkl, rad, override={"Pb": 80.0 + 1j, "O": 8.0})
    change -= powder_structure_factor_squared(st, hkl, rad, override={"Pb": 80.0 + 1j, "O": 8.0})
    assert np.allclose(
        fixed.f2_change(other.lattice, hkl), change, atol=2e-6 * np.abs(change).max()
    )
