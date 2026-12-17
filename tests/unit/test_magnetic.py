"""磁気構造: 時間反転つきの対称操作、モーメントの展開と拘束、磁気構造因子、magCIF、精密化。

GSAS-II との突き合わせは `tests/validation/test_gsas2_magnetic.py`。ここでは式から直接言える
こと(強磁性の sin² 則、反体心の反強磁性の消滅則、斜交軸でのモーメントの向き、等価な反射の強度)
と、読み書き・パラメータ・精密化を確かめる。
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import gemmi
import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    CWInstrument,
    Lattice,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
)
from kaisetsu.crystal.cif import write_structure
from kaisetsu.io.pdcif_export import write_pdcif
from kaisetsu.io.project import clone_project, load_project, save_project
from kaisetsu.mem.mpf import observed_structure_factors
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.refine.constraints import moment_constraint
from kaisetsu.refine.recipe import standard_recipe
from kaisetsu.reflections.hkl import generate_reflections
from kaisetsu.reflections.magnetic import (
    magnetic_structure_factor_squared,
    magnetic_structure_factors,
)
from kaisetsu.reflections.structure_factor import powder_structure_factor_squared
from kaisetsu.scattering import magnetic as magff
from kaisetsu.scattering.magnetic import (
    MAGNETIC_SCATTERING_LENGTH as P,
)
from kaisetsu.scattering.magnetic import (
    MagneticFormFactor,
    default_lande_g,
    known_magnetic_ions,
    magnetic_form_factor,
    magnetic_ions_of,
    register_magnetic_form_factor,
    resolve_magnetic_ion,
)

#: テスト用の磁気形状因子(f(0) = 1 で、s とともに減る。実在のイオンの値ではない)
TEST_ION = "TestIon"
TEST_J0 = (0.4, 12.0, 0.6, 5.0, 0.0, 0.0, 0.0)

ANTI_I = ["x,y,z,+1", "x+1/2,y+1/2,z+1/2,-1"]


@pytest.fixture(autouse=True)
def _test_ion() -> Iterator[None]:
    before = dict(magff._TABLE)
    register_magnetic_form_factor(TEST_ION, TEST_J0)
    register_magnetic_form_factor("Flat", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))  # f = 1
    yield
    magff._TABLE.clear()
    magff._TABLE.update(before)


def _afm(moment: tuple[float, float, float] = (0.0, 0.0, 2.0), ion: str = "Flat") -> Structure:
    """正方晶の反体心の反強磁性: (0,0,0) に +m、(1/2,1/2,1/2) に −m。"""
    sg = SpaceGroup.from_magnetic_symops(["x,y,z,+1"], ANTI_I, name="P_I 1")
    site = AtomSite("Mn", "Mn2+", [0, 0, 0], u_iso=0.004, moment=moment, magnetic_form=ion)
    return Structure(Lattice.from_parameters([4.0, 4.0, 6.0, 90, 90, 90]), sg, [site], name="afm")


# ---------------------------------------------------------------- 対称操作
def test_time_reversal_of_listed_and_generated_operations() -> None:
    sg = SpaceGroup.from_magnetic_symops(["x,y,z,+1"], ANTI_I, name="P_I 1")
    assert [(op.triplet, op.time_reversal) for op in sg.operations] == [
        ("x,y,z", 1),
        ("x+1/2,y+1/2,z+1/2", -1),
    ]
    assert sg.has_time_reversal and sg.magnetic_name == "P_I 1"
    assert sg.time_reversals.tolist() == [1, -1]
    # 生成元だけ書いても、積の時間反転が決まる(2 × 2' = 2')
    gen = SpaceGroup.from_magnetic_symops(["x,y,z,+1", "-x,-y,z,+1", "x,-y,-z,-1"])
    theta = {op.triplet: op.time_reversal for op in gen.operations}
    assert theta == {"x,y,z": 1, "-x,-y,z": 1, "x,-y,-z": -1, "-x,y,-z": -1}
    # 時間反転を無視した群としては普通の空間群
    assert gen.symbol.replace(" ", "").startswith("P222")
    plain = SpaceGroup.from_symbol("P 2 2 2")
    assert not plain.has_time_reversal and plain.time_reversals.tolist() == [1, 1, 1, 1]
    assert gen != plain  # 時間反転が違えば別の群


def test_grey_groups_and_bad_operations_are_refused() -> None:
    with pytest.raises(ValueError, match="時間反転だけが違う"):
        SpaceGroup.from_magnetic_symops(["x,y,z,+1", "x,y,z,-1"])
    with pytest.raises(ValueError, match="時間反転だけが違う"):
        # 2 回軸を 2 回掛けると恒等操作(+1)なのに、−1 の恒等操作を要求している
        SpaceGroup.from_magnetic_symops(["x,y,z,-1", "-x,-y,z,+1"])
    with pytest.raises(ValueError, match="解釈できません"):
        SpaceGroup.from_magnetic_symops(["x,y,z"])
    with pytest.raises(ValueError, match="解釈できません"):
        SpaceGroup.from_magnetic_symops(["x,y,z,+2"])
    with pytest.raises(ValueError, match="並進だけ"):
        SpaceGroup.from_magnetic_symops(["x,y,z,+1"], ["-x,-y,-z,+1"])


def test_moment_transforms_as_an_axial_vector_with_time_reversal() -> None:
    sg = SpaceGroup.from_magnetic_symops(
        ["x,y,z,+1", "-x,-y,-z,+1", "x,y,-z,+1", "-x,-y,z,+1", "x,y,z+1/2,-1"]
    )
    ops = {op.triplet: op for op in sg.operations}
    m = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(ops["-x,-y,-z"].transform_moment(m), m)  # 反転では変わらない
    # c に垂直な鏡映: 面に垂直な成分は残り、面内の成分が反転する
    np.testing.assert_allclose(ops["x,y,-z"].transform_moment(m), [-1.0, -2.0, 3.0])
    np.testing.assert_allclose(ops["-x,-y,z"].transform_moment(m), [-1.0, -2.0, 3.0])  # 2 回軸
    np.testing.assert_allclose(ops["x,y,z+1/2"].transform_moment(m), -m)  # 反並進


# ---------------------------------------------------------------- 展開と拘束
def test_expanded_moments_of_the_antiferromagnet() -> None:
    ex = _afm((2.0, 0.0, 0.0)).expand()
    assert ex.is_magnetic and ex.magnetic_forms == ("Flat",)
    np.testing.assert_allclose(ex.positions, [[0, 0, 0], [0.5, 0.5, 0.5]])
    np.testing.assert_allclose(ex.moments, [[2, 0, 0], [-2, 0, 0]], atol=1e-12)
    assert ex.magnetic_form_index.tolist() == [0, 0]
    # 非磁性の原子は 0、磁気形状因子の添字は −1
    st = _afm()
    st.sites.append(AtomSite("O", "O2-", [0.3, 0.2, 0.1]))
    ex = st.expand()
    assert ex.magnetic_form_index.tolist() == [0, 0, -1, -1]
    np.testing.assert_allclose(ex.moments[2:], 0.0)
    assert not Structure(st.lattice, st.spacegroup, [st.sites[1]]).is_magnetic


def test_moment_on_a_special_position_is_limited_by_the_site_symmetry() -> None:
    lat = Lattice.from_parameters([4.0, 4.0, 6.0, 90, 90, 90])
    four = SpaceGroup.from_magnetic_symops(["x,y,z,+1", "-y,x,z,+1", "-x,-y,z,+1", "y,-x,z,+1"])
    # 4 回軸の上: c 軸に沿う成分だけが許される
    c = moment_constraint(four, [0, 0, 0.2], [1.0, 0.5, 2.0], lattice=lat)
    assert c.free == (2,) and c.fixed == (0, 1) and not c.dependent
    np.testing.assert_allclose(c.symmetrized, [0.0, 0.0, 2.0], atol=1e-12)
    st = Structure(lat, four, [AtomSite("A", "Mn2+", [0, 0, 0.2], moment=[1.0, 0.5, 2.0])])
    np.testing.assert_allclose(st.expand().moments, [[0.0, 0.0, 2.0]], atol=1e-12)
    # 一般位置: 3 成分とも自由
    g = moment_constraint(four, [0.1, 0.2, 0.3], [1.0, 0.5, 2.0], lattice=lat)
    assert g.free == (0, 1, 2)
    # 4′(4 回軸 + 時間反転)の軸の上: どの成分も許されない(モーメントを持てない位置)
    primed = SpaceGroup.from_magnetic_symops(["x,y,z,+1", "-y,x,z,-1", "-x,-y,z,+1", "y,-x,z,-1"])
    z = moment_constraint(primed, [0, 0, 0.2], [1.0, 0.5, 2.0], lattice=lat)
    assert z.free == () and z.fixed == (0, 1, 2)
    # 斜めの 2 回軸(六方晶の [110])の上: a と b の成分が等しく、c は 0
    hexa = Lattice.from_parameters([5.0, 5.0, 8.0, 90, 90, 120])
    two = SpaceGroup.from_magnetic_symops(["x,y,z,+1", "y,x,-z,+1"])
    d = moment_constraint(two, [0.3, 0.3, 0.0], [1.0, 0.4, 0.7], lattice=hexa)
    assert d.free == (0,) and d.fixed == (2,)
    assert d.dependent[1].pivots == (0,) and d.dependent[1].coeffs == pytest.approx((1.0,))


# ---------------------------------------------------------------- 構造因子
def test_ferromagnet_follows_the_sine_squared_rule_in_a_hexagonal_cell() -> None:
    """P1 の強磁性: |F_M⊥|² = (p f)² [|m|² − (m·ê)²]。斜交軸で、モーメントは a と c の成分。"""
    a, c = 5.3, 8.1
    lat = Lattice.from_parameters([a, a, c, 90, 90, 120])
    sg = SpaceGroup.from_magnetic_symops(["x,y,z,+1"])
    site = AtomSite("Co", "Co2+", [0, 0, 0], moment=[1.0, 0.0, 1.5], magnetic_form="Flat")
    st = Structure(lat, sg, [site])
    # 直交座標を式から独立に作る
    av = np.array([a, 0.0, 0.0])
    bv = np.array([-a / 2, a * math.sqrt(3) / 2, 0.0])
    cv = np.array([0.0, 0.0, c])
    vol = float(av @ np.cross(bv, cv))
    rec = np.array([np.cross(bv, cv), np.cross(cv, av), np.cross(av, bv)]) / vol
    m = 1.0 * av / a + 1.5 * cv / c
    hkl = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 2], [2, -1, 3]])
    q = hkl @ rec
    e = q / np.linalg.norm(q, axis=1)[:, None]
    expected = P**2 * (m @ m - (e @ m) ** 2)
    np.testing.assert_allclose(magnetic_structure_factor_squared(st, hkl), expected, rtol=1e-12)
    # (001): 散乱ベクトルは c に平行。c 成分は見えず、a 成分 1 μB だけが効く
    assert magnetic_structure_factor_squared(st, [[0, 0, 1]])[0] == pytest.approx(P**2 * 1.0)
    f = magnetic_structure_factors(st, [[0, 0, 1]])[0]
    np.testing.assert_allclose(f, P * m, atol=1e-12)


def test_hexagonal_ferromagnet_along_a_by_hand() -> None:
    """六方晶、モーメントは a 軸の向き: (100) の Q は a*(a から 30°)なので因子は 1/4。"""
    lat = Lattice.from_parameters([5.3, 5.3, 8.1, 90, 90, 120])
    sg = SpaceGroup.from_magnetic_symops(["x,y,z,+1"])
    site = AtomSite("Co", "Co2+", [0, 0, 0], moment=[1.0, 0.0, 0.0], magnetic_form="Flat")
    st = Structure(lat, sg, [site])
    hkl = [[1, 0, 0], [0, 1, 0], [1, -1, 0], [1, 1, 0], [2, 0, 0], [0, 0, 1]]
    factor = magnetic_structure_factor_squared(st, hkl) / P**2
    np.testing.assert_allclose(factor, [0.25, 1.0, 0.25, 0.75, 0.25, 1.0], atol=1e-12)


def test_triclinic_pair_related_by_time_reversed_inversion_by_hand() -> None:
    """三斜晶、-1′(反転 + 時間反転): x に +m、-x に -m。

    F_M = p f m (e^{iφ} - e^{-iφ}) = 2 i p f m sin φ(φ = 2π h·x)なので
    |F_M⊥|² = 4 p² f² sin² φ [|m|² - (m·ê)²]。直交座標は格子ベクトルから直接作る。
    """
    cell = [5.1, 6.2, 7.3, 82.0, 105.0, 97.0]
    lat = Lattice.from_parameters(cell)
    sg = SpaceGroup.from_magnetic_symops(["x,y,z,+1", "-x,-y,-z,-1"])
    xyz = np.array([0.12, 0.23, 0.34])
    comp = np.array([1.5, -2.0, 3.0])
    site = AtomSite("Fe", "Fe3+", xyz, moment=comp, magnetic_form="Flat")
    st = Structure(lat, sg, [site])
    np.testing.assert_allclose(st.expand().moments[1], -st.expand().moments[0], atol=1e-12)
    a, b, c = cell[:3]
    al, be, ga = np.radians(cell[3:])
    av = np.array([a, 0.0, 0.0])
    bv = b * np.array([math.cos(ga), math.sin(ga), 0.0])
    cx = math.cos(be)
    cy = (math.cos(al) - math.cos(be) * math.cos(ga)) / math.sin(ga)
    cv = c * np.array([cx, cy, math.sqrt(1.0 - cx**2 - cy**2)])
    vol = float(av @ np.cross(bv, cv))
    assert vol == pytest.approx(lat.volume, rel=1e-12)
    rec = np.array([np.cross(bv, cv), np.cross(cv, av), np.cross(av, bv)]) / vol
    m = comp[0] * av / a + comp[1] * bv / b + comp[2] * cv / c
    hkl = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, -2, 2], [2, 1, -3], [0, 2, 3]])
    q = hkl @ rec
    e = q / np.linalg.norm(q, axis=1)[:, None]
    phi = 2 * np.pi * (hkl @ xyz)
    expected = 4 * P**2 * np.sin(phi) ** 2 * (m @ m - (e @ m) ** 2)
    np.testing.assert_allclose(magnetic_structure_factor_squared(st, hkl), expected, rtol=1e-11)
    # モーメントの大きさは、単位ベクトルどうしの角度を入れた長さ
    proj = Project("t")
    proj.add_phase(st, name="P")
    proj.build_parameters()
    assert proj.moment_magnitudes("P")["Fe"][0] == pytest.approx(float(np.linalg.norm(m)))


def test_antiferromagnet_selection_rules() -> None:
    """反体心: 磁気反射は h+k+l が奇数、核の反射は偶数。モーメントに平行な Q では磁気強度 0。"""
    st = _afm((0.0, 0.0, 2.0))
    refl = generate_reflections(st.lattice, st.spacegroup, 1.2, magnetic=True)
    nuclear_only = generate_reflections(st.lattice, st.spacegroup, 1.2)
    odd = refl.hkl.sum(axis=1) % 2 == 1
    assert odd.any() and (~odd).any()
    assert np.all(nuclear_only.hkl.sum(axis=1) % 2 == 0)  # 核の消滅則だけだと奇数が落ちる
    mag = magnetic_structure_factor_squared(st, refl.hkl)
    assert np.all(mag[~odd] < 1e-20)
    total = powder_structure_factor_squared(st, refl.hkl, Radiation.neutron(1.5))
    xray = powder_structure_factor_squared(st, refl.hkl, Radiation.xray(1.5406))
    np.testing.assert_allclose(total[odd], mag[odd], atol=1e-12)  # 奇数は磁気だけ
    assert np.all(total[~odd] > 1.0) and np.all(xray[odd] < 1e-20)  # X 線に磁気は出ない
    # (001) は Q ∥ m で 0、(100) は Q ⊥ m で (2 p m)² に温度因子
    k001 = int(np.nonzero((refl.hkl == [0, 0, 1]).all(axis=1))[0][0])
    k100 = int(np.nonzero((np.abs(refl.hkl) == [1, 0, 0]).all(axis=1))[0][0])
    assert mag[k001] < 1e-20
    t = math.exp(-2 * math.pi**2 * 0.004 / 4.0**2)
    assert mag[k100] == pytest.approx((2 * P * 2.0 * t) ** 2, rel=1e-12)


def test_symmetry_equivalent_reflections_have_equal_magnetic_intensity() -> None:
    """六方晶の一般位置、3 成分のモーメント: 等価な 24 本の反射の |F_M⊥|² が等しい。"""
    lat = Lattice.from_parameters([5.3, 5.3, 8.1, 90, 90, 120])
    sg = SpaceGroup.from_symbol("P 63/m m c")  # 時間反転なしの磁気群(全部 +1)
    site = AtomSite("Co", "Co2+", [0.11, 0.37, 0.08], u_iso=0.004, moment=[1.0, 2.0, 1.5])
    site.magnetic_form = TEST_ION
    st = Structure(lat, sg, [site])
    for h in ([1, 2, 1], [2, 0, 3], [1, 1, 2]):
        eq = sg.laue_equivalents(h)
        f2 = magnetic_structure_factor_squared(st, eq)
        assert f2.max() > 1.0
        np.testing.assert_allclose(f2, f2[0], rtol=1e-10)


def test_time_reversal_check_handles_large_groups_and_finds_inconsistent_ones() -> None:
    """F 格子の立方晶(192 操作)でも時間反転の整合の検査が通り、食い違う割り当ては断る。"""
    fcc = SpaceGroup.from_symbol("F m -3 m")
    ops = [f"{op.triplet},+1" for op in fcc.operations]
    assert SpaceGroup.from_magnetic_symops(ops) == fcc
    # 反転だけ −1(-1′): 反転を含む操作が全部 −1 になる(整合する割り当て)
    primed = [
        f"{op.triplet},{'-1' if round(float(np.linalg.det(op.rot))) < 0 else '+1'}"
        for op in fcc.operations
    ]
    sg = SpaceGroup.from_magnetic_symops(primed)
    assert int(np.sum(sg.time_reversals < 0)) == 96
    # 1 つだけ書き換えると、積の時間反転と食い違う
    broken = list(primed)
    k = next(i for i, t in enumerate(broken) if not t.startswith("x,y,z,"))
    broken[k] = broken[k][:-2] + ("+1" if broken[k].endswith("-1") else "-1")
    with pytest.raises(ValueError, match="時間反転だけが違う"):
        SpaceGroup.from_magnetic_symops(broken)


def test_atoms_with_zero_moment_need_no_form_factor() -> None:
    """モーメントが 0 の磁性サイトは磁気散乱に寄与せず、磁気形状因子の係数が無くても計算できる。"""
    st = _afm((0.0, 0.0, 0.0), ion="NoSuchIon")
    hkl = [[0, 0, 1], [1, 0, 0]]
    np.testing.assert_allclose(magnetic_structure_factor_squared(st, hkl), 0.0)
    st.sites[0].moment = np.array([0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="係数がありません"):
        magnetic_structure_factor_squared(st, hkl)


def test_form_factor() -> None:
    ff = MagneticFormFactor(
        (0.4, 12.0, 0.6, 5.0, 0.0, 0.0, 0.01), (1.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.2)
    )
    s = np.array([0.0, 0.2, 0.5])
    assert ff.j0_value(0.0) == pytest.approx(1.01)
    j0 = 0.4 * np.exp(-12 * s**2) + 0.6 * np.exp(-5 * s**2) + 0.01
    j2 = (np.exp(-10 * s**2) + 0.2) * s**2
    np.testing.assert_allclose(ff.j0_value(s), j0)
    np.testing.assert_allclose(ff.j2_value(s), j2)
    np.testing.assert_allclose(ff.value(s), j0)  # g = 2 では ⟨j2⟩ の項は消える
    np.testing.assert_allclose(ff.value(s, lande_g=1.2), j0 + (2 / 1.2 - 1) * j2)
    with pytest.raises(ValueError, match="7 個"):
        MagneticFormFactor((1.0, 2.0))
    with pytest.raises(ValueError, match="g 因子"):
        ff.value(s, lande_g=0.0)
    assert magnetic_form_factor(TEST_ION).j0 == TEST_J0
    with pytest.raises(ValueError, match="係数がありません"):
        magnetic_form_factor("Zz9+")
    # 形状因子は磁気強度だけに掛かる
    st = _afm((2.0, 0.0, 0.0), ion=TEST_ION)
    flat = _afm((2.0, 0.0, 0.0), ion="Flat")
    hkl = np.array([[0, 0, 1], [1, 1, 1]])
    s_hkl = 0.5 / st.lattice.d_spacing(hkl)
    ratio = magnetic_structure_factor_squared(st, hkl) / magnetic_structure_factor_squared(
        flat, hkl
    )
    np.testing.assert_allclose(ratio, magnetic_form_factor(TEST_ION).value(s_hkl) ** 2)


def test_bundled_table_of_form_factors() -> None:
    """同梱の表(Brown, International Tables C 4.4.5)。"""
    ions = known_magnetic_ions()
    assert len(ions) == 97 + 2  # 表の 97 イオン + このファイルの fixture が足した 2 つ
    # 取り込んだ係数が変わっていないこと(Mn2+ と Fe3+ の ⟨j0⟩)
    assert magnetic_form_factor("Mn2+").j0 == (
        0.422,
        17.684,
        0.5948,
        6.005,
        0.0043,
        -0.609,
        -0.0219,
    )
    assert magnetic_form_factor("Fe3+").j0 == (
        0.3972, 13.2442, 0.6295, 4.9034, -0.0314, 0.3496, 0.0044,
    )  # fmt: skip
    s = np.linspace(0.0, 0.5, 51)
    for ion in ions:
        if ion in (TEST_ION, "Flat"):
            continue
        ff = magnetic_form_factor(ion)
        g = default_lande_g(ion)
        f = ff.value(s, g)
        assert f[0] == pytest.approx(1.0, abs=0.01), ion  # s = 0 で 1
        # f⁵(Sm3+、Pu3+ など)はスピンと軌道のモーメントが打ち消し合うので、途中で増えて 1 を超える
        if abs(g - 2 / 7) > 1e-9:
            # 4d の中性の原子は動径関数の節のため、s = 0.5 Å⁻¹ あたりでわずかに負になる
            assert -0.05 < f[-1] < 1.0, ion
            assert np.all(np.diff(f) < 2e-3), ion
        assert (ff.j2 is None) == (ion in ("Ce3+", "Pr3+")), ion
    # 元素記号だけのときに選ぶイオン
    usual = {"Mn": "Mn2+", "Fe": "Fe3+", "Co": "Co2+", "Ni": "Ni2+", "Cu": "Cu2+", "Cr": "Cr3+"}
    usual |= {"Ce": "Ce3+", "Nd": "Nd3+", "Eu": "Eu2+", "Gd": "Gd3+", "Ho": "Ho3+", "U": "U4+"}
    usual |= {"Ru": "Ru1+", "Y": "Y0", "Ir": None, "O": None, "Zn": None}
    assert {el: resolve_magnetic_ion(el) for el in usual} == usual
    assert resolve_magnetic_ion("Ru4+") == "Ru1+"  # 4d は中性と 1 価だけ: いちばん近い価数
    assert magnetic_ions_of("Mn") == ("Mn0", "Mn1+", "Mn2+", "Mn3+", "Mn4+")
    # 希土類の双極子近似: Ho3+ は軌道の寄与で ⟨j0⟩ だけより広がりが小さい(減り方が遅い)
    ho = magnetic_form_factor("Ho3+")
    assert ho.value(0.3, default_lande_g("Ho3+")) > ho.value(0.3, 2.0) + 0.05


def test_ion_without_valence_resolves_to_a_usual_ion() -> None:
    magff._TABLE.clear()  # 選び方の規則だけを見る(fixture があとで表を戻す)
    for name in ("Mn0", "Mn2+", "Mn3+", "Mn4+", "Fe2+", "Fe3+", "Cu0", "Ho3+", TEST_ION):
        register_magnetic_form_factor(name, TEST_J0)
    assert magnetic_ions_of("Mn") == ("Mn0", "Mn2+", "Mn3+", "Mn4+")
    expected = {
        "Mn": "Mn2+",  # 価数が書かれていない: よくある磁性イオン
        "Fe": "Fe3+",
        "Ho": "Ho3+",
        "Cu": "Cu0",  # よくある価数(2+)が表に無く、陽イオンも無い: 中性
        "Mn2+": "Mn2+",
        "Mn+3": "Mn3+",  # 書き方の違い
        "Mn0": "Mn0",  # 中性と明示
        "Mn5+": "Mn4+",  # 表に無い価数: いちばん近い価数
        "Mn1+": "Mn0",  # 同じ近さなら小さい方
        "Co": None,  # その元素の係数が無い
        "Co2+": None,
        "O2-": None,
        "??": None,
        TEST_ION: TEST_ION,  # 元素記号でない名前で登録した係数
    }
    assert {ion: resolve_magnetic_ion(ion) for ion in expected} == expected
    assert magnetic_form_factor("Mn").j0 == TEST_J0
    with pytest.raises(ValueError, match="係数がありません: Co2\\+"):
        magnetic_form_factor("Co2+")


def test_default_lande_g_follows_hunds_rules_for_rare_earths() -> None:
    """希土類は基底状態 ²ˢ⁺¹L_J の g_J(Jensen & Mackintosh 表 1.1)。それ以外は 2。"""
    table = {
        "Ce3+": 6 / 7, "Pr3+": 4 / 5, "Nd3+": 8 / 11, "Pm3+": 3 / 5, "Sm3+": 2 / 7,
        "Gd3+": 2.0, "Tb3+": 3 / 2, "Dy3+": 4 / 3, "Ho3+": 5 / 4, "Er3+": 6 / 5,
        "Tm3+": 7 / 6, "Yb3+": 8 / 7,
        "Eu2+": 2.0,  # 4f⁷(Gd3+ と同じ配置)
        "Tb4+": 2.0,  # 4f⁷
        "Eu3+": 2.0, "Sm2+": 2.0,  # 4f⁶ は J = 0(g が決まらない)
        "La3+": 2.0, "Lu3+": 2.0, "Yb2+": 2.0, "Ce4+": 2.0,  # 4f⁰ と 4f¹⁴
        "Ho0": 5 / 4, "Gd0": 2.0, "Eu0": 2.0, "Yb0": 2.0,  # 金属: Eu と Yb は 2 価、ほかは 3 価
        "U4+": 4 / 5, "U3+": 8 / 11, "Np3+": 3 / 5, "Pu3+": 2 / 7,  # アクチノイド(5f² 〜 5f⁵)
        "Am3+": 2.0, "Am2+": 2.0, "U0": 2.0, "U6+": 2.0,  # 5f⁶ は J = 0、5f⁷、金属、5f⁰
        "Mn2+": 2.0, "Fe3+": 2.0, "Fe0": 2.0, "Ho": 2.0, "Ho1+": 2.0, TEST_ION: 2.0,
    }  # fmt: skip
    for ion, g in table.items():
        assert default_lande_g(ion) == pytest.approx(g, abs=1e-12), ion


# ---------------------------------------------------------------- 読み書き
def test_magcif_round_trip(tmp_path: Path) -> None:
    st = _afm((0.0, 0.0, 2.0), ion=TEST_ION)
    st.sites.append(AtomSite("O1", "O2-", [0.3, 0.2, 0.1], u_iso=0.006))
    path = tmp_path / "afm.mcif"
    write_structure(st, path)
    text = path.read_text(encoding="utf-8")
    assert "_space_group_symop_magn_operation.xyz" in text and "x+1/2,y+1/2,z+1/2,-1" in text
    warnings: list[str] = []
    back = Structure.from_cif(str(path), warnings=warnings)
    assert back.is_magnetic and back.spacegroup == st.spacegroup
    assert back.spacegroup.magnetic_name == "P_I 1"
    np.testing.assert_allclose(back.site("Mn").moment, [0.0, 0.0, 2.0])
    assert back.site("O1").moment is None
    np.testing.assert_allclose(back.site("O1").position, [0.3, 0.2, 0.1])
    # 古い書き方のタグ(点の位置が違う)と、中心化の表に分けた書き方
    old = "\n".join(
        [
            "data_old",
            "_cell_length_a 4",
            "_cell_length_b 4",
            "_cell_length_c 6",
            "_cell_angle_alpha 90",
            "_cell_angle_beta 90",
            "_cell_angle_gamma 90",
            "loop_",
            "_space_group_symop.magn_id",
            "_space_group_symop.magn_operation_xyz",
            "1 x,y,z,+1",
            "loop_",
            "_space_group_symop.magn_centering_id",
            "_space_group_symop.magn_centering_xyz",
            "1 x,y,z,+1",
            "2 x+1/2,y+1/2,z+1/2,-1",
            "loop_",
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
            "Mn Mn 0 0 0",
            "loop_",
            "_atom_site_moment_label",
            "_atom_site_moment_crystalaxis_x",
            "_atom_site_moment_crystalaxis_y",
            "_atom_site_moment_crystalaxis_z",
            "Mn 0.0 0.0 2.00(5)",
        ]
    )
    (tmp_path / "old.mcif").write_text(old + "\n", encoding="utf-8")
    st_old = Structure.from_cif(str(tmp_path / "old.mcif"))
    assert st_old.spacegroup.time_reversals.tolist() == [1, -1]
    np.testing.assert_allclose(st_old.site("Mn").moment, [0.0, 0.0, 2.0])
    # 価数の書かれていない元素記号: 表にあるよくあるイオンを選んで知らせる。希土類は g も入れる
    for name in ("Mn2+", "Mn3+", "Ho3+"):
        register_magnetic_form_factor(name, TEST_J0)
    for symbol, ion, g in (("Mn", "Mn2+", 2.0), ("Ho", "Ho3+", 1.25), ("Mn3+", None, 2.0)):
        text = old.replace("Mn Mn 0 0 0", f"Mn {symbol} 0 0 0")
        (tmp_path / "symbol.mcif").write_text(text + "\n", encoding="utf-8")
        told: list[str] = []
        site = Structure.from_cif(str(tmp_path / "symbol.mcif"), warnings=told).site("Mn")
        assert site.magnetic_form == ion and site.lande_g == pytest.approx(g)
        assert site.species == symbol  # 核・X 線の散乱種は変えない
        if ion is None:  # 価数まで書いてあり、係数もある: 何も言わない
            assert not any("磁気形状因子" in t for t in told)
        else:
            assert any(f"磁気形状因子は {ion} のものを使います" in t for t in told)
        assert any("ランデの g 因子を 1.2500" in t for t in told) == (symbol == "Ho")
    # 同じ元素のサイトがたくさんあるファイル(磁気原子を全部並べた P1): 知らせは 1 回にまとめる
    many = old.replace(
        "Mn Mn 0 0 0", "\n".join(f"Ho{k} Ho 0.{k} 0 0" for k in range(1, 7))
    ).replace("Mn 0.0 0.0 2.00(5)", "\n".join(f"Ho{k} 0 0 8.0" for k in range(1, 7)))
    (tmp_path / "many.mcif").write_text(many + "\n", encoding="utf-8")
    told = []
    st_many = Structure.from_cif(str(tmp_path / "many.mcif"), warnings=told)
    assert sum(s.moment is not None for s in st_many.sites) == 6
    assert all(
        s.magnetic_form == "Ho3+" and s.lande_g == pytest.approx(1.25) for s in st_many.sites
    )
    assert sum("磁気形状因子は Ho3+ のものを使います" in t for t in told) == 1
    assert sum("ランデの g 因子を 1.2500" in t for t in told) == 1
    assert any("Ho1 など 6 サイト: 磁気形状因子は" in t for t in told)
    # 係数の無い元素: 読み込めるが、計算できないことを知らせる
    (tmp_path / "ir.mcif").write_text(old.replace("Mn Mn 0 0 0", "Mn Ir 0 0 0") + "\n", "utf-8")
    told = []
    assert Structure.from_cif(str(tmp_path / "ir.mcif"), warnings=told).is_magnetic
    assert any("Ir の磁気形状因子の係数がありません" in t for t in told)
    # 全部の原子をモーメント 0 で並べるファイル: 磁気形状因子の無い元素の 0 は非磁性
    with_oxygen = old.replace("Mn Mn 0 0 0", "Mn Mn 0 0 0\nO1 O 0.3 0.2 0.1") + "\nO1 0 0 0"
    (tmp_path / "zeros.mcif").write_text(with_oxygen + "\n", encoding="utf-8")
    told = []
    st_zero = Structure.from_cif(str(tmp_path / "zeros.mcif"), warnings=told)
    assert st_zero.site("O1").moment is None and st_zero.site("Mn").moment is not None
    assert not any("O の磁気形状因子" in t for t in told)
    # モーメントの表はあるのに磁気対称操作が無いファイル: 核の構造だけを読んで知らせる
    a = old.index("loop_\n_space_group_symop.magn_id")
    b = old.index("loop_\n_atom_site_label")
    plain = old[:a] + "_symmetry_space_group_name_H-M 'I 4/m m m'\n" + old[b:]
    (tmp_path / "noops.mcif").write_text(plain + "\n", encoding="utf-8")
    told = []
    st_plain = Structure.from_cif(str(tmp_path / "noops.mcif"), warnings=told)
    assert not st_plain.is_magnetic and st_plain.spacegroup.number == 139
    assert any("磁気対称操作" in t and "磁気構造としては読みませんでした" in t for t in told)
    # 磁気対称操作だけでモーメントの表が無ければ知らせる
    no_moment = old[: old.index("loop_\n_atom_site_moment_label")]
    (tmp_path / "nomoment.mcif").write_text(no_moment, encoding="utf-8")
    notes: list[str] = []
    st_no = Structure.from_cif(str(tmp_path / "nomoment.mcif"), warnings=notes)
    assert not st_no.is_magnetic and any("磁気モーメントの表がありません" in n for n in notes)


def _neutron_project(st: Structure, y: np.ndarray | None = None) -> Project:
    x = np.arange(8.0, 100.0, 0.05)
    data = PowderData(x, np.ones_like(x) if y is None else y)
    inst = CWInstrument(Radiation.neutron(1.6), u=0.05, v=-0.06, w=0.08, x=0.0, y=0.0)
    proj = Project("mag")
    proj.add_phase(st, name="P")
    proj.add_histogram(data, inst, SampleGeometry(GeometryKind.DEBYE_SCHERRER), n_background=2)
    proj.build_parameters()
    return proj


def test_moment_parameters_follow_the_site_symmetry(tmp_path: Path) -> None:
    lat = Lattice.from_parameters([4.0, 4.0, 6.0, 90, 90, 90])
    four = SpaceGroup.from_magnetic_symops(
        ["x,y,z,+1", "-y,x,z,+1", "-x,-y,z,+1", "y,-x,z,+1"], ANTI_I
    )
    st = Structure(
        lat,
        four,
        [
            AtomSite(
                "Mn", "Mn2+", [0, 0, 0], u_iso=0.004, moment=[0.3, 0.0, 2.0], magnetic_form=TEST_ION
            ),
            AtomSite("O", "O2-", [0.2, 0.3, 0.25], u_iso=0.006),
        ],
    )
    proj = _neutron_project(st)
    mz = proj.params["P:Mn:mz"]
    assert mz.value == 2.0 and mz.unit == "μB" and not mz.locked
    assert proj.params["P:Mn:mx"].locked and proj.params["P:Mn:my"].locked
    assert proj.params["P:Mn:mx"].value == 0.0  # 対称性で許されない成分は 0 に直す
    assert "P:O:mx" not in proj.params
    # 値を変えると構造に伝わる
    mz.value = 3.0
    proj.params.apply_all()
    np.testing.assert_allclose(proj.phases["P"].structure.site("Mn").moment, [0.0, 0.0, 3.0])
    # 保存と読み込み、複製
    again = load_project(save_project(proj, tmp_path / "mag.kaisetsu.json"))
    st2 = again.phases["P"].structure
    assert st2.spacegroup == four and st2.spacegroup.has_time_reversal
    np.testing.assert_allclose(st2.site("Mn").moment, [0.0, 0.0, 3.0])
    assert st2.site("Mn").magnetic_form == TEST_ION and st2.site("O").moment is None
    assert again.params["P:Mn:mz"].value == 3.0
    assert clone_project(proj).phases["P"].structure.spacegroup == four


def test_refinement_recovers_the_moment(tmp_path: Path) -> None:
    """合成の中性子パターン(核 + 磁気)から、モーメントの大きさを取り戻す。"""
    truth = _afm((2.4, 0.0, 0.0), ion=TEST_ION)
    truth.sites.append(AtomSite("O", "O2-", [0.25, 0.25, 0.3], u_iso=0.006))
    sim = _neutron_project(truth)
    sim.params["h0:P:scale"].value = 40.0
    sim.params["h0:bkg:0"].value = 30.0
    sim.params.apply_all()
    res = sim.calculate(0)
    rng = np.random.default_rng(42)
    y = rng.poisson(res.y_calc).astype(np.float64)
    start = _afm((1.5, 0.0, 0.0), ion=TEST_ION)
    start.sites.append(AtomSite("O", "O2-", [0.25, 0.25, 0.3], u_iso=0.006))
    proj = _neutron_project(start, y)
    proj.params["h0:P:scale"].value = 30.0
    proj.params["h0:bkg:0"].value = 30.0
    proj.params.apply_all()
    # 磁気反射がある: 核だけの反射の一覧より多い
    tbl = proj.calculate(0).peaks[0]
    assert np.any(tbl.hkl.sum(axis=1) % 2 == 1)
    proj.vary("h0:bkg:*", "h0:P:scale", "P:Mn:mx")
    fit = proj.refine(max_cycles=30)
    assert fit.success
    mx = proj.params["P:Mn:mx"]
    assert mx.esd is not None and 0.0 < mx.esd < 0.1
    assert abs(mx.value - 2.4) < 4 * mx.esd
    value, esd = proj.moment_magnitudes("P")["Mn"]
    assert value == pytest.approx(abs(mx.value)) and esd == pytest.approx(mx.esd, rel=1e-6)
    text = proj.summary()
    assert "磁気空間群 P_I 1" in text and "Mn の磁気モーメント: " in text and " ± " in text
    # 解析ヤコビアンの列(モーメント)が数値微分と合う
    base = proj.residuals()
    jac = proj.jacobian(base)
    col = [p.name for p in proj.params.free()].index("P:Mn:mx")
    h = 1e-4
    mx.value += h
    proj.params.apply_all()
    plus = proj.residuals()
    mx.value -= 2 * h
    proj.params.apply_all()
    minus = proj.residuals()
    mx.value += h
    proj.params.apply_all()
    num = (plus - minus) / (2 * h)
    assert np.max(np.abs(jac[:, col] - num)) < 2e-3 * np.max(np.abs(num))
    # pdCIF に磁気対称操作とモーメントが入る
    out = write_pdcif(proj, tmp_path / "mag.cif")
    phase = gemmi.cif.read_file(str(out))[1]
    assert list(phase.find_loop("_atom_site_moment.label")) == ["Mn"]
    assert "(" in phase.find_loop("_atom_site_moment.crystalaxis_x")[0]
    assert len(phase.find_loop("_space_group_symop_magn_operation.xyz")) == 2


def test_mem_refuses_neutron_data_of_a_magnetic_phase() -> None:
    proj = _neutron_project(_afm((2.0, 0.0, 0.0), ion=TEST_ION))
    with pytest.raises(ValueError, match="MEM を使えません"):
        observed_structure_factors(proj, 0, "P")


def test_tof_pattern_contains_magnetic_reflections() -> None:
    """TOF でも、磁気構造の相は磁気の消滅則で反射を作り、磁気強度が入る。"""
    st = _afm((2.0, 0.0, 0.0), ion=TEST_ION)
    tof = np.arange(3000.0, 20000.0, 8.0)
    inst = TOFInstrument(difc=3000.0, two_theta=90.0)
    proj = Project("tof")
    proj.add_phase(st, name="P")
    proj.add_histogram(PowderData(tof, np.ones_like(tof)), inst, n_background=2)
    proj.build_parameters()
    tbl = proj.calculate(0).peaks[0]
    odd = tbl.hkl.sum(axis=1) % 2 == 1
    assert odd.any() and np.all(tbl.f2[odd & (np.abs(tbl.hkl[:, 1:]).sum(axis=1) > 0)] > 0.0)
    # モーメントを 0 にすると磁気反射の強度が消える
    proj.params["P:Mn:mx"].value = 0.0
    proj.params.apply_all()
    tbl0 = proj.calculate(0).peaks[0]
    assert np.all(tbl0.f2[tbl0.hkl.sum(axis=1) % 2 == 1] < 1e-20)


def test_standard_recipe_refines_moments_only_when_there_are_any() -> None:
    names = [s.name for s in standard_recipe("*", "h*").steps]
    assert "磁気モーメント" in names and names.index("磁気モーメント") < names.index("原子座標")
    recipe = standard_recipe("*", "h*")
    step = next(s for s in recipe.steps if s.name == "磁気モーメント")
    assert step.optional and step.patterns == (
        "*:*:mx",
        "*:*:my",
        "*:*:mz",
        "*:*:m[xyz][cs][0-9]*",
    )
    # 磁気構造の相が中性子のデータに入っているときだけ、段階として通る
    magnetic = _neutron_project(_afm((2.0, 0.0, 0.0), ion=TEST_ION))
    assert step in recipe.steps_for(magnetic)
    plain = _afm((2.0, 0.0, 0.0), ion=TEST_ION)
    plain.sites[0].moment = None
    assert step not in recipe.steps_for(_neutron_project(plain))
    # X 線のデータだけではモーメントが決まらないので通らない
    x = np.arange(10.0, 80.0, 0.05)
    xray = Project("x")
    xray.add_phase(_afm((2.0, 0.0, 0.0), ion=TEST_ION), name="P")
    xray.add_histogram(
        PowderData(x, np.ones_like(x)),
        CWInstrument(Radiation.xray(1.5406), u=0.01, v=-0.01, w=0.01),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=2,
    )
    xray.build_parameters()
    assert "P:Mn:mx" in xray.params and step not in recipe.steps_for(xray)
    # モデルで 0 の成分は、対称性で許されていても動かさない(0 からは強度が変わり始めない)。
    # 理由をログに出す
    assert step.filter is not None and step.prepare is not None
    assert step.filter(magnetic, magnetic.params["P:Mn:mx"])
    assert not magnetic.params["P:Mn:my"].locked
    assert not step.filter(magnetic, magnetic.params["P:Mn:my"])
    (line,) = step.prepare(magnetic, step)
    assert "P:Mn:my, P:Mn:mz はモデルで 0 なので動かしません" in line
    # 全部の成分が 0 でも段階は通り、動かさない理由だけが出る
    zero = _neutron_project(_afm((0.0, 0.0, 0.0), ion=TEST_ION))
    assert step in recipe.steps_for(zero) and len(step.prepare(zero, step)) == 1
    # 対称性で決まる成分(4 回軸の上の a, b 成分)は動かさない
    four = SpaceGroup.from_magnetic_symops(
        ["x,y,z,+1", "-y,x,z,+1", "-x,-y,z,+1", "y,-x,z,+1"], ANTI_I
    )
    site = AtomSite("Mn", "Mn2+", [0, 0, 0], moment=[0.0, 0.0, 2.0], magnetic_form=TEST_ION)
    axial = _neutron_project(
        Structure(Lattice.from_parameters([4.0, 4.0, 6.0, 90, 90, 90]), four, [site])
    )
    chosen = {
        p.name
        for pat in step.patterns
        for p in axial.params.select(pat)
        if step.filter is not None and step.filter(axial, p)
    }
    assert chosen == {"P:Mn:mz"}
