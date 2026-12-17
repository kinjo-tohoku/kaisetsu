"""極性の空間群: 原点が対称性で決まらない軸と、標準の手順が原点を決めるために固定する座標。"""

from __future__ import annotations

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
from kaisetsu.refine.recipe import origin_anchors, pdf_recipe, standard_recipe


@pytest.mark.parametrize(
    ("symbol", "axes"),
    [
        ("P 1", (0, 1, 2)),
        ("P -1", ()),
        ("P 1 21 1", (1,)),
        ("P 1 m 1", (0, 2)),
        ("C 1 c 1", (0, 2)),
        ("P n a 21", (2,)),
        ("P m c 21", (2,)),
        ("P n m a", ()),
        ("P 4 m m", (2,)),
        ("P 4/m m m", ()),
        ("P 63 m c", (2,)),
        ("P 63/m m c", ()),
        ("R 3 c:H", (2,)),
        ("R -3 c:H", ()),
        ("P 21 3", ()),
        ("F -4 3 m", ()),
    ],
)
def test_polar_axes(symbol: str, axes: tuple[int, ...]) -> None:
    assert SpaceGroup.from_symbol(symbol).polar_axes == axes


def test_shift_along_a_polar_axis_does_not_change_the_structure_factors() -> None:
    """極性の軸に沿って全部の原子を同じだけずらしても |F|² は変わらない(だから原点を固定する)。"""
    from kaisetsu.reflections.hkl import generate_reflections
    from kaisetsu.reflections.structure_factor import powder_structure_factor_squared

    def zno(shift: float) -> Structure:
        return Structure(
            Lattice.from_parameters([3.2498, 3.2498, 5.2066, 90, 90, 120]),
            SpaceGroup.from_symbol("P 63 m c"),
            [
                AtomSite("Zn", "Zn", [1 / 3, 2 / 3, shift], u_iso=0.006),
                AtomSite("O", "O", [1 / 3, 2 / 3, 0.3819 + shift], u_iso=0.008),
            ],
        )

    st = zno(0.0)
    hkl = generate_reflections(st.lattice, st.spacegroup, 0.9).hkl
    rad = Radiation.xray(1.5406)
    base = powder_structure_factor_squared(st, hkl, rad)
    moved = powder_structure_factor_squared(zno(0.137), hkl, rad)
    np.testing.assert_allclose(moved, base, rtol=1e-9, atol=1e-9 * base.max())


def _zno(u: float, a: float = 3.2498) -> Structure:
    return Structure(
        Lattice.from_parameters([a, a, 5.2066, 90, 90, 120]),
        SpaceGroup.from_symbol("P 63 m c"),
        [
            AtomSite("O", "O", [1 / 3, 2 / 3, u], u_iso=0.008),  # 軽い原子を先に書く
            AtomSite("Zn", "Zn", [1 / 3, 2 / 3, 0.0], u_iso=0.006),
        ],
        name="ZnO",
    )


def _project(st: Structure, y: np.ndarray | None = None) -> Project:
    x = np.arange(25.0, 130.0, 0.03)
    proj = Project("zno")
    proj.add_phase(st, name="ZnO")
    proj.add_histogram(
        PowderData(x, np.ones_like(x) if y is None else y),
        CWInstrument(Radiation.xray(1.5406), u=0.004, v=-0.003, w=0.004, x=0.02, y=0.02),
        SampleGeometry(),
        n_background=3,
    )
    proj.build_parameters()
    return proj


def test_origin_anchor_is_the_heaviest_atom() -> None:
    proj = _project(_zno(0.3819))
    assert origin_anchors(proj) == {"ZnO:Zn:z": ("ZnO", "Zn", 2)}
    # 重い原子の座標が拘束で動かせないときは、動かせる中でいちばん重い原子
    proj.params["ZnO:Zn:z"].locked = True
    assert origin_anchors(proj) == {"ZnO:O:z": ("ZnO", "O", 2)}
    # Le Bail の相は構造を使わないので対象外
    proj.params["ZnO:Zn:z"].locked = False
    proj.phases["ZnO"].le_bail = True
    assert origin_anchors(proj) == {}
    # 極性でない群には無い。P1 は 3 軸とも
    centro = Structure(
        Lattice.cubic(4.0),
        SpaceGroup.from_symbol("P -1"),
        [AtomSite("A", "Fe", [0.1, 0.2, 0.3]), AtomSite("B", "O", [0.4, 0.1, 0.7])],
    )
    plain = Project("c")
    plain.add_phase(centro, name="c")
    plain.build_parameters()
    assert origin_anchors(plain) == {}
    p1 = Project("p1")
    p1.add_phase(Structure(centro.lattice, SpaceGroup.from_symbol("P 1"), centro.sites), name="t")
    p1.build_parameters()
    assert origin_anchors(p1) == {
        "t:A:x": ("t", "A", 0),
        "t:A:y": ("t", "A", 1),
        "t:A:z": ("t", "A", 2),
    }
    # PDF の標準手順の「原子座標」も同じ扱い
    for recipe in (standard_recipe("*", "h*"), pdf_recipe("*", "g*")):
        step = next(s for s in recipe.steps if s.name == "原子座標")
        assert step.filter is not None and step.prepare is not None
        assert not step.filter(p1, p1.params["t:A:x"]) and step.filter(p1, p1.params["t:B:x"])


def test_standard_recipe_fixes_the_origin_of_a_polar_structure() -> None:
    sim = _project(_zno(0.3819))
    peak = sim.calculate(0).y_calc.max()
    sim.params["h0:ZnO:scale"].value = 20000.0 / peak
    sim.params["h0:bkg:0"].value = 100.0
    sim.params.apply_all()
    y = np.random.default_rng(5).poisson(sim.calculate(0).y_calc).astype(np.float64)
    proj = _project(_zno(0.375, 3.2520), y)
    standard_recipe("*", "h*").run(proj)
    zn, o = proj.params["ZnO:Zn:z"], proj.params["ZnO:O:z"]
    assert zn.value == 0.0 and not zn.vary and zn.esd is None  # 原点: 動かさない
    assert o.vary and o.esd is not None and 1e-4 < o.esd < 2e-3
    assert abs(o.value - 0.3819) < 4 * o.esd
    assert proj.rfactors()["total"].chi2 < 1.3
    assert not any("組み合わせでしか決まりません" in note for note in proj.diagnostics())
    assert any(
        "段階 '原子座標': 相 ZnO は c 軸の向きの原点が対称性で決まらない" in line
        and "Zn の z を固定して原点にします" in line
        for line in proj.log
    )


def test_diagnostics_explain_a_floating_origin_when_refined_by_hand() -> None:
    """手で両方の z を動かすと特異になる。注意に、極性の空間群の原点の説明を添える。"""
    sim = _project(_zno(0.3819))
    peak = sim.calculate(0).y_calc.max()
    sim.params["h0:ZnO:scale"].value = 20000.0 / peak
    sim.params["h0:bkg:0"].value = 100.0
    sim.params.apply_all()
    y = np.random.default_rng(5).poisson(sim.calculate(0).y_calc).astype(np.float64)
    proj = _project(_zno(0.380), y)
    proj.params["h0:ZnO:scale"].value = 20000.0 / peak
    proj.params["h0:bkg:0"].value = 100.0
    proj.params.apply_all()
    proj.vary("h0:ZnO:scale", "ZnO:Zn:z", "ZnO:O:z")
    proj.refine(max_cycles=10)
    notes = [n for n in proj.diagnostics() if "組み合わせでしか決まりません" in n]
    assert len(notes) == 1
    assert "c 軸の向きの原点が対称性で決まらない空間群(極性)" in notes[0]
    assert "いちばん重い原子の z を固定する" in notes[0]
