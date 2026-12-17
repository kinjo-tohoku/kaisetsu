"""磁気構造の相を標準の手順で精密化する(合成の中性子データ、核 + 磁気)。"""

from __future__ import annotations

from collections.abc import Iterator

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
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.refine.recipe import standard_recipe
from kaisetsu.scattering import magnetic as magff


@pytest.fixture(autouse=True)
def _test_ion() -> Iterator[None]:
    before = dict(magff._TABLE)
    # テスト用の係数(実在のイオンの値ではない)
    magff.register_magnetic_form_factor("Mn2+", (0.4, 12.0, 0.6, 5.0, 0.0, 0.0, 0.0))
    yield
    magff._TABLE.clear()
    magff._TABLE.update(before)


def _structure(a: float, moment: float, z_oxygen: float) -> Structure:
    """反体心の反強磁性(Mn が (0,0,0) と (1/2,1/2,1/2) で逆向き)+ 一般位置の O。点群は 2/m。"""
    sg = SpaceGroup.from_magnetic_symops(
        ["x,y,z,+1", "-x,-y,z,+1", "x,y,-z,+1", "-x,-y,-z,+1"],
        ["x,y,z,+1", "x+1/2,y+1/2,z+1/2,-1"],
        name="P_I 2/m",
    )
    return Structure(
        Lattice.from_parameters([a, a, 6.0, 90, 90, 90]),
        sg,
        [
            AtomSite("Mn", "Mn2+", [0, 0, 0], u_iso=0.004, moment=[0.0, 0.0, moment]),
            AtomSite("O", "O2-", [0.25, 0.22, z_oxygen], u_iso=0.006),
        ],
        name="afm",
    )


def _project(st: Structure, y: np.ndarray | None = None) -> Project:
    x = np.arange(8.0, 120.0, 0.05)
    proj = Project("mag")
    proj.add_phase(st, name="afm")
    proj.add_histogram(
        PowderData(x, np.ones_like(x) if y is None else y),
        CWInstrument(Radiation.neutron(1.6), u=0.05, v=-0.06, w=0.08, x=0.0, y=0.0),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=3,
    )
    proj.build_parameters()
    return proj


def test_standard_recipe_recovers_the_moment_with_the_structure() -> None:
    sim = _project(_structure(4.0, 2.4, 0.30))
    sim.params["h0:afm:scale"].value = 60.0
    sim.params["h0:bkg:0"].value = 40.0
    sim.params.apply_all()
    y = np.random.default_rng(11).poisson(sim.calculate(0).y_calc).astype(np.float64)
    # 2/m の位置の Mn: c 成分だけが許される。初期値は格子・座標・モーメントとも少しずらす
    proj = _project(_structure(4.004, 1.5, 0.29), y)
    assert not proj.params["afm:Mn:mz"].locked and proj.params["afm:Mn:mx"].locked
    proj.params["h0:afm:scale"].value = 30.0
    proj.params.apply_all()
    recipe = standard_recipe("*", "h*")
    assert "磁気モーメント" in [s.name for s in recipe.steps_for(proj)]
    recipe.run(proj)
    rf = proj.rfactors()["total"]
    assert rf.chi2 < 1.3, rf
    mz = proj.params["afm:Mn:mz"]
    assert mz.esd is not None and 0.0 < mz.esd < 0.05
    assert abs(abs(mz.value) - 2.4) < 4 * mz.esd
    z = proj.params["afm:O:z"]
    assert z.esd is not None and abs(z.value - 0.30) < 4 * z.esd
    assert abs(proj.params["afm:cell:a"].value - 4.0) < 5e-4
    assert any("段階 '磁気モーメント'" in line for line in proj.log)
    assert "Mn の磁気モーメント: 2." in proj.summary()
