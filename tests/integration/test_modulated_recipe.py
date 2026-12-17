"""変調構造(非整合)の相を標準の手順で精密化する(合成データ)。

電荷密度波に伴う格子の変調(X 線、位置の変調の振幅と変調ベクトル)と、スピン密度波(中性子、
モーメントの振幅と変調ベクトル)を、ずらした初期値から取り戻す。
"""

from __future__ import annotations

import numpy as np

from kaisetsu.api import (
    AtomSite,
    CWInstrument,
    Lattice,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    Structure,
)
from kaisetsu.crystal.modulation import superspace_group
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.refine.recipe import standard_recipe

#: 正方 P4/mmm(00γ)0000: q は c 軸の向き、x4 の並進なし
P4MMM_OPS = [
    "x1,x2,x3,x4",
    "-x2,x1,x3,x4",
    "-x1,-x2,x3,x4",
    "x2,-x1,x3,x4",
    "-x1,x2,-x3,-x4",
    "x1,-x2,-x3,-x4",
    "x2,x1,-x3,-x4",
    "-x2,-x1,-x3,-x4",
    "-x1,-x2,-x3,-x4",
    "x2,-x1,-x3,-x4",
    "x1,x2,-x3,-x4",
    "-x2,x1,-x3,-x4",
    "x1,-x2,x3,x4",
    "-x1,x2,x3,x4",
    "-x2,-x1,x3,x4",
    "x2,x1,x3,x4",
]
#: 直方晶、c 軸の向きのスピン密度波を許す磁気の超空間群(時間反転と x4 の半周期の並進の組つき)
SDW_OPS = [
    "x1,x2,x3,x4,+1",
    "-x1,-x2,x3,x4,+1",
    "x1,-x2,-x3,-x4+1/2,+1",
    "-x1,x2,-x3,-x4+1/2,+1",
    "-x1,-x2,-x3,-x4,+1",
    "x1,x2,-x3,-x4,+1",
    "-x1,x2,x3,x4+1/2,+1",
    "x1,-x2,x3,x4+1/2,+1",
]
SDW_CENTERINGS = ["x1,x2,x3,x4,+1", "x1,x2,x3,x4+1/2,-1"]


def _cdw(amplitude: float, qz: float) -> Structure:
    """c 軸に沿った縦波の変位(Nb は正弦、Se は余弦と正弦)。"""
    sg, mod = superspace_group(P4MMM_OPS, [0.0, 0.0, qz], max_order=2)
    return Structure(
        Lattice.from_parameters([3.9, 3.9, 6.2, 90, 90, 90]),
        sg,
        [
            AtomSite(
                "Nb",
                "Nb",
                [0, 0, 0],
                u_iso=0.004,
                displacement_cos=[[0, 0, 0]],
                displacement_sin=[[0, 0, amplitude]],
            ),
            AtomSite(
                "Se",
                "Se",
                [0.5, 0.5, 0.27],
                u_iso=0.006,
                displacement_cos=[[0, 0, 0.6 * amplitude]],
                displacement_sin=[[0, 0, -0.4 * amplitude]],
            ),
        ],
        name="cdw",
        modulation=mod,
    )


def _sdw(amplitude: float, qz: float) -> Structure:
    sg, mod = superspace_group(SDW_OPS, [0.0, 0.0, qz], centerings=SDW_CENTERINGS)
    return Structure(
        Lattice.from_parameters([4.2, 5.1, 6.3, 90, 90, 90]),
        sg,
        [
            AtomSite(
                "Cr1",
                "Cr3+",
                [0, 0, 0],
                u_iso=0.004,
                moment_cos=[[0, 0, amplitude]],
                moment_sin=[[0, 0, 0]],
            ),
            AtomSite("O1", "O", [0.31, 0.22, 0.13], u_iso=0.006),
        ],
        name="sdw",
        modulation=mod,
    )


def _project(
    st: Structure, instrument: CWInstrument, x: np.ndarray, y: np.ndarray | None = None
) -> Project:
    project = Project("mod")
    project.add_phase(st, name="P")
    project.add_histogram(
        PowderData(x, np.ones_like(x) if y is None else y),
        instrument,
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=3,
    )
    project.build_parameters()
    return project


def _simulate(project: Project, peak: float, background: float, seed: int) -> np.ndarray:
    top = float(project.calculate(0).y_calc.max())
    project.params["h0:P:scale"].value = peak / top
    project.params["h0:bkg:0"].value = background
    project.params.apply_all()
    rng = np.random.default_rng(seed)
    return rng.poisson(project.calculate(0).y_calc).astype(np.float64)


def test_standard_recipe_recovers_a_displacive_modulation() -> None:
    x = np.arange(8.0, 110.0, 0.02)
    instrument = CWInstrument(Radiation.xray(1.5406), u=0.004, v=-0.003, w=0.004, x=0.02, y=0.02)
    sim = _project(_cdw(0.012, 0.283), instrument, x)
    y = _simulate(sim, 40000.0, 80.0, seed=1)
    scale_true = sim.params["h0:P:scale"].value
    project = _project(_cdw(0.008, 0.280), instrument, x, y)
    project.params["h0:P:scale"].value = 0.75 * scale_true
    project.params.apply_all()
    recipe = standard_recipe("*", "h*")
    names = [s.name for s in recipe.steps_for(project)]
    assert "位置の変調" in names and "変調ベクトル" in names and "磁気モーメント" not in names
    recipe.run(project)
    rf = project.rfactors()["total"]
    assert rf.chi2 < 1.3, rf
    for name, truth in (
        ("P:mod:qz", 0.283),
        ("P:Nb:zs1", 0.012),
        ("P:Se:zc1", 0.0072),
        ("P:Se:zs1", -0.0048),
        ("P:Se:z", 0.27),
    ):
        p = project.params[name]
        assert p.esd is not None and p.esd > 0, name
        assert abs(p.value - truth) < 4 * p.esd, (name, p.value, p.esd)
    assert project.params["P:mod:qz"].esd < 5e-4  # type: ignore[operator]
    # 対称性で 0 の成分は動かない
    assert project.params["P:Nb:zc1"].locked and project.params["P:Nb:zc1"].value == 0.0
    summary = project.summary()
    assert "変調ベクトル q" in summary and " ± " in summary


def test_standard_recipe_recovers_a_spin_density_wave() -> None:
    x = np.arange(6.0, 120.0, 0.05)
    instrument = CWInstrument(Radiation.neutron(2.4), u=0.08, v=-0.08, w=0.08, x=0.0, y=0.0)
    sim = _project(_sdw(1.8, 0.283), instrument, x)
    y = _simulate(sim, 60000.0, 150.0, seed=3)
    scale_true = sim.params["h0:P:scale"].value
    project = _project(_sdw(1.0, 0.280), instrument, x, y)
    project.params["h0:P:scale"].value = 0.7 * scale_true
    project.params.apply_all()
    recipe = standard_recipe("*", "h*")
    names = [s.name for s in recipe.steps_for(project)]
    assert "磁気モーメント" in names and "変調ベクトル" in names and "位置の変調" not in names
    recipe.run(project)
    rf = project.rfactors()["total"]
    assert rf.chi2 < 1.3, rf
    amplitude = project.params["P:Cr1:mzc1"]
    assert amplitude.esd is not None and 0.0 < amplitude.esd < 0.05
    assert abs(abs(amplitude.value) - 1.8) < 4 * amplitude.esd
    qz = project.params["P:mod:qz"]
    assert qz.esd is not None and 0.0 < qz.esd < 2e-3
    assert abs(qz.value - 0.283) < 4 * qz.esd
    # 平均のモーメントと、許されない成分は 0 のまま
    for tail in ("mx", "my", "mz", "mxc1", "myc1", "mzs1"):
        assert project.params[f"P:Cr1:{tail}"].value == 0.0
    oxygen = project.params["P:O1:x"]
    assert oxygen.esd is not None and abs(oxygen.value - 0.31) < 4 * oxygen.esd
