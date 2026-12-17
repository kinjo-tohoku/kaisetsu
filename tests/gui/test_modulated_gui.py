"""変調構造(非整合)の相を GUI で扱う: CIF の読み込み、相の一覧、パラメータの絞り込み、反射の表示。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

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
from kaisetsu.crystal.cif import write_structure
from kaisetsu.crystal.modulation import superspace_group
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.pattern.instrument import GeometryKind


def _structure(amplitude: float) -> Structure:
    """単斜 P2/m(α0γ)0s。Nb は一般位置、Se は鏡映面の上。"""
    sg, mod = superspace_group(
        ["x1,x2,x3,x4", "x1,-x2,x3,x4+1/2", "-x1,-x2,-x3,-x4", "-x1,x2,-x3,-x4+1/2"],
        [0.21, 0.0, 0.137],
    )
    return Structure(
        Lattice.from_parameters([5.0, 6.0, 7.0, 90, 100, 90]),
        sg,
        [
            AtomSite(
                "Nb1",
                "Nb",
                [0.12, 0.21, 0.33],
                u_iso=0.004,
                displacement_cos=[[amplitude, 0.01, 0.015]],
                displacement_sin=[[-0.01, 0.02, 0.005]],
            ),
            AtomSite(
                "Se1",
                "Se",
                [0.4, 0.0, 0.1],
                u_iso=0.006,
                displacement_cos=[[0.0, 0.01, 0.0]],
                displacement_sin=[[0.0, 0.02, 0.0]],
            ),
        ],
        name="cdw",
        modulation=mod,
    )


def _instrument() -> CWInstrument:
    return CWInstrument(Radiation.xray(1.5406), u=0.01, v=-0.01, w=0.02, x=0.0, y=0.0)


@pytest.fixture
def modulated_window(qtbot, tmp_path: Path) -> MainWindow:  # type: ignore[no-untyped-def]
    """合成の X 線データと、変調構造の CIF を GUI の経路で読み込んだ窓。"""
    x = np.arange(8.0, 70.0, 0.04)
    sim = Project("sim")
    sim.add_phase(_structure(0.02), name="cdw")
    sim.add_histogram(
        PowderData(x, np.ones_like(x)),
        _instrument(),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=2,
    )
    sim.build_parameters()
    sim.params["h0:cdw:scale"].value = 20000.0 / float(sim.calculate(0).y_calc.max())
    sim.params["h0:bkg:0"].value = 50.0
    sim.params.apply_all()
    y = np.random.default_rng(2).poisson(sim.calculate(0).y_calc).astype(np.float64)
    np.savetxt(tmp_path / "x.xy", np.column_stack([x, y]))
    write_structure(_structure(0.015), tmp_path / "cdw.cif")
    win = MainWindow()
    qtbot.addWidget(win)
    win._inform = lambda title, text: None  # type: ignore[method-assign]
    assert win.load_data_file(
        str(tmp_path / "x.xy"),
        _instrument(),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=2,
    )
    assert win.add_phase_file(str(tmp_path / "cdw.cif"), name="cdw")
    return win


def _shown_names(win: MainWindow) -> list[str]:
    model = win.param_filter
    return [str(model.index(r, 0).data()) for r in range(model.rowCount())]


def _tree_texts(win: MainWindow) -> list[str]:
    out = []
    root = win.tree.topLevelItem(0)
    assert root is not None
    stack = [root]
    while stack:
        item = stack.pop()
        out.append(item.text(0))
        stack.extend(item.child(i) for i in range(item.childCount()))
    return out


def test_modulated_cif_is_loaded_and_shown(modulated_window: MainWindow) -> None:
    win = modulated_window
    st = win.project.phases["cdw"].structure
    assert st.modulation is not None
    np.testing.assert_allclose(st.modulation.q, [0.21, 0.0, 0.137])
    assert win.project.params["cdw:Nb1:xc1"].value == pytest.approx(0.015)
    # 相の一覧に変調ベクトルが出る
    assert any("変調 q = (0.21, 0, 0.137)" in text for text in _tree_texts(win))
    # 衛星反射が計算に入り、図のラベルに「+ q」「− q」が付く
    table = win.project.calculate(0).peaks[0]
    assert table.satellite is not None
    strong = int(np.argmax(np.where(table.satellite != 0, table.intensity, 0.0)))
    label = win.plot.reflection_text(float(table.two_theta[strong]), 0.02)
    assert " q)" not in label and (" + q" in label or " − q" in label)


def test_quick_filter_shows_the_modulation_parameters(modulated_window: MainWindow) -> None:
    win = modulated_window
    win._quick_filter("*:mod:*|*:*:[xyz][cs][0-9]*|*:*:m[xyz][cs][0-9]*", "phase")
    names = _shown_names(win)
    assert names[:3] == ["cdw:mod:qx", "cdw:mod:qy", "cdw:mod:qz"]
    assert "cdw:Nb1:xc1" in names and "cdw:Se1:ys1" in names
    assert not any(n.endswith((":x", ":uiso", ":occ", ":a")) for n in names)
    # 「原子」のボタンは座標だけ(変調の係数は混ざらない)
    win._quick_filter("*:*:[xyz]", "phase")
    assert all(n.rsplit(":", 1)[1] in ("x", "y", "z") for n in _shown_names(win))


def test_refining_the_modulation_in_the_window(qtbot, modulated_window: MainWindow) -> None:
    win = modulated_window
    win.project.vary("h0:bkg:*", "h0:cdw:scale", "cdw:Nb1:xc1")
    win.refine()
    qtbot.waitUntil(lambda: not win.is_running(), timeout=120_000)
    amplitude = win.project.params["cdw:Nb1:xc1"]
    assert amplitude.esd is not None and abs(amplitude.value - 0.02) < 4 * amplitude.esd
    assert "Nb1 の位置の変調" in win.project.summary()


def test_satellite_order_can_be_raised(
    modulated_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = modulated_window
    mod = win.project.phases["cdw"].structure.modulation
    assert mod is not None and mod.max_order == 1
    before = len(win.project.calculate(0).peaks[0].hkl)
    # 取り消しでは何も変わらない
    monkeypatch.setattr(win, "_ask_satellite_order", lambda name, current: None)
    win.edit_satellite_order()
    assert mod.max_order == 1
    monkeypatch.setattr(win, "_ask_satellite_order", lambda name, current: 2)
    win.edit_satellite_order()
    assert mod.max_order == 2
    table = win.project.calculate(0).peaks[0]
    assert table.satellite is not None and len(table.hkl) > before
    assert set(np.abs(table.satellite).tolist()) == {0, 1, 2}
    assert win.is_dirty()
