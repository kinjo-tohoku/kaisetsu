"""「すべて初期値に戻す」は、標準手順が付けた拘束と上下限も外す(レビュー 2026-12-16 の対応中に確認)。"""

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
    SpaceGroup,
    Structure,
)
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.pattern.instrument import SampleGeometry


def _window(qtbot, data_dir: Path) -> MainWindow:
    win = MainWindow()
    qtbot.addWidget(win)
    inst = CWInstrument(
        Radiation.xray(1.5405, 1.5443, 0.5), u=0.002, v=-0.002, w=0.004, polarization=0.7
    )
    win.load_data_file(str(data_dir / "pbso4" / "PBSO4.XRA"), inst, SampleGeometry())
    win.add_phase_file(str(data_dir / "pbso4" / "PbSO4-Wyckoff.cif"), name="PbSO4")
    win.project.set_range(0, 20.0, 50.0)
    win._refresh_all()
    return win


def test_reset_all_removes_ties_and_limits_added_after_loading(qtbot, data_dir: Path) -> None:
    win = _window(qtbot, data_dir)
    proj = win.project
    o1, o2, o3 = (
        p.name for p in proj.params if p.name.startswith("PbSO4:O") and p.name.endswith(":uiso")
    )
    initial = {n: proj.params[n].initial for n in (o1, o2, o3)}
    default_min = proj.params[o1].min
    # 標準手順が軽原子の U_iso にすること: 1 つを主にして残りを拘束し、主を 0 以上に限る
    proj.params[o1].value = 0.02
    proj.params[o1].limit(lower=0.0)
    proj.tie(o2, o1)
    proj.tie(o3, o1)
    assert proj.params[o2].value == pytest.approx(0.02)

    win.reset_to_initial(confirm=False)

    proj = win.project
    assert all(proj.params[n].tie is None for n in (o1, o2, o3))
    assert proj.params[o1].min_limit is None and proj.params[o1].min == default_min
    for n in (o1, o2, o3):
        assert proj.params[n].value == pytest.approx(initial[n])
    assert "拘束と上下限も外しました(3 個)" in win.log_view.toPlainText()

    # Ctrl+Z で、戻す前(拘束あり、0.02)に戻れる
    win.undo_refine()
    proj = win.project
    assert proj.params[o2].tie is not None and proj.params[o3].tie is not None
    assert proj.params[o1].min_limit == 0.0
    assert proj.params[o3].value == pytest.approx(0.02)


def test_reset_all_goes_back_to_weights_from_the_observed_counts(qtbot, data_dir: Path) -> None:
    """「すべて初期値に戻す」は、標準の手順が入れた重みの切り替えも戻す(Ctrl+Z で元に戻る)。"""
    win = _window(qtbot, data_dir)
    h = win.project.histograms[0]
    h.model_weights = True

    win.reset_to_initial(confirm=False)

    assert not win.project.histograms[0].model_weights
    assert "観測のカウントから作るものに戻しました" in win.log_view.toPlainText()
    win.undo_refine()
    assert win.project.histograms[0].model_weights


def test_drop_added_constraints_keeps_the_ties_of_the_model() -> None:
    st = Structure(
        Lattice.cubic(5.431),
        SpaceGroup.from_symbol("F d -3 m"),
        [AtomSite("Si", "Si", [0, 0, 0], u_iso=0.005)],
    )
    x = np.arange(20.0, 60.0, 0.05)
    proj = Project()
    proj.add_phase(st, name="Si")
    proj.add_histogram(
        PowderData(x, np.full(len(x), 100.0)), CWInstrument(Radiation.xray(1.5406)), n_background=3
    )
    assert proj.params["Si:cell:b"].tie is not None  # 立方晶の b = a
    proj.tie("h0:inst:zero", "h0:bkg:1", 0.0, 0.01)
    proj.params["Si:Si:uiso"].limit(lower=0.0)

    dropped = proj.drop_added_constraints()

    assert sorted(dropped) == ["Si:Si:uiso", "h0:inst:zero"]
    assert proj.params["h0:inst:zero"].tie is None
    assert proj.params["Si:Si:uiso"].min_limit is None and proj.params["Si:Si:uiso"].min < 0.0
    assert proj.params["Si:cell:b"].tie is not None and proj.params["Si:cell:c"].tie is not None
    # 何も足していなければ何も外さない
    assert proj.drop_added_constraints() == []
