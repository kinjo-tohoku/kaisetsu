"""外部レビュー(2026-12-16)の回帰テスト: Ctrl+Z と表の編集(GUI)。

ID は指摘の番号(RA = 精密化の核、P = 同じ範囲の別の指摘、GA = GUI)。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt

from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.param_model import COL_DESC, COL_VALUE, COL_VARY
from kaisetsu.gui.worker import RefineWorker
from kaisetsu.pattern.instrument import CWInstrument, SampleGeometry
from kaisetsu.refine.recipe import Recipe, standard_recipe
from kaisetsu.scattering import Radiation


def _window(qtbot, data_dir: Path) -> MainWindow:
    """PbSO4(実験室 X 線)を 20〜50° に絞って読み込んだメインウィンドウ。"""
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


def _run(qtbot, win: MainWindow, worker: RefineWorker) -> None:
    with qtbot.waitSignal(worker.finished, timeout=120_000):
        win._start_worker(worker)
    qtbot.waitUntil(lambda: not win.act_stop.isEnabled(), timeout=5000)


def _row_text(win: MainWindow, name: str, column: int) -> str:
    model = win.param_model
    row = next(r for r in range(model.rowCount()) if model.parameter(r).name == name)
    return str(model.data(model.index(row, column)))


# ----------------------------------------------------------------------
# RA-2 / GA-2: 標準手順の張った拘束・上下限・チェックも Ctrl+Z で戻る
# ----------------------------------------------------------------------
def test_ctrl_z_removes_the_ties_of_the_standard_recipe(qtbot, data_dir: Path) -> None:
    win = _window(qtbot, data_dir)
    proj = win.project
    o_names = [
        p.name for p in proj.params if p.name.startswith("PbSO4:O") and p.name.endswith(":uiso")
    ]
    assert len(o_names) == 3
    for n, v in zip(o_names, (0.004, 0.012, 0.020), strict=True):
        proj.params[n].value = v
    proj.params.apply_all()
    proj.vary("h0:bkg:0")  # 利用者が入れていたチェック(標準手順は外して選び直す)
    win._refresh_all()
    values0 = proj.snapshot()
    vary0 = {p.name: p.vary for p in proj.params}

    # 標準手順のうち、軽原子の U_iso を共通にする段階まで(Pb が散乱を支配するので共通化される)
    std = standard_recipe("*", "h*")
    steps = [
        replace(s, max_cycles=3) for s in std.steps if s.name in ("スケールと背景", "変位パラメータ")
    ]
    _run(qtbot, win, RefineWorker(proj, Recipe(std.name, steps)))
    proj = win.project
    tied = [n for n in o_names if proj.params[n].tie is not None]
    master = next(n for n in o_names if proj.params[n].tie is None)
    assert len(tied) == 2 and proj.params[master].min == 0.0
    values1 = proj.snapshot()
    vary1 = {p.name: p.vary for p in proj.params}
    assert "拘束" in _row_text(win, tied[0], COL_DESC)

    win.undo_refine()
    assert all(proj.params[n].tie is None for n in o_names)
    assert proj.snapshot() == values0
    assert {p.name: p.vary for p in proj.params} == vary0
    assert proj.params[master].min == -0.05
    assert "拘束" not in _row_text(win, tied[0], COL_DESC)
    assert win.param_model._params is proj.params

    win.undo_refine()  # もう一度で、戻す前(精密化の後)に
    assert [n for n in o_names if proj.params[n].tie is not None] == tied
    assert proj.snapshot() == values1
    assert {p.name: p.vary for p in proj.params} == vary1
    assert proj.params[master].min == 0.0
    assert "拘束" in _row_text(win, tied[0], COL_DESC)


__all__ = ["COL_VALUE", "COL_VARY", "Qt"]
