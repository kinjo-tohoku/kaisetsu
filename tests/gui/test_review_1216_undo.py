"""外部レビュー(2026-12-16)の回帰テスト: Ctrl+Z、表の編集、逐次精密化のダイアログ(GUI)。

ID は指摘の番号(RA = 精密化の核、P = 同じ範囲の別の指摘、GA / GB = GUI)。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt

from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.param_model import COL_DESC, COL_VALUE, COL_VARY
from kaisetsu.gui.sequence_dialog import SequenceDialog
from kaisetsu.gui.worker import RefineWorker
from kaisetsu.pattern.instrument import CWInstrument, SampleGeometry
from kaisetsu.refine.project import Project
from kaisetsu.refine.recipe import Recipe, standard_recipe
from kaisetsu.scattering import Radiation
from tests.gui.conftest import write_tiny_pattern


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
        replace(s, max_cycles=3)
        for s in std.steps
        if s.name in ("スケールと背景", "変位パラメータ")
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


# ----------------------------------------------------------------------
# GB-11: 逐次精密化の最後のデータが失敗したら「結果をメインに反映」は押せない
# ----------------------------------------------------------------------
def test_sequence_result_is_not_applied_when_the_last_file_failed(
    qtbot, tiny_window: MainWindow, tmp_path: Path
) -> None:
    win = tiny_window
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    good = str(write_tiny_pattern(tmp_path / "s0.xy", scale=1.2, seed=1))
    missing = str(tmp_path / "no_such_file.xy")
    applied: list[Project] = []

    def run(paths: list[str]) -> SequenceDialog:
        dlg = SequenceDialog(win.project, apply=applied.append)
        qtbot.addWidget(dlg)
        dlg.set_paths(paths)
        dlg.run()
        qtbot.waitUntil(
            lambda: dlg._thread is not None and not dlg._thread.isRunning(), timeout=120_000
        )
        qtbot.waitUntil(lambda: dlg.run_btn.isEnabled(), timeout=5000)
        return dlg

    dlg = run([good, missing])
    assert dlg.result is not None and [r.ok for r in dlg.result.rows] == [True, False]
    assert not dlg.apply_btn.isEnabled()
    assert "最後のデータの精密化が失敗" in dlg.log.toPlainText()
    dlg.apply_to_main()
    assert applied == []
    assert dlg.save_btn.isEnabled()  # 表の CSV は保存できる
    # 最後のデータが成功していれば、途中の失敗があっても反映できる
    dlg = run([missing, good])
    assert dlg.result is not None and [r.ok for r in dlg.result.rows] == [False, True]
    assert dlg.apply_btn.isEnabled()
    dlg.apply_to_main()
    assert len(applied) == 1


# ----------------------------------------------------------------------
# P-2 / GA-4: 表で値を直したら、前の精密化の注意(未収束・相関)は出さない
# ----------------------------------------------------------------------
def _refined_unconverged(qtbot, data_dir: Path) -> MainWindow:
    """背景とスケールを精密化した後。直近の精密化は「評価回数の上限で停止」にしてある。"""
    win = _window(qtbot, data_dir)
    win.project.vary("h0:bkg:*", "h0:PbSO4:scale")
    fit = win.project.refine(max_cycles=3)
    win.project.last_fit = replace(fit, success=False, status=0)
    win._refresh_all()
    assert any("収束していません" in n for n in win.project.diagnostics())
    return win


def _index(win: MainWindow, name: str, column: int):
    """表(絞り込みを通した、利用者が触る側のモデル)での、パラメータ name の列 column。"""
    model = win.param_model
    row = next(r for r in range(model.rowCount()) if model.parameter(r).name == name)
    return win.param_filter.mapFromSource(model.index(row, column))


def test_editing_a_value_drops_the_notes_of_the_previous_refinement(qtbot, data_dir: Path) -> None:
    win = _refined_unconverged(qtbot, data_dir)
    proj = win.project
    assert proj.params["h0:bkg:0"].esd is not None
    idx = _index(win, "PbSO4:cell:a", COL_VALUE)
    new = proj.params["PbSO4:cell:a"].value + 0.01
    assert win.param_filter.setData(idx, repr(new), Qt.ItemDataRole.EditRole)
    assert proj.params["PbSO4:cell:a"].value == new
    assert proj.last_fit is None
    assert not any("収束していません" in n for n in proj.diagnostics())
    # 手で直していない量の esd は、前の精密化で求めた値として残す
    assert proj.params["h0:bkg:0"].esd is not None


def test_reopened_project_keeps_the_notes_of_the_last_refinement(
    qtbot, data_dir: Path, tmp_path: Path
) -> None:
    """GA-8: 保存して開き直しても、未収束の注意は「結果の要約」に出る。"""
    win = _refined_unconverged(qtbot, data_dir)
    win.project_path = tmp_path / "unconverged.kaisetsu.json"
    assert win.save_project()
    assert win.open_project_file(str(win.project_path))
    assert win.project.last_fit is not None and win.project.last_fit.hit_evaluation_limit
    assert any("収束していません" in n for n in win.project.diagnostics())
    assert win.project.params["h0:bkg:0"].esd is not None


def test_toggling_a_refine_check_keeps_the_notes(qtbot, data_dir: Path) -> None:
    win = _refined_unconverged(qtbot, data_dir)
    proj = win.project
    fit = proj.last_fit
    idx = _index(win, "h0:inst:w", COL_VARY)
    assert win.param_filter.setData(
        idx, Qt.CheckState.Checked.value, Qt.ItemDataRole.CheckStateRole
    )
    assert proj.params["h0:inst:w"].vary and win.is_dirty()
    assert proj.last_fit is fit
    assert any("収束していません" in n for n in proj.diagnostics())
    # セルを開いて同じ値のまま閉じただけでも残る
    vidx = _index(win, "PbSO4:cell:a", COL_VALUE)
    same = repr(float(proj.params["PbSO4:cell:a"].value))
    assert win.param_filter.setData(vidx, same, Qt.ItemDataRole.EditRole)
    assert proj.last_fit is fit
