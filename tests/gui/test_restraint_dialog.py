"""距離・結合角のソフト拘束のダイアログ: 候補から選んで、目標と標準偏差を決める。"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt

from kaisetsu.gui import restraint_dialog as restraint_mod
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.restraint_dialog import COL_ATOMS, COL_SIGMA, COL_TARGET, COL_USE, RestraintDialog


def _row(table, text: str) -> int:  # type: ignore[no-untyped-def]
    for r in range(table.rowCount()):
        if table.item(r, COL_ATOMS).text().startswith(text):
            return r
    raise AssertionError(f"{text} の行がありません")


def test_candidates_are_listed_and_checked_rows_become_restraints(
    qtbot, tiny_window: MainWindow
) -> None:
    win = tiny_window
    dlg = RestraintDialog(win.project)
    qtbot.addWidget(dlg)
    assert dlg.current_phase() == "Ni"
    # Ni(fcc): いちばん近い Ni–Ni は a/√2 = 2.49 Å、12 本
    assert dlg.distance_table.rowCount() == 1
    assert dlg.distance_table.item(0, COL_ATOMS).text().endswith("×12")
    assert dlg.restraints() == []
    dlg.distance_table.item(0, COL_USE).setCheckState(Qt.CheckState.Checked)
    dlg.distance_table.item(0, COL_TARGET).setText("2.50")
    dlg.distance_table.item(0, COL_SIGMA).setText("0.03")
    (r,) = dlg.restraints()
    assert (r.kind, r.phase, r.target, r.sigma) == ("distance", "Ni", 2.5, 0.03)
    assert [a.label for a in r.atoms] == ["Ni1", "Ni1"]
    # 数でない欄は受け付けない
    dlg.distance_table.item(0, COL_SIGMA).setText("abc")
    with pytest.raises(ValueError, match="数で入れてください"):
        dlg.restraints()
    # 距離の上限を縮めると候補が消える(チェックしていた拘束は消さずに残す)
    dlg.distance_table.item(0, COL_SIGMA).setText("0.03")
    dlg.max_distance.setValue(2.0)
    assert dlg.distance_table.rowCount() == 1
    assert dlg.distance_table.item(0, COL_USE).checkState() == Qt.CheckState.Checked


def test_existing_restraints_are_shown_checked(qtbot, tiny_window: MainWindow) -> None:
    win = tiny_window
    win.project.add_distance_restraint("Ni", "Ni1", "Ni1", target=2.6, sigma=0.05)
    win.project.restraint_weight = 3.0
    dlg = RestraintDialog(win.project)
    qtbot.addWidget(dlg)
    r = _row(dlg.distance_table, "Ni1–Ni1")
    assert dlg.distance_table.item(r, COL_USE).checkState() == Qt.CheckState.Checked
    assert dlg.distance_table.item(r, COL_TARGET).text() == "2.6000"
    assert dlg.distance_table.item(r, COL_SIGMA).text() == "0.05"
    assert dlg.weight.value() == 3.0
    assert dlg.restraints() == win.project.restraints
    # 結合角の候補(Ni–Ni–Ni: 60°、90°、120°、180°)
    angles = {dlg.angle_table.item(k, 2).text() for k in range(dlg.angle_table.rowCount())}
    assert {"60.00", "90.00", "120.00", "180.00"} <= angles


def test_menu_applies_the_restraints_and_forgets_the_undo(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    win = tiny_window
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    win.refine()
    qtbot.waitUntil(lambda: not win.is_running(), timeout=120_000)
    assert win.act_undo.isEnabled() and win.project.last_fit is not None
    win.project_path = tmp_path / "p.kaisetsu.json"
    assert win.save_project() and not win.is_dirty()

    def accept(self: RestraintDialog) -> object:
        self.distance_table.item(0, COL_USE).setCheckState(Qt.CheckState.Checked)
        self.weight.setValue(2.0)
        return RestraintDialog.DialogCode.Accepted

    monkeypatch.setattr(restraint_mod.RestraintDialog, "exec", accept)
    assert win.act_restraints.isEnabled()
    win.edit_restraints()
    assert len(win.project.restraints) == 1 and win.project.restraint_weight == 2.0
    assert win.is_dirty() and not win.act_undo.isEnabled() and win.project.last_fit is None
    log = win.log_view.toPlainText()
    assert "ソフト拘束を 1 個にしました(重み 2)" in log and "距離 Ni1–Ni1" in log
    # 何も変えずに OK しても、未保存にしない
    assert win.save_project() and not win.is_dirty()
    monkeypatch.setattr(
        restraint_mod.RestraintDialog, "exec", lambda self: RestraintDialog.DialogCode.Accepted
    )
    win.edit_restraints()
    assert not win.is_dirty() and len(win.project.restraints) == 1
    # 実行中は開かない
    win._set_running(True)
    try:
        assert not win.act_restraints.isEnabled()
    finally:
        win._set_running(False)
