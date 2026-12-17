"""結果の確かさの点検のダイアログ: 解き直しは複製の上で行い、良い解が見つかったときだけ反映できる。"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from kaisetsu.gui import stability_dialog as stability_mod
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.stability_dialog import StabilityDialog, spread_row
from kaisetsu.io.project import clone_project
from kaisetsu.refine.search.reliability import Spread, StabilityResult, StartRun


def _refine(win: MainWindow) -> None:
    win.project.vary("h0:bkg:*", "h0:Ni:scale", "Ni:cell:a", "h0:inst:w", "Ni:Ni1:uiso")
    win.project.refine(max_cycles=10)
    win._refresh_all()


def _wait(qtbot, dlg: StabilityDialog) -> None:  # type: ignore[no-untyped-def]
    qtbot.waitUntil(
        lambda: dlg._thread is not None and not dlg._thread.isRunning(), timeout=300_000
    )
    qtbot.waitUntil(lambda: dlg.run_btn.isEnabled(), timeout=5000)


def test_spread_row() -> None:
    row = spread_row(Spread("P:A:uiso", 0.010, 0.002, 0.004, 0.011, "配向"))
    assert row == ["P:A:uiso", "0.01", "0.002", "0.004", "0.011", "3.0", "配向"]
    assert spread_row(Spread("P:A:x", 0.25, None, 0.25, 0.26))[2:6:3] == ["", ""]


def test_unrefined_project_cannot_be_checked(qtbot, tiny_window: MainWindow) -> None:
    dlg = StabilityDialog(tiny_window.project)
    qtbot.addWidget(dlg)
    assert not dlg.run_btn.isEnabled()
    assert "先に精密化してください" in dlg.text.toPlainText()
    assert dlg.apply_btn.isHidden()


def test_check_runs_on_a_copy_and_fills_the_tables(qtbot, tiny_window: MainWindow) -> None:
    win = tiny_window
    _refine(win)
    before = win.project.snapshot()
    dlg = StabilityDialog(win.project, apply=win._adopt_better_solution)
    qtbot.addWidget(dlg)
    dlg.starts.setValue(2)
    dlg.jobs.setValue(1)
    dlg.run()
    assert dlg.is_running() and dlg.cancel_btn.isEnabled()
    _wait(qtbot, dlg)
    res = dlg.result
    assert res is not None, dlg.text.toPlainText()
    assert len(res.starts) == 2 and res.models
    assert dlg.start_table.rowCount() == 2
    assert dlg.model_table.rowCount() == len(res.models)
    assert dlg.spread_table.rowCount() == len(res.model_spread)
    assert "結果の確かさの点検(Rwp" in dlg.text.toPlainText()
    assert dlg.save_btn.isEnabled()
    # 今より良い解が無ければ、反映のボタンは使えない
    assert not dlg.apply_btn.isHidden()
    assert dlg.apply_btn.isEnabled() == (res.better is not None)
    assert win.project.snapshot() == before


def test_better_solution_can_be_applied_and_undone(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    win = tiny_window
    _refine(win)
    before = win.project
    better = clone_project(before)
    better.params["h0:Ni:scale"].value *= 1.01
    better.params.apply_all()

    def fake_check(project, **_kw):  # type: ignore[no-untyped-def]
        return StabilityResult(
            rwp=0.05, n_free=5, need_same=0.002, scale=3.0,
            starts=[StartRun(1, 0.04, -0.3, "better")], better=better,
        )  # fmt: skip

    monkeypatch.setattr(stability_mod, "stability_check", fake_check)
    dlg = StabilityDialog(win.project, apply=win._adopt_better_solution)
    qtbot.addWidget(dlg)
    dlg.run()
    _wait(qtbot, dlg)
    assert dlg.apply_btn.isEnabled()
    assert "今の解より良い解が見つかりました" in dlg.text.toPlainText()
    dlg.apply_to_main()
    assert win.project is not before and win.project is not better
    assert win.project.params["h0:Ni:scale"].value == better.params["h0:Ni:scale"].value
    assert not dlg.apply_btn.isEnabled() and win.is_dirty()
    assert "より良い解を反映しました" in win.log_view.toPlainText()
    win.undo_refine()
    assert win.project is before
    # 記録の保存
    from PySide6.QtWidgets import QFileDialog

    out = tmp_path / "check.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), ""))
    dlg.save_record()
    assert out.read_text(encoding="utf-8").startswith("結果の確かさの点検")


def test_menu_action(qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
    win = tiny_window
    opened: list[bool] = []
    monkeypatch.setattr(
        stability_mod.StabilityDialog, "exec", lambda self: opened.append(self.apply is not None)
    )
    assert win.act_check.isEnabled()
    win.open_stability_check()
    assert opened == [True]
    win._set_running(True)
    try:
        assert not win.act_check.isEnabled()
        win.open_stability_check()
    finally:
        win._set_running(False)
    assert opened == [True]
