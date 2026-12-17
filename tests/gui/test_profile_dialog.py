"""値を固定して決まり具合を調べるダイアログ: 走査は複製の上で行い、メインのプロジェクトを書き換えない。"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from kaisetsu.gui import profile_dialog as profile_mod
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.profile_dialog import ProfileScanDialog, scannable_names


def _refine(win: MainWindow) -> None:
    win.project.vary("h0:bkg:*", "h0:Ni:scale", "Ni:cell:a", "h0:inst:w")
    win.project.refine(max_cycles=10)
    win._refresh_all()


def _wait(qtbot, dlg: ProfileScanDialog) -> None:  # type: ignore[no-untyped-def]
    qtbot.waitUntil(
        lambda: dlg._thread is not None and not dlg._thread.isRunning(), timeout=120_000
    )
    qtbot.waitUntil(lambda: dlg.run_btn.isEnabled(), timeout=5000)


def test_scannable_names(qtbot, tiny_window: MainWindow) -> None:
    win = tiny_window
    _refine(win)
    free, fixed = scannable_names(win.project)
    assert "h0:Ni:scale" in free and "Ni:cell:a" in free
    # 対称性で決まっている量(立方晶の b、特殊位置の座標)と拘束された量は選べない
    assert "Ni:cell:b" not in free + fixed
    assert all(not win.project.params[n].locked for n in free + fixed)
    # 固定してある背景の項は出さない(動かしている背景の項は出す)
    assert not any(":bkg:" in n for n in fixed)
    assert any(":bkg:" in n for n in free)
    assert "Ni:Ni1:uiso" in fixed and "Ni:Ni1:occ" in fixed


def test_scan_runs_on_a_copy_and_shows_the_range(qtbot, tiny_window: MainWindow) -> None:
    win = tiny_window
    _refine(win)
    before = win.project.snapshot()
    dirty = win.is_dirty()
    dlg = ProfileScanDialog(win.project, name="h0:Ni:scale")
    qtbot.addWidget(dlg)
    assert dlg.current_name() == "h0:Ni:scale"
    assert dlg.span.placeholderText().startswith("自動(")
    assert not dlg.save_btn.isEnabled()
    dlg.jobs.setValue(1)
    dlg.n_points.setValue(5)
    dlg.run()
    assert dlg.is_running() and not dlg.run_btn.isEnabled() and dlg.cancel_btn.isEnabled()
    _wait(qtbot, dlg)
    res = dlg.result
    assert res is not None, dlg.text.toPlainText()
    assert res.name == "h0:Ni:scale" and len(res.good) >= 5
    text = dlg.text.toPlainText()
    assert "h0:Ni:scale を固定して残りを精密化し直した結果" in text and "1σ 相当の範囲" in text
    assert "図: 横軸は固定した値" in text
    x, y = dlg._curve.getData()
    assert len(x) == len(res.good) and min(y) == pytest.approx(0.0, abs=1e-9)
    assert dlg.save_btn.isEnabled()
    assert "点" in dlg.status.text()
    # メインのプロジェクトはそのまま
    assert win.project.snapshot() == before and win.is_dirty() == dirty


def test_bad_width_and_unrefined_project_are_reported(qtbot, tiny_window: MainWindow) -> None:
    win = tiny_window
    dlg = ProfileScanDialog(win.project)
    qtbot.addWidget(dlg)
    # まだ精密化していない: 固定してある量は選べるが、動かす変数が無いので走査できないと伝える
    assert dlg.param.count() > 0
    dlg.span.setText("abc")
    dlg.run()
    assert not dlg.is_running()
    assert "正の数" in dlg.text.toPlainText()
    dlg.span.setText("")
    dlg.jobs.setValue(1)
    dlg.run()
    _wait(qtbot, dlg)
    assert dlg.result is None
    assert "先に精密化してください" in dlg.text.toPlainText()


def test_menu_opens_the_dialog_with_the_selected_row(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    _refine(win)
    opened: list[str | None] = []
    monkeypatch.setattr(
        profile_mod.ProfileScanDialog, "exec", lambda self: opened.append(self.current_name())
    )
    for r in range(win.param_filter.rowCount()):
        src = win.param_filter.mapToSource(win.param_filter.index(r, 0))
        if win.param_model.parameter(src.row()).name == "Ni:cell:a":
            win.table.setCurrentIndex(win.param_filter.index(r, 0))
            break
    assert win.act_profile.isEnabled()
    win.open_profile_scan()
    assert opened == ["Ni:cell:a"]
    # 実行中は開かない
    win._set_running(True)
    try:
        assert not win.act_profile.isEnabled()
        win.open_profile_scan()
    finally:
        win._set_running(False)
    assert opened == ["Ni:cell:a"]


def test_csv_is_saved(qtbot, tiny_window: MainWindow, tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QFileDialog

    win = tiny_window
    _refine(win)
    dlg = ProfileScanDialog(win.project, name="h0:Ni:scale")
    qtbot.addWidget(dlg)
    dlg.jobs.setValue(1)
    dlg.n_points.setValue(5)
    dlg.run()
    _wait(qtbot, dlg)
    out = tmp_path / "scan.csv"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(out), "CSV (*.csv)"))
    dlg.save_csv()
    assert out.read_text(encoding="utf-8-sig").startswith("value,ssq,increase")
