"""初めて起動したときの配置: 図の幅が残ること、ログが数行見えること。"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from kaisetsu.gui.main_window import (
    LOG_FRACTION,
    PARAM_DOCK_WIDTH,
    TREE_WIDTH,
    MainWindow,
    default_param_dock_width,
)


def test_param_dock_default_width_leaves_room_for_the_plot() -> None:
    # 拡大率 150% のノート PC(窓 1240 px)では 440 px 固定だと窓の 35% を使っていた
    assert default_param_dock_width(1240) == 372
    assert default_param_dock_width(1400) == 420
    assert default_param_dock_width(1920) == PARAM_DOCK_WIDTH
    # 狭すぎる窓でも表の列が読める幅は残す
    assert default_param_dock_width(760) == 320


def test_log_shows_several_lines_and_the_tree_is_narrow(qtbot) -> None:  # type: ignore[no-untyped-def]
    """初めて表示したとき、ログが中央の高さの約 1/4、プロジェクトの木が約 180 px になる。

    部品の sizeHint まかせだと、ログが 3 行(約 55 px)、木が 250 px になっていた。
    """
    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(780, 560)
    win.show()
    qtbot.wait(50)
    QApplication.processEvents()
    center = win._center_split.height()
    log_height = win.log_view.height()
    assert log_height >= 80
    assert abs(log_height - center * LOG_FRACTION) <= 12
    assert abs(win.tree.width() - TREE_WIDTH) <= 12


def test_history_dock_shares_the_parameter_tab_on_a_narrow_screen(qtbot) -> None:  # type: ignore[no-untyped-def]
    """狭い画面では χ² の推移を左に置かず、パラメータ欄と同じ場所にタブで重ねる。

    左に置くと、構造の表示を隠した列を χ² の推移が 1 列まるごと使い、図の幅が 200 px ほどに
    なっていた(オフスクリーンの画面は 800 px で、狭い画面の扱いになる)。
    """
    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(780, 560)
    win.show()
    QApplication.processEvents()
    assert win.screen().availableGeometry().width() < 1500
    assert win.dockWidgetArea(win.history_dock) == Qt.DockWidgetArea.RightDockWidgetArea
    assert not win.history_dock.isVisible()
    plot_before = win.plot.width()
    win.history_dock.show()
    QApplication.processEvents()
    # 出しても図の幅は変わらない(隠れている間は、重なっている相手の一覧に出ない)
    assert abs(win.plot.width() - plot_before) <= 2
    assert win.history_dock in win.tabifiedDockWidgets(win.param_dock)
    assert win._history_shares_param_tab()


def test_layout_saved_by_an_older_version_is_not_restored(
    qtbot,  # type: ignore[no-untyped-def]
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """既定の配置を変える前の版で保存した配置は使わない(新しい既定に戻す)。"""
    monkeypatch.setenv("KAISETSU_SETTINGS_FILE", str(tmp_path / "k.ini"))
    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(780, 560)
    win.show()
    QApplication.processEvents()
    expected = win.param_dock.width()
    win.resizeDocks([win.param_dock], [expected + 60], Qt.Orientation.Horizontal)
    QApplication.processEvents()
    assert win.param_dock.width() > expected + 30
    # 以前の版の保存のしかた(版の番号なし)
    win.settings.setValue("mainwindow/state", win.saveState())
    win.settings.sync()
    monkeypatch.setattr(win, "_save_layout", lambda: None)
    win.close()
    QApplication.processEvents()

    win2 = MainWindow()
    qtbot.addWidget(win2)
    win2.resize(780, 560)
    win2.show()
    QApplication.processEvents()
    assert abs(win2.param_dock.width() - expected) <= 2
