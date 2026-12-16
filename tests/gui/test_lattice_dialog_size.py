"""「Le Bail で自動解析」のダイアログが画面からはみ出さない。"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication

from kaisetsu.api import Project
from kaisetsu.gui.help_viewer import HelpWindow
from kaisetsu.gui.lattice_dialog import LatticeDialog


def test_bottom_buttons_stay_inside_a_small_screen(qtbot) -> None:  # type: ignore[no-untyped-def]
    """画面の低いノート PC でも、下の行(CSV に保存、結果を開く、閉じる)が窓の中にある。

    以前は 1000×720 固定で、拡大率 150% の画面(使える高さ 690 px 前後)では下の行が画面の外に
    出た。オフスクリーンの画面は 800×600 なので、中身がスクロールになる。
    """
    dlg = LatticeDialog(Project("p"))
    qtbot.addWidget(dlg)
    dlg.show()
    QApplication.processEvents()
    screen = dlg.screen().availableGeometry()
    assert dlg.height() <= screen.height() - 60
    for button in (dlg.save_btn, dlg.open_btn):
        assert button.isVisible()
        bottom = button.mapTo(dlg, QPoint(0, button.height())).y()
        assert bottom <= dlg.height()
    # 実行のボタンはスクロールの中に残っている
    assert dlg.run_btn.isVisibleTo(dlg)


def test_help_window_fits_the_screen(qtbot) -> None:  # type: ignore[no-untyped-def]
    win = HelpWindow()
    qtbot.addWidget(win)
    screen = win.screen().availableGeometry()
    assert win.width() <= screen.width() and win.height() <= screen.height()
