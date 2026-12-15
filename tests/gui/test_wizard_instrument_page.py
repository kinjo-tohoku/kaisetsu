"""ウィザードの装置ページに、装置の欄(プリセット・波長・光学系)が表示される。"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.wizard import StartWizard


def test_instrument_page_shows_the_embedded_fields(qtbot, data_dir: Path) -> None:  # type: ignore[no-untyped-def]
    """装置ページに進むと、埋め込んだ装置の欄が見える。

    QDialog は親を付けて作っても独立した窓のままなので、そのままレイアウトに入れるとページと
    一緒には表示されない。このページは見出しだけになり、プリセットも波長も選べなかった。
    """
    win = MainWindow()
    qtbot.addWidget(win)
    wiz = StartWizard(win)
    qtbot.addWidget(wiz)
    wiz.show()
    wiz.page_data.edit.setText(str(data_dir / "fap" / "FAP.XRA"))
    wiz.next()
    wiz.page_phase.edit.setText(str(data_dir / "fap" / "fluorapatite_COD9001232.cif"))
    wiz.next()
    QApplication.processEvents()
    assert wiz.currentPage() is wiz.page_inst
    dialog = wiz.page_inst.dialog
    assert not dialog.isWindow()
    assert dialog.preset.isVisible() and dialog.lam1.isVisible() and dialog.geometry.isVisible()
    # OK / キャンセルはウィザードの「次へ」「キャンセル」に任せる
    assert not dialog.buttons.isVisible()


def test_wizard_is_not_larger_than_the_screen(qtbot) -> None:  # type: ignore[no-untyped-def]
    """装置の欄に合わせて広げても、画面からはみ出さない(はみ出す分はページの中でスクロール)。"""
    win = MainWindow()
    qtbot.addWidget(win)
    wiz = StartWizard(win)
    qtbot.addWidget(wiz)
    screen = wiz.screen().availableGeometry()
    assert 760 <= wiz.width() <= screen.width()
    assert 420 <= wiz.height() <= screen.height()
