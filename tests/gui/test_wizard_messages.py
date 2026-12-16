"""ウィザードの案内: Le Bail との比較の文と、装置ページの「波長がどこから来たか」。"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.wizard import StartWizard, companion_message, file_hint_text


def test_companion_message_when_le_bail_also_fails() -> None:
    """Le Bail でも合わないときは、構造ではなくピークの位置(CIF・波長)を先に疑わせる。

    付属の FAP のデータに LaB6 の CIF を当てると Rietveld 63.2%、Le Bail 67.6%(χ² 145)。
    以前は「差は小さく、残る残差はピーク形状や背景の限界です」と出ていた。
    """
    text = companion_message(67.57, 63.21, 145.5)
    assert "Le Bail(構造なし)でも" in text
    assert "CIF の取り違え" in text and "波長" in text
    assert "限界です" not in text
    # 中性子のデータを Cu Kα のまま読んだとき(Rietveld 52.7%、Le Bail 39.1%、χ² 215)も同じ
    assert "Le Bail(構造なし)でも" in companion_message(39.11, 52.68, 215.2)


def test_companion_message_for_ordinary_fits_is_unchanged() -> None:
    # 付属の FAP: 差が小さい
    assert "差は小さく" in companion_message(7.39, 8.44, 1.74)
    # 付属の LaB6: 構造モデルを疑う
    assert "説明できない分" in companion_message(3.88, 7.85, 5.23)
    # 計数の少ないデータ: Rwp は大きいが χ² は 1 に近い。位置が合っていないとは言わない
    assert "Le Bail(構造なし)でも" not in companion_message(35.0, 36.0, 1.2)


def test_file_hint_text() -> None:
    assert "書かれていません" in file_hint_text({})
    assert "1.54060" in file_hint_text({"wavelength": 1.5406})
    assert "X 線" in file_hint_text({"wavelength": 1.5406})
    assert "中性子" in file_hint_text({"wavelength": 1.909, "probe": "neutron"})
    assert "ターゲット Co" in file_hint_text({"target": "co"})
    # 波長が 0 や文字列のファイルは「書かれていない」と同じ
    assert "書かれていません" in file_hint_text({"wavelength": 0.0})
    assert "書かれていません" in file_hint_text({"wavelength": "?"})


def test_instrument_page_says_where_the_wavelength_came_from(qtbot, data_dir: Path) -> None:  # type: ignore[no-untyped-def]
    """装置ページの欄の上に、波長がファイルから来たのか既定値のままなのかが出る。"""
    win = MainWindow()
    qtbot.addWidget(win)
    wiz = StartWizard(win)
    qtbot.addWidget(wiz)
    wiz.show()
    note = wiz.page_inst.file_note
    assert note.text() == ""
    # GSAS 形式のデータには波長が無い
    wiz.page_data.edit.setText(str(data_dir / "fap" / "FAP.XRA"))
    QApplication.processEvents()
    assert "書かれていません" in note.text()
    # Bruker .raw には波長がある
    wiz.page_data.edit.setText(str(data_dir / "lab6" / "LaB6_Jan2018.raw"))
    QApplication.processEvents()
    assert "書かれていたので" in note.text() and "1.540" in note.text()
    # TOF のデータでは、このページを使わない旨だけを出す
    wiz.page_data.edit.setText(str(data_dir / "nac" / "PG3_22048.gsa"))
    QApplication.processEvents()
    assert note.text() == ""
    assert not wiz.page_inst.dialog.isEnabled()
