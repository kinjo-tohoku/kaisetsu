"""実データでの確認(2026-12-12)で見つけた GUI の不具合の回帰テスト。

記録: docs/validation/realdata_2026-12-12.md。
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QInputDialog

from kaisetsu.gui.main_window import MainWindow
from kaisetsu.pattern.presets import instrument_from_preset


def test_wizard_style_load_asks_which_bruker_range(
    qtbot, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """装置を先に渡す(ウィザードの)読み込みでも、2 レンジの .raw ならレンジを聞く。

    以前は聞かずに 1 つ目(10–90°)だけを読み、ウィザードの「読み込むバンクは完了のあとで
    選びます」と食い違っていた。
    """
    asked: list[list[str]] = []

    def get_item(parent, title, label, items, current=0, editable=False):  # type: ignore[no-untyped-def]
        asked.append(list(items))
        return items[1], True  # バンク 2

    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(get_item))
    win = MainWindow()
    qtbot.addWidget(win)
    inst, smp = instrument_from_preset("cu-filter")
    assert win.load_data_file(
        str(data_dir / "kaolinite" / "Keokuk kaolinite.RAW"), inst, smp, n_background=12
    )
    assert len(asked) == 1 and len(asked[0]) == 3  # バンク 1、2、すべて
    x = win.project.histograms[0].data.x
    assert x[0] == pytest.approx(80.0) and x[-1] == pytest.approx(150.0)
