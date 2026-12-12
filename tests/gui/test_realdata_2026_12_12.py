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


def test_isotope_dialog_sets_histogram_isotopes(
    qtbot, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """「データ → 中性子の同位体」で ¹¹B を選ぶと、ヒストグラムの isotopes に入る。"""
    from PySide6.QtWidgets import QDialog

    from kaisetsu.api import CWInstrument, Radiation, SampleGeometry
    from kaisetsu.gui.isotope_dialog import IsotopeDialog
    from kaisetsu.pattern.instrument import GeometryKind

    win = MainWindow()
    qtbot.addWidget(win)
    inst = CWInstrument(Radiation.neutron(1.909), u=0.1, v=-0.2, w=0.2)
    smp = SampleGeometry(GeometryKind.DEBYE_SCHERRER)
    assert win.load_data_file(str(data_dir / "pbso4" / "PBSO4.CWN"), inst, smp, n_background=4)
    assert win.add_phase_file(str(data_dir / "lab6" / "LaB6_COD1000055.cif"), name="LaB6")
    dlg = IsotopeDialog(["B", "La"], {}, win)
    qtbot.addWidget(dlg)
    assert list(dlg.combos) == ["B"]  # La には表に同位体が無い

    def fake_exec(self: IsotopeDialog) -> QDialog.DialogCode:
        self.combos["B"].setCurrentIndex(self.combos["B"].findData("11B"))
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(IsotopeDialog, "exec", fake_exec)
    win._set_dirty(False)
    win.edit_isotopes()
    assert win.project.histograms[0].isotopes == {"B": "11B"} and win.isWindowModified()


def test_wizard_data_page_mentions_bruker_ranges(qtbot, data_dir: Path) -> None:  # type: ignore[no-untyped-def]
    """ウィザードの 1 ページ目で、X 線の複数レンジも「完了のあとで選びます」と知らせる
    (以前は TOF の複数バンクだけ。Gemini のレビュー 2026-12-13)。"""
    from kaisetsu.gui.wizard import StartWizard

    win = MainWindow()
    qtbot.addWidget(win)
    wiz = StartWizard(win)
    qtbot.addWidget(wiz)
    text = wiz.page_data.describe(str(data_dir / "kaolinite" / "Keokuk kaolinite.RAW"))
    assert "レンジ / BANK が 2 個" in text
    assert "BANK" not in wiz.page_data.describe(str(data_dir / "pbso4" / "PBSO4.XRA"))
