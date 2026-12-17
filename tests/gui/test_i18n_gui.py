"""英語・中国語の表示で、画面に日本語が残っていないか(訳し漏れの回帰テスト)。

メインウィンドウ(メニュー・ツールバー・パネル・ログ)と主なダイアログ・ウィザードを en / zh で作り、
見える文字列(ラベル、ボタン、項目、見出し、ツールチップ、表の中身)を集めて調べる。英語は漢字・
かなが無いこと、中国語はかなが無いこと(漢字は日中で共通なので見ない)。言語の選択
(言語 / Language / 语言)と言語名は 3 言語で書いてあるので除く。

モジュールの import はこのファイルの先頭で済ませる(日本語のまま)。言語を変えた後に初めて import
すると、import 時に作る文字列が他のテストまで英語・中国語のままになるため。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import (
    QAbstractItemModel,
    QAbstractListModel,
    QAbstractTableModel,
    QModelIndex,
    Qt,
)
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QComboBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QTabWidget,
    QWidget,
    QWizard,
)

from kaisetsu.gui.background_dialog import BackgroundDialog
from kaisetsu.gui.dialogs import InstrumentDialog, PhaseNameDialog, RecipeDialog
from kaisetsu.gui.help_viewer import HelpWindow
from kaisetsu.gui.isotope_dialog import IsotopeDialog
from kaisetsu.gui.lattice_dialog import LatticeDialog
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.mem_dialog import MEMDialog
from kaisetsu.gui.pdf_dialogs import PDFRecipeDialog, TransformDialog
from kaisetsu.gui.phase_dialog import PhaseDialog
from kaisetsu.gui.profile_dialog import ProfileScanDialog
from kaisetsu.gui.range_dialog import RangeDialog
from kaisetsu.gui.residual_dialog import ResidualDialog
from kaisetsu.gui.restraint_dialog import RestraintDialog
from kaisetsu.gui.search_dialog import SearchDialog
from kaisetsu.gui.sequence_dialog import SequenceDialog
from kaisetsu.gui.stability_dialog import StabilityDialog
from kaisetsu.gui.tof_dialog import TOFInstrumentDialog
from kaisetsu.gui.wizard import StartWizard
from kaisetsu.i18n import LANGUAGE_NAMES, current_language, set_language

from .conftest import write_tiny_pattern

_KANA = re.compile(r"[぀-ヿ]")
_KANA_OR_KANJI = re.compile(r"[぀-ヿ㐀-䶿一-鿿]")
#: 3 言語で書いてある(どの言語でもこのまま出す)
_MULTILINGUAL = {"言語 / Language / 语言", *LANGUAGE_NAMES.values()}


def _model_texts(model: QAbstractItemModel, parent: QModelIndex, depth: int = 0) -> Iterator[str]:
    # QAbstractListModel の columnCount / hasChildren は PySide6 から呼べない(1 列で子は無い)
    is_list = isinstance(model, QAbstractListModel)
    n_columns = 1 if is_list else model.columnCount(parent)
    for c in range(n_columns):
        if depth == 0:
            for role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
                h = model.headerData(c, Qt.Orientation.Horizontal, role)
                if isinstance(h, str):
                    yield h
        for r in range(min(model.rowCount(parent), 200)):
            idx = model.index(r, c, parent)
            for role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
                v = model.data(idx, role)
                if isinstance(v, str):
                    yield v
            # 表のモデル(QTableWidget の中身など)も子を持たず、hasChildren は呼べない
            is_flat = is_list or isinstance(model, QAbstractTableModel)
            if not is_flat and c == 0 and depth < 3 and model.hasChildren(idx):
                yield from _model_texts(model, idx, depth + 1)


def _visible_texts(root: QWidget) -> Iterator[tuple[str, str]]:
    """root とその子の、画面に出る文字列(どこの文字列か, 文字列)。"""
    for w in [root, *root.findChildren(QWidget)]:
        kind = type(w).__name__
        if w.isWindow():
            yield f"{kind}.windowTitle", w.windowTitle()
        yield f"{kind}.toolTip", w.toolTip()
        if isinstance(w, (QAbstractButton, QLabel)):
            yield kind, w.text()
        if isinstance(w, QGroupBox):
            yield kind, w.title()
        if isinstance(w, QLineEdit):
            yield f"{kind}.placeholder", w.placeholderText()
        if isinstance(w, QPlainTextEdit):
            yield kind, w.toPlainText()
        if isinstance(w, QComboBox):
            for i in range(w.count()):
                yield f"{kind}.item", w.itemText(i)
        if isinstance(w, QTabWidget):
            for i in range(w.count()):
                yield f"{kind}.tab", w.tabText(i)
        if isinstance(w, QMenu):
            yield f"{kind}.title", w.title()
        if isinstance(w, QWizard):
            for pid in w.pageIds():
                page = w.page(pid)
                yield "QWizardPage.title", page.title()
                yield "QWizardPage.subTitle", page.subTitle()
        if isinstance(w, QAbstractItemView) and w.model() is not None:
            for text in _model_texts(w.model(), QModelIndex()):
                yield f"{kind}.item", text
    for a in root.findChildren(QAction):
        yield "QAction", a.text()
        yield "QAction.toolTip", a.toolTip()
        yield "QAction.statusTip", a.statusTip()


def _leftovers(root: QWidget, lang: str) -> list[str]:
    pattern = _KANA_OR_KANJI if lang == "en" else _KANA
    found = []
    for where, text in _visible_texts(root):
        if text and text not in _MULTILINGUAL and pattern.search(text):
            found.append(f"{type(root).__name__} / {where}: {text[:120]!r}")
    return sorted(set(found))


@pytest.fixture(params=["en", "zh"])
def ui_language(request: pytest.FixtureRequest) -> Iterator[str]:
    before = current_language()
    set_language(request.param)
    try:
        yield request.param
    finally:
        set_language(before)


def test_no_japanese_left_on_screen(
    qtbot, tmp_path: Path, data_dir: Path, ui_language: str
) -> None:  # type: ignore[no-untyped-def]
    from kaisetsu.api import CWInstrument, Radiation, SampleGeometry
    from kaisetsu.pattern.instrument import GeometryKind
    from kaisetsu.pattern.tof import TOFInstrument

    win = MainWindow()
    qtbot.addWidget(win)
    inst = CWInstrument(Radiation.xray(1.5406), w=0.01, s_l=0.01, h_l=0.01, polarization=0.7)
    assert win.load_data_file(
        str(write_tiny_pattern(tmp_path / "tiny.xy")), inst, SampleGeometry(), n_background=2
    )
    assert win.add_phase_file(str(data_dir / "pdf" / "Ni.cif"), name="Ni")
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    win.project.refine(max_cycles=3)
    win._refresh_all()
    h = win.project.histograms[0]
    tof = TOFInstrument(difc=20000.0, sig0=0.00042, sig1=51.2, flight_path_m=12.5)
    windows: list[QWidget] = [
        win,
        StartWizard(win),
        InstrumentDialog(h.instrument, h.sample, win),
        RecipeDialog(["Ni"], win),
        PhaseNameDialog("Ni", win),
        BackgroundDialog(8),
        PhaseDialog(win.project, "Ni", 0),
        LatticeDialog(win.project, win, main=win),
        SequenceDialog(win.project),
        SearchDialog(win.project, apply=lambda _p, _r: True),
        ProfileScanDialog(win.project),
        StabilityDialog(win.project, apply=lambda _p: True),
        RestraintDialog(win.project),
        IsotopeDialog(["B", "La"], {}, win),
        RangeDialog(h, win),
        ResidualDialog(win.project),
        MEMDialog(win.project),
        TransformDialog(None, "Ni"),
        PDFRecipeDialog(["Ni"]),
        TOFInstrumentDialog(tof, None, SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER)),
        HelpWindow(win),
    ]
    found: list[str] = []
    for w in windows:
        if w is not win:
            qtbot.addWidget(w)
        found += _leftovers(w, ui_language)
    assert not found, f"{ui_language} の表示に日本語が残っています:\n" + "\n".join(found)
