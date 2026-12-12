"""コードレビュー(2026-12-12)の GUI の指摘の回帰テスト(オフスクリーン)。

記録: docs/validation/review_2026-12-12.md。ID はその表のもの(C = Codex、GM = メインウィンドウ、
GD = ダイアログ)。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QStyleOptionViewItem,
)

from kaisetsu.api import CWInstrument, Radiation, SampleGeometry
from kaisetsu.gui.dialogs import InstrumentDialog
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.param_model import COL_VALUE, parse_number
from kaisetsu.gui.wizard import StartWizard, _phase_name
from kaisetsu.io.project import clone_project
from kaisetsu.refine.project import safe_phase_name

from .conftest import write_tiny_pattern

SYNCHROTRON = "放射光 X 線 (キャピラリ, Debye-Scherrer)"


def _value_index(win: MainWindow, name: str) -> Any:
    model = win.param_model
    for r in range(model.rowCount()):
        if model.parameter(r).name == name:
            return model.index(r, COL_VALUE)
    raise AssertionError(name)


# ---------------------------------------------------------------- GM-1
def test_value_editor_is_a_line_edit_and_keeps_precision(tiny_window: MainWindow, qtbot) -> None:  # type: ignore[no-untyped-def]
    win = tiny_window
    model = win.param_model
    par = win.project.params["h0:inst:w"]
    par.value = 0.0123456789
    par.initial = 0.004
    par.esd = 0.0001
    par.apply()
    win._set_dirty(False)
    idx = _value_index(win, "h0:inst:w")
    # 編集用の値は文字列(最短の往復表現)。float を返すと Qt は小数 2 桁の QDoubleSpinBox を出す
    assert model.data(idx, Qt.ItemDataRole.EditRole) == repr(0.0123456789)
    delegate = win.table.itemDelegate()
    proxy_idx = win.param_filter.mapFromSource(idx)
    editor = delegate.createEditor(win.table.viewport(), QStyleOptionViewItem(), proxy_idx)
    assert isinstance(editor, QLineEdit) and not isinstance(editor, QDoubleSpinBox)
    delegate.setEditorData(editor, proxy_idx)
    assert editor.text() == repr(0.0123456789)
    # 開いて何も変えずに確定: 値も初期値も esd も未保存の印も変わらない(以前は 0.01 に丸まった)
    delegate.setModelData(editor, win.param_filter, proxy_idx)
    assert par.value == 0.0123456789 and par.initial == 0.004 and par.esd == 0.0001
    assert not win.isWindowModified()
    # 4 桁以上の値を打てる
    editor.setText("0.0045678")
    with qtbot.waitSignal(model.dataChanged) as blocker:
        delegate.setModelData(editor, win.param_filter, proxy_idx)
    assert par.value == 0.0045678 and par.initial == 0.0045678
    assert par.esd is None  # 手で直した値に前の esd は残さない
    assert win.isWindowModified()
    # 拘束で連動する行も描き直すように、表全体の変更として知らせる
    top, bottom = blocker.args[0], blocker.args[1]
    assert top.row() == 0 and bottom.row() == model.rowCount() - 1
    # 小数点のカンマ、全角数字、数でない文字列
    assert model.setData(idx, "0,006", Qt.ItemDataRole.EditRole) and par.value == 0.006
    assert model.setData(idx, "0.007", Qt.ItemDataRole.EditRole) and par.value == 0.007
    assert not model.setData(idx, "abc", Qt.ItemDataRole.EditRole) and par.value == 0.007
    assert not model.setData(idx, "nan", Qt.ItemDataRole.EditRole)
    assert parse_number("−1.5") == -1.5 and parse_number(" 1 234 ") == 1234.0
    assert parse_number("1,234.5") is None and parse_number("") is None


def test_table_edit_updates_dependent_rows(tiny_window: MainWindow) -> None:
    win = tiny_window
    model = win.param_model
    for n in "abc":
        win.project.params[f"Ni:cell:{n}"].esd = 1e-4
    assert model.setData(_value_index(win, "Ni:cell:a"), "3.53", Qt.ItemDataRole.EditRole)
    # 立方晶の b, c は a に従属: 値が追従し、古い esd は消える
    assert [win.project.params[f"Ni:cell:{n}"].value for n in "abc"] == [3.53, 3.53, 3.53]
    assert [win.project.params[f"Ni:cell:{n}"].esd for n in "abc"] == [None, None, None]


# ---------------------------------------------------------------- C-21 / GM-6
def test_table_edit_invalidates_results_of_hidden_histograms(
    tiny_window: MainWindow, tmp_path: Path
) -> None:
    win = tiny_window
    inst = CWInstrument(Radiation.xray(1.5406), w=0.01, s_l=0.01, h_l=0.01, polarization=0.7)
    assert win.load_data_file(
        str(write_tiny_pattern(tmp_path / "second.xy", seed=1)),
        inst,
        SampleGeometry(),
        n_background=2,
    )
    win.current_hist = 0
    win.recalculate()
    before = win.project.rfactors()["total"].rwp
    # 表示していない h1 のスケールを表で 3 倍にして F5
    par = win.project.params["h1:Ni:scale"]
    assert win.param_model.setData(
        _value_index(win, "h1:Ni:scale"), repr(3.0 * par.value), Qt.ItemDataRole.EditRole
    )
    win.recalculate()
    shown = win.project.rfactors()["total"].rwp
    fresh = clone_project(win.project).rfactors()["total"].rwp
    assert shown == pytest.approx(fresh) and abs(shown - before) > 0.05
    # 要約も今のモデルで計算し直した値
    assert f"{100 * fresh:.3f}%" in win.project.summary()


# ---------------------------------------------------------------- GM-4 / GM-11
def test_summary_is_blocked_while_running_and_scrolls(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    win._set_running(True)
    assert not win.act_summary.isEnabled()
    called: list[str] = []
    monkeypatch.setattr(win.project, "summary", lambda: called.append("summary") or "")
    win.show_summary()  # ショートカットなどで呼ばれても計算しない
    assert called == []
    win._set_running(False)
    monkeypatch.undo()
    monkeypatch.setattr(MainWindow, "_ask", lambda self, box: QMessageBox.StandardButton.Discard)
    shown: list[QDialog] = []
    monkeypatch.setattr(QDialog, "exec", lambda self: shown.append(self) or 0)
    assert win.act_summary.isEnabled()
    win.show_summary()
    assert len(shown) == 1
    views = shown[0].findChildren(QPlainTextEdit)
    assert views and "Rwp" in views[0].toPlainText()
    avail = win.screen().availableGeometry()
    assert shown[0].height() <= avail.height()  # 画面からはみ出さない(中身はスクロールする)


# ---------------------------------------------------------------- GM-10
def test_new_project_resets_filter_and_status(tiny_window: MainWindow) -> None:
    win = tiny_window
    win.filter_edit.setText("Ni:*")
    win.progress_label.setText("完了: Rwp = 12.3%")
    assert win.status_label.text().startswith("h0")
    assert win.new_project(confirm=False)
    assert win.filter_edit.text() == "" and win.param_filter.scope() == "all"
    assert win.progress_label.text() == "" and not win.status_label.text().startswith("h0")


# ---------------------------------------------------------------- GM-14
def test_bad_phase_name_is_reported_not_raised(
    tiny_window: MainWindow, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    messages: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: messages.append(str(a[2])) or None)
    cif = str(data_dir / "pdf" / "Ni.cif")
    for bad in ("a*b", "bkg", "h0", "x:y"):
        assert not win.add_phase_file(cif, name=bad)
    assert len(messages) == 4 and all("相を追加できませんでした" in m for m in messages)
    assert list(win.project.phases) == ["Ni"]
    # 既定の名前(CIF の名前やファイル名から作る)は使える形に直す
    assert safe_phase_name("a:b*c[1]") == "a_b_c_1_"
    assert safe_phase_name("bkg") == "phase_bkg" and safe_phase_name("h12") == "phase_h12"
    assert safe_phase_name("  ") == "phase" and safe_phase_name("PbSO4") == "PbSO4"
    assert _phase_name(cif) not in ("", "phase")


# ---------------------------------------------------------------- C-02 / GD-1 / GD-6
def test_instrument_hints_do_not_leave_cu_kalpha2(qtbot) -> None:  # type: ignore[no-untyped-def]
    def dialog() -> InstrumentDialog:
        dlg = InstrumentDialog(None, None)
        qtbot.addWidget(dlg)
        return dlg

    # Kα1 に単色化した XRDML(リーダーは λ2 を出さず monochromatic を立てる)
    dlg = dialog()
    dlg.apply_hints({"wavelength": 1.540598, "target": "Cu", "monochromatic": True})
    rad = dlg.result_instrument()[0].radiation
    assert rad.wavelength == pytest.approx(1.540598) and rad.wavelength2 is None
    # 放射光の pdCIF(特性 X 線でない波長だけ)。以前は Cu Kα2(1.5444 Å、50%)が付いたままだった
    dlg = dialog()
    dlg.apply_hints({"wavelength": 0.413909})
    rad = dlg.result_instrument()[0].radiation
    assert rad.wavelength == pytest.approx(0.413909)
    assert rad.wavelength2 is None and rad.wavelength3 is None
    # そのあとで放射光のプリセットを選んでも、ファイルの波長を仮の 0.5 Å に戻さない
    dlg.apply_preset_by_name(SYNCHROTRON)
    assert dlg.result_instrument()[0].radiation.wavelength == pytest.approx(0.413909)
    dlg.reset_hints()  # データを選び直したとき
    assert dlg.result_instrument()[0].radiation.wavelength == pytest.approx(0.5)
    # λ1 しか書かない形式(Bruker RAW など)で特性 X 線の Kα1: 実験室のデータなので Kα2 は既定のまま
    dlg = dialog()
    dlg.apply_hints({"wavelength": 1.5405929})
    rad = dlg.result_instrument()[0].radiation
    assert rad.wavelength2 == pytest.approx(1.5444274) and rad.ratio2 == pytest.approx(0.5)
    # Kα の加重平均(1.5418 Å)だけが書かれたファイルは Cu の Kα1 + Kα2 にする
    dlg = dialog()
    dlg.apply_hints({"wavelength": 1.5418})
    rad = dlg.result_instrument()[0].radiation
    assert rad.wavelength == pytest.approx(1.5405929) and rad.wavelength2 is not None
    # 中性子の pdCIF
    dlg = dialog()
    dlg.apply_hints({"wavelength": 1.909, "probe": "neutron"})
    rad = dlg.result_instrument()[0].radiation
    assert rad.is_neutron and rad.wavelength == pytest.approx(1.909)
    # ターゲットを「その他」にしたら Kα2 / Kβ は外れる
    dlg = dialog()
    assert dlg.use_ka2.isChecked()
    dlg.target.setCurrentIndex(dlg.target.count() - 1)
    dlg.lam1.setValue(0.5)
    rad = dlg.result_instrument()[0].radiation
    assert rad.wavelength == pytest.approx(0.5) and rad.wavelength2 is None


def test_instrument_dialog_accepts_short_wavelengths(qtbot) -> None:  # type: ignore[no-untyped-def]
    inst = CWInstrument(Radiation.xray(0.0709), w=0.001)
    dlg = InstrumentDialog(inst, SampleGeometry())
    qtbot.addWidget(dlg)
    out, _ = dlg.result_instrument()
    assert out.radiation.wavelength == 0.0709  # 以前は下限 0.1 Å に丸まった


# ---------------------------------------------------------------- C-04 / GD-9
def test_wizard_does_not_pair_tof_data_with_cw_instrument(
    qtbot, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    win = MainWindow()
    qtbot.addWidget(win)
    wiz = StartWizard(win)
    qtbot.addWidget(wiz)
    tof = str(data_dir / "nac" / "PG3_22048.gsa")
    wiz.page_data.edit.setText(tof)
    assert wiz.page_data.is_tof(tof)
    assert "TOF" in wiz.page_data.describe(tof) and "μs" in wiz.page_data.describe(tof)
    assert not wiz.page_inst.dialog.isEnabled() and not wiz.page_inst.tof_note.isHidden()
    wiz.page_phase.edit.setText(str(data_dir / "nac" / "NAC.cif"))
    calls: list[tuple[Any, ...]] = []

    def fake_load(path: str, instrument: Any = None, sample: Any = None, **kwargs: Any) -> bool:
        calls.append((path, instrument, sample))
        return False  # TOF 装置のダイアログをキャンセルしたのと同じ

    monkeypatch.setattr(win, "load_data_file", fake_load)
    wiz.accept()
    # 装置を渡さない(渡すと CW 装置のまま μs を度として読み込んでいた)。読み込み側が
    # バンクの選択と TOF 装置パラメータのダイアログを出す
    assert calls == [(tof, None, None)]
    # 定波長のデータに選び直すと装置ページは元に戻る
    cw = str(data_dir / "pbso4" / "PBSO4.XRA")
    wiz.page_data.edit.setText(cw)
    assert not wiz.page_data.is_tof(cw)
    assert wiz.page_inst.dialog.isEnabled() and wiz.page_inst.tof_note.isHidden()


# ---------------------------------------------------------------- ツリーの表示、GD-11
def test_tree_shows_kalpha2_and_cancelled_pdf_is_not_logged(
    qtbot, tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    from kaisetsu.gui.pdf_dialogs import PDFDataDialog

    win = MainWindow()
    qtbot.addWidget(win)
    inst = CWInstrument(Radiation.characteristic("Cu"), w=0.01)
    assert win.load_data_file(
        str(write_tiny_pattern(tmp_path / "t.xy")), inst, SampleGeometry(), n_background=2
    )
    labels = [
        win.tree.topLevelItem(0).child(1).child(i).text(0)
        for i in range(win.tree.topLevelItem(0).child(1).childCount())
    ]
    assert len(labels) == 1 and "+ Kα2" in labels[0]
    monkeypatch.setattr(PDFDataDialog, "exec", lambda self: QDialog.DialogCode.Rejected)
    win.load_pdf_file(str(data_dir / "pdf" / "Ni-xray.gr"))
    assert not win.project.pdf_datasets
    assert "PDF データを読み込みました" not in win.log_view.toPlainText()


# ---------------------------------------------------------------- GD-5
def test_sequence_dialog_hands_over_a_copy(tiny_window: MainWindow, qtbot) -> None:  # type: ignore[no-untyped-def]
    from kaisetsu.gui.sequence_dialog import SequenceDialog

    got: list[Any] = []
    dlg = SequenceDialog(tiny_window.project, tiny_window, apply=lambda p: got.append(p) or True)
    qtbot.addWidget(dlg)
    dlg.result = object()  # type: ignore[assignment]
    dlg.apply_to_main()
    assert len(got) == 1 and got[0] is not dlg.project and got[0] is not tiny_window.project
