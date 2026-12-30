"""外部レビュー(2026-12-16)のうち、メインウィンドウとそこから開くダイアログの指摘の回帰テスト
(オフスクリーン)。更新の確認とダウンロードは test_review_1216_update.py。

ID は指摘の番号(GA / GB = GUI、RA = 精密化)。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QMessageBox

from kaisetsu.api import CWInstrument, Radiation, SampleGeometry
from kaisetsu.gui import main_window as mw
from kaisetsu.gui.background_dialog import BackgroundDialog
from kaisetsu.gui.dialogs import InstrumentDialog
from kaisetsu.gui.isotope_dialog import IsotopeDialog
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.mem_dialog import MEMDialog
from kaisetsu.gui.param_model import COL_VALUE
from kaisetsu.gui.phase_dialog import PhaseDialog
from kaisetsu.gui.range_dialog import RangeDialog
from kaisetsu.gui.tof_dialog import TOFInstrumentDialog
from kaisetsu.io.readers import read_powder_data
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.refine.undo import UndoState

from .conftest import write_tiny_pattern


def _accept(monkeypatch: pytest.MonkeyPatch, cls: type[QDialog]) -> None:
    """ダイアログを出さずに OK を押したことにする。"""
    monkeypatch.setattr(cls, "exec", lambda self: QDialog.DialogCode.Accepted)


def _refine(win: MainWindow) -> None:
    """背景とスケールを数サイクル精密化する(esd と直近の精密化の記録ができる)。"""
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    win.project.refine(max_cycles=3)
    win._refresh_params()
    assert win.project.last_fit is not None
    assert win.project.params["h0:Ni:scale"].esd is not None


def _remember_undo(win: MainWindow) -> UndoState:
    """精密化を始めたときと同じ記録を作る(_start_worker と同じ)。"""
    state = UndoState.capture(win.project)
    win._undo_values = state
    win.act_undo.setEnabled(True)
    return state


def _hist_labels(win: MainWindow) -> list[str]:
    hists = win.tree.topLevelItem(0).child(1)
    return [hists.child(i).text(0) for i in range(hists.childCount())]


def _value_index(win: MainWindow, name: str) -> Any:
    model = win.param_model
    for r in range(model.rowCount()):
        if model.parameter(r).name == name:
            return model.index(r, COL_VALUE)
    raise AssertionError(name)


def _tof_bank(n: int, difc: float, tth: float) -> str:
    """GSAS-II の .instprm の 1 バンク分(TOF)。"""
    return (
        f"#Bank {n}: GSAS-II instrument parameter file; do not add/delete items!\n"
        f"Type:PNT\nBank:{n}\nfltPath:25.0\n2-theta:{tth}\ndifC:{difc}\ndifA:0.0\ndifB:0.0\n"
        "Zero:0.0\nalpha:0.1\nbeta-0:0.03\nbeta-1:0.002\nbeta-q:0.0\nsig-0:0.0\nsig-1:150.0\n"
        "sig-2:0.0\nsig-q:0.0\nX:0.0\nY:0.0\nZ:0.0\n"
    )


# ---------------------------------------------------------------- GA-1
def test_reset_menu_asks_before_resetting(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """メニューの「すべて初期値に戻す」は確認してから戻す(triggered の bool を confirm に取らない)。"""
    win = tiny_window
    par = win.project.params["h0:Ni:scale"]
    initial = par.value
    par.value = 2.0 * initial
    par.apply()
    asked: list[str] = []
    answer = [QMessageBox.StandardButton.No]

    def question(*args: Any, **_kw: Any) -> QMessageBox.StandardButton:
        asked.append(str(args[2]))
        return answer[0]

    monkeypatch.setattr(mw.QMessageBox, "question", staticmethod(question))
    win.act_reset.trigger()
    assert len(asked) == 1 and "初期値" in asked[0]
    assert win.project.params["h0:Ni:scale"].value == 2.0 * initial  # 「いいえ」なら戻さない
    assert win._undo_values is None
    answer[0] = QMessageBox.StandardButton.Yes
    win.act_reset.trigger()
    assert len(asked) == 2 and win.project.params["h0:Ni:scale"].value == initial
    assert win.act_undo.isEnabled()


# ---------------------------------------------------------------- GA-3
def test_undo_is_dropped_after_background_change(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """精密化のあとで足したハンプを、Ctrl+Z が消さない(記録を捨てて戻せなくする)。"""
    win = tiny_window
    _remember_undo(win)
    _accept(monkeypatch, BackgroundDialog)
    orig = BackgroundDialog.settings

    def settings(self: BackgroundDialog) -> dict[str, Any]:
        st = orig(self)
        st.update(n_humps=1, estimate=False)
        return st

    monkeypatch.setattr(BackgroundDialog, "settings", settings)
    win.edit_background()
    h = win.project.histograms[0]
    assert len(h.humps) == 1
    assert win._undo_values is None and not win.act_undo.isEnabled()
    win.act_undo.trigger()
    win.undo_refine()
    assert len(h.humps) == 1 and "h0:hump0:height" in win.project.params


def test_undo_is_dropped_after_instrument_change(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    h = win.project.histograms[0]
    _accept(monkeypatch, InstrumentDialog)
    # 何も変えずに OK: 記録は残る
    _remember_undo(win)
    win.edit_instrument()
    assert win._undo_values is not None and win.act_undo.isEnabled()
    # 波長を変えた: 戻すと波長まで前の値になるので、記録を捨てる
    orig = InstrumentDialog.result_instrument

    def changed(self: InstrumentDialog) -> tuple[CWInstrument, SampleGeometry]:
        inst, smp = orig(self)
        inst.radiation = Radiation.xray(1.5418)
        return inst, smp

    monkeypatch.setattr(InstrumentDialog, "result_instrument", changed)
    win.edit_instrument()
    assert h.instrument.radiation.wavelength == 1.5418
    assert win._undo_values is None and not win.act_undo.isEnabled()
    win.undo_refine()
    assert h.instrument.radiation.wavelength == 1.5418


def test_undo_is_dropped_after_range_phase_and_added_data(
    tiny_window: MainWindow, tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    h = win.project.histograms[0]
    # データ範囲: Chebyshev 背景の係数が新しい範囲の定義域に書き直される
    _remember_undo(win)
    _accept(monkeypatch, RangeDialog)
    monkeypatch.setattr(RangeDialog, "values", lambda self: (42.0, 55.0, []))
    win.edit_range()
    assert (h.x_min, h.x_max) == (42.0, 55.0)
    assert win._undo_values is None and not win.act_undo.isEnabled()
    # 相の設定
    _remember_undo(win)
    _accept(monkeypatch, PhaseDialog)
    orig_init = PhaseDialog.__init__

    def init(self: PhaseDialog, *args: Any, **kw: Any) -> None:
        orig_init(self, *args, **kw)
        self.radius.setValue(2.5)

    monkeypatch.setattr(PhaseDialog, "__init__", init)
    win.edit_phase()
    assert win.project.phases["Ni"].brindley_radius_um == 2.5
    assert win._undo_values is None and not win.act_undo.isEnabled()
    # データと相の追加
    _remember_undo(win)
    inst = CWInstrument(Radiation.xray(1.5406), w=0.01, s_l=0.01, h_l=0.01, polarization=0.7)
    assert win.load_data_file(
        str(write_tiny_pattern(tmp_path / "second.xy", seed=1)),
        inst,
        SampleGeometry(),
        n_background=2,
    )
    assert win._undo_values is None and not win.act_undo.isEnabled()
    _remember_undo(win)
    assert win.add_phase_file(str(data_dir / "pdf" / "Ni.cif"), name="Ni2")
    assert win._undo_values is None and not win.act_undo.isEnabled()


def test_undo_stays_after_table_edit_and_plot_exclusion(tiny_window: MainWindow) -> None:
    """表の値の編集と図の除外は値を戻すだけで食い違わないので、記録は残す。"""
    win = tiny_window
    state = _remember_undo(win)
    assert win.param_model.setData(_value_index(win, "h0:bkg:0"), "12.5", Qt.ItemDataRole.EditRole)
    win._on_exclude_requested(45.0, 46.0)
    assert win._undo_values is state and win.act_undo.isEnabled()
    win.undo_refine()
    assert win.project.params["h0:bkg:0"].value == state.values["h0:bkg:0"]
    assert win.project.histograms[0].excluded == [(45.0, 46.0)]


# ---------------------------------------------------------------- GA-4 / RA-11
def test_plot_exclusion_discards_previous_fit_record(tiny_window: MainWindow) -> None:
    """図で除外領域を変えたら、前の精密化の esd と診断(収束・相関)を残さない。"""
    win = tiny_window
    _refine(win)
    win._on_exclude_requested(45.0, 46.0)  # Shift + ドラッグ
    assert win.project.last_fit is None
    assert all(p.esd is None for p in win.project.params)
    _refine(win)
    win._on_excluded_changed([(47.0, 48.0)])  # 帯の移動
    assert win.project.histograms[0].excluded == [(47.0, 48.0)]
    assert win.project.last_fit is None
    assert all(p.esd is None for p in win.project.params)
    # 同じ範囲のまま(帯を触っただけ)なら捨てない
    _refine(win)
    win._on_excluded_changed([(47.0, 48.0)])
    assert win.project.last_fit is not None


def test_range_dialog_change_discards_previous_fit_record(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """数値のダイアログで変えたときは、パラメータ集合を作り直すので元から残らない。"""
    win = tiny_window
    _refine(win)
    state = _remember_undo(win)
    _accept(monkeypatch, RangeDialog)
    monkeypatch.setattr(RangeDialog, "values", lambda self: (40.0, 56.0, [(45.0, 46.0)]))
    win.edit_range()
    assert win.project.histograms[0].excluded == [(45.0, 46.0)]
    assert win.project.last_fit is None
    assert all(p.esd is None for p in win.project.params)
    # 除外領域だけの変更なら、図の上で足したときと同じく Ctrl+Z の記録は残す
    assert win._undo_values is state and win.act_undo.isEnabled()


def test_isotope_change_discards_esd(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    h = win.project.histograms[0]
    h.instrument.radiation = Radiation.neutron(1.5406)
    win.project.build_parameters()
    _refine(win)
    state = _remember_undo(win)
    _accept(monkeypatch, IsotopeDialog)
    monkeypatch.setattr(IsotopeDialog, "selection", lambda self: {"Ni": "58Ni"})
    win.edit_isotopes()
    assert h.isotopes == {"Ni": "58Ni"}
    assert win.project.last_fit is None
    assert all(p.esd is None for p in win.project.params)
    # 同位体は Ctrl+Z の記録に入っていないので、値を戻しても選んだ同位体はそのまま
    assert win._undo_values is state and win.act_undo.isEnabled()
    win.undo_refine()
    assert h.isotopes == {"Ni": "58Ni"}


def test_residual_dialog_changes_drop_stale_records(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """残差の点検から除外やハンプを足したときも、図や背景の設定から足したときと同じ扱い。"""
    from kaisetsu.gui.residual_dialog import ResidualDialog

    win = tiny_window
    h = win.project.histograms[0]
    # 何もせずに閉じた: そのまま
    _refine(win)
    state = _remember_undo(win)
    monkeypatch.setattr(ResidualDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    win.open_residual_dialog()
    assert win.project.last_fit is not None and win._undo_values is state
    # 除外を足した: 前の esd と診断は捨てる(値を戻すだけの記録は残す)

    def add_exclusion(self: ResidualDialog) -> QDialog.DialogCode:
        h.set_excluded([*h.excluded, (45.0, 46.0)])
        self._refresh_main()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ResidualDialog, "exec", add_exclusion)
    win.open_residual_dialog()
    assert win.project.last_fit is None and all(p.esd is None for p in win.project.params)
    assert win._undo_values is state and win.act_undo.isEnabled()
    # ハンプを足した: Ctrl+Z が消さないように記録を捨てる

    def add_hump(self: ResidualDialog) -> QDialog.DialogCode:
        self.project.add_hump(0, 48.0, 4.0, 10.0)
        self._refresh_main()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ResidualDialog, "exec", add_hump)
    win.open_residual_dialog()
    assert len(h.humps) == 1
    assert win._undo_values is None and not win.act_undo.isEnabled()


# ---------------------------------------------------------------- GA-6 / GB-1
def test_tof_dialog_keeps_values_outside_the_spin_range(qtbot) -> None:  # type: ignore[no-untyped-def]
    """開いて OK するだけで、欄の範囲の外の値(負のバンク角、負の X)を端の値に書き換えない。"""
    inst = TOFInstrument(difc=20000.0, two_theta=-90.0, x=-0.25, alpha=0.0)
    smp = SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER)
    dlg = TOFInstrumentDialog(inst, None, smp)
    qtbot.addWidget(dlg)
    assert dlg.spins["two_theta"].value() == 90.0  # 計算は絶対値を使うので、表示も絶対値
    assert dlg.result_instrument() == inst
    dlg.spins["two_theta"].setValue(120.0)
    out = dlg.result_instrument()
    assert out.two_theta == 120.0 and out.x == -0.25 and out.alpha == 0.0
    # 装置ファイルを読み直したあとも同じ
    dlg.set_instrument(inst)
    assert dlg.result_instrument() == inst


# ---------------------------------------------------------------- GB-3
def test_instrument_dialog_gets_the_bank_of_the_histogram(
    tiny_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2 番目以降のバンクのヒストグラムでは、複数バンクの .instprm から同じ番号のバンクを読む。"""
    text = (
        "two banks\n"
        "BANK 3 4 1 CONST 2400 5 0 0\n"
        " 1   100 1   200 1   300 1   400\n"
        "BANK 4 4 1 CONST 3000 5 0 0\n"
        " 1   150 1   250 1   350 1   450\n"
    )
    path = tmp_path / "two.gsa"
    path.write_text(text, encoding="latin-1")
    data = read_powder_data(str(path), bank=2)
    assert data.metadata["bank"] == 2 and data.metadata["bank_number"] == 4
    instprm = tmp_path / "two.instprm"
    banks = [(1, 9000.0), (2, 8000.0), (3, 7000.0), (4, 5000.0)]
    instprm.write_text("".join(_tof_bank(n, c, 90.0) for n, c in banks), encoding="utf-8")
    win = tiny_window
    win.project.add_histogram(data, TOFInstrument(difc=20000.0), n_background=2, check_units=False)
    win.current_hist = 1
    monkeypatch.setattr(
        "kaisetsu.gui.tof_dialog.QFileDialog.getOpenFileName", lambda *a, **k: (str(instprm), "")
    )
    seen: list[tuple[int | None, float]] = []

    def read_file_then_cancel(self: TOFInstrumentDialog) -> QDialog.DialogCode:
        self.load_instprm()  # 「装置ファイルを読む」
        seen.append((self.bank, self.result_instrument().difc))
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(TOFInstrumentDialog, "exec", read_file_then_cancel)
    win.edit_instrument()
    assert seen == [(4, 5000.0)]  # 以前は、上から 2 番目のバンク(8000)を読んだ


def test_banks_with_the_same_number_are_told_apart_by_their_order(
    tiny_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BANK 行の番号がどれも同じファイルでは、装置ファイルのバンクも上から何番目かで照らす。"""
    head = "BANK 1 60 60 SLOG 8000 8590 0.0002 0 FXYE\n"
    rows = "".join(f"{8000 + 10 * k} {100 + k} 1.0\n" for k in range(60))
    path = tmp_path / "same.gsa"
    path.write_text("t\n" + (head + rows) * 2, encoding="latin-1")
    instprm = tmp_path / "two.instprm"
    instprm.write_text(_tof_bank(1, 7000.0, 90.0) + _tof_bank(2, 22000.0, 90.0), encoding="utf-8")
    monkeypatch.setattr(
        "kaisetsu.gui.tof_dialog.QFileDialog.getOpenFileName", lambda *a, **k: (str(instprm), "")
    )
    titles: list[str] = []

    def read_file(self: TOFInstrumentDialog) -> QDialog.DialogCode:
        self.load_instprm()
        titles.append(self.windowTitle())
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(TOFInstrumentDialog, "exec", read_file)
    win = tiny_window
    assert win.load_data_file(str(path), all_banks=True)
    assert titles == ["TOF 装置パラメータ(バンク 1)", "TOF 装置パラメータ(バンク 2)"]
    difc = [h.instrument.difc for h in win.project.histograms if h.is_tof]  # type: ignore[union-attr]
    assert difc == [7000.0, 22000.0]


def test_bank_choice_shows_the_numbers_in_the_file(
    tiny_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """バンクの選択と読み込みの記録には、ファイルの BANK 行に書いてある番号を出す。"""
    head = "BANK {n} 60 60 CONST 2000 10 0 0 FXYE\n"
    path = tmp_path / "cw.fxye"
    centi = "".join(f"{2000 + 10 * k} {100 + k} 1.0\n" for k in range(60))
    path.write_text("t\n" + head.format(n=2) + centi + head.format(n=5) + centi, encoding="latin-1")
    offered: list[list[str]] = []

    def choose_second(*args: object, **_kw: object) -> tuple[str, bool]:
        items = list(args[3])  # type: ignore[call-overload]
        offered.append(items)
        return items[1], True

    monkeypatch.setattr("PySide6.QtWidgets.QInputDialog.getItem", choose_second)
    inst = CWInstrument(Radiation.xray(1.5406), w=0.01)
    assert tiny_window.load_data_file(str(path), inst, SampleGeometry())
    assert offered[0][:2] == ["バンク 2", "バンク 5"]
    assert tiny_window.project.histograms[-1].data.metadata["bank_number"] == 5
    assert "バンク 5" in tiny_window.log_view.toPlainText()


# ---------------------------------------------------------------- GA-7
def test_phase_dialog_opens_for_a_phase_missing_from_the_current_histogram(
    tiny_window: MainWindow, tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    assert win.add_phase_file(str(data_dir / "pdf" / "Ni.cif"), name="B")
    inst = CWInstrument(Radiation.xray(1.5406), w=0.01, s_l=0.01, h_l=0.01, polarization=0.7)
    data = read_powder_data(str(write_tiny_pattern(tmp_path / "second.xy", seed=1)))
    win.project.add_histogram(data, inst, SampleGeometry(), n_background=2, phases=["Ni"])
    win._refresh_all()
    win.current_hist = 1  # 相 B を含まないヒストグラムを表示中
    win.current_phase = "B"
    opened: list[PhaseDialog] = []

    def accepted(self: PhaseDialog) -> QDialog.DialogCode:
        opened.append(self)
        self.radius.setValue(1.5)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(PhaseDialog, "exec", accepted)
    win.edit_phase()
    assert len(opened) == 1 and opened[0].hist == 0  # 相を含むヒストグラムの設定を出す
    assert win.project.phases["B"].brindley_radius_um == 1.5
    # どのヒストグラムにも無い相でも開ける(ヒストグラムごとの欄は使えない)
    del win.project.histograms[0].contributions["B"]
    win.project.build_parameters()
    dlg = PhaseDialog(win.project, "B", 0)
    dlg.radius.setValue(2.0)
    dlg.apply()
    assert win.project.phases["B"].brindley_radius_um == 2.0


# ---------------------------------------------------------------- GA-9
def test_initial_scale_failure_keeps_existing_scales(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    h = win.project.histograms[0]
    pc = h.contributions["Ni"]
    pc.scale = 123.0

    def boom(*_a: Any, **_k: Any) -> None:
        raise ValueError("計算できません")

    monkeypatch.setattr(win.project, "calculate", boom)
    assert win._initial_scale(h) == 1.0
    assert pc.scale == 123.0  # 以前は 1 のまま残った


# ---------------------------------------------------------------- GA-10
def test_tree_follows_the_model_after_refine_recalc_and_undo(
    qtbot, tmp_path: Path, data_dir: Path
) -> None:  # type: ignore[no-untyped-def]
    win = MainWindow()
    qtbot.addWidget(win)
    inst = CWInstrument(Radiation.characteristic("Cu"), w=0.01)
    assert win.load_data_file(
        str(write_tiny_pattern(tmp_path / "t.xy")), inst, SampleGeometry(), n_background=2
    )
    assert win.add_phase_file(str(data_dir / "pdf" / "Ni.cif"), name="Ni")
    h = win.project.histograms[0]
    with_ka2 = h.instrument.radiation
    assert "+ Kα2" in _hist_labels(win)[0]
    # ヒストグラムを選んでおく(木を作り直しても選択は残す)
    item = win.tree.topLevelItem(0).child(1).child(0)
    win.tree.setCurrentItem(item)
    # 標準手順が Kα2 を外したのと同じ(Kα2 の比はパラメータではない)
    state = _remember_undo(win)
    h.instrument.radiation = Radiation.xray(with_ka2.wavelength, with_ka2.wavelength2, 0.0)
    win._on_refine_finished(True, "完了")
    assert "+ Kα2" not in _hist_labels(win)[0]
    current = win.tree.currentItem()
    assert current is not None
    assert current.data(0, Qt.ItemDataRole.UserRole) == ("hist", 0)
    # Ctrl+Z で Kα2 が戻る
    win._undo_values = state
    win.undo_refine()
    assert h.instrument.radiation.ratio2 > 0 and "+ Kα2" in _hist_labels(win)[0]
    # F5
    h.instrument.radiation = Radiation.xray(with_ka2.wavelength, with_ka2.wavelength2, 0.0)
    win.recalculate()
    assert "+ Kα2" not in _hist_labels(win)[0]


# ---------------------------------------------------------------- GA-11 / GB-8
def test_mpf_does_not_mark_the_project_modified(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MPF は複製の上で回り、本体は変わらない。閉じただけで未保存の印を付けない。"""
    win = tiny_window
    win._set_dirty(False)

    def ran_mpf(self: MEMDialog) -> QDialog.DialogCode:
        self.mpf.setValue(2)
        self.result = object()  # 結果が出た
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(MEMDialog, "exec", ran_mpf)
    win.run_mem()
    assert not win.is_dirty() and not win.isWindowModified()


# ---------------------------------------------------------------- GA-12
def test_phase_dialog_unchanged_ok_is_not_a_change(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    _refine(win)
    state = _remember_undo(win)
    win._set_dirty(False)
    _accept(monkeypatch, PhaseDialog)
    win.edit_phase()
    assert not win.is_dirty() and not win.isWindowModified()
    assert win.project.last_fit is not None and win._undo_values is state
    # ログに行の出ない変更(ローレンツ成分の割合)も変更として扱う
    orig_init = PhaseDialog.__init__

    def init(self: PhaseDialog, *args: Any, **kw: Any) -> None:
        orig_init(self, *args, **kw)
        self.size_lf.setValue(0.5)

    monkeypatch.setattr(PhaseDialog, "__init__", init)
    win.edit_phase()
    assert win.project.histograms[0].contributions["Ni"].size_lorentz_fraction == 0.5
    assert win.is_dirty() and win.project.last_fit is None


# ---------------------------------------------------------------- GB-4
def test_range_dialog_keeps_unrounded_exclusions(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """開いて OK するだけで、除外領域の端を表示の桁(小数 3 桁)に丸めない。"""
    win = tiny_window
    h = win.project.histograms[0]
    h.set_excluded([(45.123456, 46.987654), (50.0000004, 51.5)])
    exact = list(h.excluded)
    dlg = RangeDialog(h, win)
    assert dlg.table.item(0, 0).text() == "45.123"
    assert dlg.values()[2] == exact
    # 書き換えた欄だけ打った値になる
    dlg.table.item(0, 1).setText("47")
    assert dlg.values()[2] == [(45.123456, 47.0), (50.0000004, 51.5)]
    _refine(win)
    win._set_dirty(False)
    _accept(monkeypatch, RangeDialog)
    win.edit_range()
    assert h.excluded == exact and not win.isWindowModified()
    assert win.project.last_fit is not None  # 変更なしなので esd と診断も残る
    assert win.project.params["h0:Ni:scale"].esd is not None


# ---------------------------------------------------------------- GB-5
@pytest.mark.parametrize("mode", ["le_bail", "pawley"])
def test_extraction_mode_with_no_reflections_in_range(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """反射が 1 本も無い範囲で Le Bail / Pawley にしても、落ちずに計算を続けられる。"""
    win = tiny_window
    win.project.set_range(0, 40.0, 41.5)  # Ni の 111(44.5°)より手前だけ
    win._refresh_all()
    _accept(monkeypatch, PhaseDialog)
    orig_init = PhaseDialog.__init__

    def init(self: PhaseDialog, *args: Any, **kw: Any) -> None:
        orig_init(self, *args, **kw)
        self.mode.setCurrentIndex(self.mode.findData(mode))

    monkeypatch.setattr(PhaseDialog, "__init__", init)
    win.edit_phase()
    ph = win.project.phases["Ni"]
    assert (ph.le_bail, ph.pawley) == (mode == "le_bail", mode == "pawley")
    assert ph.f2_tables == {0: {}}
    assert "反射がありません" in win.log_view.toPlainText()
    win.recalculate()  # 以前は切り替えで例外になり、以後の計算も同じ例外で落ち続けた
    assert "失敗" not in win.log_view.toPlainText()
    # 範囲を広げれば反射が入る
    win.project.set_range(0, 40.0, 56.0)
    res = win.project.calculate(0)
    assert len(res.peaks[0].hkl) > 0


def test_failed_extraction_start_keeps_the_phase_mode(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """抽出強度の表を作れなかったら、相の旗だけ Le Bail / Pawley にしない。"""
    proj = tiny_window.project
    ph = proj.phases["Ni"]

    def boom(*_a: Any, **_k: Any) -> None:
        raise ValueError("表を作れません")

    monkeypatch.setattr(proj, "_init_f2_table", boom)
    with pytest.raises(ValueError, match="表を作れません"):
        proj.start_le_bail("Ni")
    assert not ph.le_bail and not ph.pawley
    with pytest.raises(ValueError, match="表を作れません"):
        proj.start_pawley("Ni")
    assert not ph.le_bail and not ph.pawley


# ---------------------------------------------------------------- GB-15
def test_points_background_needs_two_points_and_log_shows_the_real_count(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch, qtbot
) -> None:  # type: ignore[no-untyped-def]
    dlg = BackgroundDialog(1, "chebyshev")
    qtbot.addWidget(dlg)
    assert dlg.n_terms.value() == 1
    dlg.kind.setCurrentIndex(dlg.kind.findData("points"))
    assert dlg.n_terms.minimum() == 2 and dlg.n_terms.value() == 2
    dlg.kind.setCurrentIndex(dlg.kind.findData("chebyshev"))
    assert dlg.n_terms.minimum() == 1
    # ログは実際にできた項数
    win = tiny_window
    _accept(monkeypatch, BackgroundDialog)
    monkeypatch.setattr(
        BackgroundDialog,
        "settings",
        lambda self: {
            "kind": "points",
            "n_terms": 1,
            "estimate": True,
            "n_humps": 0,
            "hump_center": 48.0,
            "hump_fwhm": 2.0,
        },
    )
    win.edit_background()
    assert win.project.histograms[0].background.order == 2
    text = win.log_view.toPlainText()
    assert "固定点補間 2 項" in text and "固定点補間 1 項" not in text
