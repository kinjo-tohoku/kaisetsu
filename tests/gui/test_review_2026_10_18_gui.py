"""コードレビュー(2026-10-18)の GUI の指摘の回帰テスト(オフスクリーン)。

記録: docs/validation/review_2026-10-18.md
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QDialog, QMessageBox

from kaisetsu.api import CWInstrument, Project, Radiation, SampleGeometry
from kaisetsu.gui.background_dialog import BackgroundDialog
from kaisetsu.gui.dialogs import InstrumentDialog
from kaisetsu.gui.pdf_dialogs import PDFDataDialog, TransformDialog
from kaisetsu.gui.sequence_dialog import SequenceDialog
from kaisetsu.gui.tof_dialog import TOFInstrumentDialog
from kaisetsu.gui.update_dialog import UpdateDialog
from kaisetsu.gui.worker import RefineWorker
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.pdf.data import PDFData
from kaisetsu.refine.recipe import Recipe
from kaisetsu.update import ReleaseInfo

_INST = dict(w=0.004, s_l=0.01, h_l=0.01, polarization=0.7)


def _param_names(win) -> list[str]:  # type: ignore[no-untyped-def]
    return [win.param_model.parameter(r).name for r in range(win.param_model.rowCount())]


# ---------------------------------------------------------------- H4
def test_param_table_shows_new_parameter_set_after_refine_finished(tiny_window) -> None:  # type: ignore[no-untyped-def]
    win = tiny_window
    # 標準手順のハンプ試行と同じく build_parameters() で ParameterSet が差し替わる
    win.project.add_hump(0, 48.0, 4.0, 10.0)
    assert "h0:hump0:center" not in _param_names(win)  # 表はまだ古い集合
    win._on_refine_finished(True, "完了")
    assert "h0:hump0:center" in _param_names(win)


# ---------------------------------------------------------------- H4、H7
def test_residual_dialog_refresh_updates_table_and_marks_dirty(tiny_window) -> None:  # type: ignore[no-untyped-def]
    from kaisetsu.gui.residual_dialog import ResidualDialog

    win = tiny_window
    win._set_dirty(False)
    dlg = ResidualDialog(win.project, win, main=win)
    win.project.add_hump(0, 48.0, 4.0, 10.0)
    dlg._refresh_main()  # apply_humps / apply_excludes が最後に呼ぶ
    assert win.isWindowModified()
    assert "h0:hump0:center" in _param_names(win)


# ---------------------------------------------------------------- H5
def test_tof_dialog_keeps_unrounded_values_on_ok(qtbot) -> None:  # type: ignore[no-untyped-def]
    inst = TOFInstrument(difc=20000.0, sig0=0.00042, sig1=51.23456789, flight_path_m=12.5)
    smp = SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER, mu_r=0.123456)
    dlg = TOFInstrumentDialog(inst, None, smp)
    qtbot.addWidget(dlg)
    assert dlg.spins["sig0"].value() == 0.0  # 表示は 3 桁に丸まる
    assert dlg.result_instrument() == inst  # 開いて OK: 値は丸めない
    assert dlg.result_sample() == smp
    dlg.spins["sig0"].setValue(0.5)
    out = dlg.result_instrument()
    assert out.sig0 == 0.5 and out.sig1 == 51.23456789 and out.flight_path_m == 12.5


# ---------------------------------------------------------------- H6
def test_instrument_dialog_keeps_zero_kalpha2_and_kbeta_ratio(qtbot) -> None:  # type: ignore[no-untyped-def]
    inst = CWInstrument(Radiation.xray(1.5406, 1.5444, 0.0), **_INST)
    dlg = InstrumentDialog(inst, SampleGeometry(), None)
    qtbot.addWidget(dlg)
    assert dlg.ratio2.value() == 0.0  # 以前は `or 0.5` で 0.5 に戻った
    out, _smp = dlg.result_instrument()
    assert out.radiation.ratio2 == 0.0 and out == inst
    inst3 = CWInstrument(Radiation.xray(1.5406, 1.5444, 0.5, 1.392225, 0.0), **_INST)
    dlg3 = InstrumentDialog(inst3, SampleGeometry(), None)
    qtbot.addWidget(dlg3)
    assert dlg3.ratio3.value() == 0.0
    assert dlg3.result_instrument()[0] == inst3


# ---------------------------------------------------------------- M7
def test_transform_dialog_discards_preview_when_settings_change(qtbot) -> None:  # type: ignore[no-untyped-def]
    dlg = TransformDialog(None, "Ni")
    qtbot.addWidget(dlg)
    dlg.result = cast(Any, object())
    dlg.qmax.setValue(dlg.qmax.value() - 1.0)
    assert dlg.result is None
    dlg.result = cast(Any, object())
    dlg.sample_edit.setText("other.xy")
    assert dlg.result is None
    dlg.result = cast(Any, object())
    dlg.lorch.setChecked(not dlg.lorch.isChecked())
    assert dlg.result is None


# ---------------------------------------------------------------- M8
def test_sequence_dialog_reports_when_apply_is_refused(qtbot, tiny_window) -> None:  # type: ignore[no-untyped-def]
    win = tiny_window
    win._confirm_discard = lambda: False  # 未保存の確認でキャンセル
    assert win._adopt_sequence_result(Project("x")) is False
    dlg = SequenceDialog(win.project, win, apply=lambda p: False)
    qtbot.addWidget(dlg)
    dlg.result = cast(Any, object())
    dlg.apply_to_main()
    assert "反映しませんでした" in dlg.log.toPlainText()
    dlg2 = SequenceDialog(win.project, win, apply=lambda p: True)
    qtbot.addWidget(dlg2)
    dlg2.result = cast(Any, object())
    dlg2.apply_to_main()
    assert "反映しました" in dlg2.log.toPlainText()


# ---------------------------------------------------------------- M3(GUI 側)
def test_refine_worker_runs_recipe_in_one_pass(tiny_window) -> None:  # type: ignore[no-untyped-def]
    win = tiny_window
    rcp = Recipe("t")
    rcp.add("背景", ["h0:bkg:*"], max_cycles=2)
    rcp.add("スケール", ["h0:Ni:scale"], max_cycles=2)
    worker = RefineWorker(win.project, rcp)
    msgs: list[str] = []
    steps: list[str] = []
    done: list[tuple[bool, str]] = []
    worker.progress.connect(msgs.append)
    worker.step_started.connect(steps.append)
    worker.finished.connect(lambda ok, m: done.append((ok, m)))
    worker.run()
    assert steps == ["背景", "スケール"]
    assert done and done[0][0], done
    assert any("[背景] 開始" in m for m in msgs) and any("[スケール] 完了" in m for m in msgs)


# ---------------------------------------------------------------- その他: TOF のハンプ UI
def test_background_dialog_hump_ranges_follow_x_axis(qtbot) -> None:  # type: ignore[no-untyped-def]
    dlg = BackgroundDialog(6, "chebyshev", 0, (1000.0, 20000.0), x_unit="μs")
    qtbot.addWidget(dlg)
    assert dlg.hump_center.maximum() == 20000.0 and dlg.hump_center.value() == 10500.0
    assert dlg.hump_fwhm.minimum() <= dlg.hump_fwhm.value() <= dlg.hump_fwhm.maximum()
    d2 = BackgroundDialog(6, "chebyshev", 0, (10.0, 90.0))
    qtbot.addWidget(d2)
    assert d2.hump_fwhm.value() == 10.0 and d2.hump_center.value() == 50.0


# ---------------------------------------------------------------- その他: 更新ダイアログを閉じた後
def test_update_dialog_does_not_launch_after_close(qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    info = ReleaseInfo(
        version="99.0.0",
        tag="v99.0.0",
        url="https://example.invalid/releases/tag/v99.0.0",
        installer_url="https://example.invalid/kaisetsu-windows-setup.exe",
    )
    settings = QSettings(str(tmp_path / "t.ini"), QSettings.Format.IniFormat)
    launched: list[Path] = []
    dlg = UpdateDialog(
        info, "installer", settings, confirm_quit=lambda: True, launch=launched.append
    )
    qtbot.addWidget(dlg)
    dlg.close()
    dlg._on_downloaded(True, "", str(tmp_path / "setup.exe"))  # 閉じた後に届いた完了
    assert launched == []


# ---------------------------------------------------------------- その他: PDF の範囲
def test_pdf_data_dialog_rejects_reversed_range(qtbot, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    r = np.arange(0.01, 20.0, 0.01)
    dlg = PDFDataDialog(PDFData(r, np.zeros_like(r), None, name="g"))
    qtbot.addWidget(dlg)
    warned: list[str] = []
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *a, **k: warned.append(str(a[2])) or QMessageBox.StandardButton.Ok,
    )
    dlg.r_min.setValue(15.0)
    dlg.r_max.setValue(5.0)
    dlg._accept()
    assert warned and dlg.result() != QDialog.DialogCode.Accepted
    dlg.r_max.setValue(18.0)
    dlg._accept()
    assert dlg.result() == QDialog.DialogCode.Accepted


# ---------------------------------------------------------------- その他: Le Bail 一括処理の中止
def test_lattice_worker_cancel_stops_before_first_file(data_dir: Path) -> None:
    from kaisetsu.gui.lattice_dialog import _LatticeWorker

    w = _LatticeWorker(
        ["missing.xy"],
        [str(data_dir / "pdf" / "Ni.cif")],
        CWInstrument(Radiation.xray(1.5406), **_INST),
        SampleGeometry(),
        {},
    )
    out: list[tuple[bool, str, Any]] = []
    w.finished.connect(lambda ok, msg, batch: out.append((ok, msg, batch)))
    w.cancel()
    w.run()
    assert out[0][0] is True and out[0][2].results == []
