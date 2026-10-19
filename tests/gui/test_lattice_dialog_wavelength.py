"""「Le Bail で自動解析」の波長の上書き(放射光でプリセットの 0.5 Å を変えられなかった。2026-10-19)。"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from kaisetsu.gui.lattice_dialog import LatticeDialog
from kaisetsu.refine.project import Project

SYNCHROTRON = "放射光 X 線 (キャピラリ, Debye-Scherrer)"
CU = "実験室 X 線 Cu Kα (Bragg-Brentano, モノクロメータ)"


def test_wavelength_override_in_options(qtbot) -> None:  # type: ignore[no-untyped-def]
    dlg = LatticeDialog(Project("t"))
    qtbot.addWidget(dlg)
    # データが無ければ既定は放射光プリセット。チェックするまで欄は選んだ装置の波長を映すだけ
    assert dlg.rb_preset.isChecked() and dlg.preset.currentText() == SYNCHROTRON
    assert dlg.use_wavelength.isEnabled() and not dlg.use_wavelength.isChecked()
    assert not dlg.wavelength.isEnabled() and dlg.wavelength.value() == pytest.approx(0.5)
    assert "0.5 Å" in dlg.wavelength_note.text() and "wavelength" not in dlg.options()
    # プリセットを変えると表示が追従する(Cu は Kα2 あり)
    dlg.preset.setCurrentIndex(dlg.preset.findText(CU))
    assert dlg.wavelength.value() == pytest.approx(1.5406, abs=1e-4)
    assert "Kα2 あり" in dlg.wavelength_note.text()
    dlg.preset.setCurrentIndex(dlg.preset.findText(SYNCHROTRON))
    assert dlg.wavelength.value() == pytest.approx(0.5)
    # データのヘッダの波長は勝手に使わず、違うことを知らせるだけ
    dlg.apply_file_wavelength("bl02b2_001.xy", {"wavelength": 0.41378})
    log = dlg.log.toPlainText()
    assert "0.41378" in log and "違います" in log and "wavelength" not in dlg.options()
    assert dlg.wavelength.value() == pytest.approx(0.5)
    # 波長が無いヘッダや変な値は無視
    dlg.apply_file_wavelength("x.xy", {})
    dlg.apply_file_wavelength("x.xy", {"wavelength": -1.0})
    # チェックするとヘッダの波長が初期値になり、options に乗る
    dlg.use_wavelength.setChecked(True)
    assert dlg.wavelength.isEnabled() and dlg.wavelength.value() == pytest.approx(0.41378)
    assert dlg.options()["wavelength"] == pytest.approx(0.41378)
    dlg.wavelength.setValue(0.42)
    assert dlg.options()["wavelength"] == pytest.approx(0.42)
    # チェック中はプリセットを変えても入れた値を保つ
    dlg.preset.setCurrentIndex(dlg.preset.findText(CU))
    assert dlg.options()["wavelength"] == pytest.approx(0.42)
    # 外すと選んだ装置の波長の表示に戻る
    dlg.use_wavelength.setChecked(False)
    assert "wavelength" not in dlg.options() and not dlg.wavelength.isEnabled()
    assert dlg.wavelength.value() == pytest.approx(1.5406, abs=1e-4)
    # テンプレートを選んでファイルが未指定なら、欄は触らず注記だけ消す
    dlg.rb_template.setChecked(True)
    assert dlg.wavelength_note.text() == "" and "wavelength" not in dlg.options()
