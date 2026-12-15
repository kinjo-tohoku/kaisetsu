"""コードレビュー(2026-12-12)の低優先度の GUI の指摘の回帰テスト(オフスクリーン)。

GD-7 / GM-8、GD-8、GD-10 / GM-7、GD-12、GM-5、GM-9、GD-小。記録: docs/validation/review_2026-12-12.md。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QDialog

from kaisetsu.gui.main_window import MainWindow


def test_range_dialog_unchanged_ok_keeps_exact_ends(tiny_window: MainWindow) -> None:
    """GD-7 / GM-8: 何も変えずに OK しても、表示の桁に丸めた値で範囲を作り直さない。"""
    from kaisetsu.gui.range_dialog import RangeDialog

    win = tiny_window
    h = win.project.histograms[0]
    win.project.set_range(0, 41.12345, 55.98765)
    dlg = RangeDialog(h, win)
    x_min, x_max, ranges = dlg.values()
    assert (x_min, x_max) == (41.12345, 55.98765) and ranges == []
    win._set_dirty(False)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(RangeDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
        win.edit_range()
    assert (h.x_min, h.x_max) == (41.12345, 55.98765) and not win.isWindowModified()


def test_hump_count_change_keeps_refined_humps(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GD-8: 背景の設定でハンプの数を変えても、精密化済みのハンプは残す。"""
    from kaisetsu.gui.background_dialog import BackgroundDialog

    win = tiny_window
    win.project.add_hump(0, 40.0, 8.0, 50.0)
    win.project.params["h0:hump0:height"].value = 77.0
    win.project.params.apply_all()

    def accept_with(n: int) -> None:
        monkeypatch.setattr(BackgroundDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
        orig = BackgroundDialog.settings

        def settings(self: BackgroundDialog) -> dict[str, Any]:
            st = orig(self)
            st["n_humps"] = n
            st["estimate"] = False
            return st

        monkeypatch.setattr(BackgroundDialog, "settings", settings)
        win.edit_background()

    accept_with(2)
    h = win.project.histograms[0]
    assert len(h.humps) == 2 and h.humps[0].height == 77.0
    accept_with(1)
    assert len(h.humps) == 1 and h.humps[0].height == 77.0


def test_update_quit_asks_about_unsaved_changes_once(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch, qtbot
) -> None:  # type: ignore[no-untyped-def]
    """GD-10 / GM-7: 更新のための終了で「保存しない」を選んだら、閉じるときに聞き直さない。

    インストーラを起動できずにアプリが動き続けるときは、未保存の印が残っていて、あとで閉じるときに
    もう一度聞く(以前は印を消していたので、確認なしで変更を失った)。
    """
    from PySide6.QtWidgets import QMessageBox

    win = tiny_window
    win.mark_dirty()
    asked: list[int] = []

    def ask(self: MainWindow, box: QMessageBox) -> QMessageBox.StandardButton:
        asked.append(1)
        return QMessageBox.StandardButton.Discard

    monkeypatch.setattr(MainWindow, "_ask", ask)
    assert win._confirm_quit_for_update()
    assert win._confirm_discard() and asked == [1]  # 続けて閉じるときは聞き直さない
    assert win.is_dirty()
    qtbot.wait(20)  # インストーラの起動に失敗して、警告のあともアプリが動いている
    assert win.is_dirty()
    assert win._confirm_discard() and asked == [1, 1]


def test_residual_dialog_looks_up_features_by_histogram(tiny_window: MainWindow) -> None:
    """GD-12: 調べられなかったヒストグラムがあっても、番号で正しい点検結果を引く。"""
    from kaisetsu.gui.residual_dialog import ResidualDialog

    dlg = ResidualDialog(tiny_window.project, tiny_window)
    feats = dlg.features
    assert feats
    dlg.features = [f for f in feats if f.hist == 0]
    assert dlg._features_of(0).hist == 0


def test_plot_keeps_zoom_when_redrawn(tiny_window: MainWindow) -> None:
    """GM-9: 除外領域の追加などで同じデータを描き直しても、拡大を保つ。GM-5: 履歴の大きさ。"""
    win = tiny_window
    vb = win.plot.plot.getViewBox()
    vb.setXRange(40.0, 45.0, padding=0.0)
    win._on_exclude_requested(60.0, 61.0)
    lo, hi = vb.viewRange()[0]
    assert lo == pytest.approx(40.0, abs=0.01) and hi == pytest.approx(45.0, abs=0.01)
    assert win.history_plot.sizeHint().height() <= 200


def test_failed_update_check_does_not_advance_last_check(tmp_path: Path) -> None:
    """GD-小: 失敗した更新の確認では最終確認日時を進めない。"""
    from kaisetsu.gui.update_dialog import SETTING_LAST_CHECK, UpdateChecker

    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    checker = UpdateChecker(None, settings)
    checker._done(None, "ネットワークに接続できません")
    assert settings.value(SETTING_LAST_CHECK, "") == ""


def test_lebail_dialog_file_wavelength_state(tiny_window: MainWindow) -> None:
    """GD-小: クリアでヘッダの波長を忘れる。チェックを付け直しても打った値を上書きしない。"""
    from kaisetsu.gui.lattice_dialog import LatticeDialog

    dlg = LatticeDialog(tiny_window.project, tiny_window, tiny_window)
    dlg.apply_file_wavelength("a.xy", {"wavelength": 0.6})
    dlg.use_wavelength.setChecked(True)
    assert dlg.wavelength.value() == pytest.approx(0.6)
    dlg.wavelength.setValue(0.61)
    dlg.use_wavelength.setChecked(False)
    dlg.use_wavelength.setChecked(True)
    assert dlg.wavelength.value() == pytest.approx(0.61)
    dlg.clear_files()
    assert dlg._file_wavelength is None


def test_scale_flag_survives_le_bail_round_trip(tiny_window: MainWindow) -> None:
    """GD-小: 構造 → Le Bail → 構造でスケールの精密化のチェックが消えない。"""
    p = tiny_window.project
    p.vary("h0:Ni:scale")
    p.start_le_bail("Ni")
    assert not p.params["h0:Ni:scale"].vary
    p.stop_extraction("Ni")
    assert p.params["h0:Ni:scale"].vary and not p.params["h0:Ni:scale"].locked
