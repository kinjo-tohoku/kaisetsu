"""書き出し(CSV・CIF): 書けないときと、書き出すものが無いときに、理由が出る。"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from kaisetsu.gui import main_window as mw
from kaisetsu.gui.main_window import MainWindow


def _capture(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    infos: list[str] = []
    monkeypatch.setattr(
        mw.QMessageBox, "critical", staticmethod(lambda *a, **k: errors.append(a[2]))
    )
    monkeypatch.setattr(
        mw.QMessageBox, "information", staticmethod(lambda *a, **k: infos.append(a[2]))
    )
    return errors, infos


def test_export_to_an_unwritable_path_shows_the_reason(
    qtbot,  # type: ignore[no-untyped-def]
    tiny_window: MainWindow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """前に書き出した CSV を Excel で開いたまま同じ名前で書き出す、などで書けないとき。

    以前は例外がそのまま上がり、「処理の途中でエラーが起きました … PermissionError」とだけ出た。書けない場所の代わりに
    フォルダの名前を渡して確かめる(どちらも OSError)。
    """
    win = tiny_window
    errors, _ = _capture(monkeypatch)
    locked = tmp_path / "open_in_excel.csv"
    locked.mkdir()
    monkeypatch.setattr(
        mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(locked), ""))
    )
    for export in (win.export_pattern_csv, win.export_reflections_csv, win.export_cif):
        before = len(errors)
        export()  # 例外にならない
        assert len(errors) == before + 1
        assert "書き出せませんでした" in errors[-1] and "Excel" in errors[-1]
    assert "書き出しました" not in win.log_view.toPlainText()

    # 書ける場所なら今までどおり
    good = tmp_path / "pattern.csv"
    monkeypatch.setattr(
        mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(good), ""))
    )
    win.export_pattern_csv()
    assert good.exists() and len(errors) == 3
    assert "計算パターンを書き出しました" in win.log_view.toPlainText()


def test_export_with_nothing_to_export_says_what_is_missing(
    qtbot,  # type: ignore[no-untyped-def]
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """空のプロジェクトで書き出しを選んだとき。以前は何も起きなかった。"""
    win = MainWindow()
    qtbot.addWidget(win)
    _, infos = _capture(monkeypatch)
    monkeypatch.setattr(
        mw.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **k: pytest.fail("書き出すものが無いのにファイル名を聞いた")),
    )
    win.export_pattern_csv()
    win.export_reflections_csv()
    win.export_cif()
    assert len(infos) == 3
    assert "回折データ" in infos[0] and "回折データ" in infos[1] and "CIF" in infos[2]
