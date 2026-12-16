"""レビュー(2026-12-16)のウィザードの回帰テスト。

GB-6(CIF が読めないと、先に読み込んだデータだけがプロジェクトに残る)。
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox

from kaisetsu.gui import wizard as wizard_mod
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.wizard import StartWizard

CU = "実験室 X 線 Cu Kα (Bragg-Brentano, モノクロメータ)"


# ---------------------------------------------------------------- GB-6
def _wizard(qtbot, win: MainWindow, data: Path, cif: Path) -> StartWizard:  # type: ignore[no-untyped-def]
    wiz = StartWizard(win)
    qtbot.addWidget(wiz)
    wiz.page_data.edit.setText(str(data))
    wiz.page_phase.edit.setText(str(cif))
    wiz.page_inst.dialog.apply_preset_by_name(CU)
    return wiz


def test_wizard_adds_nothing_when_the_cif_cannot_be_read(
    qtbot, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """GB-6: CIF が読めないとき、データだけがプロジェクトに残らない。やり直しても二重にならない。"""
    win = MainWindow()
    qtbot.addWidget(win)
    recipes: list[str] = []
    monkeypatch.setattr(
        win, "run_recipe", lambda recipe, companion=None: recipes.append(recipe.name)
    )
    crit: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: crit.append(a[2])))
    asked: list[int] = []
    monkeypatch.setattr(wizard_mod, "ask_start_mode", lambda parent: asked.append(1) or "append")
    broken = tmp_path / "broken.cif"
    broken.write_text("これは CIF ではありません\n", encoding="utf-8")
    data = data_dir / "pbso4" / "PBSO4.XRA"
    wiz = _wizard(qtbot, win, data, broken)
    assert "読み込めません" in wiz.page_phase.describe(str(broken))
    wiz.accept()
    assert len(crit) == 1 and "CIF" in crit[0]
    assert not win.project.histograms and not win.project.phases and recipes == []
    assert not win.is_dirty() and wiz.result() != StartWizard.DialogCode.Accepted
    # 同じウィザードで CIF を選び直して完了: 何も聞かれず、データは 1 つだけ
    wiz.page_phase.edit.setText(str(data_dir / "pbso4" / "PbSO4-Wyckoff.cif"))
    wiz.accept()
    assert asked == [] and len(crit) == 1
    assert [h.name for h in win.project.histograms] == ["PBSO4"]
    assert len(win.project.phases) == 1 and len(recipes) == 1


def test_wizard_keeps_the_current_project_when_the_cif_cannot_be_read(
    qtbot, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """GB-6: 2 回目の完了で CIF が読めないとき、聞く前に止まり、今のプロジェクトを捨てない。"""
    win = MainWindow()
    qtbot.addWidget(win)
    monkeypatch.setattr(win, "run_recipe", lambda recipe, companion=None: None)
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    asked: list[int] = []
    monkeypatch.setattr(wizard_mod, "ask_start_mode", lambda parent: asked.append(1) or "new")
    _wizard(
        qtbot, win, data_dir / "pbso4" / "PBSO4.XRA", data_dir / "pbso4" / "PbSO4-Wyckoff.cif"
    ).accept()
    first = win.project
    broken = tmp_path / "broken.cif"
    broken.write_text("data_x\n_cell_length_a ?\n", encoding="utf-8")
    _wizard(qtbot, win, data_dir / "fap" / "FAP.XRA", broken).accept()
    assert asked == [] and win.project is first
    assert [h.name for h in win.project.histograms] == ["PBSO4"] and len(win.project.phases) == 1


def test_wizard_blocks_next_while_the_chosen_cif_is_unreadable(
    qtbot, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """GB-6: 「読み込めません」と出た CIF のままでは「次へ」を押せない。選び直せば進める。"""
    win = MainWindow()
    qtbot.addWidget(win)
    wiz = StartWizard(win)
    qtbot.addWidget(wiz)
    page = wiz.page_phase
    assert not page.isComplete()  # まだ選んでいない
    broken = tmp_path / "broken.cif"
    broken.write_text("これは CIF ではありません\n", encoding="utf-8")
    picks = [str(broken), str(data_dir / "pbso4" / "PbSO4-Wyckoff.cif")]
    monkeypatch.setattr(
        wizard_mod.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (picks.pop(0), ""))
    )
    page._browse()
    assert "読み込めません" in page.info.text() and not page.isComplete()
    page._browse()
    assert "P n m a" in page.info.text() and page.isComplete()
