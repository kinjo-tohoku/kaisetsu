"""レビュー(2026-12-16)のウィザードと図の回帰テスト。

GB-6(CIF が読めないと、先に読み込んだデータだけがプロジェクトに残る)、
GB-10(PDF の差の曲線が図の外)、GB-12(6 相目以降のティックが図の外)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox

from kaisetsu.gui import wizard as wizard_mod
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.plot_widget import PDF_DIFF_OFFSET, PatternPlot
from kaisetsu.gui.wizard import StartWizard
from kaisetsu.pattern.calculator import PatternResult
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.pdf.data import PDFData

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


# ---------------------------------------------------------------- GB-10
def test_pdf_difference_curve_is_inside_the_first_view(qtbot, data_dir: Path) -> None:  # type: ignore[no-untyped-def]
    """GB-10: PDF を読み込んだ直後の縦の範囲に、差の曲線が入っている(本物の描画で確かめる)。"""
    win = MainWindow()
    qtbot.addWidget(win)
    win.resize(1100, 700)
    win.show()
    opts: dict[str, object] = {
        "radiation": "xray", "qmax": 25.0, "qdamp": 0.04, "qbroad": 0.0, "r_min": 1.0, "r_max": 20.0
    }  # fmt: skip
    win.load_pdf_file(str(data_dir / "pdf" / "Ni-xray.gr"), dict(opts))
    assert win.add_phase_file(str(data_dir / "pdf" / "Ni.cif"), name="Ni")
    QApplication.processEvents()
    plot = win.pdf_plot
    vb = plot.plot.getPlotItem().getViewBox()
    span = float(np.max(plot._g) - np.min(plot._g))
    lo, hi = vb.viewRange()[1]
    x, y = plot._diff.getData()
    assert x is not None and len(x) > 0
    # 精密化の前(スケールが合っていない)でも、差の曲線を描く高さは図の中にある。
    # 以前は下端が観測 G(r) の最小値のすぐ下で、差の曲線の 0 の高さが図の外だった
    assert lo < -PDF_DIFF_OFFSET * span < float(np.min(plot._g))
    assert float(np.max(plot._g)) < hi
    # モデルと合っているデータなら、差の曲線の全体が初めの範囲に入る
    res = win.project.calculate_pdf(0)
    noise = 0.02 * span * np.random.default_rng(0).standard_normal(len(res.r))
    model = PDFData(res.r, res.g_calc + noise, None, name="model")
    assert win.add_pdf_dataset(model, dict(opts))
    QApplication.processEvents()
    lo, hi = vb.viewRange()[1]
    x, y = plot._diff.getData()
    assert plot._g is model.g and len(x) == len(model)
    assert lo < float(np.nanmin(y)) and float(np.nanmax(y)) < float(np.min(model.g))
    assert float(np.max(model.g)) < hi


# ---------------------------------------------------------------- GB-12
def _pattern_plot(qtbot) -> tuple[PatternPlot, PatternResult]:  # type: ignore[no-untyped-def]
    """ピークが 1 本の合成パターンを表示した図(画面には出さずに本物の描画で)。"""
    x = np.linspace(40.0, 60.0, 400)
    background = np.full_like(x, 30.0)
    y_calc = background + 5000.0 * np.exp(-0.5 * ((x - 44.5) / 0.08) ** 2)
    plot = PatternPlot()
    qtbot.addWidget(plot)
    plot.resize(900, 600)
    plot.show()
    plot.set_data(PowderData(x, y_calc * 1.02), 1.5406)
    return plot, PatternResult(x, y_calc, background, [y_calc - background])


@pytest.mark.parametrize("n_phases", [5, 6, 9])
def test_tick_rows_of_many_phases_are_inside_the_view(qtbot, n_phases: int) -> None:  # type: ignore[no-untyped-def]
    """GB-12: 相が 6 つ以上あっても、いちばん下の段の反射の目盛りが縦の範囲に入っている。"""
    plot, res = _pattern_plot(qtbot)
    vb = plot.plot.getPlotItem().getViewBox()
    default_lo = vb.targetRange()[1][0]
    ticks = {f"p{i}": np.array([42.0 + i, 50.0 + i]) for i in range(n_phases)}
    plot.set_result(res, ticks)
    QApplication.processEvents()
    lo, hi = vb.viewRange()[1]
    lowest = min(float(np.min(item.getData()[1])) for item in plot._ticks)
    assert len(plot._ticks) == n_phases and lo < lowest
    assert float(np.max(plot._y)) <= hi
    if n_phases <= 5:  # 5 相までは今までの範囲のまま
        assert lo == pytest.approx(default_lo)


def test_tick_rows_do_not_undo_a_zoom(qtbot) -> None:  # type: ignore[no-untyped-def]
    """GB-12: 利用者が上の方を拡大しているときは、相が多くても縦の範囲を変えない。"""
    plot, res = _pattern_plot(qtbot)
    vb = plot.plot.getPlotItem().getViewBox()
    vb.setYRange(10.0, 500.0, padding=0)
    plot.set_result(res, {f"p{i}": np.array([42.0 + i]) for i in range(8)})
    assert vb.targetRange()[1] == pytest.approx([10.0, 500.0])
