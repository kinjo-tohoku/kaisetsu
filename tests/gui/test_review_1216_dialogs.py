"""レビュー(2026-12-16)のウィザード、Le Bail・標準手順・PDF のダイアログ、図の回帰テスト。

GB-2(Le Bail の波長の欄の範囲)、GB-6(ウィザードで CIF が読めないとデータだけ残る)、
GB-7(標準手順でピーク非対称を止められない)、GB-10(PDF の差の曲線が図の外)、
GB-12(6 相目以降のティックが図の外)、GB-13 / GB-14(Le Bail 一括の中止と「メインで開く」)、
MI-9(PDF のヘッダの Q_damp / Q_broad)、MI-10(I(Q) → G(r) の古いプレビュー)。
"""

from __future__ import annotations

import threading
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QMessageBox

from kaisetsu.api import Project
from kaisetsu.gui import lattice_dialog as ld
from kaisetsu.gui import wizard as wizard_mod
from kaisetsu.gui.dialogs import WAVELENGTH_MAX, WAVELENGTH_MIN, RecipeDialog
from kaisetsu.gui.lattice_dialog import LatticeDialog
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.pdf_dialogs import PDFDataDialog, TransformDialog
from kaisetsu.gui.plot_widget import PDF_DIFF_OFFSET, PatternPlot
from kaisetsu.gui.wizard import StartWizard
from kaisetsu.pattern.calculator import PatternResult
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.pdf.data import PDFData, read_pdf_data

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


def test_wizard_blocks_next_while_the_chosen_data_is_unreadable(
    qtbot, data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """「読み込めません」と出た測定データのままでは「次へ」を押せない。選び直せば進める。

    以前は CIF のページだけが止め、データのページは進めて、「完了」のあとで初めてエラーになった。
    """
    win = MainWindow()
    qtbot.addWidget(win)
    wiz = StartWizard(win)
    qtbot.addWidget(wiz)
    page = wiz.page_data
    assert not page.isComplete()  # まだ選んでいない
    broken = tmp_path / "broken.xy"
    broken.write_text("これは測定データではありません\n", encoding="utf-8")
    short = tmp_path / "short.xy"
    short.write_text("10.0 100\n10.1 120\n", encoding="utf-8")
    good = str(data_dir / "pbso4" / "PBSO4.XRA")
    picks = [str(broken), str(short), good]
    monkeypatch.setattr(
        wizard_mod.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (picks.pop(0), ""))
    )
    for _ in range(2):  # 読めないファイル、点が少なすぎるファイル
        page._browse()
        assert "読み込めません" in page.info.text() and not page.isComplete()
    page._browse()
    assert "2θ" in page.info.text() and page.isComplete()


def test_wizard_reads_the_wavelength_of_a_file_picked_again_after_mending(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """読めなかったファイルを直して同じ名前で選び直すと、書いてある波長が装置ページに入る。

    以前は、欄の文字列が同じなので「変わった」と伝わらず、装置ページは Cu Kα のままだった。
    """
    win = MainWindow()
    qtbot.addWidget(win)
    wiz = StartWizard(win)
    qtbot.addWidget(wiz)
    path = tmp_path / "scan.asc"
    path.write_text("これは測定データではありません\n", encoding="utf-8")
    monkeypatch.setattr(
        wizard_mod.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(path), ""))
    )
    page, lam1 = wiz.page_data, wiz.page_inst.dialog.lam1
    page._browse()
    assert not page.isComplete() and lam1.value() == pytest.approx(1.5406, abs=1e-3)
    counts = ", ".join(str(100 + k) for k in range(60))
    path.write_text(
        "*WAVE_LENGTH1\t=  0.70932\n*BEGIN\n*START\t=  10.0\n*STEP\t=  0.02\n*COUNT\t=  60\n"
        f"{counts}\n*END\n*EOF\n",
        encoding="utf-8",
    )
    page._browse()
    assert page.isComplete() and lam1.value() == pytest.approx(0.70932)


# ---------------------------------------------------------------- GB-2
def test_lattice_dialog_wavelength_range_matches_instrument_dialog(qtbot) -> None:  # type: ignore[no-untyped-def]
    """GB-2: 0.1 Å より短い放射光・10 Å より長い中性子のヘッダの波長が丸められない。"""
    dlg = LatticeDialog(Project("t"))
    qtbot.addWidget(dlg)
    assert dlg.wavelength.minimum() == pytest.approx(WAVELENGTH_MIN)
    assert dlg.wavelength.maximum() == pytest.approx(WAVELENGTH_MAX)
    dlg.apply_file_wavelength("high_energy.xy", {"wavelength": 0.0709})
    dlg.use_wavelength.setChecked(True)
    assert dlg.options()["wavelength"] == pytest.approx(0.0709)
    cold = LatticeDialog(Project("t"))
    qtbot.addWidget(cold)
    cold.apply_file_wavelength("cold.dat", {"wavelength": 12.0})
    cold.use_wavelength.setChecked(True)
    assert cold.options()["wavelength"] == pytest.approx(12.0)


def test_lattice_dialog_ignores_header_wavelength_outside_the_range(qtbot) -> None:  # type: ignore[no-untyped-def]
    """GB-2: 入力できる範囲の外のヘッダの波長(単位違いなど)は端に丸めて使わず、ログで知らせる。"""
    dlg = LatticeDialog(Project("t"))
    qtbot.addWidget(dlg)
    dlg.apply_file_wavelength("odd.xy", {"wavelength": 154.06})
    assert "odd.xy" in dlg.log.toPlainText() and "154.06" in dlg.log.toPlainText()
    dlg.use_wavelength.setChecked(True)
    # 上限の 30 Å ではなく、選んだ装置(放射光のプリセット)の 0.5 Å のまま
    assert dlg.options()["wavelength"] == pytest.approx(0.5)


# ---------------------------------------------------------------- GB-7
def test_recipe_dialog_can_keep_asymmetry_fixed(qtbot) -> None:  # type: ignore[no-untyped-def]
    """GB-7: ピーク非対称を「動かさない」にすると、放射光のデータでも SH/L の段階が入らない。"""
    dlg = RecipeDialog(["L"])
    qtbot.addWidget(dlg)

    def asym_steps() -> list[str]:
        return [s.name for s in dlg.recipe().steps if any("sh_l" in p for p in s.patterns)]

    # 既定は自動(放射光のデータはピーク幅のあとで動かし、ほかは最後に試して良ければ採る)
    assert dlg.asym.currentData() == "auto"
    assert asym_steps() == ["非対称(放射光)", "非対称を試す"]
    dlg.asym.setCurrentIndex(dlg.asym.findData("off"))
    assert asym_steps() == []
    dlg.asym.setCurrentIndex(dlg.asym.findData("on"))
    assert asym_steps() == ["非対称"]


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


# ---------------------------------------------------------------- GB-13
def test_lattice_dialog_stays_open_while_the_worker_is_still_running(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """GB-13: 中止を頼んでも処理中の 1 件が終わらないあいだは閉じず、終わったら閉じる。"""
    started = threading.Event()
    release = threading.Event()

    def slow_batch(paths, cifs, inst, smp, *, progress=None, cancel=None, **kw):  # type: ignore[no-untyped-def]
        started.set()
        while not release.is_set():  # 処理中の 1 件は中止を見ない
            QThread.msleep(5)
        return types.SimpleNamespace(results=[])

    monkeypatch.setattr(ld, "refine_lattice_batch", slow_batch)
    monkeypatch.setattr(ld, "STOP_WAIT_MS", 50)
    dlg = LatticeDialog(Project("t"))
    qtbot.addWidget(dlg)
    dlg.show()
    dlg.files.addItem("a.xy")
    dlg.cifs.addItem("a.cif")
    dlg.run()
    try:
        assert started.wait(3.0)
        assert dlg._thread is not None and dlg._worker is not None
        dlg.reject()  # 「閉じる」/ Esc
        assert dlg.isVisible() and dlg._thread.isRunning() and dlg._worker._cancel
        assert "終わ" in dlg.log.toPlainText().splitlines()[-1]
        dlg.close()  # × でも同じ
        assert dlg.isVisible() and dlg._thread.isRunning()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not dlg.isVisible(), timeout=5000)
    assert dlg._thread is not None and not dlg._thread.isRunning()


# ---------------------------------------------------------------- GB-14
def test_lattice_dialog_says_when_the_result_was_not_opened(
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """GB-14: 未保存の確認でキャンセルしたら、開かなかったことをログに出す。"""
    win = MainWindow()
    qtbot.addWidget(win)
    win.mark_dirty()
    before = win.project
    dlg = LatticeDialog(win.project, win, main=win)
    qtbot.addWidget(dlg)
    result = Project("lebail")
    dlg.batch = types.SimpleNamespace(  # type: ignore[assignment]
        results=[types.SimpleNamespace(ok=True, project=result)]
    )
    monkeypatch.setattr(win, "_ask", lambda box: QMessageBox.StandardButton.Cancel)
    dlg.open_in_main()
    assert win.project is before
    assert "開きませんでした" in dlg.log.toPlainText()
    dlg.log.clear()
    monkeypatch.setattr(win, "_ask", lambda box: QMessageBox.StandardButton.Discard)
    dlg.open_in_main()
    assert win.project is result and "開きませんでした" not in dlg.log.toPlainText()


# ---------------------------------------------------------------- MI-9
def _gr_file(path: Path, header: str) -> Path:
    r = np.arange(0.5, 20.0, 0.05)
    rows = "\n".join(f"{a:.3f} {b:.6f}" for a, b in zip(r, np.sin(2.5 * r) / r, strict=True))
    path.write_text(header + "#### start data\n#L r G(r)\n" + rows + "\n", encoding="utf-8")
    return path


def test_pdf_header_resolution_reaches_dialog_and_project(qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """MI-9: ヘッダの Qdamp / Qbroad が、条件のダイアログの初期値と add_pdf の既定になる。"""
    data = read_pdf_data(
        _gr_file(tmp_path / "std.gr", "# qmax = 22.0\n# Qdamp = 0.03\n# Qbroad = 0.02\n")
    )
    assert data.metadata["qdamp"] == pytest.approx(0.03)
    dlg = PDFDataDialog(data)
    qtbot.addWidget(dlg)
    v = dlg.values()
    assert v["qdamp"] == pytest.approx(0.03) and v["qbroad"] == pytest.approx(0.02)
    g = Project("p").add_pdf(data)
    assert g.qdamp == pytest.approx(0.03) and g.qbroad == pytest.approx(0.02)
    # 明示した値はヘッダより優先
    g2 = Project("p").add_pdf(data, qdamp=0.05, qbroad=0.0)
    assert g2.qdamp == pytest.approx(0.05) and g2.qbroad == 0.0


def test_pdf_resolution_defaults_without_header(qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """MI-9: ヘッダに無い・値が変なときは今までの既定(ダイアログ 0.04 / 0、add_pdf 0 / 0)。"""
    r = np.arange(0.5, 20.0, 0.05)
    for data in (
        PDFData(r, np.sin(r), None, name="plain"),
        PDFData(r, np.sin(r), None, name="odd", metadata={"qdamp": -0.1, "qbroad": "?"}),
        PDFData(r, np.sin(r), None, name="nan", metadata={"qdamp": float("nan"), "qbroad": 5.0}),
    ):
        dlg = PDFDataDialog(data)
        qtbot.addWidget(dlg)
        v = dlg.values()
        assert v["qdamp"] == pytest.approx(0.04) and v["qbroad"] == 0.0, data.name
        g = Project("p").add_pdf(data)
        assert g.qdamp == 0.0 and g.qbroad == 0.0, data.name


# ---------------------------------------------------------------- MI-10
def test_transform_preview_is_cleared_when_conditions_change(qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """MI-10: 変換のあとで条件やファイルを変えたら、古いプレビューの曲線とログを残さない。"""
    q = np.arange(0.3, 25.0, 0.01)
    iq = 28.0**2 * np.exp(-((q / 20) ** 2)) * (1 + 0.3 * np.sin(q * 2.49) / (q * 2.49) * 12)
    p = tmp_path / "iq.dat"
    np.savetxt(p, np.column_stack([q, iq]))
    dlg = TransformDialog(None, "Ni")
    qtbot.addWidget(dlg)
    curves = (dlg._fq_raw, dlg._fq, dlg._poly, dlg._gr)

    def n_points() -> list[int]:
        return [0 if c.getData()[0] is None else len(c.getData()[0]) for c in curves]

    assert dlg.log.text() == ""
    dlg.sample_edit.setText(str(p))
    assert dlg.log.text() == ""  # まだ変換していないので、消した知らせも出さない
    dlg.qmax.setValue(24.0)
    dlg.run_transform()
    old_log = dlg.log.text()
    assert dlg.result is not None and all(n > 0 for n in n_points()) and old_log
    dlg.qmax.setValue(22.0)
    assert dlg.result is None and n_points() == [0, 0, 0, 0]
    assert dlg.log.text() and old_log not in dlg.log.text()
    dlg.run_transform()
    assert all(n > 0 for n in n_points())
    dlg.sample_edit.setText(str(tmp_path / "other.dat"))
    assert n_points() == [0, 0, 0, 0]
