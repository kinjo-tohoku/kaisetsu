"""ダイアログで選んだことが、そのとおりに効くか、効かないなら画面でわかるか。

2026-12-26 にコードを全部読み直して見つけたもの: 選択が何も言わずに消える・無視される、使えない
選択肢がエラーになる、何も変えていないのに「変えました」になる、など。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QMessageBox

from kaisetsu.api import (
    AtomSite,
    CWInstrument,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
)
from kaisetsu.gui import lattice_dialog as lattice_mod
from kaisetsu.gui import mem_dialog as mem_mod
from kaisetsu.gui import restraint_dialog as restraint_mod
from kaisetsu.gui import search_dialog as search_mod
from kaisetsu.gui import sequence_dialog as sequence_mod
from kaisetsu.gui import stability_dialog as stability_mod
from kaisetsu.gui.background_dialog import BackgroundDialog
from kaisetsu.gui.dialog_utils import DATA_FILTER
from kaisetsu.gui.dialogs import InstrumentDialog
from kaisetsu.gui.lattice_dialog import LatticeDialog
from kaisetsu.gui.magnetic_dialog import MagneticFormDialog
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.mem_dialog import MEMDialog
from kaisetsu.gui.pdf_dialogs import TransformDialog
from kaisetsu.gui.phase_dialog import PhaseDialog
from kaisetsu.gui.restraint_dialog import COL_SIGMA, COL_TARGET, COL_USE, RestraintDialog
from kaisetsu.gui.search_dialog import SearchDialog
from kaisetsu.gui.sequence_dialog import SequenceDialog
from kaisetsu.gui.stability_dialog import StabilityDialog
from kaisetsu.io.project import clone_project
from kaisetsu.profile.background import ChebyshevBackground, InterpolatedBackground
from kaisetsu.refine.search.reliability import StabilityResult, StartRun
from kaisetsu.refine.sequential import SequenceResult, SequenceRow
from kaisetsu.scattering.magnetic import default_lande_g
from tests.gui.test_modulated_gui import _structure as _modulated_structure


# ---------------------------------------------------------------- 距離・結合角の拘束
@pytest.fixture
def two_phase_restraints(
    qtbot, tiny_window: MainWindow, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[RestraintDialog, list[str]]:  # type: ignore[no-untyped-def]
    """相が 2 つあるプロジェクトの拘束のダイアログと、出た注意の文。"""
    assert tiny_window.add_phase_file(str(data_dir / "nac" / "CaF2.cif"), name="CaF2")
    told: list[str] = []
    monkeypatch.setattr(
        restraint_mod.QMessageBox, "warning", lambda _p, _t, text: told.append(text)
    )
    dlg = RestraintDialog(tiny_window.project)
    qtbot.addWidget(dlg)
    dlg.phase.setCurrentIndex(dlg.phase.findData("Ni"))
    dlg.distance_table.item(0, COL_USE).setCheckState(Qt.CheckState.Checked)
    dlg.distance_table.item(0, COL_TARGET).setText("2.50")
    return dlg, told


def test_switching_the_phase_keeps_a_row_that_is_not_a_number_yet(
    two_phase_restraints: tuple[RestraintDialog, list[str]],
) -> None:
    """数でない欄があるまま相を切り替えると、知らせて元の相に留まる。

    以前は、その相の選択が知らせ無しで全部消えた。
    """
    dlg, told = two_phase_restraints
    dlg.distance_table.item(0, COL_SIGMA).setText("0,03")
    dlg.phase.setCurrentIndex(dlg.phase.findData("CaF2"))
    assert dlg.current_phase() == "Ni"
    assert len(told) == 1 and "数で入れてください" in told[0]
    assert dlg.distance_table.item(0, COL_USE).checkState() == Qt.CheckState.Checked
    assert dlg.distance_table.item(0, COL_TARGET).text() == "2.50"
    # 直せば切り替わり、戻っても選択が残っている
    dlg.distance_table.item(0, COL_SIGMA).setText("0.03")
    dlg.phase.setCurrentIndex(dlg.phase.findData("CaF2"))
    assert dlg.current_phase() == "CaF2" and len(told) == 1
    assert [(r.phase, r.target, r.sigma) for r in dlg.restraints()] == [("Ni", 2.5, 0.03)]


def test_changing_the_distance_limit_keeps_a_row_that_is_not_a_number_yet(
    two_phase_restraints: tuple[RestraintDialog, list[str]],
) -> None:
    dlg, told = two_phase_restraints
    limit = dlg.max_distance.value()
    dlg.distance_table.item(0, COL_SIGMA).setText("abc")
    dlg.max_distance.setValue(3.0)
    assert dlg.max_distance.value() == limit  # 候補を出し直さないので、上限も元のまま
    assert told == [] and "数で入れてください" in dlg.note.text()
    assert dlg.distance_table.item(0, COL_SIGMA).text() == "abc"
    dlg.distance_table.item(0, COL_SIGMA).setText("0.03")
    dlg.max_distance.setValue(3.0)
    assert dlg.max_distance.value() == 3.0 and "候補" in dlg.note.text()
    assert [r.sigma for r in dlg.restraints()] == [0.03]


# ---------------------------------------------------------------- 反映したあとの再実行
def _wait(qtbot, dlg: Any) -> None:  # type: ignore[no-untyped-def]
    qtbot.waitUntil(lambda: dlg._thread is not None and not dlg._thread.isRunning(), timeout=60_000)
    qtbot.waitUntil(lambda: dlg.run_btn.isEnabled(), timeout=5000)


def test_checking_again_after_applying_uses_the_applied_solution(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """より良い解を反映したあとの再実行は、反映した解を調べる。以前は、反映する前の解だった。"""
    win = tiny_window
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    better = clone_project(win.project)
    better.params["h0:Ni:scale"].value *= 1.5
    better.params.apply_all()
    checked: list[float] = []

    def fake(project: Project, **_kw: object) -> StabilityResult:
        checked.append(project.params["h0:Ni:scale"].value)
        starts = [StartRun(1, 0.04, -0.3, "better")]
        return StabilityResult(0.05, 5, 0.002, 3.0, starts=starts, better=better)

    monkeypatch.setattr(stability_mod, "stability_check", fake)
    dlg = StabilityDialog(win.project, apply=win._adopt_better_solution)
    qtbot.addWidget(dlg)
    before = win.project.params["h0:Ni:scale"].value
    dlg.run()
    _wait(qtbot, dlg)
    dlg.apply_to_main()
    dlg.run()
    _wait(qtbot, dlg)
    assert checked == [before, before * 1.5]
    assert win.project.params["h0:Ni:scale"].value == before * 1.5


def test_searching_again_after_applying_starts_from_the_applied_result(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    win = tiny_window
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    win.project.refine(max_cycles=3)
    adopted: list[Project] = []

    def adopt(project: Project, _result: object) -> bool:
        adopted.append(project)
        return True

    dlg = SearchDialog(win.project, apply=adopt)
    qtbot.addWidget(dlg)
    started: list[float] = []

    class Worker(search_mod._SearchWorker):
        def run(self) -> None:
            started.append(self.project.params["h0:Ni:scale"].value)
            self.finished.emit(False, "", None)

    monkeypatch.setattr(search_mod, "_SearchWorker", Worker)
    before = win.project.params["h0:Ni:scale"].value
    dlg.run()
    _wait(qtbot, dlg)
    # 探索で変わったことにして反映する
    assert dlg.project is not None
    dlg.project.params["h0:Ni:scale"].value *= 1.5
    dlg.project.params.apply_all()
    dlg.result = object()  # type: ignore[assignment]
    dlg.apply_to_main()
    dlg.run()
    _wait(qtbot, dlg)
    assert started == [before, before * 1.5]
    # 反映したプロジェクト(いまのメイン)は、2 回目の探索でも書き換えない
    assert dlg.project is not adopted[0]


def test_running_a_sequence_again_starts_from_the_main_project(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """逐次精密化をもう一度実行すると、メインの値から始める。

    以前は、前の実行の最後のデータの値から始まっていた(失敗したファイルを外してやり直すと、
    最初のデータが、最後のデータの格子定数から始まる)。
    """
    win = tiny_window
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    started: list[float] = []

    def fake(project: Project, _paths: object, **_kw: object) -> SequenceResult:
        started.append(project.params["Ni:cell:a"].value)
        project.params["Ni:cell:a"].value += 0.1
        project.params.apply_all()
        return SequenceResult()

    monkeypatch.setattr(sequence_mod, "refine_sequence", fake)
    dlg = SequenceDialog(win.project)
    qtbot.addWidget(dlg)
    dlg.set_paths(["a.xy"])
    for _ in range(2):
        dlg.run()
        _wait(qtbot, dlg)
    assert started == [win.project.params["Ni:cell:a"].value] * 2


def test_continuing_a_sequence_after_applying_starts_from_the_applied_result(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """結果をメインに反映してから続きのファイルを実行すると、反映した値(いまのメイン)から始まる。

    反映する前の値から始めると、系列の途中のデータが、系列の始めの格子定数から始まって外れる。
    """
    win = tiny_window
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    monkeypatch.setattr(win, "_ask", lambda box: QMessageBox.StandardButton.Discard)
    started: list[float] = []

    def fake(project: Project, _paths: object, **_kw: object) -> SequenceResult:
        a = project.params["Ni:cell:a"]
        started.append(a.value)
        a.value += 0.1
        project.params.apply_all()
        row = SequenceRow("a", "a.xy", True, 0.05, 1.0, {}, {}, 0.0)
        return SequenceResult([row])

    monkeypatch.setattr(sequence_mod, "refine_sequence", fake)
    dlg = SequenceDialog(win.project, apply=win._adopt_sequence_result)
    qtbot.addWidget(dlg)
    dlg.set_paths(["a.xy"])
    first = win.project.params["Ni:cell:a"].value
    dlg.run()
    _wait(qtbot, dlg)
    dlg.apply_to_main()
    assert win.project.params["Ni:cell:a"].value == pytest.approx(first + 0.1)
    main = win.project
    dlg.run()
    _wait(qtbot, dlg)
    assert started == [first, main.params["Ni:cell:a"].value]
    # 2 回目の実行は、メインのプロジェクトそのものは書き換えない
    assert win.project is main and dlg.project is not main


def test_lattice_dialog_uses_the_instrument_of_the_opened_result(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """Le Bail の結果をメインで開いたら、「メインウィンドウの装置と試料」は開いたものの装置。"""
    win = tiny_window
    monkeypatch.setattr(win, "_ask", lambda box: QMessageBox.StandardButton.Discard)
    dlg = LatticeDialog(win.project, win, main=win)
    qtbot.addWidget(dlg)
    dlg.rb_main.setChecked(True)
    result = clone_project(win.project)
    instrument = result.histograms[0].instrument
    assert isinstance(instrument, CWInstrument)
    instrument.w *= 2.0
    monkeypatch.setattr(dlg, "last_project", lambda: result)
    dlg.open_in_main()
    assert win.project is result
    assert dlg.instrument_and_sample()[0] == win.project.histograms[0].instrument


# ---------------------------------------------------------------- 計算できない相の書き出し
def test_exports_of_a_phase_that_cannot_be_calculated_tell_why(
    tiny_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """計算できない相(磁気形状因子の係数が無いイオンなど)があるときの書き出しは、理由を出して断る。"""
    win = tiny_window
    told: list[str] = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _p, _t, text, *a: told.append(text))
    monkeypatch.setattr(
        "kaisetsu.gui.main_window.QFileDialog.getSaveFileName",
        lambda *a, **k: (str(tmp_path / "out.csv"), ""),
    )

    def cannot(*_a: object, **_kw: object) -> None:
        raise ValueError("磁気形状因子の係数がありません: Ir4+")

    win.project.invalidate_results()
    monkeypatch.setattr(Project, "calculate", cannot)
    for export in (win.export_pattern_csv, win.export_reflections_csv, win.export_pdcif):
        export()
    assert len(told) == 3 and all("Ir4+" in text for text in told)


# ---------------------------------------------------------------- 磁気形状因子
def test_pressing_ok_does_not_round_the_lande_factor(qtbot) -> None:  # type: ignore[no-untyped-def]
    """g = 4/3(Dy³⁺)のように 4 桁で書けない値でも、開いて OK を押しただけでは変わらない。"""
    exact = default_lande_g("Dy3+")
    assert abs(exact - round(exact, 4)) > 1e-9
    site = AtomSite("Dy", "Dy", [0, 0, 0], moment=[0.0, 0.0, 9.0], magnetic_form="Dy3+")
    site.lande_g = exact
    dlg = MagneticFormDialog([site])
    qtbot.addWidget(dlg)
    assert dlg.selection() == {"Dy": ("Dy3+", exact)}
    # 選び直したイオンの既定値も、丸めずに渡す
    cb = dlg.combos["Dy"]
    other = next(i for i in range(cb.count()) if cb.itemData(i) != "Dy3+")
    cb.setCurrentIndex(other)
    assert dlg.selection()["Dy"] == (cb.itemData(other), default_lande_g(cb.itemData(other)))
    cb.setCurrentIndex(cb.findData("Dy3+"))
    assert dlg.selection()["Dy"] == ("Dy3+", exact)
    # 手で入れた値はそのとおり
    dlg.g_spins["Dy"].setValue(1.25)
    assert dlg.selection()["Dy"] == ("Dy3+", 1.25)


# ---------------------------------------------------------------- 装置の設定
def test_template_with_a_roughness_exponent_shows_its_field(qtbot) -> None:  # type: ignore[no-untyped-def]
    """読み込んだテンプレートの表面粗さ b が 1 でなければ、隠れている欄を出す(P、Z と同じ)。"""
    dlg = InstrumentDialog(None, None)
    qtbot.addWidget(dlg)
    assert not dlg.show_advanced.isChecked()
    dlg.apply_sample(SampleGeometry(roughness_a=0.8))
    assert not dlg.show_advanced.isChecked()
    dlg.apply_sample(SampleGeometry(roughness_a=0.8, roughness_b=0.5))
    assert dlg.show_advanced.isChecked() and dlg.rough_b.value() == 0.5


# ---------------------------------------------------------------- PDF の変換、Le Bail の自動解析
def test_transform_preview_names_its_curves(qtbot) -> None:  # type: ignore[no-untyped-def]
    """F(Q) の 3 本の線(補正前、補正後、多項式)が、凡例で見分けられる。"""
    dlg = TransformDialog()
    qtbot.addWidget(dlg)
    legend = dlg.plot_fq.getPlotItem().legend
    assert legend is not None
    assert [label.text for _sample, label in legend.items] == ["補正前", "補正後", "多項式"]


def test_lattice_dialog_offers_every_readable_file(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """「Le Bail で自動解析」のデータの選択にも、読めるファイルが全部出る(ほかの入口と同じ)。"""
    asked: list[str] = []

    def choose(_parent: object, _title: str, _folder: str, filt: str) -> tuple[list[str], str]:
        asked.append(filt)
        return [], ""

    monkeypatch.setattr(lattice_mod.QFileDialog, "getOpenFileNames", choose)
    dlg = lattice_mod.LatticeDialog(tiny_window.project)
    qtbot.addWidget(dlg)
    dlg.add_files()
    assert asked == [DATA_FILTER]
    assert "*.int" in asked[0] and "*.histogramIgor" in asked[0]


# ---------------------------------------------------------------- MEM / MPF
def test_mpf_follows_two_channel_and_says_it_does_not_use_pawley(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """MPF にも「2 チャンネル」を渡す。使わない「観測 |F| の作り方」は選べなくする。

    以前は、MPF のサイクル数を 1 以上にすると、どちらの選択も何も言わずに無視された。
    """
    seen: list[dict[str, object]] = []

    def fake(_project: Project, _hist: int, _phase: str, **kw: object) -> object:
        seen.append(kw)
        raise RuntimeError("ここまで")

    monkeypatch.setattr(mem_mod, "run_mpf", fake)
    dlg = MEMDialog(tiny_window.project)
    qtbot.addWidget(dlg)
    dlg.source.setCurrentIndex(dlg.source.findData("pawley"))
    assert dlg.source.isEnabled()
    dlg.mpf.setValue(2)
    assert not dlg.source.isEnabled() and "MPF" in dlg.source.toolTip()
    dlg.two_channel.setChecked(True)
    dlg.run()
    _wait(qtbot, dlg)
    assert seen[0]["two_channel"] is True and seen[0]["n_cycles"] == 2
    dlg.mpf.setValue(0)
    assert dlg.source.isEnabled() and dlg.source.currentData() == "pawley"


# ---------------------------------------------------------------- 相の設定
def test_modulated_phase_cannot_choose_le_bail(qtbot) -> None:  # type: ignore[no-untyped-def]
    """変調構造の相では、使えない Le Bail / Pawley を選べないようにし、理由を出す。

    以前は選べて、OK を押すとエラーの窓になった。
    """
    project = Project("m")
    project.add_phase(_modulated_structure(0.02), name="cdw")
    x = np.arange(10.0, 60.0, 0.1)
    project.add_histogram(
        PowderData(x, np.full_like(x, 10.0)), CWInstrument(Radiation.xray(1.5406), w=0.02)
    )
    dlg = PhaseDialog(project, "cdw", 0)
    qtbot.addWidget(dlg)
    model = dlg.mode.model()
    enabled = [bool(model.index(i, 0).flags() & Qt.ItemFlag.ItemIsEnabled) for i in range(3)]
    assert enabled == [True, False, False]
    assert not dlg.mode_note.isHidden() and "変調構造" in dlg.mode_note.text()
    assert dlg.apply() == [] and not dlg.changed


def test_resetting_the_intensities_needs_an_extraction_mode(qtbot, tiny_window: MainWindow) -> None:  # type: ignore[no-untyped-def]
    """「構造モデルから計算」のままなら、初期化し直す強度が無い。選べず、変更にもしない。

    以前は、何もしないのに「強度の扱いを … にしました」と記録し、未保存の印も付いた。
    """
    dlg = PhaseDialog(tiny_window.project, "Ni", 0)
    qtbot.addWidget(dlg)
    assert dlg.mode_note.isHidden()
    assert not dlg.reset_table.isEnabled()
    dlg.reset_table.setChecked(True)
    assert dlg.apply() == [] and not dlg.changed
    dlg.mode.setCurrentIndex(dlg.mode.findData("le_bail"))
    assert dlg.reset_table.isEnabled()
    assert any("Le Bail" in line for line in dlg.apply()) and dlg.changed
    assert tiny_window.project.phases["Ni"].le_bail


# ---------------------------------------------------------------- 背景の設定
def _background_only_project() -> Project:
    """背景だけ(100 + 2x、ピーク無し)のデータのプロジェクト。"""
    x = np.linspace(20.0, 60.0, 801)
    y = np.random.default_rng(0).poisson(100.0 + 2.0 * x).astype(float)
    project = Project("b")
    project.add_histogram(
        PowderData(x, y), CWInstrument(Radiation.xray(1.5406), w=0.02), n_background=3
    )
    return project


@pytest.mark.parametrize(
    ("start", "to", "n"), [("chebyshev", "points", 9), ("points", "chebyshev", 12)]
)
def test_changing_the_kind_of_background_keeps_the_curve(start: str, to: str, n: int) -> None:
    """「推定し直す」を外して種類だけを変えたら、いまの背景の形を引き継ぐ。

    以前は、外していても観測から推定し直し、記録には「係数は引き継ぎ」と出た。
    """
    project = _background_only_project()
    project.reset_background(0, 6, True, kind=start)
    h = project.histograms[0]
    # 観測からの推定とは違う、人が決めた滑らかな曲線にする
    curve = 300.0 - 4.0 * h.data.x
    if start == "points":
        assert isinstance(h.background, InterpolatedBackground)
        h.background.coefficients[:] = 300.0 - 4.0 * h.background.points_x
    else:
        assert isinstance(h.background, ChebyshevBackground)
        coeffs = np.linalg.lstsq(h.background.basis(h.data.x), curve, rcond=None)[0]
        h.background.coefficients[:] = coeffs
    project.build_parameters()
    project.reset_background(0, n, False, kind=to)
    assert project.histograms[0].background.kind == to
    assert project.histograms[0].background.order == n
    np.testing.assert_allclose(project.histograms[0].background(h.data.x), curve, atol=1e-6)
    # チェックを付けたままなら、今までどおり観測から
    project.reset_background(0, n, True, kind=start)
    assert abs(float(project.histograms[0].background(40.0)) - 180.0) < 15.0


def test_the_log_says_how_the_background_was_made(
    tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    monkeypatch.setattr(BackgroundDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    settings = BackgroundDialog.settings
    choice: dict[str, object] = {}
    monkeypatch.setattr(BackgroundDialog, "settings", lambda self: {**settings(self), **choice})

    def last_line() -> str:
        win.edit_background()
        return win.log_view.toPlainText().splitlines()[-1]

    choice.update(kind="points", n_terms=5, estimate=False)
    assert "いまの背景の形を引き継ぎ" in last_line()
    choice.update(n_terms=6)
    assert "係数は引き継ぎ" in last_line()
    choice.update(kind="chebyshev", estimate=True)
    assert "観測から推定し直し" in last_line()


# ---------------------------------------------------------------- 閉じる確認のあいだに終わる
def _block_worker(monkeypatch: pytest.MonkeyPatch, module: Any, name: str) -> list[Any]:
    """作業スレッドの中身を、`finish` を呼ぶまで終わらないものに替える。"""
    made: list[Any] = []

    class Worker(getattr(module, name)):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            made.append(self)

        def run(self) -> None:
            pass  # 終わりの知らせは、テストが好きなときに出す

    monkeypatch.setattr(module, name, Worker)
    return made


@pytest.mark.parametrize("which", ["mem", "search", "sequence"])
def test_closing_works_when_the_run_ends_during_the_question(
    which: str, qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    """「中止して閉じますか?」を出しているあいだに計算が終わっても、「はい」で閉じる。

    以前は閉じる予約だけが残り、もう一度押すまで閉じなかった。
    """
    project = tiny_window.project
    project.vary("h0:bkg:*", "h0:Ni:scale")
    project.refine(max_cycles=2)
    module, worker, make = {
        "mem": (mem_mod, "_MEMWorker", lambda: MEMDialog(project)),
        "search": (search_mod, "_SearchWorker", lambda: SearchDialog(project)),
        "sequence": (sequence_mod, "_SeqWorker", lambda: SequenceDialog(project)),
    }[which]
    made = _block_worker(monkeypatch, module, worker)
    dlg: Any = make()  # type: ignore[no-untyped-call]
    qtbot.addWidget(dlg)
    if which == "sequence":
        dlg.set_paths([str(tmp_path / "a.xy")])
    dlg.show()
    dlg.run()
    assert dlg.is_running()

    def ends_while_asking(*_args: object) -> QMessageBox.StandardButton:
        made[0].finished.emit(False, "", None)
        qtbot.waitUntil(lambda: dlg.run_btn.isEnabled(), timeout=5000)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", ends_while_asking)
    dlg.reject()
    qtbot.waitUntil(lambda: not dlg.isVisible(), timeout=5000)
    assert not dlg.is_running()
