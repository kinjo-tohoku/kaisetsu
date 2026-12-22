"""じっくり自動探索のダイアログ: メインのプロジェクトを書き換えない、反映すると Ctrl+Z で戻せる。"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QMessageBox

from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.search_dialog import SearchDialog, step_cells
from kaisetsu.refine.search import Move, SearchStep


def _wait(qtbot, dlg: SearchDialog) -> None:  # type: ignore[no-untyped-def]
    qtbot.waitUntil(
        lambda: dlg._thread is not None and not dlg._thread.isRunning(), timeout=300_000
    )
    qtbot.waitUntil(lambda: dlg.run_btn.isEnabled(), timeout=5000)


def _step(**kw: object) -> SearchStep:
    base: dict[str, object] = {
        "round": 0,
        "move": Move("asymmetry", (0,), "ピークの非対称 (SH/L)", "低角のピークが非対称"),
        "rwp_before": 0.0780,
        "rwp_after": 0.0721,
        "n_free_before": 22,
        "n_free_after": 23,
        "accepted": True,
        "adopted": False,
        "reason": "残差 14.6% 減",
        "seconds": 1.2,
        "notes": ("h0:inst:s_l = 0.012",),
    }
    base.update(kw)
    return SearchStep(**base)  # type: ignore[arg-type]


def test_step_cells() -> None:
    assert step_cells(_step()) == [
        "1",
        "ピークの非対称 (SH/L)",
        "7.80 → 7.21",
        "+1",
        "通過",
        "残差 14.6% 減 [h0:inst:s_l = 0.012]",
    ]
    assert step_cells(_step(adopted=True))[4] == "採用"
    failed = step_cells(_step(accepted=False, rwp_after=float("nan"), n_free_after=22))
    assert failed[2] == "7.80 → —" and failed[3] == "+0" and failed[4] == "不採用"


def test_start_mode_follows_the_state_of_the_project(qtbot, tiny_window: MainWindow) -> None:
    win = tiny_window
    dlg = SearchDialog(win.project)
    qtbot.addWidget(dlg)
    # まだ精密化していない: 標準の手順から。座標と U の選択が使える
    assert dlg.options().initial == "standard"
    assert dlg.coords.isEnabled() and dlg.adp.isEnabled()
    assert dlg.apply_btn.isHidden()  # 反映先が無ければボタンを出さない
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    win.project.refine(max_cycles=3)
    dlg2 = SearchDialog(win.project, apply=lambda _p, _r: True)
    qtbot.addWidget(dlg2)
    assert dlg2.options().initial == "current"
    assert not dlg2.coords.isEnabled() and not dlg2.adp.isEnabled()
    assert not dlg2.apply_btn.isHidden() and not dlg2.apply_btn.isEnabled()


def test_current_mode_needs_checked_parameters(qtbot, tiny_window: MainWindow) -> None:
    dlg = SearchDialog(tiny_window.project)
    qtbot.addWidget(dlg)
    dlg.initial.setCurrentIndex(1)
    dlg.run()
    assert not dlg.is_running()
    assert "チェックの入ったパラメータがありません" in dlg.log.toPlainText()


@pytest.mark.slow
def test_search_runs_on_a_copy_and_applies_with_undo(
    qtbot, tiny_window: MainWindow, tmp_path: Path
) -> None:
    win = tiny_window
    win.project_path = tmp_path / "main.kaisetsu.json"
    assert win.save_project() and not win.is_dirty()
    before = win.project
    values0 = before.snapshot()
    dlg = SearchDialog(win.project, apply=win._adopt_search_result)
    qtbot.addWidget(dlg)
    dlg.jobs.setValue(1)
    dlg.minutes.setValue(2)
    dlg.run()
    assert dlg.is_running() and not dlg.run_btn.isEnabled() and dlg.cancel_btn.isEnabled()
    _wait(qtbot, dlg)
    res = dlg.result
    assert res is not None, dlg.log.toPlainText()
    # メインは実行のあともそのまま
    assert win.project is before and before.snapshot() == values0 and not win.is_dirty()
    assert dlg.project is not before
    # 表は試行 1 回につき 1 行、採った手は「採用」
    assert dlg.table.rowCount() == len(res.steps)
    verdicts = [dlg.table.item(r, 4).text() for r in range(dlg.table.rowCount())]
    assert verdicts.count("採用") == len(res.adopted)
    assert "じっくり自動探索の結果" in dlg.log.toPlainText()
    assert "Rwp" in dlg.status.text() and res.stopped in dlg.status.text()
    assert "試した手(順に):" in dlg.record_text() and dlg.record_text().startswith("条件:")
    # 反映: 同じファイルのまま未保存になり、Ctrl+Z で探索の前、もう一度で探索のあと
    assert dlg.apply_btn.isEnabled()
    dlg.apply_to_main()
    after = win.project
    assert after is not before and after is not dlg.project
    assert after.snapshot() == dlg.project.snapshot()
    assert win.is_dirty() and win.project_path == tmp_path / "main.kaisetsu.json"
    assert win.act_undo.isEnabled()
    assert not dlg.apply_btn.isEnabled()
    # 採った手と理由はメインのログにも残る
    assert "じっくり自動探索の結果" in win.log_view.toPlainText()
    win.undo_refine()
    assert win.project is before and before.snapshot() == values0
    assert win.act_undo.isEnabled()
    win.undo_refine()
    assert win.project is after
    # 表は入れ替えたあとのパラメータを見ている
    assert win.param_model._params is after.params


def test_refining_after_applying_forgets_the_project_undo(qtbot, tiny_window: MainWindow) -> None:
    win = tiny_window
    from kaisetsu.io.project import clone_project

    other = clone_project(win.project)
    assert win._adopt_search_result(other)
    assert win._undo_project is not None
    win.project.vary("h0:bkg:*", "h0:Ni:scale")
    win.refine()
    qtbot.waitUntil(lambda: not win.is_running(), timeout=120_000)
    # 次の精密化のあとの Ctrl+Z は、その精密化の前の値に戻す(探索の前のプロジェクトには戻さない)
    assert win._undo_project is None and win._undo_values is not None
    win.undo_refine()
    assert win.project is other


def test_closing_while_running_stops_the_search(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    dlg = SearchDialog(tiny_window.project)
    qtbot.addWidget(dlg)
    dlg.jobs.setValue(1)
    dlg.show()
    dlg.run()
    assert dlg.is_running()
    dlg.reject()
    qtbot.waitUntil(lambda: not dlg.isVisible(), timeout=120_000)
    assert not dlg.is_running()


def test_search_action_is_blocked_while_refining(qtbot, tiny_window: MainWindow) -> None:
    win = tiny_window
    assert win.act_search.isEnabled()
    win._set_running(True)
    try:
        assert not win.act_search.isEnabled()
        win.run_search()  # 実行中は開かない(ダイアログを出さずに戻る)
    finally:
        win._set_running(False)
    assert win.act_search.isEnabled()


def test_applying_swaps_the_project_and_undo_swaps_back(
    qtbot, tiny_window: MainWindow, tmp_path: Path
) -> None:
    """反映は同じファイルのまま未保存にし、Ctrl+Z で反映の前、もう一度で反映のあとに戻る。"""
    from kaisetsu.io.project import clone_project

    win = tiny_window
    win.project_path = tmp_path / "main.kaisetsu.json"
    assert win.save_project() and not win.is_dirty()
    before = win.project
    other = clone_project(before)
    other.params["h0:Ni:scale"].value *= 2.0
    other.params.apply_all()
    assert win._adopt_search_result(other, None)
    assert win.project is other and win.is_dirty()
    assert win.project_path == tmp_path / "main.kaisetsu.json"
    assert win.param_model._params is other.params
    assert win.act_undo.isEnabled()
    win.undo_refine()
    assert win.project is before and win.param_model._params is before.params
    win.undo_refine()
    assert win.project is other
    # 設定を変えたあとは、前のプロジェクトには戻さない(足したハンプや変えた範囲が消えるため)
    win._forget_undo()
    assert win._undo_project is None and not win.act_undo.isEnabled()
    # 実行中は反映しない
    win._set_running(True)
    try:
        assert win._adopt_search_result(clone_project(other), None) is False
    finally:
        win._set_running(False)
    assert win.project is other


@pytest.mark.slow
def test_gui_and_cli_give_the_same_record(
    qtbot, tiny_window: MainWindow, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """同じプロジェクト・同じ条件なら、GUI と CLI で候補・採否・理由が同じ(時間の数字を除く)。"""
    from kaisetsu.cli import main

    win = tiny_window
    win.project.vary("h0:bkg:*", "h0:Ni:scale", "Ni:cell:a", "h0:inst:w")
    win.project.refine(max_cycles=10)
    win.project_path = tmp_path / "tiny.kaisetsu.json"
    assert win.save_project()
    rec = tmp_path / "cli_record.txt"
    args = ["search", str(win.project_path), "--initial", "current", "--jobs", "1"]
    assert main([*args, "--budget", "120", "--record", str(rec)]) == 0
    capsys.readouterr()
    dlg = SearchDialog(win.project)
    qtbot.addWidget(dlg)
    assert dlg.options().initial == "current"
    dlg.jobs.setValue(1)
    dlg.minutes.setValue(2)
    dlg.run()
    _wait(qtbot, dlg)
    assert dlg.result is not None, dlg.log.toPlainText()

    def no_times(text: str) -> str:
        return re.sub(r"[((][0-9.]+ 秒[))]|、[0-9]+ 秒", "", text)

    assert no_times(dlg.record_text()) == no_times(rec.read_text(encoding="utf-8"))
    assert len(dlg.result.steps) >= 1


def test_closing_does_not_depend_on_when_the_quit_request_arrives(
    qtbot, tiny_window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    """スレッドの終了待ちが、スレッドへの quit より先に走っても、スレッドが止まってから閉じる。

    quit をキュー経由でつないでいると、finished の 2 つの接続への配達の間に終了待ちまで進むことが
    あり、quit が届かないまま 10 秒待って、スレッドが動いたまま閉じていた(混んだ機械でまれに
    起きた)。終了待ちを finished の受け手の中でそのまま走らせて、その順番を作る。
    """
    from PySide6.QtCore import QTimer

    from kaisetsu.gui import search_dialog as module

    class Immediate(QTimer):
        @staticmethod
        def singleShot(_msec, fn):  # type: ignore[no-untyped-def]
            fn()

    monkeypatch.setattr(module, "QTimer", Immediate)
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    dlg = SearchDialog(tiny_window.project)
    qtbot.addWidget(dlg)
    dlg.jobs.setValue(1)
    dlg.show()
    dlg.run()
    assert dlg.is_running()
    thread = dlg._thread
    assert thread is not None
    waited: list[bool] = []
    original = thread.wait
    monkeypatch.setattr(thread, "wait", lambda msec: waited.append(original(msec)) or waited[-1])
    dlg.reject()
    qtbot.waitUntil(lambda: not dlg.isVisible(), timeout=120_000)
    assert waited == [True]  # 時間切れ(False)でなく、スレッドが止まって戻った
    assert not dlg.is_running()
