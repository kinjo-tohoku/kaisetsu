"""結果の確かさの点検のダイアログ(`kaisetsu.refine.search.reliability`)。

初期値を変えた解き直しと、補正モデルを変えた解き直しを走らせ、まとめの文と 3 つの表(解き直しの
結果、補正モデルごとの結果、構造の値の動き)を出す。メインウィンドウのプロジェクトは書き換えない。
初期値を変えた解き直しで今より良い解が見つかったときだけ、それをメインに反映できる。
"""

from __future__ import annotations

import os
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.i18n import tr
from kaisetsu.gui.paths import last_dir, remember_dir
from kaisetsu.gui.settings import app_settings
from kaisetsu.io.project import clone_project
from kaisetsu.refine.project import Project
from kaisetsu.refine.search import CheckCancelled, StabilityResult, default_jobs, stability_check
from kaisetsu.refine.search.reliability import DEFAULT_STARTS, PERTURB_SIGMA, Spread

#: 表の列の幅の上限 [px](最後の列は残りの幅に伸びる)
MAX_COLUMN_WIDTH = 260


class _CheckWorker(QObject):
    """`stability_check` を別スレッドで走らせる。

    Signals:
        progress(str): 経過の 1 行
        finished(bool, str, object): 成否、メッセージ、`StabilityResult`(失敗・中止なら None)
    """

    progress = Signal(str)
    finished = Signal(bool, str, object)

    def __init__(
        self, project: Project, starts: int, scale: float, models: bool, jobs: int
    ) -> None:
        super().__init__()
        self.project = project
        self.starts = starts
        self.scale = scale
        self.models = models
        self.jobs = jobs
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        try:
            res = stability_check(
                self.project,
                starts=self.starts,
                scale=self.scale,
                models=self.models,
                jobs=self.jobs,
                progress=self.progress.emit,
                cancel=lambda: self._cancel,
            )
            self.finished.emit(True, "", res)
        except (CheckCancelled, ValueError) as exc:
            self.finished.emit(False, str(exc), None)
        except Exception as exc:
            message = tr("エラー: {error}", error=exc) + "\n" + traceback.format_exc(limit=3)
            self.finished.emit(False, message, None)


def _table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    t.horizontalHeader().setStretchLastSection(True)
    t.setWordWrap(True)
    return t


def _fill(table: QTableWidget, rows: list[list[str]], right: tuple[int, ...] = ()) -> None:
    table.setRowCount(len(rows))
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            item = QTableWidgetItem(text)
            if c in right:
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            item.setToolTip(text)
            table.setItem(r, c, item)
    table.resizeColumnsToContents()
    # 長い文の列が幅を取りすぎて、右の列が隠れないようにする(入りきらない分は折り返す)
    for c in range(table.columnCount() - 1):
        if table.columnWidth(c) > MAX_COLUMN_WIDTH:
            table.setColumnWidth(c, MAX_COLUMN_WIDTH)
    table.resizeRowsToContents()


def spread_row(s: Spread) -> list[str]:
    """値の動きの表の 1 行(名前、値、esd、最小、最大、動き / esd、いちばん動いたモデル)。"""
    ratio = s.ratio
    return [
        s.name,
        f"{s.value:.6g}",
        "" if s.esd is None else f"{s.esd:.2g}",
        f"{s.low:.6g}",
        f"{s.high:.6g}",
        "" if ratio is None else f"{ratio:.1f}",
        s.where,
    ]


class StabilityDialog(QDialog):
    """結果の確かさの点検を走らせて、まとめと表を見る。

    Args:
        project: メインのプロジェクト(実行のたびにコピーして使う。書き換えない)。より良い解を反映した
            あとは、反映したものに替える
        apply: 今より良い解が見つかったときに「より良い解をメインに反映」で呼ぶ関数。None なら
            そのボタンは出さない
    """

    def __init__(
        self,
        project: Project,
        parent: QWidget | None = None,
        *,
        apply: Callable[[Project], bool | None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.source_project = project
        self.apply = apply
        self.result: StabilityResult | None = None
        self._thread: QThread | None = None
        self._worker: _CheckWorker | None = None
        self._close_when_done = False
        self._started = 0.0
        self._last_line = ""
        self.setWindowTitle(tr("結果の確かさを調べる"))
        self.resize(980, 660)
        layout = QVBoxLayout(self)
        intro = QLabel(
            tr(
                "いまの精密化の結果を、2 通りに解き直して確かめます。\n"
                "・初期値を変えた解き直し: 動かしている量を全部、乱数で少しずらしてから精密化し直し、"
                "同じ答えに戻るかを見ます。\n"
                "・補正モデルを変えた解き直し: 使っている補正(選択配向、表面粗さなど)を 1 つやめた"
                "場合と、使っていない補正を 1 つ足した場合に、構造の値がどれだけ動くかを見ます。\n"
                "メインウィンドウのプロジェクトは変わりません。"
            )
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        row = QHBoxLayout()
        self.starts = QSpinBox()
        self.starts.setRange(0, 50)
        self.starts.setValue(DEFAULT_STARTS)
        self.starts.setSuffix(tr(" 回"))
        self.starts.setToolTip(tr("初期値を変えて解き直す回数(0 にすると、補正モデルだけ変えます)"))
        row.addWidget(self.starts)
        row.addSpacing(16)
        row.addWidget(QLabel(tr("ずらす幅(esd の何倍か)")))
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0.5, 20.0)
        self.scale.setSingleStep(0.5)
        self.scale.setDecimals(1)
        self.scale.setValue(PERTURB_SIGMA)
        self.scale.setToolTip(
            tr(
                "動かしている量を、それぞれの esd のこの倍の幅の乱数でずらします。大きくするほど"
                "遠くから解き直すことになり、別の解に落ちやすくなります"
            )
        )
        row.addWidget(self.scale)
        row.addStretch(1)
        form.addRow(tr("初期値を変えた解き直し"), row)
        row2 = QHBoxLayout()
        self.models = QCheckBox(tr("補正モデルを変えた解き直しもする"))
        self.models.setChecked(True)
        row2.addWidget(self.models)
        row2.addSpacing(16)
        row2.addWidget(QLabel(tr("同時に試す数")))
        self.jobs = QSpinBox()
        self.jobs.setRange(1, max(1, os.cpu_count() or 1))
        self.jobs.setValue(
            min(
                self.jobs.maximum(),
                _int_setting(app_settings().value("search/jobs"), default_jobs()),
            )
        )
        self.jobs.setToolTip(
            tr(
                "解き直しを別々のプロセスで同時に走らせる数です。"
                "1 にすると順に進めます。結果は変わりません"
            )
        )
        row2.addWidget(self.jobs)
        row2.addStretch(1)
        form.addRow("", row2)
        layout.addLayout(form)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton(tr("実行"))
        self.run_btn.clicked.connect(self.run)
        self.cancel_btn = QPushButton(tr("中止"))
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        run_row.addWidget(self.run_btn, 1)
        run_row.addWidget(self.cancel_btn)
        layout.addLayout(run_row)
        self.status = QLabel("")
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.status)

        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        layout.addWidget(self.text, 2)
        self.tabs = QTabWidget()
        self.start_table = _table([tr("回"), tr("結果"), "Rwp %", tr("残差の増減 %")])
        self.model_table = _table(
            [
                tr("補正モデル"),
                tr("変数の増減"),
                "Rwp %",
                tr("残差の増減 %"),
                tr("結果"),
                tr("いちばん動いた値"),
            ]
        )
        self.spread_table = _table(
            [
                tr("値"),
                tr("今の値"),
                "esd",
                tr("最小"),
                tr("最大"),
                tr("動き / esd"),
                tr("いちばん動いたモデル"),
            ]
        )
        self.tabs.addTab(self.start_table, tr("初期値を変えた解き直し"))
        self.tabs.addTab(self.model_table, tr("補正モデルを変えた解き直し"))
        self.tabs.addTab(self.spread_table, tr("補正モデルによる値の動き"))
        layout.addWidget(self.tabs, 3)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.save_btn = buttons.addButton(tr("記録を保存…"), QDialogButtonBox.ButtonRole.ActionRole)
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_record)
        self.apply_btn = buttons.addButton(
            tr("より良い解をメインに反映"), QDialogButtonBox.ButtonRole.ActionRole
        )
        self.apply_btn.setToolTip(
            tr(
                "初期値を変えた解き直しで、今より残差の小さい解が見つかったときに使えます"
                "(「直前の精密化の前に戻す」で元に戻せます)"
            )
        )
        self.apply_btn.setEnabled(False)
        self.apply_btn.setVisible(apply is not None)
        self.apply_btn.clicked.connect(self.apply_to_main)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._show_elapsed)
        if not project.params.free():
            self.run_btn.setEnabled(False)
            self.text.setPlainText(
                tr("精密化にチェックの入ったパラメータがありません(先に精密化してください)")
            )

    # ------------------------------------------------------------------
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def run(self) -> None:
        if self.is_running():
            return
        self.result = None
        self.text.clear()
        for t in (self.start_table, self.model_table, self.spread_table):
            t.setRowCount(0)
        self.save_btn.setEnabled(False)
        self.apply_btn.setEnabled(False)
        self._worker = _CheckWorker(
            clone_project(self.source_project),
            int(self.starts.value()),
            float(self.scale.value()),
            self.models.isChecked(),
            int(self.jobs.value()),
        )
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._done)
        # quit はワーカーのスレッドから直接呼ぶ。キュー経由だと、閉じるときの wait() が quit の届く前に
        # 始まることがあり、スレッドが終わらないまま 10 秒待って時間切れになる(格子定数のダイアログと同じ)
        self._worker.finished.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self._set_running(True)
        self._started = time.monotonic()
        self._last_line = tr("始めています…")
        self._show_elapsed()
        self._timer.start()
        self._thread.start()

    def _set_running(self, flag: bool) -> None:
        for w in (self.run_btn, self.starts, self.scale, self.models, self.jobs):
            w.setEnabled(not flag)
        self.cancel_btn.setEnabled(flag)

    def cancel(self) -> None:
        if self._worker is None or not self.is_running():
            return
        self._worker.cancel()
        self.cancel_btn.setEnabled(False)

    def _on_progress(self, line: str) -> None:
        self._last_line = line
        self._show_elapsed()

    def _show_elapsed(self) -> None:
        s = max(0, int(time.monotonic() - self._started))
        self._set_status(
            tr("経過 {elapsed}  {line}", elapsed=f"{s // 60}:{s % 60:02d}", line=self._last_line)
        )

    def _set_status(self, text: str) -> None:
        first = text.splitlines()[0] if text else ""
        width = max(self.status.width(), 200)
        self.status.setText(
            self.status.fontMetrics().elidedText(first, Qt.TextElideMode.ElideRight, width)
        )

    def _done(self, ok: bool, message: str, result: object) -> None:
        self._timer.stop()
        self._set_running(False)
        if self._close_when_done:
            QTimer.singleShot(0, self._finish_close)
        if not ok or not isinstance(result, StabilityResult):
            self.text.setPlainText(message)
            self._set_status(message)
            return
        self.result = result
        self.text.setPlainText(result.summary())
        _fill(
            self.start_table,
            [
                [
                    str(s.index),
                    s.status_text() + (f"({s.message})" if s.message else ""),
                    "" if s.status == "failed" else f"{100 * s.rwp:.3f}",
                    "" if s.status == "failed" else f"{100 * s.increase:+.3f}",
                ]
                for s in result.starts
            ],
            right=(0, 2, 3),
        )
        _fill(
            self.model_table,
            [
                [
                    m.title,
                    "" if m.status == "failed" else f"{m.delta_free:+d}",
                    "" if m.status == "failed" else f"{100 * m.rwp:.3f}",
                    "" if m.status == "failed" else f"{100 * m.increase:+.2f}",
                    m.status_text(),
                    "" if m.moved is None or m.status == "failed" else m.moved.change_text(),
                ]
                for m in result.models
            ],
            right=(1, 2, 3),
        )
        _fill(
            self.spread_table, [spread_row(s) for s in result.model_spread], right=(1, 2, 3, 4, 5)
        )
        self._set_status(tr("{seconds:.0f} 秒で終わりました", seconds=result.seconds))
        self.save_btn.setEnabled(True)
        self.apply_btn.setEnabled(self.apply is not None and result.better is not None)

    def apply_to_main(self) -> None:
        """初期値を変えた解き直しで見つかった、今より良い解をメインウィンドウに渡す。"""
        if self.apply is None or self.result is None or self.result.better is None:
            return
        if self.is_running():
            return
        adopted = clone_project(self.result.better)
        if self.apply(adopted) is False:
            self._set_status(tr("メインウィンドウには反映しませんでした(精密化の実行中)"))
            return
        self.source_project = adopted  # もう一度実行したら、反映した解を調べる
        self._set_status(tr("メインウィンドウに反映しました"))
        self.apply_btn.setEnabled(False)

    def save_record(self) -> None:
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("記録を保存"), last_dir(), tr("テキスト (*.txt)")
        )
        if not path:
            return
        try:
            Path(path).write_text(self.result.record(), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(
                self, self.windowTitle(), tr("保存できませんでした: {error}", error=exc)
            )
            return
        remember_dir(path)
        self._set_status(tr("保存しました: {name}", name=Path(path).name))

    def reject(self) -> None:
        """閉じる・Esc・×。実行中なら中止を要求し、ワーカーが終わってから閉じる。"""
        if self.is_running():
            self.cancel()
            self._close_when_done = True
            self._set_status(tr("中止を待っています…"))
            return
        super().reject()

    def _finish_close(self) -> None:
        if self._thread is not None:
            self._thread.wait(10000)
        super().reject()


def _int_setting(value: object, default: int) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


__all__ = ["StabilityDialog", "spread_row"]
