"""じっくり自動探索のダイアログ(ROADMAP Phase 8 段階 2)。

メインウィンドウのプロジェクトは書き換えない。実行のたびに独立なコピー(`clone_project`)を作って
その上で探索し、利用者が「結果をメインに反映」を押したときだけメインに渡す。試した手は 1 行ずつ表に
出し、採った手・採らなかった理由をそのまま読めるようにする。
"""

from __future__ import annotations

import dataclasses
import os
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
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
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.i18n import tr
from kaisetsu.gui.paths import last_dir, remember_dir
from kaisetsu.gui.settings import app_settings
from kaisetsu.io.project import clone_project
from kaisetsu.refine.project import Project
from kaisetsu.refine.search import (
    SearchCancelled,
    SearchResult,
    SearchStep,
    auto_search,
    default_jobs,
)

#: 時間の上限の既定 [分]
DEFAULT_MINUTES = 10
#: 採った手の行の背景(明るい配色でも暗い配色でも読めるように薄く重ねる)
ADOPTED_BRUSH = QBrush(QColor(70, 160, 90, 70))


@dataclasses.dataclass(frozen=True)
class SearchOptions:
    """ダイアログで選んだ探索の条件。"""

    initial: str
    """ "standard"(標準の手順から)か "current"(今の状態から)"""
    coordinates: bool
    adp: bool
    minutes: int
    jobs: int


class _SearchWorker(QObject):
    """`auto_search` を別スレッドで走らせる。

    Signals:
        progress(str): 経過の 1 行
        step(int, object): 表の行の番号と、試行の記録(`SearchStep` の写し)。採った試行は同じ番号で
            もう一度来る
        finished(bool, str, object): 成否、メッセージ、`SearchResult`。失敗と、初期精密化の途中での
            中止なら None。探索に入ってからの中止は成功の扱いで、そこまでの最良の結果を渡す
    """

    progress = Signal(str)
    step = Signal(int, object)
    finished = Signal(bool, str, object)

    def __init__(self, project: Project, options: SearchOptions) -> None:
        super().__init__()
        self.project = project
        self.options = options
        self._cancel = False
        self._steps: list[SearchStep] = []

    def cancel(self) -> None:
        self._cancel = True

    @property
    def cancelled(self) -> bool:
        return self._cancel

    def _on_step(self, step: SearchStep) -> None:
        for k in range(len(self._steps) - 1, -1, -1):
            if self._steps[k] is step:
                break
        else:
            self._steps.append(step)
            k = len(self._steps) - 1
        self.step.emit(k, dataclasses.replace(step))

    def run(self) -> None:
        o = self.options
        try:
            res = auto_search(
                self.project,
                initial=o.initial,
                recipe_options={"coordinates": o.coordinates, "adp": o.adp},
                time_budget=60.0 * o.minutes,
                jobs=o.jobs,
                progress=self.progress.emit,
                cancel=lambda: self._cancel,
                on_step=self._on_step,
            )
            self.finished.emit(True, res.stopped, res)
        except SearchCancelled as exc:
            self.finished.emit(False, str(exc), None)
        except Exception as exc:
            message = tr("エラー: {error}", error=exc) + "\n" + traceback.format_exc(limit=3)
            self.finished.emit(False, message, None)


class SearchDialog(QDialog):
    """じっくり自動探索の条件を選んで走らせ、試した手の表と結果を見る。

    Args:
        project: メインのプロジェクト(実行のたびにコピーして使う。書き換えない)
        apply: 「結果をメインに反映」で呼ぶ関数(探索したあとのプロジェクトと、探索の結果を
            渡す)。None ならそのボタンは出さない
    """

    COLUMNS = 6

    def __init__(
        self,
        project: Project,
        parent: QWidget | None = None,
        *,
        apply: Callable[[Project, SearchResult], bool | None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.source_project = project
        self.project: Project | None = None
        self.apply = apply
        self.result: SearchResult | None = None
        self._thread: QThread | None = None
        self._worker: _SearchWorker | None = None
        self._close_when_done = False
        #: 実行が終わった知らせ(`_done`)を受け取ったか
        self._ended = False
        self._started = 0.0
        self._limit = 0.0
        self.setWindowTitle(tr("じっくり自動探索"))
        self.resize(980, 660)
        layout = QVBoxLayout(self)
        intro = QLabel(
            tr(
                "選択配向・ピークの非対称・表面粗さ・背景の項などの候補を 1 つずつ実際に試し、"
                "残差が統計的に意味のあるだけ減ったものだけを採ります。試した手と、採った理由・"
                "採らなかった理由が下の表に残ります。\n"
                "メインウィンドウのプロジェクトは「結果をメインに反映」を押すまで変わりません。"
            )
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.initial = QComboBox()
        self.initial.addItem(tr("標準の手順から始める(全部固定に戻してやり直す)"), "standard")
        self.initial.addItem(
            tr("今の状態から続ける(「精密化」にチェックの入っている変数のまま)"), "current"
        )
        refined = bool(project.params.free()) and project.last_fit is not None
        self.initial.setCurrentIndex(1 if refined else 0)
        self.initial.setToolTip(
            tr(
                "すでに標準の手順やウィザードで精密化してあれば「今の状態から続ける」で足ります。"
                "まだ精密化していないときは「標準の手順から始める」を選びます"
            )
        )
        self.initial.currentIndexChanged.connect(self._sync_options)
        form.addRow(tr("始め方"), self.initial)
        row = QHBoxLayout()
        self.coords = QCheckBox(tr("原子座標を動かす"))
        self.coords.setChecked(True)
        self.adp = QCheckBox(tr("変位パラメータ(U)を動かす"))
        self.adp.setChecked(True)
        row.addWidget(self.coords)
        row.addWidget(self.adp)
        row.addStretch(1)
        form.addRow(tr("標準の手順"), row)
        settings = app_settings()
        self.minutes = QSpinBox()
        self.minutes.setRange(1, 600)
        self.minutes.setSuffix(tr(" 分"))
        self.minutes.setValue(_int_setting(settings.value("search/minutes"), DEFAULT_MINUTES))
        self.minutes.setToolTip(
            tr(
                "この時間が過ぎたら、試している途中の手はやめて、そこまでで最良の状態を結果にします"
                "(最初の精密化はこの時間では打ち切りません。「中止」は効きます)"
            )
        )
        self.jobs = QSpinBox()
        self.jobs.setRange(1, max(1, os.cpu_count() or 1))
        self.jobs.setValue(
            min(self.jobs.maximum(), _int_setting(settings.value("search/jobs"), default_jobs()))
        )
        self.jobs.setToolTip(
            tr(
                "候補を別々のプロセスで同時に試す数です。多いほど速く終わりますが、1 つあたり"
                " 200 MB ほどのメモリを使います。1 にすると順に試します。結果は変わりません"
            )
        )
        limits = QHBoxLayout()
        limits.addWidget(self.minutes)
        limits.addSpacing(16)
        limits.addWidget(QLabel(tr("同時に試す数")))
        limits.addWidget(self.jobs)
        limits.addStretch(1)
        form.addRow(tr("時間の上限"), limits)
        layout.addLayout(form)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton(tr("実行"))
        self.run_btn.clicked.connect(self.run)
        self.cancel_btn = QPushButton(tr("中止"))
        self.cancel_btn.setToolTip(
            tr("いま試している手をやめて、そこまでで最良の状態を結果にします")
        )
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        run_row.addWidget(self.run_btn, 1)
        run_row.addWidget(self.cancel_btn)
        layout.addLayout(run_row)
        self.status = QLabel("")
        # 長い文で窓の幅を押し広げない(入りきらない分は省略し、全文はツールチップに出す)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.status)

        self.table = QTableWidget(0, self.COLUMNS)
        self.table.setHorizontalHeaderLabels(
            [tr("回"), tr("試した手"), "Rwp %", tr("変数の増減"), tr("判定"), tr("理由と説明")]
        )
        header = self.table.horizontalHeaderItem(4)
        if header is not None:
            header.setToolTip(
                tr(
                    "採用: この回で採った手。通過: 基準は満たしたが、同じ回にもっと良い手が"
                    "あった。不採用: 改善が基準に届かないか、物理的にあり得ない値が出た"
                )
            )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        # 理由と説明は長いので、列の幅で折り返して全部読めるようにする
        self.table.setWordWrap(True)
        self.table.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 56)
        self.table.setColumnWidth(1, 230)
        self.table.setColumnWidth(2, 120)
        self.table.setColumnWidth(3, 90)
        self.table.setColumnWidth(4, 70)
        self.table.horizontalHeader().sectionResized.connect(self._rewrap)
        layout.addWidget(self.table, 2)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        layout.addWidget(self.log, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.save_btn = buttons.addButton(tr("記録を保存…"), QDialogButtonBox.ButtonRole.ActionRole)
        self.save_btn.setToolTip(tr("試した手の表と結果のまとめをテキストファイルに書き出します"))
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_record)
        self.apply_btn = buttons.addButton(
            tr("結果をメインに反映"), QDialogButtonBox.ButtonRole.ActionRole
        )
        self.apply_btn.setToolTip(
            tr(
                "探索したあとの状態をメインウィンドウのプロジェクトにします"
                "(「直前の精密化の前に戻す」で探索の前に戻せます)"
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
        self._last_line = ""
        self._n_steps = 0
        self._n_adopted = 0
        self._sync_options()

    # ------------------------------------------------------------------
    def options(self) -> SearchOptions:
        return SearchOptions(
            initial=str(self.initial.currentData()),
            coordinates=self.coords.isChecked(),
            adp=self.adp.isChecked(),
            minutes=int(self.minutes.value()),
            jobs=int(self.jobs.value()),
        )

    def _sync_options(self) -> None:
        standard = self.initial.currentData() == "standard"
        self.coords.setEnabled(standard)
        self.adp.setEnabled(standard)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def run(self) -> None:
        if self.is_running():
            return
        o = self.options()
        if o.initial == "current" and not self.source_project.params.free():
            self.log.appendPlainText(
                tr(
                    "「精密化」にチェックの入ったパラメータがありません"
                    "(「標準の手順から始める」を選んでください)"
                )
            )
            return
        settings = app_settings()
        settings.setValue("search/minutes", o.minutes)
        settings.setValue("search/jobs", o.jobs)
        self.project = clone_project(self.source_project)
        self.result = None
        self._n_steps = 0
        self._n_adopted = 0
        self.table.setRowCount(0)
        self.log.clear()
        self._worker = _SearchWorker(self.project, o)
        self._thread = QThread(self)
        self._ended = False
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.step.connect(self._on_step)
        self._worker.finished.connect(self._done)
        # quit はワーカーのスレッドから直接呼ぶ。キュー経由だと、閉じるときの wait() が quit の届く前に
        # 始まることがあり、スレッドが終わらないまま 10 秒待って時間切れになる(格子定数のダイアログと同じ)
        self._worker.finished.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self._set_running(True)
        self._started = time.monotonic()
        self._limit = 60.0 * o.minutes
        self._last_line = tr("始めています…")
        self._show_elapsed()
        self._timer.start()
        self._thread.start()

    def _set_running(self, flag: bool) -> None:
        for w in (self.run_btn, self.initial, self.minutes, self.jobs):
            w.setEnabled(not flag)
        if flag:
            self.coords.setEnabled(False)
            self.adp.setEnabled(False)
            self.save_btn.setEnabled(False)
            self.apply_btn.setEnabled(False)
        else:
            self._sync_options()
        self.cancel_btn.setEnabled(flag)

    def cancel(self) -> None:
        """中止を要求する(いまの反復が終わると止まる)。"""
        if self._worker is None or not self.is_running():
            return
        if not self._worker.cancelled:
            self._worker.cancel()
            self.log.appendPlainText(tr("中止を要求しました"))
        self.cancel_btn.setEnabled(False)

    def _on_progress(self, line: str) -> None:
        self.log.appendPlainText(line)
        # 試行 1 回ごとの行(「[採用] …」など)は表に出ているので、状況の行には区切りの文だけ出す
        if not line.startswith("["):
            self._last_line = line
        self._show_elapsed()

    def _set_status(self, text: str) -> None:
        """状況の行。入りきらないときは右を省略し、全文をツールチップに出す。"""
        first = text.splitlines()[0] if text else ""
        width = max(self.status.width(), 200)
        shown = self.status.fontMetrics().elidedText(first, Qt.TextElideMode.ElideRight, width)
        self.status.setText(shown)
        self.status.setToolTip(text if shown != first or "\n" in text else "")

    def _rewrap(self, *_args: object) -> None:
        self.table.resizeRowsToContents()

    def _show_elapsed(self) -> None:
        elapsed = time.monotonic() - self._started
        self._set_status(
            tr(
                "経過 {elapsed} / 上限 {limit}  試した手 {n} 個(採用 {adopted} 個)  {line}",
                elapsed=_clock(elapsed),
                limit=_clock(self._limit),
                n=self._n_steps,
                adopted=self._n_adopted,
                line=self._last_line,
            )
        )

    def _on_step(self, row: int, step: object) -> None:
        if not isinstance(step, SearchStep):
            return
        if row >= self.table.rowCount():
            self.table.setRowCount(row + 1)
        for col, text in enumerate(step_cells(step)):
            item = QTableWidgetItem(text)
            if col in (0, 3):
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if col == 1 and step.move.reason:
                item.setToolTip(tr("試した理由: {reason}", reason=step.move.reason))
            elif col == 5:
                item.setToolTip(text)
            if step.adopted:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setBackground(ADOPTED_BRUSH)
            self.table.setItem(row, col, item)
        self.table.resizeRowToContents(row)
        if step.adopted:
            self._n_adopted += 1
        else:
            self._n_steps = max(self._n_steps, row + 1)
            self.table.scrollToBottom()

    def _done(self, ok: bool, message: str, result: object) -> None:
        self._ended = True
        self._timer.stop()
        self._set_running(False)
        if self._close_when_done:
            QTimer.singleShot(0, self._finish_close)
        if not ok or not isinstance(result, SearchResult):
            self.log.appendPlainText(message)
            self._set_status(message)
            return
        self.result = result
        self.log.appendPlainText("")
        self.log.appendPlainText(result.summary())
        self._set_status(
            tr(
                "{stopped}: Rwp {initial:.2f}% → {final:.2f}%、採った手 {n} 個、{seconds:.0f} 秒",
                stopped=result.stopped,
                initial=100 * result.initial.rwp,
                final=100 * result.final.rwp,
                n=len(result.adopted),
                seconds=result.seconds,
            )
        )
        self.save_btn.setEnabled(True)
        self.apply_btn.setEnabled(self.apply is not None)

    def apply_to_main(self) -> None:
        """探索したあとの状態(精密化済みのコピー)をメインウィンドウに渡す。"""
        if self.apply is None or self.result is None or self.project is None or self.is_running():
            return
        # 複製を渡す(そのまま渡すと、このダイアログの作業用コピーがメインのプロジェクトそのものになる)
        adopted = clone_project(self.project)
        if self.apply(adopted, self.result) is False:
            self.log.appendPlainText(tr("メインウィンドウには反映しませんでした(精密化の実行中)"))
            return
        self.source_project = adopted  # もう一度実行したら、反映した結果から始める
        self.log.appendPlainText(tr("メインウィンドウに反映しました"))
        self.apply_btn.setEnabled(False)

    def record_text(self) -> str:
        """条件、結果のまとめ、試した手の全部(「記録を保存」で書き出す文)。"""
        return "" if self.result is None else self.result.record()

    def save_record(self) -> None:
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("記録を保存"), last_dir(), tr("テキスト (*.txt)")
        )
        if not path:
            return
        try:
            Path(path).write_text(self.record_text(), encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(
                self, self.windowTitle(), tr("保存できませんでした: {error}", error=exc)
            )
            return
        remember_dir(path)
        self.log.appendPlainText(tr("保存しました: {name}", name=Path(path).name))

    def reject(self) -> None:
        """閉じる・Esc・×。実行中なら中止を要求し、ワーカーが終わってから閉じる。"""
        if self.is_running():
            if self._worker is not None and not self._worker.cancelled:
                ans = QMessageBox.question(
                    self, self.windowTitle(), tr("自動探索の実行中です。中止して閉じますか?")
                )
                if ans != QMessageBox.StandardButton.Yes:
                    return
                if self._ended:
                    # 確かめているあいだに終わった。終わりの知らせはもう来ないので、ここで閉じる
                    self._finish_close()
                    return
                self.cancel()
            self._close_when_done = True
            self.log.appendPlainText(tr("中止を待っています…"))
            return
        super().reject()

    def _finish_close(self) -> None:
        if self._thread is not None:
            self._thread.wait(10000)
        super().reject()


def step_cells(step: SearchStep) -> list[str]:
    """試行 1 回の、表の 1 行分の文字列(回、手、Rwp、変数、判定、理由と説明)。"""
    if step.rwp_after == step.rwp_after:  # NaN でない
        rwp = f"{100 * step.rwp_before:.2f} → {100 * step.rwp_after:.2f}"
    else:
        rwp = f"{100 * step.rwp_before:.2f} → —"
    verdict = tr("採用") if step.adopted else tr("通過") if step.accepted else tr("不採用")
    return [
        str(step.round + 1),
        step.move.title,
        rwp,
        f"{step.n_free_after - step.n_free_before:+d}",
        verdict,
        step.reason_text(),
    ]


def _clock(seconds: float) -> str:
    s = max(0, int(seconds))
    return f"{s // 60}:{s % 60:02d}"


def _int_setting(value: object, default: int) -> int:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


__all__ = ["SearchDialog", "SearchOptions", "step_cells"]
