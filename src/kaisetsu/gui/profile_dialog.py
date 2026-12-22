"""値を固定して残りを精密化し直す走査のダイアログ(`kaisetsu.refine.profile_scan`)。

パラメータを 1 つ選んで走らせると、固定した値ごとの残差の増え方を図に出し、「残差がほとんど
変わらない範囲」を esd と並べて示す。メインウィンドウのプロジェクトは書き換えない(走査は複製の
上で行い、結果は図と文だけ)。
"""

from __future__ import annotations

import os
import time
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.i18n import tr
from kaisetsu.gui.paths import last_dir, remember_dir
from kaisetsu.gui.settings import app_settings
from kaisetsu.io.project import clone_project
from kaisetsu.refine.profile_scan import (
    DEFAULT_POINTS,
    ProfilePoint,
    ProfileScanResult,
    ScanCancelled,
    default_span,
    profile_scan,
)
from kaisetsu.refine.project import Project
from kaisetsu.refine.search import default_jobs


def scannable_names(project: Project) -> tuple[list[str], list[str]]:
    """走査できるパラメータの名前(動かしている量, 固定してある量)。

    対称性で決まっている量と、他のパラメータに拘束されている量は除く。背景の項とハンプは、値の
    範囲を知っても使い道が無いので、固定してあるものは出さない。
    """
    free: list[str] = []
    fixed: list[str] = []
    for p in project.params:
        if p.locked or p.tie is not None:
            continue
        if p.vary:
            free.append(p.name)
        elif ":bkg:" not in p.name and ":hump" not in p.name:
            fixed.append(p.name)
    return free, fixed


class _ScanWorker(QObject):
    """`profile_scan` を別スレッドで走らせる。

    Signals:
        progress(str): 経過の 1 行
        point(object): 1 点の結果(`ProfilePoint`)
        finished(bool, str, object): 成否、メッセージ、`ProfileScanResult`(失敗・中止なら None)
    """

    progress = Signal(str)
    point = Signal(object)
    finished = Signal(bool, str, object)

    def __init__(
        self, project: Project, name: str, span: float | None, n_points: int, jobs: int
    ) -> None:
        super().__init__()
        self.project = project
        self.name = name
        self.span = span
        self.n_points = n_points
        self.jobs = jobs
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @property
    def cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:
        try:
            res = profile_scan(
                self.project,
                self.name,
                span=self.span,
                n_points=self.n_points,
                jobs=self.jobs,
                progress=self.progress.emit,
                cancel=lambda: self._cancel,
                on_point=self.point.emit,
            )
            self.finished.emit(True, "", res)
        except ScanCancelled as exc:
            self.finished.emit(False, str(exc), None)
        except ValueError as exc:
            self.finished.emit(False, str(exc), None)
        except Exception as exc:
            message = tr("エラー: {error}", error=exc) + "\n" + traceback.format_exc(limit=3)
            self.finished.emit(False, message, None)


class ProfileScanDialog(QDialog):
    """パラメータを選んで、値を固定した走査を走らせ、残差の増え方の図と範囲を見る。

    Args:
        project: メインのプロジェクト(実行のたびにコピーして使う。書き換えない)
        name: 最初に選んでおくパラメータ(表で選ばれていたもの)
    """

    def __init__(
        self, project: Project, parent: QWidget | None = None, *, name: str | None = None
    ) -> None:
        super().__init__(parent)
        self.source_project = project
        self.result: ProfileScanResult | None = None
        self._thread: QThread | None = None
        self._worker: _ScanWorker | None = None
        self._close_when_done = False
        self._points: list[ProfilePoint] = []
        self._started = 0.0
        self.setWindowTitle(tr("値を固定して決まり具合を調べる"))
        self.resize(900, 640)
        layout = QVBoxLayout(self)
        intro = QLabel(
            tr(
                "パラメータを 1 つ選ぶと、その値をいくつかの値に固定して残りを精密化し直し、"
                "残差がどれだけ増えるかを調べます。残差がほとんど変わらない範囲が、そのデータで"
                "その量が決まっている範囲です(esd は谷が放物線で残差が独立だと仮定した幅なので、"
                "実際より狭く出ることがあります)。\n"
                "メインウィンドウのプロジェクトは変わりません。"
            )
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        form = QFormLayout()
        self.param = QComboBox()
        free, fixed = scannable_names(project)
        for n in free:
            self.param.addItem(self._item_text(n), n)
        if free and fixed:
            self.param.insertSeparator(self.param.count())
        for n in fixed:
            self.param.addItem(tr("{name}(固定してある)", name=self._item_text(n)), n)
        if name is not None:
            k = self.param.findData(name)
            if k >= 0:
                self.param.setCurrentIndex(k)
        self.param.setToolTip(
            tr(
                "動かしている量のほか、固定してある量も選べます(占有率を 1 に固定してあるサイトで、"
                "どこまで動かしても合うかを見る、など)。対称性で決まっている量と、他の量に拘束"
                "されている量は選べません"
            )
        )
        self.param.currentIndexChanged.connect(self._show_default_span)
        form.addRow(tr("パラメータ"), self.param)
        row = QHBoxLayout()
        self.span = QLineEdit()
        self.span.setMaximumWidth(140)
        self.span.setToolTip(
            tr(
                "今の値からこの幅だけ上下に振ります。空のままなら自動(esd の 8 倍。esd が無ければ"
                "値の 5%)で、端まで残差が増えなければ自動で広げます"
            )
        )
        row.addWidget(self.span)
        row.addSpacing(16)
        row.addWidget(QLabel(tr("点の数")))
        self.n_points = QSpinBox()
        self.n_points.setRange(5, 41)
        self.n_points.setSingleStep(2)
        self.n_points.setValue(DEFAULT_POINTS)
        row.addWidget(self.n_points)
        row.addSpacing(16)
        row.addWidget(QLabel(tr("同時に試す数")))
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
                "固定した値ごとの精密化を別々のプロセスで同時に走らせる数です。"
                "1 にすると順に進めます。結果は変わりません"
            )
        )
        row.addWidget(self.jobs)
        row.addStretch(1)
        form.addRow(tr("振る幅(±)"), row)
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

        self.plot = pg.PlotWidget()
        self.plot.setLabel("left", tr("残差の増加 (%)"))
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        # 軸の数字はパラメータの値そのまま(「×0.001」のような自動の桁の付け替えをしない)
        for side in ("bottom", "left"):
            self.plot.getAxis(side).enableAutoSIPrefix(False)
        self._curve = self.plot.plot(
            [], [], pen=pg.mkPen("#1f77b4", width=1.5), symbol="o", symbolSize=7,
            symbolBrush="#1f77b4",
        )  # fmt: skip
        self._marks: list[pg.GraphicsObject] = []
        layout.addWidget(self.plot, 3)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        layout.addWidget(self.text, 2)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.save_btn = buttons.addButton(tr("CSV に保存…"), QDialogButtonBox.ButtonRole.ActionRole)
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_csv)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._show_elapsed)
        self._last_line = ""
        if self.param.count() == 0:
            self.run_btn.setEnabled(False)
            self.text.setPlainText(tr("走査できるパラメータがありません(先に精密化してください)"))
        self._show_default_span()

    # ------------------------------------------------------------------
    def _item_text(self, name: str) -> str:
        p = self.source_project.params[name]
        unit = f" {p.unit}" if p.unit else ""
        if p.vary and p.esd:
            return f"{name}  ({p.value:.6g} ± {p.esd:.2g}{unit})"
        return f"{name}  ({p.value:.6g}{unit})"

    def current_name(self) -> str | None:
        data = self.param.currentData()
        return str(data) if data else None

    def _show_default_span(self) -> None:
        name = self.current_name()
        if name is None:
            return
        p = self.source_project.params[name]
        auto = default_span(float(p.value), float(p.esd) if p.vary and p.esd else None)
        self.span.setPlaceholderText(tr("自動({span:.3g})", span=auto))
        unit = f" ({p.unit})" if p.unit else ""
        self.plot.setLabel("bottom", f"{name}{unit}")

    def span_value(self) -> float | None:
        """入力された幅(空なら None = 自動)。数でなければ ValueError。"""
        text = self.span.text().strip()
        if not text:
            return None
        value = float(text)
        if not (value > 0.0 and np.isfinite(value)):
            raise ValueError(text)
        return value

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def run(self) -> None:
        name = self.current_name()
        if name is None or self.is_running():
            return
        try:
            span = self.span_value()
        except ValueError:
            self.text.setPlainText(tr("振る幅は正の数で入れてください(空なら自動)"))
            return
        self.result = None
        self._points = []
        self._clear_marks()
        self._curve.setData([], [])
        self.text.clear()
        self.save_btn.setEnabled(False)
        self._worker = _ScanWorker(
            clone_project(self.source_project), name, span, int(self.n_points.value()),
            int(self.jobs.value()),
        )  # fmt: skip
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_progress)
        self._worker.point.connect(self._on_point)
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
        for w in (self.run_btn, self.param, self.span, self.n_points, self.jobs):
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
            tr(
                "経過 {elapsed}  {n} 点  {line}",
                elapsed=f"{s // 60}:{s % 60:02d}",
                n=len(self._points),
                line=self._last_line,
            )
        )

    def _set_status(self, text: str) -> None:
        first = text.splitlines()[0] if text else ""
        width = max(self.status.width(), 200)
        self.status.setText(
            self.status.fontMetrics().elidedText(first, Qt.TextElideMode.ElideRight, width)
        )

    def _on_point(self, point: object) -> None:
        if isinstance(point, ProfilePoint):
            self._points.append(point)
            self._draw_points(self._points)

    def _draw_points(self, points: list[ProfilePoint]) -> None:
        good = sorted((p for p in points if p.ok), key=lambda p: p.value)
        if not good:
            self._curve.setData([], [])
            return
        s_min = min(p.ssq for p in good)
        x = np.array([p.value for p in good])
        y = np.array([100.0 * (p.ssq - s_min) / s_min for p in good])
        self._curve.setData(x, y)

    def _clear_marks(self) -> None:
        for m in self._marks:
            self.plot.removeItem(m)
        self._marks.clear()

    def _draw_marks(self, res: ProfileScanResult) -> None:
        """基準の線(1σ 相当、有意水準 1%)、走査の前の値、値 ± esd の帯。"""
        self._clear_marks()
        dash = Qt.PenStyle.DashLine
        for need, color, label in (
            (res.need_sigma, "#2ca02c", tr("1σ 相当")),
            (res.need_wide, "#d62728", tr("有意水準 1%")),
        ):
            line = pg.InfiniteLine(
                pos=100.0 * need, angle=0, pen=pg.mkPen(color, style=dash),
                label=label, labelOpts={"position": 0.3, "color": color},
            )  # fmt: skip
            self.plot.addItem(line)
            self._marks.append(line)
        start = pg.InfiniteLine(pos=res.start_value, angle=90, pen=pg.mkPen("#888", style=dash))
        self.plot.addItem(start)
        self._marks.append(start)
        if res.esd:
            band = pg.LinearRegionItem(
                values=(res.start_value - res.esd, res.start_value + res.esd),
                brush=pg.mkBrush(31, 119, 180, 40), pen=pg.mkPen(None), movable=False,
            )  # fmt: skip
            band.setZValue(-10)
            self.plot.addItem(band)
            self._marks.append(band)
        # 縦の範囲: 有意水準 1% の線が見えるところまで(遠い点の大きな増加で潰れないように)
        good = res.good
        top = 100.0 * max(
            3.0 * res.need_wide, min(max(res.increase(p) for p in good), 8.0 * res.need_wide)
        )
        self.plot.setYRange(0.0, top, padding=0.05)
        self.plot.setXRange(good[0].value, good[-1].value, padding=0.04)

    def _done(self, ok: bool, message: str, result: object) -> None:
        self._timer.stop()
        self._set_running(False)
        if self._close_when_done:
            QTimer.singleShot(0, self._finish_close)
        if not ok or not isinstance(result, ProfileScanResult):
            self.text.setPlainText(message)
            self._set_status(message)
            return
        self.result = result
        self._points = list(result.points)
        self._draw_points(self._points)
        self._draw_marks(result)
        legend = tr(
            "図: 横軸は固定した値、縦軸は残差の増加。点線は基準(緑 = 1σ 相当、赤 = 有意水準 1%)、"
            "縦の点線は走査の前の値、青い帯は値 ± esd"
        )
        self.text.setPlainText(result.summary() + "\n\n" + legend)
        self._set_status(
            tr(
                "{n} 点、{seconds:.0f} 秒で終わりました",
                n=len(result.good),
                seconds=result.seconds,
            )
        )
        self.save_btn.setEnabled(True)

    def save_csv(self) -> None:
        if self.result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("CSV に保存"), last_dir(), "CSV (*.csv)")
        if not path:
            return
        try:
            self.result.to_csv(path)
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


__all__ = ["ProfileScanDialog", "scannable_names"]
