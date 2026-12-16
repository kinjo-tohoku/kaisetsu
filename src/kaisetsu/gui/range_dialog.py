"""データ範囲(x_min, x_max)と除外領域を数値で編集するダイアログ。

図の上で Shift + ドラッグしても除外領域は作れる(plot_widget)。ここは数値で正確に
指定したい人と、一覧で確認・削除したい人のため。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.dialog_utils import fit_dialog_to_screen
from kaisetsu.gui.i18n import tr
from kaisetsu.refine.project import HistogramEntry


class RangeDialog(QDialog):
    """1 つのヒストグラムのデータ範囲と除外領域を編集する。"""

    def __init__(self, hist: HistogramEntry, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("データ範囲と除外領域"))
        x = hist.data.x
        self._x0, self._x1 = float(x[0]), float(x[-1])
        self._unit = "μs" if hist.is_tof else "deg"
        decimals = 1 if hist.is_tof else 3
        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.x_min = QDoubleSpinBox()
        self.x_max = QDoubleSpinBox()
        for s in (self.x_min, self.x_max):
            s.setRange(self._x0, self._x1)
            s.setDecimals(decimals)
            s.setSingleStep(1.0 if hist.is_tof else 0.1)
        self._orig = (max(self._x0, float(hist.x_min)), min(self._x1, float(hist.x_max)))
        self.x_min.setValue(self._orig[0])
        self.x_max.setValue(self._orig[1])
        # 表示は桁を丸めるので、触っていない欄は元の値を返す(丸めた値で範囲を作り直すと端の
        # 1 点が落ちた。レビュー 2026-12-12 GD-7 / GM-8)
        self._shown = (self.x_min.value(), self.x_max.value())
        row = QHBoxLayout()
        row.addWidget(self.x_min)
        row.addWidget(QLabel(tr("〜")))
        row.addWidget(self.x_max)
        row.addWidget(QLabel(self._unit))
        row.addStretch(1)
        form.addRow(tr("フィットに使う範囲"), row)
        layout.addLayout(form)

        layout.addWidget(
            QLabel(
                tr(
                    "除外領域(この範囲の点は精密化と R 因子から外します。試料ホルダや不純物のピークなどに)"
                )
            )
        )
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(
            [tr("開始 [{unit}]", unit=self._unit), tr("終了 [{unit}]", unit=self._unit)]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        for lo, hi in hist.excluded:
            self._append_row(lo, hi)
        layout.addWidget(self.table, 1)
        btns = QHBoxLayout()
        self.btn_add = QPushButton(tr("追加"))
        self.btn_remove = QPushButton(tr("選択した行を削除"))
        self.btn_clear = QPushButton(tr("全部削除"))
        self.btn_add.clicked.connect(self._add_row)
        self.btn_remove.clicked.connect(self._remove_selected)
        self.btn_clear.clicked.connect(lambda: self.table.setRowCount(0))
        btns.addWidget(self.btn_add)
        btns.addWidget(self.btn_remove)
        btns.addWidget(self.btn_clear)
        btns.addStretch(1)
        layout.addLayout(btns)
        hint = QLabel(
            tr(
                "図の上で Shift を押しながらドラッグしても除外領域を作れます。"
                "帯はドラッグで動かせ、右クリックで削除できます。"
            )
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #444;")
        layout.addWidget(hint)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.resize(460, 420)
        fit_dialog_to_screen(self, self.buttons)

    # ------------------------------------------------------------------
    def _format(self, value: float) -> str:
        return ("{:.1f}" if self._unit == "μs" else "{:.3f}").format(value)

    def _append_row(self, lo: float, hi: float) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        for col, value in enumerate((lo, hi)):
            item = QTableWidgetItem(self._format(value))
            # 表示は桁を丸めるので、丸める前の値を控える(`_cell_value`)
            item.setData(Qt.ItemDataRole.UserRole, float(value))
            self.table.setItem(r, col, item)

    def _cell_value(self, row: int, col: int) -> float:
        """セルの値。書き換えていないセルは丸める前の値を返す。

        以前は表示の文字列(小数 3 桁、TOF は 1 桁)を読み直していたので、図の上でドラッグして
        作った除外領域の端が、開いて OK するだけで丸まった。変更なしの判定も通らず、esd と
        直近の精密化の記録まで消えた(レビュー 2026-12-16 GB-4)。
        """
        item = self.table.item(row, col)
        text = item.text()
        original = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(original, float) and text == self._format(original):
            return original
        return float(text)

    def _add_row(self) -> None:
        # 既定は範囲の真ん中に幅 1% の領域(そのまま書き換えてもらう)
        span = self._x1 - self._x0
        mid = 0.5 * (self._x0 + self._x1)
        self._append_row(mid - 0.005 * span, mid + 0.005 * span)
        self.table.editItem(self.table.item(self.table.rowCount() - 1, 0))

    def _remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)

    # ------------------------------------------------------------------
    def excluded(self) -> list[tuple[float, float]]:
        """表の内容を (開始, 終了) の一覧として返す(数値でない行は無視、逆順は直す)。"""
        out: list[tuple[float, float]] = []
        for r in range(self.table.rowCount()):
            try:
                a = self._cell_value(r, 0)
                b = self._cell_value(r, 1)
            except (AttributeError, ValueError):
                continue
            lo, hi = (a, b) if a <= b else (b, a)
            if hi > lo:
                out.append((lo, hi))
        return out

    def values(self) -> tuple[float, float, list[tuple[float, float]]]:
        """(x_min, x_max, 除外領域)。x_min > x_max なら入れ替える。"""
        a, b = self.x_min.value(), self.x_max.value()
        if a == self._shown[0]:
            a = self._orig[0]
        if b == self._shown[1]:
            b = self._orig[1]
        if a > b:
            a, b = b, a
        return a, b, self.excluded()
