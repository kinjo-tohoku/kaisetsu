"""残差の点検: 相の反射で説明できないピークとこぶの候補を示し、人が選んで除外・ハンプにする。

自動では除外しない(構造モデルの強度が合わない反射まで異物とみなしてしまう)。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.i18n import tr
from kaisetsu.gui.paths import last_dir, remember_dir
from kaisetsu.io.export import write_unexplained_peaks_csv
from kaisetsu.refine.project import HistogramEntry, Project, merge_ranges
from kaisetsu.refine.residual import (
    ResidualFeatures,
    find_residual_features,
    format_unexplained_peaks,
)

if TYPE_CHECKING:
    from kaisetsu.gui.main_window import MainWindow

#: 除外領域を足したあとに残っていてほしいフィットの点数の下限(メインウィンドウの範囲の編集・
#: 図の上の除外と同じ基準)
MIN_FIT_POINTS = 20


def _points_left(h: HistogramEntry, ranges: Sequence[tuple[float, float]]) -> int:
    """除外領域を ranges にしたときに、フィットに使える点の数(範囲の中で重みが正)。"""
    x = h.data.x
    assert h.data.weight is not None
    m = (x >= h.x_min) & (x <= h.x_max) & (h.data.weight > 0)
    for lo, hi in merge_ranges(ranges):
        m &= ~((x >= lo) & (x <= hi))
    return int(np.count_nonzero(m))


(
    COL_APPLY,
    COL_KIND,
    COL_HIST,
    COL_POS,
    COL_D,
    COL_WIDTH,
    COL_HEIGHT,
    COL_NEAR,
    COL_NOTE,
) = range(9)


def _kind_label(kind: str) -> str:
    """行の種類(識別子。checked() などで比べるので日本語のまま持つ)の表示名。"""
    labels = {
        "未同定ピーク": tr("未同定ピーク"),
        "強度の不一致": tr("強度の不一致"),
        "こぶ": tr("こぶ"),
    }
    return labels.get(kind, kind)


def _peak_list_label(text: str) -> str:
    """ピーク一覧(`format_unexplained_peaks` の日本語版)の列名と種類の表示名。"""
    labels = {
        "データ": tr("データ"),
        "種類": tr("種類"),
        "位置": tr("位置"),
        "単位": tr("単位"),
        "高さ": tr("高さ"),
        "最大比 (%)": tr("最大比 (%)"),
        "高さ/σ": tr("高さ/σ"),
        "近い反射": tr("近い反射"),
        "範囲(下)": tr("範囲(下)"),
        "範囲(上)": tr("範囲(上)"),
        "未同定": tr("未同定"),
        "強度の不一致": tr("強度の不一致"),
    }
    return labels.get(text, text)


class ResidualDialog(QDialog):
    """残差の点検ダイアログ。"""

    def __init__(
        self, project: Project, parent: QWidget | None = None, main: MainWindow | None = None
    ) -> None:
        super().__init__(parent)
        self.project = project
        self.main = main
        self.features: list[ResidualFeatures] = []
        self._failed: list[str] = []  # 調べられなかったヒストグラムの説明
        self._rows: list[tuple[str, int, int]] = []  # (種類, ヒストグラム, 要素の添字)
        self.setWindowTitle(tr("残差の点検"))
        self.resize(900, 520)
        layout = QVBoxLayout(self)
        intro = QLabel(
            tr(
                "差のプロット(観測 − 計算)に残った、相の反射で説明できないピークと広いこぶの候補です。"
                "不純物や試料台のピークはチェックして「除外領域に追加」、非晶質のこぶは"
                "「背景のハンプに追加」で背景に足せます。「強度の不一致」は反射の位置に観測ピークがあるのに"
                "強度が合わないもので、除外ではなく占有率・選択配向・第二相を疑ってください。"
                "第二相を他のソフトで探すときは「ピーク一覧をコピー」か「CSV に書き出す」で、"
                "d 値と相対強度の一覧を持ち出せます。"
            )
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            [
                tr("適用"),
                tr("種類"),
                tr("データ"),
                tr("位置"),
                "d (Å)",
                tr("幅 / 範囲"),
                tr("高さ(最大比)"),
                tr("近い反射"),
                tr("判定"),
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(COL_NOTE, QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 1)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        row = QHBoxLayout()
        self.exclude_btn = QPushButton(tr("選んだピークを除外領域に追加"))
        self.exclude_btn.clicked.connect(self.apply_excludes)
        row.addWidget(self.exclude_btn)
        self.hump_btn = QPushButton(tr("選んだこぶを背景のハンプに追加"))
        self.hump_btn.clicked.connect(self.apply_humps)
        row.addWidget(self.hump_btn)
        self.redo_btn = QPushButton(tr("再検出"))
        self.redo_btn.clicked.connect(self.detect)
        row.addWidget(self.redo_btn)
        row.addStretch(1)
        self.copy_btn = QPushButton(tr("ピーク一覧をコピー"))
        self.copy_btn.setToolTip(
            tr(
                "未同定ピークと強度の不一致の一覧(位置、d 値、高さ、最大比)をタブ区切りで"
                "クリップボードに入れます。表計算ソフトや検索・同定プログラムに貼れます"
            )
        )
        self.copy_btn.clicked.connect(self.copy_peaks)
        row.addWidget(self.copy_btn)
        self.export_btn = QPushButton(tr("ピーク一覧を CSV に書き出す…"))
        self.export_btn.setToolTip(
            tr("同じ一覧を CSV ファイルに書きます(コマンドラインは --unexplained)")
        )
        self.export_btn.clicked.connect(self.export_csv)
        row.addWidget(self.export_btn)
        close = QPushButton(tr("閉じる"))
        close.clicked.connect(self.accept)
        row.addWidget(close)
        layout.addLayout(row)
        self.detect()

    # ------------------------------------------------------------------
    def detect(self) -> None:
        """残差を調べ直して表を埋める。"""
        self.features = []
        # 調べられなかったヒストグラムは控えておき、`_fill` が集計と一緒に出す。以前はここで
        # 出した文を `_fill` がすぐ上書きして、全部が調べられなくても「特徴はありません」と
        # 出ていた(レビュー 2026-12-16 RB-11)
        self._failed = []
        for i in range(len(self.project.histograms)):
            try:
                self.features.append(find_residual_features(self.project, i))
            except (ValueError, IndexError) as exc:
                self._failed.append(tr("h{hist}: 調べられませんでした({error})", hist=i, error=exc))
        self._fill()

    def _features_of(self, hist: int) -> ResidualFeatures:
        """ヒストグラム番号の点検結果。調べられなかったヒストグラムがあると、リストの添字と
        番号がずれていた(レビュー 2026-12-12 GD-12)。"""
        return next(f for f in self.features if f.hist == hist)

    def _fill(self) -> None:
        self.table.setRowCount(0)
        self._rows = []
        n_unidx = n_misfit = n_hump = 0
        for f in self.features:
            u = f.unit
            for j, p in enumerate(f.peaks):
                kind = "未同定ピーク" if p.unindexed else "強度の不一致"
                if p.unindexed:
                    note = tr("相の反射で説明できない(不純物・試料台・第二相)")
                elif p.line and p.line_modeled:
                    note = tr(
                        "強い反射の {line} 線の位置({line} の強度比が合っていない)", line=p.line
                    )
                elif p.line:
                    note = tr(
                        "強い反射の {line} 線の位置(計算に {line} が入っていない。"
                        "装置の設定を確かめる)",
                        line=p.line,
                    )
                else:
                    note = tr("反射はあるが観測が計算より強い(占有率・配向・第二相の重なり)")
                self._add_row(
                    kind,
                    f.hist,
                    j,
                    f"{p.position:.3f}{u}",
                    f"{p.d:.4f}" if p.d == p.d else "—",
                    tr("{lo:.2f}〜{hi:.2f}{unit}", lo=p.lo, hi=p.hi, unit=u),
                    f"{p.height:.0f} ({100 * p.height / f.net_max:.0f}%)",
                    f"{p.nearest_reflection:.3f}{u}" if p.nearest_reflection is not None else "—",
                    note,
                    checkable=p.unindexed,
                )
                if p.unindexed:
                    n_unidx += 1
                else:
                    n_misfit += 1
            for j, hm in enumerate(f.humps):
                self._add_row(
                    "こぶ",
                    f.hist,
                    j,
                    f"{hm.center:.2f}{u}",
                    "—",
                    tr("幅 {fwhm:.2f}{unit}", fwhm=hm.fwhm, unit=u),
                    f"{hm.height:.0f} ({100 * hm.height / f.net_max:.0f}%)",
                    "—",
                    tr("広い山(非晶質成分、または背景の項数不足)"),
                    checkable=True,
                )
                n_hump += 1
        lines = list(self._failed)
        if self._rows:
            lines.append(
                tr(
                    "未同定ピーク {unindexed}、強度の不一致 {misfit}、こぶ {humps}",
                    unindexed=n_unidx,
                    misfit=n_misfit,
                    humps=n_hump,
                )
            )
        elif self.features or not self._failed:
            # 1 つも調べられなかったときは「特徴はありません」とは言わない
            lines.append(tr("残差に目立つ特徴はありません"))
        self.status.setText("\n".join(lines))
        self.exclude_btn.setEnabled(n_unidx > 0)
        self.hump_btn.setEnabled(n_hump > 0)
        self.copy_btn.setEnabled(n_unidx + n_misfit > 0)
        self.export_btn.setEnabled(n_unidx + n_misfit > 0)

    def _add_row(
        self,
        kind: str,
        hist: int,
        index: int,
        pos: str,
        d: str,
        width: str,
        height: str,
        near: str,
        note: str,
        *,
        checkable: bool,
    ) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        apply = QTableWidgetItem("")
        if checkable:
            apply.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            apply.setCheckState(Qt.CheckState.Unchecked)
        else:
            apply.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self.table.setItem(r, COL_APPLY, apply)
        for c, text in (
            (COL_KIND, _kind_label(kind)),
            (COL_HIST, f"h{hist}"),
            (COL_POS, pos),
            (COL_D, d),
            (COL_WIDTH, width),
            (COL_HEIGHT, height),
            (COL_NEAR, near),
            (COL_NOTE, note),
        ):
            self.table.setItem(r, c, QTableWidgetItem(text))
        self._rows.append((kind, hist, index))

    def checked(self, kind: str) -> list[tuple[int, int]]:
        """チェックされた行の (ヒストグラム, 要素の添字)。"""
        out: list[tuple[int, int]] = []
        for r, (k, hist, idx) in enumerate(self._rows):
            item = self.table.item(r, COL_APPLY)
            if k == kind and item is not None and item.checkState() == Qt.CheckState.Checked:
                out.append((hist, idx))
        return out

    def set_checked(self, kind: str, hist: int, index: int, on: bool = True) -> None:
        for r, (k, h, idx) in enumerate(self._rows):
            if (k, h, idx) == (kind, hist, index):
                item = self.table.item(r, COL_APPLY)
                if item is not None:
                    item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)

    def apply_excludes(self) -> int:
        """チェックした未同定ピークの範囲を除外領域に足す。"""
        chosen = self.checked("未同定ピーク")
        if not chosen:
            QMessageBox.information(
                self, tr("残差の点検"), tr("除外するピークにチェックを入れてください")
            )
            return 0
        by_hist: dict[int, list[tuple[float, float]]] = {}
        for hist, idx in chosen:
            p = self._features_of(hist).peaks[idx]
            by_hist.setdefault(hist, []).append((p.lo, p.hi))
        # 範囲の編集や図の上の除外と同じく、フィットに使える点が残るか確かめてから足す。確かめずに
        # 足していたので、狭いデータでは全部の点を除外できて、次の精密化が「フィットに使える
        # データ点がありません」で止まった(レビュー 2026-12-16 GB-9)
        for hist, ranges in by_hist.items():
            h = self.project.histograms[hist]
            n = _points_left(h, [*h.excluded, *ranges])
            if n < MIN_FIT_POINTS:
                QMessageBox.warning(
                    self,
                    tr("残差の点検"),
                    f"h{hist}: "
                    + tr(
                        "この設定ではフィットに使える点が {n} 点しか残りません(最低 {minimum} 点)。"
                        "範囲か除外領域を見直してください。",
                        n=n,
                        minimum=MIN_FIT_POINTS,
                    ),
                )
                return 0
        added: list[str] = []
        for hist, ranges in by_hist.items():
            h = self.project.histograms[hist]
            h.set_excluded([*h.excluded, *ranges])
            text = ", ".join(
                tr("{lo:.2f}〜{hi:.2f}{unit}", lo=lo, hi=hi, unit="") for lo, hi in ranges
            )
            line = tr("h{hist}: 残差の点検から除外領域を追加: {ranges}", hist=hist, ranges=text)
            self.project.log.append(line)
            added.append(line)
        self._refresh_main(added)
        self.detect()
        return len(chosen)

    def apply_humps(self) -> int:
        """チェックしたこぶをガウスのハンプとして背景に足す(パラメータ h{i}:hump{k}:*)。"""
        chosen = self.checked("こぶ")
        if not chosen:
            QMessageBox.information(
                self, tr("残差の点検"), tr("ハンプにするこぶにチェックを入れてください")
            )
            return 0
        added: list[str] = []
        for hist, idx in chosen:
            hm = self._features_of(hist).humps[idx]
            self.project.add_hump(hist, hm.center, hm.fwhm, hm.height)
            line = tr(
                "h{hist}: 残差の点検から背景にハンプを追加: 中心 {center:.2f}、幅 {fwhm:.2f}、"
                "高さ {height:.0f}(パラメータ h{hist}:hump*:* を動かして精密化してください)",
                hist=hist,
                center=hm.center,
                fwhm=hm.fwhm,
                height=hm.height,
            )
            self.project.log.append(line)
            added.append(line)
        self._refresh_main(added)
        self.detect()
        return len(chosen)

    def peak_list_text(self) -> str:
        """表と同じ未同定ピーク・強度の不一致の一覧(タブ区切り、先頭行は列名)。

        列名と種類(2 列目)だけ表示の言語にする。列の順と数値の書式は変えない。
        """
        lines = format_unexplained_peaks(self.features).splitlines()
        out: list[str] = []
        for i, line in enumerate(lines):
            cells = line.split("\t")
            if i == 0:
                cells = [_peak_list_label(c) for c in cells]
            elif len(cells) > 1:
                cells[1] = _peak_list_label(cells[1])
            out.append("\t".join(cells))
        return "\n".join(out) + "\n"

    def copy_peaks(self) -> int:
        """一覧をクリップボードに入れる。返り値は本数。"""
        text = self.peak_list_text()
        n = max(len(text.splitlines()) - 1, 0)
        QApplication.clipboard().setText(text)
        self.status.setText(
            tr(
                "ピーク {n} 本の一覧(位置、d 値、高さ、最大比)をクリップボードに入れました。"
                "表計算ソフトや検索・同定プログラムに貼れます",
                n=n,
            )
        )
        return n

    def export_csv(self, path: str | None = None) -> str | None:
        """一覧を CSV に書く。path が None なら保存先を聞く。返り値は書いたパス。"""
        if not path:
            start = last_dir(self.main.settings) if self.main is not None else ""
            path, _ = QFileDialog.getSaveFileName(
                self, tr("説明できないピークの一覧を書き出す"), start, "CSV (*.csv)"
            )
            if not path:
                return None
            if self.main is not None:
                remember_dir(path, self.main.settings)
        out = write_unexplained_peaks_csv(self.project, path, features=self.features)
        n = max(len(out.read_text(encoding="utf-8").splitlines()) - 1, 0)
        self.project.log.append(
            tr("説明できないピークの一覧({n} 本)を書き出しました: {path}", n=n, path=out)
        )
        self.status.setText(tr("ピーク {n} 本の一覧を書き出しました: {path}", n=n, path=out))
        if self.main is not None:
            self.main.log(self.project.log[-1])
        return str(out)

    def _refresh_main(self, lines: Sequence[str] = ()) -> None:
        """メインウィンドウの表・図・未保存の印を更新し、このダイアログが足したログ(lines)を出す。"""
        if self.main is not None:
            # add_hump は build_parameters() で ParameterSet を作り直すので、表には新しい集合を
            # 渡す(refresh() は古い集合を並べ直すだけだった)。変更は未保存の印にも反映する
            # (レビュー 2026-10-18 H4、H7)
            self.main._refresh_params()
            self.main._refresh_plot()
            self.main.mark_dirty()
            # 足した行そのものを渡してもらう(以前はログの末尾から「残差の点検から」を含む行を
            # 探していたが、表示の言語によって文が変わる)
            for line in lines:
                self.main.log(line)


__all__ = ["ResidualDialog"]
