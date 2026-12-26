"""MEM(最大エントロピー法)のダイアログ: 条件 → 実行(別スレッド)→ 断面表示 → 書き出し。"""

from __future__ import annotations

import math
import traceback
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.dialog_utils import fit_dialog_to_screen
from kaisetsu.gui.i18n import tr
from kaisetsu.gui.paths import last_dir, remember_dir
from kaisetsu.io.project import clone_project
from kaisetsu.mem.core import MEMResult, run_mem, symmetric_grid
from kaisetsu.mem.io import density_slice, write_ccp4, write_grd, write_xplor
from kaisetsu.mem.mpf import mem_input_from_pawley, run_mpf
from kaisetsu.refine.project import Project


class _MEMCancelled(Exception):
    pass


class _MEMWorker(QObject):
    progress = Signal(str)
    finished = Signal(bool, str, object)

    def __init__(
        self, project: Project, hist: int, phase: str, grid: tuple[int, int, int],
        source: str, mpf_cycles: int, two_channel: bool | None, group_overlaps: bool = False,
    ) -> None:  # fmt: skip
        super().__init__()
        self.project = project
        self.hist = hist
        self.phase = phase
        self.grid = grid
        self.source = source
        self.mpf_cycles = mpf_cycles
        self.two_channel = two_channel
        self.group_overlaps = group_overlaps
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    @property
    def cancelled(self) -> bool:
        return self._cancel

    def _emit(self, message: str) -> None:
        """途中経過を出す。中止が要求されていればここで止める(外側反復・MPF サイクルの区切り)。"""
        self.progress.emit(message)
        if self._cancel:
            raise _MEMCancelled()

    def _emit_iteration(self, i: int, lam: float, c: float) -> None:
        """MEM の外側反復 1 回分の途中経過。"""
        self._emit("  " + tr("外側反復 {i}: λ = {lam:.3g}  C = {c:.3f}", i=i, lam=lam, c=c))

    def run(self) -> None:
        try:
            proj = self.project
            if self.mpf_cycles > 0:
                res = run_mpf(
                    proj, self.hist, self.phase, grid=self.grid, n_cycles=self.mpf_cycles,
                    progress=self._emit, two_channel=self.two_channel,
                    group_overlaps=self.group_overlaps,
                )  # fmt: skip
                mem = res.final
                done = tr("MPF 完了: Rwp {rwp:.3f}%", rwp=100 * res.rwp_history[-1])
                self.finished.emit(True, done, mem)
                return
            if self.source == "pawley":
                # 異常分散の補正・強度 0 の反射・G 拘束を Rietveld の経路とそろえる(レビュー
                # 2026-12-12 C-10、C-11、PM-5)。two_channel=None は負の散乱長があれば自動
                inp = mem_input_from_pawley(
                    proj, self.hist, self.phase, self.grid, two_channel=self.two_channel,
                    group_overlaps=self.group_overlaps,
                )  # fmt: skip
                mem = run_mem(inp, progress=self._emit_iteration)
            else:
                from kaisetsu.mem.mpf import mem_from_project

                mem = mem_from_project(
                    proj, self.hist, self.phase, self.grid, two_channel=self.two_channel,
                    group_overlaps=self.group_overlaps, progress=self._emit_iteration,
                )  # fmt: skip
            self.finished.emit(True, mem.message, mem)
        except _MEMCancelled:
            self.finished.emit(False, tr("中止しました"), None)
        except Exception as exc:
            message = tr("エラー: {error}", error=exc) + "\n" + traceback.format_exc(limit=3)
            self.finished.emit(False, message, None)


class DensityView(QWidget):
    """密度の 2D 断面(軸と位置を選ぶ)。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.axis = QComboBox()
        axis_labels = (tr("a 軸に垂直 (bc 面)"), tr("b 軸に垂直 (ac 面)"), tr("c 軸に垂直 (ab 面)"))
        for i, lab in enumerate(axis_labels):
            self.axis.addItem(lab, i)
        self.axis.setCurrentIndex(2)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.pos_label = QLabel("z = 0.00")
        row.addWidget(QLabel(tr("断面:")))
        row.addWidget(self.axis)
        row.addWidget(self.slider, 1)
        row.addWidget(self.pos_label)
        layout.addLayout(row)
        self.image = pg.ImageView()
        self.image.ui.roiBtn.hide()
        self.image.ui.menuBtn.hide()
        layout.addWidget(self.image, 1)
        self._density: np.ndarray | None = None
        self.axis.currentIndexChanged.connect(self.refresh)
        self.slider.valueChanged.connect(self.refresh)

    def set_density(self, density: np.ndarray | None) -> None:
        self._density = density
        self.refresh()

    def refresh(self) -> None:
        if self._density is None:
            self.image.clear()
            return
        ax = int(self.axis.currentData())
        frac = self.slider.value() / 100.0
        sl, _ = density_slice(self._density, ax, frac)
        self.pos_label.setText(f"{'abc'[ax]} = {frac:.2f}")
        self.image.setImage(
            sl, autoLevels=False, levels=(0.0, float(np.percentile(self._density, 99.5)))
        )


class MEMDialog(QDialog):
    """MEM の実行と結果の確認。"""

    def __init__(self, project: Project, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project = project
        self.result: MEMResult | None = None
        self._thread: QThread | None = None
        self._worker: _MEMWorker | None = None
        self._close_when_done = False
        #: 実行が終わった知らせ(`_done`)を受け取ったか
        self._ended = False
        self.setWindowTitle(tr("MEM 電子密度 / 核密度"))
        self.resize(1000, 700)
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        root.addLayout(left, 0)

        cond = QGroupBox(tr("条件"))
        cf = QFormLayout(cond)
        self.hist = QComboBox()
        for i, h in enumerate(project.histograms):
            self.hist.addItem(f"h{i}: {h.name}", i)
        cf.addRow(tr("ヒストグラム"), self.hist)
        self.phase = QComboBox()
        for n in project.phases:
            self.phase.addItem(n, n)
        self.phase.currentIndexChanged.connect(self._suggest_grid)
        cf.addRow(tr("相"), self.phase)
        self.source = QComboBox()
        self.source.addItem(tr("Rietveld 分配(位相は構造モデル)"), "rietveld")
        self.source.addItem(tr("Pawley 法の強度(σ と相関込み。相を Pawley にしておく)"), "pawley")
        cf.addRow(tr("観測 |F| の作り方"), self.source)
        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(0.02, 1.0)
        self.spacing.setDecimals(3)
        self.spacing.setSingleStep(0.01)
        self.spacing.setValue(0.1)
        self.spacing.valueChanged.connect(self._suggest_grid)
        cf.addRow(tr("格子点の間隔 [Å]"), self.spacing)
        self.grid = [QSpinBox() for _ in range(3)]
        row = QHBoxLayout()
        grid_tip = tr(
            "間隔から決めた点数を、空間群の対称操作に合う数にそろえてあります(対称操作で"
            "移り合う点をまとめて、速く解けます)。合わない数に変えても解けますが、遅くなります"
        )
        for sb in self.grid:
            sb.setRange(8, 512)
            sb.setToolTip(grid_tip)
            row.addWidget(sb)
        cf.addRow(tr("格子点数 (a, b, c)"), row)
        self.two_channel = QCheckBox(tr("2 チャンネル(負の散乱長がある中性子データ)"))
        cf.addRow(self.two_channel)
        self.group_overlaps = QCheckBox(tr("重なった反射は強度の和だけを拘束する(G 拘束)"))
        self.group_overlaps.setToolTip(
            tr(
                "位置の差が FWHM の半分以内で連なる反射を群にし、群の強度和だけを拘束します。"
                "分配の仮定(モデルの強度比)を MEM に持ち込まないための選択肢"
            )
        )
        cf.addRow(self.group_overlaps)
        self.mpf = QSpinBox()
        self.mpf.setRange(0, 20)
        self.mpf.setValue(0)
        self.mpf.setToolTip(tr("0 なら MEM のみ。1 以上で MEM ↔ パターンフィッティングを往復(MPF)"))
        self.mpf.valueChanged.connect(self._update_source)
        cf.addRow(tr("MPF のサイクル数"), self.mpf)
        left.addWidget(cond)
        run_row = QHBoxLayout()
        self.run_btn = QPushButton(tr("MEM を実行"))
        self.run_btn.clicked.connect(self.run)
        self.cancel_btn = QPushButton(tr("中止"))
        self.cancel_btn.setToolTip(tr("外側反復(MPF ならサイクル)の区切りで止めます"))
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        run_row.addWidget(self.run_btn, 1)
        run_row.addWidget(self.cancel_btn)
        left.addLayout(run_row)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        left.addWidget(self.log, 1)
        # CCP4 は VESTA では開けない(Coot・ChimeraX・PyMOL 用)。VESTA には XPLOR か .grd
        # (レビュー 2026-12-12 PM-7)
        exp = QGroupBox(tr("書き出し(VESTA で開けるのは XPLOR と .grd)"))
        ef = QVBoxLayout(exp)
        self.btn_ccp4 = QPushButton(tr("CCP4 (.ccp4、Coot・ChimeraX 用)…"))
        self.btn_xplor = QPushButton("XPLOR (.xplor)…")
        self.btn_grd = QPushButton("VESTA grd (.grd)…")
        for b, kind in ((self.btn_ccp4, "ccp4"), (self.btn_xplor, "xplor"), (self.btn_grd, "grd")):
            b.clicked.connect(lambda _=False, k=kind: self.export(k))
            b.setEnabled(False)
            ef.addWidget(b)
        left.addWidget(exp)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        left.addWidget(buttons)

        right = QVBoxLayout()
        root.addLayout(right, 1)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        right.addWidget(self.summary)
        self.view = DensityView()
        right.addWidget(self.view, 1)
        self._suggest_grid()
        if not project.histograms or not project.phases:
            self.run_btn.setEnabled(False)
            self.log.appendPlainText(
                tr("先に粉末データと相を読み込み、Rietveld 精密化を行ってください")
            )
        fit_dialog_to_screen(self, buttons)

    def _update_source(self) -> None:
        """MPF では「観測 |F| の作り方」を選べない(観測の分配をサイクルごとにやり直すため)。"""
        plain = self.mpf.value() == 0
        self.source.setEnabled(plain)
        self.source.setToolTip(
            ""
            if plain
            else tr(
                "MPF では選べません。最初は Rietveld 分配、2 回目からは MEM の構造因子で、観測の強度を"
                "分け直します"
            )
        )

    def _suggest_grid(self) -> None:
        name = self.phase.currentData()
        if not name:
            return
        structure = self.project.phases[str(name)].structure
        lat = structure.lattice
        d = float(self.spacing.value())
        want = (
            max(8, math.ceil(lat.a / d)),
            max(8, math.ceil(lat.b / d)),
            max(8, math.ceil(lat.c / d)),
        )
        # 偶数で、空間群の対称操作に合う点数にする(合っていると非対称単位の点だけで解ける)
        grid = symmetric_grid(structure.spacegroup, want, maximum=512)
        for sb, n in zip(self.grid, grid, strict=True):
            sb.setValue(max(8, min(n, 512)))

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def run(self) -> None:
        if self.is_running():
            return
        grid = tuple(int(sb.value()) for sb in self.grid)
        mpf_cycles = int(self.mpf.value())
        # MPF は相を「|F_MEM|² を固定した表」に切り替えてパターンを合わせ直すので、複製の上で回す。
        # 以前はメインの相が固定表の Le Bail のまま残り、中止すると途中の状態も残った
        # (レビュー 2026-12-12 GD-4)
        target = clone_project(self.project) if mpf_cycles > 0 else self.project
        self._worker = _MEMWorker(
            target, int(self.hist.currentData()), str(self.phase.currentData()),
            grid, str(self.source.currentData()), mpf_cycles,
            True if self.two_channel.isChecked() else None,
            self.group_overlaps.isChecked(),
        )  # fmt: skip
        self._thread = QThread(self)
        self._ended = False
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.log.appendPlainText)
        self._worker.finished.connect(self._done)
        # 閉じるときの wait() で止まらないよう、quit はワーカーのスレッドから直接呼ぶ
        self._worker.finished.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.log.appendPlainText(tr("MEM 開始: 格子 {grid}", grid=grid))
        self._thread.start()

    def cancel(self) -> None:
        """中止を要求する(次の外側反復の区切りで止まる)。"""
        if self._worker is None or not self.is_running():
            return
        if not self._worker.cancelled:
            self._worker.cancel()
            self.log.appendPlainText(tr("中止を要求しました(次の反復の区切りで止まります)"))
        self.cancel_btn.setEnabled(False)

    def _done(self, ok: bool, message: str, result: object) -> None:
        self._ended = True
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.log.appendPlainText(message)
        if self._close_when_done:
            QTimer.singleShot(0, self._finish_close)
        if not ok or not isinstance(result, MEMResult):
            return
        self.result = result
        mem = result
        lines = [
            tr(
                "C = {chi2:.3f}, R_F = {r_f:.2f}%, 反射 {n_refl} 本, 格子 {grid}, {elapsed:.0f} 秒",
                chi2=mem.chi2,
                r_f=100 * mem.r_factor(),
                n_refl=len(mem.hkl),
                grid=mem.grid,
                elapsed=mem.elapsed,
            ),
            tr("密度の極大(分率座標、値):"),
        ]
        for x, v in mem.maxima(8, 0.7):
            lines.append(f"  ({x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f})  {v:.1f}")
        if mem.density_negative is not None or float(mem.density.min()) < 0:
            # 2 チャンネル(負の散乱長)では負の原子(Ti、Mn、Li、H など)が極小に出る(PM-8)
            minima = mem.maxima(8, 0.7, negative=True)
            if minima:
                lines.append(tr("密度の負の極小(負の散乱長の原子):"))
                lines.extend(f"  ({x[0]:.3f}, {x[1]:.3f}, {x[2]:.3f})  {v:.1f}" for x, v in minima)
        self.summary.setText("\n".join(lines))
        self.view.set_density(mem.density)
        for b in (self.btn_ccp4, self.btn_xplor, self.btn_grd):
            b.setEnabled(True)

    def export(self, kind: str) -> None:
        if self.result is None:
            return
        filt = {"ccp4": "CCP4 (*.ccp4)", "xplor": "XPLOR (*.xplor)", "grd": "VESTA grd (*.grd)"}[
            kind
        ]
        path, _ = QFileDialog.getSaveFileName(self, tr("密度を書き出す"), last_dir(), filt)
        if not path:
            return
        if not path.lower().endswith("." + kind):
            path += "." + kind
        mem = self.result
        if kind == "ccp4":
            write_ccp4(mem.density, mem.lattice, mem.spacegroup, path)
        elif kind == "xplor":
            write_xplor(mem.density, mem.lattice, path)
        else:
            write_grd(mem.density, mem.lattice, path)
        remember_dir(path)
        self.log.appendPlainText(tr("書き出しました: {name}", name=Path(path).name))

    def reject(self) -> None:
        """閉じる・Esc・×。実行中なら中止を要求し、ワーカーが終わってから閉じる。

        閉じるボタンは reject に繋がっていて closeEvent を通らないので、以前は実行中のワーカーを
        残したままダイアログだけが隠れ、メインウィンドウ側の再計算と並行に走っていた
        (レビュー 2026-10-17 GUI #4)。
        """
        if self.is_running():
            if self._worker is not None and not self._worker.cancelled:
                ans = QMessageBox.question(
                    self, self.windowTitle(), tr("MEM の実行中です。中止して閉じますか?")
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

    def accept(self) -> None:
        self.reject()

    def _finish_close(self) -> None:
        if self._thread is not None:
            self._thread.wait(10000)
        super().reject()


__all__ = ["DensityView", "MEMDialog"]
