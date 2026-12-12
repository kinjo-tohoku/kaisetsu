"""Le Bail で自動解析するダイアログ(格子定数とプロファイルだけ。一括処理、放射光マイクロ XRD にも)。

データファイル(複数可)と CIF(複数相可)を入れて「実行」すると、校正した装置テンプレート
(またはメインウィンドウの装置、プリセット)で Le Bail 精密化を走らせ、相ごとの格子定数と esd、
体積、Rwp を表にする。CSV に保存でき、最後の結果はメインウィンドウで図を見られる。
"""

from __future__ import annotations

import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QSignalBlocker, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.i18n import tr
from kaisetsu.gui.paths import last_dir, remember_dir
from kaisetsu.io.project import INSTRUMENT_TEMPLATE_FILTER, load_instrument_template
from kaisetsu.io.readers import read_powder_data
from kaisetsu.pattern.instrument import CWInstrument, GeometryKind, SampleGeometry
from kaisetsu.pattern.presets import PRESETS, instrument_from_preset
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.refine.lattice import (
    CELL_NAMES,
    LatticeBatch,
    PositionMode,
    WidthMode,
    format_with_esd,
    refine_lattice_batch,
)
from kaisetsu.refine.project import Project
from kaisetsu.scattering.radiation import Radiation

DATA_FILTER = (
    "回折データ (*.xy *.xye *.chi *.dat *.txt *.csv *.asc *.ras *.rasx *.xrdml "
    "*.gsa *.gsas *.fxye *.raw *.xra *.cwn *.cif);;すべて (*)"
)
CIF_FILTER = "CIF (*.cif);;すべて (*)"

POSITION_CHOICES: list[tuple[str, PositionMode]] = [
    ("動かさない(校正済みのテンプレートを使う)", "none"),
    ("ゼロ点(2θ の定数ずれ)", "zero"),
    ("試料–検出器距離(ビーム方向の試料位置のずれ)", "distance"),
    ("ゼロ点と距離の両方", "both"),
    ("自動(ゼロ点 / 距離 / 両方を試して χ² で選ぶ)", "auto"),
]
WIDTH_CHOICES: list[tuple[str, WidthMode]] = [
    ("試料の広がりだけ(ローレンツ成分 X, Y。装置の幅は固定)", "sample"),
    ("装置の幅も動かす(U, V, W, X, Y。校正していない装置)", "instrument"),
    ("動かさない", "none"),
]


class _LatticeWorker(QObject):
    progress = Signal(str)
    finished = Signal(bool, str, object)

    def __init__(
        self,
        paths: list[str],
        cifs: list[str],
        instrument: CWInstrument | TOFInstrument,
        sample: SampleGeometry,
        options: dict[str, object],
    ) -> None:
        super().__init__()
        self.paths = paths
        self.cifs = cifs
        self.instrument = instrument
        self.sample = sample
        self.options = options
        self._cancel = False

    def cancel(self) -> None:
        """次のデータに移る前に止める(処理中のデータは最後まで走る)。"""
        self._cancel = True

    def run(self) -> None:
        try:
            batch = refine_lattice_batch(
                self.paths,
                self.cifs,
                self.instrument,
                self.sample,
                progress=self.progress.emit,
                keep_projects=len(self.paths) <= 20,
                cancel=lambda: self._cancel,
                **self.options,
            )
            n_ok = sum(1 for r in batch.results if r.ok)
            self.finished.emit(True, f"{n_ok} / {len(batch.results)} 件が終わりました", batch)
        except Exception as exc:
            self.finished.emit(False, f"エラー: {exc}\n{traceback.format_exc(limit=3)}", None)


class LatticeDialog(QDialog):
    """データと CIF から Le Bail で格子定数を出す。"""

    def __init__(
        self, project: Project, parent: QWidget | None = None, main: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.project = project
        self.main = main
        self.batch: LatticeBatch | None = None
        self._thread: QThread | None = None
        self._worker: _LatticeWorker | None = None
        self._file_wavelength: float | None = None  # データのヘッダにあった波長 [Å]
        #: ファイルの波長を「波長を変える」の欄に入れ済みか(入れたら、打ち直した値を上書きしない)
        self._file_wavelength_used = False
        #: 「波長を変える」を外す前に打ってあった値(付け直したら戻す)
        self._typed_wavelength: float | None = None
        self.setWindowTitle(tr("Le Bail で自動解析"))
        self.resize(1000, 720)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "構造を使わない Le Bail 法で、データと CIF から格子定数(と esd)、ピーク幅、背景を自動で決めます。"
            "CIF からは空間群と格子定数の初期値だけを使うので、原子座標が無くても、構造が合っているか"
            "分からなくても使えます。相同定のあとの格子定数チェック、Rietveld の前の下準備、"
            "μm ビームで結晶粒が少なく強度が当てにならない放射光マイクロ XRD(マッピング)に。\n"
            "放射光の 2 次元検出器では試料–検出器距離と波長の誤差が格子定数とほぼ完全に相関するので、"
            "標準試料で校正した装置テンプレートを使い、位置の補正は動かさないのが基本です。"
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        lists = QHBoxLayout()
        lists.addWidget(self._list_box("回折データ(複数可)", "data"), 1)
        lists.addWidget(self._list_box("相の CIF(複数相なら複数)", "cif"), 1)
        layout.addLayout(lists)

        g_inst = QGroupBox("装置と試料")
        v_inst = QVBoxLayout(g_inst)
        self.rb_main = QRadioButton("メインウィンドウの装置と試料(1 つ目のヒストグラム)")
        self.rb_template = QRadioButton("装置テンプレートファイル:")
        self.rb_preset = QRadioButton("プリセット:")
        self.template_path = QLineEdit()
        self.template_path.setPlaceholderText("標準試料で校正して保存した *.kaisetsu-inst.json")
        b_tpl = QPushButton("参照…")
        b_tpl.clicked.connect(self._browse_template)
        self.preset = QComboBox()
        for name in PRESETS:
            self.preset.addItem(name)
        idx = self.preset.findText("放射光 X 線 (キャピラリ, Debye-Scherrer)")
        if idx >= 0:
            self.preset.setCurrentIndex(idx)
        v_inst.addWidget(self.rb_main)
        row_t = QHBoxLayout()
        row_t.addWidget(self.rb_template)
        row_t.addWidget(self.template_path, 1)
        row_t.addWidget(b_tpl)
        v_inst.addLayout(row_t)
        row_p = QHBoxLayout()
        row_p.addWidget(self.rb_preset)
        row_p.addWidget(self.preset, 1)
        v_inst.addLayout(row_p)
        # 波長の上書き(放射光はビームタイムごとに波長が違うのに、プリセットは仮の 0.5 Å で
        # 変える欄が無かった)。チェックしないときは選んだ装置の波長を表示するだけ
        row_w = QHBoxLayout()
        self.use_wavelength = QCheckBox("波長を変える:")
        self.use_wavelength.setToolTip(
            "放射光など、プリセット(仮の 0.5 Å)やテンプレートと波長が違うときにチェックして、"
            "ビームラインの校正値 [Å] を入れます。単一波長(Kα2 なし)として扱います。"
            "中性子の装置なら中性子のまま。TOF には波長がありません"
        )
        self.wavelength = QDoubleSpinBox()
        self.wavelength.setRange(0.1, 10.0)
        self.wavelength.setDecimals(6)
        self.wavelength.setSingleStep(0.0001)
        self.wavelength.setSuffix(" Å")
        self.wavelength.setEnabled(False)
        self.wavelength_note = QLabel("")
        row_w.addWidget(self.use_wavelength)
        row_w.addWidget(self.wavelength)
        row_w.addWidget(self.wavelength_note, 1)
        v_inst.addLayout(row_w)
        has_hist = bool(project.histograms)
        self.rb_main.setEnabled(has_hist)
        (self.rb_main if has_hist else self.rb_preset).setChecked(True)
        for rb in (self.rb_main, self.rb_template, self.rb_preset):
            rb.toggled.connect(self._sync_wavelength)
        self.preset.currentIndexChanged.connect(self._sync_wavelength)
        self.template_path.editingFinished.connect(self._sync_wavelength)
        self.use_wavelength.toggled.connect(self._on_wavelength_toggled)
        layout.addWidget(g_inst)

        g_opt = QGroupBox("精密化の条件")
        v_opt = QVBoxLayout(g_opt)
        row1 = QHBoxLayout()
        self.use_range = QCheckBox("範囲を限る(2θ [deg]、TOF は [μs])")
        self.x_min = QDoubleSpinBox()
        self.x_min.setRange(0.0, 1.0e6)  # TOF の μs も入るように(レビュー 2026-10-18 その他)
        self.x_min.setDecimals(3)
        self.x_min.setValue(2.0)
        self.x_max = QDoubleSpinBox()
        self.x_max.setRange(0.0, 1.0e6)
        self.x_max.setDecimals(3)
        self.x_max.setValue(40.0)
        row1.addWidget(self.use_range)
        row1.addWidget(self.x_min)
        row1.addWidget(QLabel("〜"))
        row1.addWidget(self.x_max)
        row1.addSpacing(16)
        row1.addWidget(QLabel("背景の項数"))
        self.n_bkg = QSpinBox()
        self.n_bkg.setRange(1, 24)
        self.n_bkg.setValue(6)
        row1.addWidget(self.n_bkg)
        row1.addStretch(1)
        v_opt.addLayout(row1)
        row2 = QHBoxLayout()
        row2.addWidget(QLabel("位置の補正"))
        self.position = QComboBox()
        for label, _ in POSITION_CHOICES:
            self.position.addItem(label)
        self.position.setCurrentIndex(0)
        row2.addWidget(self.position, 1)
        v_opt.addLayout(row2)
        row3 = QHBoxLayout()
        row3.addWidget(QLabel("ピーク幅"))
        self.widths = QComboBox()
        for label, _ in WIDTH_CHOICES:
            self.widths.addItem(label)
        row3.addWidget(self.widths, 1)
        v_opt.addLayout(row3)
        layout.addWidget(g_opt)

        self.run_btn = QPushButton("実行")
        self.run_btn.clicked.connect(self.run)
        layout.addWidget(self.run_btn)
        self.table = QTableWidget()
        layout.addWidget(self.table, 1)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setMaximumHeight(140)
        layout.addWidget(self.log)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        self.save_btn = buttons.addButton("CSV に保存…", QDialogButtonBox.ButtonRole.ActionRole)
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_csv)
        self.open_btn = buttons.addButton(
            "最後の結果をメインウィンドウで開く", QDialogButtonBox.ButtonRole.ActionRole
        )
        self.open_btn.setToolTip("図と差のプロットを見たり、続きを手で精密化したりできます")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self.open_in_main)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._sync_wavelength()

    # ------------------------------------------------------------------
    def _list_box(self, title: str, kind: str) -> QGroupBox:
        box = QGroupBox(title)
        h = QHBoxLayout(box)
        lst = QListWidget()
        h.addWidget(lst, 1)
        side = QVBoxLayout()
        b_add = QPushButton("追加…")
        b_clear = QPushButton("クリア")
        side.addWidget(b_add)
        side.addWidget(b_clear)
        side.addStretch(1)
        h.addLayout(side)
        if kind == "data":
            self.files = lst
            b_add.clicked.connect(self.add_files)
            b_clear.clicked.connect(self.clear_files)
        else:
            self.cifs = lst
            b_add.clicked.connect(self.add_cifs)
            b_clear.clicked.connect(lst.clear)
        return box

    def clear_files(self) -> None:
        """データの一覧を空にし、控えていたヘッダの波長も忘れる(以前は残った。GD-小)。"""
        self.files.clear()
        self._file_wavelength = None
        self._file_wavelength_used = False
        self._typed_wavelength = None

    def showEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        # 開き直したときにメインのヒストグラムの有無を見直す(あとからデータを読んでも
        # 「メインウィンドウの装置と試料」が選べないままだった。GD-小)
        self.rb_main.setEnabled(bool(self.project.histograms))
        super().showEvent(event)

    def add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "回折データ(複数選択)", last_dir(), DATA_FILTER
        )
        for p in paths:
            self.files.addItem(p)
        if paths:
            remember_dir(paths[0])
            self._note_file_wavelength(paths[0])

    def add_cifs(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "相の CIF(複数選択)", last_dir(), CIF_FILTER)
        for p in paths:
            self.cifs.addItem(p)
        if paths:
            remember_dir(paths[0])

    def set_paths(self, data: list[str], cifs: list[str]) -> None:
        self.files.clear()
        self.cifs.clear()
        for p in data:
            self.files.addItem(p)
        for p in cifs:
            self.cifs.addItem(p)
        if data:
            self._note_file_wavelength(data[0])

    def _browse_template(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "装置テンプレート", last_dir(), INSTRUMENT_TEMPLATE_FILTER
        )
        if path:
            self.template_path.setText(path)
            self.rb_template.setChecked(True)
            remember_dir(path)
            self._sync_wavelength()

    def instrument_and_sample(self) -> tuple[CWInstrument | TOFInstrument, SampleGeometry]:
        """選ばれた装置と試料形状(波長の上書きは `options()` の "wavelength" で別に渡す)。"""
        if self.rb_main.isChecked() and self.project.histograms:
            h = self.project.histograms[0]
            return h.instrument, h.sample
        if self.rb_template.isChecked():
            path = self.template_path.text().strip()
            if not path:
                raise ValueError("装置テンプレートのファイルを選んでください")
            return load_instrument_template(path)
        return instrument_from_preset(self.preset.currentText())

    def _source_radiation(self) -> Radiation | None:
        """選んだ装置の放射線。決められない(テンプレート未選択など)か TOF なら None。"""
        try:
            inst, _ = self.instrument_and_sample()
        except Exception:
            return None
        return inst.radiation if isinstance(inst, CWInstrument) else None

    def _sync_wavelength(self) -> None:
        """選んだ装置の波長を波長欄に映す(「波長を変える」を外しているとき)。"""
        rad = self._source_radiation()
        is_tof = False
        try:
            inst, _ = self.instrument_and_sample()
            is_tof = isinstance(inst, TOFInstrument)
        except Exception:
            pass
        if is_tof:
            self.use_wavelength.setChecked(False)
            self.use_wavelength.setEnabled(False)
            self.wavelength_note.setText("(TOF には波長の指定はありません)")
            return
        self.use_wavelength.setEnabled(True)
        if self.use_wavelength.isChecked():
            return
        if rad is None:
            self.wavelength_note.setText("")
            return
        with QSignalBlocker(self.wavelength):
            self.wavelength.setValue(rad.wavelength)
        kind = "中性子" if rad.is_neutron else "X 線"
        ka2 = "、Kα2 あり" if rad.wavelength2 is not None else ""
        self.wavelength_note.setText(f"(選んだ装置の波長 {rad.wavelength:.6g} Å、{kind}{ka2})")

    def _on_wavelength_toggled(self, checked: bool) -> None:
        self.wavelength.setEnabled(checked)
        if checked:
            # 付け直したら外す前に打ってあった値に戻す。ファイルの波長は最初の 1 回だけ入れる
            # (以前はチェックを付け直すたびに、打った値をファイルの値で上書きしていた。GD-小)
            if self._typed_wavelength is not None:
                self.wavelength.setValue(self._typed_wavelength)
            elif self._file_wavelength is not None and not self._file_wavelength_used:
                self.wavelength.setValue(self._file_wavelength)
                self._file_wavelength_used = True
            self.wavelength_note.setText("(この波長を単一波長として使います)")
        else:
            self._typed_wavelength = self.wavelength.value()
            self._sync_wavelength()

    def _note_file_wavelength(self, path: str) -> None:
        """1 つ目のデータのヘッダに波長があれば控えて、ログで知らせる。"""
        try:
            meta = read_powder_data(path).metadata
        except Exception:
            return
        self.apply_file_wavelength(Path(path).name, dict(meta) if meta else {})

    def apply_file_wavelength(self, name: str, meta: dict[str, object]) -> None:
        """データのヘッダの波長(metadata["wavelength"])を控え、装置の波長と違えば知らせる。

        勝手には上書きしない(実験室 X 線のファイルで Kα2 を外してしまわないように)。
        「波長を変える」にチェックしたときの初期値にする。
        """
        lam = meta.get("wavelength")
        if not isinstance(lam, int | float) or not lam > 0:
            return
        self._file_wavelength = float(lam)
        self._file_wavelength_used = False
        self._typed_wavelength = None
        msg = f"{name} のヘッダの波長: {lam:.6g} Å"
        rad = self._source_radiation()
        if self.use_wavelength.isChecked():
            if abs(self.wavelength.value() - lam) > 1e-4:
                msg += f"(「波長を変える」の {self.wavelength.value():.6g} Å と違います)"
        elif rad is not None and abs(rad.wavelength - lam) > 1e-4:
            msg += (
                f"。選んだ装置の波長 {rad.wavelength:.6g} Å と違います。"
                f"「波長を変える」にチェックすると {lam:.6g} Å を使います"
            )
        self.log.appendPlainText(msg)

    def options(self) -> dict[str, object]:
        opts: dict[str, object] = {
            "n_background": self.n_bkg.value(),
            "position": POSITION_CHOICES[self.position.currentIndex()][1],
            "widths": WIDTH_CHOICES[self.widths.currentIndex()][1],
        }
        if self.use_range.isChecked():
            opts["x_min"] = self.x_min.value()
            opts["x_max"] = self.x_max.value()
        if self.use_wavelength.isChecked():
            opts["wavelength"] = self.wavelength.value()
        return opts

    # ------------------------------------------------------------------
    def run(self) -> None:
        paths = [self.files.item(i).text() for i in range(self.files.count())]
        cifs = [self.cifs.item(i).text() for i in range(self.cifs.count())]
        if not paths or not cifs:
            self.log.appendPlainText("回折データと CIF を追加してください")
            return
        if self._thread is not None and self._thread.isRunning():
            return
        try:
            inst, smp = self.instrument_and_sample()
        except Exception as exc:
            QMessageBox.warning(self, "装置", f"装置を決められませんでした:\n{exc}")
            return
        if isinstance(inst, CWInstrument) and smp.kind is GeometryKind.BRAGG_BRENTANO:
            self.log.appendPlainText(
                "注意: 試料形状が Bragg-Brentano(平板)です。透過(2 次元検出器・キャピラリ)なら"
                "装置設定で Debye-Scherrer にしてください"
            )
        options = self.options()
        if "wavelength" in options:
            if isinstance(inst, TOFInstrument):
                QMessageBox.warning(
                    self,
                    "波長",
                    "TOF の装置には波長の指定はありません(「波長を変える」を外してください)",
                )
                return
            self.log.appendPlainText(
                f"波長を {options['wavelength']:.6g} Å(単一波長)に変えて計算します"
            )
        self._worker = _LatticeWorker(paths, cifs, inst, smp, options)
        self._thread = QThread(self)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(self.log.appendPlainText)
        self._worker.finished.connect(self._done)
        # quit はワーカーのスレッドから直接呼ぶ。キュー経由だと、閉じるときの wait() がメインの
        # イベントループを止めているあいだ quit が届かず、× で 60 秒固まった(レビュー 2026-12-12 GD-2)
        self._worker.finished.connect(self._thread.quit, Qt.ConnectionType.DirectConnection)
        self.run_btn.setEnabled(False)
        self.log.appendPlainText(f"{len(paths)} 件 × {len(cifs)} 相を Le Bail で精密化します…")
        self._thread.start()

    def _done(self, ok: bool, message: str, batch: object) -> None:
        self.run_btn.setEnabled(True)
        self.log.appendPlainText(message)
        if not ok or not isinstance(batch, LatticeBatch):
            return
        self.batch = batch
        self.fill_table(batch)
        self.save_btn.setEnabled(True)
        self.open_btn.setEnabled(any(r.ok and r.project is not None for r in batch.results))

    def fill_table(self, batch: LatticeBatch) -> None:
        headers = ["データ", "相", "a [Å]", "b [Å]", "c [Å]", "α [°]", "β [°]", "γ [°]", "V [Å³]",
                   "Rwp %", "χ²", "反射", "注意"]  # fmt: skip
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        rows: list[list[str]] = []
        for r in batch.results:
            if not r.ok:
                rows.append([r.name, "(失敗)", *[""] * 9, "", r.message])
                continue
            for c in r.cells:
                rows.append(
                    [
                        r.name,
                        c.phase,
                        *[format_with_esd(c.values[nm], c.esds.get(nm)) for nm in CELL_NAMES],
                        format_with_esd(c.volume, c.volume_esd, 3),
                        f"{100 * r.rwp:.3f}",
                        f"{r.chi2:.3f}",
                        str(c.n_reflections),
                        " / ".join(r.warnings),
                    ]
                )
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, text in enumerate(row):
                self.table.setItem(i, j, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()

    def save_csv(self) -> None:
        if self.batch is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "CSV に保存", last_dir(), "CSV (*.csv)")
        if not path:
            return
        self.batch.to_csv(path)
        remember_dir(path)
        self.log.appendPlainText(f"保存しました: {Path(path).name}")

    def last_project(self) -> Project | None:
        if self.batch is None:
            return None
        for r in reversed(self.batch.results):
            if r.ok and r.project is not None:
                return r.project
        return None

    def open_in_main(self) -> None:
        proj = self.last_project()
        adopt = getattr(self.main, "adopt_project", None)
        if proj is None or adopt is None:
            QMessageBox.information(self, "結果", "メインウィンドウで開ける結果がありません")
            return
        adopt(proj, source=f"Le Bail 格子定数: {proj.name}")

    def _stop(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            # 解析中に閉じたら中止を頼んで待つ(以前は頼まずに 10 秒待って閉じていたので、
            # 多数のデータを処理中だとスレッドが走ったまま破棄された。レビュー 2026-10-18 その他)
            if self._worker is not None:
                self._worker.cancel()
            self._thread.wait(60000)

    def reject(self) -> None:
        # 「閉じる」・Esc でも中止する(以前はダイアログが隠れるだけで裏で走り続けた。GD-2)
        self._stop()
        super().reject()

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self._stop()
        event.accept()


__all__ = ["LatticeDialog"]
