"""メインウィンドウ。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QByteArray, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QDesktopServices,
    QKeySequence,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QStyle,
    QTableView,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kaisetsu import __version__
from kaisetsu.crystal.cif import read_structure, write_structure
from kaisetsu.crystal.structure import Structure
from kaisetsu.gui.background_dialog import BackgroundDialog
from kaisetsu.gui.dialog_utils import DATA_FILTER
from kaisetsu.gui.dialogs import InstrumentDialog, PhaseNameDialog, RecipeDialog
from kaisetsu.gui.flow_layout import FlowLayout
from kaisetsu.gui.gc_guard import ensure_main_thread_gc
from kaisetsu.gui.help_viewer import HelpWindow
from kaisetsu.gui.i18n import tr
from kaisetsu.gui.param_model import (
    COL_DESC,
    COL_NAME,
    COL_UNIT,
    COL_VARY,
    ParameterFilter,
    ParameterModel,
    is_check_only_change,
)
from kaisetsu.gui.paths import last_dir, remember_dir
from kaisetsu.gui.plot_widget import HistoryPlot, PatternPlot, PDFPlot
from kaisetsu.gui.settings import app_settings
from kaisetsu.gui.structure_view import StructureView
from kaisetsu.gui.update_dialog import SETTING_CHECK_ON_START, UpdateChecker, check_on_start
from kaisetsu.gui.worker import RefineThread, RefineWorker
from kaisetsu.io.export import write_pattern_csv, write_pdf_csv, write_reflections_csv
from kaisetsu.io.project import load_project_with_notes, save_project
from kaisetsu.io.readers import read_powder_data, too_few_points_message
from kaisetsu.io.readers.gsas import gsas_bank_of
from kaisetsu.pattern.instrument import CWInstrument, SampleGeometry
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.pdf.data import PDFData, read_pdf_data
from kaisetsu.refine.project import HistogramEntry, Project, safe_phase_name
from kaisetsu.refine.recipe import Recipe
from kaisetsu.refine.search import SearchResult
from kaisetsu.refine.undo import UndoState
from kaisetsu.userdocs import user_guide_dir

log = logging.getLogger(__name__)

# ファイルダイアログのフィルタ。表示の言語で作るので、使うときに呼ぶ(括弧の中のパターンは
# 訳でも同じ。訳すのは説明の部分だけ)


def symmetry_label(structure: Structure) -> str:
    """相の一覧に出す対称性の名前。変調構造なら変調ベクトルも付ける。"""
    sg = structure.spacegroup
    name = sg.magnetic_name or sg.hm
    mod = structure.modulation
    if mod is None:
        return str(name)
    return tr("{sg}、変調 q = ({q})", sg=name, q=", ".join(f"{v:.4g}" for v in mod.q))


def _pdf_filter() -> str:
    return tr("PDF G(r) (*.gr *.dat *.txt *.csv);;すべて (*)")


def _cif_filter() -> str:
    return tr("CIF (*.cif *.mcif);;すべて (*)")


def _project_filter() -> str:
    return tr("kaisetsu プロジェクト (*.kaisetsu.json *.json);;すべて (*)")


def _image_filter() -> str:
    return tr("PNG 画像 (*.png);;SVG 画像 (*.svg)")


# 窓の大きさとドックの配置(幅・表示/非表示)を次回の起動に引き継ぐ
SETTING_GEOMETRY = "mainwindow/geometry"
SETTING_STATE = "mainwindow/state"
#: 保存するドックの配置の版。既定の配置を変えたら上げる(古い版で保存した配置は使わず、
#: 新しい既定に戻す)。1: ノート PC で図が細くなる配置をやめた
LAYOUT_VERSION = 1
# 初回起動のパラメータ欄の幅の上限(以後は利用者が変えた幅を記憶する)
PARAM_DOCK_WIDTH = 440
#: 初回起動のパラメータ欄の幅は窓の幅のこの割合まで(図の幅を残す)。下限は表の 5 列が読める幅
PARAM_DOCK_FRACTION = 0.30
PARAM_DOCK_MIN_DEFAULT = 320
#: 画面の幅がこれより狭いとき(ノート PC)は、構造の 3D 表示を隠し、χ² の推移をパラメータ欄と
#: 同じ場所にタブで重ねる(左に置くと図の幅が半分以下になる)
NARROW_SCREEN_WIDTH = 1500
#: 初めて表示するときのプロジェクトの木の幅 [px] と、中央の高さのうちログに使う割合。ログは解説を
#: 読むところなので、既定で 6 行以上見えるようにする(以前は 3 行だった)
TREE_WIDTH = 180
LOG_FRACTION = 0.24


def default_param_dock_width(window_width: int) -> int:
    """初回起動のパラメータ欄の幅 [px](窓の幅から決める)。"""
    return max(
        PARAM_DOCK_MIN_DEFAULT, min(PARAM_DOCK_WIDTH, int(window_width * PARAM_DOCK_FRACTION))
    )


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        # 作業スレッド(精密化、探索など)の中でごみ回収が走ると、捨てた画面部品がそのスレッドから
        # 壊されて落ちる。回収はメインスレッドだけで行う(gc_guard)
        ensure_main_thread_gc()
        # [*] は未保存の変更があるとき * になる(setWindowModified)
        self.setWindowTitle(
            tr("kaisetsu {version} — 粉末回折 Rietveld / PDF / MEM 解析[*]", version=__version__)
        )
        # ノート PC(1366×768、拡大率 150% なら論理 911×512)でも画面からはみ出さない大きさにする
        avail = self.screen().availableGeometry()
        self.resize(min(1400, avail.width() - 40), min(850, avail.height() - 60))
        self.project = Project(tr("新規プロジェクト"))
        self.project_path: Path | None = None
        self.current_hist = 0
        self.current_pdf = 0
        self.current_view = "hist"  # "hist" か "pdf"
        self.current_phase: str | None = None
        self._thread: RefineThread | None = None
        self._worker: RefineWorker | None = None
        # 直前の精密化(または初期値に戻す操作)の前の値。Ctrl+Z で戻す
        self._undo_values: UndoState | None = None
        #: じっくり自動探索の結果を反映する前のプロジェクト(Ctrl+Z で丸ごと入れ替える)
        self._undo_project: Project | None = None
        #: 保存していない変更があるか(閉じるとき・別のプロジェクトを開くときに確認する)
        self._dirty = False
        #: 更新のための終了を決めた直後(続く closeEvent では未保存の確認を聞き直さない)
        self._quit_confirmed = False
        #: 精密化の実行中(モデルを変える操作は全部止める)
        self._running = False
        #: 実行中に閉じる操作がされた(中止を待ってから閉じる)
        self._close_requested = False
        #: ワーカーが最後に送ってきた曲線(実行中のツリー操作で再計算せずに表示する)
        self._last_curves: dict[str, Any] | None = None
        self.settings = app_settings()
        self._help_window: HelpWindow | None = None

        self._build_ui()
        self._build_menu()
        self._restore_layout()
        self._refresh_all()
        self.param_model.dataChanged.connect(self._on_param_edited)

        # 新しい版の確認(ヘルプ → 更新を確認、起動時は 1 日 1 回)
        self.updater = UpdateChecker(
            self, self.settings, log=self.log, confirm_quit=self._confirm_quit_for_update
        )
        if self.updater.should_auto_check():
            QTimer.singleShot(1500, lambda: self.updater.check(manual=False))

    # ------------------------------------------------------------------
    # UI 構築
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels([tr("プロジェクト")])
        self.tree.itemClicked.connect(self._on_tree_clicked)
        self.tree.setMinimumWidth(160)

        self.plot = PatternPlot()
        self.plot.excludeRequested.connect(self._on_exclude_requested)
        self.plot.excludedChanged.connect(self._on_excluded_changed)
        self.pdf_plot = PDFPlot()
        self.plot_stack = QStackedWidget()
        self.plot_stack.addWidget(self.plot)
        self.plot_stack.addWidget(self.pdf_plot)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(5000)
        center = QSplitter(Qt.Orientation.Vertical)
        center.addWidget(self.plot_stack)
        center.addWidget(self.log_view)
        center.setStretchFactor(0, 4)
        center.setStretchFactor(1, 1)
        self._center_split = center

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.tree)
        splitter.addWidget(center)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        self._main_split = splitter
        #: 中央の分け方を決めたか(初めて表示したときに 1 回だけ決める)
        self._splits_sized = False
        self.setCentralWidget(splitter)

        # パラメータ表(ドック)
        dock = QDockWidget(tr("パラメータ"), self)
        dock.setObjectName("paramDock")
        panel = QWidget()
        v = QVBoxLayout(panel)
        v.setContentsMargins(4, 4, 4, 4)
        filt = QHBoxLayout()
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText(tr("絞り込み(例: *cell*, h0:inst:*, Pb)"))
        self.only_free = QCheckBox(tr("精密化中のみ"))
        self.show_advanced = QCheckBox(tr("詳細も表示"))
        self.show_advanced.setToolTip(
            tr(
                "普段は使わない量(装置の P と Z、表面粗さ b など)も表に出します。"
                "動かしている量は常に表示されます"
            )
        )
        filt.addWidget(self.filter_edit, 1)
        filt.addWidget(self.only_free)
        filt.addWidget(self.show_advanced)
        v.addLayout(filt)
        # 幅が足りなければ折り返す(横並びだと欄をその合計幅より狭くできない)
        quick = FlowLayout()
        # (表示名, glob, 種類)。種類で相の量とヒストグラムの量を区別する
        # (例: 「U」で装置の U まで出ないように)
        for label, pat, scope in (
            ("全て", "*", "all"),
            ("格子", "*:cell:*", "phase"),
            ("原子", "*:*:[xyz]", "phase"),
            ("U", "*:*:u*", "phase"),
            ("磁気", "*:*:m[xyz]|*:*:m[xyz][cs][0-9]*", "phase"),
            ("変調", "*:mod:*|*:*:[xyz][cs][0-9]*|*:*:m[xyz][cs][0-9]*", "phase"),
            ("装置", "h*:inst:*", "hist"),
            ("試料", "h*:sample:*", "hist"),
            ("背景", "h*:bkg:*", "hist"),
            ("スケール", "*:*:scale", "all"),
            ("PDF", "g*:*", "hist"),
        ):
            # QToolButton は QPushButton(最小 75 px)より幅を取らない
            b = QToolButton()
            b.setText(tr(label))
            b.setAutoRaise(True)
            b.clicked.connect(lambda _=False, p=pat, s=scope: self._quick_filter(p, s))
            quick.addWidget(b)
        v.addLayout(quick)
        self.param_model = ParameterModel(self.project.params)
        self.param_filter = ParameterFilter()
        self.param_filter.setSourceModel(self.param_model)
        self.table = QTableView()
        self.table.setModel(self.param_filter)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(
            COL_NAME, QHeaderView.ResizeMode.ResizeToContents
        )
        for col in (COL_VARY, COL_UNIT):
            self.table.horizontalHeader().setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents
            )
        self.table.horizontalHeader().setSectionResizeMode(COL_DESC, QHeaderView.ResizeMode.Stretch)
        hint = QLabel(
            tr(
                "「精密化」列にチェックを付けた量が、精密化(F9)で動きます。"
                "赤字 = 動かす、灰色 = 対称性で固定または他の量に拘束。"
                "値はダブルクリックで書き換えられます(F5 で再計算)。"
            )
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #444;")
        v.addWidget(hint)
        v.addWidget(self.table, 1)
        btns = FlowLayout()
        self.btn_vary_shown = QPushButton(tr("表示中の項目に全部チェック"))
        self.btn_vary_shown.setToolTip(
            tr("いま表に表示されている(絞り込み後の)パラメータの「精密化」をまとめてオンにします")
        )
        self.btn_fix_shown = QPushButton(tr("表示中のチェックを全部外す"))
        self.btn_fix_shown.setToolTip(
            tr("いま表に表示されているパラメータの「精密化」をまとめてオフにします")
        )
        self.btn_reset_shown = QPushButton(tr("表示中の値を初期値に戻す"))
        self.btn_reset_shown.setToolTip(
            tr(
                "いま表に表示されているパラメータの値を、読み込んだとき(または設定し直したとき)の"
                "値に戻します。全部戻すには「精密化」→「すべて初期値に戻す」。Ctrl+Z で戻す前に戻せます"
            )
        )
        self.btn_vary_shown.clicked.connect(lambda: self._set_vary_shown(True))
        self.btn_fix_shown.clicked.connect(lambda: self._set_vary_shown(False))
        self.btn_reset_shown.clicked.connect(self._reset_shown)
        btns.addWidget(self.btn_vary_shown)
        btns.addWidget(self.btn_fix_shown)
        btns.addWidget(self.btn_reset_shown)
        v.addLayout(btns)
        dock.setWidget(panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        # 最小幅は中身(絞り込みの行)で決まり、ノート PC では 300 px 程度まで狭くできる
        self.param_dock = dock
        self.filter_edit.textChanged.connect(self._on_filter_text)
        self.only_free.toggled.connect(self.param_filter.set_only_free)
        self.show_advanced.toggled.connect(self.param_filter.set_show_advanced)

        # 構造の 3D 表示(ドック)
        self.structure_dock = QDockWidget(tr("構造"), self)
        self.structure_dock.setObjectName("structureDock")
        self.structure_view = StructureView()
        self.structure_dock.setWidget(self.structure_view)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.structure_dock)
        # χ² の推移(ドック)
        self.history_dock = QDockWidget(tr("χ² の推移"), self)
        self.history_dock.setObjectName("historyDock")
        self.history_plot = HistoryPlot()
        self.history_dock.setWidget(self.history_plot)
        # 幅が狭い画面では構造の 3D 表示を隠して図の幅を確保する(「表示」メニューから出せる)。
        # χ² の推移も左には置かない: 構造を隠した左の列を精密化のたびに χ² の推移が 1 列まるごと
        # 使い、拡大率 150% のノート PC(論理 1280×720)では図の幅が 200 px ほどになっていた。
        # パラメータ欄と同じ場所にタブで重ね、精密化の間だけ前に出す
        if self.screen().availableGeometry().width() < NARROW_SCREEN_WIDTH:
            self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.history_dock)
            self.tabifyDockWidget(self.param_dock, self.history_dock)
            self.structure_dock.hide()
        else:
            self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.history_dock)
        self.history_dock.hide()

        self.status_label = QLabel(tr("データと相を読み込んでください"))
        self.statusBar().addWidget(self.status_label, 1)
        self.progress_label = QLabel("")
        self.progress_label.setStyleSheet("color: #b02020; font-weight: bold;")
        self.statusBar().addPermanentWidget(self.progress_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # 動いていることを示すビジー表示
        self.progress_bar.setMaximumWidth(160)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        self.statusBar().addPermanentWidget(self.progress_bar)

    def _build_menu(self) -> None:
        mb = self.menuBar()

        m_file = mb.addMenu(tr("ファイル(&F)"))
        self.act_new = self._add_action(
            m_file, tr("新規プロジェクト(&N)"), self.new_project, QKeySequence.StandardKey.New
        )
        self.act_open = self._add_action(
            m_file, tr("プロジェクトを開く(&O)…"), self.open_project, QKeySequence.StandardKey.Open
        )
        self.act_save = self._add_action(
            m_file, tr("プロジェクトを保存(&S)"), self.save_project, QKeySequence.StandardKey.Save
        )
        self.act_save_as = self._add_action(
            m_file,
            tr("名前を付けて保存(&A)…"),
            self.save_project_as,
            QKeySequence.StandardKey.SaveAs,
        )
        m_file.addSeparator()
        self.act_export_pattern = self._add_action(
            m_file, tr("計算パターンを CSV に書き出す…"), self.export_pattern_csv
        )
        self.act_export_reflections = self._add_action(
            m_file, tr("反射リストを CSV に書き出す…"), self.export_reflections_csv
        )
        self.act_export_cif = self._add_action(
            m_file, tr("相を CIF に書き出す(VESTA で開けます)…"), self.export_cif
        )
        self.act_export_pdcif = self._add_action(
            m_file, tr("結果を pdCIF に書き出す(構造・データ・計算値。投稿用)…"), self.export_pdcif
        )
        self.act_export_pdcif.setToolTip(
            tr(
                "精密化した構造(標準不確かさ付き)、観測と計算のパターン、重み、除外領域、精密化の"
                "条件と拘束を 1 つの CIF に書き出します。別のソフトで図と R 因子を再現できます"
            )
        )
        self._add_action(m_file, tr("図を画像で保存 (PNG/SVG)…"), self.export_plot_image)
        m_file.addSeparator()
        self._add_action(m_file, tr("終了(&X)"), self.close, QKeySequence.StandardKey.Quit)

        m_data = mb.addMenu(tr("データ(&D)"))
        self.act_load = self._add_action(
            m_data, tr("回折データを読み込む(&L)…"), self.load_data, "Ctrl+L"
        )
        self.act_add_phase = self._add_action(
            m_data, tr("CIF から相を追加(&P)…"), self.add_phase_from_cif, "Ctrl+P"
        )
        self.act_instrument = self._add_action(
            m_data, tr("装置と試料の設定(&I)…"), self.edit_instrument, "Ctrl+I"
        )
        self.act_background = self._add_action(
            m_data, tr("背景の設定(&B)…"), self.edit_background, "Ctrl+B"
        )
        self.act_range = self._add_action(
            m_data, tr("データ範囲と除外領域(&E)…"), self.edit_range, "Ctrl+E"
        )
        self.act_isotopes = self._add_action(m_data, tr("中性子の同位体…"), self.edit_isotopes)
        self.act_magnetic_form = self._add_action(
            m_data, tr("磁気形状因子の設定…"), self.edit_magnetic_form
        )
        self.act_magnetic_form.setToolTip(
            tr(
                "磁気構造の相(magCIF から読み込んだ相)の、磁気形状因子のイオン(価数)と"
                "ランデの g 因子を選びます"
            )
        )
        self.act_satellite_order = self._add_action(
            m_data, tr("衛星反射の次数…"), self.edit_satellite_order
        )
        self.act_satellite_order.setToolTip(
            tr(
                "変調構造(非整合構造)の相で、計算に入れる衛星反射の次数の上限を変えます"
                "(1 なら (h k l) ± q まで、2 なら ± 2q まで)"
            )
        )
        self.act_phase = self._add_action(
            m_data,
            tr("相の設定(Rietveld / Le Bail / Pawley、選択配向軸、異方性)…"),
            self.edit_phase,
        )
        self.act_phase.setToolTip(
            tr(
                "相ごとに強度の扱い(構造モデルから計算する Rietveld、構造を使わない Le Bail / Pawley)、"
                "選択配向の軸、異方性変位パラメータを設定します"
            )
        )
        self.act_lattice = self._add_action(
            m_data, tr("Le Bail で自動解析(格子定数とプロファイルだけ)…"), self.open_lattice_dialog
        )
        self.act_lattice.setToolTip(
            tr(
                "データと CIF を入れるだけで、構造を使わない Le Bail 法で格子定数と esd、ピーク幅を出します。"
                "原子座標が無い CIF でも使えます。複数ファイルの一括処理と CSV 保存もできます"
                "(放射光マイクロ XRD のマッピングにも)"
            )
        )
        m_data.addSeparator()
        self.act_load_pdf = self._add_action(
            m_data, tr("PDF データ G(r) を読み込む…"), self.load_pdf_data
        )
        self.act_transform = self._add_action(
            m_data, tr("I(Q) から G(r) を作る…"), self.transform_iq
        )
        m_data.addSeparator()
        self.act_wizard = self._add_action(
            m_data, tr("はじめての精密化(ウィザード)(&W)…"), self.run_wizard
        )
        self.act_sequence = self._add_action(
            m_data, tr("連続データを順に精密化…"), self.run_sequence
        )

        m_ref = mb.addMenu(tr("精密化(&R)"))
        self.act_calc = self._add_action(m_ref, tr("パターンを計算(&C)"), self.recalculate, "F5")
        self.act_refine = self._add_action(m_ref, tr("精密化を実行(&R)"), self.refine, "F9")
        self.act_recipe = self._add_action(
            m_ref, tr("標準の手順で精密化(&S)…"), self.refine_recipe, "Shift+F9"
        )
        self.act_pdf_recipe = self._add_action(
            m_ref, tr("PDF の標準手順で精密化…"), self.refine_pdf_recipe
        )
        self.act_search = self._add_action(
            m_ref, tr("じっくり自動探索(&A)…"), self.run_search, "Ctrl+Shift+F9"
        )
        self.act_search.setToolTip(
            tr(
                "標準の手順のあとに、選択配向・非対称・表面粗さ・背景の項などの候補を実際に試し、"
                "統計的に意味のある改善が出たものだけを採ります。試した手と理由が表に残ります"
            )
        )
        self.act_stop = self._add_action(m_ref, tr("中止(&T)"), self.stop_refine, "Esc")
        self.act_stop.setEnabled(False)
        m_ref.addSeparator()
        self.act_fix_all = self._add_action(m_ref, tr("すべて固定(&F)"), self.fix_all)
        self.act_undo = self._add_action(
            m_ref, tr("直前の精密化の前に戻す(&Z)"), self.undo_refine, "Ctrl+Z"
        )
        self.act_undo.setEnabled(False)
        self.act_undo.setToolTip(
            tr(
                "直前の精密化(または「初期値に戻す」)の前の値に全パラメータを戻します。"
                "もう一度選ぶと戻す前の値に戻ります。"
                "そのあとで装置・背景・データ範囲・相の設定を変えたり、データや相を足したりすると戻せません"
            )
        )
        self.act_reset = self._add_action(
            m_ref, tr("すべて初期値に戻す(&I)"), self.reset_to_initial
        )
        self.act_reset.setToolTip(
            tr(
                "データ・CIF を読み込んだとき(装置や背景を設定し直したときはその値)に全パラメータを"
                "戻します。精密化の結果は失われますが、Ctrl+Z で戻す前の値に戻せます"
            )
        )
        self.act_summary = self._add_action(m_ref, tr("結果の要約を表示(&U)"), self.show_summary)
        self.act_residual = self._add_action(
            m_ref, tr("残差の点検(未同定ピーク・こぶ)…"), self.open_residual_dialog
        )
        self.act_residual.setToolTip(
            tr(
                "差のプロットに残った、相の反射で説明できないピークと広いこぶの候補を示します。"
                "選んだものを除外領域や背景のハンプにできます(自動では除外しません)"
            )
        )
        self.act_restraints = self._add_action(
            m_ref, tr("距離・結合角をゆるく拘束する…"), self.edit_restraints
        )
        self.act_restraints.setToolTip(
            tr(
                "軽い原子の位置のように回折データだけでは決まりにくい量に、化学的に分かっている"
                "結合距離や結合角を「目標値 ± 標準偏差」として足します(値は固定しません)"
            )
        )
        self.act_profile = self._add_action(
            m_ref, tr("値を固定して決まり具合を調べる…"), self.open_profile_scan
        )
        self.act_profile.setToolTip(
            tr(
                "パラメータを 1 つ選び、いくつかの値に固定して残りを精密化し直します。残差がほとんど"
                "変わらない範囲(その量がデータで決まっている範囲)を esd と並べて示します"
            )
        )
        self.act_check = self._add_action(
            m_ref, tr("結果の確かさを調べる…"), self.open_stability_check
        )
        self.act_check.setToolTip(
            tr(
                "初期値を少しずらして解き直したときに同じ答えに戻るか、補正(選択配向、表面粗さなど)を"
                "変えたときに構造の値がどれだけ動くかを調べます"
            )
        )
        self.act_width_penalty = self._add_action(
            m_ref, tr("ピーク幅が負にならないよう拘束する(罰則)"), self._toggle_width_penalty
        )
        self.act_width_penalty.setCheckable(True)
        self.act_width_penalty.setToolTip(
            tr(
                "U, V, W(X, Y, Z、TOF の σ²)の組み合わせがデータ範囲で負にならないように精密化します。\n"
                "既定では GSAS-II と同じく負の範囲はその成分を 0 として計算し、結果の要約で知らせます。\n"
                "拘束すると Rwp が悪くなることがあります(装置の特性として意味のある U, V, W が要るとき用)"
            )
        )
        m_ref.addSeparator()
        self.act_mem = self._add_action(m_ref, tr("MEM 電子密度 / 核密度(&M)…"), self.run_mem)

        m_view = mb.addMenu(tr("表示(&V)"))
        m_view.addAction(self.param_dock.toggleViewAction())
        m_view.addAction(self.structure_dock.toggleViewAction())
        m_view.addAction(self.history_dock.toggleViewAction())
        m_view.addSeparator()
        self._build_language_menu(m_view)

        m_help = mb.addMenu(tr("ヘルプ(&H)"))
        self.act_guide = self._add_action(
            m_help, tr("利用者ガイド(&G)"), lambda: self.show_user_guide(), "F1"
        )
        self._add_action(
            m_help, tr("インストールと更新の説明"), lambda: self.show_user_guide("install.md")
        )
        self._add_action(m_help, tr("オンラインの説明書(GitHub)…"), self.open_online_guide)
        m_help.addSeparator()
        self._add_action(m_help, tr("パラメータ名の規則"), self.show_naming_help)
        m_help.addSeparator()
        self._add_action(m_help, tr("更新を確認(&U)…"), self.check_for_updates)
        self.act_auto_update = QAction(tr("起動時に更新を確認する"), self)
        self.act_auto_update.setCheckable(True)
        self.act_auto_update.setChecked(check_on_start(self.settings))
        self.act_auto_update.toggled.connect(
            lambda on: self.settings.setValue(SETTING_CHECK_ON_START, bool(on))
        )
        m_help.addAction(self.act_auto_update)
        m_help.addSeparator()
        self._add_action(m_help, tr("バージョン情報(&A)"), self.show_about)

        self._build_toolbar()

    def _build_language_menu(self, parent: QMenu) -> None:
        """表示 → 言語(日本語 / English / 中文)。設定に書き、次の起動から切り替わる。

        メニューの名前は 3 つの言語を並べて書く(読めない言語の画面でも見つけられるように)。
        """
        from kaisetsu.i18n import LANGUAGE_NAMES, LANGUAGES, current_language

        menu = parent.addMenu("言語 / Language / 语言")
        group = QActionGroup(self)
        group.setExclusive(True)
        self.language_actions: dict[str, QAction] = {}
        for code in LANGUAGES:
            act = QAction(LANGUAGE_NAMES[code], self)
            act.setCheckable(True)
            act.setChecked(code == current_language())
            act.triggered.connect(lambda _checked=False, c=code: self.choose_language(c))
            group.addAction(act)
            menu.addAction(act)
            self.language_actions[code] = act

    def choose_language(self, code: str) -> None:
        """表示の言語を設定に書く(次の起動から)。今の画面はそのまま。"""
        from kaisetsu.i18n import normalize_language

        code = normalize_language(code)
        self.settings.setValue("language", code)
        # 選んだ言語で知らせる(今の言語が読めない人が選ぶこともある)
        msg = {
            "ja": "表示の言語を日本語にしました。kaisetsu を起動し直すと切り替わります。",
            "en": "The display language is set to English. Restart kaisetsu to apply it.",
            "zh": "显示语言已设为中文。重新启动 kaisetsu 后生效。",
        }[code]
        self.log(msg)
        QMessageBox.information(self, "kaisetsu", msg)

    def _build_toolbar(self) -> None:
        tb = QToolBar(tr("メイン"))
        tb.setObjectName("mainToolbar")
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.addToolBar(tb)
        style = self.style()
        sp = QStyle.StandardPixmap

        def add(act: QAction, icon: QStyle.StandardPixmap, text: str) -> None:
            act.setIcon(style.standardIcon(icon))
            act.setIconText(text)
            tb.addAction(act)

        add(self.act_wizard, sp.SP_DialogHelpButton, tr("ウィザード"))
        add(self.act_load, sp.SP_DialogOpenButton, tr("データ読込"))
        add(self.act_add_phase, sp.SP_FileIcon, tr("CIF 追加"))
        add(self.act_instrument, sp.SP_FileDialogDetailedView, tr("装置設定"))
        add(self.act_background, sp.SP_FileDialogListView, tr("背景設定"))
        add(self.act_phase, sp.SP_FileDialogInfoView, tr("相の設定"))
        tb.addSeparator()
        add(self.act_calc, sp.SP_BrowserReload, tr("計算 (F5)"))
        add(self.act_refine, sp.SP_MediaPlay, tr("精密化 (F9)"))
        add(self.act_recipe, sp.SP_MediaSeekForward, tr("標準の手順で精密化"))
        add(self.act_search, sp.SP_MediaSkipForward, tr("自動探索"))
        add(self.act_stop, sp.SP_MediaStop, tr("中止"))
        tb.addSeparator()
        add(self.act_load_pdf, sp.SP_DirOpenIcon, tr("PDF 読込"))
        add(self.act_mem, sp.SP_ComputerIcon, tr("MEM"))
        tb.addSeparator()
        add(self.act_save, sp.SP_DialogSaveButton, tr("保存"))

    def _add_action(
        self,
        menu: QMenu,
        text: str,
        slot: Callable[[], Any],
        shortcut: str | QKeySequence.StandardKey | None = None,
    ) -> QAction:
        act = QAction(text, self)
        if shortcut is not None:
            act.setShortcut(QKeySequence(shortcut))
        act.triggered.connect(slot)
        menu.addAction(act)
        return act

    # ------------------------------------------------------------------
    # 表示更新
    # ------------------------------------------------------------------
    def log(self, text: str) -> None:
        self.log_view.appendPlainText(text)

    def _refresh_tree(self) -> None:
        # 作り直しても選択は残す(F5 や精密化のたびに、見ているヒストグラムの選択が外れないように)
        current = self.tree.currentItem()
        selected = current.data(0, Qt.ItemDataRole.UserRole) if current is not None else None
        self.tree.clear()
        root = QTreeWidgetItem([self.project.name or tr("プロジェクト")])
        root.setData(0, Qt.ItemDataRole.UserRole, ("project", None))
        self.tree.addTopLevelItem(root)
        phases = QTreeWidgetItem([tr("相")])
        root.addChild(phases)
        for ph in self.project.phases.values():
            st = ph.structure
            mode = "Pawley" if ph.pawley else ("Le Bail" if ph.le_bail else "")
            if mode:
                text = tr(
                    "{name}  ({sg}, {n} サイト、{mode})",
                    name=ph.name,
                    sg=symmetry_label(st),
                    n=st.n_sites,
                    mode=mode,
                )
            else:
                text = tr(
                    "{name}  ({sg}, {n} サイト)",
                    name=ph.name,
                    sg=symmetry_label(st),
                    n=st.n_sites,
                )
            item = QTreeWidgetItem([text])
            item.setData(0, Qt.ItemDataRole.UserRole, ("phase", ph.name))
            item.setToolTip(0, repr(st.lattice))
            phases.addChild(item)
        hists = QTreeWidgetItem([tr("ヒストグラム")])
        root.addChild(hists)
        for i, h in enumerate(self.project.histograms):
            if isinstance(h.instrument, TOFInstrument):
                label = tr(
                    "h{i}: {name}  (TOF 中性子 DIFC={difc:.0f}, {n} 点)",
                    i=i,
                    name=h.name,
                    difc=h.instrument.difc,
                    n=len(h.data),
                )
            else:
                rad = h.instrument.radiation
                kind = tr("中性子") if rad.is_neutron else tr("X 線")
                extra = ""
                if rad.wavelength2 is not None and rad.ratio2 > 0:
                    extra += " + Kα2"
                if rad.wavelength3 is not None and rad.ratio3 > 0:
                    extra += " + Kβ"
                label = tr(
                    "h{i}: {name}  ({kind} λ={wl:.4f} Å{extra}, {n} 点)",
                    i=i,
                    name=h.name,
                    kind=kind,
                    wl=rad.wavelength,
                    extra=extra,
                    n=len(h.data),
                )
            item = QTreeWidgetItem([label])
            item.setData(0, Qt.ItemDataRole.UserRole, ("hist", i))
            hists.addChild(item)
        if self.project.pdf_datasets:
            pdfs = QTreeWidgetItem([tr("PDF データ")])
            root.addChild(pdfs)
            for i, g in enumerate(self.project.pdf_datasets):
                kind = tr("中性子") if g.radiation == "neutron" else tr("X 線")
                item = QTreeWidgetItem(
                    [
                        tr(
                            "g{i}: {name}  ({kind}, Q_max={qmax:g}, r={rmin:.1f}〜{rmax:.1f} Å)",
                            i=i,
                            name=g.name,
                            kind=kind,
                            qmax=g.qmax,
                            rmin=g.r_min,
                            rmax=g.r_max,
                        )
                    ]
                )
                item.setData(0, Qt.ItemDataRole.UserRole, ("pdf", i))
                pdfs.addChild(item)
        self.tree.expandAll()
        if selected:
            for g in range(root.childCount()):
                group = root.child(g)
                for k in range(group.childCount()):
                    data = group.child(k).data(0, Qt.ItemDataRole.UserRole)
                    if data and tuple(data) == tuple(selected):
                        self.tree.setCurrentItem(group.child(k))

    def _refresh_params(self) -> None:
        self.param_filter.set_phase_names(self.project.phases.keys())
        self.param_model.set_params(self.project.params)

    def _refresh_plot(self) -> None:
        if self._running:
            # 実行中はワーカーと同じ Project を計算しない(配列の長さが変わって落ちる、numba の
            # 並行アクセスでプロセスが終了する)。ワーカーが送ってきた曲線だけを表示する
            self._show_live_curves()
            return
        if self.current_view == "pdf" and self.project.pdf_datasets:
            self.plot_stack.setCurrentWidget(self.pdf_plot)
            i = min(self.current_pdf, len(self.project.pdf_datasets) - 1)
            g = self.project.pdf_datasets[i]
            self.pdf_plot.set_data(g.data, (g.r_min, g.r_max))
            if self.project.phases:
                try:
                    res = self.project.calculate_pdf(i)
                except Exception as exc:
                    self.log(tr("PDF の計算に失敗しました: {error}", error=exc))
                    return
                self.pdf_plot.set_result(res, g.mask())
                rf = self.project.rfactors()
                r = rf[f"g{i}"]
                self.status_label.setText(
                    f"g{i} {g.name}: Rw = {100 * r.rwp:.3f}%  χ² = {r.chi2:.3f}"
                )
            return
        self.plot_stack.setCurrentWidget(self.plot)
        if not self.project.histograms:
            self.plot.set_data(None)
            return
        i = min(self.current_hist, len(self.project.histograms) - 1)
        h = self.project.histograms[i]
        if isinstance(h.instrument, TOFInstrument):
            self.plot.set_tof(h.instrument.difc)
            self.plot.set_data(h.data, None)
        else:
            self.plot.set_tof(None)
            self.plot.set_data(h.data, h.instrument.radiation.wavelength)
        self.plot.set_excluded(h.excluded)
        self.plot.set_fit_range(h.x_min, h.x_max)
        if self.project.phases:
            try:
                res = self.project.calculate(i)
            except Exception as exc:
                self.log(tr("計算に失敗しました: {error}", error=exc))
                return
            tables = {name: res.peaks[k] for k, name in enumerate(h.contributions)}
            ticks = {name: t.two_theta for name, t in tables.items()}
            self.plot.set_result(res, ticks, h.mask(), peak_tables=tables)
            rf = self.project.rfactors()
            self.status_label.setText(f"h{i} {h.name}: {rf[h.name]}")

    def _refresh_structure(self) -> None:
        name = self.current_phase
        if name not in self.project.phases:
            name = next(iter(self.project.phases), None)
        self.current_phase = name
        if name is None:
            self.structure_view.set_structure(None)
            return
        ph = self.project.phases[name]
        if not self._running:
            ph.sync()
        self.structure_view.set_structure(ph.structure)
        self.structure_dock.setWindowTitle(tr("構造: {name}", name=name))

    def _refresh_all(self) -> None:
        self.act_width_penalty.setChecked(bool(self.project.penalize_negative_widths))
        self._refresh_tree()
        self._refresh_params()
        self._refresh_plot()
        self._refresh_structure()
        self._update_model_actions()

    def _update_model_actions(self) -> None:
        """モデルの有無で決まるアクションの有効・無効(実行中は全部無効のまま)。"""
        if self._running:
            return
        has_model = bool(
            self.project.phases and (self.project.histograms or self.project.pdf_datasets)
        )
        self.act_refine.setEnabled(has_model)
        self.act_recipe.setEnabled(bool(self.project.phases and self.project.histograms))
        self.act_pdf_recipe.setEnabled(bool(self.project.phases and self.project.pdf_datasets))
        self.act_mem.setEnabled(bool(self.project.phases and self.project.histograms))
        self.act_search.setEnabled(bool(self.project.phases and self.project.histograms))
        self.act_profile.setEnabled(bool(self.project.phases and self.project.histograms))
        self.act_check.setEnabled(bool(self.project.phases and self.project.histograms))
        self.act_restraints.setEnabled(bool(self.project.phases))
        self.act_undo.setEnabled(self._undo_values is not None or self._undo_project is not None)

    def _show_live_curves(self) -> None:
        """精密化の実行中: 観測データと、ワーカーが最後に送ってきた計算曲線だけを描く。"""
        if self.current_view == "pdf" and self.project.pdf_datasets:
            self.plot_stack.setCurrentWidget(self.pdf_plot)
            i = min(self.current_pdf, len(self.project.pdf_datasets) - 1)
            g = self.project.pdf_datasets[i]
            self.pdf_plot.set_data(g.data, (g.r_min, g.r_max))
            pdfs = (self._last_curves or {}).get("pdf", [])
            if 0 <= i < len(pdfs):
                self.pdf_plot.update_curves(*pdfs[i])
            return
        self.plot_stack.setCurrentWidget(self.plot)
        if not self.project.histograms:
            self.plot.set_data(None)
            return
        i = min(self.current_hist, len(self.project.histograms) - 1)
        h = self.project.histograms[i]
        if isinstance(h.instrument, TOFInstrument):
            self.plot.set_tof(h.instrument.difc)
            self.plot.set_data(h.data, None)
        else:
            self.plot.set_tof(None)
            self.plot.set_data(h.data, h.instrument.radiation.wavelength)
        self.plot.set_excluded(h.excluded)
        self.plot.set_fit_range(h.x_min, h.x_max)
        hists = (self._last_curves or {}).get("hist", [])
        if 0 <= i < len(hists):
            self.plot.update_curves(*hists[i])

    # ------------------------------------------------------------------
    # 変更の有無(dirty)と実行中のガード
    # ------------------------------------------------------------------
    def is_dirty(self) -> bool:
        """保存していない変更があるか。"""
        return self._dirty

    def mark_dirty(self) -> None:
        """モデルを変えた(精密化、編集、データや相の追加、設定の変更)。窓のタイトルに * が付く。"""
        self._set_dirty(True)

    def _set_dirty(self, flag: bool) -> None:
        self._dirty = bool(flag)
        self.setWindowModified(self._dirty)

    def _forget_undo(self) -> None:
        """「直前の精密化の前に戻す」の記録を捨てる(装置・背景・範囲・相の設定やデータを変えたあと)。

        記録は精密化の前のパラメータの値・放射線・ハンプなので、あとから変えた設定の上に戻すと、
        足したハンプが消え、変えた波長が前の値になり、範囲を変えた背景に前の範囲の係数が入った
        (レビュー 2026-12-16 GA-3)。表の値の編集・除外領域・同位体は、記録に入っていないか、
        値を戻すだけで済むので残す(戻して、もう一度で戻せる)。
        """
        self._undo_values = None
        self._undo_project = None
        self.act_undo.setEnabled(False)

    def _discard_fit_record(self) -> None:
        """直近の精密化の esd と診断(未収束・相関・感度の無い変数)を捨てる。

        フィットに使う点や散乱長を変えたあとも残り、変えたあとのモデルの結果のように表と
        「結果の要約」に出ていた(レビュー 2026-12-16 GA-4 / RA-11)。
        """
        self.project.last_fit = None
        for p in self.project.params:
            p.esd = None
        # 表は描き直すだけ(作り直すと、図で除外を足すたびに表の選択とスクロール位置が戻る)
        self.table.viewport().update()

    def _on_param_edited(self, *args: object) -> None:
        """表で値か「精密化」のチェックが変えられた(`dataChanged` の引数は 左上, 右下, roles)。

        値を変えたら直近の計算パターンは使えないので捨てる。残すと、表示していないヒストグラムの
        Rwp と全体の Rwp が F5 の後も編集前のままだった(F5 は表示中のヒストグラムしか計算し直さ
        ない。レビュー 2026-12-12 C-21 / GM-6)。

        値を変えたときは直近の精密化の記録も捨てる。残すと、手で直したモデルに対して、結果の要約と
        残差の点検が前の精密化の注意(収束していない、ゼロ点と試料変位の相関、感度の無い変数)を
        出し続けた。チェックだけの変更では値は精密化の結果のままなので残す(レビュー 2026-12-16
        P-2)。
        """
        if not self._running:
            self.project.invalidate_results()
            if not is_check_only_change(args[2] if len(args) > 2 else None):
                self.project.last_fit = None
        self.mark_dirty()

    def is_running(self) -> bool:
        """精密化(ワーカー)の実行中か。"""
        return self._running

    def _set_running(self, flag: bool) -> None:
        """精密化の実行中は、モデルを変えるアクション・表の編集・除外領域の帯を全部止める。

        実行中も保存・読込・装置設定・表の編集などが有効だったので、ワーカーと同じ Project を
        UI 側から書き換えられ、精密化が失敗する・表とモデルの値が食い違う・numba の構成に
        よってはプロセスが終了していた(レビュー 2026-10-17 GUI #3)。
        """
        self._running = bool(flag)
        blocked = (
            self.act_new, self.act_open, self.act_save, self.act_save_as,
            self.act_export_pattern, self.act_export_reflections, self.act_export_cif,
            self.act_export_pdcif,
            self.act_load, self.act_add_phase, self.act_instrument, self.act_background,
            self.act_range, self.act_isotopes, self.act_phase, self.act_lattice, self.act_load_pdf,
            self.act_transform, self.act_wizard, self.act_sequence,
            self.act_calc, self.act_refine, self.act_recipe, self.act_pdf_recipe,
            self.act_search, self.act_profile, self.act_check, self.act_restraints,
            self.act_fix_all, self.act_undo, self.act_reset, self.act_residual,
            self.act_summary, self.act_width_penalty, self.act_mem,
            self.btn_vary_shown, self.btn_fix_shown, self.btn_reset_shown,
        )  # fmt: skip
        for a in blocked:
            a.setEnabled(not self._running)
        self.act_stop.setEnabled(self._running)
        self.param_model.set_read_only(self._running)
        self.plot.set_exclude_editable(not self._running)
        if not self._running:
            self._last_curves = None
            self._update_model_actions()

    def _on_tree_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, ref = data
        if kind == "hist":
            self.current_hist = int(ref)
            self.current_view = "hist"
            self._refresh_plot()
            self.filter_edit.setText(f"h{ref}:*")
        elif kind == "pdf":
            self.current_pdf = int(ref)
            self.current_view = "pdf"
            self._refresh_plot()
            self.filter_edit.setText(f"g{ref}:*")
        elif kind == "phase":
            self.current_phase = str(ref)
            self._refresh_structure()
            self.filter_edit.setText(f"{ref}:*")

    def _on_filter_text(self, text: str) -> None:
        """絞り込み欄を手で書き換えたら種類フィルタは外す(クイックボタンは後で付け直す)。"""
        self.param_filter.set_scope("all")
        self.param_filter.set_pattern(text)

    def _quick_filter(self, pattern: str, scope: str) -> None:
        self.filter_edit.setText(pattern)
        self.param_filter.set_scope(scope)

    def _set_vary_shown(self, flag: bool) -> None:
        if self._running:
            return
        for r in range(self.param_filter.rowCount()):
            src = self.param_filter.mapToSource(self.param_filter.index(r, 0))
            p = self.param_model.parameter(src.row())
            if p.tie is None and not p.locked:
                p.vary = flag
        self.param_model.refresh()
        self.mark_dirty()

    # ------------------------------------------------------------------
    # ファイル
    # ------------------------------------------------------------------
    def _install_project(
        self, project: Project, *, path: Path | None, dirty: bool, clear_log: bool
    ) -> None:
        """プロジェクトを差し替える唯一の経路(新規・開く・別のところで作った結果)。

        Ctrl+Z の記録を必ず消す。以前は「開く」と「新規」が消していなかったので、別の
        プロジェクトを開いた後の Ctrl+Z が前のプロジェクトの値(h0:inst:* など同じ名前)を
        書き込んでいた(レビュー 2026-10-17 GUI #7)。
        """
        self.project = project
        self.project_path = path
        self.current_hist = 0
        self.current_pdf = 0
        self.current_view = "hist" if project.histograms or not project.pdf_datasets else "pdf"
        self.current_phase = None
        self._undo_values = None
        self._undo_project = None
        self.act_undo.setEnabled(False)
        self._last_curves = None
        if clear_log:
            self.log_view.clear()
        self.history_plot.clear()
        # 前のプロジェクトの R 因子・「完了」の表示と絞り込みを残さない。絞り込みが "Ni:*" のまま
        # 別の相のプロジェクトを開くと、表が空に見えた(レビュー 2026-12-12 GM-10)
        self.status_label.setText(tr("データと相を読み込んでください"))
        self.progress_label.setText("")
        self.progress_label.setToolTip("")
        self.filter_edit.setText("")
        self.param_filter.set_scope("all")
        self._set_dirty(dirty)
        self._refresh_all()

    def new_project(self, *, confirm: bool = True) -> bool:
        """新規プロジェクト。保存していない変更があれば確認する。やめたら False。"""
        if self._running:
            return False
        if confirm and not self._confirm_discard():
            return False
        self._install_project(
            Project(tr("新規プロジェクト")), path=None, dirty=False, clear_log=True
        )
        return True

    def open_project(self) -> None:
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr("プロジェクトを開く"), self._last_dir(), _project_filter()
        )
        if path:
            self.open_project_file(path)

    def open_project_file(self, path: str) -> bool:
        if self._running:
            return False
        try:
            project, notes = load_project_with_notes(path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                tr("読み込みエラー"),
                tr("プロジェクトを読み込めませんでした:\n{error}", error=exc),
            )
            return False
        self._remember_dir(path)
        self._install_project(project, path=Path(path), dirty=False, clear_log=False)
        self.log(tr("プロジェクトを開きました: {path}", path=path))
        for line in self.project.log[-20:]:
            self.log("  " + line)
        if notes:
            QMessageBox.information(self, tr("古い版で保存されたプロジェクト"), "\n\n".join(notes))
        return True

    def save_project(self) -> bool:
        """保存する。失敗したらダイアログで知らせ、未保存のまま(False)。"""
        if self.project_path is None:
            return self.save_project_as()
        try:
            save_project(self.project, self.project_path)
        except Exception as exc:
            # 書けない場所(読み取り専用、OneDrive のロック、ディスクいっぱい)。以前はスロットの
            # 中で例外が出るだけで、配布物では何も見えなかった(レビュー 2026-10-17 GUI #2)
            log.exception("プロジェクトを保存できませんでした: %s", self.project_path)
            QMessageBox.critical(
                self,
                tr("保存エラー"),
                tr(
                    "プロジェクトを保存できませんでした:\n{path}\n\n{error}\n\n"
                    "別の場所に「名前を付けて保存」してください。",
                    path=self.project_path,
                    error=exc,
                ),
            )
            return False
        self._set_dirty(False)
        self.log(tr("保存しました: {path}", path=self.project_path))
        return True

    def save_project_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self, tr("名前を付けて保存"), self._last_dir(), _project_filter()
        )
        if not path:
            return False
        if not path.endswith(".json"):
            path += ".kaisetsu.json"
        previous = self.project_path
        self.project_path = Path(path)
        self._remember_dir(path)
        if not self.save_project():
            self.project_path = previous
            return False
        return True

    def export_pattern_csv(self) -> None:
        if self.current_view == "pdf" and self.project.pdf_datasets:
            self._export_pdf_csv()
            return
        title = tr("計算パターンを書き出す")
        if not self.project.histograms:
            # 以前は何も起きなかった(押しても反応が無いように見えた)
            QMessageBox.information(self, title, tr("先に回折データを読み込んでください"))
            return
        path, _ = QFileDialog.getSaveFileName(self, title, self._last_dir(), "CSV (*.csv)")
        if not path:
            return
        if self._write_export(
            title, path, lambda: write_pattern_csv(self.project, self.current_hist, path)
        ):
            self.log(tr("計算パターンを書き出しました: {path}", path=path))

    def _export_pdf_csv(self) -> None:
        title = tr("計算 G(r) を書き出す")
        path, _ = QFileDialog.getSaveFileName(self, title, self._last_dir(), "CSV (*.csv)")
        if not path:
            return
        if self._write_export(
            title, path, lambda: write_pdf_csv(self.project, self.current_pdf, path)
        ):
            self.log(tr("計算 G(r) を書き出しました: {path}", path=path))

    def export_reflections_csv(self) -> None:
        title = tr("反射リストを書き出す")
        if not self.project.histograms:
            QMessageBox.information(self, title, tr("先に回折データを読み込んでください"))
            return
        if not self.project.phases:
            QMessageBox.information(self, title, tr("先に CIF から相を追加してください"))
            return
        path, _ = QFileDialog.getSaveFileName(self, title, self._last_dir(), "CSV (*.csv)")
        if not path:
            return
        if self._write_export(
            title, path, lambda: write_reflections_csv(self.project, self.current_hist, path)
        ):
            self.log(tr("反射リストを書き出しました: {path}", path=path))

    def export_cif(self) -> None:
        title = tr("CIF に書き出す")
        if not self.project.phases:
            QMessageBox.information(self, title, tr("先に CIF から相を追加してください"))
            return
        name = self.current_phase or next(iter(self.project.phases))
        path, _ = QFileDialog.getSaveFileName(self, title, self._last_dir(), _cif_filter())
        if not path:
            return
        ph = self.project.phases[name]
        ph.sync()
        if self._write_export(title, path, lambda: write_structure(ph.structure, path)):
            self.log(tr("CIF を書き出しました: {path}", path=path))

    def export_pdcif(self) -> None:
        """結果を pdCIF(構造・パターン・計算値・精密化の条件)に書き出す。"""
        title = tr("pdCIF に書き出す")
        if not (self.project.phases and self.project.histograms):
            QMessageBox.information(
                self, title, tr("先に粉末データと相を読み込み、精密化をしてください")
            )
            return
        path, _ = QFileDialog.getSaveFileName(self, title, self._last_dir(), _cif_filter())
        if not path:
            return
        from kaisetsu.io.pdcif_export import write_pdcif

        if self._write_export(title, path, lambda: write_pdcif(self.project, path)):
            self.log(tr("pdCIF を書き出しました: {path}", path=path))

    def _write_export(self, title: str, path: str, write: Callable[[], object]) -> bool:
        """書き出す。書けなければ理由と対処を出して False(以前は例外の名前だけのエラーになった)。

        いちばん多いのは、前に書き出した CSV を Excel で開いたまま同じ名前で書き出すとき
        (Windows では開いているファイルに書けない)。
        """
        try:
            write()
        except OSError as exc:
            log.warning("書き出せませんでした: %s (%s)", path, exc)
            QMessageBox.critical(
                self,
                title,
                tr(
                    "書き出せませんでした:\n{path}\n\n{error}\n\n"
                    "同じ名前のファイルを Excel などで開いているときは、閉じてからやり直すか、"
                    "別の名前で書き出してください。",
                    path=path,
                    error=exc,
                ),
            )
            return False
        except Exception as exc:
            # モデルが計算できない(磁気形状因子の係数が無いイオンなど)
            log.warning("書き出せませんでした: %s (%s)", path, exc)
            QMessageBox.critical(self, title, tr("保存できませんでした:\n{error}", error=exc))
            return False
        self._remember_dir(path)
        return True

    def export_plot_image(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, tr("図を画像で保存"), self._last_dir(), _image_filter()
        )
        if not path:
            return
        if not path.lower().endswith((".png", ".svg")):
            path += ".png"
        widget = self.pdf_plot if self.plot_stack.currentWidget() is self.pdf_plot else self.plot
        try:
            widget.export_image(path)
        except Exception as exc:
            QMessageBox.critical(
                self, tr("画像の保存"), tr("保存できませんでした:\n{error}", error=exc)
            )
            return
        self._remember_dir(path)
        self.log(tr("図を保存しました: {path}", path=path))

    # ------------------------------------------------------------------
    # データ・相・装置
    # ------------------------------------------------------------------
    def load_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("回折データを読み込む"), self._last_dir(), DATA_FILTER
        )
        if not path:
            return
        self.load_data_file(path)

    def load_data_file(
        self,
        path: str,
        instrument: CWInstrument | TOFInstrument | None = None,
        sample: SampleGeometry | None = None,
        n_background: int = 8,
        bank: int | None = None,
        all_banks: bool = False,
    ) -> bool:
        """回折データを読み込んでヒストグラムを追加する。追加できたら True。

        複数 BANK の GSAS ファイルは、bank で上から何番目か(1 始まり。BANK 行に書いてある番号では
        ない)を指定するか、all_banks=True でバンクごとに
        ヒストグラムを追加する(装置・試料は複製する。TOF ならバンクごとに装置ダイアログを出す)。
        どちらも無いときは選択ダイアログを出す(ダイアログを出さずに読むなら bank=1 などを渡す)。
        装置を先に決めたウィザードからの呼び出しでも聞く
        (以前は instrument があると聞かずに 1 つ目だけを読み、ウィザードの「読み込むバンクは
        完了のあとで選びます」と食い違っていた。2 レンジの Bruker .raw で見つけた)。
        """
        if self._running:
            return False
        if all_banks or bank is None:
            from kaisetsu.io.readers import bank_numbers

            numbers = bank_numbers(path)
            n_banks = len(numbers)
            if n_banks > 1:
                if not all_banks:
                    from PySide6.QtWidgets import QInputDialog

                    items = [tr("バンク {k}", k=k) for k in numbers] + [
                        tr("すべてのバンク(バンクごとにヒストグラムを追加)")
                    ]
                    item, ok = QInputDialog.getItem(
                        self,
                        tr("バンクの選択"),
                        tr(
                            "このファイルには {n} 個の BANK(Bruker ではレンジ)があります:",
                            n=n_banks,
                        ),
                        items,
                        0,
                        False,
                    )
                    if not ok:
                        return False
                    idx = items.index(item)
                    if idx < n_banks:
                        bank = idx + 1
                    else:
                        all_banks = True
                if all_banks:
                    from dataclasses import replace

                    loaded = False
                    for k in range(1, n_banks + 1):
                        # TOF の装置はバンクごとに違う(difC、2θ)ので複製せず、バンクごとに聞く
                        # (Gemini のレビュー 2026-12-13)
                        per_bank = (
                            replace(instrument)
                            if instrument is not None and not isinstance(instrument, TOFInstrument)
                            else None
                        )
                        loaded = (
                            self.load_data_file(
                                path,
                                per_bank,
                                replace(sample) if sample is not None else None,
                                n_background,
                                bank=k,
                            )
                            or loaded
                        )
                    return loaded
        kwargs: dict[str, object] = {}
        if bank is not None:
            kwargs["bank"] = bank
        try:
            data = read_powder_data(path, **kwargs)
        except Exception as exc:
            QMessageBox.critical(
                self,
                tr("読み込みエラー"),
                tr("データを読み込めませんでした:\n{error}", error=exc),
            )
            return False
        few = too_few_points_message(data, Path(path).name)
        if few:
            # 形式を読み違えて 2〜10 点のゴミになっているのを、そのまま精密化させない
            QMessageBox.critical(self, tr("読み込みエラー"), few)
            return False
        n_scans = data.metadata.get("n_scans", 1)
        if bank is None and isinstance(n_scans, int) and n_scans > 1:
            self.log(
                tr(
                    "{file} には {n} 個のスキャンがあります。1 つ目を読みました"
                    "(2 つ目以降は、装置のソフトで別のファイルに書き出してください)",
                    file=Path(path).name,
                    n=n_scans,
                )
            )
        self._remember_dir(path)
        # 画面に出すのと、装置ファイルのバンクと照らすのは、BANK 行に書いてある番号
        number = _bank_number(data.metadata)
        if instrument is None and data.metadata.get("xunit") == "tof_us":
            from kaisetsu.gui.tof_dialog import TOFInstrumentDialog

            guess = _guess_tof_instrument(data.metadata)
            tdlg = TOFInstrumentDialog(guess, self, sample)
            tdlg.bank = number
            if bank is not None and number is not None:
                tdlg.setWindowTitle(tr("TOF 装置パラメータ(バンク {bank})", bank=number))
            if tdlg.exec() != TOFInstrumentDialog.DialogCode.Accepted:
                return False
            instrument = tdlg.result_instrument()
            sample = tdlg.result_sample()
        if instrument is None:
            dlg = InstrumentDialog(None, None, self)
            dlg.setWindowTitle(tr("このデータの装置と試料の設定"))
            dlg.bank = number
            dlg.apply_hints(data.metadata)
            if data.metadata.get("target"):
                self.log(
                    tr(
                        "ファイルから読み取り: ターゲット {target}, λ1 = {wavelength} Å",
                        target=data.metadata.get("target"),
                        wavelength=data.metadata.get("wavelength"),
                    )
                )
            if dlg.exec() != InstrumentDialog.DialogCode.Accepted:
                return False
            instrument, sample = dlg.result_instrument()
        h = self.project.add_histogram(data, instrument, sample, n_background=n_background)
        self.current_hist = len(self.project.histograms) - 1
        self.current_view = "hist"
        for pc in h.contributions.values():
            pc.scale = self._initial_scale(h)
        self.project.build_parameters()
        unit = " μs" if data.metadata.get("xunit") == "tof_us" else "°"
        n, x0, x1 = len(data), data.x[0], data.x[-1]
        if bank is not None:
            loaded_msg = tr(
                "データを読み込みました: {path} バンク {bank} ({n} 点, {x0:.3f}–{x1:.3f}{unit})",
                path=path,
                bank=bank if number is None else number,
                n=n,
                x0=x0,
                x1=x1,
                unit=unit,
            )
        else:
            loaded_msg = tr(
                "データを読み込みました: {path} ({n} 点, {x0:.3f}–{x1:.3f}{unit})",
                path=path,
                n=n,
                x0=x0,
                x1=x1,
                unit=unit,
            )
        self.log(loaded_msg)
        n_bad = data.metadata.get("n_nonfinite")
        if isinstance(n_bad, int) and n_bad > 0:
            self.log(
                "  "
                + tr(
                    "注意: 数値でない値(NaN / inf)の点が {n} 点ありました。"
                    "その点は重み 0 にして、フィットにも R 因子にも使いません",
                    n=n_bad,
                )
            )
        if data.metadata.get("decimal_comma"):
            self.log("  " + tr("小数点がカンマのファイルなので、カンマを小数点として読みました"))
        self._forget_undo()
        self.mark_dirty()
        self._refresh_all()
        return True

    def load_pdf_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("PDF データ G(r) を読み込む"), self._last_dir(), _pdf_filter()
        )
        if not path:
            return
        self.load_pdf_file(path)

    def load_pdf_file(self, path: str, options: dict[str, object] | None = None) -> None:
        try:
            data = read_pdf_data(path)
        except Exception as exc:
            QMessageBox.critical(
                self,
                tr("読み込みエラー"),
                tr("PDF データを読み込めませんでした:\n{error}", error=exc),
            )
            return
        self._remember_dir(path)
        if self.add_pdf_dataset(data, options):
            self.log(
                tr(
                    "PDF データを読み込みました: {path} ({n} 点, r = {r0:.2f}〜{r1:.2f} Å)",
                    path=path,
                    n=len(data),
                    r0=data.r[0],
                    r1=data.r[-1],
                )
            )

    def add_pdf_dataset(self, data: PDFData, options: dict[str, object] | None = None) -> bool:
        """PDF データセットを追加する。条件のダイアログをキャンセルしたら False。"""
        if options is None:
            from kaisetsu.gui.pdf_dialogs import PDFDataDialog

            dlg = PDFDataDialog(data, self)
            if dlg.exec() != PDFDataDialog.DialogCode.Accepted:
                return False
            options = dlg.values()
        qmin_opt = options.get("qmin")
        lorch_opt = options.get("lorch")
        self.project.add_pdf(
            data,
            str(options.get("radiation", "xray")),
            qmax=float(options.get("qmax", 0.0)),
            qmin=float(qmin_opt) if isinstance(qmin_opt, int | float) else None,
            qdamp=float(options.get("qdamp", 0.0)),
            qbroad=float(options.get("qbroad", 0.0)),
            lorch=lorch_opt if isinstance(lorch_opt, bool) else None,
            r_min=options.get("r_min"),
            r_max=options.get("r_max"),
        )
        self.current_pdf = len(self.project.pdf_datasets) - 1
        self.current_view = "pdf"
        self._forget_undo()
        self.mark_dirty()
        self._refresh_all()
        return True

    def transform_iq(self) -> None:
        from kaisetsu.gui.pdf_dialogs import TransformDialog

        comp = ""
        if self.project.phases:
            st = next(iter(self.project.phases.values())).structure
            comp = "".join(f"{el}{n:g}" if n != 1 else el for el, n in st.composition().items())
        dlg = TransformDialog(self, comp)
        if dlg.exec() != TransformDialog.DialogCode.Accepted:
            return
        data = dlg.pdf_data()
        if data is None:
            return
        for line in dlg.result.log if dlg.result else []:
            self.log("  " + line)
        settings = dlg.settings()
        # 変換の記録(データの上限で切った Q_max、Q_min、Lorch 窓の有無)をフィットにも引き継ぐ
        self.add_pdf_dataset(
            data,
            {
                "radiation": settings.radiation,
                "qmax": data.metadata.get("qmax", settings.qmax),
                "qmin": data.metadata.get("qmin", settings.qmin),
                "lorch": data.metadata.get("lorch", settings.lorch),
                "qdamp": 0.04,
                "qbroad": 0.0,
                "r_min": 1.0,
                "r_max": float(data.r[-1]),
            },
        )
        self.log(tr("I(Q) から G(r) を作ってプロジェクトに追加しました: {name}", name=data.name))

    def add_phase_from_cif(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("CIF から相を追加"), self._last_dir(), _cif_filter()
        )
        if not path:
            return
        self.add_phase_file(path)

    def add_phase_file(self, path: str, name: str | None = None) -> bool:
        """CIF から相を追加する。追加できたら True。"""
        if self._running:
            return False
        notes: list[str] = []
        try:
            st = read_structure(path, warnings=notes)
        except Exception as exc:
            QMessageBox.critical(
                self, tr("読み込みエラー"), tr("CIF を読み込めませんでした:\n{error}", error=exc)
            )
            return False
        self._remember_dir(path)
        if name is None:
            default = safe_phase_name(st.name or Path(path).stem)
            dlg = PhaseNameDialog(default, self)
            if dlg.exec() != PhaseNameDialog.DialogCode.Accepted:
                return False
            name = dlg.value() or default
        if name in self.project.phases:
            QMessageBox.warning(self, tr("重複"), tr("相 {name!r} はすでにあります", name=name))
            return False
        try:
            self.project.add_phase(st, name=name)
        except ValueError as exc:
            # 相の名前に使えない文字(: * ? [ ])や予約語(bkg、h0 など)。以前は例外が漏れて
            # 「kaisetsu のエラー」になった(レビュー 2026-12-12 GM-14)
            QMessageBox.critical(
                self, tr("相の追加"), tr("相を追加できませんでした:\n{error}", error=exc)
            )
            return False
        for h in self.project.histograms:
            h.contributions[name].scale = self._initial_scale(h)
        self.project.build_parameters()
        self.current_phase = name
        self.log(
            tr(
                "相を追加しました: {name} ({sg}, {lattice})",
                name=name,
                sg=symmetry_label(st),
                lattice=st.lattice,
            )
        )
        for note in notes:
            self.log("  " + tr("注意: {note}", note=note))
        if notes:
            # 原点選択の推定、分数座標の解釈、特殊位置への乗せ直し、多重度の不一致など
            self._inform(
                tr("CIF の読み込みで注意があります"),
                "\n\n".join(notes)
                + "\n\n"
                + tr("組成や多重度が論文と違うときは、ここを確認してください。"),
            )
        self._forget_undo()
        self.mark_dirty()
        self._refresh_all()
        return True

    def _initial_scale(self, h: HistogramEntry) -> float:
        """観測強度の大きさからスケール因子の粗い初期値を作る。"""
        pc_list = list(h.contributions.values())
        if not pc_list:
            return 1.0
        save = [pc.scale for pc in pc_list]
        try:
            for pc in pc_list:
                pc.scale = 1.0
            res = self.project.calculate(self.project.histograms.index(h))
            peak = np.nanmax(res.y_bragg)
            obs = np.nanmax(h.data.y - np.median(h.data.y))
            return float(obs / peak) if peak > 0 else 1.0
        except Exception:
            return 1.0
        finally:
            # 計算が失敗しても、試しに 1 にした他の相のスケールは必ず戻す(以前は戻さずに抜け、
            # 精密化済みの相のスケールが 1 になった。レビュー 2026-12-16 GA-9)
            for pc, s in zip(pc_list, save, strict=True):
                pc.scale = s

    def edit_background(self) -> None:
        if not self.project.histograms:
            QMessageBox.information(self, tr("背景"), tr("先に回折データを読み込んでください"))
            return
        h = self.project.histograms[self.current_hist]
        dlg = BackgroundDialog(
            h.background.order,
            getattr(h.background, "kind", "chebyshev"),
            len(h.humps),
            (float(h.data.x[0]), float(h.data.x[-1])),
            self,
            x_unit="μs" if isinstance(h.instrument, TOFInstrument) else "deg",
        )
        if dlg.exec() != BackgroundDialog.DialogCode.Accepted:
            return
        st = dlg.settings()
        kind = str(st["kind"])
        n_terms = int(st["n_terms"])
        estimate = bool(st["estimate"])
        same_kind = kind == getattr(h.background, "kind", "chebyshev")
        self.project.reset_background(self.current_hist, n_terms, estimate, kind=kind)
        n_humps = int(st["n_humps"])
        old = len(h.humps)
        # 数を変えても、精密化済みのハンプは残す。減らすときは後ろから外し、増やすときは足す分
        # だけ置く(以前は全部捨てて置き直した。レビュー 2026-12-12 GD-8)
        if n_humps < old:
            del h.humps[n_humps:]
            self.project.build_parameters()
        elif n_humps > old:
            center = float(st["hump_center"])
            fwhm = float(st["hump_fwhm"])
            span = float(h.data.x[-1] - h.data.x[0])
            add = n_humps - old
            for k in range(add):
                c = center + (k - 0.5 * (add - 1)) * min(fwhm, span / max(add, 1))
                i = int(np.clip(np.searchsorted(h.data.x, c), 0, len(h.data.x) - 1))
                height = max(float(h.data.y[i] - h.background(h.data.x[i])), 0.0) * 0.5
                self.project.add_hump(self.current_hist, c, fwhm, height)
        label = tr("固定点補間") if kind == "points" else "Chebyshev"
        if estimate:
            how = tr("観測から推定し直し")
        else:
            how = tr("係数は引き継ぎ") if same_kind else tr("いまの背景の形を引き継ぎ")
        # 項数は実際にできた数を出す(固定点補間は 2 点以上になる。以前は頼んだ数を出していて、
        # 1 を選ぶと「1 項」と出て表には 2 本あった。レビュー 2026-12-16 GB-15)
        text = tr(
            "背景を {label} {n} 項にしました({how})", label=label, n=h.background.order, how=how
        )
        if n_humps:
            text += tr("、ハンプ {n} 個", n=n_humps)
        self.log(text)
        self._forget_undo()
        self.mark_dirty()
        self._refresh_all()

    def edit_isotopes(self) -> None:
        """中性子の同位体を選ぶ(散乱長を同位体の値にする。実データでの確認 2026-12-12)。"""
        if not self.project.histograms:
            QMessageBox.information(self, tr("同位体"), tr("先に回折データを読み込んでください"))
            return
        h = self.project.histograms[self.current_hist]
        if not h.is_neutron:
            QMessageBox.information(
                self,
                tr("同位体"),
                tr("同位体の選択は中性子のデータで使います(X 線は元素で決まります)"),
            )
            return
        if not h.contributions:
            QMessageBox.information(self, tr("同位体"), tr("先に CIF から相を追加してください"))
            return
        from kaisetsu.crystal.atoms import normalize_species, split_species
        from kaisetsu.gui.isotope_dialog import IsotopeDialog

        elements = sorted(
            {
                split_species(normalize_species(site.species))[0]
                for name in h.contributions
                for site in self.project.phases[name].structure.sites
            }
        )
        dlg = IsotopeDialog(elements, dict(h.isotopes), self)
        if dlg.exec() != IsotopeDialog.DialogCode.Accepted:
            return
        # ダイアログに出した元素だけを入れ替える(他の相・スクリプトで選んだ分は残す)
        sel = {el: iso for el, iso in h.isotopes.items() if el not in dlg.combos}
        sel.update(dlg.selection())
        if sel == h.isotopes:
            return
        h.isotopes = sel
        h.result = None
        # 天然の散乱長での精密化の診断・esd は使えない(以前は診断だけ消して、表の esd は残った。
        # レビュー 2026-12-16 RA-11)
        self._discard_fit_record()
        what = tr("、").join(f"{el} → {iso}" for el, iso in sel.items()) or tr("すべて天然")
        self.log(tr("h{i}: 中性子の同位体を {what} にしました", i=self.current_hist, what=what))
        self.mark_dirty()
        self._refresh_all()

    def edit_magnetic_form(self) -> None:
        """磁気モーメントのあるサイトの、磁気形状因子のイオンとランデの g 因子を選ぶ。"""
        title = tr("磁気形状因子の設定")
        if not self.project.phases:
            self._inform(title, tr("先に CIF から相を追加してください"))
            return
        if self._running:
            self._inform(title, tr("精密化の実行中は使えません(Esc で中止)"))
            return
        name = self.current_phase or next(iter(self.project.phases))
        sites = [s for s in self.project.phases[name].structure.sites if s.moment is not None]
        if not sites:
            self._inform(
                title,
                tr(
                    "相 {name} には磁気モーメントがありません。磁気構造は、磁気対称操作とモーメントの"
                    "書かれた magCIF(.mcif)を「CIF から相を追加」で読み込むと使えます",
                    name=name,
                ),
            )
            return
        from kaisetsu.gui.magnetic_dialog import MagneticFormDialog

        dlg = MagneticFormDialog(sites, self)
        if dlg.exec() != MagneticFormDialog.DialogCode.Accepted:
            return
        chosen = dlg.selection()
        changed: list[str] = []
        for site in sites:
            if site.label not in chosen:
                continue
            ion, g = chosen[site.label]
            if ion == site.magnetic_ion and abs(g - site.lande_g) < 1e-9:
                continue
            site.magnetic_form = ion
            site.lande_g = g
            changed.append(f"{site.label}: {ion}, g = {g:.4f}")
        if not changed:
            return
        # 形状因子を変える前の値に戻しても、形状因子は変えたままになる。直近の精密化の esd と診断も
        # 変える前のモデルのもの
        self.project.invalidate_results()
        self._forget_undo()
        self._discard_fit_record()
        self.mark_dirty()
        self.log(
            tr("相 {name} の磁気形状因子を変えました: {what}", name=name, what="; ".join(changed))
        )
        self._refresh_all()

    def edit_satellite_order(self) -> None:
        """変調構造の相の、計算に入れる衛星反射の次数の上限を変える。"""
        title = tr("衛星反射の次数")
        if not self.project.phases:
            self._inform(title, tr("先に CIF から相を追加してください"))
            return
        if self._running:
            self._inform(title, tr("精密化の実行中は使えません(Esc で中止)"))
            return
        modulated = [n for n, ph in self.project.phases.items() if ph.structure.is_modulated]
        name = self.current_phase if self.current_phase in modulated else None
        if name is None and modulated:
            name = modulated[0]
        if name is None:
            self._inform(
                title,
                tr(
                    "変調構造の相がありません。変調構造は、変調ベクトルと超空間の対称操作の"
                    "書かれた CIF を「CIF から相を追加」で読み込むと使えます"
                ),
            )
            return
        mod = self.project.phases[name].structure.modulation
        assert mod is not None
        value = self._ask_satellite_order(name, mod.max_order)
        if value is None or value == mod.max_order:
            return
        mod.max_order = value
        self.project.invalidate_results()
        self._forget_undo()
        self._discard_fit_record()
        self.mark_dirty()
        self.log(tr("相 {name} の衛星反射を {order} 次まで計算します", name=name, order=value))
        self._refresh_all()

    def _ask_satellite_order(self, name: str, current: int) -> int | None:
        """次数の上限を尋ねる(取り消しなら None)。"""
        from PySide6.QtWidgets import QInputDialog

        value, ok = QInputDialog.getInt(
            self,
            tr("衛星反射の次数"),
            tr("相 {name} で計算に入れる衛星反射の次数の上限", name=name),
            current,
            1,
            6,
        )
        return int(value) if ok else None

    def edit_instrument(self) -> None:
        if not self.project.histograms:
            QMessageBox.information(self, tr("装置"), tr("先に回折データを読み込んでください"))
            return
        h = self.project.histograms[self.current_hist]
        if isinstance(h.instrument, TOFInstrument):
            from kaisetsu.gui.tof_dialog import TOFInstrumentDialog

            tdlg = TOFInstrumentDialog(h.instrument, self, h.sample)
            # 複数バンクの .instprm を読むときは、このヒストグラムのバンクを読む(以前は読み込みの
            # ときだけ渡していて、あとから開くと常にバンク 1 を読んだ。レビュー 2026-12-16 GB-3)
            tdlg.bank = _bank_number(h.data.metadata)
            if tdlg.exec() != TOFInstrumentDialog.DialogCode.Accepted:
                return
            tinst, tsmp = tdlg.result_instrument(), tdlg.result_sample()
            if tinst == h.instrument and tsmp == h.sample:
                # 開いて OK を押しただけ(CW と同じ。レビュー 2026-10-18 H5)
                self.log(tr("装置パラメータは変更なし"))
                return
            h.instrument = tinst
            h.sample = tsmp
            self.project.build_parameters()
            self.log(tr("TOF 装置パラメータを更新しました"))
            self._forget_undo()
            self.mark_dirty()
            self._refresh_all()
            return
        dlg = InstrumentDialog(h.instrument, h.sample, self)
        dlg.bank = _bank_number(h.data.metadata)
        if dlg.exec() != InstrumentDialog.DialogCode.Accepted:
            return
        inst, smp = dlg.result_instrument()
        if inst == h.instrument and smp == h.sample:
            # 開いて OK を押しただけ: 書き戻すと精密化した値が表示桁に丸まり esd も消える
            self.log(tr("装置パラメータは変更なし"))
            return
        h.instrument = inst
        h.sample = smp
        self.project.build_parameters()
        self.log(tr("装置パラメータを更新しました"))
        self._forget_undo()
        self.mark_dirty()
        self._refresh_all()

    def edit_range(self) -> None:
        """データ範囲と除外領域を数値で編集する。"""
        if not self.project.histograms:
            QMessageBox.information(
                self, tr("データ範囲"), tr("先に回折データを読み込んでください")
            )
            return
        from kaisetsu.gui.range_dialog import RangeDialog

        i = min(self.current_hist, len(self.project.histograms) - 1)
        h = self.project.histograms[i]
        dlg = RangeDialog(h, self)
        if dlg.exec() != RangeDialog.DialogCode.Accepted:
            return
        x_min, x_max, ranges = dlg.values()
        if (x_min, x_max) == (h.x_min, h.x_max) and ranges == list(h.excluded):
            return  # 何も変えずに OK(未保存の印も付けない。GM-8)
        if not self._range_keeps_points(h, x_min, x_max, ranges):
            return
        if (x_min, x_max) != (h.x_min, h.x_max):
            # 範囲を変えると Chebyshev 背景の係数が新しい定義域に書き直されるので、前の値には
            # 戻せない。除外領域だけの変更は、図の上で足したときと同じく記録を残す
            # (レビュー 2026-12-16 GA-3)
            self._forget_undo()
        self.project.set_range(i, x_min, x_max)
        h.set_excluded(ranges)
        if h.excluded:
            regions = tr("、").join(tr("{lo:g}〜{hi:g}", lo=a, hi=b) for a, b in h.excluded)
            self.log(
                tr(
                    "h{i}: 範囲 {lo:g}〜{hi:g}、除外領域 {regions}",
                    i=i,
                    lo=x_min,
                    hi=x_max,
                    regions=regions,
                )
            )
        else:
            self.log(tr("h{i}: 範囲 {lo:g}〜{hi:g}、除外領域 なし", i=i, lo=x_min, hi=x_max))
        self.mark_dirty()
        self._refresh_all()

    def _toggle_width_penalty(self, _checked: bool = False) -> None:
        flag = self.act_width_penalty.isChecked()
        if flag == bool(self.project.penalize_negative_widths):
            return
        self.project.penalize_negative_widths = flag
        if flag:
            self.log(tr("ピーク幅が負にならない拘束を有効にしました(次の精密化から)"))
        else:
            self.log(tr("ピーク幅が負にならない拘束を無効にしました"))
        self.mark_dirty()

    def _range_keeps_points(
        self,
        h: HistogramEntry,
        x_min: float,
        x_max: float,
        ranges: list[tuple[float, float]],
        minimum: int = 20,
    ) -> bool:
        """範囲・除外領域を変えた後もフィットに使える点が残るか。残らなければ知らせて False。"""
        from kaisetsu.refine.project import merge_ranges

        x = h.data.x
        assert h.data.weight is not None
        m = (x >= x_min) & (x <= x_max) & (h.data.weight > 0)
        for lo, hi in merge_ranges(ranges):
            m &= ~((x >= lo) & (x <= hi))
        n = int(np.count_nonzero(m))
        if n >= minimum:
            return True
        QMessageBox.warning(
            self,
            tr("データ範囲"),
            tr(
                "この設定ではフィットに使える点が {n} 点しか残りません(最低 {minimum} 点)。"
                "範囲か除外領域を見直してください。",
                n=n,
                minimum=minimum,
            ),
        )
        return False

    def _current_histogram(self) -> tuple[int, HistogramEntry] | None:
        if not self.project.histograms or self.current_view != "hist":
            return None
        i = min(self.current_hist, len(self.project.histograms) - 1)
        return i, self.project.histograms[i]

    def _on_exclude_requested(self, lo: float, hi: float) -> None:
        """図の上で Shift + ドラッグされた範囲を除外領域に加える。"""
        cur = self._current_histogram()
        if cur is None or self._running:
            return
        i, h = cur
        if not self._range_keeps_points(h, h.x_min, h.x_max, [*h.excluded, (lo, hi)]):
            return
        h.set_excluded([*h.excluded, (lo, hi)])
        self._discard_fit_record()
        self.log(
            tr("h{i}: {lo:.3f}〜{hi:.3f} を除外しました(帯の右クリックで解除)", i=i, lo=lo, hi=hi)
        )
        self.mark_dirty()
        self._refresh_plot()

    def _on_excluded_changed(self, ranges: list) -> None:  # type: ignore[type-arg]
        """帯の移動・削除を反映する。"""
        cur = self._current_histogram()
        if cur is None or self._running:
            return
        _, h = cur
        before = list(h.excluded)
        h.set_excluded([(float(a), float(b)) for a, b in ranges])
        if h.excluded != before:
            self._discard_fit_record()
        self.mark_dirty()
        self._refresh_plot()

    def edit_phase(self) -> None:
        if not self.project.phases:
            QMessageBox.information(self, tr("相の設定"), tr("先に CIF から相を追加してください"))
            return
        from kaisetsu.gui.phase_dialog import PhaseDialog

        name = self.current_phase or next(iter(self.project.phases))
        hists = self.project.histograms
        hist = min(self.current_hist, max(len(hists) - 1, 0))
        if hists and name not in hists[hist].contributions:
            # 表示中のヒストグラムがこの相を含まない(相を限って足したヒストグラム)。相を含む
            # ヒストグラムの設定を出す(以前は KeyError で開けなかった。レビュー 2026-12-16 GA-7)
            hist = next((i for i, h in enumerate(hists) if name in h.contributions), hist)
        dlg = PhaseDialog(self.project, name, hist, self)
        if dlg.exec() != PhaseDialog.DialogCode.Accepted:
            return
        for line in dlg.apply():
            self.log(line)
        if not dlg.changed:
            # 何も変えずに OK(未保存の印を付けない。レビュー 2026-12-16 GA-12)
            return
        self._forget_undo()
        self.mark_dirty()
        self._refresh_all()

    # ------------------------------------------------------------------
    # 精密化
    # ------------------------------------------------------------------
    def recalculate(self) -> None:
        if self._running:
            return
        # 木の表示(Kα2 / Kβ の有無、TOF の DIFC)も今のモデルに合わせる。精密化・F5・Ctrl+Z では
        # 作り直していなかったので、標準手順が Kα2 を外しても「+ Kα2」のままだった
        # (レビュー 2026-12-16 GA-10)
        self._refresh_tree()
        self._refresh_plot()
        self._refresh_structure()  # 表で直した座標を 3D 表示にも反映する
        self._log_rfactors()

    def _log_rfactors(self) -> None:
        """いまのモデルの R 因子をログに出す(相かデータが無ければ何もしない)。"""
        if not (self.project.phases and (self.project.histograms or self.project.pdf_datasets)):
            return
        try:
            rf = self.project.rfactors()["total"]
        except Exception:
            # 計算できない理由は、図を描き直すところ(_refresh_plot)がログに出している
            # (磁気形状因子の係数が無いイオンなど)。ここで例外を外に漏らさない
            return
        self.log(tr("計算: {rf}", rf=rf))

    def fix_all(self) -> None:
        if self._running:
            return
        self.project.fix_all()
        self.param_model.refresh()
        self.mark_dirty()

    def undo_refine(self) -> None:
        """直前の精密化(または初期値に戻す操作)の前の値に戻す。もう一度でやり直し。"""
        if self._undo_values is None and self._undo_project is None:
            return
        if self._running:
            QMessageBox.information(self, tr("戻す"), tr("精密化の実行中は戻せません(Esc で中止)"))
            return
        if self._undo_project is not None:
            # 自動探索の結果の反映は、背景の項数や配向の軸など値以外も変えるので、
            # プロジェクトごと入れ替える(もう一度で探索のあとに戻る)
            previous, self._undo_project = self._undo_project, self.project
            self._swap_project(previous)
            self.log(
                tr(
                    "結果を反映する前のプロジェクトに戻しました。"
                    "もう一度「直前の精密化の前に戻す」を選ぶと、反映したあとに戻ります"
                )
            )
            return
        assert self._undo_values is not None
        current = UndoState.capture(self.project)
        # 値だけでなく Kα2 の比とハンプも戻す(標準手順が変える。レビュー 2026-12-12 GM-3)。
        # 標準手順の張った拘束・上下限・「精密化」のチェックと、Le Bail / Pawley の抽出強度の表も
        # (レビュー 2026-12-16 RA-2 / RA-3)
        names = self._undo_values.restore(self.project)
        self._undo_values = current
        self.log(
            tr(
                "直前の精密化の前の値に戻しました({n} 個)。"
                "もう一度「直前の精密化の前に戻す」を選ぶと、戻す前の値に戻ります",
                n=len(names),
            )
        )
        self.mark_dirty()
        self._after_restore()

    def reset_to_initial(self, *, confirm: bool = True) -> None:
        """全パラメータを初期値(読み込んだとき・設定し直したときの値)に戻す。

        confirm はキーワード専用。位置引数だと、メニューの QAction.triggered が渡す
        checked(False)が confirm に入り、確認なしで戻していた(レビュー 2026-12-16 GA-1)。
        """
        if not any(True for _ in self.project.params):
            return
        if self._running:
            QMessageBox.information(self, tr("戻す"), tr("精密化の実行中は戻せません(Esc で中止)"))
            return
        if confirm:
            ans = QMessageBox.question(
                self,
                tr("初期値に戻す"),
                tr(
                    "すべてのパラメータを初期値(データ・CIF を読み込んだときの値)に戻します。\n"
                    "精密化の結果は失われます(Ctrl+Z で戻す前の値に戻せます)。よろしいですか?"
                ),
            )
            if ans != QMessageBox.StandardButton.Yes:
                return
        self._undo_values = UndoState.capture(self.project)
        self._undo_project = None
        self.act_undo.setEnabled(True)
        # 標準手順が付けた拘束(軽原子の U_iso の共通化)と下限も外す。GUI には拘束を外す操作が
        # 無いので、値だけ戻すと共通のまま残り、読み込んだときの状態にならなかった
        dropped = self.project.drop_added_constraints()
        # 重みを計算値から作る切り替え(カウントの少ないデータで標準の手順が入れる)も戻す。
        # 残したままだと、初期値からの手動の精密化が、モデルがまだ合っていないうちから
        # 計算値からの重みで走る
        switched = [h for h in self.project.histograms if h.model_weights]
        for h in switched:
            h.model_weights = False
            h.frozen_weight = None
        names = self.project.reset_to_initial()
        self.log(
            tr(
                "すべてのパラメータを初期値に戻しました({n} 個)。Ctrl+Z で戻す前の値に戻せます",
                n=len(names),
            )
        )
        if dropped:
            self.log(
                tr(
                    "標準の手順が付けた拘束と上下限も外しました({n} 個)",
                    n=len(dropped),
                )
            )
        if switched:
            self.log(tr("点ごとの重みも、観測のカウントから作るものに戻しました"))
        self.mark_dirty()
        self._after_restore()

    def _reset_shown(self) -> None:
        """表に表示中(絞り込み後)のパラメータだけ初期値に戻す。"""
        if self._running:
            return
        names = []
        for r in range(self.param_filter.rowCount()):
            src = self.param_filter.mapToSource(self.param_filter.index(r, 0))
            names.append(self.param_model.parameter(src.row()).name)
        if not names:
            return
        self._undo_values = UndoState.capture(self.project)
        self._undo_project = None
        self.act_undo.setEnabled(True)
        done = self.project.reset_to_initial(names)
        self.log(
            tr(
                "表示中の {n} 個のパラメータを初期値に戻しました(Ctrl+Z で戻す前に戻せます)",
                n=len(done),
            )
        )
        self.mark_dirty()
        self._after_restore()

    def _after_restore(self) -> None:
        # 戻すときにハンプが変わると Project がパラメータ集合を作り直す(UndoState.restore)。
        # 表に今の集合を渡し直す(refresh だけだと古い集合を表示し続け、編集が効かない)
        self._refresh_params()
        self._refresh_tree()  # 戻した Kα2 の比を木の表示にも(GA-10)
        self._refresh_plot()
        self._refresh_structure()
        self._log_rfactors()

    def refine(self) -> None:
        if not self.project.params.free():
            QMessageBox.information(
                self,
                tr("精密化"),
                tr(
                    "精密化するパラメータが選ばれていません。\n"
                    "表の「精密化」列にチェックを入れるか、標準の手順を使ってください。"
                ),
            )
            return
        self._start_worker(RefineWorker(self.project, None, max_cycles=20))

    def refine_recipe(self) -> None:
        dlg = RecipeDialog(list(self.project.phases), self)
        if dlg.exec() != RecipeDialog.DialogCode.Accepted:
            return
        self._start_worker(RefineWorker(self.project, dlg.recipe()))

    def refine_pdf_recipe(self) -> None:
        from kaisetsu.gui.pdf_dialogs import PDFRecipeDialog

        dlg = PDFRecipeDialog(list(self.project.phases), self)
        if dlg.exec() != PDFRecipeDialog.DialogCode.Accepted:
            return
        self.current_view = "pdf"
        self._refresh_plot()
        self._start_worker(RefineWorker(self.project, dlg.recipe()))

    def run_recipe(
        self,
        recipe: Recipe,
        companion: Callable[[Callable[[str], None]], str] | None = None,
    ) -> None:
        """レシピを別スレッドで走らせる。companion はレシピの後に走らせる付随処理"""
        self._start_worker(RefineWorker(self.project, recipe, companion=companion))

    def _start_worker(self, worker: RefineWorker) -> None:
        if self._running or (self._thread is not None and self._thread.isRunning()):
            QMessageBox.information(self, tr("精密化"), tr("すでに精密化が実行中です"))
            return
        self._worker = worker
        self._undo_values = UndoState.capture(self.project)
        self._undo_project = None
        self._thread = RefineThread(worker, self)
        worker.progress.connect(self.log)
        worker.iteration.connect(self._on_iteration)
        worker.step_started.connect(self._on_step_started)
        worker.finished.connect(self._on_refine_finished)
        self._set_running(True)
        self.progress_label.setText(tr("精密化中…"))
        self.progress_bar.show()
        self.history_plot.clear()
        self.history_dock.show()
        if self._history_shares_param_tab():
            # 走っている間は表を触れないので、同じ場所の χ² の推移を前に出す(終わったら表に戻す)
            self.history_dock.raise_()
        n_free = len(self.project.params.free())
        if worker.recipe is None:
            names = ", ".join(self.project.params.free_names()[:12]) + (" …" if n_free > 12 else "")
            self.log(tr("精密化を開始({n} 変数): {names}", n=n_free, names=names))
        else:
            self.log(
                tr(
                    "手順 '{name}' で精密化を開始({n} 段階)",
                    name=tr(worker.recipe.name),
                    n=len(worker.recipe.steps_for(self.project)),
                )
            )
        self._thread.start()

    def _on_step_started(self, name: str) -> None:
        """レシピの段階が始まった: χ² の推移に区切りを入れる(段階名は表示の言語で)。

        段階名は手順の中の識別子でもあるので、ワーカーはそのまま送り、表示するところで訳す。
        """
        self.history_plot.mark_step(tr(name))

    def _on_iteration(self, iteration: int, chi2: float, curves: object) -> None:
        if not self._close_requested:
            self.progress_label.setText(
                tr("精密化中: 反復 {iteration}  χ² = {chi2:.3f}", iteration=iteration, chi2=chi2)
            )
        self.history_plot.append(chi2)
        try:
            if not isinstance(curves, dict):
                return
            self._last_curves = curves
            if self.current_view == "pdf":
                i = min(self.current_pdf, len(self.project.pdf_datasets) - 1)
                pdfs = curves.get("pdf", [])
                if 0 <= i < len(pdfs):
                    r, gc = pdfs[i]
                    self.pdf_plot.update_curves(r, gc)
            else:
                i = min(self.current_hist, len(self.project.histograms) - 1)
                hists = curves.get("hist", [])
                if 0 <= i < len(hists):
                    x, yc, yb = hists[i]
                    self.plot.update_curves(x, yc, yb)
        except Exception:
            pass

    def stop_refine(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self.log(tr("中止を要求しました(現在の反復が終わると止まります)"))

    def _on_refine_finished(self, ok: bool, message: str) -> None:
        self.log(message)
        self._set_running(False)
        self.progress_bar.hide()
        # 2 行目(評価回数の上限で止まった注意など)もステータス行に見えるようにする
        self.progress_label.setText(_status_line(message))
        self.progress_label.setToolTip(message)
        if self._history_shares_param_tab():
            self.param_dock.raise_()
        self.mark_dirty()
        if self._close_requested:
            # 閉じる操作を中止で待っていた: 表示を更新したら閉じ直す(未保存の確認はそこで)
            self._close_requested = False
            QTimer.singleShot(0, self.close)
        # 標準手順のハンプ試行は build_parameters() で ParameterSet を作り直すことがあるので、
        # 表には今の集合を渡し直す(refresh() だと古い集合を表示し続けた。レビュー 2026-10-18 H4)
        self._refresh_params()
        self._refresh_tree()  # 標準手順が外した Kα2、精密化した DIFC を木の表示にも(GA-10)
        self._refresh_plot()
        self._refresh_structure()
        if ok and self.project.last_fit is not None:
            hc = self.project.last_fit.high_correlations(0.95)
            if hc:
                pairs = "; ".join(f"{a}–{b} ({c:+.2f})" for a, b, c in hc[:5])
                self.log(
                    tr(
                        "注意: 強く相関するパラメータがあります(片方を固定することを検討): {pairs}",
                        pairs=pairs,
                    )
                )
            for note in self.project.diagnostics():
                if note in message:
                    continue  # 未収束の注意は「完了」の 2 行目に出ている
                self.log(tr("注意: {note}", note=note))

    def edit_restraints(self) -> None:
        """距離・結合角のソフト拘束を選ぶ。"""
        title = tr("距離・結合角をゆるく拘束する")
        if not self.project.phases:
            self._inform(title, tr("先に CIF から相を追加してください"))
            return
        if self._running:
            self._inform(title, tr("精密化の実行中は使えません(Esc で中止)"))
            return
        from kaisetsu.gui.restraint_dialog import RestraintDialog

        dlg = RestraintDialog(self.project, self)
        if dlg.exec() != RestraintDialog.DialogCode.Accepted:
            return
        new = dlg.restraints()
        weight = float(dlg.weight.value())
        if new == self.project.restraints and weight == self.project.restraint_weight:
            return
        self.project.restraints = new
        self.project.restraint_weight = weight
        # 拘束を変える前の値に戻しても、拘束は変えたままになる。直近の精密化の esd と診断も、
        # 変える前のモデルのもの
        self._forget_undo()
        self._discard_fit_record()
        self.mark_dirty()
        self.log(tr("ソフト拘束を {n} 個にしました(重み {weight:g})", n=len(new), weight=weight))
        for line in self.project.restraint_report().lines()[1:]:
            self.log(line)

    def open_profile_scan(self) -> None:
        """値を固定して残りを精密化し直す走査(その量がどこまで決まっているか)。"""
        if not (self.project.phases and self.project.histograms):
            self._inform(
                tr("値を固定して決まり具合を調べる"),
                tr("先に粉末データと相を読み込み、精密化をしてください"),
            )
            return
        if self._running:
            self._inform(
                tr("値を固定して決まり具合を調べる"), tr("精密化の実行中は使えません(Esc で中止)")
            )
            return
        from kaisetsu.gui.profile_dialog import ProfileScanDialog

        # 表で選んでいる行のパラメータを最初に選んでおく
        name: str | None = None
        index = self.table.currentIndex()
        if index.isValid():
            src = self.param_filter.mapToSource(index)
            name = self.param_model.parameter(src.row()).name
        dlg = ProfileScanDialog(self.project, self, name=name)
        dlg.exec()

    def open_stability_check(self) -> None:
        """結果の確かさの点検(初期値を変えた解き直し、補正モデルを変えた解き直し)。"""
        if not (self.project.phases and self.project.histograms):
            self._inform(
                tr("結果の確かさを調べる"), tr("先に粉末データと相を読み込み、精密化をしてください")
            )
            return
        if self._running:
            self._inform(tr("結果の確かさを調べる"), tr("精密化の実行中は使えません(Esc で中止)"))
            return
        from kaisetsu.gui.stability_dialog import StabilityDialog

        dlg = StabilityDialog(self.project, self, apply=self._adopt_better_solution)
        dlg.exec()

    def open_residual_dialog(self) -> None:
        """残差の点検(未同定ピーク・こぶの候補)。"""
        if not (self.project.phases and self.project.histograms):
            QMessageBox.information(
                self,
                tr("残差の点検"),
                tr("先に粉末データと相を読み込み、計算か精密化をしてください"),
            )
            return
        from kaisetsu.gui.residual_dialog import ResidualDialog

        humps = [len(h.humps) for h in self.project.histograms]
        excluded = [list(h.excluded) for h in self.project.histograms]
        dlg = ResidualDialog(self.project, self, main=self)
        dlg.exec()
        if [len(h.humps) for h in self.project.histograms] != humps:
            self._forget_undo()  # 足したハンプを Ctrl+Z が消さないように(GA-3)
        if [list(h.excluded) for h in self.project.histograms] != excluded:
            self._discard_fit_record()  # 除外を足す前の esd と診断は使えない(GA-4)

    def show_summary(self) -> None:
        if not (self.project.phases and (self.project.histograms or self.project.pdf_datasets)):
            return
        if self._running:
            # 要約はパターンを計算し直す。実行中はワーカーと同じ Project を触らない(このアクションだけ
            # 実行中のガードから漏れていて、numba の構成によってはプロセスが終了した。
            # レビュー 2026-12-12 GM-4)
            self._inform(
                tr("結果の要約"), tr("精密化の実行中は表示できません(終わってから開いてください)")
            )
            return
        try:
            text = self.project.summary()
        except Exception as exc:
            # モデルが計算できない状態(磁気形状因子の係数が無いイオンなど)
            self._inform(tr("結果の要約"), tr("計算に失敗しました: {error}", error=exc))
            return
        notes = self.project.diagnostics()
        if notes:
            text += "\n\n" + tr("注意:") + "\n" + "\n".join(f"- {n}" for n in notes)
        self.log(text)
        # QMessageBox は中身に合わせて伸びるだけでスクロールしない。パラメータが 60 個あると
        # 高さ 1000 px を超え、ノート PC では OK ボタンが画面の外に出た。スクロールする窓にする
        dlg = QDialog(self)
        dlg.setWindowTitle(tr("結果の要約"))
        lay = QVBoxLayout(dlg)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        view.setPlainText(text)
        lay.addWidget(view, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(dlg.accept)
        lay.addWidget(buttons)
        avail = self.screen().availableGeometry()
        dlg.resize(min(900, avail.width() - 80), min(640, avail.height() - 120))
        dlg.exec()

    def run_mem(self) -> None:
        if not (self.project.phases and self.project.histograms):
            QMessageBox.information(
                self, "MEM", tr("先に粉末データと相を読み込み、Rietveld 精密化を行ってください")
            )
            return
        if self._running:
            QMessageBox.information(self, "MEM", tr("精密化の実行中は使えません(Esc で中止)"))
            return
        from kaisetsu.gui.mem_dialog import MEMDialog

        dlg = MEMDialog(self.project, self)
        dlg.exec()
        # 未保存の印は付けない。MPF は複製の上で回り、返ってくるのは密度だけで、本体のモデルは
        # 変わらない(以前は MPF を回して閉じただけで保存を聞かれた。レビュー 2026-12-16 GA-11)
        self._refresh_all()

    def run_sequence(self) -> None:
        if not (self.project.phases and self.project.histograms):
            QMessageBox.information(
                self,
                tr("連続データを順に精密化"),
                tr("先に 1 つ目のデータで精密化しておいてください"),
            )
            return
        if self._running:
            QMessageBox.information(
                self, tr("連続データを順に精密化"), tr("精密化の実行中は使えません(Esc で中止)")
            )
            return
        from kaisetsu.gui.sequence_dialog import SequenceDialog

        # ダイアログは、渡したプロジェクトの写しの上で走らせる(メインは書き換えない)。「結果をメインに
        # 反映」で、最後のデータの状態を受け取る
        dlg = SequenceDialog(self.project, self, apply=self._adopt_sequence_result)
        dlg.exec()
        self._refresh_all()

    def run_search(self) -> None:
        """じっくり自動探索(候補の手を試して、有意に良くなった手だけを採る)。"""
        if not (self.project.phases and self.project.histograms):
            self._inform(tr("じっくり自動探索"), tr("先に粉末データと相(CIF)を読み込んでください"))
            return
        if self._running:
            self._inform(tr("じっくり自動探索"), tr("精密化の実行中は使えません(Esc で中止)"))
            return
        from kaisetsu.gui.search_dialog import SearchDialog

        # メインのプロジェクトは渡すだけ(ダイアログがコピーして走らせる)。「結果をメインに反映」で受け取る
        dlg = SearchDialog(self.project, self, apply=self._adopt_search_result)
        dlg.exec()

    def _adopt_search_result(self, project: Project, result: SearchResult | None = None) -> bool:
        """じっくり自動探索の「結果をメインに反映」。実行中なら False(ダイアログが知らせる)。"""
        return self._adopt_refined(
            project,
            tr(
                "じっくり自動探索の結果を反映しました"
                "(「直前の精密化の前に戻す」で探索の前に戻せます)"
            ),
            "" if result is None else result.summary(),  # 採った手と理由をメインのログにも残す
        )

    def _adopt_better_solution(self, project: Project) -> bool:
        """結果の確かさの点検の「より良い解をメインに反映」。"""
        return self._adopt_refined(
            project,
            tr(
                "初期値を変えた解き直しで見つかった、より良い解を反映しました"
                "(「直前の精密化の前に戻す」で元に戻せます)"
            ),
        )

    def _adopt_refined(self, project: Project, message: str, details: str = "") -> bool:
        """同じプロジェクトを別のところで精密化した結果を取り込む。実行中なら False。

        開いているファイルの名前はそのままにして、未保存の印を付ける。Ctrl+Z で取り込む前の
        プロジェクトに丸ごと戻せる。
        """
        if self._running:
            return False
        self._undo_values = None
        self._undo_project = self.project
        self.log(message)
        if details:
            self.log(details)
        self._swap_project(project)
        return True

    def _swap_project(self, project: Project) -> None:
        """表示しているプロジェクトを、同じプロジェクトの別の状態に入れ替える(ファイル名は変えない)。"""
        self.project = project
        self.current_hist = max(0, min(self.current_hist, len(project.histograms) - 1))
        self.current_pdf = max(0, min(self.current_pdf, len(project.pdf_datasets) - 1))
        if self.current_phase is not None and self.current_phase not in project.phases:
            self.current_phase = None
        self._last_curves = None
        self.mark_dirty()
        self._refresh_all()
        self._log_rfactors()

    def _adopt_sequence_result(self, project: Project) -> bool:
        """逐次精密化の「結果をメインに反映」。未保存の確認でやめたら False(ダイアログが知らせる)。"""
        return self.adopt_project(project, source=tr("逐次精密化の最後のデータ"))

    # ------------------------------------------------------------------
    # ウィザード
    # ------------------------------------------------------------------
    def run_wizard(self) -> None:
        if self._running:
            return
        from kaisetsu.gui.wizard import StartWizard

        wiz = StartWizard(self)
        if wiz.exec() == StartWizard.DialogCode.Accepted:
            self._refresh_all()

    # ------------------------------------------------------------------
    # ヘルプ
    # ------------------------------------------------------------------
    def show_user_guide(self, doc: str = "getting-started.md", heading: str | None = None) -> None:
        """ヘルプ → 利用者ガイド(F1)。同梱の説明書を別窓で開く。同梱されていなければ GitHub を開く。"""
        if user_guide_dir() is None:
            self.log(
                tr("説明書がこの配布物に入っていないので、GitHub の説明書をブラウザで開きます")
            )
            self.open_online_guide()
            return
        if self._help_window is None:
            self._help_window = HelpWindow(self)
        self._help_window.show_doc(doc, heading)
        self._help_window.show()
        self._help_window.raise_()
        self._help_window.activateWindow()

    def open_online_guide(self) -> None:
        """ヘルプ → オンラインの説明書。GitHub の説明書(表示の言語の版)をブラウザで開く。"""
        from kaisetsu.i18n import current_language
        from kaisetsu.userdocs import guide_url

        QDesktopServices.openUrl(QUrl(guide_url(current_language())))

    def show_naming_help(self) -> None:
        QMessageBox.information(
            self,
            tr("パラメータ名の規則"),
            tr(
                "相:cell:a|b|c|alpha|beta|gamma … 格子定数\n"
                "相:サイト:x|y|z … 分率座標(特殊位置の拘束は自動)\n"
                "相:サイト:occ … 占有率、相:サイト:uiso … 等方性変位パラメータ(異方性は u11〜u23)\n"
                "h0:inst:zero|u|v|w|x|y|sh_l|pol … 装置(h0 は 1 番目のデータ。詳細: p, z)\n"
                "h0:sample:displacement|transparency|rough_a|disp_x|disp_y|mu_r … 試料(詳細: rough_b)\n"
                "h0:bkg:0,1,2,… … 背景(Chebyshev 係数)\n"
                "h0:相:scale|md_r|size|strain|ext … スケール、選択配向、サイズ、歪み、Sabine 消衰\n"
                "h0:相:size_ax … 一軸異方的サイズの軸方向成分、h0:相:S_HKL … Stephens 異方的歪み\n"
                "h0:相:sh2_1,sh4_1,… … 球面調和関数の集合組織(相の設定で有効にしたとき)\n"
                "g0:pdf:scale|qdamp|qbroad … PDF データセット(g0 は 1 番目の G(r))\n"
                "g0:相:scale|delta1|delta2|sratio|spdiameter … 相の PDF パラメータ\n\n"
                "絞り込み欄では * と ? が使えます(例: *:cell:*, h0:inst:[uvw])。"
            ),
        )

    def check_for_updates(self) -> None:
        """ヘルプ → 更新を確認。結果はダイアログかメッセージで出る。"""
        self.updater.check(manual=True)

    def show_about(self) -> None:
        QMessageBox.about(
            self,
            tr("kaisetsu について"),
            tr(
                "kaisetsu {version}\n"
                "初心者向け・日本語対応の粉末回折解析プログラム(Rietveld / PDF / MEM)。\n\n"
                "計算の検証は GSAS-II 5.7.4(Rietveld)と diffpy.pdffit2 1.6.0(PDF)と突き合わせています"
                "(docs/validation/)。",
                version=__version__,
            ),
        )

    # ------------------------------------------------------------------
    def open_lattice_dialog(self) -> None:
        """Le Bail で自動解析するダイアログ(格子定数とプロファイルだけ。複数データ可)。"""
        from kaisetsu.gui.lattice_dialog import LatticeDialog

        dlg = LatticeDialog(self.project, self, main=self)
        dlg.exec()

    def adopt_project(self, project: Project, *, source: str = "") -> bool:
        """別のところで作ったプロジェクト(Le Bail や逐次精密化の結果)をメインウィンドウで開く。

        ファイルに保存されていない内容なので未保存の状態(タイトルに *)で始める。
        """
        if self._running or not self._confirm_discard():
            return False
        self._install_project(project, path=None, dirty=True, clear_log=True)
        self.log(tr("プロジェクトを開きました: {path}", path=source or project.name))
        for line in project.log[-20:]:
            self.log("  " + line)
        return True

    def _confirm_quit_for_update(self) -> bool:
        """更新のための終了の確認。決めたら、続く closeEvent で同じことを聞き直さない。

        「保存しない」を選んでも未保存の印が残り、インストーラの起動前に 2 回聞いていた
        (レビュー 2026-12-12 GD-10 / GM-7)。聞き直さないのは、この呼び出しに続けてインストーラを
        起動して閉じるまでの間だけ(イベントループに戻ったら解く)。未保存の印そのものは消さない:
        インストーラを起動できなかったときはアプリが動き続けるので、印を消すと、あとで閉じる
        ときに確認が出ず変更を失う。

        精密化の実行中は断る。確認に進むと「保存する」がワーカーの書き換えている途中のプロジェクトを
        保存し、窓は閉じない(closeEvent が中止を待つ)のにインストーラだけが起動した
        (レビュー 2026-12-16 GA-5)。
        """
        if self._running:
            self.log(
                tr(
                    "精密化の実行中なので、更新のインストーラは起動しませんでした"
                    "(終わってから「ヘルプ」→「更新を確認」でやり直せます)"
                )
            )
            return False
        if not self._confirm_discard():
            return False
        self._quit_confirmed = True
        QTimer.singleShot(0, self._forget_quit_confirmed)
        return True

    def _forget_quit_confirmed(self) -> None:
        self._quit_confirmed = False

    def _confirm_discard(self) -> bool:
        """今のプロジェクトを閉じてよいか。未保存の変更があれば 保存する / 保存しない / キャンセル。

        保存していなければ聞かない(保存の直後、開いた直後、空のプロジェクト)。
        「保存する」で保存できなかった(キャンセルした)ときは閉じない。
        """
        if not self._dirty or self._quit_confirmed:
            return True
        box = QMessageBox(self)
        box.setWindowTitle(tr("確認"))
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(tr("プロジェクトに保存していない変更があります。"))
        box.setInformativeText(
            tr("保存しますか?(保存しないと精密化の結果や読み込んだデータは失われます)")
        )
        box.setStandardButtons(
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel
        )
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        box.button(QMessageBox.StandardButton.Save).setText(tr("保存する"))
        box.button(QMessageBox.StandardButton.Discard).setText(tr("保存しない"))
        box.button(QMessageBox.StandardButton.Cancel).setText(tr("キャンセル"))
        answer = self._ask(box)
        if answer == QMessageBox.StandardButton.Save:
            return self.save_project()
        return answer == QMessageBox.StandardButton.Discard

    def _inform(self, title: str, text: str) -> None:
        """情報ダイアログを出す(テストで差し替える)。"""
        QMessageBox.information(self, title, text)

    def _ask(self, box: QMessageBox) -> QMessageBox.StandardButton:
        """QMessageBox を出して押された標準ボタンを返す(テストで差し替える)。Esc はキャンセル。"""
        box.exec()
        # Esc で閉じると clickedButton() が None のことがある(型スタブは non-Optional)
        clicked: QAbstractButton | None = box.clickedButton()
        if clicked is None:
            return QMessageBox.StandardButton.Cancel
        return box.standardButton(clicked)

    def _last_dir(self) -> str:
        return last_dir(self.settings)

    def _remember_dir(self, path: str) -> None:
        remember_dir(path, self.settings)

    def _restore_layout(self) -> None:
        """前回の窓の大きさとドックの配置を戻す。初回はパラメータ欄を既定の幅にする。"""
        geometry = self.settings.value(SETTING_GEOMETRY)
        if isinstance(geometry, QByteArray) and not geometry.isEmpty():
            self.restoreGeometry(geometry)
        state = self.settings.value(SETTING_STATE)
        if (
            isinstance(state, QByteArray)
            and not state.isEmpty()
            and self.restoreState(state, LAYOUT_VERSION)
        ):
            return
        self.resizeDocks(
            [self.param_dock], [default_param_dock_width(self.width())], Qt.Orientation.Horizontal
        )

    def _history_shares_param_tab(self) -> bool:
        """χ² の推移がパラメータ欄と同じ場所にタブで重なっているか(狭い画面の既定の配置)。"""
        return self.history_dock in self.tabifiedDockWidgets(self.param_dock)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        if not self._splits_sized:
            self._splits_sized = True
            # 配置が決まってから中央の分け方を決める(部品の sizeHint まかせだと、ログが 3 行、
            # プロジェクトの木が 250 px になり、図が細くなった)
            QTimer.singleShot(0, self._apply_default_splits)

    def _apply_default_splits(self) -> None:
        width = self._main_split.width()
        if width > TREE_WIDTH * 2:
            self._main_split.setSizes([TREE_WIDTH, width - TREE_WIDTH])
        height = self._center_split.height()
        log_height = int(height * LOG_FRACTION)
        if log_height > 0:
            self._center_split.setSizes([height - log_height, log_height])

    def _save_layout(self) -> None:
        self.settings.setValue(SETTING_GEOMETRY, self.saveGeometry())
        self.settings.setValue(SETTING_STATE, self.saveState(LAYOUT_VERSION))

    def closeEvent(self, event: QCloseEvent) -> None:
        """×・終了・Ctrl+Q。

        精密化の実行中なら中止を要求して「中止を待っています」と出し、終わってから閉じ直す
        (走ったままスレッドを壊すと異常終了する)。そのあと未保存の変更があれば
        保存する / 保存しない / キャンセル を聞く(レビュー 2026-10-17 GUI #1, #13)。
        """
        if self._running:
            if self._worker is not None and not self._close_requested:
                self._worker.cancel()
                self.log(tr("閉じる前に精密化を中止します(現在の反復が終わると止まります)"))
            self._close_requested = True
            self.progress_label.setText(tr("中止を待っています…"))
            event.ignore()
            return
        if not self._confirm_discard():
            event.ignore()
            return
        self._save_layout()
        # 更新確認のスレッドは待たずに切り離す(結果は捨てる。app.main の最後で終わるのを待つ)
        self.updater.detach()
        event.accept()


def _status_line(message: str) -> str:
    """精密化の完了メッセージをステータス行の 1 行にする(2 行目の注意も見えるように)。"""
    lines = [ln.strip() for ln in message.splitlines() if ln.strip()]
    if not lines:
        return ""
    text = lines[0]
    if len(lines) > 1:
        note = lines[1]
        if len(note) > 90:
            note = note[:89] + "…"
        text += "  —  " + note
    return text


def _bank_number(meta: dict[str, object]) -> int | None:
    """画面に出し、装置ファイルのバンクと照らす番号(BANK の無い形式なら None)。

    番号が分からないとき(0.1.28 までに保存したプロジェクトで、元のファイルも無い)は、上から
    何番目か。
    """
    number = gsas_bank_of(meta)
    if number is not None:
        return number
    position = meta.get("bank")
    return position if isinstance(position, int) and not isinstance(position, bool) else None


def _guess_tof_instrument(meta: dict[str, object]) -> TOFInstrument:
    """Mantid の出力ヘッダ(DIFC と 2θ)から初期値を作る。"""
    difc = 20000.0
    tth = 90.0
    comment = str(meta.get("comment", "") or "")
    import re

    m = re.search(r"DIFC\s+([\d.]+)", comment)
    if m:
        difc = float(m.group(1))
    m = re.search(r"tth\s+([\d.]+)", comment)
    if m:
        tth = float(m.group(1))
    return TOFInstrument(difc=difc, two_theta=tth)


__all__ = ["MainWindow"]
