"""はじめての精密化ウィザード: データ → 相 → 装置 → 実行(Rietveld か Le Bail)。"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
    QWizard,
    QWizardPage,
)

from kaisetsu.crystal.cif import read_structure
from kaisetsu.gui.dialog_utils import DATA_FILTER, available_height
from kaisetsu.gui.dialogs import InstrumentDialog
from kaisetsu.gui.i18n import tr
from kaisetsu.gui.paths import last_dir, remember_dir
from kaisetsu.io.readers import read_powder_data, too_few_points_message
from kaisetsu.io.readers.gsas import gsas_bank_of
from kaisetsu.refine.project import safe_phase_name
from kaisetsu.refine.recipe import kalpha2_radiation, standard_recipe

if TYPE_CHECKING:
    from kaisetsu.gui.main_window import MainWindow

#: ウィザードの窓の大きさ = 装置ページに埋め込む欄の大きさ + これ(ページの余白、見出し、
#: 「次へ」の行、スクロールバーの分)[px]
WIZARD_EXTRA_WIDTH = 70
WIZARD_EXTRA_HEIGHT = 265

#: 標準手順のピーク位置の補正(position)→ Le Bail 並走 `refine_lattice` の position
LATTICE_POSITION = {"auto": "auto", "zero": "zero", "displacement": "distance", "both": "both"}


class _FilePage(QWizardPage):
    def __init__(self, title: str, subtitle: str, filt: str, parent: QWizard | None = None) -> None:
        super().__init__(parent)
        self.setTitle(title)
        self.setSubTitle(subtitle)
        self._filter = filt
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.edit = QLineEdit()
        self.edit.setReadOnly(True)
        btn = QPushButton(tr("ファイルを選ぶ…"))
        btn.clicked.connect(self._browse)
        row.addWidget(self.edit, 1)
        row.addWidget(btn)
        layout.addLayout(row)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        layout.addStretch(1)
        #: 調べて読めなかったファイルのパス(選び直すまで「次へ」を押せなくする)
        self._unreadable = ""
        self.registerField(title + "*", self.edit)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, self.title(), last_dir(), self._filter)
        if path:
            remember_dir(path)
        if path:
            # 先に中身を調べてから欄に入れる(欄の変更で装置ページへのヒントが走る。調べた結果を
            # そこで使い回す)
            text = self.describe(path)
            if self.edit.text() == path:
                # 同じ文字列を入れても「変わった」と知らされない。中身を直して同じ名前で選び直した
                # ファイルの波長などが、装置ページに入らないままになる
                self.edit.clear()
            self.edit.setText(path)
            self.info.setText(text)
            self.completeChanged.emit()

    def describe(self, path: str) -> str:
        return path

    def isComplete(self) -> bool:
        # 「読み込めません」と出したファイルのままでは先へ進ませない(以前は「次へ」も「完了」も
        # 押せて、完了のあとで初めてエラーになった。レビュー 2026-12-16 GB-6)
        return bool(self.edit.text()) and self.edit.text() != self._unreadable


class DataPage(_FilePage):
    def __init__(self, parent: QWizard | None = None) -> None:
        super().__init__(
            tr("1. 回折データ"),
            tr(
                "測定した粉末回折パターンのファイルを選びます(xy / xye / Rigaku .ras / PANalytical .xrdml / "
                "Bruker .raw / GSAS 形式など)。"
            ),
            DATA_FILTER,
            parent,
        )
        self._meta_path = ""
        self._metadata: dict[str, object] = {}

    def describe(self, path: str) -> str:
        self._meta_path, self._metadata = path, {}
        self._unreadable = path  # 読めたと分かるまで
        try:
            d = read_powder_data(path)
        except Exception as exc:
            return tr("読み込めません: {error}", error=exc)
        few = too_few_points_message(d, Path(path).name)
        if few:
            return tr("読み込めません: {error}", error=few)
        self._unreadable = ""
        self._metadata = dict(d.metadata)
        if d.metadata.get("xunit") == "tof_us":
            from kaisetsu.io.readers import bank_count

            n_banks = bank_count(path)
            banks = (
                tr("(BANK が {n} 個。読み込むバンクは「完了」のあとで選びます)", n=n_banks)
                if n_banks > 1
                else ""
            )
            return tr(
                "{n} 点、TOF = {x0:.1f}〜{x1:.1f} μs(飛行時間のデータ)、"
                "最大強度 {ymax:.0f}{banks}\n"
                "TOF のデータでは 3 ページ目の装置の設定は使いません。「完了」を押すと TOF 装置"
                "パラメータのダイアログが開くので、装置ファイル(.instprm / .zDiffractometer)を"
                "読み込んでください。",
                n=len(d),
                x0=float(d.x[0]),
                x1=float(d.x[-1]),
                ymax=float(d.y.max()),
                banks=banks,
            )
        from kaisetsu.io.readers import bank_count

        n_banks = bank_count(path)
        # 2 レンジの Bruker .raw や複数 BANK の GSAS も、完了のあとで選ぶ(Gemini のレビュー 2026-12-13)
        banks = (
            tr("(レンジ / BANK が {n} 個。読み込むものは「完了」のあとで選びます)", n=n_banks)
            if n_banks > 1
            else ""
        )
        return tr(
            "{n} 点、2θ = {x0:.3f}〜{x1:.3f}°、最大強度 {ymax:.0f}{banks}",
            n=len(d),
            x0=float(d.x[0]),
            x1=float(d.x[-1]),
            ymax=float(d.y.max()),
            banks=banks,
        )

    def metadata_for(self, path: str) -> dict[str, object]:
        """データファイルのメタデータ(直前に `describe` で調べたファイルなら読み直さない)。"""
        if path != self._meta_path:
            self.describe(path)
        return self._metadata

    def is_tof(self, path: str) -> bool:
        """選んだデータが TOF(飛行時間)か。"""
        return self.metadata_for(path).get("xunit") == "tof_us"


class PhasePage(_FilePage):
    def __init__(self, parent: QWizard | None = None) -> None:
        super().__init__(
            tr("2. 結晶構造(CIF)"),
            tr("試料に含まれる相の結晶構造を CIF ファイルで指定します。"),
            "CIF (*.cif *.mcif);;" + tr("すべて") + " (*)",
            parent,
        )

    def describe(self, path: str) -> str:
        notes: list[str] = []
        self._unreadable = ""
        try:
            st = read_structure(path, warnings=notes)
        except Exception as exc:
            self._unreadable = path
            return tr("読み込めません: {error}", error=exc)
        text = tr(
            "{name}: 空間群 {sg}, {lattice}, {n} サイト",
            name=st.name,
            sg=st.spacegroup.hm,
            lattice=st.lattice,
            n=st.n_sites,
        )
        for note in notes:
            text += "\n" + tr("注意: {note}", note=note)
        return text


class InstrumentPage(QWizardPage):
    def __init__(self, parent: QWizard | None = None) -> None:
        super().__init__(parent)
        self.setTitle(tr("3. 装置"))
        self.setSubTitle(tr("使った装置に近いプリセットを選び、必要なら波長や光学系を直します。"))
        layout = QVBoxLayout(self)
        self.tof_note = QLabel(
            tr(
                "選んだデータは TOF(飛行時間)です。このページの設定(定波長の装置)は使いません。"
                "そのまま「次へ」を押してください。「完了」のあとで TOF 装置パラメータのダイアログが開きます。"
            )
        )
        self.tof_note.setWordWrap(True)
        self.tof_note.setStyleSheet("color: #b02020; font-weight: bold;")
        self.tof_note.hide()
        layout.addWidget(self.tof_note)
        # 下の欄の波長がデータファイルから来たのか、既定値のままなのかを言う。言わないと、波長が
        # 書かれていないファイル(テキスト、GSAS 形式など)の中性子や放射光のデータを、既定の
        # Cu Kα のまま気づかずに精密化してしまう
        self.file_note = QLabel("")
        self.file_note.setWordWrap(True)
        self.file_note.setStyleSheet("color: #444;")
        layout.addWidget(self.file_note)
        # ダイアログの中身だけ埋め込む(OK/Cancel ボタンは隠す)。QDialog は親を付けて作っても
        # 独立した窓のままで、レイアウトに入れてもページと一緒には表示されない(このページが
        # 見出しだけになり、プリセットも波長も選べなかった)。窓ではなくページの中の部品にする。
        # 欄が多いので、画面の低いノート PC ではこのページの中でスクロールさせる
        self.dialog = InstrumentDialog(None, None, self)
        self.dialog.setWindowFlags(Qt.WindowType.Widget)
        self.dialog.buttons.hide()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self.dialog)
        layout.addWidget(scroll, 1)
        self.dialog.preset.setCurrentIndex(1)

    def set_tof(self, flag: bool) -> None:
        """TOF のデータを選んだときは、定波長の装置の欄を使えなくして理由を出す。"""
        self.tof_note.setVisible(flag)
        self.dialog.setEnabled(not flag)
        if flag:
            self.file_note.setText("")
        self.file_note.setVisible(not flag)

    def set_file_hint(self, meta: dict[str, object]) -> None:
        """データファイルに線種や波長が書かれていたかどうかを、欄の上に出す。"""
        self.file_note.setText(file_hint_text(meta))


def file_hint_text(meta: dict[str, object]) -> str:
    """装置ページに出す、データファイルから読めた線種・波長の説明。"""
    lam = meta.get("wavelength")
    has_lam = isinstance(lam, int | float) and not isinstance(lam, bool) and lam > 0
    target = str(meta.get("target", "") or "").strip().capitalize()
    probe = f"{meta.get('probe', '')} {meta.get('radiation_type', '')}".lower()
    if has_lam:
        assert isinstance(lam, int | float)
        kind = tr("中性子") if "neutron" in probe else tr("X 線")
        return tr(
            "データファイルに波長 {lam:.5f} Å({kind})が書かれていたので、その値を入れてあります。",
            lam=float(lam),
            kind=kind,
        )
    if target:
        return tr(
            "データファイルにターゲット {target} が書かれていたので、その波長を入れてあります。",
            target=target,
        )
    return tr(
        "このデータファイルには線種と波長が書かれていません。下の欄は既定の値のままです。"
        "放射光や中性子のデータ、Cu 以外の管球のデータは、プリセットを選び直すか波長を入れてください。"
    )


class RunPage(QWizardPage):
    def __init__(self, parent: QWizard | None = None) -> None:
        super().__init__(parent)
        self.setTitle(tr("4. 精密化"))
        self.setSubTitle(
            tr("「完了」を押すと、推奨の順序で精密化を実行します(途中経過はログに出ます)。")
        )
        layout = QVBoxLayout(self)
        mode = QGroupBox(tr("解析の種類"))
        vm = QVBoxLayout(mode)
        self.rb_rietveld = QRadioButton(
            tr("Rietveld: 構造モデル(CIF の原子座標)から強度を計算する。原子座標や U も動かせる")
        )
        self.rb_lebail = QRadioButton(
            tr("Le Bail: 構造を使わず各反射の強度を観測に合わせる(格子定数とピーク形だけ決める)")
        )
        self.rb_rietveld.setChecked(True)
        self.rb_lebail.setToolTip(
            tr(
                "構造が分からない、合っているか怪しい、CIF に原子座標が無い、まず格子定数とプロファイルだけ"
                "決めたい、というときに。CIF からは空間群と格子定数の初期値だけを使います"
            )
        )
        vm.addWidget(self.rb_rietveld)
        vm.addWidget(self.rb_lebail)
        layout.addWidget(mode)
        self.cell_scan = QCheckBox(tr("格子定数の初期値を ±1% 振って、ピークが重なる谷から始める"))
        self.cell_scan.setChecked(True)
        self.cell_scan.setToolTip(
            tr(
                "CIF の格子定数が試料と少し違っても(温度・組成)、最初に ±1%(谷が無ければ ±3%)の範囲で振って"
                "計算ピークが観測ピークに重なる初期値を見つけます。数秒で済みます"
            )
        )
        self.coords = QCheckBox(tr("原子座標も動かす"))
        self.coords.setChecked(True)
        self.adp = QCheckBox(tr("変位パラメータ(U)も動かす"))
        self.adp.setChecked(True)
        # ピーク位置の補正(standard_recipe の position)。既定は自動で、幅が合ったあとに
        # ゼロ点のみ / 試料変位のみ / 両方を試して χ² で選ぶ。表示は訳し、itemData の mode
        # (言語によらない)で判断する
        self.disp = QComboBox()
        for label, mode in (
            (
                tr("ピーク位置の補正: 自動(ゼロ点のみ / 試料変位のみ / 両方を試して良い方を採る)"),
                "auto",
            ),
            (tr("ピーク位置の補正: ゼロ点だけ"), "zero"),
            (
                tr("ピーク位置の補正: 試料変位だけ(平板: 高さずれ、キャピラリ: x, y ずれ)"),
                "displacement",
            ),
            (tr("ピーク位置の補正: ゼロ点と試料変位の両方"), "both"),
        ):
            self.disp.addItem(label, mode)
        self.disp.setToolTip(
            tr(
                "平板(Bragg-Brentano)の主な系統誤差は試料高さのずれで、ゼロ点だけを動かすと"
                "格子定数がそのずれを吸います(高さ 0.15 mm で −200 ppm)。自動では幅が合ったあとに"
                "3 通りを試し、χ² の差が小さければ変数の少ない方を採ります。校正済みのゼロ点がある"
                "ときは「試料変位だけ」にすると、その値を固定したまま使えます"
            )
        )
        self.rough = QCheckBox(tr("表面粗さも動かす(重い元素など吸収の強い試料。Bragg-Brentano)"))
        # 実験室 X 線の Kα2(standard_recipe の kalpha2)。答えを知っていればそのとおりのモデルに
        # して、わからないときだけ Kα2 なしを試す。以前は「Kα2 なしも試す」のチェックだけで、
        # Kα2 があると分かっているデータでも Rwp の 0.3 ポイントの差で外しうる形だった
        self.ka2 = QComboBox()
        for label, mode in (
            (tr("Kα2 があるか: わからない(Kα2 なしも試して良い方を採る)"), "auto"),
            (tr("Kα2 があるか: ある"), "yes"),
            (tr("Kα2 があるか: ない(Kα1 だけに単色化されている)"), "no"),
        ):
            self.ka2.addItem(label, mode)
        self.ka2.setToolTip(
            tr(
                "実験室 X 線の設定です。高角のピークが 2 本に割れている(右に肩がある)なら Kα2 が"
                "あります。Ni フィルタや回折側のモノクロメータでは残り、入射側のモノクロメータ"
                "(Ge(111) など)では Kα1 だけになります。「ある」「ない」を選ぶと、そのとおりの"
                "モデルで精密化して試行はしません。「わからない」では、ピーク幅のあとで Kα2 の"
                "強度比を 0 にして精密化し、Rwp が 0.3 ポイント以上下がれば Kα2 なしを採ります。"
                "放射光・中性子では何もしません"
            )
        )
        self.light = QCheckBox(tr("軽原子の U_iso を共通にする(重原子が散乱を支配するとき)"))
        self.light.setChecked(True)
        self.humps = QCheckBox(
            tr("残差の広いこぶを背景のハンプにして試す(ガラスキャピラリ・非晶質)")
        )
        self.humps.setChecked(True)
        self.humps.setToolTip(
            tr(
                "ピーク幅のあとで残差に幅の広い山が残っていれば、背景にガウスのハンプを足して精密化し、"
                "Rwp が 0.5 ポイント以上下がれば採用します(ログに中心と幅が出ます)"
            )
        )
        self.lebail = QCheckBox(
            tr("Le Bail(構造を使わない)も走らせて、プロファイルと背景だけの Rwp の下限を出す")
        )
        self.lebail.setChecked(True)
        self.lebail.setToolTip(
            tr(
                "Rietveld の Rwp が Le Bail より大きく悪ければ、残りの差は構造モデルの問題"
                "(占有率・選択配向・第二相)です。差が小さければピーク形状や背景の限界です"
            )
        )
        for w in (
            self.cell_scan,
            self.coords,
            self.adp,
            self.disp,
            self.rough,
            self.ka2,
            self.light,
            self.humps,
            self.lebail,
        ):
            layout.addWidget(w)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("背景(Chebyshev)の項数:")))
        self.n_background = QSpinBox()
        self.n_background.setRange(1, 36)
        self.n_background.setValue(12)
        self.n_background.setToolTip(
            tr(
                "目安 8〜16。低角の立ち上がりやキャピラリのこぶが合わなければ増やす"
                "(公開データ 13 本では 8 → 16 項で 8 本が改善)"
            )
        )
        row.addWidget(self.n_background)
        row.addStretch(1)
        layout.addLayout(row)
        self.steps = QLabel(self._steps_text(False))
        self.steps.setWordWrap(True)
        layout.addWidget(self.steps)
        layout.addStretch(1)
        self.rb_lebail.toggled.connect(self._on_mode_changed)

    @staticmethod
    def _steps_text(le_bail: bool) -> str:
        if le_bail:
            return tr(
                "手順: スケールと背景 → 格子定数とピーク位置 → ピーク幅 → "
                "(Kα2 なし・ピーク位置の補正・残差のこぶを試す) → "
                "(非対称を試す)。各段階で反射の強度を観測に合わせ直します(構造は使いません)\n"
                "Rwp が大きく変わらなくなれば収束です。格子定数とピーク幅はパラメータ表と"
                "「結果の要約」で確認できます。"
            )
        return tr(
            "手順: スケールと背景 → 格子定数とピーク位置 → ピーク幅 → "
            "(Kα2 なし・ピーク位置の補正・残差のこぶを試す) → "
            "原子座標 → 変位パラメータ → 決まらなかったものを戻す → (残差のこぶ・非対称を試す)\n"
            "最後に、このデータでどこまで決まったかが出ます。結果はパラメータ表と「結果の要約」で確認できます。"
        )

    def is_le_bail(self) -> bool:
        """「解析の種類」が Le Bail か。"""
        return self.rb_lebail.isChecked()

    def _on_mode_changed(self, le_bail: bool) -> None:
        """Le Bail では構造パラメータの段階と Le Bail 並走に意味が無いので選べなくする。"""
        for w in (self.coords, self.adp, self.light, self.lebail):
            w.setEnabled(not le_bail)
        self.steps.setText(self._steps_text(le_bail))


class StartWizard(QWizard):
    def __init__(self, main: MainWindow) -> None:
        super().__init__(main)
        self.main = main
        self.setWindowTitle(tr("はじめての精密化"))
        self.page_data = DataPage(self)
        self.page_phase = PhasePage(self)
        self.page_inst = InstrumentPage(self)
        self.page_run = RunPage(self)
        for p in (self.page_data, self.page_phase, self.page_inst, self.page_run):
            self.addPage(p)
        # 幅は装置ページの欄(2 列)が横に切れないところまで、高さはノート PC(有効 500〜700 px)でも
        # 「次へ」が見えるように画面に合わせる。収まらない分は装置ページの中でスクロールする
        wanted = self.page_inst.dialog.sizeHint()
        screen = self.screen().availableGeometry()
        self.resize(
            min(max(760, wanted.width() + WIZARD_EXTRA_WIDTH), screen.width() - 40),
            max(420, min(wanted.height() + WIZARD_EXTRA_HEIGHT, available_height(self) - 80)),
        )
        self.setButtonText(QWizard.WizardButton.NextButton, tr("次へ >"))
        self.setButtonText(QWizard.WizardButton.BackButton, tr("< 戻る"))
        self.setButtonText(QWizard.WizardButton.FinishButton, tr("完了(精密化を開始)"))
        self.setButtonText(QWizard.WizardButton.CancelButton, tr("キャンセル"))
        self.page_data.edit.textChanged.connect(self._apply_data_hints)

    def _apply_data_hints(self, path: str) -> None:
        """データファイルにターゲット・波長があれば装置ページに反映する。

        TOF(飛行時間)のデータなら装置ページ(定波長の装置)は使わないので、その旨を出して
        欄を無効にする。前に選んだファイルのヒント(Co の波長など)は残さず、いまのプリセットの値に
        戻してから新しいファイルのヒントを当てる(レビュー 2026-12-12 GD-6)。
        """
        if not path:
            return
        meta = self.page_data.metadata_for(path)
        tof = meta.get("xunit") == "tof_us"
        self.page_inst.set_tof(tof)
        if tof:
            return
        dlg = self.page_inst.dialog
        dlg.bank = gsas_bank_of(meta)
        dlg.reset_hints()
        dlg.apply_hints(meta)
        self.page_inst.set_file_hint(meta)

    def accept(self) -> None:
        main = self.main
        data_path = self.page_data.edit.text()
        # TOF のデータに定波長の装置を付けない。以前は装置ページの CW 装置をそのまま渡していたので、
        # 飛行時間(μs)を 2θ(度)として読み込んで精密化を始めていた(レビュー 2026-12-12 C-04)。
        # 装置を渡さなければ、読み込みがバンクの選択と TOF 装置パラメータのダイアログを出す
        tof = self.page_data.is_tof(data_path)
        inst, smp = (None, None) if tof else self.page_inst.dialog.result_instrument()
        le_bail = self.page_run.is_le_bail()
        # CIF が読めるかを、データを足す前(今のプロジェクトを閉じるかを聞く前)に確かめる。以前は
        # データを読み込んでから相の追加で失敗し、相の無いデータだけがプロジェクトに残った。
        # 同じ画面でやり直して「追加」を選ぶと、同じデータが二重に入った(レビュー 2026-12-16 GB-6)
        try:
            read_structure(self.page_phase.edit.text())
        except Exception as exc:
            QMessageBox.critical(
                self, tr("読み込みエラー"), tr("CIF を読み込めませんでした:\n{error}", error=exc)
            )
            return
        if main.project.histograms or main.project.phases or main.project.pdf_datasets:
            # 2 回目の完了(データを間違えたのでやり直す、など)。以前は既存のプロジェクトに
            # 足されて 2 つのデータを同時に精密化していた(レビュー 2026-10-17 GUI #6)
            mode = ask_start_mode(self)
            if mode is None:
                return  # キャンセル: ウィザードは開いたまま
            if mode == "new" and not main.new_project():
                return  # 今のプロジェクトを閉じるのをやめた
        n_before = len(main.project.histograms)
        if not main.load_data_file(
            data_path, inst, smp, n_background=self.page_run.n_background.value()
        ):
            return
        loaded = main.project.histograms[n_before:]
        # Le Bail 並走は精密化前の装置から始める(本体の精密化が装置を書き換えるので複製)。
        # 読み込んだヒストグラムの装置とデータをそのまま使う(TOF の装置、選んだバンク)
        companion_source = (
            (loaded[0].data, copy.deepcopy(loaded[0].instrument), copy.deepcopy(loaded[0].sample))
            if len(loaded) == 1 and len(main.project.histograms) == 1
            else None
        )
        name = _phase_name(self.page_phase.edit.text())
        if not main.add_phase_file(self.page_phase.edit.text(), name=name) and (
            name not in main.project.phases
        ):
            return
        if le_bail and name in main.project.phases:
            # 相を Le Bail にして抽出強度の初期値を観測に合わせる(相の設定ダイアログと同じ)。
            # 標準の手順は Le Bail 相の構造パラメータを対象外にし、各段階で強度を更新する
            ph = main.project.phases[name]
            main.project.start_le_bail(name, from_structure=bool(ph.structure.sites))
            msg = tr(
                "ウィザード: 相 {name} を Le Bail にしました(構造は使わず、強度は観測から抽出)",
                name=name,
            )
            main.project.log.append(msg)
            main.log(msg)
            main._refresh_all()
        recipe = standard_recipe(
            "*",
            "h*",
            coordinates=not le_bail and self.page_run.coords.isChecked(),
            adp=not le_bail and self.page_run.adp.isChecked(),
            position=self.page_run.disp.currentData(),
            roughness=self.page_run.rough.isChecked(),
            kalpha2=self.page_run.ka2.currentData(),
            light_atom_uiso=not le_bail and self.page_run.light.isChecked(),
            humps=self.page_run.humps.isChecked(),
            cell_scan=self.page_run.cell_scan.isChecked(),
        )
        companion = None
        if not le_bail and self.page_run.lebail.isChecked() and companion_source is not None:
            # ヒストグラムが 1 つのときだけ(複数バンクを全部読んだときは、全体の Rwp と 1 本の
            # Le Bail を比べても意味が無い)
            companion = le_bail_companion(
                main,
                companion_source[0],
                self.page_phase.edit.text(),
                companion_source[1],
                companion_source[2],
                n_background=self.page_run.n_background.value(),
                position=LATTICE_POSITION[self.page_run.disp.currentData()],
                # Rietveld と同じ放射線のモデルで比べる(Kα2 がある / ないと答えたなら
                # Le Bail もそのとおりのモデルにして、試行はしない)
                kalpha2=self.page_run.ka2.currentData(),
            )
        super().accept()
        main.run_recipe(recipe, companion=companion)


def ask_start_mode(parent: QWidget | None) -> str | None:
    """プロジェクトが空でないときに、新しく始めるか今のプロジェクトに足すかを聞く。

    Returns:
        "new"(新しいプロジェクトとして始める。既定)、"append"(今のプロジェクトに追加する)、
        キャンセルなら None
    """
    box = QMessageBox(parent)
    box.setWindowTitle(tr("はじめての精密化"))
    box.setIcon(QMessageBox.Icon.Question)
    box.setText(
        tr(
            "すでにデータか相が読み込まれています。\n"
            "新しいプロジェクトとして始めますか、それとも今のプロジェクトに追加しますか?"
        )
    )
    box.setInformativeText(
        tr(
            "「追加する」は 2 つ目のデータや相を足して同時に精密化するときだけ選んでください。"
            "データを選び直すだけなら「新しいプロジェクト」です"
        )
    )
    b_new = box.addButton(tr("新しいプロジェクトとして始める"), QMessageBox.ButtonRole.AcceptRole)
    b_add = box.addButton(tr("今のプロジェクトに追加する"), QMessageBox.ButtonRole.ActionRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(b_new)
    box.exec()
    clicked = box.clickedButton()
    if clicked is b_new:
        return "new"
    if clicked is b_add:
        return "append"
    return None


def le_bail_companion(
    main: MainWindow,
    data: object,
    cif_path: str,
    inst: object,
    sample: object,
    *,
    n_background: int,
    position: str,
    try_no_kalpha2: bool = True,
    kalpha2: str = "auto",
) -> Callable[[Callable[[str], None]], str]:
    """Rietveld のあとに同じデータを Le Bail で合わせ、Rwp の下限と比べる文を返す処理を作る。

    Le Bail が Rietveld より明らかに良ければ、残りの差はプロファイルや背景では説明できない
    分で、構造モデル(占有率・選択配向・第二相)の問題(opXRD の比較で NbBr4 4.5% 対 7.6%)。
    data は読み込んだデータ(PowderData)かファイルのパス。kalpha2 が "yes" / "no" なら、
    そのとおりにした装置の写しで合わせ、Kα2 なしの試行はしない(`standard_recipe` の kalpha2)。
    """

    def run(progress: Callable[[str], None]) -> str:
        from kaisetsu.pattern.histogram import PowderData
        from kaisetsu.pattern.instrument import CWInstrument, SampleGeometry
        from kaisetsu.pattern.tof import TOFInstrument
        from kaisetsu.refine.lattice import refine_lattice

        assert isinstance(inst, CWInstrument | TOFInstrument)
        assert isinstance(sample, SampleGeometry)
        assert isinstance(data, PowderData | str)
        used = inst
        if isinstance(inst, CWInstrument) and kalpha2 in ("yes", "no"):
            used = dataclasses.replace(inst, radiation=kalpha2_radiation(inst.radiation, kalpha2))
        r = refine_lattice(
            data,
            [cif_path],
            used,
            sample,
            n_background=n_background,
            position=position,
            widths="instrument",
            try_no_kalpha2=try_no_kalpha2 and kalpha2 == "auto",
            progress=progress,
            keep_project=False,
        )
        if not r.ok:
            return tr("Le Bail 並走: 失敗しました({message})", message=r.message)
        # Le Bail の Rwp は観測のカウントからの重みの値。カウントの少ないデータでは、Rietveld の
        # 側は計算値からの重みに切り替わっていて、そのままでは比べられない(合っているモデルで
        # Rietveld 23.96% 対 Le Bail 26.60% と、下限のはずの Le Bail のほうが大きく出た)
        rv = 100 * main.project.rfactors(observed_weights=True)["total"].rwp
        text = companion_message(100 * r.rwp, rv, r.chi2)
        if any(h.model_weights for h in main.project.histograms):
            text += tr(
                "(この 2 つは、比べるために観測のカウントからの重みで計算した Rwp です。"
                "カウントの少ないデータなので、画面の Rwp は計算値からの重みで出しています)"
            )
        return text

    return run


#: Le Bail(構造なし)でもこれより合わなければ、構造ではなくピークの位置が合っていないとみなす。
#: Rwp [%] と χ² の両方が超えたとき(計数の少ないデータは Rwp が大きくても χ² は 1 に近い)。
#: 付属のサンプルは Rwp 3〜7%。CIF を取り違えると 68%(χ² 145)、中性子のデータを Cu Kα の
#: まま読むと 39%(χ² 215)になる
LE_BAIL_FAILED_RWP = 20.0
LE_BAIL_FAILED_CHI2 = 4.0


def companion_message(lb: float, rv: float, chi2_lb: float) -> str:
    """Rietveld(Rwp = rv [%])と Le Bail(Rwp = lb [%]、χ² = chi2_lb)を比べた文。

    以前は 2 通りだけで、Le Bail も合っていないとき(CIF の取り違え、線種や波長の間違い)にも
    「差は小さく、残る残差はピーク形状や背景の限界です」と出ていた。構造を使わなくても
    合わないのは、反射の位置が観測のピークに来ていないということなので、先にそれを言う。
    """
    if lb > LE_BAIL_FAILED_RWP and chi2_lb > LE_BAIL_FAILED_CHI2:
        return tr(
            "Le Bail(構造なし)でも Rwp = {lb:.2f}% までしか下がりません(Rietveld は {rv:.2f}%)。"
            "計算のピークの位置が観測と合っていないので、原子の位置を直しても良くなりません。"
            "CIF の取り違え(別の相・空間群・格子定数)、装置の線種と波長、入れていない相を"
            "確かめてください",
            lb=lb,
            rv=rv,
        )
    diff = rv - lb
    if diff > max(1.0, 0.2 * rv):
        return tr(
            "Le Bail(構造なし)の Rwp = {lb:.2f}%。Rietveld の {rv:.2f}% との差 {diff:.1f} ポイントは"
            "プロファイルや背景では説明できない分です。構造モデル(占有率・選択配向・第二相)を"
            "疑ってください",
            lb=lb,
            rv=rv,
            diff=diff,
        )
    return tr(
        "Le Bail(構造なし)の Rwp = {lb:.2f}%。Rietveld の {rv:.2f}% との差は小さく、"
        "残る残差はピーク形状や背景の限界です",
        lb=lb,
        rv=rv,
    )


def _phase_name(path: str) -> str:
    """CIF から相の名前を決める(`Project.add_phase` が受け付ける形に直す)。

    以前は ':' だけを置き換えていたので、名前に * や [ ] が入った CIF、名前が bkg や h0 の CIF では
    相の追加だけが失敗し、データだけ入ったプロジェクトが残った(レビュー 2026-12-12 GM-14)。
    """
    try:
        st = read_structure(path)
        name = st.name or Path(path).stem
    except Exception:
        name = Path(path).stem
    return safe_phase_name(name)
