"""TOF 中性子回折計の装置パラメータダイアログ。GSAS-II の .instprm を読める。"""

from __future__ import annotations

from PySide6.QtWidgets import (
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
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.dialog_utils import fit_dialog_to_screen
from kaisetsu.gui.i18n import tr
from kaisetsu.gui.paths import last_dir, remember_dir
from kaisetsu.pattern.instrument import GeometryKind, SampleGeometry
from kaisetsu.pattern.tof import TOFInstrument

#: 欄の定義 (属性, 表示名, 小数桁, 下限, 上限, 説明)
_Field = tuple[str, str, int, float, float, str]


def _fields() -> tuple[_Field, ...]:
    """換算係数と GSAS type 3 のプロファイルの欄。表示名と説明はダイアログを作る時点の言語で作る。"""
    return (
        (
            "difc",
            "DIFC [μs/Å]",
            4,
            1.0,
            1e6,
            tr("TOF = DIFC d + DIFA d² + DIFB/d + ZERO。Mantid の出力ヘッダや .instprm にある"),
        ),
        ("difa", "DIFA [μs/Å²]", 5, -1e4, 1e4, tr("d² の係数(通常は小さい)")),
        ("difb", "DIFB [μs·Å]", 5, -1e4, 1e4, tr("1/d の係数(通常は小さい)")),
        ("zero", "ZERO [μs]", 4, -1e4, 1e4, tr("ゼロ点")),
        (
            "two_theta",
            tr("検出器バンクの 2θ [deg]"),
            2,
            1.0,
            179.0,
            tr("Lorentz 因子 d⁴ sinθ と d 範囲に使う"),
        ),
        ("alpha", "alpha", 6, 1e-4, 10.0, tr("立ち上がり α = alpha / d [1/μs]")),
        ("beta0", "beta-0", 6, 0.0, 10.0, tr("減衰 β = beta-0 + beta-1/d⁴ + beta-q/d²")),
        ("beta1", "beta-1", 6, 0.0, 10.0, ""),
        ("betaq", "beta-q", 6, 0.0, 10.0, ""),
        (
            "sig0",
            "sig-0 [μs²]",
            3,
            -1e6,
            1e6,
            tr("ガウス分散 σ² = sig-0 + sig-1 d² + sig-2 d⁴ + sig-q d"),
        ),
        ("sig1", "sig-1 [μs²/Å²]", 3, -1e6, 1e6, ""),
        ("sig2", "sig-2 [μs²/Å⁴]", 3, -1e6, 1e6, ""),
        ("sigq", "sig-q [μs²/Å]", 3, -1e6, 1e6, ""),
        ("x", "X [μs/Å]", 4, 0.0, 1e4, tr("ローレンツ幅 γ = X d + Y d² + Z")),
        ("y", "Y [μs/Å²]", 4, 0.0, 1e4, ""),
        ("z", "Z [μs]", 4, -1e4, 1e4, ""),
    )


#: GSAS type 3 だけで使う(Type0m では無効にする)
_GSAS3_ONLY = ("alpha", "beta0", "beta1", "betaq")


def _zr_fields() -> tuple[_Field, ...]:
    """Z-Rietveld Type0m のプロファイルの欄(装置ファイルの値)。説明は作る時点の言語で作る。"""
    return (
        ("zr_alpha1", "Alpha1", 5, 1e-3, 100.0, tr("立ち上がり 1/α' = Alpha1 + Alpha2 d")),
        ("zr_alpha2", "Alpha2", 5, -50.0, 50.0, ""),
        (
            "zr_beta1",
            "Beta1_0",
            5,
            1e-3,
            100.0,
            tr("短い裾の減衰 β₁'(定数)。時定数 = 係数 × ピークの FWHM"),
        ),
        (
            "zr_beta0_0",
            "Beta0_0",
            5,
            1e-3,
            100.0,
            tr("長い裾の減衰 β₀' = Beta0_0 + Beta0_1 / d"),
        ),
        ("zr_beta0_1", "Beta0_1", 5, -100.0, 100.0, ""),
        ("zr_r01", "r01", 5, 0.0, 1.0, tr("長い裾の割合 R = r01 exp(−r02 / d^r03)")),
        ("zr_r02", "r02", 5, 0.0, 100.0, ""),
        ("zr_r03", "r03", 5, 0.0, 20.0, ""),
    )


class TOFInstrumentDialog(QDialog):
    """TOF の装置パラメータを編集する。"""

    #: データの BANK 行の番号。複数バンクの .instprm を取り込むときは、この番号のバンクを読む(PF-2)。
    #: None(番号の無い形式のデータ)なら、いちばん小さい番号のバンク
    bank: int | None = None

    def __init__(
        self,
        inst: TOFInstrument | None,
        parent: QWidget | None = None,
        sample: SampleGeometry | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("TOF 装置パラメータ"))
        inst = inst or TOFInstrument(difc=20000.0)
        #: 元の装置(変えていない欄は表示桁で丸める前の値を保つため)
        self._inst = inst
        self._sample = sample or SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(tr(
            "パルス中性子(J-PARC、SNS、ISIS)の飛行時間データ。装置の .instprm(GSAS-II)か"
            " .zDiffractometer(Z-Rietveld)があれば読み込んでください。\n"
            "幅のパラメータは GSAS-II の TOF プロファイル(type 3)と同じ定義です。Z-Rietveld の"
            "Type0m(J-PARC)は換算係数・σ²・γ・α・β・R をすべて取り込み、同じ関数で計算します。"
        )))  # fmt: skip
        row = QHBoxLayout()
        b = QPushButton(tr("装置ファイルを読む(.instprm / .zDiffractometer)…"))
        b.clicked.connect(self.load_instprm)
        row.addWidget(b)
        row.addStretch(1)
        layout.addLayout(row)
        krow = QHBoxLayout()
        krow.addWidget(QLabel(tr("プロファイル関数")))
        self.kind = QComboBox()
        # 表示は訳し、itemData の種類(言語によらない)で判断する
        self.kind.addItem(tr("GSAS type 3(両側指数 α, β ⊗ 擬 Voigt)"), "gsas3")
        self.kind.addItem(tr("Z-Rietveld Type0m(J-PARC の装置ファイル)"), "zrietveld")
        self.kind.currentIndexChanged.connect(self._update_enabled)
        krow.addWidget(self.kind, 1)
        layout.addLayout(krow)
        box = QGroupBox(tr("パラメータ"))
        form = QFormLayout(box)
        self.spins: dict[str, QDoubleSpinBox] = {}
        for attr, label, decimals, lo, hi, tip in _fields():
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            if tip:
                sp.setToolTip(tip)
            form.addRow(label, sp)
            self.spins[attr] = sp
        layout.addWidget(box)
        self.zr_box = QGroupBox(tr("Z-Rietveld Type0m のパラメータ(装置ファイルの値)"))
        zf = QFormLayout(self.zr_box)
        self.zr_spins: dict[str, QDoubleSpinBox] = {}
        for attr, label, decimals, lo, hi, tip in _zr_fields():
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(decimals)
            if tip:
                sp.setToolTip(tip)
            zf.addRow(label, sp)
            self.zr_spins[attr] = sp
        layout.addWidget(self.zr_box)
        #: 欄に入れたときに表示された値(触っていない欄を見分ける)
        self._shown: dict[str, float] = {}
        self._show_values(inst)
        self.kind.setCurrentIndex(max(self.kind.findData(inst.profile_kind), 0))
        self._update_enabled()
        smp = QGroupBox(tr("試料"))
        sf = QFormLayout(smp)
        self.mu_r = QDoubleSpinBox()
        self.mu_r.setRange(0.0, 20.0)
        self.mu_r.setDecimals(4)
        self.mu_r.setSingleStep(0.01)
        self.mu_r.setValue(float(self._sample.mu_r))
        self.mu_r.setToolTip(
            tr(
                "円筒試料(バナジウム缶)の μR を λ = 1 Å で与える。反射ごとに λ = 2 d sinθ に比例させて"
                "透過率を補正する。0 で補正なし。精密化は h0:sample:mu_r"
            )
        )
        sf.addRow(tr("吸収 μR(λ = 1 Å)"), self.mu_r)
        layout.addWidget(smp)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        fit_dialog_to_screen(self, self.buttons)

    def load_instprm(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("装置パラメータ(GSAS-II .instprm / Z-Rietveld .zDiffractometer)"),
            last_dir(),
            tr("装置パラメータ") + " (*.instprm *.zDiffractometer);;" + tr("すべて") + " (*)",
        )
        if not path:
            return
        try:
            inst = TOFInstrument.from_instrument_file(path, bank=self.bank)
        except Exception as exc:
            QMessageBox.critical(self, tr("読み込みエラー"), str(exc))
            return
        remember_dir(path)
        self.set_instrument(inst)

    def _update_enabled(self) -> None:
        zr = self.kind.currentData() == "zrietveld"
        self.zr_box.setEnabled(zr)
        for attr in _GSAS3_ONLY:
            self.spins[attr].setEnabled(not zr)

    def _show_values(self, inst: TOFInstrument) -> None:
        """装置の値を欄に入れ、表示された値を控える。

        バンクの 2θ は絶対値を出す(計算は絶対値を使う。GSAS の背面バンクは負で書いてあることがある)。
        """
        for attr, sp in (*self.spins.items(), *self.zr_spins.items()):
            value = float(getattr(inst, attr))
            sp.setValue(abs(value) if attr == "two_theta" else value)
            self._shown[attr] = sp.value()

    def set_instrument(self, inst: TOFInstrument) -> None:
        self._inst = inst
        self._show_values(inst)
        self.kind.setCurrentIndex(max(self.kind.findData(inst.profile_kind), 0))
        self._update_enabled()

    @staticmethod
    def _keep(spin: QDoubleSpinBox, original: float) -> float:
        """スピンボックスの値が元の値と表示桁の範囲で同じなら、元の値(丸める前)を返す。

        精密化した値(sig-0 = 0.00042 など)は表示桁(3 桁)に丸まって入るので、開いて OK を
        押しただけで値が変わり esd も消えていた(CW 側と同じ。レビュー 2026-10-18 H5)。
        """
        v = float(spin.value())
        return original if abs(v - original) < 0.5 * 10.0 ** (-spin.decimals()) else v

    def result_instrument(self) -> TOFInstrument:
        """ダイアログの値から装置を作る。変えていない欄は元の値(丸める前)を保つ。

        触っていない欄は、欄の範囲の外の値でも元のまま返す。以前は元の値と表示桁で比べていたので、
        負のバンク角(−90°)が欄の下限の 1° に、精密化で負になった X が 0 になり、開いて OK する
        だけで Lorentz 因子や幅が変わった(レビュー 2026-12-16 GA-6 / GB-1)。
        """
        kw: dict[str, object] = {}
        for attr, sp in (*self.spins.items(), *self.zr_spins.items()):
            original = float(getattr(self._inst, attr))
            kw[attr] = original if sp.value() == self._shown[attr] else self._keep(sp, original)
        kw["profile_kind"] = str(self.kind.currentData())
        kw["flight_path_m"] = self._inst.flight_path_m
        return TOFInstrument(**kw)

    def result_sample(self) -> SampleGeometry:
        """試料形状(円筒、μR を更新したもの)。"""
        from dataclasses import replace

        return replace(
            self._sample,
            kind=GeometryKind.DEBYE_SCHERRER,
            mu_r=self._keep(self.mu_r, float(self._sample.mu_r)),
        )


__all__ = ["TOFInstrumentDialog"]
