"""相の設定ダイアログ: 強度の扱い(構造モデル / Le Bail / Pawley)、選択配向の軸、サイズ・歪み、
サイトの異方性変位パラメータへの切り替え、Brindley 微小吸収補正の粒子半径。"""

from __future__ import annotations

from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.dialog_utils import fit_dialog_to_screen
from kaisetsu.gui.i18n import tr
from kaisetsu.refine.project import Project


def _spin(value: float, lo: float, hi: float, decimals: int, step: float) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    return s


class PhaseDialog(QDialog):
    """1 つの相の設定を編集する。apply() でプロジェクトに反映する。"""

    def __init__(
        self, project: Project, phase: str, hist: int, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.project = project
        self.phase = phase
        self.hist = hist
        #: apply() がモデルを変えたか(何も変えずに OK なら偽のまま)
        self.changed = False
        ph = project.phases[phase]
        self.setWindowTitle(tr("相の設定: {phase}", phase=phase))
        layout = QVBoxLayout(self)

        mode = QGroupBox(tr("反射強度の扱い"))
        mf = QFormLayout(mode)
        self.mode = QComboBox()
        self.mode.addItem(tr("構造モデルから計算(Rietveld)"), "structure")
        self.mode.addItem(tr("Le Bail 法(構造を使わず強度を抽出)"), "le_bail")
        self.mode.addItem(tr("Pawley 法(強度を最小二乗で解く。σ と相関が出る)"), "pawley")
        self.mode.setCurrentIndex(
            {"structure": 0, "le_bail": 1, "pawley": 2}[
                "pawley" if ph.pawley else ("le_bail" if ph.le_bail else "structure")
            ]
        )
        mf.addRow(tr("モード"), self.mode)
        #: 選べないモードがあるときの理由
        self.mode_note = QLabel("")
        self.mode_note.setWordWrap(True)
        self.mode_note.setVisible(False)
        if ph.structure.modulation is not None:
            # 選べると、OK のあとでエラーになる
            model = self.mode.model()
            assert isinstance(model, QStandardItemModel)
            for name in ("le_bail", "pawley"):
                model.item(self.mode.findData(name)).setEnabled(False)
            self.mode_note.setText(
                tr(
                    "変調構造の相 {phase} では Le Bail / Pawley を使えません"
                    "(衛星反射の強度を主反射と別に持つ表がありません)",
                    phase=phase,
                )
            )
            self.mode_note.setVisible(True)
        mf.addRow(self.mode_note)
        self.reset_table = QCheckBox(
            tr("抽出強度を初期化し直す(構造モデルから。構造が無ければ一様)")
        )
        mf.addRow(self.reset_table)
        self.mode.currentIndexChanged.connect(self._update_reset)
        self._update_reset()
        mf.addRow(QLabel(tr(
            "Le Bail / Pawley は格子定数とプロファイルを先に決めるときや、\n"
            "未知構造の強度抽出(MEM の入力)に使います。"
        )))  # fmt: skip
        layout.addWidget(mode)

        # 相を含まないヒストグラム(相を限って足したもの)では、ヒストグラムごとの欄を使えなくする
        # (以前は KeyError でダイアログが開かなかった。レビュー 2026-12-16 GA-7)
        pc = project.histograms[hist].contributions.get(phase) if project.histograms else None
        po = QGroupBox(tr("選択配向とサイズ・歪み(ヒストグラム h{hist})", hist=hist))
        pf = QFormLayout(po)
        axis = pc.march_dollase_axis if pc is not None else (0, 0, 1)
        self.axis = [QSpinBox() for _ in range(3)]
        row = QHBoxLayout()
        for sb, v, lab in zip(self.axis, axis, ("h", "k", "l"), strict=True):
            sb.setRange(-20, 20)
            sb.setValue(int(v))
            row.addWidget(QLabel(lab))
            row.addWidget(sb)
        row.addStretch(1)
        pf.addRow(tr("March-Dollase の配向軸 (hkl)"), row)
        pf.addRow(
            QLabel(
                tr("板状結晶なら劈開面の法線(例 001)、針状なら伸びる方向。r は h0:相:md_r で動かす")
            )
        )
        self.sh_enable = QCheckBox(tr("球面調和関数の集合組織を使う(March-Dollase より一般的)"))
        self.sh_enable.setChecked(pc is not None and pc.sh_order > 0)
        self.sh_order = QSpinBox()
        self.sh_order.setRange(2, 10)
        self.sh_order.setSingleStep(2)
        self.sh_order.setValue(int(pc.sh_order) if pc is not None and pc.sh_order > 0 else 4)
        # 差し込みなしで tr を呼ぶので sh{l}_{j} の { } はそのまま出る(format しない)
        self.sh_order.setToolTip(
            tr(
                "偶数。4 が目安、強い配向なら 6〜8。係数 h0:相:sh{l}_{j} が 0(無配向)から始まる。\n"
                "併用するときは md_r を 1 に固定しておく"
            )
        )
        row_sh = QHBoxLayout()
        row_sh.addWidget(self.sh_enable)
        row_sh.addWidget(QLabel(tr("最大次数 L")))
        row_sh.addWidget(self.sh_order)
        row_sh.addStretch(1)
        pf.addRow(row_sh)
        self.stephens = QCheckBox(
            tr("歪み広がりを異方的にする(Stephens。hkl ごとの幅、係数 S_HKL を精密化)")
        )
        self.stephens.setChecked(pc is not None and pc.stephens is not None)
        pf.addRow(self.stephens)
        self.size_uniaxial = QCheckBox(tr("結晶子サイズを一軸異方的にする(板状・針状)"))
        self.size_uniaxial.setChecked(pc is not None and pc.size_axial_um is not None)
        self.size_uniaxial.setToolTip(
            tr(
                "軸方向のサイズは h0:相:size_ax、軸に垂直な方向は h0:相:size。\n"
                "板状なら軸は板の法線(size_ax < size)、針状なら針の方向(size_ax > size)"
            )
        )
        pf.addRow(self.size_uniaxial)
        size_axis = pc.size_axis if pc is not None else (0, 0, 1)
        self.size_axis = [QSpinBox() for _ in range(3)]
        row_sa = QHBoxLayout()
        for sb, v, lab in zip(self.size_axis, size_axis, ("h", "k", "l"), strict=True):
            sb.setRange(-20, 20)
            sb.setValue(int(v))
            row_sa.addWidget(QLabel(lab))
            row_sa.addWidget(sb)
        row_sa.addStretch(1)
        pf.addRow(tr("サイズの軸 (hkl)"), row_sa)
        self.size_lf = _spin(pc.size_lorentz_fraction if pc else 1.0, 0.0, 1.0, 4, 0.1)
        self.strain_lf = _spin(pc.strain_lorentz_fraction if pc else 1.0, 0.0, 1.0, 4, 0.1)
        # 触っていない欄は精密化した値を丸めずに残す(以前は 2 桁に丸めていた。GD-小)
        self._lf_shown = (self.size_lf.value(), self.strain_lf.value())
        pf.addRow(tr("サイズ広がりのローレンツ成分の割合"), self.size_lf)
        pf.addRow(tr("歪み広がりのローレンツ成分の割合"), self.strain_lf)
        po.setEnabled(pc is not None)
        layout.addWidget(po)

        br = QGroupBox(tr("Brindley 微小吸収補正(重量分率の補正)"))
        bf = QFormLayout(br)
        self.radius = _spin(ph.brindley_radius_um, 0.0, 1000.0, 2, 1.0)
        self.radius.setToolTip(
            tr("粒子半径 [μm]。0 で補正なし。重い相と軽い相の混合で分率が系統的にずれるときに使う")
        )
        bf.addRow(tr("粒子半径 [μm]"), self.radius)
        layout.addWidget(br)

        adp = QGroupBox(tr("サイトの変位パラメータ"))
        af = QVBoxLayout(adp)
        af.addWidget(
            QLabel(
                tr("チェックしたサイトを異方性(U11〜U23)にします。外すと等方性(U_iso)に戻します。")
            )
        )
        self.site_boxes: dict[str, QCheckBox] = {}
        for site in ph.structure.sites:
            cb = QCheckBox(f"{site.label} ({site.species})")
            cb.setChecked(site.u_aniso is not None)
            self.site_boxes[site.label] = cb
            af.addWidget(cb)
        layout.addWidget(adp)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        fit_dialog_to_screen(self, buttons)

    def _update_reset(self) -> None:
        """抽出した強度を使わないモードでは、「初期化し直す」を選べなくする(初期化するものが無い)。"""
        self.reset_table.setEnabled(self.mode.currentData() != "structure")

    def apply(self) -> list[str]:
        """設定をプロジェクトに反映し、ログに出す行を返す。何か変えたら `changed` を真にする。"""
        proj = self.project
        ph = proj.phases[self.phase]
        notes: list[str] = []
        changed = False
        mode = str(self.mode.currentData())
        was = "pawley" if ph.pawley else ("le_bail" if ph.le_bail else "structure")
        reset = mode != "structure" and self.reset_table.isChecked()
        if mode != was or reset:
            if mode == "structure":
                proj.stop_extraction(self.phase)
            elif mode == "le_bail":
                ph.f2_update = True
                if reset or not ph.f2_tables:
                    proj.start_le_bail(self.phase, from_structure=bool(ph.structure.sites))
                else:
                    ph.le_bail, ph.pawley = True, False
                    proj._lock_extracted_scale(self.phase)
            else:
                if reset or not ph.f2_tables:
                    proj.start_pawley(self.phase, from_structure=bool(ph.structure.sites))
                else:
                    ph.pawley, ph.le_bail = True, False
                    proj._lock_extracted_scale(self.phase)
            notes.append(
                tr(
                    "{phase}: 強度の扱いを {mode} にしました",
                    phase=self.phase,
                    mode=self.mode.currentText(),
                )
            )
            if mode != "structure" and proj.histograms and not any(ph.f2_tables.values()):
                # 反射が 1 本も無い範囲では抽出強度の表が空になる。図に何も出ない理由を知らせる
                # (レビュー 2026-12-16 GB-5)
                notes.append(
                    tr(
                        "{phase}: データの範囲にこの相の反射がありません"
                        "(格子定数・波長・データ範囲を確かめてください)",
                        phase=self.phase,
                    )
                )
        pc = proj.histograms[self.hist].contributions.get(self.phase) if proj.histograms else None
        if pc is not None:
            axis = tuple(int(sb.value()) for sb in self.axis)
            if axis == (0, 0, 0):
                axis = (0, 0, 1)
            if axis != pc.march_dollase_axis:
                pc.march_dollase_axis = axis
                notes.append(
                    tr("{phase}: 選択配向の軸を {axis} にしました", phase=self.phase, axis=axis)
                )
            # ログに行を出さない変更も、変更として数える(直近の計算パターンを捨て、未保存にする)
            if self.size_lf.value() != self._lf_shown[0]:
                pc.size_lorentz_fraction = float(self.size_lf.value())
                changed = True
            if self.strain_lf.value() != self._lf_shown[1]:
                pc.strain_lorentz_fraction = float(self.strain_lf.value())
                changed = True
            want = self.stephens.isChecked()
            if want != (pc.stephens is not None):
                proj.enable_stephens(self.hist, self.phase, want)
                notes.append(
                    tr("{phase}: 歪み広がりを Stephens の異方的モデル にしました", phase=self.phase)
                    if want
                    else tr("{phase}: 歪み広がりを 等方 にしました", phase=self.phase)
                )
            want_sh = self.sh_enable.isChecked()
            order = int(self.sh_order.value())
            if order % 2:
                order += 1
            if want_sh != (pc.sh_order > 0) or (want_sh and order != pc.sh_order):
                proj.enable_texture(self.hist, self.phase, order, want_sh)
                n_sh = 0 if pc.sh_coefficients is None else len(pc.sh_coefficients)
                notes.append(
                    tr(
                        "{phase}: 集合組織を 球面調和関数(L = {order}、係数 {n} 個) にしました",
                        phase=self.phase,
                        order=order,
                        n=n_sh,
                    )
                    if want_sh
                    else tr("{phase}: 集合組織を March-Dollase のみ にしました", phase=self.phase)
                )
            want_ua = self.size_uniaxial.isChecked()
            s_axis = tuple(int(sb.value()) for sb in self.size_axis)
            if s_axis == (0, 0, 0):
                s_axis = (0, 0, 1)
            if want_ua != (pc.size_axial_um is not None) or (want_ua and s_axis != pc.size_axis):
                proj.enable_uniaxial_size(self.hist, self.phase, s_axis, want_ua)
                notes.append(
                    tr(
                        "{phase}: 結晶子サイズを 一軸異方的(軸 {axis}) にしました",
                        phase=self.phase,
                        axis=s_axis,
                    )
                    if want_ua
                    else tr("{phase}: 結晶子サイズを 等方 にしました", phase=self.phase)
                )
        if abs(ph.brindley_radius_um - float(self.radius.value())) > 1e-9:
            ph.brindley_radius_um = float(self.radius.value())
            notes.append(
                tr(
                    "{phase}: Brindley 補正の粒子半径を {radius:g} μm にしました",
                    phase=self.phase,
                    radius=ph.brindley_radius_um,
                )
            )
        for site in ph.structure.sites:
            want = self.site_boxes[site.label].isChecked()
            if want and site.u_aniso is None:
                u = site.u_iso if site.u_iso > 0 else 0.01
                # 非直交格子では非対角も要る(六方晶の U12 = U/2 など。レビュー 2026-12-12 C-15)
                site.u_aniso = ph.structure.lattice.isotropic_uij(u)
                changed = True
                notes.append(
                    tr(
                        "{site} を異方性にしました(等方の U = {u:g} と同じ形)",
                        site=site.label,
                        u=u,
                    )
                )
            elif not want and site.u_aniso is not None:
                site.u_iso = ph.structure.lattice.u_equivalent(site.u_aniso)
                site.u_aniso = None
                changed = True
                notes.append(
                    tr(
                        "{site} を等方性に戻しました(U_iso = {u:.4f})",
                        site=site.label,
                        u=site.u_iso,
                    )
                )
        # 何も変えずに OK したときは未保存の印を付けない(レビュー 2026-12-16 GA-12)
        self.changed = bool(changed or notes)
        if self.changed:
            proj.build_parameters()
        return notes


__all__ = ["PhaseDialog"]
