"""磁気形状因子のイオンとランデの g 因子を選ぶダイアログ(「データ → 磁気形状因子の設定…」)。"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGridLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.crystal.atoms import AtomSite
from kaisetsu.gui.i18n import tr
from kaisetsu.scattering.magnetic import (
    default_lande_g,
    magnetic_ions_of,
    parse_ion,
    resolve_magnetic_ion,
)


class MagneticFormDialog(QDialog):
    """磁気モーメントのあるサイトごとに、磁気形状因子のイオンとランデの g 因子を選ぶ。

    選べるのは係数の表にあるイオンだけ。イオンを選び直すと、g はそのイオンの既定値
    (3d などは 2、希土類はフント則の基底状態の値)になる。
    """

    def __init__(self, sites: Sequence[AtomSite], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("磁気形状因子の設定"))
        layout = QVBoxLayout(self)
        info = QLabel(
            tr(
                "磁気散乱の強度は、磁性イオンの磁気形状因子(不対電子の広がりによる角度依存)で"
                "高角ほど弱くなります。形状因子は価数で変わり、モーメントの大きさの値に効くので、"
                "試料の価数に合うイオンを選んでください(金属・合金では価数 0)。\n"
                "ランデの g 因子は、3d 遷移金属ではふつう 2(スピンだけ)、希土類ではイオンの"
                "基底状態の値です(イオンを選ぶと入ります)。"
            )
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        grid = QGridLayout()
        for col, text in enumerate(
            (tr("サイト"), tr("磁気形状因子のイオン"), tr("ランデの g 因子"))
        ):
            grid.addWidget(QLabel(f"<b>{text}</b>"), 0, col)
        self.combos: dict[str, QComboBox] = {}
        self.g_spins: dict[str, QDoubleSpinBox] = {}
        #: サイト → (欄に入れた g、そのとき表示された値)。欄は小数 4 桁なので、4/3 のような値は丸まって
        #: 見える。触っていない欄は、丸める前の値を返す(開いて OK を押しただけで変わらないように)
        self._g_exact: dict[str, tuple[float, float]] = {}
        for row, site in enumerate(sites, start=1):
            grid.addWidget(QLabel(f"{site.label} ({site.species})"), row, 0)
            parsed = parse_ion(site.species)
            ions = magnetic_ions_of(parsed[0]) if parsed is not None else ()
            current = resolve_magnetic_ion(site.magnetic_ion)
            if not ions and current is None:
                grid.addWidget(QLabel(tr("この元素の係数がありません")), row, 1, 1, 2)
                continue
            cb = QComboBox()
            for ion in ions:
                cb.addItem(ion, ion)
            if current is not None and cb.findData(current) < 0:
                cb.addItem(current, current)  # 元素記号とは別の名前で登録した係数
            cb.setCurrentIndex(max(cb.findData(current), 0))
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setRange(0.01, 10.0)
            spin.setSingleStep(0.05)
            grid.addWidget(cb, row, 1)
            grid.addWidget(spin, row, 2)
            self.combos[site.label] = cb
            self.g_spins[site.label] = spin
            self._show_g(site.label, float(site.lande_g))
            cb.currentIndexChanged.connect(lambda _i, name=site.label: self._use_default_g(name))
        layout.addLayout(grid)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _show_g(self, label: str, value: float) -> None:
        spin = self.g_spins[label]
        spin.setValue(value)
        self._g_exact[label] = (value, spin.value())

    def _use_default_g(self, label: str) -> None:
        self._show_g(label, default_lande_g(str(self.combos[label].currentData())))

    def _g_of(self, label: str) -> float:
        exact, shown = self._g_exact[label]
        value = float(self.g_spins[label].value())
        return exact if value == shown else value

    def selection(self) -> dict[str, tuple[str, float]]:
        """サイトのラベル → (イオンの名前, g 因子)。係数の無い元素のサイトは含めない。"""
        return {
            label: (str(cb.currentData()), self._g_of(label)) for label, cb in self.combos.items()
        }
