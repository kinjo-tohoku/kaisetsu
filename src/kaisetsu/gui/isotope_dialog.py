"""中性子の同位体を選ぶダイアログ(「データ → 中性子の同位体…」)。"""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.i18n import tr
from kaisetsu.scattering.neutron import NeutronScatteringLengths, isotopes_of


def _fmt_b(b: complex) -> str:
    """散乱長の表示(虚部があれば付ける)。"""
    if abs(b.imag) < 1e-9:
        return f"{b.real:.4g} fm"
    sign = "−" if b.imag < 0 else "+"
    return f"{b.real:.4g} {sign} {abs(b.imag):.3g}i fm"


class IsotopeDialog(QDialog):
    """相に含まれる元素ごとに、天然の組成か同位体かを選ぶ。

    選べるのは散乱長の表(Sears 1992)にある同位体だけ。X 線では使わない(元素で決まる)。
    """

    def __init__(
        self, elements: list[str], current: dict[str, str], parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("中性子の同位体"))
        layout = QVBoxLayout(self)
        info = QLabel(
            tr(
                "同位体で作った試料(¹¹B の LaB6 標準、⁷Li の電池材料、⁶²Ni のゼロ散乱合金など)は、"
                "その元素の散乱長を同位体の値にします。天然の B・Li・Cd・Gd は中性子をよく吸収するので、"
                "中性子の試料はふつう同位体で作ります。値は Sears (1992) の表。"
            )
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        table = NeutronScatteringLengths()
        form = QFormLayout()
        self.combos: dict[str, QComboBox] = {}
        for el in elements:
            isos = isotopes_of(el)
            if not isos:
                continue
            cb = QComboBox()
            # 「名前(散乱長)」の括弧と空白は言語で違う(英語は "Natural (5.30 fm)"、中国語は全角)
            cb.addItem(
                tr("{name}({b})", name=tr("天然"), b=_fmt_b(table.scattering_length(el))), ""
            )
            for iso in isos:
                cb.addItem(tr("{name}({b})", name=iso, b=_fmt_b(table.scattering_length(iso))), iso)
            idx = cb.findData(current.get(el, ""))
            cb.setCurrentIndex(max(idx, 0))
            form.addRow(el, cb)
            self.combos[el] = cb
        if not self.combos:
            layout.addWidget(QLabel(tr("この相の元素には、表にある同位体がありません")))
        layout.addLayout(form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selection(self) -> dict[str, str]:
        """元素 → 同位体のラベル(天然を選んだ元素は含めない)。"""
        return {el: str(cb.currentData()) for el, cb in self.combos.items() if cb.currentData()}
