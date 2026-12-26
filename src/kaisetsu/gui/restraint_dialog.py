"""距離・結合角のソフト拘束を選ぶダイアログ(`kaisetsu.refine.restraints`)。

相の今の構造から結合の候補(近い原子の組)と結合角の候補を表に出し、使うものにチェックを入れて
目標値と標準偏差を決める。OK で、その相の拘束を入れ替える。
"""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kaisetsu.gui.i18n import tr
from kaisetsu.refine.project import Project
from kaisetsu.refine.restraints import (
    DEFAULT_ANGLE_SIGMA,
    DEFAULT_DISTANCE_SIGMA,
    DEFAULT_MAX_DISTANCE,
    AtomRef,
    Restraint,
    find_angles,
    find_distances,
    structure_index,
)

#: 表の列: 使う、原子の組、いまの値、目標、標準偏差
COL_USE, COL_ATOMS, COL_NOW, COL_TARGET, COL_SIGMA = range(5)


class RestraintDialog(QDialog):
    """相を選び、距離と結合角の候補から拘束にするものを選ぶ。"""

    def __init__(self, project: Project, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project = project
        self.setWindowTitle(tr("距離・結合角をゆるく拘束する"))
        self.resize(760, 560)
        layout = QVBoxLayout(self)
        intro = QLabel(
            tr(
                "回折データだけでは決まりにくい原子の位置に、化学的に分かっている結合距離や結合角を"
                "「目標値 ± 標準偏差」として足します。値を固定するのではなく、データが強く言えば"
                "目標から離れられます。使うものにチェックを入れ、目標と標準偏差を直してください"
                "(目標の初期値は今の値です)。"
            )
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.phase = QComboBox()
        for name, ph in project.phases.items():
            if not ph.uses_f2_table:
                self.phase.addItem(name, name)
        form.addRow(tr("相"), self.phase)
        row = QHBoxLayout()
        self.max_distance = QDoubleSpinBox()
        self.max_distance.setRange(0.8, 6.0)
        self.max_distance.setSingleStep(0.1)
        self.max_distance.setDecimals(2)
        self.max_distance.setSuffix(" Å")
        self.max_distance.setValue(DEFAULT_MAX_DISTANCE)
        self.max_distance.setToolTip(tr("この距離より近い原子の組を、結合の候補として表に出します"))
        row.addWidget(self.max_distance)
        row.addSpacing(16)
        row.addWidget(QLabel(tr("拘束全体の重み")))
        self.weight = QDoubleSpinBox()
        self.weight.setRange(0.01, 10000.0)
        self.weight.setDecimals(2)
        self.weight.setValue(float(project.restraint_weight))
        self.weight.setToolTip(
            tr(
                "1 なら、拘束 1 つが回折データの 1 点と同じ重さです。大きくすると拘束が強く効きます"
                "(全部の相の拘束に共通)。拘束からのずれが大きいまま残るときに上げてみます"
            )
        )
        row.addWidget(self.weight)
        row.addStretch(1)
        form.addRow(tr("結合とみなす距離の上限"), row)
        layout.addLayout(form)
        self.tabs = QTabWidget()
        self.distance_table = self._make_table(tr("いまの距離 (Å)"), tr("目標 (Å)"), "σ (Å)")
        self.angle_table = self._make_table(tr("いまの角度 (°)"), tr("目標 (°)"), "σ (°)")
        self.tabs.addTab(self.distance_table, tr("距離"))
        self.tabs.addTab(self.angle_table, tr("結合角"))
        layout.addWidget(self.tabs, 1)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        #: 表の行ごとの原子の組(距離は 2 つ、角度は 3 つ)
        self._distance_atoms: list[tuple[AtomRef, ...]] = []
        self._angle_atoms: list[tuple[AtomRef, ...]] = []
        #: 相ごとの、まだ確定していない選択(相を切り替えても消えないように)
        self._chosen: dict[str, list[Restraint]] = {}
        for r in project.restraints:
            self._chosen.setdefault(r.phase, []).append(r)
        self._current: str | None = None
        #: いまの候補を出したときの、距離の上限
        self._limit = float(self.max_distance.value())
        self.phase.currentIndexChanged.connect(self._on_phase_changed)
        self.max_distance.valueChanged.connect(self._on_limit_changed)
        self._on_phase_changed()

    # ------------------------------------------------------------------
    def _make_table(self, now: str, target: str, sigma: str) -> QTableWidget:
        t = QTableWidget(0, 5)
        t.setHorizontalHeaderLabels([tr("使う"), tr("原子の組"), now, target, sigma])
        t.verticalHeader().setVisible(False)
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        t.horizontalHeader().setStretchLastSection(True)
        t.setColumnWidth(COL_USE, 60)
        t.setColumnWidth(COL_ATOMS, 260)
        return t

    def current_phase(self) -> str | None:
        data = self.phase.currentData()
        return str(data) if data else None

    def _on_phase_changed(self) -> None:
        # 前の相の選択を覚えてから、新しい相の候補を出す。数でない欄があると選択を覚えられないので、
        # 知らせて元の相に留まる(以前は、その相の選択が何も言わずに全部消えた)
        if self._current is not None:
            try:
                self._chosen[self._current] = self._read_tables(self._current)
            except ValueError as exc:
                with QSignalBlocker(self.phase):
                    self.phase.setCurrentIndex(self.phase.findData(self._current))
                QMessageBox.warning(self, self.windowTitle(), str(exc))
                return
        self._current = self.current_phase()
        self._refill()

    def _on_limit_changed(self) -> None:
        """距離の上限を変えた: いまの選択を覚えてから、候補を出し直す。"""
        name = self.current_phase()
        if name is not None:
            try:
                self._chosen[name] = self._read_tables(name)
            except ValueError as exc:
                # 数でない欄がある。上限も元に戻し、下の行で知らせる(スピンボックスの矢印を押している
                # 途中なので、別の窓は出さない)
                with QSignalBlocker(self.max_distance):
                    self.max_distance.setValue(self._limit)
                self.note.setText(str(exc))
                return
        self._refill()

    def _refill(self) -> None:
        """いまの相の候補を表に出す(選択は `_chosen` から)。"""
        self._limit = float(self.max_distance.value())
        name = self.current_phase()
        if name is None:
            self.note.setText(tr("構造から強度を計算している相がありません"))
            return
        st = self.project.phases[name].structure
        cutoff = self._limit
        chosen = self._chosen.get(name, [])
        distances: list[tuple[tuple[AtomRef, ...], float, int]] = []
        for a, b, d, count in find_distances(st, cutoff):
            # A–B と B–A の両方が出るので、サイトの順で片方だけ出す
            if structure_index(st, a.label) <= structure_index(st, b.label):
                distances.append(((a, b), d, count))
        angles = [((a, v, c), ang, 1) for a, v, c, ang in find_angles(st, cutoff)]
        self._distance_atoms = self._fill(
            self.distance_table, "distance", distances, chosen, DEFAULT_DISTANCE_SIGMA, 4
        )
        self._angle_atoms = self._fill(
            self.angle_table, "angle", angles, chosen, DEFAULT_ANGLE_SIGMA, 2
        )
        self.note.setText(
            tr(
                "距離の候補 {n_distance} 個、結合角の候補 {n_angle} 個"
                "(同じ長さ・同じ角度で対称性から等価なものは 1 つにまとめてあります)",
                n_distance=len(distances),
                n_angle=len(angles),
            )
        )

    def _fill(
        self,
        table: QTableWidget,
        kind: str,
        candidates: list[tuple[tuple[AtomRef, ...], float, int]],
        chosen: list[Restraint],
        sigma: float,
        digits: int,
    ) -> list[tuple[AtomRef, ...]]:
        name = self.current_phase()
        assert name is not None
        st = self.project.phases[name].structure
        rows: list[tuple[tuple[AtomRef, ...], float, int, Restraint | None]] = []
        used: set[int] = set()
        mine = [r for r in chosen if r.kind == kind]
        for atoms, value, count in candidates:
            match = next(
                (k for k, r in enumerate(mine) if k not in used and _same_atoms(r.atoms, atoms)),
                None,
            )
            if match is not None:
                used.add(match)
            rows.append((atoms, value, count, None if match is None else mine[match]))
        # 候補に無い拘束(距離の上限より遠い、など)も消さずに出す
        for k, r in enumerate(mine):
            if k not in used:
                rows.append((r.atoms, r.value(st), 1, r))
        table.setRowCount(len(rows))
        for row, (atoms, value, count, restraint) in enumerate(rows):
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            use.setCheckState(
                Qt.CheckState.Checked if restraint is not None else Qt.CheckState.Unchecked
            )
            table.setItem(row, COL_USE, use)
            text = "–".join(a.text() for a in atoms) + (f"  ×{count}" if count > 1 else "")
            label = QTableWidgetItem(text)
            label.setFlags(Qt.ItemFlag.ItemIsEnabled)
            table.setItem(row, COL_ATOMS, label)
            now = QTableWidgetItem(f"{value:.{digits}f}")
            now.setFlags(Qt.ItemFlag.ItemIsEnabled)
            table.setItem(row, COL_NOW, now)
            target = restraint.target if restraint is not None else value
            table.setItem(row, COL_TARGET, QTableWidgetItem(f"{target:.{digits}f}"))
            s = restraint.sigma if restraint is not None else sigma
            table.setItem(row, COL_SIGMA, QTableWidgetItem(f"{s:g}"))
        return [atoms for atoms, _v, _c, _r in rows]

    def _read_table(
        self, table: QTableWidget, kind: str, atoms: list[tuple[AtomRef, ...]], phase: str
    ) -> list[Restraint]:
        out: list[Restraint] = []
        for row in range(table.rowCount()):
            use = table.item(row, COL_USE)
            if use is None or use.checkState() != Qt.CheckState.Checked:
                continue
            target_item = table.item(row, COL_TARGET)
            sigma_item = table.item(row, COL_SIGMA)
            label_item = table.item(row, COL_ATOMS)
            label = label_item.text() if label_item is not None else ""
            try:
                target = float(target_item.text()) if target_item is not None else float("nan")
                sigma = float(sigma_item.text()) if sigma_item is not None else float("nan")
                out.append(Restraint(kind, phase, atoms[row], target, sigma))
            except ValueError:
                raise ValueError(
                    tr("{name} の目標と標準偏差は数で入れてください(標準偏差は正の数)", name=label)
                ) from None
        return out

    def _read_tables(self, phase: str) -> list[Restraint]:
        return self._read_table(
            self.distance_table, "distance", self._distance_atoms, phase
        ) + self._read_table(self.angle_table, "angle", self._angle_atoms, phase)

    def restraints(self) -> list[Restraint]:
        """全部の相の拘束(今の相は表から、ほかの相は覚えている選択から)。数でない欄があれば ValueError。"""
        name = self.current_phase()
        chosen = dict(self._chosen)
        if name is not None:
            chosen[name] = self._read_tables(name)
        out: list[Restraint] = []
        for phase in self.project.phases:
            out.extend(chosen.get(phase, []))
        return out

    def accept(self) -> None:
        try:
            self.restraints()
        except ValueError as exc:
            QMessageBox.warning(self, self.windowTitle(), str(exc))
            return
        super().accept()


def _same_atoms(a: tuple[AtomRef, ...], b: tuple[AtomRef, ...]) -> bool:
    """同じ原子の組か(向きが逆でも同じ)。"""
    return a == b or a == tuple(reversed(b))


__all__ = ["RestraintDialog"]
