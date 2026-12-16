"""残差の点検ダイアログのレビュー 2026-12-16(オフスクリーン)。

RB-11: 調べられなかったヒストグラムの表示が、集計の表示で消えない
GB-9: 除外領域を足してフィットの点が足りなくなるなら足さない
RB-5: Kα2 の線の位置の残差は「未同定ピーク」ではなく、除外の候補にしない
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from kaisetsu.api import CWInstrument, Project, Radiation, SampleGeometry, Structure
from kaisetsu.gui import residual_dialog
from kaisetsu.gui.residual_dialog import COL_APPLY, COL_NOTE, ResidualDialog
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.refine.residual import ResidualFeatures

ROOT = Path(__file__).resolve().parents[2]
LAB6_CIF = ROOT / "data" / "public" / "lab6" / "LaB6_COD1000055.cif"
WIDTHS = {"u": 0.004, "v": -0.003, "w": 0.004, "x": 0.02, "y": 0.02}
KA12 = Radiation.xray(1.54056, 1.5444, 0.5)


def _gauss(x: np.ndarray, c: float, fwhm: float, h: float) -> np.ndarray:
    s = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return np.asarray(h * np.exp(-0.5 * ((x - c) / s) ** 2))


def _project(
    *, model: Radiation = KA12, impurity: bool = False, histograms: int = 1, x_max: float = 80.0
) -> Project:
    """Kα1 + Kα2 で作った LaB6 の合成データを、放射線 model で見たプロジェクト(背景とスケールだけ
    合わせる)。impurity が真なら 47.3° に異物のピークを足す。"""
    st = Structure.from_cif(str(LAB6_CIF))
    x = np.arange(20.0, x_max, 0.02)
    sim = Project("sim")
    sim.add_phase(st.copy(), name="L")
    sim.add_histogram(
        PowderData(x, np.ones_like(x)), CWInstrument(KA12, **WIDTHS), SampleGeometry(),
        n_background=2,
    )  # fmt: skip
    sim.build_parameters()
    y_peaks = sim.calculate(0).y_bragg
    y_true = 3000.0 * y_peaks / y_peaks.max() + 20.0
    if impurity:
        y_true = y_true + _gauss(x, 47.3, 0.15, 600.0)
    y = np.random.default_rng(3).poisson(y_true).astype(np.float64)
    proj = Project("fit")
    proj.add_phase(st.copy(), name="L")
    for _ in range(histograms):
        proj.add_histogram(
            PowderData(x, y), CWInstrument(model, **WIDTHS), SampleGeometry(), n_background=3
        )
    proj.build_parameters()
    proj.vary("h*:bkg:*", "h*:L:scale")
    proj.refine(max_cycles=8)
    return proj


# ----------------------------------------------------------------------
# RB-11
# ----------------------------------------------------------------------
def test_failed_histogram_stays_in_the_status(qtbot, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    proj = _project(histograms=2)

    def find(project: Project, hist: int) -> ResidualFeatures:
        if hist == 0:
            raise ValueError("計算できません")
        return ResidualFeatures(hist, 0.1, 1.0)

    monkeypatch.setattr(residual_dialog, "find_residual_features", find)
    dlg = ResidualDialog(proj)
    qtbot.addWidget(dlg)
    text = dlg.status.text()
    # h0 は調べられなかった、h1 には特徴が無い。以前は後ろの 1 文だけが残った
    assert "h0: 調べられませんでした(計算できません)" in text
    assert "残差に目立つ特徴はありません" in text
    dlg.detect()  # 再検出でも同じ(前の回の表示を持ち越さない)
    assert dlg.status.text() == text


def test_all_histograms_failed_does_not_say_no_features(  # type: ignore[no-untyped-def]
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _project(histograms=2)

    def find(project: Project, hist: int) -> ResidualFeatures:
        raise ValueError("計算できません")

    monkeypatch.setattr(residual_dialog, "find_residual_features", find)
    dlg = ResidualDialog(proj)
    qtbot.addWidget(dlg)
    text = dlg.status.text()
    assert "h0: 調べられませんでした" in text and "h1: 調べられませんでした" in text
    assert "残差に目立つ特徴はありません" not in text
    assert not dlg.exclude_btn.isEnabled() and not dlg.copy_btn.isEnabled()


# ----------------------------------------------------------------------
# GB-9
# ----------------------------------------------------------------------
def test_exclusion_that_leaves_too_few_points_is_refused(  # type: ignore[no-untyped-def]
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """フィット範囲が狭い(47.0〜47.6°、31 点)と、未同定ピークの除外範囲(±2.5 FWHM)が
    大半を覆う。以前は確かめずに足して、フィットに使える点が 12 点になった。"""
    proj = _project(impurity=True)
    proj.set_range(0, 47.0, 47.6)
    h = proj.histograms[0]
    n_before = int(np.count_nonzero(h.mask()))
    assert n_before >= 30
    dlg = ResidualDialog(proj)
    qtbot.addWidget(dlg)
    feats = dlg.features[0]
    i_peak = next(i for i, p in enumerate(feats.peaks) if p.unindexed)
    p = feats.peaks[i_peak]
    assert abs(p.position - 47.3) < 0.1 and p.lo < 47.2 and p.hi > 47.4
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(str(a[2])))
    dlg.set_checked("未同定ピーク", 0, i_peak)
    assert dlg.apply_excludes() == 0
    assert h.excluded == [] and int(np.count_nonzero(h.mask())) == n_before
    assert len(shown) == 1 and "h0" in shown[0] and "点しか残りません" in shown[0]
    assert not any("除外領域を追加" in line for line in proj.log)


def test_exclusion_with_enough_points_is_still_added(  # type: ignore[no-untyped-def]
    qtbot, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj = _project(impurity=True)
    dlg = ResidualDialog(proj)
    qtbot.addWidget(dlg)
    shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(str(a[2])))
    i_peak = next(i for i, p in enumerate(dlg.features[0].peaks) if p.unindexed)
    dlg.set_checked("未同定ピーク", 0, i_peak)
    assert dlg.apply_excludes() == 1
    h = proj.histograms[0]
    assert len(h.excluded) == 1 and h.excluded[0][0] < 47.3 < h.excluded[0][1]
    assert shown == []


# ----------------------------------------------------------------------
# RB-5
# ----------------------------------------------------------------------
def test_kalpha2_residuals_are_not_exclusion_candidates(qtbot) -> None:  # type: ignore[no-untyped-def]
    """Kα1 だけのモデルで Kα1 + Kα2 のデータを見る。Kα2 の残差は除外の候補(チェック欄)に出さず、
    判定の欄で Kα2 の線の位置だと知らせる。"""
    proj = _project(model=Radiation.xray(1.54056), x_max=120.0)
    dlg = ResidualDialog(proj)
    qtbot.addWidget(dlg)
    kinds = [k for k, _, _ in dlg._rows]
    assert "強度の不一致" in kinds and "未同定ピーク" not in kinds
    assert not dlg.exclude_btn.isEnabled()
    rows = [r for r, (k, _, _) in enumerate(dlg._rows) if k == "強度の不一致"]
    notes = [dlg.table.item(r, COL_NOTE).text() for r in rows]
    assert sum("Kα2 線の位置" in n and "入っていない" in n for n in notes) >= 5, notes
    for r in rows:
        assert not dlg.table.item(r, COL_APPLY).flags() & Qt.ItemFlag.ItemIsUserCheckable
