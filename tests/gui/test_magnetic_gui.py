"""磁気構造の相を GUI で扱う: magCIF の読み込み、モーメントの表示と精密化、磁気形状因子の設定。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from kaisetsu.api import (
    AtomSite,
    CWInstrument,
    Lattice,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
)
from kaisetsu.crystal.cif import write_structure
from kaisetsu.gui import magnetic_dialog as magnetic_mod
from kaisetsu.gui.magnetic_dialog import MagneticFormDialog
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.io.project import clone_project
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.scattering import magnetic as magff


@pytest.fixture(autouse=True)
def _restore_table() -> Iterator[None]:
    """テストが足した係数を、あとで元に戻す。"""
    before = dict(magff._TABLE)
    yield
    magff._TABLE.clear()
    magff._TABLE.update(before)


def _structure(moment: float, species: str = "Mn") -> Structure:
    sg = SpaceGroup.from_magnetic_symops(
        ["x,y,z,+1"], ["x,y,z,+1", "x+1/2,y+1/2,z+1/2,-1"], name="P_I 1"
    )
    return Structure(
        Lattice.from_parameters([4.0, 4.0, 6.0, 90, 90, 90]),
        sg,
        [
            AtomSite("Mn", species, [0, 0, 0], u_iso=0.004, moment=[moment, 0.0, 0.0]),
            AtomSite("O", "O", [0.25, 0.25, 0.3], u_iso=0.006),
        ],
        name="afm",
    )


def _instrument() -> CWInstrument:
    return CWInstrument(Radiation.neutron(1.6), u=0.05, v=-0.06, w=0.08, x=0.0, y=0.0)


@pytest.fixture
def magnetic_window(qtbot, tmp_path: Path) -> MainWindow:  # type: ignore[no-untyped-def]
    """合成の中性子データ(真値 2.4 μB)と、1.5 μB から始める magCIF を GUI の経路で読み込んだ窓。"""
    truth = _structure(2.4)
    truth.sites[0].magnetic_form = "Mn2+"
    x = np.arange(8.0, 100.0, 0.05)
    sim = Project("sim")
    sim.add_phase(truth, name="afm")
    sim.add_histogram(
        PowderData(x, np.ones_like(x)),
        _instrument(),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=2,
    )
    sim.build_parameters()
    sim.params["h0:afm:scale"].value = 40.0
    sim.params["h0:bkg:0"].value = 30.0
    sim.params.apply_all()
    y = np.random.default_rng(3).poisson(sim.calculate(0).y_calc).astype(np.float64)
    np.savetxt(tmp_path / "n.xy", np.column_stack([x, y]))
    write_structure(_structure(1.5), tmp_path / "afm.mcif")
    win = MainWindow()
    qtbot.addWidget(win)
    told: list[str] = []
    win._inform = lambda title, text: told.append(text)  # type: ignore[method-assign]
    assert win.load_data_file(
        str(tmp_path / "n.xy"),
        _instrument(),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=2,
    )
    assert win.add_phase_file(str(tmp_path / "afm.mcif"), name="afm")
    win.told = told  # type: ignore[attr-defined]
    return win


def _shown_names(win: MainWindow) -> list[str]:
    model = win.param_filter
    return [str(model.index(r, 0).data()) for r in range(model.rowCount())]


def test_magcif_is_loaded_with_moments_and_a_chosen_form_factor(
    magnetic_window: MainWindow,
) -> None:
    win = magnetic_window
    st = win.project.phases["afm"].structure
    assert st.is_magnetic and st.spacegroup.has_time_reversal
    # CIF の元素記号に価数が無い: よくあるイオンを選んで知らせる
    assert st.site("Mn").magnetic_form == "Mn2+"
    assert any("磁気形状因子は Mn2+ のものを使います" in t for t in win.told)  # type: ignore[attr-defined]
    assert win.project.params["afm:Mn:mx"].value == 1.5
    # 磁気反射(h+k+l が奇数)が計算パターンに入っている
    tbl = win.project.calculate(0).peaks[0]
    assert np.any((tbl.hkl.sum(axis=1) % 2 == 1) & (tbl.f2 > 1.0))
    # 「磁気」のボタンでモーメントの成分だけになる
    win._quick_filter("*:*:m[xyz]", "phase")
    assert _shown_names(win) == ["afm:Mn:mx", "afm:Mn:my", "afm:Mn:mz"]


def test_refining_the_moment_and_the_summary(qtbot, magnetic_window: MainWindow) -> None:
    win = magnetic_window
    win.project.vary("h0:bkg:*", "h0:afm:scale", "afm:Mn:mx")
    win.refine()
    qtbot.waitUntil(lambda: not win.is_running(), timeout=120_000)
    mx = win.project.params["afm:Mn:mx"]
    assert mx.esd is not None and abs(mx.value - 2.4) < 4 * mx.esd
    text = win.project.summary()
    assert "磁気空間群 P_I 1" in text
    line = next(ln for ln in text.splitlines() if "Mn の磁気モーメント" in ln)
    assert " ± " in line and "磁気形状因子 Mn2+" in line


def test_form_factor_dialog_changes_the_ion(
    qtbot, magnetic_window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    win = magnetic_window
    win.project.vary("h0:afm:scale")
    win.refine()
    qtbot.waitUntil(lambda: not win.is_running(), timeout=120_000)
    assert win.act_undo.isEnabled()
    win.project_path = tmp_path / "p.kaisetsu.json"
    assert win.save_project() and not win.is_dirty()
    before = win.project.calculate(0).y_calc.copy()

    def choose(self: MagneticFormDialog) -> object:
        assert [self.combos["Mn"].itemData(i) for i in range(self.combos["Mn"].count())] == [
            "Mn0",
            "Mn1+",
            "Mn2+",
            "Mn3+",
            "Mn4+",
        ]
        assert self.combos["Mn"].currentData() == "Mn2+" and "O" not in self.combos
        self.combos["Mn"].setCurrentIndex(self.combos["Mn"].findData("Mn3+"))
        return MagneticFormDialog.DialogCode.Accepted

    monkeypatch.setattr(magnetic_mod.MagneticFormDialog, "exec", choose)
    win.edit_magnetic_form()
    site = win.project.phases["afm"].structure.site("Mn")
    assert site.magnetic_form == "Mn3+" and site.lande_g == 2.0
    assert win.is_dirty() and not win.act_undo.isEnabled() and win.project.last_fit is None
    assert "相 afm の磁気形状因子を変えました: Mn: Mn3+, g = 2.0000" in win.log_view.toPlainText()
    after = win.project.calculate(0).y_calc
    assert np.max(np.abs(after - before)) > 1.0  # 磁気反射の強度が変わる
    # 何も変えずに OK しても、未保存にしない
    assert win.save_project() and not win.is_dirty()
    monkeypatch.setattr(
        magnetic_mod.MagneticFormDialog, "exec", lambda self: MagneticFormDialog.DialogCode.Accepted
    )
    win.edit_magnetic_form()
    assert not win.is_dirty()
    # 保存して開き直しても、選んだイオンが残る
    assert win.open_project_file(str(win.project_path))
    assert win.project.phases["afm"].structure.site("Mn").magnetic_form == "Mn3+"


def test_dialog_fills_the_default_g_of_the_chosen_ion(qtbot) -> None:  # type: ignore[no-untyped-def]
    # 表に無い名前で登録した係数(中性の Ho)も選択肢に出る
    magff.register_magnetic_form_factor("Ho0", (0.4, 12.0, 0.6, 5.0, 0.0, 0.0, 0.0))
    ho = AtomSite("Ho1", "Ho", [0, 0, 0], moment=[0.0, 0.0, 8.0], magnetic_form="Ho0")
    ir = AtomSite("Ir1", "Ir4+", [0.5, 0.5, 0.5], moment=[0.0, 0.0, 0.5])
    dlg = MagneticFormDialog([ho, ir])
    qtbot.addWidget(dlg)
    assert set(dlg.combos) == {"Ho1"}  # Ir は表に係数が無いので選べない
    items = [dlg.combos["Ho1"].itemData(i) for i in range(dlg.combos["Ho1"].count())]
    assert items == ["Ho0", "Ho2+", "Ho3+"]
    assert dlg.selection() == {"Ho1": ("Ho0", 2.0)}
    dlg.combos["Ho1"].setCurrentIndex(dlg.combos["Ho1"].findData("Ho3+"))
    assert dlg.selection()["Ho1"] == ("Ho3+", pytest.approx(1.25))
    dlg.g_spins["Ho1"].setValue(1.1)  # 手で直した値はそのまま返る
    assert dlg.selection()["Ho1"] == ("Ho3+", pytest.approx(1.1))


def test_phase_without_moments_is_explained(tiny_window: MainWindow) -> None:
    win = tiny_window
    told: list[str] = []
    win._inform = lambda title, text: told.append(text)  # type: ignore[method-assign]
    win.edit_magnetic_form()
    assert len(told) == 1 and "磁気モーメントがありません" in told[0] and ".mcif" in told[0]


def test_ion_without_coefficients_does_not_raise(qtbot, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """係数の無いイオンの magCIF: 相は入り、計算できない理由がログと要約の窓に出る(例外にしない)。"""
    write_structure(_structure(2.0, species="Ir4+"), tmp_path / "ir.mcif")
    x = np.arange(8.0, 100.0, 0.05)
    np.savetxt(tmp_path / "n.xy", np.column_stack([x, 100.0 + 5.0 * np.sin(x)]))
    win = MainWindow()
    qtbot.addWidget(win)
    told: list[str] = []
    win._inform = lambda title, text: told.append(text)  # type: ignore[method-assign]
    assert win.load_data_file(
        str(tmp_path / "n.xy"),
        _instrument(),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=2,
    )
    assert win.add_phase_file(str(tmp_path / "ir.mcif"), name="afm")
    assert any("Ir4+ の磁気形状因子の係数がありません" in t for t in told)
    win.recalculate()
    assert "計算に失敗しました: 磁気形状因子の係数がありません: Ir4+" in win.log_view.toPlainText()
    win.show_summary()
    assert "計算に失敗しました" in told[-1]
    # 値を戻す操作でも、例外を外に漏らさない(以前は「初期値に戻す」と Ctrl+Z がエラーの窓になった)
    win.project.params["h0:bkg:0"].value += 10.0
    win.reset_to_initial(confirm=False)
    win._reset_shown()
    win.undo_refine()
    # 別の状態との入れ替え(結果の反映と、その取り消し)も同じ
    assert win._adopt_refined(clone_project(win.project), "入れ替え")
    win.undo_refine()
    assert "計算: " not in win.log_view.toPlainText()
