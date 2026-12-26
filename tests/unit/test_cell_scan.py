"""格子定数の初期値の走査(`kaisetsu.refine.cell_scan`)と、それを使う標準手順・逐次精密化。

合成 LaB6(放射光級の鋭い幅、最大 2 万カウント)で、
(1) 初期値が +0.6% ずれていると走査無しの「格子定数とピーク位置」は谷を見つけられないが、
    走査は正しい倍率を採ること、
(2) 走査付きの標準手順は ±3% のずれからでも真値に戻ること(走査無しでは発散する)、
(3) 初期値が正しければ何も変えないこと、
(4) 逐次精密化で格子定数が 1.5% 跳んだデータも、振り直しで成功すること、
(5) ±3% に広げるかを Rwp の大きさではなく断面の谷の有無で決めること(2026-12-13)、
(6) 混合物で、少ない相を主な相のピークに重なる位置へ動かさないこと
を確かめる。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import CWInstrument, Project, Radiation, SampleGeometry, Structure
from kaisetsu.crystal import AtomSite, Lattice, SpaceGroup
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.refine.cell_scan import scan_all_cells, scan_cell, scan_step
from kaisetsu.refine.recipe import standard_recipe
from kaisetsu.refine.sequential import refine_sequence

ROOT = Path(__file__).resolve().parents[2]
LAB6_CIF = ROOT / "data" / "public" / "lab6" / "LaB6_COD1000055.cif"
SHARP = {"u": 0.001, "v": -0.001, "w": 0.0015, "x": 0.005, "y": 0.005}
#: 実験室級の幅(FWHM 約 0.1°)。裾が広く、±1% の外の谷にも裾が掛かる
LAB = {"u": 0.004, "v": -0.002, "w": 0.003, "x": 0.02, "y": 0.02}
A_TRUE = Structure.from_cif(str(LAB6_CIF)).lattice.a


def _synthetic(
    a_factor: float = 1.0, seed: int = 3, *, widths: dict[str, float] = SHARP, bkg: float = 0.0
) -> PowderData:
    st = Structure.from_cif(str(LAB6_CIF)).copy()
    sim = Project("sim")
    sim.add_phase(st, name="L")
    x = np.arange(20.0, 120.0, 0.01)
    sim.add_histogram(
        PowderData(x, np.ones_like(x)),
        CWInstrument(Radiation.xray(1.54056, 1.5444, 0.5), **widths),
        SampleGeometry(),
        n_background=2,
    )
    sim.build_parameters()
    p = sim.params["L:cell:a"]
    p.value = A_TRUE * a_factor
    sim.params.evaluate_ties()
    sim.params.apply_all()
    y_peaks = sim.calculate(0).y_bragg
    y_true = 20000.0 * y_peaks / y_peaks.max() + 30.0 + 0.3 * x + bkg * (1.0 + 0.01 * x)
    y = np.random.default_rng(seed).poisson(y_true).astype(np.float64)
    return PowderData(x, y)


def _project(data: PowderData, a_factor: float, *, widths: dict[str, float] = SHARP) -> Project:
    proj = Project("fit")
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    proj.add_histogram(
        data,
        CWInstrument(Radiation.xray(1.54056, 1.5444, 0.5), **widths),
        SampleGeometry(),
        n_background=6,
    )
    proj.build_parameters()
    p = proj.params["L:cell:a"]
    p.value = p.value * a_factor
    proj.params.evaluate_ties()
    proj.params.apply_all()
    return proj


def _recipe(**kw: bool) -> object:
    return standard_recipe(
        "*", "h0", coordinates=False, adp=False, try_no_kalpha2=False, humps=False, **kw
    )


def test_scan_finds_the_basin_from_0_6_percent_off() -> None:
    proj = _project(_synthetic(), 1.006)
    step, half = scan_step(proj)
    assert 2e-5 <= step <= 5e-4 and 2 * half + 1 <= 801
    r = scan_cell(proj, "L")
    assert r.adopted and r.names == ["L:cell:a"]
    assert abs(r.factors["L:cell:a"] - 1 / 1.006) < 2 * step
    assert r.rwp_after < 0.3 * r.rwp_before
    assert abs(proj.params["L:cell:a"].value - A_TRUE) < 1e-3
    assert "採りました" in r.message


def test_scan_keeps_a_correct_start() -> None:
    proj = _project(_synthetic(), 1.0)
    r = scan_cell(proj, "L")
    assert not r.adopted
    assert "初期値のままが最良" in r.message
    assert abs(proj.params["L:cell:a"].value - A_TRUE) < 1e-9


@pytest.mark.parametrize("a_factor", [1.006, 1.03, 0.97])
def test_recipe_with_scan_recovers_from_wrong_start(a_factor: float) -> None:
    proj = _project(_synthetic(), a_factor)
    stage_a: dict[str, float] = {}

    def _progress(step: object, _res: object) -> None:
        stage_a[getattr(step, "name", "")] = proj.params["L:cell:a"].value

    _recipe().run(proj, progress=_progress)  # type: ignore[attr-defined]
    assert any("格子定数の初期値を振る" in line and "採りました" in line for line in proj.log)
    # 走査のおかげで「格子定数とピーク位置」の段階で既に真値に着く
    assert abs(stage_a["格子定数とピーク位置"] - A_TRUE) < 2e-4
    assert abs(proj.params["L:cell:a"].value - A_TRUE) < 1e-4
    assert proj.rfactors()["total"].rwp < 0.12


def test_recipe_without_scan_is_trapped_at_0_6_percent() -> None:
    """走査無しでは「格子定数とピーク位置」が谷を見つけられない(走査を入れた理由)。"""
    proj = _project(_synthetic(), 1.006)
    stage_a: dict[str, float] = {}

    def _progress(step: object, _res: object) -> None:
        stage_a[getattr(step, "name", "")] = proj.params["L:cell:a"].value

    _recipe(cell_scan=False).run(proj, progress=_progress)  # type: ignore[attr-defined]
    assert abs(stage_a["格子定数とピーク位置"] - A_TRUE) > 1e-2


def test_sequence_recovers_after_lattice_jump(tmp_path: Path) -> None:
    """3 つ目で格子定数が 1.5% 跳ぶ系列。振り直しで 3 つ目も成功し、以後も続く。"""
    paths: list[Path] = []
    for i, f in enumerate((1.0, 1.002, 1.017, 1.019)):
        d = _synthetic(f, seed=10 + i)
        p = tmp_path / f"T{i}.xy"
        np.savetxt(p, np.column_stack([d.x, d.y]), fmt="%.4f %.1f")
        paths.append(p)
    proj = _project(_synthetic(), 1.0)
    proj.vary("h0:bkg:*", "h0:L:scale", "L:cell:a", "h0:inst:zero")
    proj.refine(max_cycles=10)
    res = refine_sequence(proj, paths, params=["L:cell:a"], max_cycles=10)
    assert [r.ok for r in res.rows] == [True, True, True, True]
    a = res.column("L:cell:a")
    assert np.allclose(a, A_TRUE * np.array([1.0, 1.002, 1.017, 1.019]), atol=2e-4)
    assert "振り直して再精密化" in res.rows[2].message


def test_sequence_without_scan_fails_after_jump(tmp_path: Path) -> None:
    paths: list[Path] = []
    for i, f in enumerate((1.0, 1.017)):
        d = _synthetic(f, seed=20 + i)
        p = tmp_path / f"T{i}.xy"
        np.savetxt(p, np.column_stack([d.x, d.y]), fmt="%.4f %.1f")
        paths.append(p)
    proj = _project(_synthetic(), 1.0)
    proj.vary("h0:bkg:*", "h0:L:scale", "L:cell:a", "h0:inst:zero")
    proj.refine(max_cycles=10)
    res = refine_sequence(proj, paths, params=["L:cell:a"], max_cycles=10, cell_scan=False)
    a = res.column("L:cell:a")
    assert not res.rows[1].ok or abs(a[1] - A_TRUE * 1.017) > 1e-3


@pytest.mark.parametrize("a_factor", [1.015, 0.985])
def test_scan_widens_when_the_minimum_is_at_the_edge(a_factor: float) -> None:
    """裾の広い幅では ±1% の端に向かって下がるだけ。以前は端(±1% ちょうど)を採って止まり、
    0.5% ずれたまま精密化に入った。端の最小は谷ではないので広げる。"""
    proj = _project(_synthetic(widths=LAB), a_factor, widths=LAB)
    step, _ = scan_step(proj)
    r = scan_cell(proj, "L")
    assert r.adopted and "±3.0%" in r.message
    assert abs(proj.params["L:cell:a"].value / A_TRUE - 1.0) < 2 * step


def test_scan_does_not_widen_when_the_start_is_in_a_valley() -> None:
    """幅が合っていない(背景や幅を合わせる前の実データと同じ)と、初期値が正しくても Rwp は
    25% を超える。以前はそれで毎回 ±3% まで振り直していた(点数が 4 倍)。"""
    proj = _project(_synthetic(widths=LAB), 1.0)
    _, half = scan_step(proj)
    r = scan_cell(proj, "L")
    assert r.rwp_before > 0.25
    assert not r.adopted and "±1.0%" in r.message and "初期値のままが最良" in r.message
    assert r.n_points == 2 * half + 1


@pytest.mark.parametrize("a_factor", [1.02, 0.975])
def test_scan_widens_with_a_high_background_even_if_rwp_is_low(a_factor: float) -> None:
    """背景が高いと、ピークがまったく重ならなくても Rwp は 7% 程度。以前は「Rwp が 25% より
    悪いときだけ広げる」ので、2〜3% ずれたまま精密化に入った。"""
    proj = _project(_synthetic(bkg=3000.0), a_factor)
    step, _ = scan_step(proj)
    r = scan_cell(proj, "L")
    assert r.rwp_before < 0.25
    assert r.adopted and "±3.0%" in r.message
    assert abs(proj.params["L:cell:a"].value / A_TRUE - 1.0) < 2 * step


def test_valley_index_rules() -> None:
    from kaisetsu.refine.cell_scan import _valley_index

    flat = np.full(21, 0.7)
    assert _valley_index(flat) is None
    dip = flat.copy()
    dip[10] = 0.3
    assert _valley_index(dip) == 10
    shallow = flat.copy()
    shallow[12] = 0.66  # 中央値の 6% 下: 谷とみなさない
    assert _valley_index(shallow) is None
    edge = flat.copy()
    edge[0], edge[1] = 0.3, 0.5  # 端に向かって下がるだけ
    assert _valley_index(edge) is None
    edge[1] = 0.2  # 端から 1 刻み以内も端
    assert _valley_index(edge) is None


def test_scan_all_cells_handles_le_bail_phase() -> None:
    proj = _project(_synthetic(), 1.004)
    proj.start_le_bail("L")
    proj.build_parameters()
    results = scan_all_cells(proj)
    assert len(results) == 1 and results[0].adopted
    assert abs(proj.params["L:cell:a"].value - A_TRUE) < 1e-3


def _two_phase_project() -> Project:
    """LaB6 のデータに、LaB6 と、データには無い 2 つ目の相(同じ構造の写し)を入れたプロジェクト。"""
    proj = Project("fit")
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="W")
    proj.add_histogram(
        _synthetic(),
        CWInstrument(Radiation.xray(1.54056, 1.5444, 0.5), **SHARP),
        SampleGeometry(),
        n_background=6,
    )
    proj.build_parameters()
    return proj


@pytest.mark.parametrize(
    ("two_phases", "depth", "adopted"),
    [(True, 0.11, False), (True, 0.3, True), (False, 0.11, True)],
    ids=["two phases, shallow edge", "two phases, deep edge", "one phase, shallow edge"],
)
def test_shallow_minimum_at_the_edge_of_the_wide_scan(
    two_phases: bool, depth: float, adopted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """相が 2 つ以上あるとき、広げた範囲の端の浅い最小は採らない(2026-12-19)。

    散乱の弱い相の断面には、まだ合っていない主相の残差にその相のピークが重なっただけの最小が出る。
    実データ(Na2Ca3Al2F14 + 少量の CaF2、中性子)で、CaF2 の断面の最小が −3.1% の端(深さ 0.12)に
    あり、採ると格子定数が 5.464 から 5.296 Å に動いて、精密化でも戻らなかった(5.345 Å、変位
    パラメータは負)。1 相のときは今までどおり採る(谷が範囲のすぐ外にある場合の裾)。
    """
    from kaisetsu.refine import cell_scan as cs

    proj = _two_phase_project() if two_phases else _project(_synthetic(), 1.0)
    phase = "W" if two_phases else "L"
    before = proj.params[f"{phase}:cell:a"].value
    base = cs.analytic_rwp(proj)

    def fake_scan(  # 断面: ±1% は平ら、±3% は左端だけが低い
        _project: Project, _params: object, step: float, half: int, *_rest: object
    ) -> tuple[np.ndarray, np.ndarray]:
        f = 1.0 + step * np.arange(-half, half + 1)
        rwp = np.full(len(f), base)
        if step * half > 1.5 * cs.CELL_SCAN_SPAN:
            rwp[0] = base * (1.0 - depth)
        return f, rwp

    monkeypatch.setattr(cs, "_scan_1d", fake_scan)
    r = scan_cell(proj, phase)
    assert r.adopted is adopted
    after = proj.params[f"{phase}:cell:a"].value
    assert (abs(after / before - 1.0) > 0.02) is adopted


def _mixture(minor_height: float, factors: dict[str, float], *, broad: bool = False) -> Project:
    """PbSO4 に ZnO が混じったデータと、格子定数を factors 倍から始めるプロジェクト。

    broad なら、試料のピークを装置の設定から計算した幅より広くする(実験室の普通のデータと同じ)。
    """
    x = np.arange(20.0, 100.0, 0.02)
    radiation = Radiation.xray(1.54056, 1.5444, 0.5)
    phases = {
        "P": Structure.from_cif(str(ROOT / "data" / "public" / "pbso4" / "PbSO4-Wyckoff.cif")),
        "Z": Structure(
            Lattice.hexagonal(*ZNO_CELL),
            SpaceGroup.from_symbol("P 63 m c"),
            [
                AtomSite("Zn1", "Zn", (1 / 3, 2 / 3, 0.0)),
                AtomSite("O1", "O", (1 / 3, 2 / 3, 0.382)),
            ],
        ),
    }
    y = 150.0 * (1.0 + 0.004 * x)
    for name, height in (("P", 1.0), ("Z", minor_height)):
        sim = Project("sim")
        sim.add_phase(phases[name].copy(), name=name)
        widths = {**LAB, "w": 0.006, "x": 0.07, "y": 0.09} if broad else LAB
        inst = CWInstrument(radiation, **widths)
        sim.add_histogram(PowderData(x, np.ones_like(x)), inst, SampleGeometry(), n_background=2)
        sim.build_parameters()
        bragg = sim.calculate(0).y_bragg
        y += 8000.0 * height * bragg / bragg.max()
    proj = Project("fit")
    for name, st in phases.items():
        proj.add_phase(st.copy(), name=name)
    data = PowderData(x, np.random.default_rng(11).poisson(y).astype(np.float64))
    proj.add_histogram(data, CWInstrument(radiation, **LAB), SampleGeometry(), n_background=6)
    proj.build_parameters()
    for name, factor in factors.items():
        proj.params[name].value *= factor
    proj.params.evaluate_ties()
    proj.params.apply_all()
    return proj


ZNO_CELL = (3.2498, 5.2066)


@pytest.mark.parametrize("minor_height", [0.0, 0.01, 0.2])
def test_scan_does_not_move_a_correct_minor_phase(minor_height: float) -> None:
    """混合物の少ない相の格子定数を、主な相のピークに重なる位置へ動かさない。

    以前は全部の相に共通の 1 つのスケールで測っていたので、少ない相も主な相と同じくらい強い
    つもりで計算し、ピーク高さが主な相の 0% と 1% のとき、正しい初期値の ZnO を −2.7% 動かした。
    """
    proj = _mixture(minor_height, {})
    scan_all_cells(proj)
    assert proj.params["Z:cell:a"].value == pytest.approx(ZNO_CELL[0], rel=1e-3)
    assert proj.params["Z:cell:c"].value == pytest.approx(ZNO_CELL[1], rel=1e-3)


def test_scan_finds_both_phases_of_a_mixture() -> None:
    """相ごとにスケールを合わせるので、混合物でも、ずれた相を 1 つずつ正しい位置に戻せる。"""
    off = {"P:cell:a": 1.004, "P:cell:b": 1.004, "P:cell:c": 1.004, "Z:cell:a": 1.007}
    proj = _mixture(0.2, off, broad=True)
    true = Structure.from_cif(str(ROOT / "data" / "public" / "pbso4" / "PbSO4-Wyckoff.cif")).lattice
    scan_all_cells(proj)
    for axis in "abc":
        assert proj.params[f"P:cell:{axis}"].value == pytest.approx(getattr(true, axis), rel=1e-3)
    assert proj.params["Z:cell:a"].value == pytest.approx(ZNO_CELL[0], rel=1e-3)
    assert proj.params["Z:cell:c"].value == pytest.approx(ZNO_CELL[1], rel=1e-3)


def test_best_scales_are_not_negative_and_survive_identical_phases() -> None:
    """スケールは 0 以上。同じ形の相が 2 つあっても、強度の無い相があっても、答えを返す。"""
    from kaisetsu.refine.cell_scan import _best_scales

    x = np.linspace(0.0, 10.0, 200)
    a, b = np.exp(-((x - 3.0) ** 2)), np.exp(-((x - 7.0) ** 2))
    w = np.ones_like(x)
    assert _best_scales(np.array([a, b]), 2.0 * a + 0.5 * b, w) == pytest.approx(
        [2.0, 0.5], rel=1e-6
    )
    assert _best_scales(np.array([a, b]), 2.0 * a - 0.5 * b, w)[1] == 0.0
    twin = _best_scales(np.array([a, a, np.zeros_like(x)]), 2.0 * a, w)
    assert np.all(twin >= 0.0) and twin[2] == 0.0 and twin[0] + twin[1] == pytest.approx(2.0)
    assert _best_scales(np.zeros((0, len(x))), a, w).shape == (0,)
