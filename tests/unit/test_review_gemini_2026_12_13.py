"""Gemini 4 Neon(xhigh)のレビュー(2026-12-13、48bb8cd..HEAD)の指摘の回帰テスト。

記録: docs/validation/realdata_2026-12-12.md の 8 節。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    CWInstrument,
    PDFData,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    Structure,
)
from kaisetsu.refine.recipe import Recipe, Step


def _ni(data_dir: Path, inst: CWInstrument, x: np.ndarray | None = None) -> Project:
    p = Project()
    xs = np.linspace(40.0, 100.0, 3001) if x is None else x
    p.add_histogram(
        PowderData(xs, np.ones_like(xs), weight=np.ones_like(xs)),
        inst,
        SampleGeometry(),
        n_background=2,
    )
    p.add_phase(Structure.from_cif(str(data_dir / "pdf" / "Ni.cif")), name="Ni")
    return p


def test_kalpha2_trial_with_fixed_w_is_not_cut_short(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2-1 / 3-1: W が固定(Le Bail 一括の既定「試料の広がりだけ」)なら、W だけの段と早めの
    打ち切りをせず X, Y を動かしたまま 1 段で試す。Kα1 だけのデータで Kα2 なしを採る。"""
    calls: list[list[str]] = []
    real = Project.refine

    def counting(self: Project, *a: object, **k: object):  # type: ignore[no-untyped-def]
        calls.append([q.name for q in self.params.free() if ":inst:" in q.name])
        return real(self, *a, **k)

    monkeypatch.setattr(Project, "refine", counting)
    truth = _ni(data_dir, CWInstrument(Radiation.xray(1.5405929), w=0.004, x=0.05, y=0.05))
    y = truth.calculate().y_calc + 10.0
    p = _ni(
        data_dir,
        CWInstrument(Radiation.xray(1.5405929, 1.5444274, 0.5), w=0.004, x=0.02, y=0.02),
    )
    h = p.histograms[0]
    h.data.y[:] = y
    h.data.weight[:] = 1.0 / y
    p.vary("h0:bkg:*", "h0:Ni:scale", "h0:inst:x", "h0:inst:y")  # W は固定
    r = Recipe("試行")
    r.add("Kα2 なしを試す", [], 10, kind="kalpha2_trial")
    r.run(p, reset=False)
    assert h.instrument.radiation.ratio2 == 0.0
    assert any("Kα2 なしの方が合います" in m for m in p.log)
    # 1 段で、幅(X, Y)を動かしたまま(以前は X, Y を固定した「W の段」で幅が 1 つも動かなかった)
    assert calls == [["h0:inst:x", "h0:inst:y"]]


def test_width_guard_does_not_refine_with_nothing_free(data_dir: Path) -> None:
    """2-3: 幅だけを動かす段階で最後の 1 つを固定しても落ちない(以前は ValueError)。"""
    p = _ni(data_dir, CWInstrument(Radiation.xray(1.5406), w=0.01, x=-0.5))
    p.vary("h0:inst:x")
    snapshot = {q.name: q.value for q in p.params}
    r = Recipe("試験")
    r._guard_widths(p, Step("幅", ()), snapshot, None, None, final=True)  # type: ignore[arg-type]
    assert p.params["h0:inst:x"].value == 0.0 and not p.params.free()


def test_lorentz_guard_runs_when_the_last_step_is_skipped(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2-2: 最後の精密化の段階が飛ばされても(対象のパラメータが無い)、最後にローレンツ幅を見る。"""
    from kaisetsu.refine.width_check import width_violations

    p = _ni(data_dir, CWInstrument(Radiation.xray(1.5406), w=0.01, x=-0.5))
    monkeypatch.setattr(Project, "refine", lambda self, *a, **k: None)  # 値は動かさない
    r = Recipe("試験")
    r.add("幅", ["h0:inst:x", "h0:bkg:*"], 5)
    r.add("表面粗さ", ["h0:sample:rough_a"], 5)  # 平板でないので対象なし → 飛ばされる
    from kaisetsu.pattern.instrument import GeometryKind

    p.histograms[0].sample = SampleGeometry(GeometryKind.DEBYE_SCHERRER)
    p.build_parameters()
    r.run(p)
    assert not [v for v in width_violations(p) if v.kind == "lorentz"]
    assert p.params["h0:inst:x"].value == 0.0


def test_le_bail_recipe_can_skip_the_kalpha2_trial() -> None:
    """3-2: Le Bail の手順でも Kα2 の試行を外せる(ウィザードで Rietveld 側を外したとき)。"""
    from kaisetsu.refine.lattice import le_bail_recipe

    assert any(s.kind == "kalpha2_trial" for s in le_bail_recipe("h0").steps)
    assert not any(
        s.kind == "kalpha2_trial" for s in le_bail_recipe("h0", try_no_kalpha2=False).steps
    )


def test_cell_scan_fast_path_with_ties_and_histograms_without_the_phase(data_dir: Path) -> None:
    """5-1 / 5-3 / 5-4: 他の相が走査する相の格子定数に拘束されていれば使い回さない。走査する相を
    含まないヒストグラムがあっても全相を計算したときと同じ。"""
    from kaisetsu.refine import cell_scan

    p = _ni(data_dir, CWInstrument(Radiation.xray(1.5406), w=0.01))
    p.add_phase(Structure.from_cif(str(data_dir / "nac" / "CaF2.cif")), name="CaF2")
    x2 = np.linspace(30.0, 90.0, 1201)
    h2 = p.add_histogram(
        PowderData(x2, np.ones_like(x2), weight=np.ones_like(x2)),
        CWInstrument(Radiation.xray(1.5406), w=0.01),
        SampleGeometry(),
        n_background=2,
        phases=["Ni"],
    )
    for i, h in enumerate(p.histograms):
        h.data.y[:] = p.calculate(i).y_calc + 5.0
    assert "CaF2" not in h2.contributions
    assert np.all(p.phase_pattern(1, "CaF2") == 0.0)
    frozen = cell_scan._freeze_others(p, "CaF2")
    assert frozen is not None
    p.params["CaF2:cell:a"].value *= 1.002
    p.params.evaluate_ties()
    p.params.apply_all()
    assert cell_scan.analytic_rwp(p, frozen) == pytest.approx(cell_scan.analytic_rwp(p), rel=1e-10)
    p.tie("Ni:cell:a", "CaF2:cell:a", 0.64)  # Ni が CaF2 に連動する(同型相の拘束の例)
    assert cell_scan._freeze_others(p, "CaF2") is None


def test_pdf_only_total_has_no_background_subtracted_factors(data_dir: Path) -> None:
    """6-1: PDF だけのプロジェクトの total に「背景差引」を出さない。"""
    r = np.arange(1.0, 10.0, 0.01)
    p = Project()
    p.add_phase(Structure.from_cif(str(data_dir / "pdf" / "Ni.cif")), name="Ni")
    p.add_pdf(PDFData(r, np.sin(r), np.full_like(r, 0.05)), "xray", qmax=25.0, r_max=9.0)
    total = p.rfactors()["total"]
    assert np.isnan(total.rp_bkg) and "背景差引" not in str(total)


def test_bank_count_of_a_directory_is_one(tmp_path: Path) -> None:
    """1-2: ディレクトリや読めないパスでも bank_count は落ちない。"""
    from kaisetsu.io.readers import bank_count

    assert bank_count(tmp_path) == 1


def test_final_lorentz_check_does_not_duplicate_results(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2 回目 5: 固定の項(Z < 0)で負が残って直せないとき、最後の保険で結果を二重に足さない。"""
    p = _ni(data_dir, CWInstrument(Radiation.xray(1.5406), w=0.01, z=-0.05))
    monkeypatch.setattr(Project, "refine", lambda self, *a, **k: "fit")
    r = Recipe("試験")
    r.add("背景", ["h0:bkg:*", "h0:inst:x"], 5)
    results = r.run(p)
    assert results == ["fit"]
