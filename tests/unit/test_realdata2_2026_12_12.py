"""新しい公開実データでの確認(2026-12-12、Zenodo のデータ)で足した点検の回帰テスト。

記録: docs/validation/realdata_2026-12-12.md の 7 節。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import CWInstrument, PowderData, Project, Radiation, SampleGeometry, Structure


def _ni_project(data_dir: Path) -> Project:
    p = Project()
    x = np.linspace(30.0, 100.0, 701)
    p.add_histogram(
        PowderData(x, np.full_like(x, 100.0), weight=np.ones_like(x)),
        CWInstrument(Radiation.xray(1.5406), w=0.01),
        SampleGeometry(),
        n_background=2,
    )
    p.add_phase(Structure.from_cif(str(data_dir / "pdf" / "Ni.cif")), name="Ni")
    return p


def test_width_guard_keeps_floors_across_retries(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """幅の番人のやり直しで、先に 0 で固定したローレンツ項を段階前の負の値に戻さない。

    X, Y とも負(段階前の値)のとき、1 回目で X を 0 に、2 回目で Y を 0 に固定する。以前は
    2 回目の「段階前の値に戻す」で X が負に戻り、違反が最後まで残った(Raney Ni の実データ)。
    """
    from kaisetsu.refine.recipe import Recipe, Step
    from kaisetsu.refine.width_check import width_violations

    p = _ni_project(data_dir)
    p.params["h0:inst:x"].value = -0.5
    p.params["h0:inst:y"].value = -0.2
    p.params.apply_all()
    p.vary("h0:inst:x", "h0:inst:y")
    snapshot = {q.name: q.value for q in p.params}
    monkeypatch.setattr(Project, "refine", lambda self, *a, **k: None)  # 値は動かさない
    r = Recipe("試験")
    r._guard_widths(p, Step("最終", ()), snapshot, None, None, final=True)  # type: ignore[arg-type]
    assert p.params["h0:inst:x"].value == 0.0 and p.params["h0:inst:y"].value == 0.0
    assert not [v for v in width_violations(p) if v.kind == "lorentz"]


def test_cell_scan_reuses_other_phases(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """格子定数の走査は、動かない相の寄与を使い回しても全相を計算したときと同じ結果になる。

    6 相の天然の砂で走査の 1 点が 0.8 秒かかり、相ごとに全相を計算し直していた。
    """
    from kaisetsu.refine import cell_scan

    p = _ni_project(data_dir)
    p.add_phase(Structure.from_cif(str(data_dir / "nac" / "CaF2.cif")), name="CaF2")
    h = p.histograms[0]
    h.data.y[:] = p.calculate().y_calc  # 2 相の計算パターンを観測に
    frozen = cell_scan._freeze_others(p, "CaF2")
    assert frozen is not None
    p.params["CaF2:cell:a"].value *= 1.003
    p.params.evaluate_ties()
    p.params.apply_all()
    assert cell_scan.analytic_rwp(p, frozen) == pytest.approx(cell_scan.analytic_rwp(p), rel=1e-10)
    p.params["CaF2:cell:a"].value /= 1.003
    p.params["CaF2:cell:a"].value *= 0.996  # 谷の外から走査で戻す
    p.params.evaluate_ties()
    p.params.apply_all()
    start = p.params["CaF2:cell:a"].value
    fast = cell_scan.scan_cell(p, "CaF2")
    p.params["CaF2:cell:a"].value = start
    p.params.evaluate_ties()
    p.params.apply_all()
    monkeypatch.setattr(cell_scan, "_freeze_others", lambda project, phase: None)
    slow = cell_scan.scan_cell(p, "CaF2")
    assert fast.factors == slow.factors and fast.rwp_after == pytest.approx(slow.rwp_after)


def test_large_cell_drift_is_reported(data_dir: Path) -> None:
    """格子定数が読み込み時の値から 5% 以上動いたら注意する(Fe3O4 ナノ複合体の Le Bail で
    3 相とも約 10% 縮んだのに、何も出なかった)。数 % の固溶体・熱膨張では出さない。"""
    p = _ni_project(data_dir)
    a0 = p.params["Ni:cell:a"].value

    def drift_notes() -> list[str]:
        return [n for n in p.diagnostics() if "格子定数が読み込み時の値から大きく動きました" in n]

    assert drift_notes() == []
    p.params["Ni:cell:a"].value = a0 * 1.03
    p.params.apply_all()
    assert drift_notes() == []
    p.params["Ni:cell:a"].value = a0 * 0.90
    p.params.apply_all()
    notes = drift_notes()
    assert len(notes) == 1 and "-10.0%" in notes[0] and "相 Ni" in notes[0]
