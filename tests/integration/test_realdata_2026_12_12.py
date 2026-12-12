"""実データでの確認(2026-12-12)で見つけた精密化の手順の問題の回帰テスト。

記録: docs/validation/realdata_2026-12-12.md。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    CWInstrument,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    Structure,
    read_powder_data,
)
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.pattern.presets import instrument_from_preset
from kaisetsu.refine import recipe as recipe_mod
from kaisetsu.refine.lattice import refine_lattice
from kaisetsu.refine.recipe import Recipe, standard_recipe
from kaisetsu.refine.width_check import width_violations


def test_kalpha2_trial_stops_after_w_when_clearly_worse(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kα2 のあるデータでは、W だけ動かした時点で大きく悪ければ残りの幅の精密化をしない。"""
    p = Project()
    p.add_phase(Structure.from_cif(str(data_dir / "pdf" / "Ni.cif")), name="Ni")
    x = np.linspace(40.0, 100.0, 3001)
    inst = CWInstrument(Radiation.xray(1.5405929, 1.5444274, 0.5), w=0.002, s_l=0.01, h_l=0.01)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        inst,
        SampleGeometry(),
        n_background=2,
    )
    h.data.y[:] = p.calculate().y_calc + 10.0
    h.data.weight[:] = 1.0 / h.data.y
    p.vary("h0:bkg:*", "h0:Ni:scale", "h0:inst:w", "h0:inst:u", "h0:inst:x")
    r = Recipe("試行")
    r.add("Kα2 なしを試す", [], 10, kind="kalpha2_trial")
    calls: list[int] = []
    real = Project.refine

    def counting(self: Project, *a: object, **k: object):  # type: ignore[no-untyped-def]
        calls.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(Project, "refine", counting)
    r.run(p, reset=False)
    assert len(calls) == 1  # W の段だけ
    assert p.histograms[0].instrument.radiation.ratio2 == 0.5
    assert any("Kα2 なしでは良くなりません" in m for m in p.log)
    assert recipe_mod.KALPHA2_EARLY_STOP > 1.0


@pytest.mark.slow
def test_lorentz_guard_waits_for_the_last_step_pbso4_neutron(data_dir: Path) -> None:
    """途中の段階で一時的に負になったローレンツ幅で Y を固定しない(D1A の PbSO4)。

    以前は幅の段階の終わりの X > 0、Y < 0 で Y を 0 に固定し、最終 Rwp 3.88%。待てば
    構造パラメータを動かした後に負にならない形(X < 0、Y > 0)に落ち着き 3.5% 前後になる。
    """
    p = Project()
    p.add_histogram(
        read_powder_data(data_dir / "pbso4" / "PBSO4.CWN"),
        CWInstrument.from_instrument_file(data_dir / "pbso4" / "inst_d1a.prm"),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=12,
    )
    p.add_phase(Structure.from_cif(str(data_dir / "pbso4" / "PbSO4-Wyckoff.cif")), name="PbSO4")
    standard_recipe("*", "h*").run(p)
    assert p.rfactors()["total"].rwp < 0.0375
    assert not [v for v in width_violations(p) if v.kind == "lorentz"]
    assert not any("h0:inst:y = 0 を固定" in m for m in p.log)


@pytest.mark.slow
def test_le_bail_batch_drops_kalpha2_for_kalpha1_data(data_dir: Path) -> None:
    """Le Bail 一括でも Kα2 なしを試す(Kα1 だけの pdCIF を Kα1 + Kα2 のプリセットで読む)。"""
    cif = data_dir / "baclo4" / "BaClO4_COD2240592.cif"
    inst, smp = instrument_from_preset("cu-mono")
    res = refine_lattice(cif, [cif], inst, smp)
    # 以前は 29.7%。残りは背景 6 項(既定)で吸い切れない非晶質のこぶ(Rietveld の標準手順はハンプ)
    assert res.ok and res.rwp < 0.25
    assert res.project is not None
    assert res.project.histograms[0].instrument.radiation.ratio2 == 0.0
    a, b, c = (res.cells[0].values[k] for k in ("a", "b", "c"))
    # Rietveld(標準手順、Kα2 なしに切り替わったもの)の 14.3059, 11.6893, 7.2865 Å に近い
    assert a == pytest.approx(14.3059, abs=2e-3) and b == pytest.approx(11.6893, abs=2e-3)
    assert c == pytest.approx(7.2865, abs=1e-3)
