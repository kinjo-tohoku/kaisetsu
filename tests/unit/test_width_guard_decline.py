"""幅の番人は、固定すると合い方が大きく悪くなるときは固定をやめる。

X と Y が逆符号で釣り合っているプロファイル(低角ではローレンツ幅の式が負で 0 に切られ、高角で
広がる)に対して、以前は Y を 0 に固定してやり直し、Rwp が上がったまま標準の手順が終わっていた
(COD 2242861: 最後の段階で Rwp 4.80 → 9.35%。記録: docs/validation/auto_vs_manual.md)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kaisetsu.api import CWInstrument, PowderData, Project, Radiation, SampleGeometry, Structure
from kaisetsu.refine.recipe import Recipe
from kaisetsu.refine.width_check import width_violations

X_TRUE, Y_TRUE = 0.8, -0.35


def _project(data_dir: Path, y: np.ndarray | None = None) -> Project:
    x = np.linspace(40.0, 140.0, 5001)
    inst = CWInstrument(Radiation.xray(1.5405929), u=0.0, v=0.0, w=0.002, x=X_TRUE, y=Y_TRUE)
    p = Project()
    data = PowderData(x, np.ones_like(x) if y is None else y)
    p.add_histogram(data, inst, SampleGeometry(), n_background=2)
    p.add_phase(Structure.from_cif(str(data_dir / "pdf" / "Ni.cif")), name="Ni")
    p.build_parameters()
    return p


def _noisy(data_dir: Path) -> np.ndarray:
    peaks = _project(data_dir).calculate(0).y_calc
    y_true = 5000.0 * peaks / peaks.max() + 20.0
    return np.random.default_rng(3).poisson(y_true).astype(np.float64)


def test_guard_leaves_the_widths_free_when_fixing_spoils_the_fit(data_dir: Path) -> None:
    p = _project(data_dir, _noisy(data_dir))
    r = Recipe("試験")
    r.add("スケール", ["h0:Ni:scale", "h0:bkg:*"], 10)
    r.add("最終", ["h0:Ni:scale", "h0:bkg:*", "h0:inst:x", "h0:inst:y"], 20)
    r.run(p)
    declined = [m for m in p.log if "固定せずに進めます" in m]
    assert declined, p.log
    assert "合い方が悪くなる" in declined[-1]
    # 固定する前の解に戻っている(X, Y は動かしたまま、真の値の近く)
    px, py = p.params["h0:inst:x"], p.params["h0:inst:y"]
    assert px.is_free and py.is_free
    # 標準不確かさと直近の精密化の記録も、固定する前の解のもの
    assert px.esd is not None and py.esd is not None
    assert abs(px.value - X_TRUE) < 3 * px.esd and abs(py.value - Y_TRUE) < 3 * py.esd
    assert py.value < 0.0
    assert p.rfactors()["total"].chi2 < 1.5
    assert p.last_fit is not None and "h0:inst:y" in p.last_fit.names
    # 幅の式が一部で負であることは、点検と注意に残る
    assert any(v.kind == "lorentz" for v in width_violations(p))


def test_guard_still_fixes_when_it_costs_nothing(data_dir: Path) -> None:
    """X が負のまま(全範囲でローレンツ幅が 0 に切られる)なら、0 に固定しても合い方は同じ。"""
    p = _project(data_dir, _noisy(data_dir))
    p.params["h0:inst:y"].value = 0.0
    p.params["h0:inst:x"].value = -0.5
    p.params.apply_all()
    y = p.calculate(0).y_calc
    scale = 5000.0 / y.max()
    q = _project(data_dir, np.random.default_rng(4).poisson(scale * y + 20.0).astype(np.float64))
    q.params["h0:inst:y"].value = 0.0
    q.params["h0:inst:x"].value = -0.5
    q.params.apply_all()
    r = Recipe("試験")
    r.add("スケール", ["h0:Ni:scale", "h0:bkg:*"], 10)
    r.add("最終", ["h0:Ni:scale", "h0:bkg:*", "h0:inst:x"], 20)
    r.run(q)
    assert not any("固定せずに進めます" in m for m in q.log), q.log
    assert not [v for v in width_violations(q) if v.kind == "lorentz"]
    assert q.params["h0:inst:x"].value == 0.0 and not q.params["h0:inst:x"].is_free


def _lorentzian_project(data_dir: Path, y: np.ndarray | None, *, gaussian: bool) -> Project:
    x = np.linspace(40.0, 140.0, 5001)
    u, v, w = (0.004, -0.003, 0.002) if gaussian else (0.0, 0.0, 1.0e-6)
    inst = CWInstrument(Radiation.xray(1.5405929), u=u, v=v, w=w, x=0.05, y=0.05)
    p = Project()
    p.add_histogram(
        PowderData(x, np.ones_like(x) if y is None else y), inst, SampleGeometry(), n_background=2
    )
    p.add_phase(Structure.from_cif(str(data_dir / "pdf" / "Ni.cif")), name="Ni")
    p.build_parameters()
    return p


def test_guard_drops_the_gaussian_component_together_with_fixed_u_and_v(data_dir: Path) -> None:
    """ガウス成分の要らないデータで W を最小値に固定するときは、固定してある U, V も 0 にする。

    U, V が装置の設定の値(U = 0.004、V = −0.003)のままだと、W を最小値にしても
    U tan²θ + V tanθ + W が 2θ 41° のあたりで負のままになる。以前はそこで固定を諦め、W が負の
    まま(全域で 0 に切られる)手順が進んでいた(Rowles の定量データの 208 本のうち 123 本)。
    """
    peaks = _lorentzian_project(data_dir, None, gaussian=False).calculate(0).y_calc
    y = np.random.default_rng(8).poisson(5000.0 * peaks / peaks.max() + 20.0).astype(np.float64)
    p = _lorentzian_project(data_dir, y, gaussian=True)
    r = Recipe("試験")
    r.add("スケール", ["h0:Ni:scale", "h0:bkg:*"], 10)
    r.add("幅 W", ["h0:inst:w"], 15)
    r.run(p)
    assert not any("固定せずに進めます" in m for m in p.log), p.log
    assert any("も 0 にします" in m for m in p.log), p.log
    assert p.params["h0:inst:u"].value == 0.0 and p.params["h0:inst:v"].value == 0.0
    assert not p.params["h0:inst:w"].is_free and p.params["h0:inst:w"].value > 0.0
    assert not [v for v in width_violations(p) if v.kind == "gauss"]
    assert p.rfactors()["total"].chi2 < 1.5
