"""多相の重量分率の標準不確かさ: スケール因子どうしの相関・拘束・占有率を含めた伝播。

ピークが重なる 2 相では、片方の強度を増やした分をもう片方を減らして補えるので、スケール因子
どうしに負の相関が出る。相関を無視して esd だけを伝播すると、重量分率の不確かさを小さく
見積もる(格子定数の差 0.01 % の合成データで 1.77 wt%。反復試行のばらつきは 2.49 wt%)。
記録は docs/validation/phase_fraction_esd.md。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
)
from kaisetsu.io.project import load_project, save_project

FloatArray = npt.NDArray[np.float64]

A0 = 5.464617  # CaF2 の格子定数 [Å]
SCALE_A = "h0:A:scale"
SCALE_B = "h0:B:scale"


def _fluorite(a: float, cation: str = "Ca") -> Structure:
    return Structure(
        Lattice.cubic(a),
        SpaceGroup.from_symbol("F m -3 m"),
        [
            AtomSite("M1", cation, [0.0, 0.0, 0.0], u_iso=0.0036),
            AtomSite("F1", "F", [0.25, 0.25, 0.25], u_iso=0.0085),
        ],
    )


def _project(structures: dict[str, Structure], x: FloatArray) -> Project:
    """相を並べ、平らな仮のデータを入れたプロジェクト(装置関数は固定)。"""
    proj = Project()
    for name, st in structures.items():
        proj.add_phase(st, name=name)
    inst = CWInstrument(Radiation.xray(1.5406), u=0.004, v=-0.003, w=0.004, x=0.02, y=0.02)
    proj.add_histogram(
        PowderData(x, np.full_like(x, 100.0), np.full_like(x, 0.01)),
        inst,
        SampleGeometry(),
        ChebyshevBackground([0.0, 0.0], float(x[0]), float(x[-1])),
    )
    return proj


def _pattern(proj: Project, scales: dict[str, float]) -> FloatArray:
    """スケール因子を scales(相 → 値。無い相は 0)にしたときの計算パターン。"""
    for name in proj.phases:
        proj.params[f"h0:{name}:scale"].value = scales.get(name, 0.0)
    proj.params.apply_all()
    return np.array(proj.calculate(0).y_calc, dtype=np.float64)


def _set_data(proj: Project, x: FloatArray, y: FloatArray, weight: FloatArray) -> None:
    proj.histograms[0].data = PowderData(x, y, weight)
    proj.invalidate_results()


def _fractions(proj: Project) -> FloatArray:
    return np.array([w for w, _ in proj.phase_fractions(0).values()])


def _esds(proj: Project) -> FloatArray:
    out = [e for _, e in proj.phase_fractions(0).values()]
    assert all(e is not None for e in out)
    return np.array(out, dtype=np.float64)


def _reference_esd(proj: Project) -> FloatArray:
    """精密化変数を 1 つずつ動かして重量分率の微分を取り、直近の精密化の共分散で伝播した値。

    プログラムが実際に出す重量分率そのものを数値微分するので、拘束・占有率・微小吸収の補正を
    通した依存がすべて入る。
    """
    fit = proj.last_fit
    assert fit is not None
    assert proj.params.free_names() == fit.names
    x0 = proj.params.vector()
    jac = np.zeros((len(_fractions(proj)), len(x0)))
    for k in range(len(x0)):
        h = 1e-6 * max(abs(float(x0[k])), 1e-3)
        plus, minus = x0.copy(), x0.copy()
        plus[k] += h
        minus[k] -= h
        proj.params.set_vector(plus)
        w_plus = _fractions(proj)
        proj.params.set_vector(minus)
        w_minus = _fractions(proj)
        jac[:, k] = (w_plus - w_minus) / (2.0 * h)
    proj.params.set_vector(x0)
    cov = np.asarray(fit.covariance, dtype=np.float64)
    return np.asarray(np.sqrt(np.einsum("ij,jk,ik->i", jac, cov, jac)), dtype=np.float64)


def _two_phase_fit(shift: float) -> tuple[Project, float, float]:
    """格子定数が相対値 shift だけ違う 2 相 A, B(50 wt% ずつ)の合成データを精密化する。

    Returns:
        (精密化したプロジェクト, 2 相のスケール因子の相関係数,
         Poisson ノイズを 1000 回振ったときの A の重量分率の標準偏差)

    装置関数・構造・格子定数は固定し、2 相のスケール因子と背景の 2 項だけを動かす。重みは合成に
    使った期待強度の逆数。反復試行は同じ線形最小二乗を NumPy で解き、最後の 1 組を kaisetsu で
    精密化して、スケール因子が一致することを確かめる。
    """
    x = np.arange(20.0, 110.0, 0.025)
    proj = _project({"A": _fluorite(A0), "B": _fluorite(A0 * (1.0 + shift))}, x)
    ya = _pattern(proj, {"A": 1.0})
    yb = _pattern(proj, {"B": 1.0})
    scale = 1.0e4 / float(np.max(ya + yb))
    mean = (ya + yb) * scale + 150.0
    weight = 1.0 / mean
    design = np.column_stack([ya, yb, np.ones_like(x), np.linspace(-1.0, 1.0, x.size)])
    root = np.sqrt(weight)
    q, r = np.linalg.qr(design * root[:, None], mode="reduced")
    estimator = np.linalg.solve(r, q.T * root)
    rng = np.random.default_rng(20261216)
    replicates: list[float] = []
    y = np.empty((0, x.size))
    coeff = np.empty((4, 0))
    for _ in range(10):
        y = rng.poisson(mean, size=(100, x.size)).astype(np.float64)
        coeff = estimator @ y.T
        replicates.extend(coeff[0] / (coeff[0] + coeff[1]))

    _set_data(proj, x, y[-1], weight)
    proj.params[SCALE_A].value = 0.95 * scale
    proj.params[SCALE_B].value = 1.05 * scale
    proj.vary("h0:bkg:*", SCALE_A, SCALE_B)
    fit = proj.refine(max_cycles=40, ftol=1e-11)
    assert fit.success
    assert len(fit.names) == 4
    fitted = [proj.params[SCALE_A].value, proj.params[SCALE_B].value]
    np.testing.assert_allclose(fitted, coeff[:2, -1], rtol=1e-4)
    rho = float(fit.correlation[fit.names.index(SCALE_A), fit.names.index(SCALE_B)])
    return proj, rho, float(np.std(replicates, ddof=1))


def _diagonal_esd(proj: Project) -> float:
    """スケール因子の esd だけを伝播した値(相関を無視。2 相で単位胞の質量が同じ場合)。"""
    pa, pb = proj.params[SCALE_A], proj.params[SCALE_B]
    assert pa.esd is not None
    assert pb.esd is not None
    s, t = pa.value, pb.value
    return float(np.hypot(t * pa.esd, s * pb.esd) / (s + t) ** 2)


def test_esd_of_overlapping_phases_matches_replicates() -> None:
    """ピークが重なる 2 相: 相関(−0.97)を含めた σ_W が、反復試行のばらつきに合う。"""
    proj, rho, spread = _two_phase_fit(0.0002)
    assert rho < -0.95
    sigma = _esds(proj)
    # 2 相なら W_A + W_B = 1 なので σ は等しい
    assert sigma[0] == pytest.approx(sigma[1], rel=1e-6)
    assert sigma[0] == pytest.approx(spread, rel=0.10)
    # 相関を無視した伝播は 3 割ほど小さい
    assert _diagonal_esd(proj) < 0.8 * sigma[0]
    assert sigma == pytest.approx(_reference_esd(proj), rel=1e-5)


def test_esd_of_separated_phases_is_unchanged() -> None:
    """ピークが離れた 2 相(相関 −0.02)では、相関を無視した伝播とほぼ同じ値のまま。"""
    proj, rho, spread = _two_phase_fit(0.01)
    assert abs(rho) < 0.05
    sigma = _esds(proj)
    assert sigma[0] == pytest.approx(_diagonal_esd(proj), rel=0.02)
    assert sigma[0] == pytest.approx(spread, rel=0.10)


def test_esd_is_kept_after_save_and_reload(tmp_path: Path) -> None:
    """保存して開き直しても同じ σ_W が出る(直近の精密化の相関行列から共分散を戻す)。"""
    proj, _, _ = _two_phase_fit(0.0002)
    sigma = _esds(proj)
    again = load_project(save_project(proj, tmp_path / "mixture.json"))
    assert _esds(again) == pytest.approx(sigma, rel=1e-9)


def _noisy_fit(proj: Project, x: FloatArray, truth: dict[str, float], *vary: str) -> None:
    """truth のスケール因子で作ったパターンに Poisson ノイズを載せ、vary を動かして精密化する。"""
    raw = _pattern(proj, truth)
    mean = raw * (2.0e4 / float(raw.max())) + 150.0
    rng = np.random.default_rng(1987)
    _set_data(proj, x, rng.poisson(mean).astype(np.float64), 1.0 / mean)
    for name, value in truth.items():
        proj.params[f"h0:{name}:scale"].value = value * (2.0e4 / float(raw.max()))
    proj.params.evaluate_ties()
    proj.params.apply_all()
    proj.vary("h0:bkg:*", *vary)
    fit = proj.refine(max_cycles=40, ftol=1e-11)
    assert fit.success


def test_esd_with_tied_scales() -> None:
    """スケール因子を別の相に拘束した相の分も、主のスケール因子と一緒に動くものとして伝播する。"""
    x = np.arange(20.0, 90.0, 0.03)
    proj = _project(
        {"A": _fluorite(A0), "B": _fluorite(A0 * 1.02, "Sr"), "C": _fluorite(A0 * 1.05, "Ba")}, x
    )
    proj.tie("h0:C:scale", SCALE_B, 0.5)
    _noisy_fit(proj, x, {"A": 1.0, "B": 0.6, "C": 0.3}, SCALE_A, SCALE_B)
    assert proj.params["h0:C:scale"].value == pytest.approx(0.5 * proj.params[SCALE_B].value)
    sigma = _esds(proj)
    assert np.all(sigma > 0)
    assert sigma == pytest.approx(_reference_esd(proj), rel=1e-5)
    # B と C の比は拘束で決まっているので、相対の不確かさは同じ
    w = _fractions(proj)
    assert sigma[1] / w[1] == pytest.approx(sigma[2] / w[2], rel=1e-6)


def test_esd_with_refined_occupancy() -> None:
    """占有率を動かした相は、単位胞の質量も一緒に動くものとして伝播する。"""
    x = np.arange(20.0, 110.0, 0.03)
    proj = _project({"A": _fluorite(A0), "B": _fluorite(A0 * 1.03, "Sr")}, x)
    _noisy_fit(proj, x, {"A": 1.0, "B": 0.7}, SCALE_A, SCALE_B, "A:F1:occ")
    fit = proj.last_fit
    assert fit is not None
    assert "A:F1:occ" in fit.names
    sigma = _esds(proj)
    assert sigma == pytest.approx(_reference_esd(proj), rel=1e-5)
    # 占有率を定数として扱った値(スケール因子の共分散だけ)とは違う
    proj.params["A:F1:occ"].vary = False
    scales_only = _reference_esd_of_scales(proj)
    assert abs(sigma[0] / scales_only[0] - 1.0) > 0.05


def _reference_esd_of_scales(proj: Project) -> FloatArray:
    """スケール因子だけを変数とみなして伝播した値(単位胞の質量は定数)。"""
    fit = proj.last_fit
    assert fit is not None
    names = list(proj.phases)
    idx = [fit.names.index(f"h0:{n}:scale") for n in names]
    s = np.array([proj.params[f"h0:{n}:scale"].value for n in names])
    m = np.array([proj.phases[n].structure.cell_mass() for n in names])
    total = float(np.sum(s * m))
    w = s * m / total
    jac = (np.eye(len(names)) - w[:, None]) * m[None, :] / total
    cov = np.asarray(fit.covariance, dtype=np.float64)[np.ix_(idx, idx)]
    return np.asarray(np.sqrt(np.einsum("ij,jk,ik->i", jac, cov, jac)), dtype=np.float64)


def test_esd_with_brindley_correction() -> None:
    """微小吸収の補正を入れたときは、補正が重量分率に依存する分も含めて伝播する。"""
    x = np.arange(20.0, 100.0, 0.03)
    si = Structure(
        Lattice.cubic(5.431),
        SpaceGroup.from_symbol("F d -3 m"),
        [AtomSite("Si", "Si", [0.0, 0.0, 0.0], u_iso=0.005)],
    )
    pb = Structure(
        Lattice.cubic(4.95),
        SpaceGroup.from_symbol("F m -3 m"),
        [AtomSite("Pb", "Pb", [0.0, 0.0, 0.0], u_iso=0.02)],
    )
    proj = _project({"A": si, "B": pb}, x)
    _noisy_fit(proj, x, {"A": 1.0, "B": 0.05}, SCALE_A, SCALE_B)
    plain = _esds(proj)
    assert plain == pytest.approx(_reference_esd_of_scales(proj), rel=1e-6)
    proj.phases["A"].brindley_radius_um = 5.0
    proj.phases["B"].brindley_radius_um = 5.0
    corrected = _esds(proj)
    assert corrected == pytest.approx(_reference_esd(proj), rel=1e-5)
    assert abs(corrected[0] / plain[0] - 1.0) > 0.02


def test_esd_is_not_given_without_fit() -> None:
    """精密化の前、スケール因子を動かさなかった精密化のあとは、σ_W を 0 ではなく「なし」にする。"""
    x = np.arange(20.0, 90.0, 0.05)
    proj = _project({"A": _fluorite(A0), "B": _fluorite(A0 * 1.03, "Sr")}, x)
    proj.params[SCALE_A].value = 1.0
    proj.params[SCALE_B].value = 1.0
    assert [e for _, e in proj.phase_fractions(0).values()] == [None, None]
    line = next(ln for ln in proj.summary().splitlines() if "重量分率" in ln)
    assert " ± " not in line
    assert line.count("wt%") == 2
    assert "精密化すると出ます" in line

    proj.vary("h0:bkg:*")
    proj.refine(max_cycles=5)
    assert [e for _, e in proj.phase_fractions(0).values()] == [None, None]

    proj.vary(SCALE_A, SCALE_B)
    proj.refine(max_cycles=5)
    line = next(ln for ln in proj.summary().splitlines() if "重量分率" in ln)
    assert line.count(" ± ") == 2
    assert "精密化すると出ます" not in line

    # 精密化の記録が無い(この記録を保存しない版で保存したファイルを開いた)ときは、スケール因子に
    # esd が残っていても出さない(esd だけでは相関が分からない)
    assert proj.params[SCALE_A].esd is not None
    proj.last_fit = None
    assert [e for _, e in proj.phase_fractions(0).values()] == [None, None]
