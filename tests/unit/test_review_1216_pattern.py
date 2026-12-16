"""レビュー 2026-12-16(パターンとプロファイル)で直した点。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    CWInstrument,
    Lattice,
    PhaseContribution,
    PowderData,
    Project,
    Radiation,
    SpaceGroup,
    Structure,
    calculate_pattern,
)


def _si() -> Structure:
    return Structure(
        Lattice.cubic(5.431),
        SpaceGroup.from_symbol("F d -3 m"),
        [AtomSite("Si", "Si", [0, 0, 0], u_iso=0.005)],
    )


def _hex() -> Structure:
    return Structure(
        Lattice.hexagonal(2.51, 4.07),
        SpaceGroup.from_symbol("P 63/m m c"),
        [AtomSite("Co", "Co", [1 / 3, 2 / 3, 1 / 4], u_iso=0.006)],
    )


def test_gsas_mode_places_kbeta_by_its_own_wavelength() -> None:
    """PT-7: 'gsas' の使い回しは Kα2 だけ。Kβ は自分の波長の Bragg 角に出る。"""
    inst = CWInstrument(
        Radiation.characteristic("Cu", kalpha2=False, kbeta=True, ratio3=0.05), w=0.004
    )
    # Si 333/511 の Kβ は 83.6°、440 の Kβ は 93.2°(tanθ の 1 次の近似だと 0.5° ほどずれる)
    x = np.arange(80.0, 100.0, 0.01)
    exact = calculate_pattern(x, [PhaseContribution(_si(), scale=100.0)], inst).y_calc
    gsas = calculate_pattern(
        x, [PhaseContribution(_si(), scale=100.0)], inst, kalpha2_mode="gsas"
    ).y_calc
    k_beta = (x > 83.0) & (x < 84.2)
    assert exact[k_beta].max() > 20.0 * np.median(exact)
    assert x[k_beta][np.argmax(gsas[k_beta])] == pytest.approx(
        x[k_beta][np.argmax(exact[k_beta])], abs=0.011
    )
    assert np.allclose(gsas, exact, rtol=1e-9, atol=1e-9 * exact.max())


def test_uniaxial_size_keeps_axial_broadening_without_perpendicular_size() -> None:
    """PT-4: 軸に垂直な方向のサイズが 0(広がりなし)でも、軸方向の広がりは残る。"""
    st = _hex()
    hkl = np.array([[0, 0, 2], [1, 0, 0], [1, 0, 1]])
    pc = PhaseContribution(st, size_um=None, size_axis=(0, 0, 1), size_axial_um=0.05)
    inv = pc.inverse_size(hkl, len(hkl))
    assert inv[0] == pytest.approx(1.0 / 0.05)
    assert inv[1] == pytest.approx(0.0, abs=1e-9)
    assert 0.0 < inv[2] < 1.0 / 0.05
    # 等方(一軸でない)のサイズ 0 は、これまでどおり広がりなし
    assert np.all(PhaseContribution(st, size_um=None).inverse_size(hkl, len(hkl)) == 0.0)
    assert np.all(PhaseContribution(st, size_um=0.2).inverse_size(None, 3) == pytest.approx(5.0))


_PRM_UNEQUAL = """INS   HTYPE   PXCR
INS  1 ICONS  1.540500  1.544300    0.0000               0.780    0     0.500
INS  1PRCF1     3   19   0.00100
INS  1PRCF11       2.000000      -2.000000       5.000000   0.000000E+00
INS  1PRCF12       1.000000       2.000000       0.010000       0.020000
"""


def test_gsas_prm_keeps_s_l_and_h_l_separately(tmp_path: Path) -> None:
    """PT-2: 旧 GSAS の装置ファイルの S/L と H/L は別々のまま取り込む(和は SH/L)。"""
    path = tmp_path / "lab.prm"
    path.write_text(_PRM_UNEQUAL, encoding="utf-8")
    inst = CWInstrument.from_instrument_file(path)
    assert inst.s_l == pytest.approx(0.01) and inst.h_l == pytest.approx(0.02)
    assert inst.sh_l == pytest.approx(0.03)
    # 和を動かしても比は保つ
    inst.sh_l = 0.06
    assert inst.s_l == pytest.approx(0.02) and inst.h_l == pytest.approx(0.04)


def test_points_background_is_estimated_inside_the_fit_range() -> None:
    """PT-8: 固定点の背景を推定し直すと、固定点はフィット範囲の中に置かれる。"""
    x = np.arange(5.0, 100.0, 0.05)
    rng = np.random.default_rng(0)
    y = 200.0 * np.exp(-(x - 5.0) / 20.0) + 30.0 + rng.normal(0, 1.0, len(x))
    proj = Project()
    proj.add_phase(_si(), name="Si")
    proj.add_histogram(
        PowderData(x, np.maximum(y, 1.0)), CWInstrument(Radiation.xray(1.5406)), n_background=4
    )
    proj.phase_contribution(0, "Si").scale = 0.0
    proj.set_range(0, 20.0, 60.0)
    proj.reset_background(0, 12, True, kind="points")
    bk = proj.histograms[0].background
    assert bk.order == 12
    assert bk.points_x[0] == pytest.approx(20.0, abs=0.05)
    assert bk.points_x[-1] == pytest.approx(60.0, abs=0.05)
    # 範囲の中の背景に沿っている
    inside = (x >= 20.0) & (x <= 60.0)
    truth = 200.0 * np.exp(-(x[inside] - 5.0) / 20.0) + 30.0
    assert np.all(np.abs(bk(x[inside]) - truth) < 0.1 * truth + 3.0)
