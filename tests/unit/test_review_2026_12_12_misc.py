"""コードレビュー(2026-12-12)の低優先度の指摘の回帰テスト。

記録: docs/validation/review_2026-12-12.md。
"""

from __future__ import annotations

import numpy as np

from kaisetsu.profile.background import InterpolatedBackground, estimate_chebyshev_background


def test_background_estimate_on_tof_axis() -> None:
    """PF-7: TOF [μs] の背景の初期推定は窓を μs の範囲に合わせる(以前は 3 点の窓)。"""
    x = np.linspace(3000.0, 18000.0, 6000)
    bkg = 100.0 + 50.0 * np.exp(-(x - 3000.0) / 4000.0)
    peaks = sum(2000.0 * np.exp(-0.5 * ((x - c) / 15.0) ** 2) for c in np.arange(4000, 17000, 700))
    y = bkg + peaks
    est = estimate_chebyshev_background(x, y)
    assert float(np.max(np.abs(est(x) - bkg))) < 0.01 * 2000.0
    interp = InterpolatedBackground.from_pattern(x, y, n_points=12)
    assert float(np.max(np.abs(interp(x) - bkg))) < 0.05 * 2000.0


def test_fcj_panel_sizes_follow_large_s_over_gamma() -> None:
    """PF-3: FCJ の求積の節点数は S/Γ ≈ 30 まで 8 + 4·S/Γ を追う(以前は 48 で頭打ち)。"""
    from kaisetsu.profile.fcj_batch import _SUBST_SIZES, substitution_table_index

    pos = np.array([3.0])
    for ratio in (12.0, 20.0, 29.0):
        fwhm = np.array([0.01])
        tpm = pos - ratio * fwhm
        k = int(substitution_table_index(pos, tpm, fwhm)[0])
        assert _SUBST_SIZES[k] >= 8 + 4 * ratio


def test_average_scattering_uses_high_q_table() -> None:
    """CR-9: I(Q) 変換の平均散乱因子は Q > 25 Å⁻¹ でも有効な Waasmaier-Kirfel の表。"""
    import math

    from kaisetsu.pdf.transform import average_scattering
    from kaisetsu.scattering.xray import XrayScatteringFactors

    q = np.array([5.0, 35.0])
    mean_f_sq, _mean_f2 = average_scattering(q, {"C": 1.0}, "xray")
    wk = XrayScatteringFactors("wk1995").f0("C", q / (4 * math.pi))
    assert np.allclose(np.sqrt(mean_f_sq), wk)


def test_bruker_ranges_xrdml_scans_and_brml(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """IO-13: Bruker の複数レンジを BANK と同じく選べる。XRDML のスキャン数。.brml の説明。"""
    import zipfile

    import pytest

    from kaisetsu.io.readers import bank_count, read_powder_data
    from tests.unit.test_bruker_reader import build_raw101
    from tests.unit.test_vendor_readers import XRDML

    raw = tmp_path / "two.raw"
    raw.write_bytes(
        build_raw101([(10.0, 0.02, [100.0, 120.0, 90.0], 40), (50.0, 0.05, [5.0, 6.0, 7.0], 40)])
    )
    assert bank_count(raw) == 2
    second = read_powder_data(raw, bank=2)
    assert second.x[0] == pytest.approx(50.0) and second.y.tolist() == [5.0, 6.0, 7.0]
    two_scans = XRDML.replace("</scan>", '</scan>\n    <scan appendNumber="1"></scan>', 1)
    x = tmp_path / "a.xrdml"
    x.write_text(two_scans, encoding="utf-8")
    assert read_powder_data(x).metadata["n_scans"] == 2
    brml = tmp_path / "a.brml"
    with zipfile.ZipFile(brml, "w") as zf:
        zf.writestr("Experiment0/RawData0.xml", "<x/>")
    with pytest.raises(ValueError, match="brml"):
        read_powder_data(brml)
