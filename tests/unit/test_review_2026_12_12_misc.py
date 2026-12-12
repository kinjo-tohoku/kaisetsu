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
