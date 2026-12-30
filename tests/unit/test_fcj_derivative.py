"""ピークの形の微分(`profile.fcj_derivative`)が、パターンの計算に使う核の差分と合うこと。"""

from __future__ import annotations

import numba
import numpy as np
import numpy.typing as npt
import pytest

from kaisetsu.profile import fcj_derivative
from kaisetsu.profile.fcj_batch import fcj_profile_batch
from kaisetsu.profile.fcj_derivative import (
    ASYMMETRY,
    ETA,
    FWHM,
    INTENSITY,
    POSITION,
    add_peak_derivatives,
)
from kaisetsu.profile.pseudo_voigt import tch_fwhm_eta, tch_fwhm_eta_each

FloatArray = npt.NDArray[np.float64]


class _Peaks:
    """窓を固定した何本かのピーク。"""

    def __init__(self, fwhm_g: float, fwhm_l: float, s_l: float, h_l: float) -> None:
        self.x = np.arange(4.0, 160.0, 0.013)
        # 低角(非対称が大きい)、90° の前後、高角(非対称が反対向き)
        self.position = np.array([7.3, 12.1, 25.04, 25.31, 61.7, 89.2, 91.4, 120.6, 149.9])
        n = len(self.position)
        self.fwhm_g = fwhm_g * (1.0 + 0.1 * np.arange(n))
        self.fwhm_l = fwhm_l * (1.0 + 0.2 * np.arange(n))
        self.intensity = 100.0 * (1.0 + np.arange(n) % 4)
        width = self.fwhm_g + self.fwhm_l
        reach = 30.0 * width + 40.0 * (s_l + h_l)
        self.start = np.searchsorted(self.x, self.position - reach).astype(np.int64)
        self.stop = np.searchsorted(self.x, self.position + reach).astype(np.int64)
        self.stop[2] = self.start[2]  # 計算しない反射
        self.s_l, self.h_l = s_l, h_l
        # 軸発散は、精密化と同じく S/L と H/L の比を保って動かす
        total = s_l + h_l
        self.direction = (s_l / total, h_l / total) if total > 0.0 else None

    def pattern(
        self, d_pos: float = 0.0, d_g: float = 0.0, d_l: float = 0.0, d_s: float = 0.0
    ) -> FloatArray:
        ds, dh = self.direction or (0.0, 0.0)
        out, offsets, lengths = fcj_profile_batch(
            self.x, self.position + d_pos, self.fwhm_g + d_g, self.fwhm_l + d_l, self.intensity,
            self.start, self.stop, self.s_l + ds * d_s, self.h_l + dh * d_s,
        )  # fmt: skip
        y = np.zeros(len(self.x))
        for a, o, m in zip(self.start, offsets, lengths, strict=True):
            y[a : a + m] += out[o : o + m]
        return y

    def difference(self, name: str, h: float) -> FloatArray:
        """5 点の中心差分。"""
        y = {k: self.pattern(**{name: k * h}) for k in (-2, -1, 1, 2)}
        return np.asarray((8.0 * (y[1] - y[-1]) - (y[2] - y[-2])) / (12.0 * h))

    def coefficients(self) -> FloatArray:
        """列: 強度、位置、Γ_G、Γ_L、軸発散 SH/L。"""
        fwhm, _eta = tch_fwhm_eta_each(self.fwhm_g, self.fwhm_l)
        coef = np.zeros((len(fwhm), 5, 5))
        amp = self.intensity
        coef[:, 0, INTENSITY] = amp
        coef[:, 1, POSITION] = amp
        e = 1e-7
        for col, (dg, dl) in ((2, (e, 0.0)), (3, (0.0, e))):
            f1, e1 = tch_fwhm_eta_each(self.fwhm_g + dg, self.fwhm_l + dl)
            f0, e0 = tch_fwhm_eta_each(self.fwhm_g - dg, self.fwhm_l - dl)
            coef[:, col, FWHM] = amp * (f1 - f0) / (2.0 * e)
            coef[:, col, ETA] = amp * (e1 - e0) / (2.0 * e)
        coef[:, 4, ASYMMETRY] = amp
        return coef

    def derivatives(self) -> FloatArray:
        fwhm, eta = tch_fwhm_eta_each(self.fwhm_g, self.fwhm_l)
        rows = np.zeros((5, len(self.x)))
        add_peak_derivatives(
            rows, self.x, self.position, fwhm, eta, self.start, self.stop, self.s_l, self.h_l,
            self.coefficients(), self.direction,
        )  # fmt: skip
        return rows


CASES = {
    "対称": (0.05, 0.03, 0.0, 0.0),
    "S/L = H/L": (0.05, 0.03, 0.02, 0.02),
    "S/L ≠ H/L": (0.05, 0.03, 0.03, 0.008),
    "鋭いピーク": (0.02, 0.004, 0.03, 0.02),
    "ほとんどガウス": (0.06, 1e-5, 0.015, 0.015),
    "ほとんどローレンツ": (0.002, 0.08, 0.015, 0.01),
}


@pytest.mark.parametrize("case", CASES)
def test_shapes_match_finite_differences(case: str) -> None:
    peaks = _Peaks(*CASES[case])
    rows = peaks.derivatives()
    width = float((peaks.fwhm_g + peaks.fwhm_l).min())
    expected = [
        (peaks.pattern(), 1e-6),
        (peaks.difference("d_pos", 5e-3 * width), 1e-4),
        (peaks.difference("d_g", 5e-3 * peaks.fwhm_g.min()), 2e-5),
        (peaks.difference("d_l", 5e-3 * peaks.fwhm_l.min()), 2e-5),
    ]
    if peaks.direction is not None:
        # 非対称の広がりが幅の 20 倍を超える低角の鋭いピークでは、求積の点の数がどちらも上限で、
        # 差分の側にも誤差がある
        step = 5e-3 * (peaks.s_l + peaks.h_l)
        expected.append((peaks.difference("d_s", step), 1e-3 if case == "鋭いピーク" else 1e-4))
    for col, (y, tol) in enumerate(expected):
        err = float(np.abs(rows[col] - y).max() / np.abs(y).max())
        assert err < tol, (case, col, err)


def test_result_does_not_depend_on_threads_or_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    peaks = _Peaks(*CASES["S/L ≠ H/L"])
    many = peaks.derivatives()
    before = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = peaks.derivatives()
    finally:
        numba.set_num_threads(before)
    # スレッドの数が違っても、ビットまで同じ
    assert one.tobytes() == many.tobytes()
    # 組の数を変えると足す順序が変わるので、丸めの範囲でだけ変わる
    monkeypatch.setattr(fcj_derivative, "_CHUNKS", (1, 1))
    assert len(fcj_derivative._spare) == 1  # 置き場所は使い回している
    single = peaks.derivatives()
    assert np.allclose(single, many, rtol=1e-12, atol=1e-9 * np.abs(many).max())


def test_rows_are_accumulated_and_empty_input_is_ignored() -> None:
    peaks = _Peaks(*CASES["S/L = H/L"])
    fwhm, eta = tch_fwhm_eta_each(peaks.fwhm_g, peaks.fwhm_l)
    peaks.direction = None  # 5 つ目の係数は使わない
    once = peaks.derivatives()
    assert once[:4].any(axis=1).all() and not once[4].any()
    rows = np.ones((5, len(peaks.x)))
    args = (peaks.x, peaks.position, fwhm, eta, peaks.start, peaks.stop, peaks.s_l, peaks.h_l)
    add_peak_derivatives(rows, *args, peaks.coefficients())
    assert np.allclose(rows, once + 1.0, rtol=1e-12)
    # 窓がどれも空、反射が 0 本
    kept = rows.copy()
    empty = (*args[:4], peaks.start, peaks.start, *args[6:])
    add_peak_derivatives(rows, *empty, peaks.coefficients())
    none = np.zeros(0)
    index = np.zeros(0, dtype=np.int64)
    add_peak_derivatives(
        rows, peaks.x, none, none, none, index, index, 0.02, 0.02, np.zeros((0, 5, 5))
    )
    assert np.array_equal(rows, kept)


def test_exponential_is_accurate() -> None:
    x = -np.concatenate([[0.0], np.logspace(-12, np.log10(699.0), 4000)])
    got = np.array([fcj_derivative._exp(float(v)) for v in x])
    assert np.max(np.abs(got / np.exp(x) - 1.0)) < 2e-15
    assert fcj_derivative._exp(-701.0) == 0.0


def test_width_and_mixing_of_many_peaks() -> None:
    g = np.array([0.0, 0.05, 0.1, 1e-3])
    lo = np.array([0.02, 0.0, 0.07, 1e-5])
    fwhm, eta = tch_fwhm_eta_each(g, lo)
    for k in range(len(g)):
        assert (fwhm[k], eta[k]) == tch_fwhm_eta(g[k], lo[k])
