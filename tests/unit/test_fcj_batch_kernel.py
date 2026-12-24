"""速い核(裾でガウス項を計算しない)が、基準の核とビットまで同じ値を出すこと。"""

from __future__ import annotations

import numpy as np
import pytest

from kaisetsu.profile import fcj_batch as fb
from kaisetsu.profile.pseudo_voigt import pseudo_voigt_point, tch_fwhm_eta


def _windows(
    x: np.ndarray, pos: np.ndarray, fg: np.ndarray, fl: np.ndarray, s_l: float, h_l: float
) -> tuple[np.ndarray, np.ndarray]:
    """パターン計算と同じ規則の窓(低角側 50 幅 + 軸発散分、高角側 75 幅)。"""
    width = np.maximum(fg + fl, 1e-4)
    lo = 50.0 * (width + (s_l + h_l) * np.abs(np.cos(np.radians(pos))))
    hi = 75.0 * width
    high = pos > 90.0
    lo, hi = np.where(high, hi, lo), np.where(high, lo, hi)
    i0 = np.searchsorted(x, pos - lo).astype(np.int64)
    i1 = np.searchsorted(x, pos + hi).astype(np.int64)
    return i0, i1


def _fast_and_reference(monkeypatch: pytest.MonkeyPatch, *args: object) -> tuple[bytes, bytes, int]:
    fast = fb.fcj_profile_batch(*args)[0]  # type: ignore[arg-type]
    with monkeypatch.context() as m:
        m.setattr(fb, "_batch_kernel", fb._reference_kernel)
        ref = fb.fcj_profile_batch(*args)[0]  # type: ignore[arg-type]
    return fast.tobytes(), ref.tobytes(), fast.size


CASES = [
    # 名前、Γ_G の範囲、Γ_L の範囲、S/L、H/L、積分法
    ("実験室の幅", (0.03, 0.12), (0.01, 0.10), 0.02, 0.02, "accurate"),
    ("実験室の幅(GSAS の積分)", (0.03, 0.12), (0.01, 0.10), 0.02, 0.02, "gsas"),
    ("非対称なし", (0.03, 0.12), (0.01, 0.10), 0.0, 0.0, "accurate"),
    ("片方だけの非対称", (0.03, 0.12), (0.01, 0.10), 0.03, 0.0, "accurate"),
    ("強い非対称", (0.02, 0.05), (0.005, 0.03), 0.05, 0.02, "accurate"),
    ("強い非対称(GSAS の積分)", (0.02, 0.05), (0.005, 0.03), 0.05, 0.02, "gsas"),
    ("ガウスだけ(η = 0)", (0.02, 0.15), (0.0, 0.0), 0.02, 0.02, "accurate"),
    ("ローレンツだけ(η = 1)", (0.0, 0.0), (0.01, 0.15), 0.02, 0.02, "accurate"),
    ("ほぼガウス", (0.05, 0.10), (1e-7, 1e-5), 0.01, 0.01, "accurate"),
    ("ほぼローレンツ", (1e-7, 1e-5), (0.05, 0.10), 0.01, 0.01, "accurate"),
    ("放射光の鋭いピーク", (0.004, 0.010), (0.002, 0.008), 0.004, 0.004, "accurate"),
    ("広いピーク", (0.5, 1.5), (0.2, 1.0), 0.02, 0.02, "accurate"),
]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_fast_kernel_matches_the_reference_bit_for_bit(
    case: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, g_range, l_range, s_l, h_l, method = case
    rng = np.random.default_rng(12345)
    x = np.arange(3.0, 150.0, 0.01)
    n = 160
    pos = np.sort(rng.uniform(4.0, 149.0, n))
    fg = rng.uniform(*g_range, n)
    fl = rng.uniform(*l_range, n)
    inten = rng.uniform(0.1, 1000.0, n)
    i0, i1 = _windows(x, pos, fg, fl, s_l, h_l)
    fast, ref, size = _fast_and_reference(
        monkeypatch, x, pos, fg, fl, inten, i0, i1, s_l, h_l, method
    )
    assert size > 20_000
    assert fast == ref


def test_fast_kernel_matches_for_random_peaks(monkeypatch: pytest.MonkeyPatch) -> None:
    """幅・位置・非対称・積分法を乱数で振っても同じ(幅 0 の成分、窓の外にある中心も含む)。"""
    rng = np.random.default_rng(2026)
    x = np.arange(2.0, 160.0, 0.02)
    for _ in range(25):
        n = 60
        pos = rng.uniform(2.5, 159.0, n)
        fg = rng.uniform(0.0, 0.3, n) * (rng.random(n) > 0.15)
        fl = rng.uniform(0.0, 0.3, n) * (rng.random(n) > 0.15)
        inten = rng.uniform(1e-3, 1e4, n)
        s_l = float(rng.choice([0.0, 0.003, 0.02, 0.06]))
        h_l = float(rng.choice([0.0, 0.003, 0.02, 0.06]))
        i0, i1 = _windows(x, pos, fg, fl, s_l, h_l)
        # 窓がピークを含まない場合(全部が裾)も通す
        shift = rng.integers(-400, 400, n) * (rng.random(n) > 0.8)
        i0 = np.clip(i0 + shift, 0, len(x)).astype(np.int64)
        i1 = np.clip(i1 + shift, 0, len(x)).astype(np.int64)
        method = "accurate" if rng.random() < 0.7 else "gsas"
        fast, ref, _ = _fast_and_reference(
            monkeypatch, x, pos, fg, fl, inten, i0, i1, s_l, h_l, method
        )
        assert fast == ref


def test_fast_kernel_handles_repeated_x(monkeypatch: pytest.MonkeyPatch) -> None:
    """同じ x が続く(昇順だが等しい値がある)データでも同じ。"""
    x = np.repeat(np.arange(10.0, 60.0, 0.02), 2)
    pos = np.array([15.0, 28.3, 41.7, 55.2])
    fg = np.array([0.05, 0.06, 0.08, 0.10])
    fl = np.array([0.03, 0.04, 0.05, 0.06])
    inten = np.array([100.0, 50.0, 20.0, 10.0])
    i0, i1 = _windows(x, pos, fg, fl, 0.02, 0.02)
    fast, ref, _ = _fast_and_reference(
        monkeypatch, x, pos, fg, fl, inten, i0, i1, 0.02, 0.02, "accurate"
    )
    assert fast == ref


def test_descending_x_uses_the_reference_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """昇順でない x では速い核を使わない(裾の分け方が成り立たない)。"""

    def forbidden(*args: object) -> None:
        raise AssertionError("昇順でない x に速い核を使った")

    x = np.arange(60.0, 10.0, -0.02)
    pos = np.array([20.0, 40.0])
    fg = np.array([0.05, 0.08])
    fl = np.array([0.03, 0.05])
    inten = np.array([10.0, 5.0])
    i0 = np.array([0, 0], dtype=np.int64)
    i1 = np.array([len(x), len(x)], dtype=np.int64)
    monkeypatch.setattr(fb, "_batch_kernel", forbidden)
    out, offsets, lengths = fb.fcj_profile_batch(x, pos, fg, fl, inten, i0, i1, 0.0, 0.0)
    fwhm, eta = tch_fwhm_eta(float(fg[1]), float(fl[1]))
    k = 700
    expected = inten[1] * pseudo_voigt_point(float(x[k] - pos[1]), fwhm, eta)
    assert out[offsets[1] + k] == expected
    assert lengths.tolist() == [len(x), len(x)]


def test_gauss_cutoff_is_where_the_gaussian_term_stops_mattering() -> None:
    """打ち切りより外では、ガウス項を足しても pseudo-Voigt の値が変わらない。"""
    for eta in (1e-6, 0.01, 0.3, 0.7, 0.999, 1.0):
        tc = float(fb._gauss_cutoff(eta))
        assert 1.0 <= tc <= 16.0
        fwhm = 0.08
        for t in (tc, tc * 1.0001, tc + 0.5, 20.0):
            dx = t * fwhm
            lor = (2.0 / (np.pi * fwhm)) / (1.0 + 4.0 * dx * dx / (fwhm * fwhm))
            assert pseudo_voigt_point(dx, fwhm, eta) == eta * lor
    assert fb._gauss_cutoff(0.0) == 16.0
    assert fb._gauss_cutoff(-0.1) == 16.0
