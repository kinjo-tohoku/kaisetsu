"""反射ごとの寄与を 1 本の配列で持つ計算が、反射 1 本ずつ配列を作る計算とビットまで同じこと。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PhaseContribution,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
    calculate_pattern,
)
from kaisetsu.pattern import calculator, peak_windows
from kaisetsu.profile.pseudo_voigt import tch_fwhm_each, tch_fwhm_eta
from kaisetsu.refine import jacobian as jacobian_module
from kaisetsu.refine.jacobian import project_jacobian


def _rutile() -> Structure:
    return Structure(
        Lattice.tetragonal(4.594, 2.959),
        SpaceGroup.from_symbol("P42/mnm"),
        [
            AtomSite("Ti", "Ti", [0, 0, 0], u_iso=0.006),
            AtomSite("O", "O", [0.305, 0.305, 0], u_iso=0.008, occupancy=0.95),
        ],
        name="rutile",
    )


def _instrument(radiation: Radiation) -> CWInstrument:
    return CWInstrument(
        radiation, zero=0.02, u=0.004, v=-0.003, w=0.004, x=0.02, y=0.01,
        s_l=0.015, h_l=0.015, polarization=0.7,
    )  # fmt: skip


def _project() -> Project:
    st = _rutile()
    inst = _instrument(Radiation.characteristic("Cu"))
    x = np.arange(20.0, 100.0, 0.02)
    bkg = ChebyshevBackground([100.0, -20.0, 5.0, 0.0], 20.0, 100.0)
    truth = calculate_pattern(
        x, [PhaseContribution(st, scale=30.0, march_dollase_r=0.9)], inst, SampleGeometry(), bkg
    )
    y = np.random.default_rng(5).poisson(truth.y_calc).astype(float)
    proj = Project("windows")
    proj.add_phase(st.copy(), name="rutile")
    proj.add_histogram(PowderData(x, y), inst, SampleGeometry(), n_background=4)
    proj.phase_contribution(0, "rutile").scale = 28.0
    proj.phase_contribution(0, "rutile").march_dollase_r = 0.92
    proj.build_parameters()
    return proj


def _reference_merge(
    n_refl: int, n_x: int, calls: list[tuple[Any, ...]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """反射 1 本ずつ配列を切り出して足していたときの手順(比べる相手)。"""
    w_start = np.zeros(n_refl, dtype=np.int64)
    w_stop = np.zeros(n_refl, dtype=np.int64)
    contrib: list[np.ndarray | None] = [None] * n_refl
    yp = np.zeros(n_x)
    for i0, i1, out, offsets, lengths in calls:
        for i in np.nonzero(lengths > 0)[0]:
            a, b = int(i0[i]), int(i1[i])
            part = out[offsets[i] : offsets[i] + lengths[i]]
            yp[a:b] += part
            prev = contrib[i]
            if prev is None:
                w_start[i], w_stop[i] = a, b
                contrib[i] = part.copy()
            else:
                s0, s1 = min(int(w_start[i]), a), max(int(w_stop[i]), b)
                merged = np.zeros(s1 - s0)
                merged[w_start[i] - s0 : w_stop[i] - s0] += prev
                merged[a - s0 : b - s0] += part
                w_start[i], w_stop[i] = s0, s1
                contrib[i] = merged
    return yp, w_start, w_stop, [c if c is not None else np.zeros(0) for c in contrib]


RADIATIONS = [
    ("Cu の二重線", Radiation.characteristic("Cu")),
    ("1 波長", Radiation.xray(1.5406)),
    ("離れた 2 波長(窓が重ならない)", Radiation.xray(1.5406, 1.3922, 0.2)),
]


@pytest.mark.parametrize("radiation", [r[1] for r in RADIATIONS], ids=[r[0] for r in RADIATIONS])
def test_contributions_match_the_per_reflection_merge(
    radiation: Radiation, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Any, ...]] = []
    original = calculator.fcj_profile_batch

    def recording(
        x: Any, pos: Any, fg: Any, fl: Any, inten: Any, i0: Any, i1: Any, *a: Any, **k: Any
    ) -> Any:
        out, offsets, lengths = original(x, pos, fg, fl, inten, i0, i1, *a, **k)
        calls.append((i0.copy(), i1.copy(), out.copy(), offsets.copy(), lengths.copy()))
        return out, offsets, lengths

    monkeypatch.setattr(calculator, "fcj_profile_batch", recording)
    # 範囲の端で、片方の波長の窓しか入らない反射ができるように狭い範囲にする
    x = np.arange(26.0, 71.0, 0.02)
    res = calculate_pattern(
        x, [PhaseContribution(_rutile(), scale=30.0)], _instrument(radiation), SampleGeometry()
    )
    tbl = res.peaks[0]
    yp, w_start, w_stop, contrib = _reference_merge(len(tbl.hkl), len(x), calls)
    assert len(calls) == len(radiation.wavelengths)
    assert res.y_phases[0].tobytes() == yp.tobytes()
    assert tbl.window_start.tolist() == w_start.tolist()
    assert tbl.window_stop.tolist() == w_stop.tolist()
    assert len(tbl.contributions) == len(contrib)
    assert sum(len(c) for c in contrib) > 3_000
    for got, expected in zip(tbl.contributions, contrib, strict=True):
        assert got.tobytes() == expected.tobytes()
    # 1 本につないだ配列は contributions と同じ中身
    assert tbl.contrib_flat is not None and tbl.contrib_offsets is not None
    for got, o in zip(tbl.contributions, tbl.contrib_offsets, strict=True):
        assert np.shares_memory(got, tbl.contrib_flat) or len(got) == 0
        assert tbl.contrib_flat[o : o + len(got)].tobytes() == got.tobytes()


@pytest.mark.parametrize("radiation", [r[1] for r in RADIATIONS], ids=[r[0] for r in RADIATIONS])
def test_pattern_without_peak_arrays_is_identical(radiation: Radiation) -> None:
    x = np.arange(20.0, 100.0, 0.02)
    bkg = ChebyshevBackground([100.0, -20.0, 5.0, 0.0], 20.0, 100.0)
    phases = [PhaseContribution(_rutile(), scale=30.0, march_dollase_r=0.9)]
    inst = _instrument(radiation)
    full = calculate_pattern(x, phases, inst, SampleGeometry(), bkg)
    light = calculate_pattern(x, phases, inst, SampleGeometry(), bkg, store_peaks=False)
    assert light.y_calc.tobytes() == full.y_calc.tobytes()
    assert light.y_phases[0].tobytes() == full.y_phases[0].tobytes()
    a, b = full.peaks[0], light.peaks[0]
    for name in (
        "two_theta",
        "f2",
        "intensity",
        "fwhm",
        "fwhm_gauss",
        "fwhm_lorentz",
        "intensity_total",
    ):
        assert getattr(a, name).tobytes() == getattr(b, name).tobytes(), name
    assert len(a.contributions) == len(a.hkl)
    assert b.contributions == [] and b.contrib_flat is None


def test_assemble_matches_the_python_loop() -> None:
    proj = _project()
    proj.residuals()
    h = proj.histograms[0]
    assert h.result is not None
    tbl = h.result.peaks[0]
    n = len(tbl.hkl)
    rng = np.random.default_rng(11)
    for _ in range(5):
        ratio = rng.normal(0.0, 3.0, n)
        ratio[rng.random(n) < 0.2] = 0.0
        ratio[rng.integers(0, n)] = np.nan
        ratio[rng.integers(0, n)] = np.inf
        expected = np.zeros(len(h.result.x))
        for j in np.nonzero(np.isfinite(ratio) & (ratio != 0.0))[0]:
            a, b = int(tbl.window_start[j]), int(tbl.window_stop[j])
            if b > a and len(tbl.contributions[j]) == b - a:
                expected[a:b] += ratio[j] * tbl.contributions[j]
        # 何本かの列をまとめて求めても、1 本ずつ足すのとビットまで同じ
        got = jacobian_module._assemble(h, "rutile", np.stack([ratio, 0.0 * ratio, 2.0 * ratio]))
        assert np.count_nonzero(expected) > 1000
        assert got[0].tobytes() == expected.tobytes()
        assert not got[1].any() and np.allclose(got[2], 2.0 * expected, rtol=1e-12)
        assert not np.isnan(got).any()
    # 寄与を差し替えた表(1 本の配列が無い)では、反射ごとの配列から組み立てる
    flat, tbl.contrib_flat = tbl.contrib_flat, None
    again = jacobian_module._assemble(h, "rutile", ratio[None, :])
    assert again[0].tobytes() == expected.tobytes()
    tbl.contrib_flat = flat


def test_jacobian_columns_without_peak_arrays_are_identical() -> None:
    proj = _project()
    proj.vary(
        "h0:bkg:*", "h0:rutile:scale", "rutile:O:x", "rutile:O:occ", "rutile:*:uiso",
        "h0:rutile:md_r", "rutile:cell:a", "rutile:cell:c", "h0:inst:zero", "h0:inst:u",
        "h0:inst:w", "h0:inst:x", "h0:inst:sh_l",
    )  # fmt: skip
    base = proj.residuals()
    assert proj.residuals(peaks=False).tobytes() == base.tobytes()
    base = proj.residuals()
    kept = proj.histograms[0].result
    fast = proj.jacobian(base)
    # 数値微分の列のあと、result は基準の計算結果(寄与つき)に戻っている
    assert proj.histograms[0].result is kept
    assert kept is not None and len(kept.peaks[0].contributions) == len(kept.peaks[0].hkl)
    slow = project_jacobian(proj, base, residual_fn=proj.residuals)
    assert fast.shape[1] == len(proj.params.free())
    assert np.all(np.linalg.norm(fast, axis=0) > 0)
    assert fast.tobytes() == slow.tobytes()


def _random_windows(
    rng: np.random.Generator, n_x: int, n_refl: int, max_len: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """でたらめな窓(長さ 0 のもの、パターンの端で切れるものを含む)と、その寄与。"""
    starts = rng.integers(0, n_x, n_refl).astype(np.int64)
    lengths = np.minimum(rng.integers(1, max_len, n_refl), n_x - starts).astype(np.int64)
    lengths[rng.random(n_refl) < 0.1] = 0
    offsets = np.zeros(n_refl, dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)[:-1]
    return rng.normal(size=int(lengths.sum())), offsets, starts, lengths


def _random_ratio(rng: np.random.Generator, n: int) -> np.ndarray:
    ratio = rng.normal(0.0, 3.0, n)
    ratio[rng.random(n) < 0.2] = 0.0
    ratio[rng.integers(0, n)] = np.nan
    ratio[rng.integers(0, n)] = np.inf
    return ratio


def _added(y0: np.ndarray, windows: tuple[np.ndarray, ...], ratio: np.ndarray | None) -> np.ndarray:
    """反射 1 本ずつ配列を切り出して足す手順(比べる相手)。ratio があれば掛けて足す。"""
    values, offsets, starts, lengths = windows
    y = y0.copy()
    for p in range(len(starts)):
        part = values[offsets[p] : offsets[p] + lengths[p]]
        if ratio is None:
            y[starts[p] : starts[p] + lengths[p]] += part
        elif np.isfinite(ratio[p]) and ratio[p] != 0.0:
            y[starts[p] : starts[p] + lengths[p]] += ratio[p] * part
    return y


def test_adding_windows_is_the_reflection_by_reflection_sum() -> None:
    rng = np.random.default_rng(2)
    n_x = 301
    windows = _random_windows(rng, n_x, 400, 250)
    values, offsets, starts, lengths = windows
    assert values.size > 20_000 and np.count_nonzero(starts + lengths == n_x) > 50
    y0 = rng.normal(size=n_x)
    got = y0.copy()
    peak_windows.add_windows(got, values, offsets, starts, lengths)
    assert got.tobytes() == _added(y0, windows, None).tobytes()
    ratio = _random_ratio(rng, len(starts))
    got = y0.copy()
    peak_windows.assemble_windows(got, ratio, values, offsets, starts, starts + lengths)
    assert got.tobytes() == _added(y0, windows, ratio).tobytes()


def test_merging_three_components_is_the_zeros_and_add_procedure() -> None:
    # 波長成分が 3 つで、成分によって窓の無い反射がある場合
    rng = np.random.default_rng(4)
    n_x, n_refl = 2000, 300
    parts = [_random_windows(rng, n_x, n_refl, 600) for _ in range(3)]
    lo = np.full(n_refl, n_x, dtype=np.int64)
    hi = np.zeros(n_refl, dtype=np.int64)
    for _values, _offsets, starts, lengths in parts:
        has = lengths > 0
        lo = np.where(has, np.minimum(lo, starts), lo)
        hi = np.where(has, np.maximum(hi, starts + lengths), hi)
    union_start = np.where(hi > 0, lo, 0).astype(np.int64)
    sizes = np.where(hi > 0, hi - lo, 0).astype(np.int64)
    flat_offsets = np.zeros(n_refl, dtype=np.int64)
    flat_offsets[1:] = np.cumsum(sizes)[:-1]
    flat = np.zeros(int(sizes.sum()))
    current_start = np.zeros(n_refl, dtype=np.int64)
    current_stop = np.zeros(n_refl, dtype=np.int64)
    count = np.zeros(n_refl, dtype=np.int64)
    for values, offsets, starts, lengths in parts:
        peak_windows.merge_windows(
            flat, flat_offsets, union_start, current_start, current_stop, count,
            values, offsets, starts, lengths,
        )  # fmt: skip
    assert np.count_nonzero(count == 3) > 100 and np.count_nonzero(count < 3) > 20
    for p in range(n_refl):
        # 反射ごとに配列を作り直す手順: 0 の配列に、それまでの和を足し、新しい成分を足す
        merged: np.ndarray | None = None
        s0 = s1 = 0
        for values, offsets, starts, lengths in parts:
            n = int(lengths[p])
            if n == 0:
                continue
            a = int(starts[p])
            part = values[offsets[p] : offsets[p] + n]
            if merged is None:
                merged, s0, s1 = part.copy(), a, a + n
            else:
                t0, t1 = min(s0, a), max(s1, a + n)
                wider = np.zeros(t1 - t0)
                wider[s0 - t0 : s1 - t0] += merged
                wider[a - t0 : a + n - t0] += part
                merged, s0, s1 = wider, t0, t1
        got = flat[flat_offsets[p] : flat_offsets[p] + sizes[p]]
        if merged is None:
            assert got.size == 0 and count[p] == 0
        else:
            assert (s0, s1) == (current_start[p], current_stop[p]) == (lo[p], hi[p])
            assert got.tobytes() == merged.tobytes()


def test_tch_fwhm_each_is_the_scalar_function() -> None:
    rng = np.random.default_rng(3)
    fg = rng.uniform(0.0, 0.5, 500) * (rng.random(500) > 0.1)
    fl = rng.uniform(0.0, 0.5, 500) * (rng.random(500) > 0.1)
    expected = np.array([tch_fwhm_eta(float(a), float(b))[0] for a, b in zip(fg, fl, strict=True)])
    assert tch_fwhm_each(fg, fl).tobytes() == expected.tobytes()
