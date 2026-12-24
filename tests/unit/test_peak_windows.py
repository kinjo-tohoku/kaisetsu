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
from kaisetsu.pattern import calculator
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
        got = jacobian_module._assemble(h, "rutile", ratio)
        assert np.count_nonzero(expected) > 1000
        assert got.tobytes() == expected.tobytes()
    # 寄与を差し替えた表(1 本の配列が無い)では、反射ごとの配列から組み立てる
    flat, tbl.contrib_flat = tbl.contrib_flat, None
    assert jacobian_module._assemble(h, "rutile", ratio).tobytes() == expected.tobytes()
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


def test_tch_fwhm_each_is_the_scalar_function() -> None:
    rng = np.random.default_rng(3)
    fg = rng.uniform(0.0, 0.5, 500) * (rng.random(500) > 0.1)
    fl = rng.uniform(0.0, 0.5, 500) * (rng.random(500) > 0.1)
    expected = np.array([tch_fwhm_eta(float(a), float(b))[0] for a, b in zip(fg, fl, strict=True)])
    assert tch_fwhm_each(fg, fl).tobytes() == expected.tobytes()
