"""同じ点の残差を計算し直さない最小二乗が、計算し直す最小二乗とビットまで同じ結果になること。"""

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
from kaisetsu.refine import project as project_module

VARIED = (
    "h0:bkg:*", "h0:rutile:scale", "rutile:O:x", "rutile:*:uiso", "rutile:cell:a",
    "rutile:cell:c", "h0:inst:zero", "h0:inst:w", "h0:inst:x",
)  # fmt: skip


def _project(s_l: float = 0.015, h_l: float = 0.015) -> Project:
    st = Structure(
        Lattice.tetragonal(4.594, 2.959),
        SpaceGroup.from_symbol("P42/mnm"),
        [
            AtomSite("Ti", "Ti", [0, 0, 0], u_iso=0.006),
            AtomSite("O", "O", [0.305, 0.305, 0], u_iso=0.008),
        ],
        name="rutile",
    )
    inst = CWInstrument(
        Radiation.characteristic("Cu"), zero=0.02, u=0.004, v=-0.003, w=0.004, x=0.02, y=0.01,
        s_l=s_l, h_l=h_l, polarization=0.7,
    )  # fmt: skip
    x = np.arange(20.0, 100.0, 0.02)
    bkg = ChebyshevBackground([100.0, -20.0, 5.0, 0.0], 20.0, 100.0)
    truth = calculate_pattern(x, [PhaseContribution(st, scale=30.0)], inst, SampleGeometry(), bkg)
    y = np.random.default_rng(7).poisson(truth.y_calc).astype(float)
    start = st.copy()
    start.lattice = Lattice.tetragonal(4.597, 2.957)
    proj = Project("reuse")
    proj.add_phase(start, name="rutile")
    proj.add_histogram(PowderData(x, y), inst, SampleGeometry(), n_background=4)
    proj.phase_contribution(0, "rutile").scale = 25.0
    proj.build_parameters()
    proj.params["rutile:O:x"].value = 0.300
    proj.params["h0:inst:zero"].value = 0.0
    proj.params.apply_all()
    return proj


def _counting(proj: Project) -> list[int]:
    """パターンを実際に計算した回数を数える。"""
    count = [0]
    original = proj.residuals

    def counted(*, peaks: bool = True) -> Any:
        if peaks:
            count[0] += 1
        return original(peaks=peaks)

    proj.residuals = counted  # type: ignore[method-assign]
    return count


def _fit(proj: Project, names: tuple[str, ...]) -> tuple[Any, bytes, int]:
    proj.vary(*names)
    count = _counting(proj)
    fit = proj.refine(max_cycles=12)
    res = proj.histograms[0].result
    assert res is not None
    return fit, res.y_calc.tobytes(), count[0]


def _same_fit(a: Any, b: Any) -> None:
    assert a.names == b.names
    assert a.values.tobytes() == b.values.tobytes()
    assert a.esd.tobytes() == b.esd.tobytes()
    assert a.covariance.tobytes() == b.covariance.tobytes()
    assert a.chi2 == b.chi2
    assert a.n_evaluations == b.n_evaluations
    assert a.history == b.history
    assert (a.success, a.status, a.message) == (b.success, b.status, b.message)


@pytest.mark.parametrize(
    ("s_l", "h_l", "names"),
    [
        (0.015, 0.015, VARIED),
        (0.015, 0.015, (*VARIED, "h0:inst:sh_l")),
        # S/L と H/L が違う装置: SH/L を書き込むたびに内訳が丸めの分だけ動きうる
        (0.03, 0.005, VARIED),
        (0.03, 0.005, (*VARIED, "h0:inst:sh_l")),
        (0.0123, 0.0311, (*VARIED, "h0:inst:sh_l")),
    ],
    ids=["1:1", "1:1 SH/L も動かす", "6:1", "6:1 SH/L も動かす", "半端な比 SH/L も動かす"],
)
def test_reuse_gives_the_same_fit(
    s_l: float, h_l: float, names: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    fast, y_fast, n_fast = _fit(_project(s_l, h_l), names)
    with monkeypatch.context() as m:
        m.setattr(project_module, "_ResultKeeper", lambda project: None)
        slow, y_slow, n_slow = _fit(_project(s_l, h_l), names)
    _same_fit(fast, slow)
    assert y_fast == y_slow
    assert slow.n_evaluations > 4
    # 計算し直さない分だけ、実際の計算は少ない(比が 1 : 1 なら、受け入れた歩ごとに 1 回減る)
    assert n_fast <= n_slow
    if s_l == h_l:
        assert n_fast < n_slow - 2


def test_result_after_reuse_has_peak_arrays() -> None:
    proj = _project()
    _fit(proj, VARIED)
    res = proj.histograms[0].result
    assert res is not None
    tbl = res.peaks[0]
    assert len(tbl.contributions) == len(tbl.hkl)
    # 最後の計算結果は、最後の値でもう一度計算したものと同じ
    again = proj.calculate(0)
    assert again.y_calc.tobytes() == res.y_calc.tobytes()


def test_pawley_does_not_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    original = project_module.refine_least_squares

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("reuse"))
        return original(*args, **kwargs)

    monkeypatch.setattr(project_module, "refine_least_squares", spy)
    proj = _project()
    proj.vary("h0:bkg:*", "rutile:cell:a")
    proj.refine(max_cycles=3)
    assert seen and seen[-1] is not None
    proj.start_pawley("rutile")
    proj.vary("h0:bkg:*", "rutile:cell:a")
    proj.refine(max_cycles=3)
    assert seen[-1] is None
