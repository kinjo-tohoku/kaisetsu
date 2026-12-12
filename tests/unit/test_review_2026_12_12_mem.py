"""コードレビュー(2026-12-12)の MEM の回帰テスト(C-10〜C-13、PM-5、PM-6、PM-8)。

記録: docs/validation/review_2026-12-12.md。
"""

from __future__ import annotations

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PowderData,
    Project,
    Radiation,
    SpaceGroup,
    Structure,
)
from kaisetsu.mem.core import MEMInput, run_mem
from kaisetsu.mem.mpf import (
    mem_input_from_pawley,
    observed_structure_factors,
    run_mpf,
)


def _cubic(sites: list[AtomSite], a: float, end: float = 60.0) -> Project:
    """Cu Kα1 の計算パターンをそのまま観測にした立方晶 Fm-3m のプロジェクト。"""
    p = Project()
    p.add_phase(Structure(Lattice.cubic(a), SpaceGroup.from_symbol("Fm-3m"), sites), name="P")
    x = np.linspace(20.0, end, round((end - 20.0) * 100) + 1)
    inst = CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.004)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        inst,
        background=ChebyshevBackground([10.0], 20.0, end),
    )
    h.data.y[:] = p.calculate().y_calc
    return p


def _ni() -> Project:
    return _cubic([AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)], 3.524)


def test_pawley_amplitudes_are_corrected_for_anomalous_dispersion() -> None:
    """C-10: Pawley → MEM の |F| も Rietveld の経路と同じく f0 だけの値(Ni 111: 68.55 → 80.24)。"""
    p = _ni()
    p.start_pawley("P")
    p.calculate()
    rietveld = observed_structure_factors(p, 0, "P")
    inp = mem_input_from_pawley(p, 0, "P", (12, 12, 12))
    k = {tuple(r): i for i, r in enumerate(inp.hkl.tolist())}
    for j, hkl in enumerate(rietveld.hkl.tolist()):
        assert abs(inp.f_obs[k[tuple(hkl)]]) == pytest.approx(abs(rietveld.f_obs[j]), rel=1e-3)


def test_pawley_overlaps_become_g_constraints() -> None:
    """C-11: 「強度の和だけを拘束する」が Pawley の経路でも効く(PbS の 511 / 333)。"""
    p = _cubic(
        [
            AtomSite("Pb", "Pb", [0, 0, 0], u_iso=0.008),
            AtomSite("S", "S", [0.5, 0.5, 0.5], u_iso=0.008),
        ],
        5.936,
        end=90.0,
    )
    p.start_pawley("P")
    p.calculate()
    inp = mem_input_from_pawley(p, 0, "P", (16, 16, 16), group_overlaps=True)
    groups = [sorted(tuple(inp.hkl[i]) for i in g[0]) for g in inp.overlap_groups]
    assert [(3, 3, 3), (5, 1, 1)] in [[tuple(sorted(x, reverse=True)) for x in g] for g in groups]


def test_zero_pawley_intensity_stays_a_constraint() -> None:
    """PM-5: 強度 0 と解けた反射も σ = sqrt(σ(|F|²)) で拘束に入る(以前は σ = inf で落ちた)。"""
    p = _ni()
    p.start_pawley("P")
    p.calculate()
    hkl, f2, sig2 = p.pawley_structure_factors(0, "P")
    f2[0] = 0.0
    p.pawley_structure_factors = lambda *a, **k: (hkl, f2, sig2)  # type: ignore[method-assign]
    inp = mem_input_from_pawley(p, 0, "P", (12, 12, 12))
    assert abs(inp.f_obs[0]) == 0.0 and np.isfinite(inp.sigma[0]) and inp.sigma[0] > 0


def test_zspa_with_g_constraints_switches_to_lbfgs() -> None:
    """C-12: ZSPA は G 拘束を更新に使えないので、G 拘束があれば L-BFGS で解く。"""
    grid = (8, 8, 8)
    prior = 1 + 0.25 * np.cos(2 * np.pi * np.indices(grid)[0] / 8)
    inp = MEMInput(
        Lattice.cubic(4.0),
        SpaceGroup.from_symbol("P1"),
        np.array([[1, 0, 0], [0, 1, 0]]),
        np.array([3.0 + 0j, 1.0 + 0j]),
        np.ones(2),
        10.0,
        grid,
        overlap_groups=[(np.array([0, 1]), 20.0, 1.0, np.array([2, 2]))],
    )
    m = run_mem(inp, prior=prior, method="zspa", zspa_max_iter=50)
    assert m.chi2 == pytest.approx(1.0, abs=0.01) and "L-BFGS" in m.message


def test_mpf_on_pawley_phase_keeps_the_fixed_table_and_model_phases() -> None:
    """C-13: MPF は固定表に切り替えたら Pawley を止める(以前は次の計算で表が上書きされた)。
    PM-6: F_MEM の表に無い反射はモデルの位相(以前は 0°)。"""
    p = _ni()
    p.start_pawley("P")
    p.calculate()
    mp = run_mpf(p, 0, "P", grid=(12, 12, 12), n_cycles=1, max_cycles_fit=1)
    ph = p.phases["P"]
    assert ph.le_bail and not ph.pawley and not ph.f2_update
    key = next(iter(mp.f_mem))
    stored = ph.f2_tables[0][key]
    p.calculate()
    assert ph.f2_tables[0][key] == stored
    # 表から 1 本抜いても、その反射の位相はモデルと同じ(Ni の Fm-3m では全部 0° か 180°)
    partial = dict(mp.f_mem)
    missing = next(k for k in partial if sum(abs(v) for v in k) > 2)
    del partial[missing]
    obs = observed_structure_factors(p, 0, "P", phases=partial)
    model = observed_structure_factors(p, 0, "P")
    j = [tuple(r) for r in obs.hkl.tolist()].index(missing)
    assert np.angle(obs.f_obs[j]) == pytest.approx(np.angle(model.f_obs[j]))


def test_negative_minima_and_all_negative_structure() -> None:
    """PM-8: 負の極小を返せる。散乱長がすべて負の相はわかる言葉で断る。"""
    inp = MEMInput(
        Lattice.cubic(4.0),
        SpaceGroup.from_symbol("P1"),
        np.array([[1, 0, 0]]),
        np.array([1.0 + 0j]),
        np.ones(1),
        -3.0,
        (8, 8, 8),
        two_channel=False,
    )
    with pytest.raises(ValueError, match="散乱長がすべて負"):
        run_mem(inp)
    from kaisetsu.mem.core import MEMResult

    rho = np.zeros((8, 8, 8))
    rho[2, 2, 2] = -5.0
    rho[6, 6, 6] = 3.0
    res = MEMResult(
        density=rho,
        lattice=Lattice.cubic(4.0),
        spacegroup=SpaceGroup.from_symbol("P1"),
        chi2=1.0,
        entropy=0.0,
        lam=1.0,
        n_iter=1,
        hkl=np.zeros((0, 3), dtype=np.int64),
        f_obs=np.zeros(0, dtype=np.complex128),
        f_calc=np.zeros(0, dtype=np.complex128),
    )
    (x, v), *_ = res.maxima(3, negative=True)
    assert v == pytest.approx(-5.0) and x == pytest.approx([0.25, 0.25, 0.25])
    assert res.maxima(3)[0][1] == pytest.approx(3.0)
