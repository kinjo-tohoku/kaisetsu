"""MEM の単体テスト: 合成 F からの密度回収、対称性、2 チャンネル、ZSPA、書き出し。

32³ 格子の NaCl など重いものは slow。速いテストは 16³ 格子で基本動作を見る。
"""

from __future__ import annotations

from pathlib import Path

import gemmi
import numpy as np
import pytest

from kaisetsu.crystal import AtomSite, Lattice, SpaceGroup, Structure
from kaisetsu.mem import (
    MEMInput,
    MEMResult,
    density_slice,
    expand_reflections,
    line_profile,
    run_mem,
    write_ccp4,
    write_grd,
    write_xplor,
)
from kaisetsu.reflections.hkl import generate_reflections
from kaisetsu.reflections.structure_factor import structure_factors
from kaisetsu.scattering import Radiation


def _nacl() -> Structure:
    return Structure(
        Lattice.cubic(5.64),
        SpaceGroup.from_symbol("F m -3 m"),
        [
            AtomSite("Na", "Na1+", [0, 0, 0], u_iso=0.02),
            AtomSite("Cl", "Cl1-", [0.5, 0.5, 0.5], u_iso=0.015),
        ],
        name="NaCl",
    )


def _rutile() -> Structure:
    return Structure(
        Lattice.tetragonal(4.594, 2.959),
        SpaceGroup.from_symbol("P42/mnm"),
        [
            AtomSite("Ti", "Ti", [0, 0, 0], u_iso=0.006),
            AtomSite("O", "O", [0.305, 0.305, 0], u_iso=0.008),
        ],
    )


def _synthetic_input(
    st: Structure,
    d_min: float,
    grid: int | tuple[int, int, int],
    noise: float,
    seed: int = 0,
    neutron: bool = False,
) -> tuple[MEMInput, np.ndarray]:
    rad = Radiation.neutron(1.5) if neutron else Radiation.xray(0.5)
    refl = generate_reflections(st.lattice, st.spacegroup, d_min)
    no_anom = None if neutron else dict.fromkeys(st.species_list(), 0j)
    f = structure_factors(st, refl.hkl, rad, anomalous=no_anom)
    rng = np.random.default_rng(seed)
    sigma = np.maximum(noise * np.abs(f), noise * np.abs(f).max() * 0.05)
    f_obs = f + rng.normal(0, 1, len(f)) * sigma  # 位相は正しいまま振幅にノイズ
    ex = st.expand()
    if neutron:
        from kaisetsu.scattering.neutron import NeutronScatteringLengths

        tbl = NeutronScatteringLengths()
        b = np.array([tbl.scattering_length(sp).real for sp in ex.species])[ex.species_index]
    else:
        from kaisetsu.scattering.xray import XrayScatteringFactors

        xt = XrayScatteringFactors()
        b = np.array([float(xt.f0(sp, 0.0)) for sp in ex.species])[ex.species_index]
    tot = b * ex.occupancy
    pos, neg = float(np.sum(tot[tot > 0])), float(-np.sum(tot[tot < 0]))
    shape = (grid, grid, grid) if isinstance(grid, int) else grid
    inp = MEMInput(
        st.lattice, st.spacegroup, refl.hkl, f_obs, sigma, pos - neg, shape,
        two_channel=neg > 0, f000_negative=neg,
    )  # fmt: skip
    return inp, f


def test_expand_reflections_consistent_phases() -> None:
    st = _nacl()
    refl = generate_reflections(st.lattice, st.spacegroup, 1.0)
    no_anom = dict.fromkeys(st.species_list(), 0j)
    f = structure_factors(st, refl.hkl, Radiation.xray(0.5), anomalous=no_anom)
    idx, vals, owner = expand_reflections(st.spacegroup, refl.hkl, f, (32, 32, 32))
    assert len(idx) == len(np.unique(idx))  # 重複なし
    counts = np.bincount(owner)
    # 展開数 = 多重度(Friedel 込みでラウエ群 m-3m の多重度と同じ)
    assert np.all(counts == refl.multiplicity)
    # 展開した F は元の構造の F と一致する(位相の変換が正しい)
    hkl_eq = np.stack(np.unravel_index(idx, (32, 32, 32)), axis=1)
    hkl_eq = np.where(hkl_eq > 16, hkl_eq - 32, hkl_eq)
    f_eq = structure_factors(st, hkl_eq, Radiation.xray(0.5), anomalous=no_anom)
    assert np.allclose(f_eq, vals, atol=1e-6)


def test_mem_small_grid_basics() -> None:
    """16³ 格子・d ≥ 1.0 Å の NaCl: C → 1、正値、対称、極大は原子位置、総電子数が保たれる。"""
    st = _nacl()
    inp, _ = _synthetic_input(st, 1.0, 16, 0.02)
    res = run_mem(inp, max_outer=15)
    assert res.chi2 == pytest.approx(1.0, abs=0.05)
    assert np.all(res.density >= 0)
    n = 16
    assert res.density[0, 0, 0] == pytest.approx(res.density[n // 2, n // 2, 0], rel=1e-6)
    assert res.density[n // 2, n // 2, n // 2] > res.density[0, 0, 0]
    voxel = st.lattice.volume / n**3
    assert float(res.density.sum() * voxel) == pytest.approx(4 * 28, rel=1e-3)
    assert res.r_factor() < 0.1  # 反射 15 本・2% ノイズ。弱い反射の σ が相対的に大きい
    assert "収束" in res.message


@pytest.mark.slow
def test_mem_recovers_nacl_density() -> None:
    st = _nacl()
    inp, _ = _synthetic_input(st, 0.6, 32, 0.01)
    res = run_mem(inp, max_outer=20)
    assert res.chi2 == pytest.approx(1.0, abs=0.05)
    assert np.all(res.density >= 0)
    # 極大は Na と Cl の位置(Cl 4 個 + Na 4 個)
    peaks = res.maxima(8, min_separation=1.5)
    frac = [p for p, _ in peaks]
    assert any(np.allclose(p % 1.0, [0.5, 0.5, 0.5], atol=1e-6) for p in frac)
    assert any(np.allclose(p % 1.0, [0, 0, 0], atol=1e-6) for p in frac)
    # 球内の積分電子数がイオンの電子数に近い(分解能 0.6 Å と MEM の平滑化で 1 割ほど少なめに出る)
    assert res.integrate_sphere([0.5, 0.5, 0.5], 1.4) == pytest.approx(18.0, rel=0.15)
    assert res.integrate_sphere([0, 0, 0], 1.2) == pytest.approx(10.0, rel=0.1)
    assert res.r_factor() < 0.03


@pytest.mark.slow
def test_mem_zspa_agrees_with_lbfgs() -> None:
    st = _nacl()
    inp, _ = _synthetic_input(st, 0.8, 24, 0.02)
    a = run_mem(inp, method="lbfgs", max_outer=20)
    b = run_mem(inp, method="zspa", zspa_lambda=0.1, zspa_max_iter=4000)
    assert b.chi2 <= 1.05
    # 事前分布を前の反復の密度に置き換える ZSPA は同じ C でも少し鋭い密度に収束する。
    # 分布の形(相関)と極大の位置が一致することを確認する
    assert np.corrcoef(a.density.ravel(), b.density.ravel())[0, 1] > 0.97
    pa = {tuple(np.round(p % 1.0, 3)) for p, _ in a.maxima(8, 1.5)}
    pb = {tuple(np.round(p % 1.0, 3)) for p, _ in b.maxima(8, 1.5)}
    assert pa == pb
    assert b.r_factor() < 0.05


def test_zspa_reports_the_step_it_ended_with() -> None:
    """ZSPA は、行き過ぎるたびに λ(刻み)を半分にする。結果の lam は、最後に使った値。"""
    inp, _rho = _synthetic_input(_nacl(), 1.2, 16, 0.01)
    res = run_mem(inp, method="zspa", zspa_lambda=50.0, zspa_max_iter=60)
    assert res.lam == res.history[-1][0] < 50.0
    assert res.history_converged == []


def _result_with(density: np.ndarray, lattice: Lattice) -> MEMResult:
    """密度だけを入れた結果(極大の探し方を調べるため)。"""
    none = np.zeros(0, dtype=np.complex128)
    return MEMResult(
        density=density,
        lattice=lattice,
        spacegroup=SpaceGroup.from_symbol("P 1"),
        chi2=1.0,
        entropy=0.0,
        lam=1.0,
        n_iter=1,
        hkl=np.zeros((0, 3), dtype=np.int64),
        f_obs=none,
        f_calc=none,
    )


def test_maxima_are_peaks_and_not_points_on_a_slope() -> None:
    """極大は、まわりのどの格子点よりも低くない点だけ。広い山の斜面の点は並べない。

    以前は値の大きい順に、先に選んだ点から min_separation 離れた点を採っていた。広い山では、その
    距離だけ離れた斜面の点が、低い原子より先に「極大」として並んだ。
    """
    n, a = 40, 8.0
    x = np.arange(n) / n
    grid = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1)

    def atom(center: tuple[float, float, float], height: float, width: float) -> np.ndarray:
        d = grid - np.array(center)
        d -= np.round(d)
        return np.asarray(height * np.exp(-0.5 * np.sum((a * d / width) ** 2, axis=-1)))

    # 高くて広い山(単位胞の角をまたぐ)、低い山、格子点の間に頂上がある山
    rho = atom((0.0, 0.0, 0.0), 100.0, 0.8) + atom((0.5, 0.5, 0.5), 5.0, 0.5)
    rho += atom((0.5, 0.0, 0.5 / n), 20.0, 0.5)
    res = _result_with(rho, Lattice.cubic(a))
    peaks = res.maxima(10, 0.7)
    assert [tuple(np.round(p, 3)) for p, _v in peaks] == [
        (0.0, 0.0, 0.0),
        (0.5, 0.0, 0.0),  # 同じ高さの 2 点(z = 0 と 1/40)は、近いので 1 つにまとまる
        (0.5, 0.5, 0.5),
    ]
    assert [v for _p, v in peaks] == pytest.approx([100.0, 19.8, 5.0], rel=0.02)
    # 負の側も同じ
    low = _result_with(-rho, Lattice.cubic(a)).maxima(10, 0.7, negative=True)
    assert [tuple(np.round(p, 3)) for p, _v in low] == [tuple(np.round(p, 3)) for p, _v in peaks]
    assert all(v < 0.0 for _p, v in low)
    # まっ平らな密度には極大が無い
    assert _result_with(np.ones((8, 8, 8)), Lattice.cubic(a)).maxima() == []


def test_two_channel_neutron() -> None:
    """Ti(b < 0)を含む TiO2 ルチルの核密度: 負の散乱長の位置が負の密度になる。

    格子は 26×26×16(間隔 0.18 Å)。正と負の総量を固定して解くので、16³(間隔 0.29 Å)では
    鋭い核密度を表せず、C が目標に届かない(tests/unit/test_mem_two_channel.py)。
    """
    grid = (26, 26, 16)
    inp, _ = _synthetic_input(_rutile(), 0.8, grid, 0.01, neutron=True)
    assert inp.two_channel
    # 探索回数は既定(25)。15 回だと GitHub Actions の Windows で C = 0.93 で上限に達した
    res = run_mem(inp)
    assert res.chi2 == pytest.approx(1.0, abs=0.05)
    assert res.density_negative is not None and np.all(res.density_negative >= 0)
    assert res.density[0, 0, 0] < 0  # Ti: b = -3.37 fm
    i = round(0.305 * grid[0])
    assert res.density[i, i, 0] > 0  # O: b = +5.8 fm
    # 密度の総和 = F000(正 − 負)
    voxel = inp.lattice.volume / float(np.prod(grid))
    assert float(res.density.sum() * voxel) == pytest.approx(inp.f000, rel=1e-3)
    with pytest.raises(ValueError):
        run_mem(inp, method="zspa")


def test_grid_too_coarse_raises() -> None:
    st = _nacl()
    refl = generate_reflections(st.lattice, st.spacegroup, 0.6)
    with pytest.raises(ValueError):
        MEMInput(st.lattice, st.spacegroup, refl.hkl, np.ones(len(refl)), np.ones(len(refl)),
                 100.0, (8, 8, 8))  # fmt: skip


def test_grid_check_uses_equivalent_reflections() -> None:
    """格子点数の検査は全等価反射で行う(レビュー 2026-10-17 精密化 #12)。

    石英 P3₁21 では独立反射の |h| は (9, 5, 11) でも等価反射に (−h−k) 成分の 14 が出る。
    修正前は (19, 11, 23) が通り、96 の等価反射が同じ格子点に折り返されて C = 371 で上限に達した。
    """
    st = Structure(
        Lattice.hexagonal(4.9, 5.4),
        SpaceGroup.from_symbol("P 31 2 1"),
        [
            AtomSite("Si", "Si", [0.47, 0.0, 0.0], u_iso=0.01),
            AtomSite("O", "O", [0.41, 0.27, 0.12], u_iso=0.01),
        ],
    )
    refl = generate_reflections(st.lattice, st.spacegroup, 1.0)
    hmax = np.abs(refl.hkl).max(axis=0)
    grid = tuple(int(2 * h + 1) for h in hmax)
    f = np.ones(len(refl), dtype=complex)
    with pytest.raises(ValueError, match="粗すぎます"):
        MEMInput(st.lattice, st.spacegroup, refl.hkl, f, np.ones(len(refl)), 100.0, grid)
    # 等価反射まで入る格子なら通る
    MEMInput(st.lattice, st.spacegroup, refl.hkl, f, np.ones(len(refl)), 100.0, (30, 30, 23))


def test_sigma_inf_excluded_from_constraint_and_count() -> None:
    """σ = inf の反射は F 拘束に入れず N_F にも数えない(測定範囲外の反射)。"""
    from kaisetsu.mem.core import _Model

    inp, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    n = len(inp.hkl)
    base = _Model(inp)
    sig = inp.sigma.copy()
    sig[-3:] = np.inf
    fobs = inp.f_obs.copy()
    fobs[-3:] *= 10.0  # 値がどうでも C に効かない
    inp2 = MEMInput(inp.lattice, inp.spacegroup, inp.hkl, fobs, sig, inp.f000, inp.grid)
    model = _Model(inp2)
    assert base.n_f == n + 1 and model.n_f == n + 1 - 3
    assert np.all(model.w_eq[np.isin(model.owner, np.arange(n - 2, n + 1))] == 0.0)
    m = np.full(model.n, inp.f000 / model.n)
    c_full = base.chi2(base.f_calc_eq(m))
    c_part = model.chi2(model.f_calc_eq(m))
    # 残り n − 2 本(F000 込み)の寄与だけを N_F で割った値になる
    d = base.f_obs_eq - base.f_calc_eq(m)
    keep = ~np.isin(base.owner, np.arange(n - 2, n + 1))
    expect = float(np.sum((base.w_eq * (d.real**2 + d.imag**2))[keep])) / (n + 1 - 3)
    assert c_part == pytest.approx(expect, rel=1e-12)
    assert c_part != pytest.approx(c_full, rel=1e-6)
    with pytest.raises(ValueError):
        MEMInput(inp.lattice, inp.spacegroup, inp.hkl, fobs, np.where(sig > 1, np.nan, sig),
                 inp.f000, inp.grid)  # fmt: skip


def test_two_channel_auto_from_negative_scattering() -> None:
    """two_channel を省略(None)すると負の散乱長があるときだけ 2 チャンネルになる。"""
    inp, _ = _synthetic_input(_rutile(), 0.8, 16, 0.01, neutron=True)
    assert inp.f000_negative > 0
    auto = MEMInput(inp.lattice, inp.spacegroup, inp.hkl, inp.f_obs, inp.sigma, inp.f000, inp.grid,
                    f000_negative=inp.f000_negative)  # fmt: skip
    assert auto.two_channel is True
    xray, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    assert xray.two_channel is False
    assert MEMInput(xray.lattice, xray.spacegroup, xray.hkl, xray.f_obs, xray.sigma, xray.f000,
                    xray.grid).two_channel is False  # fmt: skip


def test_write_formats(tmp_path: Path) -> None:
    st = _nacl()
    inp, _ = _synthetic_input(st, 1.0, 16, 0.02)
    res = run_mem(inp, max_outer=10)
    p = write_ccp4(res.density, st.lattice, st.spacegroup, tmp_path / "d.ccp4")
    m = gemmi.read_ccp4_map(str(p))
    arr = np.array(m.grid, copy=False)
    assert arr.shape == (16, 16, 16)
    assert np.allclose(arr, res.density.astype(np.float32), rtol=1e-5)
    assert m.grid.unit_cell.a == pytest.approx(5.64)
    x = write_xplor(res.density, st.lattice, tmp_path / "d.xplor")
    text = x.read_text(encoding="ascii").splitlines()
    assert text[1].strip().startswith("1 !NTITLE") and "ZYX" in text[5]
    vals = [float(v) for line in text[7:] for v in line.split() if "E" in v]
    assert len(vals) >= 16**3
    g = write_grd(res.density, st.lattice, tmp_path / "d.grd")
    lines = g.read_text(encoding="ascii").splitlines()
    assert lines[2].split() == ["16", "16", "16"]
    # 断面と線分
    sl, axes = density_slice(res.density, 2, 0.5)
    assert sl.shape == (16, 16) and axes == (0, 1)
    d, v = line_profile(res.density, st.lattice, [0, 0, 0], [0.5, 0.5, 0.5], 50)
    assert d[-1] == pytest.approx(5.64 * np.sqrt(3) / 2)
    assert v[0] == pytest.approx(res.density[0, 0, 0])


def test_mem_returns_closest_to_target_when_search_exhausted() -> None:
    """λ の探索が上限に達したら、最後の λ ではなく目標 χ² に最も近かった収束した解を返す。"""
    inp, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    res = run_mem(inp, max_outer=3)
    assert "上限" in res.message
    assert len(res.history_converged) == len(res.history) == 3
    conv = [lc for lc, ok in zip(res.history, res.history_converged, strict=True) if ok]
    pool = conv if conv else res.history
    best = min(pool, key=lambda lc: abs(np.log(lc[1])))
    assert res.lam == best[0] and res.chi2 == best[1]


def _unreachable_input() -> MEMInput:
    """F_obs の 1 本を F(000) の 1.5 倍にした入力。正の密度では |F(h)| ≤ F(000) なので C は
    目標の 1 に届かない(粗いモデルの位相や重なった反射の分け方で、実データでも起きる)。"""
    inp, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    fobs = inp.f_obs.copy()
    sig = inp.sigma.copy()
    k = int(np.argmax(np.abs(fobs)))
    fobs[k] = fobs[k] / abs(fobs[k]) * 1.5 * inp.f000
    sig[k] = 0.01 * abs(fobs[k])
    return MEMInput(inp.lattice, inp.spacegroup, inp.hkl, fobs, sig, inp.f000, inp.grid)


@pytest.mark.parametrize("flaky", [False, True])
def test_mem_stops_and_returns_lowest_c_when_target_is_unreachable(
    flaky: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """目標に届かない入力では、C が平らになったところで止め、C が最小の解を返す。

    以前は λ を 1e41 まで上げて上限 25 回に達し、「収束した解のうち目標に最も近いもの」を返した
    (C = 2185、最小は 176)。大きな λ の回が収束と判定されない計算機(GitHub Actions の Windows)
    では λ がほぼ 0 の平らな密度(C = 2918、最大 / 平均 = 1.03)になった。flaky はその模擬。
    """
    import kaisetsu.mem.core as core

    if flaky:
        real = core._minimize_at_lambda
        calls = [0]

        def flaky_minimize(*a, **kw):  # type: ignore[no-untyped-def]
            calls[0] += 1
            x, used, ok, settled = real(*a, **kw)
            return (x, used, False, False) if calls[0] >= 3 else (x, used, ok, settled)

        monkeypatch.setattr(core, "_minimize_at_lambda", flaky_minimize)
    res = run_mem(_unreachable_input())
    assert "下がらない" in res.message
    assert len(res.history) < 10
    assert res.chi2 == min(c for _, c in res.history) and res.chi2 > 3.0
    assert float(res.density.max() / res.density.mean()) > 20.0  # 平らな事前分布のままではない


def test_plateau_rule() -> None:
    from kaisetsu.mem.core import _plateau

    assert not _plateau([(1.0, 10.0), (100.0, 9.99)])  # 点が足りない
    assert _plateau([(1.0, 7.25), (100.0, 7.2), (1e4, 7.18)])
    assert not _plateau([(1.0, 100.0), (100.0, 10.0), (1e4, 9.99)])  # 1 回目は大きく下がった
    assert not _plateau([(1.0, 7.0), (2.0, 7.0), (4.0, 7.0)])  # λ の増え方が小さい(区間の中の探索)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lambda_search_with_small_inner_budget(seed: int) -> None:
    """内側の予算が小さくても(400)λ の探索は収束する(レビュー 2026-10-17 差分 #1)。

    修正前はルチル X 線の seed 0〜2 で、遠い λ の打ち切った C(1.48 など)が lo に入って探索が
    そこに縮み、上限 25 回に達して打ち切り途中の密度を返した。
    """
    inp, _ = _synthetic_input(_rutile(), 0.8, 16, 0.01, seed=seed)
    res = run_mem(inp, max_inner=400)
    assert "収束" in res.message
    assert res.chi2 == pytest.approx(1.0, abs=0.02)
    assert len(res.history) < 15


def test_lambda_search_ignores_truncated_chi2_for_bracket(monkeypatch: pytest.MonkeyPatch) -> None:
    """打ち切った内側の C は lo / hi に使わない(模擬の内側解法で探索の論理だけを試す)。

    収束した C(λ) = (λ/λ*)^-1.7、打ち切り(遠い λ、小さな予算)の C は前の λ からの温かい
    初期値の名残で「目標を少し超えた」値 1.5 を返す。修正前はこの λ が lo に入って探索が縮み、
    上限に達した。
    """
    import kaisetsu.mem.core as core

    lam_star = 0.1
    calls: list[tuple[float, int]] = []

    def fake_minimize(
        objective, x0, lam, bounds, *, max_iter, window, settle_tol, settle_relative, chi2_of
    ):  # type: ignore[no-untyped-def]
        calls.append((lam, max_iter))
        c_true = (lam / lam_star) ** -1.7
        if max_iter < 1000:  # 遠い λ の小さな予算 = 打ち切り。C は当てにならない
            c_true = 1.5 if c_true < 3.0 else c_true
        # 変数は v = 2 sqrt(m) で m = v²/4。模擬の chi2 は m[0] を返すので v = 2 sqrt(C) にする
        x = np.full_like(x0, 2.0 * np.sqrt(c_true))
        if max_iter < 1000:
            return x, max_iter, False, False
        return x, max_iter // 4, False, True

    inp, _ = _synthetic_input(_nacl(), 1.0, 16, 0.02)
    monkeypatch.setattr(core, "_minimize_at_lambda", fake_minimize)
    # 模擬の chi2 は m[0] を返す。出発の一様な密度(m[0] は 0.03 ほど)は、目標から遠い値にする
    monkeypatch.setattr(
        core._Model, "chi2", lambda self, fc: float(np.real(fc[0])) if fc[0].real > 0.1 else 1e4
    )
    monkeypatch.setattr(core._Model, "f_calc_eq", lambda self, m: m.astype(np.complex128))
    # 模擬しているのは単位胞全体のモデル(_Model)なので、そちらで解く
    res = run_mem(inp, max_inner=2000, lam0=lam_star * 1e-3, variables="cell")
    assert "収束" in res.message
    assert res.lam == pytest.approx(lam_star, rel=0.02)
    assert len(res.history) <= 10
    # 打ち切りの点(C = 1.5)は収束扱いにならない
    assert not all(res.history_converged)
