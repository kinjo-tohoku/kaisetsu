"""カウントの少ない計数データの重み。

0 カウントの点を外すと、残るのは 1 カウント以上の点だけになり、背景を高く見積もる。観測の
カウントから作る重み(1/y)は、たまたま少なく数えた点ほど重いので、合わせた曲線が低くなる。
どちらも弱い反射の強度を偏らせる(記録: docs/validation/rowles_qpa.md 8 節)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    CWInstrument,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    Structure,
    read_powder_data,
)
from kaisetsu.io.project import clone_project, load_project, save_project
from kaisetsu.pattern.calculator import PatternResult
from kaisetsu.pattern.histogram import is_count_data, poisson_weights
from kaisetsu.refine.recipe import standard_recipe
from kaisetsu.refine.undo import UndoState


def test_zero_counts_among_low_counts_are_kept() -> None:
    y = np.array([0, 1, 0, 2, 0, 0, 1, 3, 0, 1], dtype=float)
    w = poisson_weights(y)
    assert np.all(w[y == 0] == 1.0)
    assert np.allclose(w[y > 0], 1.0 / y[y > 0])


def test_zero_padding_in_a_well_counted_pattern_stays_excluded() -> None:
    """十分なカウントのあるデータで並んでいる 0 は、測っていない点。"""
    y = np.concatenate([np.zeros(20), np.full(50, 400.0), np.zeros(5), np.full(50, 380.0)])
    w = poisson_weights(y)
    assert np.all(w[y == 0] == 0.0)
    assert np.allclose(w[y > 0], 1.0 / y[y > 0])


def test_zero_padding_in_a_low_count_pattern_is_excluded() -> None:
    """まわりが数カウントでも、ほかの 0 の並びよりけた違いに長い 0 の区間は、測っていない所。

    範囲の外を 0 で埋めたファイルや検出器の継ぎ目。数えた結果の 0 として入れると、背景がそこへ
    引き下げられる(平均 2 カウントの背景の先に 0 が 965 点続く合成データで、スケールが 1.36 倍)。
    """
    rng = np.random.default_rng(3)
    measured = rng.poisson(2.0, size=1200).astype(float)
    assert 100 < np.count_nonzero(measured == 0) < 250
    measured[[0, 599, 600, -1]] = 2.0  # 埋めた区間に接する 0 は、埋めた区間と区別できない
    y = np.concatenate([np.zeros(40), measured[:600], np.zeros(100), measured[600:], np.zeros(300)])
    w = poisson_weights(y)
    padded = np.zeros(len(y), dtype=bool)
    padded[:40] = padded[640:740] = padded[-300:] = True
    assert np.all(w[padded] == 0.0)
    # 測った範囲の 0 は、今までどおり数えた点
    assert np.all(w[~padded & (y == 0)] == 1.0)
    assert np.allclose(w[y > 0], 1.0 / y[y > 0])


def test_long_runs_of_counted_zeros_are_kept() -> None:
    """ほとんどの点が 0 のデータでは、長い 0 の並びがいくつもある。どれも数えた結果。"""
    rng = np.random.default_rng(4)
    y = rng.poisson(0.03, size=6000).astype(float)
    lengths = np.diff(np.flatnonzero(np.concatenate(([1.0], y, [1.0])) > 0)) - 1
    assert lengths.max() > 100
    assert np.all(poisson_weights(y) > 0)


def test_zeros_in_scaled_intensities_stay_excluded() -> None:
    """整数でない強度(規格化、時間で割った値)では、0 の点の分散がわからない。"""
    y = np.array([0.0, 0.25, 0.0, 0.5, 0.75, 0.0])
    assert not is_count_data(y)
    assert np.all(poisson_weights(y)[y == 0] == 0.0)


def test_powder_data_and_xy_reader_keep_zero_counts(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    x = np.linspace(10.0, 60.0, 501)
    y = rng.poisson(0.4, size=len(x)).astype(float)
    assert np.count_nonzero(y == 0) > 200
    assert np.all(PowderData(x, y).weight > 0)
    path = tmp_path / "low.xy"
    np.savetxt(path, np.column_stack([x, y]), fmt="%.4f %d")
    assert np.all(read_powder_data(str(path)).weight > 0)
    # σ の列があるファイルでは今までどおり(σ が計数統計とは限らない)
    path3 = tmp_path / "low.xye"
    np.savetxt(path3, np.column_stack([x, y, np.sqrt(np.maximum(y, 0.0))]), fmt="%.4f %d %.4f")
    assert np.count_nonzero(read_powder_data(str(path3)).weight == 0) == np.count_nonzero(y == 0)


def _nickel(data_dir: Path, y: np.ndarray | None = None, n: int = 4001) -> Project:
    x = np.linspace(35.0, 150.0, n)
    inst = CWInstrument(Radiation.xray(1.5405929), u=0.004, v=-0.003, w=0.004, x=0.02, y=0.03)
    p = Project()
    p.add_histogram(
        PowderData(x, np.ones_like(x) if y is None else y), inst, SampleGeometry(), n_background=1
    )
    p.add_phase(Structure.from_cif(str(data_dir / "pdf" / "Ni.cif")), name="Ni")
    p.build_parameters()
    return p


def _low_count_pattern(data_dir: Path, seed: int, peak: float, background: float) -> np.ndarray:
    truth = _nickel(data_dir)
    truth.params["Ni:Ni1:uiso"].value = U_TRUE
    truth.params.apply_all()
    peaks = truth.calculate(0).y_calc
    peaks = peaks - peaks.min()
    return (
        np.random.default_rng(seed).poisson(peak * peaks / peaks.max() + background).astype(float)
    )


U_TRUE = 0.006
BACKGROUND = 0.4


def _fit(p: Project) -> None:
    p.fix_all()
    p.vary("h0:Ni:scale", "h0:bkg:*")
    p.refine()
    p.vary("Ni:Ni1:uiso")
    p.refine()


def test_model_weights_remove_the_bias_of_observed_weights(data_dir: Path) -> None:
    """平均 0.4 カウントの背景の上のピーク: 計算値からの重みなら、背景と U_iso が偏らない。"""
    y = _low_count_pattern(data_dir, 11, peak=60.0, background=BACKGROUND)
    observed = _nickel(data_dir, y)
    assert observed.histograms[0].low_count_share() is not None
    assert observed.histograms[0].low_count_share() > 0.9
    _fit(observed)
    model = _nickel(data_dir, y)
    model.histograms[0].model_weights = True
    _fit(model)
    _fit(model)

    def background(p: Project) -> float:
        return float(np.mean(p.calculate(0).y_background))

    # 観測のカウントからの重みは背景を低く見積もる。計算値からの重みは 5% 以内
    assert background(observed) < 0.9 * BACKGROUND
    assert abs(background(model) - BACKGROUND) < 0.05 * BACKGROUND
    u = model.params["Ni:Ni1:uiso"]
    assert u.esd is not None and abs(u.value - U_TRUE) < 3 * u.esd
    # 計算値からの重みでは、合っているモデルの χ² が 1 の近くになる(観測からの重みでは、
    # 1 カウントより少ない点の分散を 1 と多めに見るので、ずっと小さい)
    assert 0.9 < model.rfactors()["total"].chi2 < 1.1
    assert observed.rfactors()["total"].chi2 < 0.7


def test_model_weights_keep_the_observed_weight_far_above_the_model(data_dir: Path) -> None:
    """観測が計算値よりずっと高い点(モデルに無いピーク、飛び値)は、観測からの重みのまま。"""
    y = np.array([1.0, 0.0, 2.0, 1.0, 2.0, 5.0, 9.0, 10.0, 50.0, 400.0, 460.0] + [1.0] * 12)
    p = _nickel(data_dir, y, n=len(y))
    h = p.histograms[0]
    assert np.all(h.data.weight > 0)
    calc = np.array([1.0, 0.3, 3.0, 1.0, 3.0, 3.0, 3.0, 0.5, 3.0, 400.0, 400.0] + [1.0] * 12)
    w = h.weights_from_model(calc)
    # 0.5 + 6 = 6.5、3 + 6√3 = 13.4、400 + 6√400 = 520 を超えた点だけが 1/y_obs
    expected = 1.0 / calc
    expected[7] = 1.0 / 10.0
    expected[8] = 1.0 / 50.0
    assert np.allclose(w, expected)


def test_model_weights_are_not_dragged_by_spikes(data_dir: Path) -> None:
    """モデルに無い高い点が少しあっても、計算値からの重みで背景とスケールが引きずられない。

    計算値が背景だけの所では、重み 1/y_calc は 1/y_obs の何十倍にもなる(入れていない相が 2 割ある
    最大 3000 カウントの合成データで、原子座標のずれが 0.009 → 0.032 Å になった)。
    """
    y = _low_count_pattern(data_dir, 11, peak=60.0, background=BACKGROUND)
    clean = _nickel(data_dir, y)
    clean.histograms[0].model_weights = True
    _fit(clean)
    _fit(clean)
    spiked = y.copy()
    spiked[np.arange(150, 4000, 320)] += 60.0  # 13 点。Ni のピークの外
    assert np.all(clean.calculate(0).y_calc[np.arange(150, 4000, 320)] < 1.0)
    p = _nickel(data_dir, spiked)
    p.histograms[0].model_weights = True
    _fit(p)
    _fit(p)

    def background(q: Project) -> float:
        return float(np.mean(q.calculate(0).y_background))

    # 外れた点をそのまま 1/y_calc で入れると、背景は 0.4 → 0.6 に上がる
    assert abs(background(p) - background(clean)) < 0.02
    scale = p.params["h0:Ni:scale"].value / clean.params["h0:Ni:scale"].value
    assert abs(scale - 1.0) < 0.02


@pytest.mark.parametrize("mode", ["le_bail", "pawley"])
def test_extracted_intensities_use_the_same_weights_as_the_fit(data_dir: Path, mode: str) -> None:
    """Le Bail / Pawley の反射の強度も、最小二乗と同じ重み(計算値からの重み)で決める。

    以前は、強度を決める所だけが観測のカウントからの重み(1/y)のままで、最大 60 カウント・背景
    0.4 カウントのデータの強度の合計が、真の値の 0.87 倍になった。
    """
    truth = _nickel(data_dir)
    truth.params["Ni:Ni1:uiso"].value = U_TRUE
    truth.params.apply_all()
    res = truth.calculate(0)
    peaks = res.y_calc - res.y_calc.min()
    total = 60.0 / float(peaks.max()) * float(np.sum(_inner_intensities(res)))
    ratios = []
    for seed in range(4):
        p = _nickel(data_dir, _low_count_pattern(data_dir, seed, peak=60.0, background=BACKGROUND))
        p.histograms[0].model_weights = True
        getattr(p, f"start_{mode}")("Ni")
        p.fix_all()
        p.vary("h0:bkg:*")
        for _ in range(3):
            p.refine()
        ratios.append(float(np.sum(_inner_intensities(p.calculate(0)))) / total)
    assert abs(float(np.mean(ratios)) - 1.0) < 0.06


def test_pawley_intensities_survive_saving(data_dir: Path, tmp_path: Path) -> None:
    """計算値からの重みで解いた Pawley の強度は、開き直しても・複製しても・元に戻しても同じ。

    固定した重みはファイルに無いので、以前は開き直した所で観測の重みに戻り、強度が小さくなった
    (MEM に渡す |F| も)。
    """
    p = _nickel(data_dir, _low_count_pattern(data_dir, 1, peak=60.0, background=BACKGROUND))
    p.histograms[0].model_weights = True
    p.start_pawley("Ni")
    p.fix_all()
    p.vary("h0:bkg:*")
    for _ in range(4):
        p.refine()

    def state(q: Project) -> tuple[float, float]:
        q.invalidate_results()
        strength = float(np.sum(_inner_intensities(q.calculate(0))))
        return q.rfactors()["total"].rwp, strength

    rwp, strength = state(p)
    opened = load_project(save_project(p, tmp_path / "pawley.kaisetsu.json"))
    assert opened.histograms[0].frozen_weight is None
    undone = clone_project(p)
    before = UndoState.capture(undone)
    undone.histograms[0].model_weights = False
    undone.reset_to_initial()
    before.restore(undone)
    for q in (opened, clone_project(p), undone):
        got = state(q)
        assert got[0] == pytest.approx(rwp, rel=2e-4)
        assert got[1] == pytest.approx(strength, rel=2e-3)  # 直す前は 0.87 倍
    _hkl, f2, _sigma = opened.pawley_structure_factors(0, "Ni")
    _hkl, f2_before, _sigma = p.pawley_structure_factors(0, "Ni")
    assert float(np.sum(f2)) == pytest.approx(float(np.sum(f2_before)), rel=2e-3)


def _inner_intensities(res: PatternResult) -> np.ndarray:
    """範囲の端に掛からない反射の積分強度。"""
    tbl = res.peaks[0]
    inner = (tbl.two_theta > 36.0) & (tbl.two_theta < 149.0)
    return np.asarray(tbl.intensity_total)[inner]


def test_standard_recipe_switches_weights_only_for_low_counts(data_dir: Path) -> None:
    low = _nickel(data_dir, _low_count_pattern(data_dir, 5, peak=80.0, background=BACKGROUND))
    recipe = standard_recipe("*", "h*", kalpha2="keep", cell_scan=False)
    assert "重みを計算値から作る" in [s.name for s in recipe.steps_for(low)]
    recipe.run(low)
    assert low.histograms[0].model_weights
    assert any("計算値から作ります" in line for line in low.log)
    # もう一度走らせると、始めの段階は観測からの重みに戻ってから切り替わる
    recipe.run(low)
    assert low.histograms[0].model_weights

    high = _nickel(data_dir, _low_count_pattern(data_dir, 5, peak=20000.0, background=200.0))
    assert high.histograms[0].low_count_share() == 0.0
    assert "重みを計算値から作る" not in [s.name for s in recipe.steps_for(high)]
    recipe.run(high)
    assert not high.histograms[0].model_weights


def test_projects_that_left_out_zero_counts_keep_observed_weights(data_dir: Path) -> None:
    """0.1.27 までに保存したプロジェクトは 0 カウントの点が外れたまま。重みの切り替えも入れない。

    0 の点を外したまま重みだけ計算値から作ると、背景を高く見積もったまま弱い反射が重くなり、
    どちらの版の結果よりも悪くなる。
    """
    y = _low_count_pattern(data_dir, 5, peak=80.0, background=BACKGROUND)
    new = _nickel(data_dir, y)
    assert new.histograms[0].low_count_share() is not None
    old = _nickel(data_dir, y)
    h = old.histograms[0]
    h.data.weight = np.where(y > 0, 1.0 / np.maximum(y, 1.0), 0.0)  # 前の版の重み
    assert h.low_count_share() is None
    recipe = standard_recipe("*", "h*", kalpha2="keep", cell_scan=False)
    recipe.run(old)
    assert not h.model_weights


def test_stability_check_compares_fits_with_the_same_weights(data_dir: Path) -> None:
    """結果の確かさの点検: 重みを計算値から作るデータでも、同じ解に戻った解き直しは「同じ」。

    解き直しのたびに、ずらした出発の計算値から重みを作り直していたので、同じ解に戻っても
    残差二乗和が基準と合わず、「悪い残差で止まった」「もっと良い解が見つかりました」と出た。
    """
    from kaisetsu.refine.search import stability_check

    p = _nickel(data_dir, _low_count_pattern(data_dir, 11, peak=60.0, background=BACKGROUND))
    p.histograms[0].model_weights = True
    _fit(p)
    _fit(p)
    res = stability_check(p, starts=5, models=False, jobs=1)
    assert [r.status for r in res.starts] == ["same"] * 5
    assert res.better is None
    # 重みを作り直さない設定は、点検の中の複製だけ
    assert not p.hold_model_weights


def test_profile_scan_has_its_minimum_at_the_refined_value(data_dir: Path) -> None:
    """値を固定した走査: 点ごとに重みを作り直すと、最小が精密化した値からずれて見えた。"""
    from kaisetsu.refine.profile_scan import profile_scan

    p = _nickel(data_dir, _low_count_pattern(data_dir, 11, peak=60.0, background=BACKGROUND))
    p.histograms[0].model_weights = True
    _fit(p)
    _fit(p)
    for name in ("h0:Ni:scale", "Ni:Ni1:uiso"):
        res = profile_scan(p, name, n_points=7, extend=False, jobs=1)
        assert res.best.value == res.start_value
        assert all(q.ssq >= res.best.ssq for q in res.good)
    assert not p.hold_model_weights


def test_rfactors_with_observed_weights(data_dir: Path) -> None:
    """重みの違う別の精密化と比べるための、観測のカウントからの重みの R 因子。"""
    p = _nickel(data_dir, _low_count_pattern(data_dir, 2, peak=60.0, background=BACKGROUND))
    _fit(p)
    observed = p.rfactors()["total"].rwp
    assert p.rfactors(observed_weights=True)["total"].rwp == observed
    p.histograms[0].model_weights = True
    assert p.rfactors()["total"].rwp != observed
    assert p.rfactors(observed_weights=True)["total"].rwp == observed
    assert "点ごとの重みは計算値から作っています" in p.summary()
    p.histograms[0].model_weights = False
    assert "点ごとの重みは計算値から作っています" not in p.summary()


def test_model_weights_survive_save_and_undo(data_dir: Path, tmp_path: Path) -> None:
    p = _nickel(data_dir, _low_count_pattern(data_dir, 2, peak=60.0, background=BACKGROUND))
    before = UndoState.capture(p)
    p.histograms[0].model_weights = True
    _fit(p)
    rwp = p.rfactors()["total"].rwp
    path = tmp_path / "low.kaisetsu.json"
    save_project(p, path)
    q = load_project(path)
    assert q.histograms[0].model_weights
    assert abs(q.rfactors()["total"].rwp - rwp) < 1e-9
    before.restore(p)
    assert not p.histograms[0].model_weights
