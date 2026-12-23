"""カウントの少ない計数データの重み。

0 カウントの点を外すと、残るのは 1 カウント以上の点だけになり、背景を高く見積もる。観測の
カウントから作る重み(1/y)は、たまたま少なく数えた点ほど重いので、合わせた曲線が低くなる。
どちらも弱い反射の強度を偏らせる(記録: docs/validation/rowles_qpa.md 8 節)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kaisetsu.api import (
    CWInstrument,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    Structure,
    read_powder_data,
)
from kaisetsu.io.project import load_project, save_project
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
