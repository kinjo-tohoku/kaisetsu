"""コードレビュー(2026-12-12)の標準手順の指摘の回帰テスト(RA-1、RA-2、RA-4、ハンプ幅の下限)。

記録: docs/validation/review_2026-12-12.md。どれも標準手順を最後まで(または途中まで)回すので slow。
"""

from __future__ import annotations

from pathlib import Path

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
    read_powder_data,
)
from kaisetsu.refine.recipe import Step, standard_recipe

DATA = Path(__file__).resolve().parents[2] / "data" / "public"
pytestmark = pytest.mark.slow


def _ni() -> Structure:
    return Structure(
        Lattice.cubic(3.524),
        SpaceGroup.from_symbol("F m -3 m"),
        [AtomSite("Ni", "Ni", [0, 0, 0], u_iso=0.006)],
        name="Ni",
    )


def _kalpha1_only_ni(end: float = 120.0, hump: float = 0.0) -> PowderData:
    """Kα1 だけ(単色化済み)の Ni の合成データ。hump > 0 なら 30° に幅 12° のこぶを足す。"""
    truth = CWInstrument(
        Radiation.xray(1.5406), u=0.004, v=-0.002, w=0.006, x=0.01, y=0.02, polarization=0.7
    )
    x = np.arange(20.0, end, 0.02)
    bkg = ChebyshevBackground([60.0, -10.0, 3.0], 20.0, end)
    y = calculate_pattern(x, [PhaseContribution(_ni(), scale=3.0)], truth, SampleGeometry(), bkg)
    yt = y.y_calc + hump * np.exp(-0.5 * ((x - 30.0) / (12.0 / 2.3548)) ** 2)
    return PowderData(x, np.random.default_rng(3).poisson(yt).astype(float), name="syn")


def _project(data: PowderData, n_background: int = 6) -> Project:
    """ラベルどおり Cu Kα1 + Kα2 の装置で読んだプロジェクト(初心者がよくやる組み合わせ)。"""
    p = Project("t")
    p.add_phase(_ni(), name="Ni")
    inst = CWInstrument(
        Radiation.xray(1.5406, 1.5444, 0.5), w=0.01, x=0.01, y=0.01, polarization=0.7
    )
    p.add_histogram(data, inst, SampleGeometry(), n_background=n_background)
    return p


def test_monochromatic_data_with_kalpha2_model_ends_like_kalpha1_model() -> None:
    """RA-2: Kα2 の試行を先に置き、採用したら幅を合わせ直す。以前は U, V, W が 0・下限に固定され、
    Bragg ピークの上に幅 0.12° の「ハンプ」が乗って Rwp 23.7%、U_iso が負だった。"""
    p = _project(_kalpha1_only_ni())
    standard_recipe().run(p)
    h = p.histograms[0]
    assert isinstance(h.instrument, CWInstrument)
    assert h.instrument.radiation.ratio2 == 0.0
    assert h.humps == []
    assert all(p.params[f"h0:inst:{k}"].vary for k in "uvwxy")
    assert p.rfactors()["total"].rwp < 0.08
    assert p.params["Ni:Ni:uiso"].value == pytest.approx(0.006, abs=0.0005)


def test_degenerate_zero_and_displacement_are_not_both_taken() -> None:
    """RA-1: 付属の PbSO4(実験室 Cu Kα、10〜60°)で、ρ = +0.999 の「両方」を採らない。
    以前は a = 8.4591(GSAS-II の全範囲の精密化は 8.4794、−0.24%)。"""
    p = Project("PbSO4")
    p.add_phase(Structure.from_cif(str(DATA / "pbso4" / "PbSO4-Wyckoff.cif")), name="PbSO4")
    inst = CWInstrument(
        Radiation.xray(1.5405, 1.5443, 0.5),
        u=0.001,
        v=-0.001,
        w=0.003,
        s_l=0.01,
        h_l=0.01,
        polarization=0.7,
    )
    p.add_histogram(
        read_powder_data(DATA / "pbso4" / "PBSO4.XRA"), inst, SampleGeometry(), n_background=6,
        x_max=60.0,
    )  # fmt: skip
    p.phase_contribution(0, "PbSO4").scale = 0.02
    p.build_parameters()
    standard_recipe("PbSO4", "h0").run(p)
    free = {q.name for q in p.params.free()}
    assert not {"h0:inst:zero", "h0:sample:displacement"} <= free
    assert p.params["PbSO4:cell:a"].value == pytest.approx(8.4794, rel=5e-4)
    assert any("区別できません" in line for line in p.log)


class _Cancel(Exception):
    pass


@pytest.mark.parametrize("stage", ["Kα2 なしを試す", "残差のこぶを背景に試す"])
def test_cancel_inside_a_trial_leaves_no_trial_changes(stage: str) -> None:
    """RA-4 / GM-2: 試行の途中で止めても、Kα2 を外したまま・試しのハンプが残ったままにしない。"""
    hump = stage.startswith("残差")
    p = _project(_kalpha1_only_ni(end=90.0, hump=1500.0 if hump else 0.0), n_background=2)
    h = p.histograms[0]
    assert isinstance(h.instrument, CWInstrument)
    if hump:
        # 単色のモデルにしておき、こぶの試行の途中で止める
        h.instrument.radiation = Radiation.xray(1.5406)
    current = {"name": ""}
    n_params: list[int] = []

    def started(step: Step) -> None:
        current["name"] = step.name
        if step.name == stage:
            n_params.append(len(p.params))

    def iteration(_i: int, _chi2: float) -> None:
        if current["name"] == stage:
            raise _Cancel

    with pytest.raises(_Cancel):
        standard_recipe(coordinates=False, adp=False).run(
            p, step_started=started, iteration_progress=iteration
        )
    if stage.startswith("Kα2"):
        assert h.instrument.radiation.ratio2 == 0.5
    assert h.humps == [] and [len(p.params)] == n_params


def test_hump_trial_does_not_put_humps_on_bragg_peaks() -> None:
    """ハンプの幅の下限: こぶの試行がピークの合わなさをハンプで吸わない(レビュー 2026-12-12 GM)。

    Kα2 の試行を切って、Kα1 だけのデータを Kα1 + Kα2 のモデルのまま合わせる(ピークの両側に大きな
    残差が残る)。以前は中心 44.49°、幅 0.12° のハンプを採っていた。
    """
    p = _project(_kalpha1_only_ni(end=90.0))
    standard_recipe(coordinates=False, adp=False, try_no_kalpha2=False).run(p)
    for g in p.histograms[0].humps:
        assert g.fwhm >= 1.0


def test_width_start_rescales_widths_far_from_the_data() -> None:
    """RA-5: 幅の初期値が観測の 2 倍以上違えば、幅のパラメータをまとめて縮尺してから始める。"""
    from kaisetsu.refine.recipe import Recipe, _apparent_fwhm

    p = _project(_kalpha1_only_ni(end=90.0))
    inst = p.histograms[0].instrument
    assert isinstance(inst, CWInstrument)
    inst.radiation = Radiation.xray(1.5406)
    for k in "uvw":
        p.params[f"h0:inst:{k}"].value = 0.0
    p.params["h0:inst:w"].value = 0.25  # FWHM 0.5°(データは約 0.08°)
    p.params.apply_all()
    Recipe("t", [Step("幅", ("h0:inst:*",), 1, kind="width_start")]).run(p, reset=False)
    h = p.histograms[0]
    m = h.mask()
    fo = _apparent_fwhm(h.data.x[m], h.data.y[m])
    fc = _apparent_fwhm(h.data.x[m], p.calculate(0).y_calc[m])
    assert fo is not None and fc is not None and 0.5 <= fo / fc <= 2.0
    assert any("縮尺しました" in line for line in p.log)


@pytest.mark.parametrize("center", [30.0, 44.0])
def test_width_start_is_not_fooled_by_a_tall_amorphous_hump(center: float) -> None:
    """最強ピークより高い非晶質のこぶ(ガラスの試料板など)があっても、こぶの幅を測って幅を広げない。

    以前はパターン全体の底から半値を取っていたので、こぶの幅(数度)を「観測の幅」とみなして
    U, V, W を数百倍にし、合わないまま終わった(こぶが反射の無い所にあっても、最強の反射の下に
    あっても)。
    """
    from kaisetsu.refine.recipe import Recipe, _apparent_fwhm

    clean = _kalpha1_only_ni(end=90.0)
    hump = 2.0 * float(clean.y.max()) * np.exp(-0.5 * ((clean.x - center) / 4.0) ** 2)
    data = PowderData(
        clean.x, np.random.default_rng(5).poisson(clean.y + hump).astype(float), name="syn"
    )
    sharp = _apparent_fwhm(clean.x, clean.y)
    assert sharp is not None and sharp < 0.2
    assert _apparent_fwhm(data.x, data.y) == pytest.approx(sharp, rel=0.3)  # こぶではなく反射の幅
    p = _project(data)
    before = {k: p.params[f"h0:inst:{k}"].value for k in "uvwxy"}
    Recipe("t", [Step("幅", ("h0:inst:*",), 1, kind="width_start")]).run(p, reset=False)
    assert {k: p.params[f"h0:inst:{k}"].value for k in "uvwxy"} == before
    assert not any("縮尺しました" in line for line in p.log)
