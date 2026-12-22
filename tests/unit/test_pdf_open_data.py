"""PDF を公開データ(PDFgui の解答つきの教科書のデータ、石英と CeO2)で確かめて見つかった問題の直し。

計算の中身は PDFgui の解答と合っていた(記録は docs/validation/phase5_pdf.md)。直したのは
標準の手順と、長いデータの扱い、変換の低 r。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import PDFData, PDFPhase, Project, Structure, calculate_pdf, pdf_recipe
from kaisetsu.crystal import AtomSite, Lattice, SpaceGroup
from kaisetsu.io.export import write_pdf_csv
from kaisetsu.pdf import TransformSettings, transform
from kaisetsu.pdf.transform import two_theta_to_q
from kaisetsu.refine.project import PDF_CALC_MARGIN, PDF_DEFAULT_R_MAX
from kaisetsu.refine.recipe import _explain_particle_size
from tests.unit.test_pdf_transform import _debye_iq, _nanoparticle

WIDTHS = "ピーク幅(変位パラメータ、δ)"


def _fcc(name: str, a: float, element: str, uiso: float = 0.005) -> Structure:
    return Structure(
        Lattice.cubic(a),
        SpaceGroup.from_symbol("F m -3 m"),
        [AtomSite(f"{element}1", element, [0, 0, 0], u_iso=uiso)],
        name=name,
    )


def _two_phase_data() -> PDFData:
    """Ni と Pt(どちらも fcc)を 0.7 : 0.3 のスケールで足した合成の G(r)。"""
    r = np.arange(0.02, 14.0, 0.02)
    truth = calculate_pdf(
        r,
        [
            PDFPhase(_fcc("Ni", 3.524, "Ni"), scale=0.7, delta2=2.0),
            PDFPhase(_fcc("Pt", 3.924, "Pt", 0.007), scale=0.3, delta2=2.0),
        ],
        "xray",
        qmax=25.0,
        qdamp=0.04,
    )
    noise = np.random.default_rng(3).normal(0.0, 0.02, len(r))
    return PDFData(r, truth.g_calc + noise, np.full_like(r, 0.02), name="two")


# ---------------------------------------------------------------- 標準の手順
def test_pdf_recipe_refines_phase_scales_when_there_are_two_phases() -> None:
    """相が 2 つ以上のときは、相ごとのスケール(相の割合)を動かす。

    以前はデータセットのスケールしか動かさず、Si + Ni のデータで相の割合が 1 : 1 のまま
    終わっていた(Rw 40%。相ごとに動かすと 9.3% で、PDFgui の解答と同じ)。
    """
    proj = Project()
    proj.add_phase(_fcc("Ni", 3.524, "Ni"), name="Ni")
    proj.add_phase(_fcc("Pt", 3.924, "Pt", 0.007), name="Pt")
    proj.add_pdf(_two_phase_data(), "xray", qmax=25.0, qdamp=0.04, r_min=1.5, r_max=12.0)
    pdf_recipe(coordinates=False, qdamp=False).run(proj)
    ps = proj.params
    assert ps["g0:Ni:scale"].vary and ps["g0:Pt:scale"].vary and not ps["g0:pdf:scale"].vary
    assert ps["g0:Ni:scale"].value == pytest.approx(0.7, rel=0.03)
    assert ps["g0:Pt:scale"].value == pytest.approx(0.3, rel=0.03)
    assert proj.rfactors()["g0"].rwp < 0.05
    assert not [n for n in proj.diagnostics() if "Rw が" in n]


def test_pdf_recipe_refines_the_dataset_scale_for_a_single_phase() -> None:
    """相が 1 つのときは、今までどおりデータセットのスケールだけを動かす(2 つは積でしか効かない)"""
    r = np.arange(0.02, 12.0, 0.02)
    truth = calculate_pdf(r, [PDFPhase(_fcc("Ni", 3.524, "Ni"))], "xray", qmax=25.0)
    proj = Project()
    proj.add_phase(_fcc("Ni", 3.524, "Ni"), name="Ni")
    proj.add_pdf(PDFData(r, 0.8 * truth.g_calc, name="one"), "xray", qmax=25.0, r_max=10.0)
    recipe = pdf_recipe(coordinates=False, adp=False, delta2=False, qdamp=False)
    recipe.run(proj)
    assert proj.params["g0:pdf:scale"].vary and not proj.params["g0:Ni:scale"].vary
    assert proj.params["g0:pdf:scale"].value == pytest.approx(0.8, rel=0.02)


def test_pdf_recipe_holds_qdamp_while_the_particle_diameter_is_refined() -> None:
    """粒子径を動かすときは Q_damp を固定し、粒子径をピーク幅より先に動かす。

    どちらも遠距離の減衰で、1 つのデータでは区別しにくい。両方を動かすと、Pt ナノ粒子で
    Q_damp が減衰を先に吸い、直径が 10000 ± 240000 Å になっていた(Q_damp を標準試料の値に
    固定すると 37.5 Å、PDFgui の解答は 37.4 Å)。
    """
    bulk = [s.name for s in pdf_recipe().steps]
    assert "装置分解能" in bulk and "粒子径" not in bulk
    nano = [s.name for s in pdf_recipe(spdiameter=True).steps]
    assert "装置分解能" not in nano
    assert nano.index("粒子径") < nano.index(WIDTHS)
    both = [s.name for s in pdf_recipe(spdiameter=True, qdamp=True).steps]
    assert both.index("粒子径") < both.index(WIDTHS) < both.index("装置分解能")
    # 段階の前に、Q_damp との関係をログに出す
    proj = Project()
    proj.add_phase(_fcc("Ni", 3.524, "Ni"), name="Ni")
    g = proj.add_pdf(_two_phase_data(), "xray", qmax=25.0, qdamp=0.0, r_max=10.0)
    step = pdf_recipe(spdiameter=True).steps[nano.index("粒子径")]
    assert "Q_damp が 0 のままです" in _explain_particle_size(proj, step, qdamp_refined=False)[0]
    g.qdamp = 0.045
    assert "0.045 Å⁻¹ に固定したまま" in _explain_particle_size(proj, step, qdamp_refined=False)[0]
    assert "区別しにくい" in _explain_particle_size(proj, step, qdamp_refined=True)[0]


# ---------------------------------------------------------------- 長いデータ
def test_pdf_is_calculated_only_a_little_beyond_the_fit_range(tmp_path: Path) -> None:
    """計算するのはフィット範囲の少し先まで。フィット範囲の既定は 30 Å まで。

    以前はファイルの r の終わりまで原子対を数えていて、500 Å まである公開の G(r) は計算できず
    (r³ で増える。120 Å まであるだけで 1 回 28 秒・1 GB)、60 Å のデータでも標準の手順に 4〜12 分
    かかっていた。
    """
    r = np.arange(0.05, 80.0, 0.05)
    proj = Project()
    proj.add_phase(_fcc("Ni", 3.524, "Ni"), name="Ni")
    g = proj.add_pdf(PDFData(r, np.sin(r), name="long"), "xray", qmax=25.0)
    assert g.r_max == pytest.approx(PDF_DEFAULT_R_MAX)
    g.r_max = 10.0
    res = proj.calculate_pdf(0)
    assert res.r.shape == r.shape and res.g_calc.shape == r.shape
    done = np.isfinite(res.g_calc)
    assert r[done].max() == pytest.approx(10.0 + PDF_CALC_MARGIN, abs=0.051)
    assert all(np.array_equal(np.isfinite(gp), done) for gp in res.g_phases)
    # 原子対もその範囲までしか数えない(以前は 80 + 6 Å まで)
    assert g._pair_cache["Ni"][1] < 10.0 + PDF_CALC_MARGIN + 6.5
    assert np.all(np.isfinite(proj.residuals())) and np.isfinite(proj.rfactors()["g0"].rwp)
    # 計算した範囲では、全部を計算したときと同じ値
    full = calculate_pdf(r[done], [g.phases["Ni"]], "xray", qmax=25.0)
    assert np.allclose(res.g_calc[done], full.g_calc)
    # 書き出しは計算のある行だけ
    rows = write_pdf_csv(proj, 0, tmp_path / "g.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(rows) == 1 + int(np.count_nonzero(done)) and "nan" not in "".join(rows).lower()
    # データがフィット範囲の少し先で終わるなら、今までどおり全部を計算する
    short = Project()
    short.add_phase(_fcc("Ni", 3.524, "Ni"), name="Ni")
    r2 = np.arange(0.05, 12.0, 0.05)
    short.add_pdf(PDFData(r2, np.zeros_like(r2), name="short"), "xray", qmax=25.0, r_max=10.0)
    assert np.all(np.isfinite(short.calculate_pdf(0).g_calc))


# ---------------------------------------------------------------- 注意
def test_pdf_note_when_delta2_exceeds_the_nearest_neighbour_distance_squared() -> None:
    """δ2 が最近接距離の 2 乗を超えたら注意する(最近接のピークの幅が 0 で、止まる所が無い)。"""
    r = np.arange(0.02, 12.0, 0.02)
    truth = calculate_pdf(r, [PDFPhase(_fcc("Ni", 3.524, "Ni"), delta2=2.0)], "xray", qmax=25.0)
    proj = Project()
    proj.add_phase(_fcc("Ni", 3.524, "Ni"), name="Ni")
    proj.add_pdf(PDFData(r, truth.g_calc, name="ni"), "xray", qmax=25.0, r_max=10.0)
    proj.vary("g0:pdf:scale")
    proj.refine(max_cycles=3)

    def notes() -> list[str]:
        return [n for n in proj.diagnostics() if "最近接距離の 2 乗" in n]

    delta2 = proj.params["g0:Ni:delta2"]
    delta2.value = 2.0
    proj.params.apply_all()
    proj.invalidate_results()
    assert notes() == []
    delta2.value = 7.0  # 最近接距離 2.492 Å の 2 乗は 6.21 Å²
    proj.params.apply_all()
    proj.invalidate_results()
    found = notes()
    assert len(found) == 1 and "g0:Ni" in found[0] and "6.21" in found[0]


# ---------------------------------------------------------------- 変換
def test_transform_does_not_depend_on_the_spacing_of_the_q_points() -> None:
    """2θ 等間隔のデータ(Q では高角ほど点が密)でも、Q 等間隔のデータと同じ G(r) になる。

    規格化の平均と多項式の当てはめが点の数で重み付けされていて、実験室 Mo の石英で r < 1 Å の
    うねりが PDFgetX3 の 13 倍(rms 0.091 と 0.007)あった。Q の幅で重み付けすると 0.019。
    """
    pos = _nanoparticle(14.0)
    wavelength = 0.7107
    two_theta = np.arange(3.0, 140.0, 0.02)
    q_dense = two_theta_to_q(two_theta, wavelength)
    q_even = np.arange(q_dense[0], q_dense[-1], 0.004)

    def measured(q: np.ndarray) -> np.ndarray:
        # 緩やかな背景(Compton 散乱など)とスケールを掛けた「測定」
        return 3.0 * (_debye_iq(q, pos, 0.005) + 120.0 * np.exp(-0.12 * q) + 2.0 * q)

    settings = TransformSettings(
        composition="Ni", radiation="xray", qmin=0.6, qmax=16.5, rpoly=1.2, rmax=12.0
    )
    even = transform(q_even, measured(q_even), settings)
    dense = transform(q_dense, measured(q_dense), settings)
    assert dense.scale == pytest.approx(even.scale, rel=2e-3)
    r = even.r
    low = r < 1.0
    peak = (r > 2.2) & (r < 2.8)
    assert np.sqrt(np.mean((dense.gr[low] - even.gr[low]) ** 2)) < 0.02 * even.gr[peak].max()
    assert dense.gr[peak].max() == pytest.approx(even.gr[peak].max(), rel=5e-3)


def test_pdf_recipe_refines_every_phase_scale_when_one_phase_is_the_target() -> None:
    """対象の相を 1 つに絞っても、相ごとのスケールは全部の相で動かす。

    対象の相のスケールだけを動かすと、データセットのスケールは固定なので、ほかの相の量を
    合わせる手段が無い(Ni 0.7 + Pt 0.3 で対象を Ni にすると、Pt が 1.0 のまま Rw 70%)。
    """
    proj = Project()
    proj.add_phase(_fcc("Ni", 3.524, "Ni"), name="Ni")
    proj.add_phase(_fcc("Pt", 3.924, "Pt", 0.007), name="Pt")
    proj.add_pdf(_two_phase_data(), "xray", qmax=25.0, qdamp=0.04, r_min=1.5, r_max=12.0)
    pdf_recipe("Ni", "g*", coordinates=False, qdamp=False).run(proj)
    ps = proj.params
    assert ps["g0:Ni:scale"].vary and ps["g0:Pt:scale"].vary and not ps["g0:pdf:scale"].vary
    assert ps["g0:Ni:scale"].value == pytest.approx(0.7, rel=0.05)
    assert ps["g0:Pt:scale"].value == pytest.approx(0.3, rel=0.05)
    assert proj.rfactors()["g0"].rwp < 0.10
    # 対象でない相の構造は動かさない
    assert not ps["Pt:cell:a"].vary and ps["Ni:cell:a"].vary


def test_rfactors_are_recalculated_after_the_fit_range_is_widened() -> None:
    """精密化や計算のあとでフィット範囲を広げても、R 因子が NaN にならない。

    計算はフィット範囲の少し先までで、その先は NaN にしてある。前の結果を使い回して、広げた
    範囲の NaN がそのまま R 因子に入っていた。
    """
    r = np.arange(0.02, 30.0, 0.02)
    truth = calculate_pdf(r, [PDFPhase(_fcc("Ni", 3.524, "Ni"))], "xray", qmax=25.0)
    proj = Project()
    proj.add_phase(_fcc("Ni", 3.524, "Ni"), name="Ni")
    g = proj.add_pdf(PDFData(r, truth.g_calc, name="x"), "xray", qmax=25.0, r_max=10.0)
    assert np.isfinite(proj.rfactors()["g0"].rwp)
    g.r_max = 10.0 + PDF_CALC_MARGIN + 6.0  # 計算済みの範囲の先まで
    assert np.isfinite(proj.rfactors()["g0"].rwp)
    assert not [n for n in proj.diagnostics() if "nan" in n.lower()]
