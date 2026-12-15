"""Le Bail で格子定数だけを出す(放射光マイクロ XRD 向け)。

合成データで格子定数と距離ずれを回収する。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    GeometryKind,
    Lattice,
    PhaseContribution,
    PowderData,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
    calculate_pattern,
)
from kaisetsu.refine.lattice import (
    LatticeBatch,
    format_with_esd,
    le_bail_recipe,
    refine_lattice,
    refine_lattice_batch,
    with_wavelength,
)

A_TRUE = 5.4113  # CeO2
LAM = 0.5  # 放射光 25 keV 相当


def _ceo2(a: float) -> Structure:
    return Structure(
        Lattice.cubic(a),
        SpaceGroup.from_symbol("F m -3 m"),
        [
            AtomSite("Ce", "Ce", [0, 0, 0], u_iso=0.004),
            AtomSite("O", "O", [0.25, 0.25, 0.25], u_iso=0.008),
        ],
    )


def _instrument(lam: float = LAM) -> CWInstrument:
    # 2 次元検出器を積分した放射光データの典型: ほぼガウス型で幅 0.03° 程度
    return CWInstrument(
        Radiation.xray(lam), u=0.0002, v=-0.0001, w=0.0008, x=0.003, y=0.002, polarization=0.98
    )


def _simulate(
    a: float, disp_y_mm: float = 0.0, seed: int = 0, peak_counts: float = 2e4, lam: float = LAM
) -> PowderData:
    x = np.arange(4.0, 36.0, 0.01)
    inst = _instrument(lam)
    smp = SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER, radius_mm=300.0, displace_y_mm=disp_y_mm)
    bkg = ChebyshevBackground([200.0, -40.0, 10.0], 4.0, 36.0)
    y = calculate_pattern(x, [PhaseContribution(_ceo2(a), scale=1.0)], inst, smp, bkg).y_calc
    peaks = y - bkg(x)
    y = bkg(x) + peaks * (peak_counts / peaks.max())
    y = np.random.default_rng(seed).poisson(y).astype(float)
    return PowderData(x, y, name=f"sim_a{a:.4f}")


def test_format_with_esd() -> None:
    assert format_with_esd(5.41134, 0.00012) == "5.41134(12)"
    assert format_with_esd(5.41134, 0.0009) == "5.4113(9)"
    assert format_with_esd(158.43, 0.012, 3) == "158.430(12)"
    assert format_with_esd(90.0, None, 3) == "90.000"
    assert format_with_esd(10.2, 1.5) == "10.2(15)"
    assert format_with_esd(4.0, 0.0001) == "4.00000(10)"


def test_recovers_lattice_from_wrong_initial_cell() -> None:
    """初期値 5.40 Å(0.2% ずれ)から 1e-4 Å 以内で戻る。校正済みテンプレート(位置固定)。"""
    data = _simulate(A_TRUE)
    smp = SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER, radius_mm=300.0)
    msgs: list[str] = []
    res = refine_lattice(
        data, [_ceo2(5.40)], _instrument(), smp, names=["CeO2"], position="none",
        widths="sample", progress=msgs.append,
    )  # fmt: skip
    assert res.ok, res.message
    c = res.cells[0]
    assert c.phase == "CeO2" and c.n_reflections > 15
    assert abs(c.values["a"] - A_TRUE) < 1e-4, c.text()
    assert c.esds["a"] is not None and 0 < c.esds["a"] < 1e-4
    assert c.esds["b"] == c.esds["a"]  # 立方晶の拘束
    expect_v = 3 * c.values["a"] ** 2 * c.esds["a"]
    assert c.volume_esd is not None and abs(c.volume_esd - expect_v) < 1e-6 * expect_v
    assert res.chi2 < 2.0 and res.position == {}
    assert "格子定数とピーク位置" in "".join(msgs) and "CeO2:" in msgs[-1]
    assert res.project is not None and res.project.phases["CeO2"].le_bail
    # 抽出強度が 0 に落ちて戻れなくなった反射が無い((533) が消えて χ² 2.4 になっていた)
    assert min(res.project.phases["CeO2"].f2_tables[0].values()) > 0.0
    # 試料の広がりはテンプレートより小さくならない
    inst_fit = res.project.histograms[0].instrument
    assert isinstance(inst_fit, CWInstrument) and inst_fit.x >= 0.003 and inst_fit.y >= 0.002


def test_distance_error_is_absorbed_by_disp_y() -> None:
    """ビーム方向に 0.1 mm ずれたデータ: 位置を固定すると a が 3e-4 ずれ、disp_y を動かすと戻る。"""
    data = _simulate(A_TRUE, disp_y_mm=0.1, seed=3)
    smp = SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER, radius_mm=300.0)
    fixed = refine_lattice(data, [_ceo2(5.41)], _instrument(), smp, position="none")
    moved = refine_lattice(data, [_ceo2(5.41)], _instrument(), smp, position="distance")
    assert fixed.ok and moved.ok
    a_fixed = fixed.cells[0].values["a"]
    a_moved = moved.cells[0].values["a"]
    assert abs(a_fixed - A_TRUE) > 2e-4  # 距離の誤差は格子定数に化ける(Δa/a ≈ Δ/R)
    assert abs(a_moved - A_TRUE) < 1e-4
    ((dy, dy_esd),) = moved.position.values()
    assert abs(dy - 0.1) < 0.02 and dy_esd is not None
    assert any("相関" in w for w in moved.warnings)  # 距離と格子定数の相関を知らせる


def test_batch_to_csv(tmp_path: Path) -> None:
    paths = []
    a_values = [5.4100, 5.4113, 5.4126]
    for i, a in enumerate(a_values):
        d = _simulate(a, seed=10 + i)
        p = tmp_path / f"map_{i}.xy"
        np.savetxt(p, np.column_stack([d.x, d.y]))
        paths.append(p)
    smp = SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER, radius_mm=300.0)
    batch = refine_lattice_batch(
        paths, [_ceo2(5.41)], _instrument(), smp, position="none", names=["CeO2"]
    )
    assert isinstance(batch, LatticeBatch) and len(batch.results) == 3
    assert all(r.ok for r in batch.results)
    got = [r.cells[0].values["a"] for r in batch.results]
    assert np.allclose(got, a_values, atol=1e-4)
    assert all(r.project is None for r in batch.results)
    out = batch.to_csv(tmp_path / "lattice.csv")
    lines = out.read_text(encoding="utf-8-sig").splitlines()
    assert lines[0].startswith("name,ok,Rwp%,chi2,n_points,CeO2:a,esd(CeO2:a),")
    assert "CeO2:V" in lines[0] and len(lines) == 4
    assert "map_1" in lines[2] and float(lines[2].split(",")[5]) == pytest.approx(5.4113, abs=1e-4)
    assert "Rwp" in batch.summary()


def test_wavelength_override_replaces_instrument_wavelength() -> None:
    """0.6 Å で測ったデータを 0.5 Å のプリセットのまま渡しても、wavelength=0.6 で正しい a が出る。

    放射光はビームタイムごとに波長が違うのに、一括処理のダイアログに波長を変える欄が無かった
    (2026-10-19 の報告)。
    """
    data = _simulate(A_TRUE, seed=5, lam=0.6)
    smp = SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER, radius_mm=300.0)
    res = refine_lattice(data, [_ceo2(5.41)], _instrument(), smp, position="none", wavelength=0.6)
    assert res.ok, res.message
    assert abs(res.cells[0].values["a"] - A_TRUE) < 1e-4, res.summary()
    assert res.project is not None
    rad = res.project.histograms[0].instrument.radiation
    assert rad.wavelength == 0.6 and rad.wavelength2 is None and rad.is_xray
    # 単一波長になる(Kα2 は外れる)。中性子は中性子のまま。元の装置は変えない
    cu = CWInstrument(Radiation.characteristic("Cu"), w=0.01)
    cu2 = with_wavelength(cu, 0.4138)
    assert cu2.radiation.wavelength == 0.4138 and cu2.radiation.wavelength2 is None
    assert cu2.w == 0.01 and cu.radiation.wavelength2 is not None
    n = with_wavelength(CWInstrument(Radiation.neutron(1.8)), 1.5)
    assert n.radiation.is_neutron and n.radiation.wavelength == 1.5
    with pytest.raises(ValueError):
        with_wavelength(cu, 0.0)


def test_failure_is_reported_not_raised(tmp_path: Path) -> None:
    bad = tmp_path / "missing.xy"
    res = refine_lattice(bad, [_ceo2(5.41)], _instrument())
    assert not res.ok and "missing" in res.message
    assert "失敗" in res.summary()


def test_recipe_position_and_width_choices() -> None:
    r = le_bail_recipe("h0", position="distance", widths="instrument",
                       geometry=GeometryKind.DEBYE_SCHERRER)  # fmt: skip
    names = [s.name for s in r.steps]
    assert names == [
        "ピーク幅の初期値をデータに合わせる",  # レビュー 2026-12-12 RA-5
        "格子定数の初期値を振る",
        "背景",
        "格子定数とピーク位置",
        "ピーク幅 W",
        "ピーク幅 U, V, X, Y",
        "Kα2 なしを試す",  # 実データでの確認 2026-12-12(Kα1 だけの pdCIF)
        "非対称(放射光)",  # 放射光のヒストグラムだけ(filter)。RA-5
        "最終(全パラメータ)",
    ]

    def step(rec: object, name: str):  # type: ignore[no-untyped-def]
        return next(s for s in rec.steps if s.name == name)  # type: ignore[attr-defined]

    assert "h0:sample:disp_y" in step(r, "格子定数とピーク位置").patterns
    r2 = le_bail_recipe("h0", position="distance", geometry=GeometryKind.BRAGG_BRENTANO)
    assert "h0:sample:displacement" in step(r2, "格子定数とピーク位置").patterns
    r3 = le_bail_recipe("h0", position="distance", is_tof=True, widths="none")
    # TOF には幅の初期値合わせと非対称の段は無い
    assert "h0:inst:zero" in step(r3, "格子定数とピーク位置").patterns and len(r3.steps) == 4
    # 装置のプロファイルに手を入れる段(幅の初期値合わせ、非対称)は「装置の幅も動かす」のときだけ
    for mode in ("none", "sample"):
        kinds = [s.kind for s in le_bail_recipe("h0", widths=mode).steps]  # type: ignore[arg-type]
        names = [s.name for s in le_bail_recipe("h0", widths=mode).steps]  # type: ignore[arg-type]
        assert "width_start" not in kinds and "非対称(放射光)" not in names


def test_fixed_instrument_widths_are_not_rescaled() -> None:
    """「動かさない」「試料の広がりだけ」では、校正した装置の幅(U, V, W)を書き換えない。

    以前はどのモードでも「ピーク幅の初期値をデータに合わせる」段が入り、鋭い装置テンプレートで
    幅の広い試料を読むと W が 6 倍になって返った(試料の広がりが装置のガウス幅に吸われた)。
    """
    template = _instrument()
    broad = _instrument()
    broad.y = 0.12  # 試料の広がり(ローレンツ)で幅が 3 倍ほどになったデータ
    x = np.arange(4.0, 36.0, 0.01)
    smp = SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER, radius_mm=300.0)
    bkg = ChebyshevBackground([200.0, -40.0, 10.0], 4.0, 36.0)
    y = calculate_pattern(x, [PhaseContribution(_ceo2(A_TRUE), scale=1.0)], broad, smp, bkg).y_calc
    peaks = y - bkg(x)
    y = np.random.default_rng(1).poisson(bkg(x) + peaks * (2e4 / peaks.max())).astype(float)
    data = PowderData(x, y, name="broad")
    for mode in ("none", "sample"):
        res = refine_lattice(
            data,
            [_ceo2(5.411)],
            _instrument(),
            smp,
            position="none",
            widths=mode,  # type: ignore[arg-type]
        )
        assert res.ok and res.project is not None
        inst = res.project.histograms[0].instrument
        assert isinstance(inst, CWInstrument)
        assert (inst.u, inst.v, inst.w) == (template.u, template.v, template.w)
        hint = [w for w in res.warnings if "観測のピークは計算より広い" in w]
        if mode == "none":
            assert (inst.x, inst.y) == (template.x, template.y) and hint
        else:
            assert inst.y > 2 * template.y and not hint  # 広がりは Y が拾う
            assert not any("検出されませんでした" in w for w in res.warnings)


@pytest.mark.slow
def test_real_synchrotron_nac(data_dir: Path) -> None:
    """11-BM の NAC(λ 0.4139 Å)を 1〜20° だけで Le Bail: a ≈ 10.25 Å。"""
    from kaisetsu.io import read_powder_data

    data = read_powder_data(data_dir / "nac" / "11BM_NAC.fxye")
    inst = CWInstrument.from_instrument_file(data_dir / "nac" / "11bm_gsas.prm")
    smp = SampleGeometry(kind=GeometryKind.DEBYE_SCHERRER, radius_mm=1000.0)
    res = refine_lattice(
        data, [data_dir / "nac" / "NAC.cif"], inst, smp, x_min=1.0, x_max=20.0,
        position="zero", widths="instrument",
    )  # fmt: skip
    assert res.ok, res.message
    a = res.cells[0].values["a"]
    assert abs(a - 10.25) < 0.01, res.summary()
    assert res.rwp < 0.15  # 装置の幅も動かして 13.3%(.prm の幅のままだと 21%)
