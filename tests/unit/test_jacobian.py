"""半解析ヤコビアンが数値微分と一致し、精密化結果が変わらず速くなることを確認する。"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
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
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.refine import jacobian as jacobian_module
from kaisetsu.refine.jacobian import classify, project_jacobian
from kaisetsu.refine.project import Project as ProjectClass

FloatArray = npt.NDArray[np.float64]


def _project() -> Project:
    st = Structure(
        Lattice.tetragonal(4.594, 2.959),
        SpaceGroup.from_symbol("P42/mnm"),
        [
            AtomSite("Ti", "Ti", [0, 0, 0], u_iso=0.006),
            AtomSite("O", "O", [0.305, 0.305, 0], u_iso=0.008, occupancy=0.95),
        ],
        name="rutile",
    )
    inst = CWInstrument(
        Radiation.characteristic("Cu"), zero=0.02, u=0.004, v=-0.003, w=0.004, x=0.02, y=0.01,
        s_l=0.015, h_l=0.015, polarization=0.7,
    )  # fmt: skip
    x = np.arange(20.0, 100.0, 0.02)
    bkg = ChebyshevBackground([100.0, -20.0, 5.0, 0.0], 20.0, 100.0)
    truth = calculate_pattern(
        x, [PhaseContribution(st, scale=30.0, march_dollase_r=0.9)], inst, SampleGeometry(), bkg
    )
    rng = np.random.default_rng(5)
    y = rng.poisson(truth.y_calc).astype(float)
    proj = Project("jac")
    proj.add_phase(st.copy(), name="rutile")
    proj.add_histogram(PowderData(x, y), inst, SampleGeometry(), n_background=4)
    proj.phase_contribution(0, "rutile").scale = 28.0
    proj.phase_contribution(0, "rutile").march_dollase_r = 0.92
    proj.build_parameters()
    return proj


def test_classify() -> None:
    proj = _project()
    ps = proj.params
    assert classify(proj, ps["h0:bkg:1"])[0] == "bkg"
    assert classify(proj, ps["h0:rutile:scale"])[0] == "scale"
    assert classify(proj, ps["rutile:O:x"])[0] == "intensity"
    assert classify(proj, ps["rutile:O:occ"])[0] == "intensity"
    assert classify(proj, ps["rutile:Ti:uiso"])[0] == "intensity"
    assert classify(proj, ps["h0:rutile:md_r"])[0] == "po"
    assert classify(proj, ps["rutile:cell:a"])[0] == "other"
    assert classify(proj, ps["h0:inst:w"])[0] == "other"


@pytest.fixture
def whole_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """ピークの計算の窓を全範囲にする。

    パラメータを動かすと窓の端も動き、端の点が出入りする。そのぶん、パターン全体の差分には雑音が
    入る(幅の列で 2〜30%)。窓を固定すれば、差分と式の微分を細かく比べられる。
    """
    real = calculator.peak_windows

    def whole(x: FloatArray, peaks: Any, instrument: Any, *args: Any) -> Any:
        start, _stop, width = real(x, peaks, instrument, *args)
        use = np.isfinite(peaks.position) & (peaks.intensity > 0.0)
        return np.zeros_like(start), np.where(use, len(x), 0), width

    monkeypatch.setattr(calculator, "peak_windows", whole)
    monkeypatch.setattr(jacobian_module, "peak_windows", whole)


def _difference(proj: Project, name: str) -> FloatArray:
    """残差全体の 5 点の中心差分(上下限から離れたパラメータ)。"""
    p = proj.params[name]
    v0, h = p.value, p.step
    assert p.min + 2 * h < v0 < p.max - 2 * h, name
    r = {}
    for k in (-2, -1, 1, 2):
        jacobian_module._set_value(proj, p, v0 + k * h)
        r[k] = proj.residuals()
    jacobian_module._set_value(proj, p, v0)
    proj.residuals()
    return np.asarray((8.0 * (r[1] - r[-1]) - (r[2] - r[-2])) / (12.0 * h))


def _hold_reflections(proj: Project) -> None:
    """計算する反射の下限 d_min を、反射の無い隙間に置く。

    格子を動かしたときに一覧の端の反射が出入りすると、差分にその分の段差が入る。置いてあれば何も
    しない。
    """
    if all(h.d_min is not None for h in proj.histograms):
        return
    proj.residuals()
    for h in proj.histograms:
        assert h.result is not None
        d = np.sort(np.concatenate([t.d for t in h.result.peaks]))
        k = int(np.flatnonzero(d[1:] / d[:-1] > 1.002)[0])
        h.d_min = float(0.5 * (d[k] + d[k + 1]))


def _check_columns(proj: Project, tol: float = 1e-4) -> dict[str, float]:
    """自由な変数の全部の列を差分と比べる。変数の名前 → 相対の違い(L2)。"""
    _hold_reflections(proj)
    base = proj.residuals()
    jac = proj.jacobian(base)
    errors = {}
    for col, name in enumerate(proj.params.free_names()):
        num = _difference(proj, name)
        norm = float(np.linalg.norm(num))
        assert norm > 0.0, name
        errors[name] = float(np.linalg.norm(jac[:, col] - num)) / norm
    bad = {n: e for n, e in errors.items() if e >= tol}
    assert not bad, bad
    return errors


def _second_phase() -> Structure:
    return Structure(
        Lattice.cubic(5.43), SpaceGroup.from_symbol("F d -3 m:1"),
        [AtomSite("Si", "Si", [0, 0, 0], u_iso=0.006)], name="Si",
    )  # fmt: skip


def _hexagonal_phase() -> Structure:
    return Structure(
        Lattice.hexagonal(3.25, 5.21), SpaceGroup.from_symbol("P 63 m c"),
        [
            AtomSite("Zn", "Zn", [1 / 3, 2 / 3, 0.0],
                     u_aniso=np.array([0.007, 0.007, 0.009, 0.0035, 0.0, 0.0])),
            AtomSite("O", "O", [1 / 3, 2 / 3, 0.382], u_iso=0.006),
        ],
        name="ZnO",
    )  # fmt: skip


def _data(x_max: float = 110.0) -> PowderData:
    x = np.arange(18.0, x_max, 0.04)
    return PowderData(x, np.random.default_rng(3).poisson(300.0, len(x)).astype(float))


def _flat_plate() -> Project:
    """平板、Cu Kα1 + Kα2、2 相、ハンプつき。"""
    proj = Project("plate")
    st = _project().phases["rutile"].structure
    proj.add_phase(st, name="rutile")
    proj.add_phase(_second_phase(), name="Si")
    inst = CWInstrument(
        Radiation.characteristic("Cu"), zero=0.02, u=0.02, v=-0.01, w=0.02, p=0.001, x=0.05,
        y=0.04, z=0.01, s_l=0.015, h_l=0.015, polarization=0.7,
    )  # fmt: skip
    smp = SampleGeometry(displacement_mm=0.05, transparency_mm=0.02, roughness_a=0.8)
    proj.add_histogram(_data(), inst, smp, n_background=3)
    proj.add_hump(0, 30.0, 12.0, 60.0)
    for name, scale in (("rutile", 20.0), ("Si", 8.0)):
        pc = proj.phase_contribution(0, name)
        pc.scale, pc.size_um, pc.strain_e6, pc.extinction = scale, 0.15, 400.0, 0.2
    proj.phase_contribution(0, "rutile").march_dollase_r = 0.85
    proj.build_parameters()
    proj.vary(
        "h0:bkg:*", "h0:hump0:*", "h0:inst:*", "h0:sample:displacement", "h0:sample:transparency",
        "h0:sample:rough_*", "h0:*:scale", "h0:*:size", "h0:*:strain", "h0:*:ext",
        "h0:rutile:md_r", "*:cell:a", "rutile:cell:c", "rutile:O:x", "rutile:O:occ",
        "rutile:*:uiso", "Si:Si:uiso",
    )  # fmt: skip
    return proj


def _capillary() -> Project:
    """キャピラリ、Kα2 と Kβ、S/L ≠ H/L、一軸のサイズ、異方的歪み、球面調和関数の集合組織。"""
    proj = Project("capillary")
    proj.add_phase(_hexagonal_phase(), name="ZnO")
    rad = dataclasses.replace(
        Radiation.characteristic("Cu"), wavelength3=1.39222, ratio3=0.02
    )  # Kβ の漏れ
    inst = CWInstrument(
        rad, zero=-0.01, u=0.01, v=-0.004, w=0.02, x=0.03, y=0.05, s_l=0.02, h_l=0.008,
        polarization=0.5,
    )  # fmt: skip
    smp = SampleGeometry(
        GeometryKind.DEBYE_SCHERRER, mu_r=0.9, displace_x_mm=0.04, displace_y_mm=-0.03
    )
    proj.add_histogram(_data(), inst, smp, n_background=3)
    pc = proj.phase_contribution(0, "ZnO")
    pc.scale, pc.size_um, pc.size_lorentz_fraction = 15.0, 0.12, 0.8
    proj.build_parameters()
    proj.enable_uniaxial_size(0, "ZnO", (0, 0, 1))
    proj.enable_stephens(0, "ZnO")
    proj.enable_texture(0, "ZnO", 4)
    for name, value in (
        ("h0:ZnO:size_ax", 0.07), ("h0:ZnO:strain", 300.0), ("h0:ZnO:sh2_1", 0.2),
        ("h0:ZnO:sh4_1", -0.1),
    ):  # fmt: skip
        proj.params[name].value = value
    for p in proj.params:
        if p.name.startswith("h0:ZnO:S") and p.tie is None and not p.locked:
            p.value, p.step = 40.0, 0.1
    proj.params.evaluate_ties()
    proj.params.apply_all()
    proj.vary(
        "h0:inst:zero", "h0:inst:w", "h0:inst:x", "h0:inst:sh_l", "h0:inst:kb_ratio",
        "h0:sample:mu_r", "h0:sample:disp_x", "h0:sample:disp_y", "h0:ZnO:scale", "h0:ZnO:size",
        "h0:ZnO:size_ax", "h0:ZnO:S*", "h0:ZnO:sh*", "ZnO:cell:*", "ZnO:O:z", "ZnO:Zn:u*",
    )  # fmt: skip
    return proj


def _two_histograms() -> Project:
    """同じ相を X 線と中性子で。片方の装置の列は、もう片方の行が 0 になる。"""
    proj = Project("joint")
    proj.add_phase(_hexagonal_phase(), name="ZnO")
    for rad in (Radiation.characteristic("Cu"), Radiation.neutron(1.54)):
        inst = CWInstrument(rad, w=0.04, x=0.03, y=0.02, s_l=0.01, h_l=0.01)
        proj.add_histogram(_data(), inst, SampleGeometry(GeometryKind.DEBYE_SCHERRER))
        proj.phase_contribution(len(proj.histograms) - 1, "ZnO").scale = 10.0
    proj.build_parameters()
    proj.vary("h*:inst:zero", "h*:inst:w", "h1:inst:sh_l", "ZnO:cell:*", "ZnO:O:z", "ZnO:O:uiso")
    return proj


@pytest.mark.usefixtures("whole_windows")
@pytest.mark.parametrize("make", [_flat_plate, _capillary, _two_histograms])
@pytest.mark.parametrize("kalpha2", ["exact", "gsas"])
def test_every_column_matches_finite_differences(make: Callable[[], Project], kalpha2: str) -> None:
    proj = make()
    for h in proj.histograms:
        h.kalpha2_mode = kalpha2
    errors = _check_columns(proj)
    # 幅の列は、窓の雑音が無ければ差分と 1e-5 まで合う
    widths = [e for n, e in errors.items() if n.endswith((":w", ":x", ":u", ":strain"))]
    assert widths and max(widths) < 1e-5


@pytest.mark.usefixtures("whole_windows")
@pytest.mark.parametrize(
    "names", [("rutile:cell:a",), ("Si:cell:a", "rutile:cell:c"), ("h0:inst:zero",)]
)
def test_columns_do_not_depend_on_the_other_variables(names: tuple[str, ...]) -> None:
    """少しの変数だけを動かすときも、全部を動かすときと同じ列になること。

    格子による |F|² の微分は、原子の変数が無いときも、格子を動かす前の点で求める。
    """
    proj = _flat_plate()
    everything = proj.params.free_names()
    _hold_reflections(proj)
    whole = proj.jacobian(proj.residuals())
    proj.fix("*")
    proj.vary(*names)
    few = _check_columns(proj)
    assert set(few) == set(names)
    jac = proj.jacobian(proj.residuals())
    for col, name in enumerate(proj.params.free_names()):
        a, b = jac[:, col], whole[:, everything.index(name)]
        assert np.linalg.norm(a - b) < 1e-9 * np.linalg.norm(b), name


@pytest.mark.usefixtures("whole_windows")
def test_columns_of_tied_parameters_match_finite_differences() -> None:
    """拘束の連鎖(立方晶の a → b, c、別の相の格子、占有率と格子)も入ること。"""
    proj = _flat_plate()
    proj.fix("*")
    proj.tie("Si:cell:a", "rutile:cell:a", 1.18)
    proj.tie("Si:Si:uiso", "rutile:O:uiso", 0.5, 0.002)
    proj.tie("h0:inst:y", "h0:inst:x", 0.4, 0.01)
    proj.vary("rutile:cell:a", "rutile:O:uiso", "h0:inst:x", "rutile:O:x")
    _check_columns(proj)


@pytest.mark.usefixtures("whole_windows")
def test_le_bail_columns() -> None:
    """Le Bail の相: 強度の表は動かず、格子と幅は動く。原子の列は厳密に 0。"""
    proj = _flat_plate()
    proj.start_le_bail("rutile", update=False)
    proj.fix("*")
    proj.vary("rutile:cell:*", "h0:inst:w", "h0:rutile:size", "h0:rutile:md_r")
    _check_columns(proj)
    proj.vary("rutile:O:x")
    jac = proj.jacobian(proj.residuals())
    assert not jac[:, proj.params.free_names().index("rutile:O:x")].any()


def test_width_columns_have_no_window_noise() -> None:
    """普通の窓のままでも、幅の列が窓を固定した差分に近いこと。

    以前はパターン全体の差分で求めていて、窓の端の点の出入りが幅の列に 2〜30% の雑音になり、幅の
    標準不確かさが数 % 小さく出ていた。
    """
    proj = _project()
    proj.vary("h0:inst:w", "h0:inst:x")
    jac = proj.jacobian(proj.residuals())
    coarse = _difference(proj, "h0:inst:w")
    with pytest.MonkeyPatch.context() as mp:
        real = calculator.peak_windows
        base = [
            real(proj.histograms[0].data.x, c, proj.histograms[0].instrument)
            for c in jacobian_module._PeakModel(
                proj, 0, jacobian_module._StructureDerivatives(proj), ()
            ).base[0].components
        ]  # fmt: skip
        order = iter(base * 40)
        mp.setattr(calculator, "peak_windows", lambda *_a, **_k: next(order))
        fine = _difference(proj, "h0:inst:w")
    norm = np.linalg.norm(fine)
    assert np.linalg.norm(jac[:, 0] - fine) / norm < 1e-4
    assert np.linalg.norm(coarse - fine) / norm > 0.05


def test_no_pattern_is_recalculated(monkeypatch: pytest.MonkeyPatch) -> None:
    """格子・幅・位置の列を、パターンを計算し直さずに求めること。終わったら元の状態に戻ること。"""
    proj = _flat_plate()
    proj.histograms[0].instrument.s_l = 0.021  # type: ignore[union-attr]
    proj.params["h0:inst:sh_l"].value = 0.036
    base = proj.residuals()
    kept = proj.histograms[0].result
    before = {p.name: p.value for p in proj.params}
    inst = dataclasses.replace(proj.histograms[0].instrument)

    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("パターンを計算し直した")

    with monkeypatch.context() as m:
        m.setattr(ProjectClass, "_calculate_raw", refuse)
        jac = proj.jacobian(base)
    assert np.isfinite(jac).all() and np.all(np.linalg.norm(jac, axis=0) > 0)
    assert proj.histograms[0].result is kept
    assert {p.name: p.value for p in proj.params} == before
    assert proj.histograms[0].instrument == inst  # S/L と H/L の内訳もビットまで
    assert proj.residuals().tobytes() == base.tobytes()


def test_widths_leave_zero() -> None:
    """X = Y = 0 と U = V = W = 0(幅の下限の中)から始めても、幅の列が 0 にならないこと。

    下限(1e-5°)より細かい刻みで動かすと、何も変わらないように見える。
    """
    proj = _project()
    for name in ("u", "v", "w", "x", "y"):
        proj.params[f"h0:inst:{name}"].value = 0.0
    proj.params.apply_all()
    proj.vary("h0:inst:w", "h0:inst:x", "h0:inst:y")
    jac = proj.jacobian(proj.residuals())
    assert np.all(np.linalg.norm(jac, axis=0) > 0)
    # 効かない変数(平板のキャピラリ用の補正)の列は、厳密に 0 のまま
    proj.vary("h0:sample:disp_x", "h0:sample:mu_r")
    jac = proj.jacobian(proj.residuals())
    names = proj.params.free_names()
    for name in ("h0:sample:disp_x", "h0:sample:mu_r"):
        assert not jac[:, names.index(name)].any()


@pytest.mark.parametrize("case", ["SH/L = 0", "SH/L ≈ 0", "スケール 0", "GSAS の積分"])
def test_columns_that_need_recalculation(case: str) -> None:
    """今の点の形の微分では表せない列は、パターン全体の前進差分のまま。

    SH/L ≈ 0: 下限の 0 から始めた最小二乗は 1e-10 ほどの値を試す。そこでの正確な微分はほぼ 0 で、
    SH/L が 0 の近くから動き出せなくなる(実測の Ho2BaNiO5 で、格子定数が 0.13% ずれた所に収束した)。
    """
    proj = _project()
    name, value = {
        "SH/L = 0": ("h0:inst:sh_l", 0.0),
        "SH/L ≈ 0": ("h0:inst:sh_l", 1e-10),
        "スケール 0": ("h0:rutile:scale", 0.0),
    }.get(case, ("h0:inst:zero", 0.02))
    if case == "GSAS の積分":
        proj.histograms[0].fcj_method = "gsas"
    else:
        proj.params[name].value = value
        proj.params.apply_all()
    proj.vary("h0:inst:w", name)
    base = proj.residuals()
    jac = proj.jacobian(base)
    p = proj.params[name]
    v0 = p.value
    jacobian_module._set_value(proj, p, v0 + p.step)
    moved = proj.residuals()
    jacobian_module._set_value(proj, p, v0)
    col = proj.params.free_names().index(name)
    expected = (moved - base) / p.step
    assert np.linalg.norm(expected) > 0
    assert np.allclose(jac[:, col], expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max())


def _nearly_orthorhombic(beta: float) -> Structure:
    """斜方晶に近い単斜晶(P2₁/n の二重ペロブスカイト)。"""
    return Structure(
        Lattice(5.45, 5.52, 7.70, 90.0, beta, 90.0),
        SpaceGroup.from_symbol("P 1 21/n 1"),
        [
            AtomSite("La", "La", [0.99, 0.03, 0.25], u_iso=0.006),
            AtomSite("Ni", "Ni", [0.5, 0, 0], u_iso=0.004),
            AtomSite("Mn", "Mn", [0, 0.5, 0], u_iso=0.004),
            AtomSite("O1", "O", [0.07, 0.49, 0.25], u_iso=0.008),
            AtomSite("O2", "O", [0.73, 0.29, 0.035], u_iso=0.008),
            AtomSite("O3", "O", [0.22, 0.20, 0.965], u_iso=0.008),
        ],
        name="P",
    )


def test_a_monoclinic_angle_leaves_90_degrees_on_the_right_side() -> None:
    """斜方晶に近い単斜晶の β を 90° ちょうどから動かしても、鏡に映した側(180° − β)へ落ちない。

    90° では hkl と hk−l のずれが打ち消し合い、正確な微分がほぼ 0 になる。残りの向きのまま進むと、
    原子の座標を合わせ直して、鏡の側でもほとんど同じ Rwp で収束する。
    """
    inst = CWInstrument(
        Radiation.characteristic("Cu"), u=0.006, v=-0.004, w=0.006, x=0.05, y=0.05, s_l=0.02,
        h_l=0.02, polarization=0.7,
    )  # fmt: skip
    x = np.arange(20.0, 90.0, 0.03)
    calc = calculate_pattern(x, [PhaseContribution(_nearly_orthorhombic(90.2))], inst).y_calc
    scale = 10000.0 / float(calc.max())
    for seed in range(3):
        y = np.random.default_rng(seed).poisson(scale * calc + 100.0).astype(float)
        proj = Project("mono")
        proj.add_phase(_nearly_orthorhombic(90.0), name="P")
        proj.add_histogram(PowderData(x, y), inst, SampleGeometry(), n_background=2)
        proj.phase_contribution(0, "P").scale = scale
        proj.build_parameters()
        proj.vary("h0:bkg:*", "h0:P:scale", "P:cell:*")
        if seed == 0:
            # 列は、刻みの分だけ離れた点を見る差分。長さが 0 でない
            base = proj.residuals()
            p = proj.params["P:cell:beta"]
            col = proj.jacobian(base)[:, proj.params.free_names().index(p.name)]
            jacobian_module._set_value(proj, p, 90.0 + p.step)
            expected = (proj.residuals() - base) / p.step
            jacobian_module._set_value(proj, p, 90.0)
            assert np.linalg.norm(expected) > 0.1
            assert np.allclose(col, expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max())
            proj.invalidate_results()
        proj.refine(max_cycles=20)
        assert proj.params["P:cell:beta"].value == pytest.approx(90.2, abs=0.01)


def test_kbeta_ratio_can_start_from_zero() -> None:
    """強度比 0 の Kβ は波長の成分に入らないので、動かすと成分が増える。例外にしない。"""
    truth = _project()
    h = truth.histograms[0]
    assert isinstance(h.instrument, CWInstrument)
    h.instrument.radiation = Radiation.characteristic("Cu", kbeta=True, ratio3=0.02)
    truth.build_parameters()
    calc = truth.calculate(0).y_calc
    h.data.y[:] = np.random.default_rng(1).poisson(calc).astype(float)
    truth.params["h0:inst:kb_ratio"].value = 0.0
    truth.params.apply_all()
    truth.invalidate_results()
    truth.vary("h0:bkg:*", "h0:rutile:scale", "rutile:cell:a", "h0:inst:kb_ratio")
    truth.refine(max_cycles=15)
    assert truth.params["h0:inst:kb_ratio"].value == pytest.approx(0.02, abs=0.002)


def test_width_penalty_rows() -> None:
    """幅の罰則の行(残差のデータの行の後ろ)も、形の微分の列に入ること。"""
    proj = _project()
    proj.penalize_negative_widths = True
    proj.params["h0:inst:w"].value = -0.002
    proj.params.apply_all()
    proj.vary("h0:inst:w", "h0:inst:u", "rutile:cell:a")
    base = proj.residuals_with_penalty()
    jac = proj.jacobian(base, with_penalty=True)
    n = proj.n_fit_points()
    assert base[n:].any() and jac.shape[0] == len(base)
    for col, name in enumerate(proj.params.free_names()):
        p = proj.params[name]
        v0 = p.value
        jacobian_module._set_value(proj, p, v0 + p.step)
        moved = proj.width_penalty()
        jacobian_module._set_value(proj, p, v0)
        assert np.allclose(jac[n:, col], (moved - base[n:]) / p.step, rtol=1e-6, atol=1e-6)


def test_numerical_column_does_not_pollute_following_analytic_columns() -> None:
    """数値微分の列(格子定数・ゼロ点)の後の解析列が、摂動後の result で作られていないこと。

    レビュー 2026-10-17 精密化 #8: 数値微分の列が h.result を摂動後のまま残し、その後の構造・
    スケール・選択配向の解析列が 2.6e-3 ずれていた(esd と相関が 0.3% ずれる)。数値微分の列を
    外して作った解析列と一致し(汚染が無ければ同じ式・同じ result)、スケールと構造の列は中心差分と
    1e-5 以内で一致すること(md_r の解析列は配向因子の前進差分なので 1e-3 級の差は仕様)。
    """
    proj = _project()
    # 自由パラメータの順は 相(格子 → サイト)→ ヒストグラム(装置 → スケール → md_r)なので、
    # 格子定数の列が構造の列の前に、ゼロ点の列がスケールと md_r の列の前に来る
    proj.vary(
        "rutile:cell:a", "rutile:O:x", "rutile:*:uiso", "h0:inst:zero", "h0:rutile:scale",
        "h0:rutile:md_r",
    )  # fmt: skip
    ps = proj.params
    names = ps.free_names()
    assert names.index("rutile:cell:a") < names.index("rutile:O:x")
    assert names.index("h0:inst:zero") < names.index("h0:rutile:scale")
    base = proj.residuals()
    j_an = project_jacobian(proj, base)
    x0 = ps.vector()
    analytic = [n for n in names if classify(proj, ps[n])[0] != "other"]
    proj.fix("rutile:cell:a", "h0:inst:zero")
    assert ps.free_names() == analytic
    j_clean = project_jacobian(proj, proj.residuals())
    for k, name in enumerate(analytic):
        col = names.index(name)
        scale = max(float(np.max(np.abs(j_clean[:, k]))), 1e-300)
        err = float(np.max(np.abs(j_an[:, col] - j_clean[:, k]))) / scale
        assert err < 1e-9, (name, err)
    proj.vary("rutile:cell:a", "h0:inst:zero")
    ps.set_vector(x0)
    for col, name in enumerate(names):
        if classify(proj, ps[name])[0] not in ("scale", "intensity"):
            continue
        h = ps[name].step
        xp, xm = x0.copy(), x0.copy()
        xp[col] += h
        xm[col] -= h
        ps.set_vector(xp)
        rp = proj.residuals()
        ps.set_vector(xm)
        rm = proj.residuals()
        ps.set_vector(x0)
        central = (rp - rm) / (2.0 * h)
        err = float(np.linalg.norm(j_an[:, col] - central)) / max(
            float(np.linalg.norm(central)), 1e-300
        )
        assert err < 1e-5, (name, err)
    proj.residuals()
    assert np.allclose(proj.residuals(), base)


#: 立方晶の (x, x, x) にある原子。1 つの変数が 3 つの座標を動かす
_ON_THE_DIAGONAL = """
import hashlib
import numpy as np
from kaisetsu.api import *
st = Structure(
    Lattice.cubic(8.08), SpaceGroup.from_symbol("F d -3 m:2"),
    [AtomSite("Mg", "Mg", [0.125, 0.125, 0.125], u_iso=0.005),
     AtomSite("Al", "Al", [0.5, 0.5, 0.5], u_iso=0.004),
     AtomSite("O", "O", [0.2627, 0.2627, 0.2627], u_iso=0.006)], name="spinel")
x = np.arange(15.0, 120.0, 0.05)
p = Project("p")
p.add_phase(st, name="S")
p.add_histogram(PowderData(x, 100.0 + 10.0 * np.sin(x)),
                CWInstrument(Radiation.characteristic("Cu"), w=0.01, s_l=0.01, h_l=0.01),
                SampleGeometry(), n_background=2)
p.build_parameters()
p.vary("h0:S:scale", "S:O:x", "S:*:uiso", "S:cell:a")
print(hashlib.sha256(p.jacobian(p.residuals()).tobytes()).hexdigest())
"""


def test_jacobian_is_the_same_in_every_process() -> None:
    """文字列の集合を回す順番はプロセスごとに変わる。微分の足し算の順番に使わない。

    以前は座標の微分を集合の順に足していて、最後の桁がプロセスごとに変わった。手順の判断が
    境目にあるデータでは、同じ計算を繰り返すたびに結果が変わった。
    """

    def run(seed: str) -> str:
        env = {**os.environ, "PYTHONHASHSEED": seed, "NUMBA_NUM_THREADS": "1"}
        out = subprocess.run(
            [sys.executable, "-c", _ON_THE_DIAGONAL], env=env, capture_output=True, check=True
        )
        return out.stdout.decode().strip()

    assert len({run(seed) for seed in ("0", "1", "2", "3")}) == 1


def test_refine_results_agree_and_faster() -> None:
    results = {}
    times = {}
    for analytic in (False, True):
        proj = _project()
        proj.vary("h0:bkg:*", "h0:rutile:scale")
        proj.refine(max_cycles=5, analytic_jacobian=analytic)
        proj.vary("rutile:O:x", "rutile:*:uiso", "rutile:O:occ", "h0:rutile:md_r", "rutile:cell:*")
        t = time.perf_counter()
        fit = proj.refine(max_cycles=15, analytic_jacobian=analytic)
        times[analytic] = time.perf_counter() - t
        results[analytic] = (fit, {n: proj.params[n].value for n in proj.params.free_names()})
    fa, va = results[True]
    fn, vn = results[False]
    assert fa.success and fn.success
    for n in va:
        esd = fa.esd[fa.names.index(n)]
        assert abs(va[n] - vn[n]) < max(0.5 * esd, 1e-6), (n, va[n], vn[n], esd)
    assert fa.chi2 == pytest.approx(fn.chi2, rel=0.02)
    # 半解析の方が速い(13 変数中 7 つが構造・PO、4 つが背景、1 つがスケール)
    assert times[True] < times[False]
