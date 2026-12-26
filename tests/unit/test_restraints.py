"""距離・結合角のソフト拘束(`kaisetsu.refine.restraints`)。

距離と角度の計算、候補の一覧、残差とヤコビアン(数値微分と一致)、精密化での効き方(弱い重みでは
データが勝ち、強い重みでは目標に寄る)、回折データと拘束の残差を別々に報告、保存と読み込み、
ピーク幅の罰則との併用、pdCIF。
"""

from __future__ import annotations

import math
from pathlib import Path

import gemmi
import numpy as np
import pytest

from kaisetsu.api import Project
from kaisetsu.io.pdcif_export import write_pdcif
from kaisetsu.io.project import clone_project, load_project, save_project
from kaisetsu.refine.jacobian import _set_value
from kaisetsu.refine.restraints import (
    AtomRef,
    Restraint,
    find_angles,
    find_distances,
    nearest_image,
    restraint_jacobian,
    restraint_residuals,
)
from tests.unit.test_phase_fraction_esd import A0, _fluorite
from tests.unit.test_search import _refined, _synthetic


def _lab6() -> Project:
    """合成 LaB6 を、B の座標 z も動かして精密化したプロジェクト。"""
    proj = _refined(_synthetic())
    proj.vary("L:B:z")
    proj.refine(max_cycles=20)
    return proj


# ---------------------------------------------------------------- 幾何
def test_distances_and_angles_of_fluorite() -> None:
    st = _fluorite(A0)
    bonds = find_distances(st, 2.6)
    # 蛍石: Ca のまわりに F が 8 個、距離 a√3/4。F のまわりに Ca が 4 個
    by_pair = {(a.label, b.label): (d, n) for a, b, d, n in bonds}
    d, n = by_pair[("M1", "F1")]
    assert d == pytest.approx(A0 * math.sqrt(3) / 4, abs=1e-6) and n == 8
    assert by_pair[("F1", "M1")][1] == 4
    assert ("M1", "M1") not in by_pair  # Ca–Ca は a/√2 = 3.86 Å で上限の外
    angles = [(a.label, v.label, c.label, round(ang, 2)) for a, v, c, ang in find_angles(st, 2.6)]
    # F を頂点とする Ca–F–Ca は正四面体角だけ
    assert [t[3] for t in angles if t[1] == "F1" and t[0] == "M1"] == [109.47]
    # Ca を頂点とする F–Ca–F は立方体の頂点どうし: 70.53°、109.47°、180°
    assert sorted(t[3] for t in angles if t[1] == "M1") == [70.53, 109.47, 180.0]


def test_atom_reference_codes_and_nearest_image() -> None:
    st = _fluorite(A0)
    assert AtomRef("F1").code() == "." and AtomRef("F1").text() == "F1"
    ref = AtomRef("F1", 2, (1, 0, -1))
    assert ref.code() == "3_654" and ref.text() == "F1[3_654]"
    assert AtomRef.from_dict(ref.to_dict()) == ref
    near = nearest_image(st, AtomRef("M1"), "F1")
    r = Restraint("distance", "A", (AtomRef("M1"), near), 2.0, 0.02)
    assert r.value(st) == pytest.approx(A0 * math.sqrt(3) / 4, abs=1e-6)
    assert r.label().startswith("M1–F1") and r.unit == "Å"
    assert Restraint.from_dict(r.to_dict()) == r
    # 同じサイトどうしは自分自身を除いたいちばん近い像
    other = nearest_image(st, AtomRef("M1"), "M1")
    ca = Restraint("distance", "A", (AtomRef("M1"), other), 1.0, 1.0)
    assert ca.value(st) == pytest.approx(A0 / math.sqrt(2), abs=1e-6)


def test_bad_restraints_are_refused() -> None:
    a, b, c = AtomRef("M1"), AtomRef("F1"), AtomRef("F1", 1)
    with pytest.raises(ValueError, match="distance か angle"):
        Restraint("torsion", "A", (a, b), 1.0, 0.1)
    with pytest.raises(ValueError, match="原子の数"):
        Restraint("angle", "A", (a, b), 1.0, 0.1)
    with pytest.raises(ValueError, match="標準偏差"):
        Restraint("distance", "A", (a, b), 1.0, 0.0)
    with pytest.raises(ValueError, match="目標値"):
        Restraint("angle", "A", (a, b, c), float("nan"), 1.0)
    proj = _lab6()
    proj.restraints.append(Restraint("distance", "L", (AtomRef("La"), AtomRef("Xx")), 2.0, 0.02))
    with pytest.raises(ValueError, match="原子が相 L にありません"):
        proj.restraint_report()
    assert any("原子が相 L にありません" in n for n in proj.diagnostics())
    proj.restraints = [Restraint("distance", "Z", (AtomRef("La"), AtomRef("B")), 2.0, 0.02)]
    with pytest.raises(ValueError, match="相 Z がありません"):
        proj.refine(max_cycles=2)


# ---------------------------------------------------------------- 残差とヤコビアン
def test_restraint_rows_match_numerical_derivatives() -> None:
    proj = _lab6()
    proj.add_distance_restraint("L", "B", "B", target=1.70, sigma=0.02)
    proj.add_distance_restraint("L", "La", "B", sigma=0.05)
    proj.add_angle_restraint("L", "B", "B", "B", target=95.0, sigma=2.0)
    assert proj.last_fit is None  # 拘束を足したら直近の精密化の記録は使えない
    n = len(proj.restraints)
    base = proj.residuals_with_penalty()
    assert len(base) == proj.n_fit_points() + n == proj.n_fit_points() + proj.n_penalty_rows()
    np.testing.assert_allclose(base[-n:], restraint_residuals(proj))
    jac = proj.jacobian(base, with_penalty=True)
    assert jac.shape == (len(base), len(proj.params.free()))
    np.testing.assert_allclose(jac[-n:], restraint_jacobian(proj))
    for col, p in enumerate(proj.params.free()):
        v0 = p.value
        _set_value(proj, p, v0 + p.step)
        plus = restraint_residuals(proj)
        _set_value(proj, p, v0 - p.step)
        minus = restraint_residuals(proj)
        _set_value(proj, p, v0)
        np.testing.assert_allclose(
            jac[-n:, col], (plus - minus) / (2 * p.step), rtol=1e-6, atol=1e-9
        )
    # 構造の変数(格子定数、B の座標)だけに依存する
    names = [p.name for p in proj.params.free()]
    depends = {names[c] for c in range(len(names)) if np.any(jac[-n:, c] != 0.0)}
    assert depends == {"L:cell:a", "L:B:z"}


def test_restraint_on_a_coordinate_that_follows_another_phase() -> None:
    """別の相の座標に従わせた座標に付けた拘束も、主の座標についての微分が入る。

    以前は、拘束のある相の変数だけを動かして微分していたので、主が別の相にあると、その列が 0 に
    なった(拘束が無いのと同じになり、最小二乗が目標の方へ動かなかった)。
    """
    proj = _lab6()
    proj.add_phase(proj.phases["L"].structure.copy(), name="M")
    proj.params.tie("M:cell:a", "L:cell:a")  # 従属の連鎖: M の b, c ← M の a ← L の a
    proj.params.tie("M:B:z", "L:B:z")
    proj.add_distance_restraint("M", "B", "B", target=1.70, sigma=0.02)
    free = proj.params.free()
    assert {"L:cell:a", "L:B:z"} <= {p.name for p in free}
    jac = restraint_jacobian(proj)
    for col, p in enumerate(free):
        v0 = p.value
        _set_value(proj, p, v0 + p.step)
        plus = restraint_residuals(proj)
        _set_value(proj, p, v0 - p.step)
        minus = restraint_residuals(proj)
        _set_value(proj, p, v0)
        np.testing.assert_allclose(jac[:, col], (plus - minus) / (2 * p.step), rtol=1e-6, atol=1e-9)
    names = [p.name for p in free]
    depends = {names[c] for c in range(len(names)) if np.any(jac[:, c] != 0.0)}
    assert depends == {"L:cell:a", "L:B:z"}


def test_weak_restraint_yields_to_the_data_and_a_strong_one_wins() -> None:
    proj = _lab6()
    z0 = proj.params["L:B:z"].value
    esd0 = proj.params["L:B:z"].esd
    rwp0 = proj.rfactors()["total"].rwp
    weak = clone_project(proj)
    r = weak.add_distance_restraint("L", "B", "B", sigma=0.02)
    d0 = r.target
    target = d0 + 0.1
    weak.restraints = [Restraint("distance", "L", r.atoms, target, 0.02)]
    weak.restraint_weight = 1.0e-6
    fit = weak.refine(max_cycles=20)
    # 重みがほとんど無ければ、答えは拘束なしと同じ。ずれが大きいので注意が出る
    assert weak.params["L:B:z"].value == pytest.approx(z0, abs=0.2 * esd0)
    assert fit.n_data == proj.n_fit_points()  # 拘束はデータ点に数えない
    assert any("ソフト拘束 B–B" in n and "σ ずれています" in n for n in weak.diagnostics())
    strong = clone_project(weak)
    strong.restraint_weight = 1.0e8
    strong.refine(max_cycles=40)
    report = strong.restraint_report()
    # 重みが大きければ目標に寄り、その分データとの合い方は悪くなる
    assert report.rows[0].value == pytest.approx(target, abs=2e-3)
    assert strong.rfactors()["total"].rwp > rwp0
    assert not any("ソフト拘束" in n for n in strong.diagnostics())
    # 回折データと拘束の残差を別々に報告する
    lines = report.lines()
    assert lines[0].startswith("ソフト拘束 1 個(重み 1e+08): 回折データの残差二乗和")
    assert "距離 B–B" in lines[1] and "目標" in lines[1] and "σ)" in lines[1]
    assert report.ssq_data == pytest.approx(float(np.sum(strong.residuals() ** 2)))
    assert "ソフト拘束 1 個" in strong.summary()


def test_restraint_reduces_the_uncertainty_of_the_restrained_coordinate() -> None:
    proj = _lab6()
    esd0 = proj.params["L:B:z"].esd
    work = clone_project(proj)
    work.add_distance_restraint("L", "B", "B", sigma=0.0005)
    work.restraint_weight = 100.0
    work.refine(max_cycles=20)
    assert work.params["L:B:z"].esd < 0.8 * esd0
    assert abs(work.restraint_report().rows[0].deviation) < 1.0


def test_restraints_work_together_with_the_width_penalty() -> None:
    proj = _lab6()
    proj.penalize_negative_widths = True
    n_width = proj.n_penalty_rows()
    assert n_width > 0
    proj.add_distance_restraint("L", "B", "B", target=1.70, sigma=0.02)
    assert proj.n_penalty_rows() == n_width + 1
    r = proj.residuals_with_penalty()
    assert len(r) == proj.n_fit_points() + n_width + 1
    # 拘束の行はいちばん最後
    assert r[-1] == pytest.approx(restraint_residuals(proj)[0])
    jac = proj.jacobian(r, with_penalty=True)
    np.testing.assert_allclose(jac[-1], restraint_jacobian(proj)[0])
    fit = proj.refine(max_cycles=10)
    assert fit.n_data == proj.n_fit_points()


# ---------------------------------------------------------------- 保存、pdCIF
def test_restraints_are_saved_and_cloned(tmp_path: Path) -> None:
    proj = _lab6()
    proj.add_distance_restraint("L", "La", "B", target=3.05, sigma=0.03)
    proj.add_angle_restraint("L", "B", "B", "B", sigma=1.5)
    proj.restraint_weight = 4.0
    again = load_project(save_project(proj, tmp_path / "r.kaisetsu.json"))
    assert again.restraints == proj.restraints and again.restraint_weight == 4.0
    assert clone_project(proj).restraints == proj.restraints
    # 拘束の無い古いファイルは、拘束なし・重み 1 で開く
    plain = load_project(save_project(_lab6(), tmp_path / "plain.kaisetsu.json"))
    assert plain.restraints == [] and plain.restraint_weight == 1.0


def test_pdcif_reports_the_restraints(tmp_path: Path) -> None:
    proj = _lab6()
    proj.add_distance_restraint("L", "B", "B", target=1.70, sigma=0.02)
    proj.add_angle_restraint("L", "B", "B", "B", target=90.0, sigma=2.0)
    proj.refine(max_cycles=10)
    out = write_pdcif(proj, tmp_path / "r.cif")
    assert out.read_text(encoding="utf-8").isascii()
    doc = gemmi.cif.read_file(str(out))
    overall, phase = doc[0], doc[1]
    assert int(overall.find_value("_refine_ls_number_restraints")) == 2
    details = gemmi.cif.as_string(overall.find_value("_refine_special_details"))
    assert "Restraints (weight factor 1;" in details and "distance L B - B" in details
    assert "not included in the R factors" in details
    assert [float(v) for v in phase.find_loop("_restr_distance_target")] == [1.7]
    assert [float(v) for v in phase.find_loop("_restr_angle_target")] == [90.0]
    assert list(phase.find_loop("_restr_distance_site_symmetry_1")) == ["."]
    diff = float(phase.find_loop("_restr_distance_diff")[0])
    assert diff == pytest.approx(proj.restraint_report().rows[0].value - 1.70, abs=1e-4)
