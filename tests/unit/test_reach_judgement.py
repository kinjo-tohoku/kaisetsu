"""「どこまで決まったか」の判定を、公開データでの確認(2026-12-21)で見つかった穴に合わせて直したもの。

- 構造の点検: 大きすぎる変位パラメータは、標準不確かさが小さくても戻す。戻して合い方が
  悪くなったら理由を説明する。量の少ない相の格子定数が決まらなければ戻して固定する
- 位置の補正の試行: 試料変位が格子定数と区別できない候補は採らない
- 報告: あり得ない値(負の変位パラメータ、壊れた結合)を「決まりました」と言わない。粗い
  格子定数、合っていないフィットの但し書き
- CIF に変位パラメータが無いサイトは既定の値から始める

記録は docs/validation/open_data_checks.md。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kaisetsu.api import AtomSite, Lattice, Project, SampleGeometry, SpaceGroup, Structure
from kaisetsu.io.project import clone_project
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.refine import recipe as recipe_module
from kaisetsu.refine.lsq import displacement_cell_correlations
from kaisetsu.refine.recipe import (
    STRUCTURE_CHECK_U_DEFAULT,
    Recipe,
    standard_recipe,
)
from tests.unit.test_recipe_end_trials import (
    LAB6_CIF,
    SH_L_SETTING,
    _instrument,
    _log_of,
    _project,
    _synthetic,
)

ROOT = Path(__file__).resolve().parents[2]
CHECK = "構造のパラメータを点検する"


@pytest.fixture(scope="module")
def refined_once() -> Project:
    """合成 LaB6 を、構造の点検だけ外した標準の手順で合わせたもの(テストごとに写しを使う)。"""
    proj = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    recipe = standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False)
    recipe.steps = [s for s in recipe.steps if s.kind != "structure_check"]
    recipe.run(proj)
    return proj


@pytest.fixture
def refined(refined_once: Project) -> Project:
    return clone_project(refined_once)


def _two_phase() -> Project:
    """合成 LaB6 のデータに、入っていない相(ダイヤモンド)を足したプロジェクト。"""
    proj = Project("fit")
    proj.add_phase(Structure.from_cif(str(LAB6_CIF)).copy(), name="L")
    diamond = ROOT / "data" / "public" / "cif" / "diamond.cif"
    proj.add_phase(Structure.from_cif(str(diamond)), name="D")
    proj.add_histogram(
        _synthetic(SH_L_SETTING), _instrument(SH_L_SETTING), SampleGeometry(), n_background=4
    )
    proj.build_parameters()
    return proj


# ---------------------------------------------------------------- 構造の点検
def test_structure_check_reverts_a_displacement_parameter_that_became_too_large(
    refined: Project,
) -> None:
    """大きすぎる変位パラメータは、標準不確かさが小さくても出発の値に戻す。

    そのサイトの散乱を消して、モデルに無い効果を吸っている値で、残すと Rwp は下がるが、
    ほかの結果が壊れる(選択配向のある石膏を含む混合物: U11 = 0.25 ± 0.02 Å² などを残すと、
    相の割合が 23 ± 17 wt% のように決まらなくなる)。
    """
    recipe = Recipe("t")
    recipe._run_start = refined.snapshot()
    start = recipe._run_start["L:B:uiso"]
    p = refined.params["L:B:uiso"]
    p.value, p.esd = 0.25, 0.002
    found = recipe._undetermined_structure_parameters(refined)
    assert found.revert == {"L:B:uiso": pytest.approx(start)}
    assert len(found.lines) == 1 and "大きすぎる値になったもの(B uiso = 0.2500" in found.lines[0]
    # 標準不確かさが大きいものは、今までどおり「決まらないもの」として戻す
    p.value, p.esd = 0.0123, 0.0069
    found = recipe._undetermined_structure_parameters(refined)
    assert list(found.revert) == ["L:B:uiso"] and "決まらないもの" in found.lines[0]
    assert found.esds == {"L:B:uiso": pytest.approx(0.0069)}
    # 普通の値と、標準不確かさの小さい少し負の値は戻さない
    for value in (0.012, -0.004):
        p.value, p.esd = value, 0.0014
        assert recipe._undetermined_structure_parameters(refined).revert == {}


def test_structure_check_explains_when_reverting_makes_the_fit_worse(
    refined: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """戻して固定したあとで合い方が悪くなったら、なぜ悪くなるのかをログで説明する。

    「戻して Rwp が悪くなるなら戻さない」という歯止めは入れていない。合わなさを吸っていた値を
    残す方が、ほかの結果を壊すからである(docs/validation/open_data_checks.md)。
    """
    calls: list[int] = []

    def fake(self: Recipe, project: Project) -> object:
        calls.append(1)
        if len(calls) > 1:
            return recipe_module._Undetermined()
        return recipe_module._Undetermined(
            revert={"L:La:uiso": 0.05}, esds={"L:La:uiso": 0.02}, lines=["戻しました"]
        )

    rwp = refined.rfactors()["total"].rwp
    monkeypatch.setattr(Recipe, "_undetermined_structure_parameters", fake)
    Recipe("t").add(CHECK, [], 5, kind="structure_check").run(refined, reset=False)
    la = refined.params["L:La:uiso"]
    assert not la.vary and la.value == pytest.approx(0.05)
    assert refined.undetermined == {"L:La:uiso": pytest.approx(0.02)}
    assert refined.rfactors()["total"].rwp > 1.05 * rwp
    lines = _log_of(refined, CHECK)
    assert any("戻しました" in line for line in lines)
    assert any("合い方は悪くなりました" in line and "モデルに無い効果" in line for line in lines)


def test_structure_check_fixes_the_lattice_of_a_phase_that_is_barely_there() -> None:
    """量の少ない相の格子定数が決まらなければ、出発の値に戻して固定する。

    無い相の格子定数を動かすと、ほかの相の残差に合う所へ流れて、その相が「有る」ことになる
    (石英・方解石・石膏の混合物に、入っていない紅亜鉛鉱を足した対照: c が −1.5% 動いて
    0.16 ± 0.04 wt%)。
    """
    proj = _two_phase()
    a0 = proj.params["D:cell:a"].value
    standard_recipe(
        "*", "h0", humps=False, cell_scan=False, asymmetry=False, coordinates=False, adp=False
    ).run(proj)
    q = proj.params["D:cell:a"]
    assert not q.vary and q.value == pytest.approx(a0)
    assert "D:cell:a" in proj.undetermined
    assert proj.params["L:cell:a"].vary
    lines = _log_of(proj, CHECK)
    assert any(
        "相 D" in line and "格子定数は、このデータでは決まりません" in line for line in lines
    )
    report = proj.reach_report()
    i = report.index("相 D")
    assert "格子定数: 決まらなかったので出発の値に固定しました" in report[i + 1]
    assert any("相 D の割合は" in line and "有るとは言い切れません" in line for line in report)
    # 構造を動かしていないので、先頭の結論は「構造のパラメータは動かしていません」のまま
    assert "構造のパラメータは動かしていません" in report[0]


def test_sites_without_a_displacement_parameter_start_from_a_default() -> None:
    """CIF に変位パラメータが無い(0 の)サイトは、動かさない解析でも既定の値から始める。

    0 のままだと高角の計算強度が強すぎて、相の割合が偏る(方解石の CIF で約 2 wt%)。
    """
    proj = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    for name in ("L:B:uiso", "L:La:uiso"):
        proj.params[name].value = 0.0
    proj.params.apply_all()
    standard_recipe(
        "*", "h0", humps=False, cell_scan=False, asymmetry=False, coordinates=False, adp=False
    ).run(proj)
    for name in ("L:B:uiso", "L:La:uiso"):
        assert proj.params[name].value == pytest.approx(STRUCTURE_CHECK_U_DEFAULT)
    assert any("CIF に変位パラメータが無いサイト" in line for line in proj.log)
    # 自分で組んだレシピでは、値を勝手に変えない
    plain = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    plain.params["L:B:uiso"].value = 0.0
    plain.params.apply_all()
    Recipe("t").add("スケール", ["h0:L:scale"], 3).run(plain)
    assert plain.params["L:B:uiso"].value == 0.0


# ---------------------------------------------------------------- 位置の補正の試行
def test_displacement_cell_correlations() -> None:
    names = ["h0:sample:disp_y", "P:cell:a", "P:cell:beta", "h0:inst:zero"]
    corr = np.eye(4)
    corr[0, 1] = corr[1, 0] = -0.995
    corr[0, 2] = corr[2, 0] = 0.999  # 角度との相関は見ない
    corr[3, 1] = corr[1, 3] = 0.999  # ゼロ点との相関はここでは見ない
    fit = SimpleNamespace(names=names, correlation=corr)
    found = displacement_cell_correlations(fit)  # type: ignore[arg-type]
    assert found == [("h0:sample:disp_y", "P:cell:a", pytest.approx(-0.995))]
    corr[0, 1] = corr[1, 0] = -0.98
    assert displacement_cell_correlations(fit) == []  # type: ignore[arg-type]
    assert displacement_cell_correlations(None) == []


def test_position_trial_rejects_a_displacement_the_data_cannot_tell_from_the_lattice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """試料変位と格子定数の相関が ±0.99 以上の候補は、χ² が小さくても採らない。

    キャピラリで 2θ の範囲が低角に寄ったデータ(COD 7000344)で、試料変位 3.1 ± 0.4 mm、
    格子定数が CIF から −1.76% のまま「格子定数: 決まりました」と報告していた。
    """
    proj = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    real = Recipe._try_positions

    def tampered(self: Recipe, project: Project, *args: object, **kwargs: object) -> object:
        tried, exc = real(self, project, *args, **kwargs)  # type: ignore[arg-type]
        for t in tried:
            if t.names == ["h0:sample:displacement"]:
                fit_names = list(t.fit.names)
                i, j = fit_names.index("h0:sample:displacement"), fit_names.index("L:cell:a")
                t.fit.correlation[i, j] = t.fit.correlation[j, i] = -0.995
                t.chi2 *= 0.5
                t.ssq *= 0.5
        return tried, exc

    monkeypatch.setattr(Recipe, "_try_positions", tampered)
    standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False).run(proj)
    lines = _log_of(proj, "ピーク位置の補正を選ぶ")
    assert any("試料変位と格子定数を区別できません" in line for line in lines)
    assert any("ゼロ点のみ(h0:inst:zero)を採用" in line for line in lines)
    assert not proj.params["h0:sample:displacement"].vary


# ---------------------------------------------------------------- どこまで決まったか
def test_reach_report_does_not_call_an_impossible_value_determined(refined: Project) -> None:
    """負の変位パラメータや大きすぎる値を、標準不確かさが小さいだけで「決まりました」と言わない。

    COD の粉末データ 26 件のうち 8 件で、負の変位パラメータのサイトを「決まりました」に入れ、
    先頭で「動かした構造のパラメータまで決まりました」と言っていた。
    """
    assert "動かした構造のパラメータまで決まりました" in refined.reach_report()[0]
    p = refined.params["L:B:uiso"]
    for value in (-0.01, 0.3):
        p.value = value
        refined.params.apply_all()
        refined.invalidate_results()
        report = refined.reach_report()
        assert "構造のパラメータの一部" in report[0], report[0]
        assert "結果として読まないでください" in report[0]
        assert any(
            "変位パラメータ: 決まりました(La)。あり得ない値になっています(B)" in line
            for line in report
        ), report
        assert any("モデルに無い効果" in line for line in report)
    assert any("原子座標: 決まりました(B)" in line for line in report)


def test_reach_report_flags_a_site_whose_bonds_broke(refined: Project) -> None:
    """座標の標準不確かさが小さくても、短い結合の長さが大きく変わったサイトは別に言う。"""
    z = refined.params["L:B:z"]
    z.value += 0.02  # B–B が約 0.17 Å 変わる
    refined.params.apply_all()
    refined.invalidate_results()
    report = refined.reach_report()
    assert any("原子座標: 結合の長さが大きく変わっています(B)" in line for line in report), report
    assert "結果として読まないでください" in report[0]


def test_reach_report_says_when_the_lattice_is_only_roughly_determined(refined: Project) -> None:
    """格子定数の標準不確かさが長さの 0.1% を超えていれば、「決まりました」とは言わない。"""
    refined.params["L:cell:a"].esd = 0.01  # 0.24%
    report = refined.reach_report()
    assert "格子定数のおおよその値" in report[0]
    assert any("格子定数: 粗くしか決まっていません" in line for line in report)
    assert not any("格子定数: 決まりました" in line for line in report)


def test_reach_report_adds_a_caution_when_the_fit_is_poor(refined: Project) -> None:
    """合っていないフィットでは標準不確かさが小さく出るので、但し書きを先頭のすぐ後に付ける。"""
    assert not any("よく合っていません" in line for line in refined.reach_report())
    a = refined.params["L:cell:a"]
    a.value *= 1.003  # ピークが全部ずれる
    refined.params.apply_all()
    refined.invalidate_results()
    report = refined.reach_report()
    assert "計算が観測とよく合っていません" in report[1]


def test_reach_report_head_when_undetermined_values_are_still_refined(refined: Project) -> None:
    """決まっていない値を動かしたままのときは、「出発の値のままです」とは言わない。"""
    for name in ("L:B:uiso", "L:La:uiso"):
        p = refined.params[name]
        p.value, p.esd = 0.004, 0.02
    refined.params["L:B:z"].esd = 0.1
    report = refined.reach_report()
    assert "格子定数の値までです" in report[0]
    assert "出発の値のまま" not in report[0] and "結果として読まないでください" in report[0]
    assert any("変位パラメータ: 動かしていますが決まっていません(La、B)" in line for line in report)


def test_reach_report_does_not_call_a_singular_direction_determined(refined: Project) -> None:
    """行列が特異な方向に入っている値と、感度の無い値は、標準不確かさが小さくても決まっていない。

    最小二乗は特異な方向を捨てて解くので、標準不確かさは小さく出る(範囲内の反射が 1 本だけの
    ルチル: O の x = 0.3706 ± 0.0006、本当の値は 0.305 を「決まりました」と言っていた)。
    """
    assert any("原子座標: 決まりました(B)" in line for line in refined.reach_report())
    fit = refined.last_fit
    assert fit is not None
    fit.degenerate = [["L:B:z", "h0:L:scale"]]
    report = refined.reach_report()
    assert any("原子座標: 動かしていますが決まっていません(B)" in line for line in report), report
    assert "結果として読まないでください" in report[0]
    fit.degenerate = [["L:cell:a", "h0:inst:zero"]]
    fit.insensitive = ["L:La:uiso"]
    report = refined.reach_report()
    assert any(line.strip() == "格子定数: 動かしていますが決まっていません" for line in report)
    assert any("動かしていますが決まっていません(La)" in line for line in report), report
    assert report[0].startswith("格子定数は、動かしていますが決まっていません。")


def test_reach_report_does_not_call_an_unrefined_parameter_determined() -> None:
    """チェックを入れただけで精密化していない値(標準不確かさが無い)を「決まりました」と言わない。"""
    proj = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    standard_recipe(
        "*", "h0", humps=False, cell_scan=False, asymmetry=False, coordinates=False, adp=False
    ).run(proj)
    proj.vary("L:B:z", "L:B:uiso")
    report = proj.reach_report()
    assert "構造のパラメータは動かしていません" in report[0], report[0]
    assert any(
        "原子座標: チェックを入れましたが、まだ精密化していません(B)" in line for line in report
    ), report
    assert not any("決まりました(B)" in line for line in report)


def test_reach_report_head_follows_the_state_of_the_lattice(refined: Project) -> None:
    """先頭の結論は、格子定数を動かしていない・戻して固定したときに「決まりました」と言わない。"""
    proj = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    proj.vary("h0:L:scale", "h0:bkg:*")
    proj.refine(max_cycles=5)
    report = proj.reach_report()
    assert report[0] == "格子定数は動かしていません。構造のパラメータは動かしていません"
    assert any(line.strip() == "格子定数: 動かしていません" for line in report)

    # 点検が格子定数を戻して固定した(単相)
    refined.fix("L:cell:a")
    refined.undetermined = {"L:cell:a": 0.0}
    report = refined.reach_report()
    assert report[0].startswith(
        "格子定数は、このデータでは決まらなかったので、出発の値に固定しました。"
    )
    assert "動かした構造のパラメータは決まりました" in report[0]
    assert "格子定数の値" not in report[0]


def test_reach_report_head_for_several_phases() -> None:
    """相が 2 つ以上のとき: 格子定数が粗ければ「おおよその値」、動かしていなければ相の割合だけ。"""
    proj = _two_phase()
    standard_recipe(
        "*", "h0", humps=False, cell_scan=False, asymmetry=False, coordinates=False, adp=False
    ).run(proj)
    assert "相の割合と格子定数が決まりました" in proj.reach_report()[0]
    for name in ("L:cell:a", "D:cell:a"):
        if proj.params[name].is_free:
            proj.params[name].esd = 0.5 * proj.params[name].value
    assert "相の割合と格子定数のおおよその値が決まりました" in proj.reach_report()[0]
    proj.fix("L:cell:a", "D:cell:a")
    proj.undetermined = {}
    assert "このデータで、相の割合が決まりました" in proj.reach_report()[0]


def test_reach_report_uses_the_histogram_that_determines_a_fraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ヒストグラムが 2 本以上あるとき、1 本で割合が決まっている相は「言い切れない」としない。

    低角の 1 本で 2.28 ± 0.07 wt% の相を、弱い高角の 1 本の 2.16 ± 8.01 wt% のために
    「有るとは言い切れません」と言っていた。
    """
    proj = _two_phase()
    proj.add_histogram(
        _synthetic(SH_L_SETTING), _instrument(SH_L_SETTING), SampleGeometry(), n_background=4
    )
    proj.build_parameters()
    proj.vary("h*:*:scale", "h*:bkg:*")
    proj.refine(max_cycles=3)
    shares = [
        {"L": (0.9772, 0.0007), "D": (0.0228, 0.0007)},
        {"L": (0.9784, 0.0801), "D": (0.0216, 0.0801)},
    ]
    monkeypatch.setattr(proj, "phase_fractions", lambda hist=0: shares[hist])
    assert not any("有るとは言い切れません" in line for line in proj.reach_report())
    # どの 1 本でも決まっていなければ言う。値は、いちばん決まっている 1 本のもの
    shares[0] = {"L": (0.97, 0.02), "D": (0.03, 0.02)}
    lines = [line for line in proj.reach_report() if "有るとは言い切れません" in line]
    assert lines == ["相 D の割合は 3.00 ± 2.00 wt% で、このデータからは有るとは言い切れません"]


def test_structure_check_refines_first_when_the_uncertainties_were_wiped(refined: Project) -> None:
    """直前の試行が値を戻して標準不確かさが消えていたら、点検は先に精密化してから見る。

    座標と変位パラメータを動かさない手順では、点検の前に精密化の段階が無い。こぶの試行が
    採られないと標準不確かさが消えたまま点検に入り、量の少ない相の決まらない格子定数が
    戻らなかった(1.5〜2.3 wt% の酸化亜鉛を含む実データ 3 本)。
    """
    refined.restore(refined.snapshot())  # 値はそのままで、標準不確かさだけ消える
    assert all(q.esd is None for q in refined.params.free())
    recipe = Recipe("t").add(CHECK, [], 10, kind="structure_check")
    recipe.run(refined, reset=False)
    assert all(q.esd is not None for q in refined.params.free())
    assert any("このデータで決まっています" in line for line in _log_of(refined, CHECK))


# ---------------------------------------------------------------- 点検の残りの穴(0.1.27 のあと)
def test_structure_check_reverts_values_in_a_singular_direction(refined: Project) -> None:
    """行列が特異な方向に入っている値と、感度の無い値は、標準不確かさが小さくても戻す。

    最小二乗は特異な方向を捨てて解くので、標準不確かさの基準では拾えない(範囲内の反射が
    1 本だけのルチル: O の x = 0.3706 ± 0.0006 が動いたまま残っていた。本当の値は 0.305)。
    """
    recipe = Recipe("t")
    recipe._run_start = refined.snapshot()
    assert recipe._undetermined_structure_parameters(refined).revert == {}
    fit = refined.last_fit
    assert fit is not None
    fit.degenerate = [["L:B:z", "h0:L:scale"]]
    fit.insensitive = ["L:La:uiso"]
    found = recipe._undetermined_structure_parameters(refined)
    assert set(found.revert) == {"L:B:z", "L:La:uiso"}
    lines = [line for line in found.lines if "組み合わせでしか決まらない" in line]
    assert len(lines) == 2
    assert any("原子座標" in line and "(B)" in line for line in lines)
    assert any("変位パラメータ" in line and "(La)" in line for line in lines)


def test_structure_check_gives_each_shared_light_atom_its_own_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """共通にした軽い原子の変位パラメータを戻すときは、共通を解いて、それぞれの出発の値にする。

    共通のまま主のサイトだけを戻すと、ほかのサイトも主の出発の値にそろい、報告は全部を
    「出発の値に固定しました」と言っていた(0.008 / 0.030 / 0.015 Å² が 3 つとも 0.008)。
    """
    st = Structure.from_cif(str(ROOT / "data" / "public" / "pbso4" / "PbSO4-Wyckoff.cif"))
    proj = Project("fit")
    proj.add_phase(st, name="P")
    x = np.arange(20.0, 80.0, 0.05)
    data = PowderData(x, np.full_like(x, 100.0))
    proj.add_histogram(data, _instrument(SH_L_SETTING), SampleGeometry(), n_background=2)
    proj.build_parameters()
    oxygens = [s.label for s in st.sites if s.species.startswith("O")]
    assert len(oxygens) == 3
    names = [f"P:{label}:uiso" for label in oxygens]
    starts = dict(zip(names, (0.008, 0.030, 0.015), strict=True))
    for name, value in starts.items():
        proj.params[name].value = value
    proj.params.apply_all()
    recipe = Recipe("t", guard_widths=False)
    recipe._run_start = proj.snapshot()
    tied = recipe_module._tie_uiso_group(proj, "P", oxygens)
    assert tied is not None
    master, dependents = tied
    proj.vary(master)
    proj.params[master].esd = 0.02  # 点検の基準(0.005 Å²)を超える
    found = recipe._undetermined_structure_parameters(proj)
    assert found.revert == {master: pytest.approx(starts[master])}
    assert found.untie == {n: pytest.approx(starts[n]) for n in dependents}
    monkeypatch.setattr(proj, "refine", lambda **kw: None)
    recipe.add(CHECK, [], 5, kind="structure_check")
    recipe._structure_check(proj, recipe.steps[0], None)
    for name, value in starts.items():
        q = proj.params[name]
        assert q.value == pytest.approx(value) and q.tie is None and not q.is_free
        assert name in proj.undetermined


def test_structure_check_reverts_a_mixed_site_without_stopping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """混合サイトの変位パラメータを戻すとき、解く共通化が無くても手順を止めない。

    混合サイトの 2 つ目以降の種は、モデルの拘束で先頭の種の値に従う。あとから足した共通化
    ではないので解かれず、解いたものの一覧が空のまま固定を呼んで KeyError で止まっていた
    (opXRD の実測 240 本のうち、混合サイトのある 67 本中 10 本)。
    """
    sites = [
        AtomSite("Fe1", "Fe", [0, 0, 0], occupancy=0.5, u_iso=0.006),
        AtomSite("Ni1", "Ni", [0, 0, 0], occupancy=0.5, u_iso=0.006),
    ]
    st = Structure(Lattice.cubic(2.87), SpaceGroup.from_symbol("I m -3 m"), sites)
    proj = Project("fit")
    proj.add_phase(st, name="A")
    x = np.arange(30.0, 90.0, 0.05)
    data = PowderData(x, np.full_like(x, 100.0))
    proj.add_histogram(data, _instrument(SH_L_SETTING), SampleGeometry(), n_background=2)
    proj.build_parameters()
    master, partner = proj.params["A:Fe1:uiso"], proj.params["A:Ni1:uiso"]
    assert partner.tie is not None and tuple(partner.tie.masters) == (master.name,)
    recipe = Recipe("t", guard_widths=False)
    recipe._run_start = proj.snapshot()
    proj.vary(master.name)
    master.value = 0.04
    proj.params.evaluate_ties()
    proj.params.apply_all()
    master.esd = 0.02  # 点検の基準(0.005 Å²)を超える
    found = recipe._undetermined_structure_parameters(proj)
    assert set(found.revert) == {master.name} and not found.untie
    monkeypatch.setattr(proj, "refine", lambda **kw: None)
    recipe.add(CHECK, [], 5, kind="structure_check")
    recipe._structure_check(proj, recipe.steps[0], None)
    assert master.value == pytest.approx(0.006) and not master.is_free
    # 従う側は拘束のまま、先頭の種と同じ値に戻る
    assert partner.tie is not None and partner.value == pytest.approx(0.006)
    assert {master.name, partner.name} <= set(proj.undetermined)


def test_structure_check_keeps_the_ties_of_the_user(monkeypatch: pytest.MonkeyPatch) -> None:
    """利用者が付けた拘束は、主の値を出発の値に戻すときも解かない(手順が付けた共通化だけを解く)。

    以前は、主の変位パラメータを戻すと、それに従う U_iso の拘束を、誰が付けたものでも解いて
    いた。スクリプトで O2・O3 を O1 に拘束してから標準の手順を走らせると、拘束が黙って消えた。
    """
    st = Structure.from_cif(str(ROOT / "data" / "public" / "pbso4" / "PbSO4-Wyckoff.cif"))
    proj = Project("fit")
    proj.add_phase(st, name="P")
    x = np.arange(20.0, 80.0, 0.05)
    data = PowderData(x, np.full_like(x, 100.0))
    proj.add_histogram(data, _instrument(SH_L_SETTING), SampleGeometry(), n_background=2)
    proj.build_parameters()
    oxygens = [s.label for s in st.sites if s.species.startswith("O")]
    master, *dependents = [f"P:{label}:uiso" for label in oxygens]
    starts = dict(zip([master, *dependents], (0.008, 0.030, 0.015), strict=True))
    for name, value in starts.items():
        proj.params[name].value = value
    proj.params.apply_all()
    recipe = Recipe("t", guard_widths=False)
    recipe._run_start = proj.snapshot()
    for name in dependents:
        proj.tie(name, master)
    proj.vary(master)
    proj.params[master].value = 0.05
    proj.params.evaluate_ties()
    proj.params.apply_all()
    proj.params[master].esd = 0.02  # 点検の基準(0.005 Å²)を超える
    found = recipe._undetermined_structure_parameters(proj)
    assert found.revert == {master: pytest.approx(starts[master])} and not found.untie
    monkeypatch.setattr(proj, "refine", lambda **kw: None)
    recipe.add(CHECK, [], 5, kind="structure_check")
    recipe._structure_check(proj, recipe.steps[0], None)
    for name in dependents:
        q = proj.params[name]
        assert q.tie is not None and tuple(q.tie.masters) == (master,)
        assert q.value == pytest.approx(starts[master])
    assert {master, *dependents} <= set(proj.undetermined)


def test_ties_of_the_recipe_keep_their_mark_through_save_and_rebuild() -> None:
    """手順が付けた拘束の印は、保存 → 読み込み(複製)とパラメータの作り直しで消えない。"""
    from kaisetsu.io.project import clone_project

    st = Structure.from_cif(str(ROOT / "data" / "public" / "pbso4" / "PbSO4-Wyckoff.cif"))
    proj = Project("fit")
    proj.add_phase(st, name="P")
    x = np.arange(20.0, 80.0, 0.05)
    data = PowderData(x, np.full_like(x, 100.0))
    proj.add_histogram(data, _instrument(SH_L_SETTING), SampleGeometry(), n_background=2)
    proj.build_parameters()
    oxygens = [s.label for s in st.sites if s.species.startswith("O")]
    tied = recipe_module._tie_uiso_group(proj, "P", oxygens[:2])
    assert tied is not None
    _master, (by_recipe,) = tied
    by_user = f"P:{oxygens[2]}:uiso"
    proj.tie(by_user, "P:Pb:uiso")

    def marks(p: Project) -> tuple[bool, bool]:
        a, b = p.params[by_recipe].tie, p.params[by_user].tie
        assert a is not None and b is not None
        return a.auto, b.auto

    assert marks(proj) == (True, False)
    assert marks(clone_project(proj)) == (True, False)
    proj.build_parameters()
    assert marks(proj) == (True, False)


def test_structure_check_survives_a_divergence_after_reverting(
    refined: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """戻したあとの精密化が発散しても、戻して固定した値のまま次へ進む(手順ごと止めない)。"""
    from kaisetsu.errors import PatternSizeError

    start = refined.params["L:B:uiso"].value
    refined.params["L:B:uiso"].esd = 0.02
    recipe = Recipe("t", guard_widths=False).add(CHECK, [], 5, kind="structure_check")
    recipe._run_start = refined.snapshot()

    def diverge(**_kw: object) -> None:
        refined.params["L:cell:a"].value = 99.0
        raise PatternSizeError("発散")

    cell = refined.params["L:cell:a"].value
    monkeypatch.setattr(refined, "refine", diverge)
    recipe._structure_check(refined, recipe.steps[0], None)
    assert refined.params["L:cell:a"].value == pytest.approx(cell)
    q = refined.params["L:B:uiso"]
    assert q.value == pytest.approx(start) and not q.is_free
    assert any("発散したので" in line for line in _log_of(refined, CHECK))


def test_missing_displacement_parameters_are_filled_only_in_the_chosen_phase() -> None:
    """手順の対象に選んでいない相の変位パラメータは、0 でも書き換えない。"""
    proj = _two_phase()
    names = [q.name for q in proj.params.select("*:*:uiso") if q.tie is None and not q.locked]
    for name in names:
        proj.params[name].value = 0.0
    proj.params.apply_all()
    recipe = standard_recipe("L", "h0")
    recipe._fill_missing_adp(proj)
    for name in names:
        expected = STRUCTURE_CHECK_U_DEFAULT if name.startswith("L:") else 0.0
        assert proj.params[name].value == pytest.approx(expected), name


def test_reach_report_calls_fractions_with_large_uncertainty_approximate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """標準不確かさの大きい割合は「おおよその値」と言い、先頭の結論もそれに合わせる。

    以前は、相が 2 つ以上あれば先頭の結論がいつも「相の割合」まで決まったと言っていた
    (76.5 ± 9.4 wt%、秤量値 94.8 wt% にも)。「有るとは言い切れません」は標準不確かさの 2 倍
    までで、17.3 ± 7.5 wt%(秤量値 4.0 wt%)には付かなかった。
    """
    proj = _two_phase()
    standard_recipe(
        "*", "h0", humps=False, cell_scan=False, asymmetry=False, coordinates=False, adp=False
    ).run(proj)
    shares = {"L": (0.765, 0.094), "D": (0.235, 0.094)}
    monkeypatch.setattr(proj, "phase_fractions", lambda hist=0: shares)
    report = proj.reach_report()
    assert "格子定数と、相の割合のおおよその値が決まりました" in report[0]
    rough = [line for line in report if "相の割合はおおよその値です" in line]
    assert len(rough) == 1 and "L 76.5 ± 9.4 wt%" in rough[0] and "D " not in rough[0]
    # 標準不確かさの 2.5 倍: 3 倍に満たないので言う
    assert "相 D の割合は 23.50 ± 9.40 wt% で、このデータからは有るとは言い切れません" in report
    # 細かく決まっていれば、どちらも言わない
    shares = {"L": (0.97, 0.005), "D": (0.03, 0.005)}
    report = proj.reach_report()
    assert "相の割合と格子定数が決まりました" in report[0]
    assert not any("おおよその値" in line or "言い切れません" in line for line in report)
    # 割合は細かく決まっていても、格子定数の標準不確かさの意味は言う
    assert any("格子定数の標準不確かさは" in line for line in report)
