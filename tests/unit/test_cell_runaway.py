"""標準の手順: 流れた格子定数を出発の値に戻す(Rowles の強度・刻み系列 208 本での確認から)。

コランダム 1.15 wt%・蛍石 94.81 wt%・酸化亜鉛 4.04 wt% の混合物を、最大 100 カウント・刻み
0.16〜0.32° のような粗いデータで解くと、微量の相の格子定数が流れて隣の相のピークを拾い、
その相の割合が 13〜45 wt% と出ていた(docs/validation/rowles_qpa.md)。

- 割合が 5 wt% を超えると「量の少ない相」でなくなり、格子定数の点検から外れていた。割合が
  標準不確かさの 3 倍に満たない相も、同じように見る。
- 出発の値から 5% 以上動いた格子定数は、相の量にかかわらず戻す。
"""

from __future__ import annotations

import pytest

from kaisetsu.api import Project
from kaisetsu.refine.recipe import (
    STRUCTURE_CHECK_CELL_RUNAWAY,
    STRUCTURE_CHECK_FRACTION_SIGMA,
    Recipe,
)
from tests.unit.test_reach_judgement import _two_phase

Shares = dict[str, tuple[float, float | None]]


def _case(
    monkeypatch: pytest.MonkeyPatch, shares: Shares, *, moved: float = 0.0, esd: float = 0.0
) -> tuple[Project, Recipe, float, float]:
    """LaB6(L)とダイヤモンド(D)の 2 相。D の格子定数を moved 動かし、標準不確かさを esd にする。"""
    proj = _two_phase()
    proj.vary("L:cell:a", "D:cell:a", "h0:inst:zero")
    recipe = Recipe("t")
    recipe._run_start = proj.snapshot()
    recipe._position_start = {"h0:inst:zero": 0.0}
    a_l = proj.params["L:cell:a"].value
    a_d = proj.params["D:cell:a"].value
    q = proj.params["D:cell:a"]
    q.value = a_d * (1.0 + moved)
    q.esd = esd * a_d
    proj.params["L:cell:a"].esd = 1.0e-5 * a_l
    proj.params["h0:inst:zero"].value = 0.07
    monkeypatch.setattr(proj, "phase_fractions", lambda hist=0: shares)
    return proj, recipe, a_l, a_d


def test_a_phase_whose_fraction_is_not_significant_gets_its_lattice_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """割合が標準不確かさの 3 倍に満たない相は、5 wt% を超えていても格子定数を点検する。"""
    shares: Shares = {"L": (0.88, 0.10), "D": (0.12, 0.10)}
    proj, recipe, _a_l, a_d = _case(monkeypatch, shares, moved=0.002, esd=0.002)
    assert shares["D"][0] < STRUCTURE_CHECK_FRACTION_SIGMA * (shares["D"][1] or 0.0)
    found = recipe._undetermined_cells(proj)
    assert found.revert == {"D:cell:a": pytest.approx(a_d)}
    assert found.restart == {}
    assert len(found.lines) == 1
    assert "相 D の割合(12.0 ± 10.0 wt%)" in found.lines[0]
    assert "有るとは言い切れない" in found.lines[0]
    # 割合が決まっている相(12 ± 1 wt%)なら、同じ格子定数でも戻さない
    monkeypatch.setattr(
        proj, "phase_fractions", lambda hist=0: {"L": (0.88, 0.01), "D": (0.12, 0.01)}
    )
    assert recipe._undetermined_cells(proj).revert == {}


def test_the_largest_phase_is_never_treated_as_doubtful(monkeypatch: pytest.MonkeyPatch) -> None:
    """いちばん多い相は、割合の標準不確かさが大きくても格子定数を戻さない。

    微量の相が主な相のピークに重なると、スケールどうしが相関して主な相の割合まで決まらなく
    見える(蛍石 95 wt% の混合物で 90.5 ± 75.6 wt%)。
    """
    proj, recipe, a_l, _a_d = _case(monkeypatch, {"L": (0.9, 0.75), "D": (0.1, 0.01)})
    proj.params["L:cell:a"].esd = 1.0e-3 * a_l
    assert recipe._undetermined_cells(proj).revert == {}


def test_a_lattice_that_ran_away_is_reverted_whatever_the_fraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """出発の値から 5% 以上動いた格子定数は、割合が大きく標準不確かさが小さくても戻す。

    ほかの相の格子定数とピーク位置の補正は、固定せずに出発の値から動かし直す。同じ回では、
    割合の標準不確かさ(流れた相のせいで当てにならない)での判定はしない。
    """
    shares: Shares = {"L": (0.40, 0.25), "D": (0.60, 0.10)}
    proj, recipe, a_l, a_d = _case(monkeypatch, shares, moved=0.061, esd=0.001)
    assert 0.061 > STRUCTURE_CHECK_CELL_RUNAWAY
    proj.params["L:cell:a"].esd = 2.0e-3 * a_l  # L は 1.6σ で、流れた相が無ければ戻される
    recipe._scan_start = {"L:cell:a": a_l * 1.004}
    found = recipe._undetermined_cells(proj)
    assert found.revert == {"D:cell:a": pytest.approx(a_d)}
    assert (
        len(found.lines) == 1 and "相 D の格子定数が出発の値から 6.1% 動きました" in found.lines[0]
    )
    # L は格子定数の走査が選んだ初期値から、ゼロ点は手順の開始時の値から動かし直す
    assert found.restart == {
        "L:cell:a": pytest.approx(a_l * 1.004),
        "h0:inst:zero": pytest.approx(0.0),
    }
    # 流れた相を戻したあとの回で、L(割合が決まらない)の格子定数を見る
    proj.params["D:cell:a"].value = a_d
    proj.fix("D:cell:a")
    monkeypatch.setattr(
        proj, "phase_fractions", lambda hist=0: {"L": (0.40, 0.25), "D": (0.60, 0.10)}
    )
    again = recipe._undetermined_cells(proj)
    assert list(again.revert) == ["L:cell:a"] and "有るとは言い切れない" in again.lines[0]


def test_a_minor_phase_is_still_handled_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    """量の少ない相(5 wt% 未満)の決まらない格子定数は、今までどおりの文で戻す。"""
    proj, recipe, _a_l, a_d = _case(
        monkeypatch, {"L": (0.98, 0.01), "D": (0.02, 0.001)}, moved=0.01, esd=1.0e-5
    )
    found = recipe._undetermined_cells(proj)
    assert found.revert == {"D:cell:a": pytest.approx(a_d)}
    assert "相 D(約 2.0 wt%)の格子定数は、このデータでは決まりません" in found.lines[0]
    assert found.restart == {}
    # 動いていない、標準不確かさも小さい微量の相は戻さない(放射光で測った 1.2 wt% の CaF2)
    q = proj.params["D:cell:a"]
    q.value, q.esd = a_d * 1.0001, 1.0e-5 * a_d
    assert recipe._undetermined_cells(proj).revert == {}


def test_a_phase_that_is_reverted_is_not_restarted_from_the_scan_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """戻して固定する相は、「動かし直す」側に入れない。

    流れた相と、量の少ない決まらない相が同じ回に見つかると、量の少ない相の格子定数は、戻した
    あとで走査の選んだ値に上書きされていた。「出発の値に戻して固定しました」と言うのに、固定値が
    CIF から 0.3〜1.1% ずれていた(208 本のうち 5 本)。
    """
    shares: Shares = {"L": (0.97, 0.01), "D": (0.03, 0.001)}
    proj, recipe, a_l, a_d = _case(monkeypatch, shares, moved=0.01, esd=1.0e-5)
    proj.params["L:cell:a"].value = a_l * 1.06  # 主な相が流れた
    recipe._scan_start = {"L:cell:a": a_l * 1.002, "D:cell:a": a_d * 1.004}
    found = recipe._undetermined_cells(proj)
    assert found.revert == {"L:cell:a": pytest.approx(a_l), "D:cell:a": pytest.approx(a_d)}
    assert found.restart == {"h0:inst:zero": pytest.approx(0.0)}
    # 点検を通すと、どちらも CIF の値で固定される
    monkeypatch.setattr(recipe, "_undetermined_structure_parameters", lambda project: found)
    monkeypatch.setattr(proj, "refine", lambda **kw: None)
    recipe.guard_widths = False
    recipe.add("構造のパラメータを点検する", [], 5, kind="structure_check")
    for q in proj.params:
        q.esd = q.esd or 0.0
    recipe._structure_check(proj, recipe.steps[0], None)
    assert proj.params["D:cell:a"].value == pytest.approx(a_d)
    assert proj.params["L:cell:a"].value == pytest.approx(a_l)
    assert not proj.params["D:cell:a"].is_free and not proj.params["L:cell:a"].is_free
