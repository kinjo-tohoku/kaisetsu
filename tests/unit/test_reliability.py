"""結果の確かさの点検(`kaisetsu.refine.search.reliability`)。

- 初期値を変えた解き直し: 正しいモデルの合成データでは全部が同じ残差に戻り、値は esd の範囲で
  そろう。
- 補正モデルを変えた解き直し: 足りない補正(選択配向)は「足すと有意に良い」と出る。使っている補正を
  やめると有意に悪くなり、そのとき構造の値がどれだけ変わるかを出す。
- 集計(値の幅、知らせる基準)、記録、中止、同じ種で同じ結果、別プロセスでも同じ結果。
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PowderData,
    Project,
    Radiation,
    SpaceGroup,
    Structure,
)
from kaisetsu.io.project import clone_project
from kaisetsu.refine.search import (
    CheckCancelled,
    Move,
    apply_move,
    assess,
    reliability,
    stability_check,
)
from kaisetsu.refine.search.assess import Issue
from kaisetsu.refine.search.criteria import EXACT_RWP
from kaisetsu.refine.search.moves import correction_variants
from kaisetsu.refine.search.reliability import (
    ModelRun,
    Spread,
    StabilityResult,
    StartRun,
    _spreads,
    structural_names,
)
from tests.unit.test_search import _project, _refined, _synthetic


def _with_orientation() -> object:
    """配向のあるデータに、配向 (100) を足して精密化したプロジェクト。"""
    proj = _refined(_synthetic(po_r=0.75))
    apply_move(proj, Move("po", (0, "L", (1, 0, 0), 0.9)))
    proj.vary("L:La:uiso", "L:B:uiso")
    proj.refine(max_cycles=20)
    return proj


# ---------------------------------------------------------------- 集計
def test_structural_names_are_the_phase_parameters() -> None:
    proj = _refined(_synthetic())
    proj.vary("L:La:uiso")
    names = structural_names(proj)
    assert "L:cell:a" in names and "L:La:uiso" in names
    assert not any(n.startswith("h0:") for n in names)


def test_spread_collects_the_range_and_the_model_that_moved_it_most() -> None:
    base = {"P:cell:a": 4.0, "P:A:uiso": 0.010, "P:A:x": 0.25}
    esds: dict[str, float | None] = {"P:cell:a": 0.001, "P:A:uiso": 0.002, "P:A:x": None}
    runs = [
        ("配向", {"P:cell:a": 4.0005, "P:A:uiso": 0.004, "P:A:x": 0.26}),
        ("粗さ", {"P:cell:a": 3.9990, "P:A:uiso": 0.011, "P:A:x": 0.25}),
    ]
    spreads = _spreads(list(base), base, esds, runs)
    # 動き / esd の大きい順(esd の無い値は最後)
    assert [s.name for s in spreads] == ["P:A:uiso", "P:cell:a", "P:A:x"]
    u = spreads[0]
    assert (u.low, u.high, u.where) == (0.004, 0.011, "配向")
    assert u.shift == pytest.approx(0.006) and u.ratio == pytest.approx(3.0)
    assert "P:A:uiso: 0.0100(解き直すと 0.0040 〜 0.0110)" in u.text()
    assert "esd 0.002 の 3.0 倍" in u.text() and u.text().endswith("[配向]")
    assert spreads[2].ratio is None
    assert u.change_text() == "P:A:uiso が 0.0100 → 0.0040 に変わります(esd の 3 倍)"


def _fake(**kw: object) -> StabilityResult:
    base: dict[str, object] = {"rwp": 0.05, "n_free": 12, "need_same": 0.002, "scale": 3.0}
    base.update(kw)
    return StabilityResult(**base)  # type: ignore[arg-type]


def test_summary_of_starts_that_do_not_all_return() -> None:
    starts = [
        StartRun(1, 0.05, 0.0001, "same"),
        StartRun(2, 0.05, -0.0002, "same"),
        StartRun(3, 0.07, 0.9, "worse"),
        StartRun(4, 0.045, -0.2, "better"),
        StartRun(5, float("nan"), float("nan"), "failed", "発散"),
    ]
    spread = [Spread("h0:P:md_r", 1.0, 0.1, 0.7, 1.3), Spread("P:cell:a", 4.0, 0.001, 4.0, 4.0001)]
    res = _fake(starts=starts, start_spread=spread)
    text = "\n".join(res.start_lines())
    assert "同じ残差に戻った 2 回、悪い残差で止まった 1 回" in text
    assert "もっと良い残差になった 1 回、精密化に失敗 1 回" in text
    assert "近くに別の最小があります(Rwp 7.000% で止まった回がある)" in text
    assert "今の解より良い解が見つかりました(Rwp 5.000% → 4.500%)" in text
    assert "esd より大きくばらつく変数が 1 個あります" in text and "h0:P:md_r" in text
    assert "P:cell:a" not in text
    assert [s.name for s in res.start_flagged] == ["h0:P:md_r"]
    record = res.record()
    assert "初期値を変えた解き直し(全部):" in record and "5. 精密化に失敗(発散)" in record


def test_summary_of_models() -> None:
    moved = Spread("P:A:uiso", 0.010, 0.001, -0.02, 0.010, "粗さ を使わない")
    models = [
        ModelRun("粗さ を使わない", "drop", -1, 0.08, 1.5, "worse", "", {"P:A:uiso": -0.02}, moved),
        ModelRun("配向 (001)", "add", 1, 0.049, -0.03, "better", "", {"P:A:uiso": 0.013}),
        ModelRun("非対称", "add", 1, 0.05, -0.001, "same", "", {"P:A:uiso": 0.0101}),
        ModelRun("偏光", "add", 1, 0.05, -0.002, "implausible", "U が負", {"P:A:uiso": -0.5}),
    ]
    spread = [Spread("P:A:uiso", 0.010, 0.001, 0.010, 0.013, "配向 (001)")]
    res = _fake(models=models, model_spread=spread, correlation_factor=2.5)
    assert [m.title for m in res.comparable] == ["配向 (001)", "非対称"]
    assert res.model_flag == 2.5
    text = "\n".join(res.model_lines())
    assert "有意に変わらない(または良い)モデルは 2 通りです" in text
    assert "「配向 (001)」を足すと有意に良くなります(Rwp 4.900%)" in text
    assert "「粗さ を使わない」は残差が有意に悪くなります(Rwp 8.000%)" in text
    assert "P:A:uiso が 0.0100 → -0.0200 に変わります(esd の 30 倍)" in text
    assert "esd の 2.5 倍より大きく動く値が 1 個あります" in text
    assert models[3].status_text() == "あり得ない値が出た(U が負)"
    # 動きが小さければ「補正の選び方によりません」
    calm = _fake(models=models[2:3], model_spread=[Spread("P:A:uiso", 0.010, 0.001, 0.010, 0.0101)])
    assert "esd の 0.1 倍以内です(補正の選び方によりません)" in "\n".join(calm.model_lines())


# ---------------------------------------------------------------- 手
def test_drop_move_fixes_the_correction_at_its_initial_value() -> None:
    proj = _with_orientation()
    r = proj.params["h0:L:md_r"]  # type: ignore[attr-defined]
    assert r.vary and r.value == pytest.approx(0.75, abs=0.05)
    moves = correction_variants(proj, assess(proj))  # type: ignore[arg-type]
    drops = [m for m in moves if m.kind == "drop"]
    assert [m.title for m in drops] == ["選択配向 (100)(h0 の L) を使わない"]
    clone = clone_project(proj)  # type: ignore[arg-type]
    apply_move(clone, drops[0])
    assert not clone.params["h0:L:md_r"].vary and clone.params["h0:L:md_r"].value == 1.0
    # 足す手は、問題の有無によらず全部出る(表面粗さは負の U が無くても)
    kinds = {m.kind for m in moves}
    assert {"asymmetry", "roughness", "polarization", "background"} <= kinds
    assert not any(m.kind == "po" for m in moves)  # 配向はもう使っている


# ---------------------------------------------------------------- 通し
def test_starts_return_to_the_same_solution_on_a_correct_model() -> None:
    proj = _refined(_synthetic())
    before = proj.snapshot()
    lines: list[str] = []
    res = stability_check(proj, starts=4, models=False, progress=lines.append)
    assert proj.snapshot() == before  # 点検はプロジェクトを書き換えない
    assert [s.status for s in res.starts] == ["same"] * 4
    assert res.models == [] and res.better is None
    assert res.start_flagged == []
    assert max((s.ratio or 0.0) for s in res.start_spread) < 0.5
    text = res.summary()
    assert "4 回とも同じ残差に戻りました" in text and "でそろっています" in text
    assert any(line.startswith("基準: Rwp") for line in lines)
    assert sum("初期値を変えた解き直し" in line for line in lines) == 4
    # 同じ種なら同じ結果
    again = stability_check(proj, starts=4, models=False)
    assert [s.increase for s in again.starts] == [s.increase for s in res.starts]
    other = stability_check(proj, starts=4, models=False, seed=7)
    assert [s.values for s in other.starts] != [s.values for s in res.starts]


def test_missing_correction_shows_up_as_a_better_model() -> None:
    proj = _refined(_synthetic(po_r=0.75))
    proj.vary("L:La:uiso", "L:B:uiso")
    proj.refine(max_cycles=20)
    res = stability_check(proj, starts=0, models=True)
    assert res.starts == []
    better = [m for m in res.models if m.status == "better"]
    assert any("選択配向 (100)" in m.title for m in better), [
        (m.title, m.status) for m in res.models
    ]
    assert "を足すと有意に良くなります" in res.summary()
    # 配向を入れると U が動く(配向の無いモデルの U は、配向の分を吸っていた)
    assert any(s.name.endswith(":uiso") for s in res.model_flagged), [
        s.text() for s in res.model_spread
    ]


def test_dropping_a_needed_correction_is_reported_with_the_value_it_supports() -> None:
    proj = _with_orientation()
    res = stability_check(proj, starts=0, models=True)  # type: ignore[arg-type]
    drop = next(m for m in res.models if m.kind == "drop")
    assert drop.status == "worse" and drop.delta_free == -1 and drop.moved is not None
    assert "は残差が有意に悪くなります" in res.summary()
    assert "この補正が正しいことを前提にしています" in res.summary()
    record = res.record()
    assert "補正モデルを変えた解き直し(全部):" in record and drop.title in record


def _with_altered_models(
    monkeypatch: pytest.MonkeyPatch, kind: str, change: Callable[[object], object]
) -> None:
    """補正モデルを変えた解き直しのうち、kind(drop か add)のものの結果を change で書き換える。"""
    real = reliability._variant

    def variant(clone: Project, move: Move, *args: object, **kwargs: object) -> object:
        out = real(clone, move, *args, **kwargs)  # type: ignore[arg-type]
        is_drop = move.kind in ("drop", "drop_po")
        return change(out) if is_drop == (kind == "drop") else out

    monkeypatch.setattr(reliability, "_variant", variant)


def test_an_added_correction_that_ends_with_a_larger_residual_is_not_comparable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """補正を足したのに残差が増えた解き直しは、悪い所で止まったもの。「差なし」に入れない。

    以前は、有意に良くならなければどれだけ悪くなっても「残差に有意な差なし」とし、その回の値を
    「残差が有意に変わらないモデルのあいだの値の幅」に混ぜていた。
    """

    def worse(out: object) -> object:
        after = dataclasses.replace(out.after, ssq=1.5 * out.after.ssq)  # type: ignore[attr-defined]
        values = {k: 2.0 * v for k, v in out.values.items()}  # type: ignore[attr-defined]
        return dataclasses.replace(out, ssq=after.ssq, after=after, values=values)  # type: ignore[type-var]

    _with_altered_models(monkeypatch, "add", worse)
    res = stability_check(_refined(_synthetic()), starts=0, models=True)
    added = [m for m in res.models if m.kind == "add"]
    assert {m.status for m in added} <= {"worse", "implausible"}
    worst = next(m for m in added if m.status == "worse")
    assert not any(m.comparable for m in added)
    assert res.model_spread == []
    assert "変数を足したのに残差が増えた" in worst.status_text()


def test_dropping_a_correction_that_gives_impossible_values_is_not_comparable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """補正をやめても残差が変わらなくても、あり得ない値が新しく出たモデルの値は、幅に混ぜない。"""

    def implausible(out: object) -> object:
        issue = Issue("neg_adp", "L:B:uiso", True, "L:B:uiso が負")
        issues = [*out.after.issues, issue]  # type: ignore[attr-defined]
        after = dataclasses.replace(out.after, issues=issues)  # type: ignore[attr-defined]
        return dataclasses.replace(out, after=after)  # type: ignore[type-var]

    proj = _refined(_synthetic())  # 配向の無いデータ: 配向をやめても残差は変わらない
    apply_move(proj, Move("po", (0, "L", (1, 0, 0), 0.99)))
    proj.refine(max_cycles=20)
    plain = next(m for m in stability_check(proj, starts=0, models=True).models if m.kind == "drop")
    assert plain.status == "same" and plain.comparable
    _with_altered_models(monkeypatch, "drop", implausible)
    drop = next(m for m in stability_check(proj, starts=0, models=True).models if m.kind == "drop")
    assert drop.status == "implausible" and not drop.comparable
    assert "L:B:uiso が負" in drop.status_text()


def _exact_project() -> Project:
    """観測が計算とぴったり同じ(残差 0)で、効いている配向 r = 0.8 を動かしているプロジェクト。"""
    proj = Project("exact")
    site = AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)
    structure = Structure(Lattice.cubic(3.524), SpaceGroup.from_symbol("Fm-3m"), [site], name="Ni")
    proj.add_phase(structure, name="Ni")
    x = np.linspace(20.0, 80.0, 1501)
    h = proj.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.01),
        background=ChebyshevBackground([10.0], 20.0, 80.0),
    )
    apply_move(proj, Move("po", (0, "Ni", (1, 0, 0), 0.8)))
    proj.vary("h0:Ni:scale")
    proj.invalidate_results()
    h.data.y[:] = proj.calculate(0).y_calc
    proj.invalidate_results()
    return proj


def test_a_perfect_fit_can_be_checked() -> None:
    """残差がちょうど 0 のデータでも ZeroDivisionError にならず、点検が最後まで進む。"""
    proj = _exact_project()
    res = stability_check(proj, starts=2, models=True, jobs=1)
    assert res.rwp == 0.0 and len(res.starts) == 2
    assert {m.kind for m in res.models} == {"add", "drop"}
    for run in (*res.starts, *res.models):
        # 残差 0 からの増減は、同じ完全一致(0)か、それより悪い(無限大)かのどちらか
        assert run.status != "failed" and run.increase in (0.0, math.inf), run
        assert run.increase == (0.0 if run.rwp <= EXACT_RWP else math.inf), run
        assert run.status != ("worse" if run.increase == 0.0 else "same"), run
    drop = next(m for m in res.models if m.kind == "drop")
    assert drop.status == "worse" and drop.increase == math.inf  # 配向はデータに効いている
    assert "nan" not in res.record()


def test_restarts_of_noise_free_data_return_to_the_same_solution() -> None:
    """雑音の無い計算データの解き直しは 0 の手前(Rwp が 10⁻⁸ くらい)で止まる。別の最小ではない。

    残差がちょうど 0 でなく、その程度に残った状態から始めても同じ(以前は「今の解より良い解が
    見つかりました(0.000% → 0.000%)」と出た)。
    """
    proj = _exact_project()
    proj.vary("Ni:cell:a", "h0:inst:w", "h0:bkg:*")
    for _ in range(2):
        res = stability_check(proj, starts=3, models=False, jobs=1)
        assert [(s.status, s.increase) for s in res.starts] == [("same", 0.0)] * 3
        assert res.better is None and res.rwp <= EXACT_RWP
        proj.params["Ni:cell:a"].value += 1e-3
        proj.params.apply_all()
        proj.refine(max_cycles=20)
        assert proj.rfactors()["total"].rwp > 0.0


def test_starts_from_a_perfect_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """基準の残差が 0 のとき、0 に戻った回は「同じ」、0 でない所で止まった回は「悪い」。"""
    ends = {0: (0.0, 0.0), 1: (1e-20, 1e-14), 2: (3.0, 0.05)}  # 種 → (残差二乗和, Rwp)
    real = reliability._restart

    def restart(clone: Project, seed: int, *args: object, **kwargs: object) -> object:
        ssq, rwp = ends[seed]
        out = real(clone, seed, *args, **kwargs)  # type: ignore[arg-type]
        return dataclasses.replace(out, ssq=ssq, rwp=rwp)

    monkeypatch.setattr(reliability, "_restart", restart)
    res = stability_check(_exact_project(), starts=3, models=False)
    assert [(s.status, s.increase) for s in res.starts] == [
        ("same", 0.0),
        ("same", 0.0),
        ("worse", math.inf),
    ]
    assert res.better is None and "Rwp 5.000% で止まった回がある" in res.summary()


@pytest.mark.parametrize("kind", ["add", "drop"])
@pytest.mark.parametrize(
    ("ssq", "rwp", "status", "increase"),
    [(0.0, 0.0, "same", 0.0), (1e-20, 1e-14, "same", 0.0), (3.0, 0.05, "worse", math.inf)],
)
def test_models_from_a_perfect_fit(
    monkeypatch: pytest.MonkeyPatch, kind: str, ssq: float, rwp: float, status: str, increase: float
) -> None:
    """補正を足した・やめたモデルも同じ。あり得ない値が新しく出たものは、残差が 0 でも比べない。

    残差が悪くなり、あり得ない値も出たときは、足した補正では「あり得ない値」、やめた補正では
    「悪い」を優先する(やめて悪くなるのは、その補正が要るということ)。
    """

    def ends_at(issues: list[Issue]) -> Callable[[object], object]:
        def change(out: object) -> object:
            after = dataclasses.replace(out.after, ssq=ssq, rwp=rwp, issues=issues)  # type: ignore[attr-defined]
            return dataclasses.replace(out, ssq=ssq, rwp=rwp, after=after)  # type: ignore[type-var]

        return change

    proj = _exact_project()
    with monkeypatch.context() as m:
        _with_altered_models(m, kind, ends_at([]))
        res = stability_check(proj, starts=0, models=True)
    runs = [r for r in res.models if r.kind == kind]
    assert runs and all((r.status, r.increase) == (status, increase) for r in runs), runs
    with monkeypatch.context() as m:
        _with_altered_models(m, kind, ends_at([Issue("neg_adp", "Ni:Ni1:uiso", True, "負")]))
        res = stability_check(proj, starts=0, models=True)
    expected = "worse" if kind == "drop" and status == "worse" else "implausible"
    runs = [r for r in res.models if r.kind == kind]
    assert runs and all((r.status, r.increase) == (expected, increase) for r in runs), runs


def test_errors_and_cancel() -> None:
    with pytest.raises(ValueError, match="先に精密化"):
        stability_check(_project(_synthetic()))
    proj = _refined(_synthetic())
    with pytest.raises(CheckCancelled):
        stability_check(proj, cancel=lambda: True)


def test_cli_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from kaisetsu.cli import main
    from kaisetsu.io.project import save_project

    path = tmp_path / "p.kaisetsu.json"
    save_project(_refined(_synthetic()), path)
    rec = tmp_path / "check.txt"
    args = ["check", str(path), "--starts", "2", "--no-models", "--jobs", "1"]
    assert main([*args, "--record", str(rec)]) == 0
    out = capsys.readouterr().out
    assert "結果の確かさの点検(Rwp" in out and "2 回とも同じ残差に戻りました" in out
    assert "初期値を変えた解き直し(全部):" in rec.read_text(encoding="utf-8")


@pytest.mark.slow
def test_check_in_other_processes_gives_the_same_result() -> None:
    proj = _refined(_synthetic(po_r=0.75))
    one = stability_check(proj, starts=3, jobs=1)
    lines: list[str] = []
    two = stability_check(proj, starts=3, jobs=2, progress=lines.append)
    assert not any("順に" in line for line in lines), lines
    assert [(s.status, s.increase) for s in two.starts] == [
        (s.status, s.increase) for s in one.starts
    ]
    assert [(m.title, m.status, m.increase) for m in two.models] == [
        (m.title, m.status, m.increase) for m in one.models
    ]
