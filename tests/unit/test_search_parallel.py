"""じっくり自動探索の段階 2: 候補を別プロセスで同時に試す、試行の途中で止める(ROADMAP Phase 8)。

- 別プロセスの試行は、同じプロセスの試行と同じ計算で、探索の結果も順に試したときと同じ。
- 中止は最小二乗の反復ごとに効く。初期精密化の途中なら `SearchCancelled`、探索に入ってからなら
  そこまでの最良の状態を結果にする。時間の上限も試行の途中で効く。
- 子プロセスが落ちたら、残りは順に試す。
"""

from __future__ import annotations

import os
import re
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from kaisetsu.io.project import clone_project, project_from_dict, project_to_dict
from kaisetsu.refine import profile_scan as profile_scan_mod
from kaisetsu.refine.profile_scan import profile_scan
from kaisetsu.refine.search import (
    Assessment,
    SearchCancelled,
    SearchStep,
    assess,
    default_jobs,
    propose,
    stability_check,
)
from kaisetsu.refine.search import engine as engine_mod
from kaisetsu.refine.search import reliability as reliability_mod
from kaisetsu.refine.search.criteria import ALPHA
from kaisetsu.refine.search.engine import (
    _correlation_caution,
    _trial,
    _trial_remote,
    auto_search,
)
from kaisetsu.refine.search.parallel import MAX_DEFAULT_JOBS, TrialPool
from tests.unit.test_search import _project, _refined, _synthetic


def _signature(steps: list[SearchStep]) -> list[tuple[Any, ...]]:
    return [(s.move.key, s.rwp_after, s.accepted, s.adopted, s.reason_text()) for s in steps]


def test_default_jobs_is_within_bounds() -> None:
    assert 1 <= default_jobs() <= MAX_DEFAULT_JOBS


def test_trial_from_saved_form_matches_trial_in_process() -> None:
    """別プロセスに渡す形(保存形式の辞書)での試行は、複製をその場で作る試行と同じ結果。"""
    proj = _refined(_synthetic(po_r=0.75))
    a = assess(proj)
    move = next(m for m in propose(proj, a) if m.kind == "po")
    here = _trial(proj, move, a, ALPHA, 20)
    saved, after, verdict, _seconds, notes = _trial_remote(
        project_to_dict(proj), move, a, ALPHA, 20
    )
    assert here.clone is not None and here.after is not None
    assert saved is not None and after is not None
    assert verdict == here.verdict and notes == here.notes
    assert after.ssq == here.after.ssq and after.free == here.after.free
    back = project_from_dict(saved)
    assert back.snapshot() == here.clone.snapshot()
    assert back.last_fit is not None and back.last_fit.names == here.clone.last_fit.names  # type: ignore[union-attr]


def test_cancel_during_the_initial_refinement_raises() -> None:
    proj = _refined(_synthetic())
    with pytest.raises(SearchCancelled):
        auto_search(proj, initial="current", cancel=lambda: True)


def test_cancel_between_trials_keeps_the_trials_done_so_far() -> None:
    proj = _refined(_synthetic(po_r=0.75))
    seen: list[SearchStep] = []
    res = auto_search(proj, initial="current", cancel=lambda: len(seen) >= 2, on_step=seen.append)
    assert res.stopped == "中止しました"
    assert len(res.steps) == 2
    # 採った試行は on_step にもう一度(adopted が真で)来る
    assert len(seen) == 2 + len(res.adopted)


def test_cancel_inside_a_trial_discards_that_trial() -> None:
    """探索に入ってからの中止は反復ごとに効き、途中の試行は捨てて、基準の状態を結果にする。"""
    proj = _refined(_synthetic(po_r=0.75))
    state = {"started": False, "calls": 0}

    def progress(line: str) -> None:
        if "手を試します" in line:
            state["started"] = True

    def cancel() -> bool:
        if not state["started"]:
            return False
        state["calls"] += 1
        return state["calls"] >= 2  # 1 回目は試行を始める前の確認、2 回目は試行の最初の反復

    res = auto_search(proj, initial="current", progress=progress, cancel=cancel)
    assert res.stopped == "中止しました"
    assert res.steps == []
    assert res.final.rwp == pytest.approx(res.initial.rwp, rel=1e-12)


def test_time_budget_stops_the_search_after_the_initial_refinement() -> None:
    proj = _refined(_synthetic())
    res = auto_search(proj, initial="current", time_budget=0.0)
    assert "時間の上限" in res.stopped and res.steps == []


def test_on_step_reports_every_trial_and_the_adoption() -> None:
    proj = _refined(_synthetic(po_r=0.75))
    seen: list[tuple[int, bool]] = []
    res = auto_search(
        proj, initial="current", max_rounds=1, on_step=lambda s: seen.append((id(s), s.adopted))
    )
    assert res.adopted, res.summary()
    ids = [i for i, _adopted in seen]
    # 試行ごとに 1 回ずつ、採った試行だけもう 1 回(そのとき adopted が真)
    assert len(seen) == len(res.steps) + 1
    assert seen[-1] == (id(res.adopted[0]), True)
    assert ids.count(id(res.adopted[0])) == 2
    assert all(not adopted for _i, adopted in seen[:-1])


class _BrokenPool:
    """子プロセスがすぐ落ちる入れ物(本物のプロセスは起こさない)。"""

    def __init__(self, jobs: int) -> None:
        self.jobs = jobs
        self.aborted = False

    def warm_up(self) -> None:
        pass

    def submit(self, fn: Any, *args: Any) -> Future[Any]:
        f: Future[Any] = Future()
        f.set_exception(BrokenProcessPool("worker died"))
        return f

    def abort(self) -> None:
        self.aborted = True

    def close(self) -> None:
        pass


def test_falls_back_to_trying_in_order_when_the_pool_breaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _synthetic(po_r=0.75)
    ref = auto_search(_refined(data), initial="current", max_rounds=1)
    pools: list[_BrokenPool] = []

    def make(jobs: int) -> _BrokenPool:
        pools.append(_BrokenPool(jobs))
        return pools[-1]

    monkeypatch.setattr(engine_mod, "TrialPool", make)
    lines: list[str] = []
    res = auto_search(
        _refined(data), initial="current", max_rounds=1, jobs=4, progress=lines.append
    )
    assert pools and pools[0].aborted
    assert any("残りは順に試します" in line for line in lines), lines
    assert _signature(res.steps) == _signature(ref.steps)


def test_a_broken_pool_without_a_message_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """文の無い例外でも、「(…)」の中が空にならない(例外の種類の名前を出す)。"""

    class Silent(_BrokenPool):
        def submit(self, fn: Any, *args: Any) -> Future[Any]:
            f: Future[Any] = Future()
            f.set_exception(BrokenProcessPool())
            return f

    monkeypatch.setattr(engine_mod, "TrialPool", Silent)
    monkeypatch.setattr(profile_scan_mod, "TrialPool", Silent)
    monkeypatch.setattr(reliability_mod, "TrialPool", Silent)
    proj = _refined(_synthetic(po_r=0.75))
    lines: list[str] = []
    auto_search(clone_project(proj), initial="current", max_rounds=1, jobs=2, progress=lines.append)
    profile_scan(proj, "L:cell:a", n_points=3, extend=False, jobs=2, progress=lines.append)
    stability_check(proj, starts=2, models=False, jobs=2, progress=lines.append)
    told = [line for line in lines if "別のプロセスでの" in line]
    assert len(told) == 3 and all("(BrokenProcessPool)" in line for line in told), told


def test_pool_that_fails_to_start_is_cleaned_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """子プロセスを起こす途中で失敗したら、起きた分を片付けてから例外を通す。

    以前は入れ物を捨てるだけだったので、先に起きた子プロセスが残ることがあった。
    """
    pool = TrialPool(2)
    inner = pool._pool
    assert inner is not None
    ended: list[str] = []

    def submit(*_args: Any) -> Future[Any]:
        raise OSError("no more processes")

    monkeypatch.setattr(inner, "submit", submit)
    monkeypatch.setattr(inner, "terminate_workers", lambda: ended.append("done"), raising=False)
    with pytest.raises(OSError, match="no more processes"):
        pool.warm_up()
    assert ended == ["done"] and pool._pool is None


def test_pool_cannot_be_started_from_a_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """子プロセスの中から(保護の無いスクリプトが読み直されたとき)は、並列の探索を始めない。"""
    import multiprocessing

    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    with pytest.raises(RuntimeError, match="__main__"):
        TrialPool(2)


@pytest.mark.slow
def test_pool_runs_in_other_processes() -> None:
    pool = TrialPool(2)
    try:
        pids = {pool.submit(os.getpid).result(timeout=120) for _ in range(4)}
    finally:
        pool.close()
    assert os.getpid() not in pids


@pytest.mark.slow
def test_parallel_search_gives_the_same_result_as_in_order() -> None:
    data = _synthetic(po_r=0.75)
    one = _project(data)
    res_one = auto_search(one, time_budget=300, jobs=1)
    two = _project(data)
    lines: list[str] = []
    res_two = auto_search(two, time_budget=300, jobs=2, progress=lines.append)
    assert any("個ずつ同時に" in line for line in lines), lines
    assert not any("順に試します" in line for line in lines), lines
    assert _signature(res_two.steps) == _signature(res_one.steps)
    assert two.snapshot() == one.snapshot()
    assert res_two.final.rwp == res_one.final.rwp


@pytest.mark.slow
def test_cancel_with_a_pool_returns_without_waiting_for_the_trials() -> None:
    proj = _project(_synthetic(po_r=0.75))
    seen: list[SearchStep] = []
    res = auto_search(proj, time_budget=300, jobs=2, cancel=lambda: bool(seen), on_step=seen.append)
    assert res.stopped == "中止しました"
    assert 1 <= len(res.steps) <= 2


# ---------------------------------------------------------------- 記録と注意
def _assessment(free: set[str]) -> Assessment:
    return Assessment(
        ssq=1.0, n_obs=100, n_free=len(free), rwp=0.1, durbin_watson=2.0, free=frozenset(free)
    )


def test_caution_when_adopted_corrections_are_strongly_correlated() -> None:
    names = ["h0:P:scale", "h0:sample:rough_a", "h0:sample:rough_b", "h0:bkg:5"]
    corr = np.array(
        [
            [1.0, -0.96, 0.5, 0.0],
            [-0.96, 1.0, 0.995, 0.0],
            [0.5, 0.995, 1.0, 0.99],
            [0.0, 0.0, 0.99, 1.0],
        ]
    )
    proj: Any = SimpleNamespace(last_fit=SimpleNamespace(names=names, correlation=corr))
    first = _assessment({"h0:P:scale"})
    final = _assessment(set(names))
    text = _correlation_caution(proj, first, final)
    assert text is not None
    # 強い順に並ぶ。もとから動かしていた変数(スケール)との相関も入る
    assert text.index("+0.995") < text.index("+0.990") < text.index("-0.960")
    assert "残差は減ったが" in text and "言い切れない" in text
    # 背景の項どうしの相関は、補正の原因の話ではないので出さない
    only_bkg = _assessment({"h0:P:scale", "h0:bkg:5"})
    assert _correlation_caution(proj, first, only_bkg) is None
    # 相関が弱ければ何も出さない
    weak: Any = SimpleNamespace(last_fit=SimpleNamespace(names=names, correlation=np.eye(4)))
    assert _correlation_caution(weak, first, final) is None


def test_record_lists_the_conditions_and_every_trial() -> None:
    proj = _refined(_synthetic(po_r=0.75))
    res = auto_search(proj, initial="current", max_rounds=1, time_budget=120)
    assert res.conditions is not None
    assert (res.conditions.initial, res.conditions.max_rounds, res.conditions.jobs) == (
        "current",
        1,
        1,
    )
    text = res.record()
    lines = text.splitlines()
    assert lines[0].startswith("条件: 始め方 current、時間の上限 120 秒")
    assert lines[1].startswith("じっくり自動探索の結果")
    assert "試した手(順に):" in lines
    tried = lines[lines.index("試した手(順に):") + 1 :]
    assert len(tried) == len(res.steps)
    assert all(t.startswith("  1 回目 [") for t in tried)
    assert sum("[採用]" in t for t in tried) == len(res.adopted) == 1


@pytest.mark.slow
def test_cli_record_matches_the_api(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI の `--record` は API の `record()` と同じ内容(時間の数字を除く)。"""
    from kaisetsu.cli import main
    from kaisetsu.io.project import save_project

    data = _synthetic(po_r=0.75)
    path = tmp_path / "po.kaisetsu.json"
    save_project(_refined(data), path)
    rec = tmp_path / "record.txt"
    assert (
        main(["search", str(path), "--initial", "current", "--jobs", "1", "--record", str(rec)])
        == 0
    )
    capsys.readouterr()
    res = auto_search(_refined(data), initial="current")

    def no_times(text: str) -> str:
        return re.sub(r"[((][0-9.]+ 秒[))]|、[0-9]+ 秒", "", text)

    assert no_times(rec.read_text(encoding="utf-8")) == no_times(res.record())
