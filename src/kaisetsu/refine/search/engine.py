"""じっくり自動探索の本体(ROADMAP Phase 8)。

    初期精密化 → 評価 → 手の候補 → 候補を複製の上で試す → 有意に良くなった最良の手を採る → 評価へ
                                           → どれも通らない: 良い手の組み合わせを 1 回試す → 止める

試行はプロジェクトの複製(`clone_project`、保存形式を経由した独立なコピー)で行い、採った試行の
中身を呼び出し側のプロジェクトに取り込む(`_adopt`)。呼び出し側が持っている Project のまま最良の
状態が返る。段階 1 では候補を順に試す(段階 2 でプロセス並列にする)。
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from kaisetsu.i18n import tr
from kaisetsu.refine.search.assess import Assessment, assess
from kaisetsu.refine.search.criteria import ALPHA, Verdict, judge
from kaisetsu.refine.search.moves import Move, apply_move, propose

if TYPE_CHECKING:
    from kaisetsu.refine.project import Project

#: 探索の既定の時間の上限 [s]
DEFAULT_TIME_BUDGET = 600.0
#: 手を採る回数の上限
DEFAULT_MAX_ROUNDS = 20
#: 試行 1 回の最小二乗の反復回数の上限
DEFAULT_MAX_CYCLES = 20
#: 1 つのヒストグラムに足すハンプの上限(recipe のハンプの試行と同じ)
MAX_HUMPS = 3
#: 改善がほぼ同じ(Σw(y_o − y_c)² の差がこの割合以内)なら、候補表で先に並んだ手を採る
TIE_TOLERANCE = 0.005


@dataclass
class SearchStep:
    """試行 1 回の記録。"""

    round: int
    """何回目の評価の候補か(0 から)"""
    move: Move
    rwp_before: float
    rwp_after: float
    n_free_before: int
    n_free_after: int
    accepted: bool
    adopted: bool
    """候補のうち実際に採ったもの"""
    reason: str
    seconds: float

    def line(self) -> str:
        mark = tr("[採用]") if self.adopted else (tr("[通過]") if self.accepted else tr("[不採用]"))
        d = self.n_free_after - self.n_free_before
        rwp = (
            f"Rwp {100 * self.rwp_before:.2f} → {100 * self.rwp_after:.2f}%"
            if math.isfinite(self.rwp_after)
            else "Rwp —"
        )
        return tr(
            "{mark} {title}: {rwp}、変数 {delta:+d}、{reason}({seconds:.1f} 秒)",
            mark=mark,
            title=self.move.title,
            rwp=rwp,
            delta=d,
            reason=self.reason,
            seconds=self.seconds,
        )


@dataclass
class SearchResult:
    """自動探索の結果。"""

    initial: Assessment
    """初期精密化のあとの評価"""
    final: Assessment
    steps: list[SearchStep] = field(default_factory=list)
    stopped: str = ""
    """止まった理由"""
    seconds: float = 0.0

    @property
    def adopted(self) -> list[SearchStep]:
        return [s for s in self.steps if s.adopted]

    def summary(self) -> str:
        lines = [
            tr("じっくり自動探索の結果({stopped})", stopped=self.stopped),
            "  "
            + tr(
                "Rwp {initial:.2f}%(初期精密化)→ {final:.2f}%、"
                "変数 {n_initial} → {n_final}、試行 {n_trials} 回、{seconds:.0f} 秒",
                initial=100 * self.initial.rwp,
                final=100 * self.final.rwp,
                n_initial=self.initial.n_free,
                n_final=self.final.n_free,
                n_trials=len(self.steps),
                seconds=self.seconds,
            ),
        ]
        if self.adopted:
            lines.append("  " + tr("採った手:"))
            for k, s in enumerate(self.adopted, 1):
                lines.append(
                    "    "
                    + tr(
                        "{k}. {title}: Rwp {before:.2f} → {after:.2f}%({reason})",
                        k=k,
                        title=s.move.title,
                        before=100 * s.rwp_before,
                        after=100 * s.rwp_after,
                        reason=s.reason,
                    )
                )
        else:
            lines.append("  " + tr("採った手はありません(初期精密化のままが最良)"))
        rest = [i for i in self.final.issues if i.hard]
        if rest:
            lines.append("  " + tr("残った問題:"))
            lines.extend(f"    - {i.message}" for i in rest[:8])
        return "\n".join(lines)


@dataclass
class _Trial:
    move: Move
    clone: Project | None
    after: Assessment | None
    verdict: Verdict
    seconds: float


def _trial(
    project: Project, move: Move, before: Assessment, alpha: float, max_cycles: int
) -> _Trial:
    """手を複製に当てて全部の自由な変数で精密化し、判定する。"""
    from kaisetsu.io.project import clone_project

    t0 = time.perf_counter()
    clone = clone_project(project)
    try:
        apply_move(clone, move)
        clone.refine(max_cycles=max_cycles)
        after = assess(clone)
    except Exception as exc:  # 試行の失敗で探索全体を止めない(中止の例外は BaseException で通る)
        verdict = Verdict(False, tr("精密化でエラー({error})", error=exc), 0, float("nan"))
        return _Trial(move, None, None, verdict, time.perf_counter() - t0)
    return _Trial(move, clone, after, judge(before, after, alpha=alpha), time.perf_counter() - t0)


def _adopt(project: Project, other: Project) -> None:
    """project の中身を other(採った試行の複製)のものに入れ替える。

    呼び出し側(GUI・CLI・スクリプト)が持っている Project のまま結果を返すため。パラメータの
    setter は other の相・ヒストグラムを指しているが、それらも一緒に移るので食い違わない。
    ログは元のものに試行の分を足す(複製は保存形式を経由するのでログも複製されている)。
    """
    log = project.log
    new_lines = other.log[len(log) :] if other.log[: len(log)] == log else []
    project.__dict__.clear()
    project.__dict__.update(other.__dict__)
    project.log = log + new_lines


def _choose(ok: list[_Trial]) -> _Trial:
    """通過した試行から採るもの: 解けた問題の多い順、同じなら残差の小さい順。

    残差の差が TIE_TOLERANCE 以内なら候補表で先に並んだ手(物理的に自然な順に並べてある。
    選択配向なら板・針のよくある向き)を採る。僅差で別の軸を選ぶと初心者が戸惑う。
    """
    top = max(t.verdict.resolved for t in ok)
    pool = [t for t in ok if t.verdict.resolved == top and t.after is not None]
    best_ssq = min(t.after.ssq for t in pool if t.after is not None)
    for t in pool:  # 候補表の順
        if t.after is not None and t.after.ssq <= best_ssq * (1.0 + TIE_TOLERANCE):
            return t
    return pool[0]


def _slot(move: Move) -> str:
    """同時に当てられない手の組を見分ける名前(同じ相の配向の軸は 1 つだけ)。"""
    if move.kind == "po":
        i, pname, _axis = move.args
        return f"po:{i}:{pname}"
    return move.key


def _filter(project: Project, moves: list[Move]) -> list[Move]:
    out: list[Move] = []
    for m in moves:
        if m.kind == "hump" and len(project.histograms[int(m.args[0])].humps) >= MAX_HUMPS:
            continue
        out.append(m)
    return out


def _combo(trials: list[_Trial]) -> Move | None:
    """単独では有意に届かなかったが良くなった手(変数を足すもの)の上位 2 つの組み合わせ。"""
    near = sorted(
        (
            t
            for t in trials
            if t.after is not None
            and not t.verdict.accepted
            and not t.verdict.new_problems
            and math.isfinite(t.verdict.gain)
            and t.verdict.gain > 0.0
            and t.move.kind not in ("fix", "combo")
        ),
        key=lambda t: -t.verdict.gain,
    )
    picked: list[Move] = []
    slots: set[str] = set()
    for t in near:
        s = _slot(t.move)
        if s in slots:
            continue
        picked.append(t.move)
        slots.add(s)
        if len(picked) == 2:
            break
    if len(picked) < 2:
        return None
    return Move(
        "combo",
        tuple(picked),
        tr("組み合わせ: {moves}", moves=" + ".join(m.title for m in picked)),
        tr("単独では有意に届かなかった良い手を一緒に試す(別の戦略)"),
    )


def auto_search(
    project: Project,
    *,
    initial: str = "standard",
    recipe_options: Mapping[str, Any] | None = None,
    time_budget: float = DEFAULT_TIME_BUDGET,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    max_cycles: int = DEFAULT_MAX_CYCLES,
    alpha: float = ALPHA,
    progress: Callable[[str], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> SearchResult:
    """じっくり自動探索: 状態を評価し、候補の手を試して、有意に良くなった手だけを採る。

    Args:
        project: 相とヒストグラムの入ったプロジェクト。最良の状態がこのプロジェクトに入って返る
        initial: 初期精密化。"standard" は標準手順(`standard_recipe`)、"current" は今の
            チェックのまま精密化する(精密化済みのプロジェクトから探索を続けるとき)
        recipe_options: 標準手順に渡す引数(coordinates、adp など)
        time_budget: 時間の上限 [s](試行の区切りで確かめる)
        max_rounds: 手を採る回数の上限
        max_cycles: 試行 1 回の最小二乗の反復回数の上限
        alpha: 変数を足す手の検定の有意水準(`criteria.judge`)
        progress: 経過の 1 行ずつを受け取る関数
        cancel: 真を返したら試行の区切りで止める
    """
    from kaisetsu.refine.recipe import standard_recipe

    t0 = time.perf_counter()

    def say(text: str) -> None:
        project.log.append(tr("自動探索: {text}", text=text))
        if progress is not None:
            progress(text)

    if initial == "standard":
        say(tr("初期精密化(標準手順)"))
        standard_recipe("*", "h*", **dict(recipe_options or {})).run(project)
    elif initial != "current":
        raise ValueError(
            tr("initial は 'standard' か 'current' です: {initial!r}", initial=initial)
        )
    if not project.params.free():
        raise ValueError(tr("精密化する変数がありません(チェックを入れるか initial='standard')"))
    # 比べる基準を収束させておく(試行は全部の自由な変数で精密化し直すので、基準が途中だと
    # 何もしない手でも「良くなった」ように見える)
    project.refine(max_cycles=max_cycles)
    a = assess(project)
    first = a
    say(
        tr(
            "初期精密化のあと Rwp {rwp:.2f}%、変数 {n_free}、有効データ数 "
            "{n_eff:.0f}(点 {n_obs}、Durbin–Watson d = {dw:.2f})",
            rwp=100 * a.rwp,
            n_free=a.n_free,
            n_eff=a.n_eff,
            n_obs=a.n_obs,
            dw=a.durbin_watson,
        )
    )
    steps: list[SearchStep] = []
    stopped = ""
    rounds = 0
    combo_tried: set[str] = set()
    while True:
        if cancel is not None and cancel():
            stopped = tr("中止しました")
            break
        if time.perf_counter() - t0 > time_budget:
            stopped = tr("時間の上限 {budget:.0f} 秒に達しました", budget=time_budget)
            break
        if rounds >= max_rounds:
            stopped = tr("手を採る回数の上限 {rounds} に達しました", rounds=max_rounds)
            break
        hard = [i for i in a.issues if i.hard]
        if hard:
            listed = "; ".join(i.message for i in hard[:4]) + ("…" if len(hard) > 4 else "")
            say(tr("問題: {problems}", problems=listed))
        moves = _filter(project, propose(project, a))
        if not moves:
            stopped = tr("試す手が残っていません")
            break
        say(tr("{n} 個の手を試します", n=len(moves)))
        trials: list[_Trial] = []
        for mv in moves:
            if cancel is not None and cancel():
                break
            if time.perf_counter() - t0 > time_budget:
                break
            t = _trial(project, mv, a, alpha, max_cycles)
            trials.append(t)
            steps.append(_step(rounds, t, a))
            say(steps[-1].line())
        ok = [t for t in trials if t.verdict.accepted and t.clone is not None]
        if not ok:
            combo = _combo(trials)
            if combo is not None and combo.key not in combo_tried:
                combo_tried.add(combo.key)
                t = _trial(project, combo, a, alpha, max_cycles)
                trials.append(t)
                steps.append(_step(rounds, t, a))
                say(steps[-1].line())
                if t.verdict.accepted and t.clone is not None:
                    ok = [t]
        if not ok:
            if cancel is not None and cancel():
                stopped = tr("中止しました")
            elif time.perf_counter() - t0 > time_budget:
                stopped = tr("時間の上限 {budget:.0f} 秒に達しました", budget=time_budget)
            else:
                stopped = tr("どの手でも有意に良くならないので止めました")
            break
        best = _choose(ok)
        assert best.clone is not None and best.after is not None
        for s in reversed(steps):
            if s.move is best.move and s.round == rounds:
                s.adopted = True
                break
        _adopt(project, best.clone)
        a = best.after
        rounds += 1
        say(
            tr(
                "採用: {title}(Rwp {rwp:.2f}%、変数 {n_free})",
                title=best.move.title,
                rwp=100 * a.rwp,
                n_free=a.n_free,
            )
        )
    final = assess(project)
    result = SearchResult(first, final, steps, stopped, time.perf_counter() - t0)
    say(stopped)
    return result


def _step(rounds: int, t: _Trial, before: Assessment) -> SearchStep:
    after_rwp = t.after.rwp if t.after is not None else float("nan")
    after_n = t.after.n_free if t.after is not None else before.n_free
    return SearchStep(
        round=rounds,
        move=t.move,
        rwp_before=before.rwp,
        rwp_after=after_rwp,
        n_free_before=before.n_free,
        n_free_after=after_n,
        accepted=t.verdict.accepted,
        adopted=False,
        reason=t.verdict.reason,
        seconds=t.seconds,
    )
