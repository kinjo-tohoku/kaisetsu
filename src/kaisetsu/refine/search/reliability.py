"""結果の確かさの点検: 初期値を変えた解き直しと、補正モデルを変えた解き直し。

ROADMAP Phase 8 の段階 3。

精密化の結果に付く esd は「この最小の近くで、このモデルが正しいとしたときの幅」である。ここでは
その前提を 2 つに分けて、実際に解き直して確かめる。

1. **初期値を変えた解き直し**: 自由な変数を全部、esd の何倍かの幅の乱数でずらしてから精密化し直す。
   同じ残差に戻るか、戻ったときの値が esd の範囲でそろうかを見る。戻らなければ最小が 1 つではなく、
   同じ残差で値がばらつくなら、その変数はデータで決まっていない。
2. **補正モデルを変えた解き直し**: いま使っている補正(選択配向、表面粗さ、非対称など)を 1 つずつ
   やめたモデルと、使っていない補正を 1 つずつ足したモデルで精密化し直す。残差が今のモデルと有意に
   変わらないモデルのあいだで、構造の値(格子定数、座標、変位パラメータ、占有率、重量分率)が
   どれだけ動くかを見る。esd より大きく動くなら、その値は補正の選び方に依存している。

2 つは別々に集計する(初期値への依存は精密化の問題、モデルへの依存はデータの情報量の問題で、対処が
違う)。「残差が同じ」「有意に変わらない」は、自動探索の採否と同じ F 検定(有効データ数で数える)で
決める。出典は `criteria` と `profile_scan` を参照。
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from kaisetsu.i18n import tr
from kaisetsu.refine.search.assess import Assessment, assess
from kaisetsu.refine.search.criteria import (
    ALPHA,
    MIN_DOF,
    f_critical,
    is_exact,
    judge,
    thresholds,
)
from kaisetsu.refine.search.moves import Move, apply_move, correction_variants
from kaisetsu.refine.search.parallel import TrialPool

if TYPE_CHECKING:
    from kaisetsu.refine.project import Project

#: 初期値をずらす幅(各変数の esd の何倍か。正規乱数の標準偏差)
PERTURB_SIGMA = 3.0
#: 解き直す回数の既定
DEFAULT_STARTS = 8
#: 「同じ残差」とみなす有意水準(1σ 相当。`profile_scan.ALPHA_SIGMA` と同じ)
ALPHA_SAME = 0.3173
#: 初期値を変えた解き直しで、戻った値の幅の半分が esd のこの倍を超えたら知らせる
START_SPREAD_FLAG = 1.0
#: 補正モデルを変えた解き直しで、値の動きが esd のこの倍を超えたら知らせる(系列相関で esd が
#: 狭く出る倍率の方が大きければそちらを使う)
MODEL_SPREAD_FLAG = 2.0
#: esd が無い変数をずらすときの幅(値の大きさに対する割合、値が 0 のときの絶対値)
FALLBACK_RELATIVE = 1.0e-3
FALLBACK_ABSOLUTE = 1.0e-4
#: 試行 1 回の最小二乗の反復回数の上限
DEFAULT_MAX_CYCLES = 20
#: 別プロセスの結果を待つ間、中止を確かめる間隔 [s]
POLL_SECONDS = 0.2
#: まとめに並べる変数の数の上限
MAX_LISTED = 6

_HISTOGRAM_PARAM = re.compile(r"^[hg]\d+:")


class CheckCancelled(Exception):
    """点検の途中で中止された。"""


class _Interrupted(BaseException):
    """精密化の途中の中止(`except Exception` を通り抜けるように BaseException)。"""


def structural_names(project: Project) -> list[str]:
    """自由な変数のうち、相の量(格子定数、座標、変位パラメータ、占有率)。

    名前の規則で見分ける: 相の量は「相:…」、ヒストグラムごとの量(装置、試料、背景、スケール、
    配向)は「h0:…」、PDF は「g0:…」。
    """
    return [p.name for p in project.params.free() if not _HISTOGRAM_PARAM.match(p.name)]


def _fractions(project: Project) -> dict[str, tuple[float, float | None]]:
    """2 相以上あるヒストグラムの重量分率(「重量分率 h0:相」 → (値, σ))。"""
    out: dict[str, tuple[float, float | None]] = {}
    for i in range(len(project.histograms)):
        try:
            fr = project.phase_fractions(i)
        except Exception:  # 点検の付け足しなので、出せなくても止めない
            continue
        if len(fr) < 2:
            continue
        for pname, (w, esd) in fr.items():
            out[tr("重量分率 h{hist}:{phase}", hist=i, phase=pname)] = (float(w), esd)
    return out


@dataclass(frozen=True)
class _Outcome:
    """解き直し 1 回の結果(別プロセスから返す形)。"""

    ssq: float
    rwp: float
    n_eff: float
    n_free: int
    values: dict[str, float]
    message: str = ""
    after: Assessment | None = None
    saved: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return math.isfinite(self.ssq)


def _collect(project: Project, names: Sequence[str]) -> dict[str, float]:
    values = {n: float(project.params[n].value) for n in names if n in project.params}
    values.update({k: v for k, (v, _e) in _fractions(project).items()})
    return values


def _relative_increase(base_ssq: float, other_ssq: float, other_rwp: float) -> float:
    """基準に対する残差二乗和の増加の割合。

    基準の残差がちょうど 0(計算から作った雑音の無いデータ)のときは割れないので、同じ完全一致
    (丸めの誤差だけが残ったものを含む)なら 0、それより悪ければ無限大にする。
    """
    if base_ssq > 0.0:
        return (other_ssq - base_ssq) / base_ssq
    return 0.0 if is_exact(other_ssq, other_rwp) else float("inf")


def _failed(exc: Exception) -> _Outcome:
    nan = float("nan")
    return _Outcome(nan, nan, nan, 0, {}, str(exc) or type(exc).__name__)


def _restart(
    clone: Project,
    seed: int,
    scale: float,
    names: Sequence[str],
    max_cycles: int,
    tick: Callable[[int, float], None] | None = None,
    keep: bool = False,
) -> _Outcome:
    """自由な変数を乱数でずらして精密化し直す。keep が真なら精密化後のプロジェクトも返す。"""
    try:
        rng = np.random.default_rng(seed)
        for p in clone.params.free():
            esd = float(p.esd) if p.esd is not None and math.isfinite(p.esd) and p.esd > 0 else 0.0
            width = esd or (FALLBACK_RELATIVE * abs(p.value) or FALLBACK_ABSOLUTE)
            value = float(p.value) + scale * width * float(rng.standard_normal())
            p.value = float(min(max(value, p.min), p.max))
        clone.params.evaluate_ties()
        clone.params.apply_all()
        clone.invalidate_results()
        clone.refine(max_cycles=max_cycles, progress=tick)
        a = assess(clone)
        saved = None
        if keep:
            from kaisetsu.io.project import project_to_dict

            saved = project_to_dict(clone)
        return _Outcome(a.ssq, a.rwp, a.n_eff, a.n_free, _collect(clone, names), "", a, saved)
    except Exception as exc:  # 1 回の失敗で点検を止めない(中止は BaseException で通る)
        return _failed(exc)


def _variant(
    clone: Project,
    move: Move,
    names: Sequence[str],
    max_cycles: int,
    tick: Callable[[int, float], None] | None = None,
) -> _Outcome:
    """補正を 1 つ変えたモデルで精密化し直す。"""
    try:
        apply_move(clone, move)
        clone.refine(max_cycles=max_cycles, progress=tick)
        a = assess(clone)
        return _Outcome(a.ssq, a.rwp, a.n_eff, a.n_free, _collect(clone, names), "", a)
    except Exception as exc:
        return _failed(exc)


def _restart_remote(
    payload: dict[str, Any], seed: int, scale: float, names: Sequence[str], max_cycles: int
) -> _Outcome:
    from kaisetsu.io.project import project_from_dict

    return _restart(project_from_dict(payload), seed, scale, names, max_cycles, keep=True)


def _variant_remote(
    payload: dict[str, Any], move: Move, names: Sequence[str], max_cycles: int
) -> _Outcome:
    from kaisetsu.io.project import project_from_dict

    return _variant(project_from_dict(payload), move, names, max_cycles)


@dataclass(frozen=True)
class Spread:
    """解き直したあいだでの、値 1 つの動き。"""

    name: str
    value: float
    esd: float | None
    low: float
    high: float
    where: str = ""
    """いちばん大きく動いたモデル(補正モデルを変えた解き直し)"""

    @property
    def shift(self) -> float:
        """基準の値からの最大の動き。"""
        return max(self.high - self.value, self.value - self.low, 0.0)

    @property
    def ratio(self) -> float | None:
        """最大の動き / esd(esd が無ければ None)。"""
        if self.esd is None or not (self.esd > 0.0 and math.isfinite(self.esd)):
            return None
        return self.shift / self.esd

    def _format(self) -> str:
        scale = self.esd if self.esd else max(self.high - self.low, abs(self.value) * 1e-6)
        decimals = (
            min(max(1 - math.floor(math.log10(scale)), 0), 12)
            if scale > 0.0 and math.isfinite(scale)
            else 6
        )
        return f".{decimals}f"

    def change_text(self) -> str:
        """ "LaB6:La:uiso が 0.0126 → -0.0303 に変わります(esd の 25 倍)"。"""
        f = self._format()
        other = self.low if self.value - self.low >= self.high - self.value else self.high
        body = tr(
            "{name} が {value} → {other} に変わります",
            name=self.name,
            value=format(self.value, f),
            other=format(other, f),
        )
        ratio = self.ratio
        return body + (tr("(esd の {ratio:.0f} 倍)", ratio=ratio) if ratio is not None else "")

    def text(self) -> str:
        f = self._format()
        ratio = self.ratio
        body = tr(
            "{name}: {value}(解き直すと {low} 〜 {high})",
            name=self.name,
            value=format(self.value, f),
            low=format(self.low, f),
            high=format(self.high, f),
        )
        if ratio is not None:
            body += tr("、動きは esd {esd} の {ratio:.1f} 倍", esd=f"{self.esd:.2g}", ratio=ratio)
        if self.where:
            body += tr("[{where}]", where=self.where)
        return body


@dataclass(frozen=True)
class StartRun:
    """初期値を変えた解き直し 1 回。"""

    index: int
    rwp: float
    increase: float
    """基準に対する残差の増加の割合(負なら基準より良い)"""
    status: str
    """ "same"(同じ残差に戻った)、"worse"、"better"、"failed" """
    message: str = ""
    values: dict[str, float] = field(default_factory=dict)

    def status_text(self) -> str:
        return {
            "same": tr("同じ残差に戻った"),
            "worse": tr("悪い残差で止まった"),
            "better": tr("もっと良い残差になった"),
            "failed": tr("精密化に失敗"),
        }[self.status]


@dataclass(frozen=True)
class ModelRun:
    """補正モデルを変えた解き直し 1 回。"""

    title: str
    kind: str
    """ "add"(補正を足した)か "drop"(補正をやめた) """
    delta_free: int
    rwp: float
    increase: float
    status: str
    """ "same"(残差に有意な差なし)、"better"、"worse"、"implausible"(あり得ない値)、"failed" """
    message: str = ""
    """あり得ない値の中身、失敗の理由"""
    values: dict[str, float] = field(default_factory=dict)
    moved: Spread | None = None
    """構造の値のうち、今のモデルからいちばん大きく(esd を単位に)動いたもの"""

    @property
    def comparable(self) -> bool:
        """残差が今のモデルと有意に変わらない(または良い)モデルで、あり得ない値も出ていない。"""
        return self.status in ("same", "better")

    def status_text(self) -> str:
        text = {
            "same": tr("残差に有意な差なし"),
            "better": tr("有意に良い"),
            "worse": tr("有意に悪い"),
            "implausible": tr("あり得ない値が出た"),
            "failed": tr("精密化に失敗"),
        }[self.status]
        return text + (f"({self.message})" if self.message else "")


@dataclass
class StabilityResult:
    """結果の確かさの点検の結果。"""

    rwp: float
    n_free: int
    need_same: float
    """「同じ残差」とみなす残差の増減の割合"""
    scale: float
    correlation_factor: float = 1.0
    starts: list[StartRun] = field(default_factory=list)
    start_spread: list[Spread] = field(default_factory=list)
    """同じ残差に戻った回のあいだでの値の幅(全部の自由な変数。動きの大きい順)"""
    models: list[ModelRun] = field(default_factory=list)
    model_spread: list[Spread] = field(default_factory=list)
    """残差が有意に変わらないモデルのあいだでの値の幅(構造の値と重量分率。動きの大きい順)"""
    seconds: float = 0.0
    better: Project | None = None
    """基準より有意に良い残差になった解き直しがあれば、そのプロジェクト(いちばん良いもの)"""
    chi2: float | None = None
    """基準の精密化の χ²"""
    base_parameters: dict[str, tuple[float, float | None, bool]] = field(default_factory=dict)
    """基準の精密化のあとの全パラメータ(名前 → 値、esd、精密化変数か)。esd は、固定したものと
    データに感度の無いものでは None"""

    # -- 初期値 --
    def count(self, status: str) -> int:
        return sum(1 for s in self.starts if s.status == status)

    @property
    def start_flagged(self) -> list[Spread]:
        return [s for s in self.start_spread if (s.ratio or 0.0) > START_SPREAD_FLAG]

    # -- モデル --
    @property
    def model_flag(self) -> float:
        return max(MODEL_SPREAD_FLAG, self.correlation_factor)

    @property
    def model_flagged(self) -> list[Spread]:
        return [s for s in self.model_spread if (s.ratio or 0.0) > self.model_flag]

    @property
    def comparable(self) -> list[ModelRun]:
        return [m for m in self.models if m.comparable]

    # -- 知らせる文(まとめと warnings で同じものを使う) --
    def _start_cautions(self) -> list[str]:
        """別の最小で止まった回、今の解より良くなった回があることの注意。"""
        out: list[str] = []
        worse = [s for s in self.starts if s.status == "worse"]
        if worse:
            out.append(
                tr(
                    "近くに別の最小があります(Rwp {rwp:.3f}% で止まった回がある)。"
                    "初期値によって結果が変わるので、値を読むときは注意してください",
                    rwp=100 * max(worse, key=lambda s: s.increase).rwp,
                )
            )
        better = [s for s in self.starts if s.status == "better"]
        if better:
            out.append(
                tr(
                    "今の解より良い解が見つかりました(Rwp {before:.3f}% → {after:.3f}%)。"
                    "今の解は最良ではありません",
                    before=100 * self.rwp,
                    after=100 * min(better, key=lambda s: s.increase).rwp,
                )
            )
        return out

    def _start_flag_text(self) -> str:
        return tr(
            "同じ残差に戻っても、値が esd より大きくばらつく変数が {n} 個あります"
            "(データで決まっていません):",
            n=len(self.start_flagged),
        )

    def _model_cautions(self) -> list[str]:
        """足すと有意に良くなる補正と、やめると値が大きく動く補正の注意。"""
        gains = [m for m in self.comparable if m.kind == "add" and m.status == "better"]
        out = [
            tr(
                "「{title}」を足すと有意に良くなります(Rwp {rwp:.3f}%)。"
                "じっくり自動探索で採るかを確かめてください",
                title=m.title,
                rwp=100 * m.rwp,
            )
            for m in gains[:3]
        ]
        # やめると有意に悪くなる補正が、どの値を支えているか
        for m in self.models:
            if m.kind != "drop" or m.status != "worse" or m.moved is None:
                continue
            if (m.moved.ratio or 0.0) <= self.model_flag:
                continue
            out.append(
                tr(
                    "「{title}」は残差が有意に悪くなります(Rwp {rwp:.3f}%)。そのとき {moved}。"
                    "この値は、この補正が正しいことを前提にしています",
                    title=m.title,
                    rwp=100 * m.rwp,
                    moved=m.moved.change_text(),
                )
            )
        return out

    def _model_flag_text(self) -> str:
        return tr(
            "そのあいだで esd の {flag:.1f} 倍より大きく動く値が {n} 個あります"
            "(補正の選び方に依存しています):",
            flag=self.model_flag,
            n=len(self.model_flagged),
        )

    def warnings(self) -> list[str]:
        """まとめのうち、注意が要ることだけを 1 件ずつ(問題が無ければ空)。CLI の --json で使う。"""

        def with_values(text: str, flagged: list[Spread]) -> str:
            return text + " " + "; ".join(s.text() for s in flagged[:MAX_LISTED])

        out = self._start_cautions()
        failed = self.count("failed")
        if failed:
            out.append(tr("精密化に失敗 {n} 回", n=failed))
        if self.start_flagged:
            out.append(with_values(self._start_flag_text(), self.start_flagged))
        out += self._model_cautions()
        if self.model_flagged:
            out.append(with_values(self._model_flag_text(), self.model_flagged))
        return out

    def start_lines(self) -> list[str]:
        n = len(self.starts)
        if not n:
            return []
        lines = [
            tr(
                "初期値を変えた解き直し({n} 回。自由な変数を全部、esd の {scale:g} 倍の幅の乱数で"
                "ずらしてから精密化)",
                n=n,
                scale=self.scale,
            )
        ]
        same, worse, better, failed = (self.count(k) for k in ("same", "worse", "better", "failed"))
        if same == n:
            lines.append("  " + tr("{n} 回とも同じ残差に戻りました", n=n))
        else:
            parts = [tr("同じ残差に戻った {n} 回", n=same)]
            if worse:
                parts.append(tr("悪い残差で止まった {n} 回", n=worse))
            if better:
                parts.append(tr("もっと良い残差になった {n} 回", n=better))
            if failed:
                parts.append(tr("精密化に失敗 {n} 回", n=failed))
            lines.append("  " + tr("、").join(parts))
        lines.extend("  " + text for text in self._start_cautions())
        flagged = self.start_flagged
        if same >= 2 and not flagged:
            top = max((s.ratio or 0.0) for s in self.start_spread) if self.start_spread else 0.0
            lines.append(
                "  "
                + tr("戻った値は、どの変数も esd の {ratio:.2f} 倍以内でそろっています", ratio=top)
            )
        elif flagged:
            lines.append("  " + self._start_flag_text())
            lines.extend("    " + s.text() for s in flagged[:MAX_LISTED])
        return lines

    def model_lines(self) -> list[str]:
        if not self.models:
            return []
        comparable = self.comparable
        lines = [
            tr(
                "補正モデルを変えた解き直し({n} 通り。使っている補正を 1 つやめる、"
                "使っていない補正を 1 つ足す)",
                n=len(self.models),
            ),
            "  "
            + tr(
                "残差が今のモデルと有意に変わらない(または良い)モデルは {n} 通りです",
                n=len(comparable),
            ),
        ]
        lines.extend("  " + text for text in self._model_cautions())
        if not comparable:
            return lines
        flagged = self.model_flagged
        if not self.model_spread:
            return lines
        if not flagged:
            top = max((s.ratio or 0.0) for s in self.model_spread)
            lines.append(
                "  "
                + tr(
                    "そのあいだで構造の値の動きは esd の {ratio:.1f} 倍以内です"
                    "(補正の選び方によりません)",
                    ratio=top,
                )
            )
        else:
            lines.append("  " + self._model_flag_text())
            lines.extend("    " + s.text() for s in flagged[:MAX_LISTED])
        return lines

    def summary(self) -> str:
        lines = [
            tr(
                "結果の確かさの点検(Rwp {rwp:.3f}%、変数 {n_free}、{seconds:.0f} 秒)",
                rwp=100 * self.rwp,
                n_free=self.n_free,
                seconds=self.seconds,
            )
        ]
        lines += self.start_lines()
        lines += self.model_lines()
        return "\n".join(lines)

    def record(self) -> str:
        """点検の記録: まとめ、解き直しの全部、値の動きの全部(「記録を保存」と CLI の --record)。"""
        lines = [self.summary(), ""]
        if self.starts:
            lines.append(tr("初期値を変えた解き直し(全部):"))
            for s in self.starts:
                if s.status == "failed":
                    lines.append(f"  {s.index}. {s.status_text()}({s.message})")
                else:
                    lines.append(
                        "  "
                        + tr(
                            "{k}. {status}: Rwp {rwp:.3f}%(残差の増減 {increase:+.3f}%)",
                            k=s.index,
                            status=s.status_text(),
                            rwp=100 * s.rwp,
                            increase=100 * s.increase,
                        )
                    )
            lines.append(tr("同じ残差に戻った回のあいだでの値の幅(動きの大きい順):"))
            lines.extend("  " + sp.text() for sp in self.start_spread)
            lines.append("")
        if self.models:
            lines.append(tr("補正モデルを変えた解き直し(全部):"))
            for m in self.models:
                if m.status == "failed":
                    lines.append(f"  {m.title}: {m.status_text()}")
                    continue
                lines.append(
                    "  "
                    + tr(
                        "{title}: Rwp {rwp:.3f}%(残差の増減 {increase:+.2f}%、変数 {delta:+d})、"
                        "{status}",
                        title=m.title,
                        rwp=100 * m.rwp,
                        increase=100 * m.increase,
                        delta=m.delta_free,
                        status=m.status_text(),
                    )
                )
            lines.append(tr("残差が有意に変わらないモデルのあいだでの値の幅(動きの大きい順):"))
            lines.extend("  " + sp.text() for sp in self.model_spread)
        return "\n".join(lines).rstrip("\n") + "\n"


def _spreads(
    names: Sequence[str],
    base: dict[str, float],
    esds: dict[str, float | None],
    runs: Sequence[tuple[str, dict[str, float]]],
) -> list[Spread]:
    out: list[Spread] = []
    for n in names:
        if n not in base:
            continue
        v0 = base[n]
        low = high = v0
        where = ""
        far = 0.0
        for title, values in runs:
            v = values.get(n)
            if v is None or not math.isfinite(v):
                continue
            low, high = min(low, v), max(high, v)
            if abs(v - v0) > far:
                far, where = abs(v - v0), title
        out.append(Spread(n, v0, esds.get(n), low, high, where))

    def key(s: Spread) -> float:
        return -(s.ratio if s.ratio is not None else 0.0)

    return sorted(out, key=key)


def stability_check(
    project: Project,
    *,
    starts: int = DEFAULT_STARTS,
    scale: float = PERTURB_SIGMA,
    seed: int = 0,
    models: bool = True,
    max_cycles: int = DEFAULT_MAX_CYCLES,
    alpha: float = ALPHA,
    jobs: int = 1,
    progress: Callable[[str], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> StabilityResult:
    """初期値を変えた解き直しと、補正モデルを変えた解き直しで、結果の確かさを調べる。

    project は書き換えない(複製の上で精密化する)。精密化済みのプロジェクトで使う。

    Args:
        starts: 初期値を変えて解き直す回数(0 ならしない)
        scale: 初期値をずらす幅(各変数の esd の何倍か)
        seed: 乱数の種(同じ種なら同じ結果)
        models: 補正モデルを変えた解き直しもする
        max_cycles: 精密化 1 回の最小二乗の反復回数の上限
        alpha: 補正を足したモデル・やめたモデルの残差を比べる有意水準(自動探索と同じ)
        jobs: 同時に精密化するプロセスの数(1 なら順に。2 以上はスクリプトでは
            ``if __name__ == "__main__":`` の中から呼ぶ)。結果は 1 のときと同じ
        progress: 経過の 1 行ずつを受け取る関数
        cancel: 真を返したら止める(`CheckCancelled`)

    Raises:
        ValueError: ヒストグラムが無い、自由な変数が無い
        CheckCancelled: 途中で中止された
    """
    from kaisetsu.io.project import clone_project, project_from_dict, project_to_dict

    t0 = time.perf_counter()
    if not project.histograms:
        raise ValueError(tr("この点検は粉末回折のヒストグラムがあるプロジェクトで使えます"))
    if not project.params.free():
        raise ValueError(tr("精密化する変数がありません(先に精密化してください)"))

    def say(text: str) -> None:
        if progress is not None:
            progress(text)

    def cancelled() -> bool:
        return cancel is not None and cancel()

    def tick(_iteration: int, _value: float) -> None:
        if cancelled():
            raise _Interrupted()

    pool: TrialPool | None = None
    try:
        if int(jobs) > 1:
            try:
                pool = TrialPool(int(jobs))
                pool.warm_up()
            except (ImportError, NotImplementedError, OSError) as exc:
                pool = None
                say(
                    tr(
                        "別のプロセスを起こせないので、順に精密化します({error})",
                        error=str(exc) or type(exc).__name__,
                    )
                )
        base = clone_project(project)
        try:
            base.refine(max_cycles=max_cycles, progress=tick)
        except _Interrupted:
            raise CheckCancelled(tr("中止しました")) from None
        a0 = assess(base)
        total = base.rfactors().get("total")
        insensitive = set(base.insensitive_names())
        free = [p.name for p in base.params.free()]
        struct = structural_names(base)
        names = list(dict.fromkeys(free + struct))
        base_values = _collect(base, names)
        esds: dict[str, float | None] = {
            p.name: (float(p.esd) if p.esd else None) for p in base.params.free()
        }
        fraction_esd = {k: e for k, (_v, e) in _fractions(base).items()}
        esds.update(fraction_esd)
        dof = max(a0.n_eff - a0.n_free, MIN_DOF)
        need_same = f_critical(1, dof, ALPHA_SAME) / dof
        factor = (
            math.sqrt((a0.n_obs - a0.n_free) / (a0.n_eff - a0.n_free))
            if a0.n_eff > a0.n_free and a0.n_obs > a0.n_free
            else 1.0
        )
        result = StabilityResult(
            rwp=a0.rwp,
            n_free=a0.n_free,
            need_same=need_same,
            scale=float(scale),
            correlation_factor=factor,
            chi2=total.chi2 if total is not None else None,
            base_parameters={
                p.name: (
                    float(p.value),
                    float(p.esd)
                    if (p.is_free or p.tie is not None)
                    and p.name not in insensitive
                    and p.esd is not None
                    else None,
                    bool(p.is_free),
                )
                for p in base.params
            },
        )
        say(
            tr(
                "基準: Rwp {rwp:.3f}%、変数 {n_free}"
                "(残差の増減 {need:.2f}% 以内を同じとみなします)",
                rwp=100 * a0.rwp,
                n_free=a0.n_free,
                need=100 * need_same,
            )
        )
        # 解き直しは、基準の精密化と同じ重みで行う(重みを計算値から作るデータでは、精密化の
        # たびに重みを作り直すと、同じ解に戻っても残差二乗和が基準と合わない)
        payload = project_to_dict(base, held_weights=True)
        seeds = [int(seed) * 1000 + k for k in range(max(0, int(starts)))]
        moves = correction_variants(base, a0) if models else []

        jobs_list: list[tuple[str, Any]] = [("start", s) for s in seeds]
        jobs_list += [("model", m) for m in moves]
        outcomes: list[_Outcome | None] = [None] * len(jobs_list)

        def run_here(kind: str, item: Any) -> _Outcome:
            clone = project_from_dict(payload)
            if kind == "start":
                return _restart(clone, item, scale, names, max_cycles, tick, keep=True)
            return _variant(clone, item, names, max_cycles, tick)

        def report(k: int, out: _Outcome) -> None:
            kind, item = jobs_list[k]
            label = (
                tr("初期値を変えた解き直し {k}", k=seeds.index(item) + 1)
                if kind == "start"
                else item.title
            )
            if out.ok:
                say(tr("{label}: Rwp {rwp:.3f}%", label=label, rwp=100 * out.rwp))
            else:
                say(tr("{label}: 精密化に失敗({error})", label=label, error=out.message))

        try:
            done = 0
            if pool is not None and len(jobs_list) > 1:
                try:
                    futures: list[Future[Any]] = []
                    for kind, item in jobs_list:
                        if kind == "start":
                            futures.append(
                                pool.submit(
                                    _restart_remote, payload, item, scale, names, max_cycles
                                )
                            )
                        else:
                            futures.append(
                                pool.submit(_variant_remote, payload, item, names, max_cycles)
                            )
                    for k, fut in enumerate(futures):
                        while not fut.done():
                            if cancelled():
                                raise _Interrupted()
                            wait([fut], timeout=POLL_SECONDS)
                        outcomes[k] = fut.result()
                        report(k, outcomes[k])  # type: ignore[arg-type]
                        done = k + 1
                except _Interrupted:
                    raise
                except Exception as exc:  # 子プロセスが落ちた、など。残りは順に
                    pool.abort()
                    pool = None
                    say(
                        tr(
                            "別のプロセスでの精密化に失敗したので、残りは順に進めます({error})",
                            error=str(exc) or type(exc).__name__,
                        )
                    )
            for k in range(done, len(jobs_list)):
                if cancelled():
                    raise _Interrupted()
                outcomes[k] = run_here(*jobs_list[k])
                report(k, outcomes[k])  # type: ignore[arg-type]
        except _Interrupted:
            raise CheckCancelled(tr("中止しました")) from None

        # ---- 初期値を変えた解き直しの集計
        best_saved: dict[str, Any] | None = None
        best_increase = -need_same
        for k in range(len(seeds)):
            out = outcomes[k]
            assert out is not None
            if not out.ok:
                nan = float("nan")
                result.starts.append(StartRun(k + 1, nan, nan, "failed", out.message))
                continue
            inc = _relative_increase(a0.ssq, out.ssq, out.rwp)
            status = "same" if abs(inc) <= need_same else ("better" if inc < 0 else "worse")
            result.starts.append(StartRun(k + 1, out.rwp, inc, status, "", out.values))
            if status == "better" and inc < best_increase and out.saved is not None:
                best_increase, best_saved = inc, out.saved
        same_runs = [("", r.values) for r in result.starts if r.status == "same"]
        if same_runs:
            result.start_spread = _spreads(free, base_values, esds, same_runs)
        if best_saved is not None:
            result.better = project_from_dict(best_saved)

        # ---- 補正モデルを変えた解き直しの集計
        targets = struct + list(fraction_esd)
        for j, move in enumerate(moves):
            out = outcomes[len(seeds) + j]
            assert out is not None
            kind = "drop" if move.kind in ("drop", "drop_po") else "add"
            if not out.ok or out.after is None:
                nan = float("nan")
                result.models.append(ModelRun(move.title, kind, 0, nan, nan, "failed", out.message))
                continue
            inc = _relative_increase(a0.ssq, out.ssq, out.rwp)
            delta = out.n_free - a0.n_free
            message = ""
            verdict = judge(a0, out.after, alpha=alpha, drop=kind == "drop")
            if kind == "add":
                if verdict.new_problems:
                    status, message = "implausible", "; ".join(verdict.new_problems)
                elif verdict.accepted:
                    status = "better"
                elif inc > need_same:
                    # 変数を足したモデルの最小は、今の残差より大きくならない。増えたのは、悪い所で
                    # 止まったから。その回の値は比べる材料にしない
                    status = "worse"
                    message = tr("変数を足したのに残差が増えた。悪い所で止まっています")
                else:
                    status = "same"
            else:
                # やめた変数を足し戻すなら要る改善に届かなければ、やめても有意に悪くならない
                need = thresholds(out.after, a0, max(-delta, 1), alpha)[0]
                if not inc < need:
                    status = "worse"
                elif verdict.new_problems:
                    # 残差は変わらなくても、負の U_iso などが新しく出たモデルの値は比べない
                    status, message = "implausible", "; ".join(verdict.new_problems)
                else:
                    status = "same"
            moved = _spreads(targets, base_values, esds, [(move.title, out.values)])
            result.models.append(
                ModelRun(
                    move.title,
                    kind,
                    delta,
                    out.rwp,
                    inc,
                    status,
                    message,
                    out.values,
                    moved[0] if moved else None,
                )
            )
        comparable_runs = [(m.title, m.values) for m in result.models if m.comparable]
        if comparable_runs:
            result.model_spread = _spreads(targets, base_values, esds, comparable_runs)
        result.seconds = time.perf_counter() - t0
        return result
    finally:
        if pool is not None:
            pool.abort()


__all__ = [
    "DEFAULT_STARTS",
    "PERTURB_SIGMA",
    "CheckCancelled",
    "ModelRun",
    "Spread",
    "StabilityResult",
    "StartRun",
    "stability_check",
    "structural_names",
]
