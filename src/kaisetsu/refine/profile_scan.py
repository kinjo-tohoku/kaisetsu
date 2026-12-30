"""パラメータ 1 つを一定の値に固定して残りを精密化し直し、残差がどれだけ増えるかを調べる。

esd は、最小の近くで残差が放物線になり、残差どうしが独立だと仮定した幅である。実際には、占有率と
変位パラメータのように組でしか決まらない量は谷が平らで、粉末パターンの残差は隣どうしが相関して
いる。値を実際に固定して残りを解き直せば、その仮定なしに「残差がほとんど変わらない範囲」が分かる
(プロファイル尤度)。

    δ(v) = [S(v) − S_min] / S_min        S(v) = v に固定して残りを精密化した Σw(y_o − y_c)²

1 変数を固定したモデルと固定しないモデルの比べ方なので、Hamilton の R 因子比検定と同じ F 検定で
範囲を決める:

    δ(v) ≤ F(1, ν; α) / ν        ν = n_eff − p(有効データ数 − 自由な変数の数)

α = 0.3173(1σ 相当)と α = 0.01 の 2 つの範囲を出す。残差が放物線で n_eff が点の数に等しければ、
1σ 相当の範囲は「値 ± esd」に一致する。n_eff は残差の系列相関を入れた有効データ数
(`search.assess.Assessment.n_eff`)で、点の数より小さいので、範囲は esd より広く出る。

出典: W. C. Hamilton, Acta Cryst. 18, 502-510 (1965)(R 因子比検定)。D. M. Bates, D. G. Watts,
Nonlinear Regression Analysis and Its Applications (Wiley, 1988) 6 章(プロファイル t と尤度の範囲)。
J.-F. Bérar, P. Lelann, J. Appl. Cryst. 24, 1-5 (1991)(系列相関による esd の過小評価)。
"""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from kaisetsu.i18n import tr
from kaisetsu.refine.search.criteria import MIN_DOF, f_critical, is_exact
from kaisetsu.refine.search.parallel import TrialPool

if TYPE_CHECKING:
    from kaisetsu.refine.project import Project

#: 1σ 相当の有意水準(正規分布の ±1σ の外側の確率)
ALPHA_SIGMA = 0.3173
#: 「有意でない範囲」の有意水準(自動探索の採否と同じ)
ALPHA_WIDE = 0.01
#: 既定の点の数(奇数。中央が今の値)
DEFAULT_POINTS = 11
#: 既定の範囲: 今の値 ± esd × この倍率。残差の相関で範囲は esd の数倍に広がるので広めに取る
SPAN_ESD = 8.0
#: esd が無い(固定してある、精密化していない)ときの既定の範囲: 値の大きさ × この割合
SPAN_RELATIVE = 0.05
#: 値が 0 で esd も無いときの既定の範囲
SPAN_ABSOLUTE = 0.01
#: 端まで残差が増えないとき、範囲を外へ広げる回数の上限(1 回で片側の幅が 2 倍)
MAX_EXTENSIONS = 3
#: 精密化 1 回の最小二乗の反復回数の上限
DEFAULT_MAX_CYCLES = 20
#: 別プロセスの結果を待つ間、中止を確かめる間隔 [s]
POLL_SECONDS = 0.2


class ScanCancelled(Exception):
    """走査の途中で中止された。"""


class _Interrupted(BaseException):
    """精密化の途中の中止(点ごとの `except Exception` を通り抜けるように BaseException)。"""


@dataclass(frozen=True)
class ProfilePoint:
    """固定した値 1 つの結果。"""

    value: float
    ssq: float
    """Σw(y_o − y_c)²(精密化に失敗した点は NaN)"""
    rwp: float
    n_eff: float
    n_free: int
    """この点で自由だった変数の数(固定した 1 つを除いた数)"""
    message: str = ""
    """失敗の理由(成功なら空)"""

    @property
    def ok(self) -> bool:
        return math.isfinite(self.ssq)


@dataclass
class ProfileScanResult:
    """値を固定して解き直した走査の結果。"""

    name: str
    unit: str
    start_value: float
    """走査の前の値(直近の精密化の値)"""
    esd: float | None
    """直近の精密化の esd(固定してあったパラメータなら None)"""
    points: list[ProfilePoint] = field(default_factory=list)
    """値の小さい順(走査の前の値の点を含む)"""
    need_sigma: float = float("nan")
    """1σ 相当の範囲の境目になる、残差の増加の割合"""
    need_wide: float = float("nan")
    """有意でない範囲(有意水準 1%)の境目になる、残差の増加の割合"""
    seconds: float = 0.0
    limits: tuple[float, float] = (-math.inf, math.inf)
    """パラメータの上下限(走査はこの中だけ)"""
    correlation_factor: float = 1.0
    """残差の系列相関だけで esd が狭く出る倍率 √[(n − p) / (n_eff − p)](Bérar & Lelann 1991)"""

    @property
    def good(self) -> list[ProfilePoint]:
        return [p for p in self.points if p.ok]

    @property
    def best(self) -> ProfilePoint:
        """残差が最小の点。"""
        good = self.good
        if not good:
            raise ValueError(tr("精密化できた点がありません"))
        return min(good, key=lambda p: p.ssq)

    def increase(self, point: ProfilePoint) -> float:
        """最小の点に対する残差の増加の割合 δ = (S − S_min) / S_min。

        最小の残差がちょうど 0(計算から作った雑音の無いデータ)のときは割れないので、同じ完全一致の
        点は 0、それより悪い点は無限大にする。
        """
        s_min = self.best.ssq
        if s_min > 0.0:
            return (point.ssq - s_min) / s_min
        return 0.0 if is_exact(point.ssq, point.rwp) else float("inf")

    def interval(self, need: float) -> tuple[float | None, float | None]:
        """残差の増加が need 以下の範囲(下端, 上端)。走査の端まで越えなければその側は None。

        最小の点から外へ順にたどり、初めて need を越えた区間を √δ について直線で内挿する
        (谷が放物線なら √δ は値について直線なので、点の間隔が粗くても端がずれない)。
        """
        good = self.good
        k0 = good.index(self.best)

        def walk(step: int) -> float | None:
            k = k0
            while 0 <= k + step < len(good):
                a, b = good[k], good[k + step]
                da, db = self.increase(a), self.increase(b)
                if db > need:
                    ra, rb, rn = (math.sqrt(max(v, 0.0)) for v in (da, db, need))
                    t = (rn - ra) / (rb - ra) if rb > ra else 0.0
                    return a.value + t * (b.value - a.value)
                k += step
            return None

        return walk(-1), walk(+1)

    @property
    def interval_sigma(self) -> tuple[float | None, float | None]:
        return self.interval(self.need_sigma)

    @property
    def interval_wide(self) -> tuple[float | None, float | None]:
        return self.interval(self.need_wide)

    def esd_ratio(self) -> float | None:
        """1σ 相当の範囲の半分の幅が esd の何倍か(両側が決まり、esd があるときだけ)。"""
        lo, hi = self.interval_sigma
        if lo is None or hi is None or not self.esd or self.esd <= 0.0:
            return None
        return 0.5 * (hi - lo) / self.esd

    def format_value(self, value: float) -> str:
        """値の文字列。走査の刻みの 2 桁目まで出す(格子定数なら 4.156766、U なら 0.0104)。"""
        step = _typical_step(self.good)
        if not (step > 0.0 and math.isfinite(step)):
            return f"{value:.6g}"
        decimals = min(max(1 - math.floor(math.log10(step)), 0), 12)
        return f"{value:.{decimals}f}"

    def _range_text(self, bounds: tuple[float | None, float | None]) -> str:
        good = self.good
        lo, hi = bounds
        lo_text = (
            self.format_value(lo)
            if lo is not None
            else tr(
                "{value} より下(走査した範囲では増えない)",
                value=self.format_value(good[0].value),
            )
        )
        hi_text = (
            self.format_value(hi)
            if hi is not None
            else tr(
                "{value} より上(走査した範囲では増えない)",
                value=self.format_value(good[-1].value),
            )
        )
        return tr("{low} 〜 {high}", low=lo_text, high=hi_text)

    def summary(self) -> str:
        """結果のまとめ(数行)。"""
        good = self.good
        unit = f" {self.unit}" if self.unit else ""
        lines = [
            tr(
                "{name} を固定して残りを精密化し直した結果({n} 点、{seconds:.0f} 秒)",
                name=self.name,
                n=len(good),
                seconds=self.seconds,
            )
        ]
        if not good:
            lines.append("  " + tr("精密化できた点がありません"))
            return "\n".join(lines)
        best = self.best
        if self.esd is not None and self.esd > 0.0:
            lines.append(
                "  "
                + tr(
                    "直近の精密化: {value:.6g} ± {esd:.2g}{unit}",
                    value=self.start_value,
                    esd=self.esd,
                    unit=unit,
                )
            )
        else:
            lines.append(
                "  " + tr("走査の前の値: {value:.6g}{unit}", value=self.start_value, unit=unit)
            )
        lines.append(
            "  "
            + tr(
                "残差が最小の値: {value}{unit}(Rwp {rwp:.3f}%)",
                value=self.format_value(best.value),
                unit=unit,
                rwp=100 * best.rwp,
            )
        )
        lines.append(
            "  "
            + tr(
                "1σ 相当の範囲(残差の増加 {need:.2f}% 以内): {range}",
                need=100 * self.need_sigma,
                range=self._range_text(self.interval_sigma),
            )
        )
        lines.append(
            "  "
            + tr(
                "残差の増加が有意でない範囲(有意水準 1%、増加 {need:.2f}% 以内): {range}",
                need=100 * self.need_wide,
                range=self._range_text(self.interval_wide),
            )
        )
        lines.extend("  " + note for note in self.notes())
        return "\n".join(lines)

    def notes(self) -> list[str]:
        """結果の読み方(範囲が esd より広い、片側が決まらない、最小が走査の前の値と違う)。"""
        out: list[str] = []
        good = self.good
        if not good:
            return out
        ratio = self.esd_ratio()
        factor = self.correlation_factor
        if ratio is not None and ratio >= 1.5:
            if factor >= 1.2:
                out.append(
                    tr(
                        "1σ 相当の範囲は esd の {ratio:.1f} 倍です。esd は残差が互いに独立だと仮定"
                        "した幅で、このデータでは隣り合う点の残差の相関のために {factor:.1f} 倍ほど"
                        "狭く出ます",
                        ratio=ratio,
                        factor=factor,
                    )
                )
                if ratio > 1.5 * factor:
                    out.append(tr("それを超える分は、谷が放物線より平らなためです"))
            else:
                out.append(
                    tr(
                        "1σ 相当の範囲は esd の {ratio:.1f} 倍です。谷が放物線より平らで、esd は"
                        "実際に動かせる範囲より狭く出ています",
                        ratio=ratio,
                    )
                )
        lo, hi = self.interval_wide
        at_limit_lo = good[0].value <= self.limits[0] + 1e-12 * max(1.0, abs(self.limits[0]))
        at_limit_hi = good[-1].value >= self.limits[1] - 1e-12 * max(1.0, abs(self.limits[1]))
        if lo is None and hi is None:
            out.append(
                tr(
                    "走査した範囲のどの値でも残差は有意に増えません。このデータではこの量は決まりません"
                )
            )
        elif lo is None:
            out.append(
                tr("小さい側は上下限まで残差が有意に増えません(下限より上としか言えません)")
                if at_limit_lo
                else tr("小さい側は走査した範囲では残差が有意に増えません(下の端が決まりません)")
            )
        elif hi is None:
            out.append(
                tr("大きい側は上下限まで残差が有意に増えません(上限より下としか言えません)")
                if at_limit_hi
                else tr("大きい側は走査した範囲では残差が有意に増えません(上の端が決まりません)")
            )
        best = self.best
        step = _typical_step(good)
        if (
            abs(best.value - self.start_value) > 0.5 * step
            and self.increase(_nearest(good, self.start_value)) > self.need_sigma
        ):
            out.append(
                tr(
                    "残差が最小になる値({best})は走査の前の値({start})と違います。"
                    "精密化が別の谷に止まっていたか、固定してあった値が合っていません",
                    best=self.format_value(best.value),
                    start=self.format_value(self.start_value),
                )
            )
        failed = len(self.points) - len(good)
        if failed:
            out.append(tr("{n} 点は精密化に失敗したので除いてあります", n=failed))
        return out

    def to_csv(self, path: str | Path) -> None:
        """値、Σw(y_o − y_c)²、残差の増加の割合、Rwp を CSV に書く(列名は言語によらない)。"""
        with Path(path).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["value", "ssq", "increase", "rwp_percent", "n_free", "message"])
            for p in self.points:
                inc = self.increase(p) if p.ok and self.good else float("nan")
                w.writerow(
                    [
                        f"{p.value:.10g}",
                        f"{p.ssq:.10g}",
                        f"{inc:.6g}",
                        f"{100 * p.rwp:.5f}",
                        p.n_free,
                        p.message,
                    ]
                )


def _typical_step(points: Sequence[ProfilePoint]) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.median(np.diff([p.value for p in points])))


def _nearest(points: Sequence[ProfilePoint], value: float) -> ProfilePoint:
    return min(points, key=lambda p: abs(p.value - value))


def _assess_point(project: Project, value: float) -> ProfilePoint:
    from kaisetsu.refine.search.assess import assess

    a = assess(project)
    return ProfilePoint(value, a.ssq, a.rwp, a.n_eff, a.n_free)


def _fit_point(
    clone: Project,
    name: str,
    value: float,
    max_cycles: int,
    tick: Callable[[int, float], None] | None = None,
) -> ProfilePoint:
    """clone のパラメータ name を value に固定し、残りを精密化して残差を返す。"""
    try:
        p = clone.params[name]
        p.value = float(value)
        p.vary = False
        clone.params.evaluate_ties()
        clone.params.apply_all()
        clone.invalidate_results()
        if clone.params.free():
            clone.refine(max_cycles=max_cycles, progress=tick)
        return _assess_point(clone, value)
    except Exception as exc:  # 1 点の失敗で走査を止めない(中止は BaseException で通る)
        nan = float("nan")
        return ProfilePoint(float(value), nan, nan, nan, 0, str(exc) or type(exc).__name__)


def _fit_point_remote(
    payload: dict[str, Any], name: str, value: float, max_cycles: int
) -> ProfilePoint:
    """別プロセスでの 1 点(payload は走査の前のプロジェクトの保存形式)。"""
    from kaisetsu.io.project import project_from_dict

    return _fit_point(project_from_dict(payload), name, value, max_cycles)


def default_span(value: float, esd: float | None) -> float:
    """既定の走査の半分の幅: esd があればその SPAN_ESD 倍、無ければ値の大きさの SPAN_RELATIVE。"""
    if esd is not None and math.isfinite(esd) and esd > 0.0:
        return SPAN_ESD * esd
    if value != 0.0:
        return SPAN_RELATIVE * abs(value)
    return SPAN_ABSOLUTE


def profile_scan(
    project: Project,
    name: str,
    *,
    span: float | None = None,
    values: Sequence[float] | None = None,
    n_points: int = DEFAULT_POINTS,
    extend: bool = True,
    max_cycles: int = DEFAULT_MAX_CYCLES,
    jobs: int = 1,
    progress: Callable[[str], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    on_point: Callable[[ProfilePoint], None] | None = None,
) -> ProfileScanResult:
    """パラメータ name をいくつかの値に固定して残りを精密化し直し、残差の増え方を調べる。

    project は書き換えない(点ごとに複製して精密化する)。精密化済みで、name 以外にも自由な変数が
    あるプロジェクトで使う。name は自由でも固定でもよい(占有率を 1 に固定してあるサイトで、1 から
    どこまで動かせるかを見る、など)。他のパラメータに拘束されている量は走査できない。

    Args:
        span: 走査の半分の幅(今の値 ± span)。省略すると `default_span`
        values: 固定する値を直接指定する(span、n_points、extend は使わない)
        n_points: 点の数(今の値を中央にして等間隔)
        extend: 端まで残差が有意に増えなければ、外へ範囲を広げる(MAX_EXTENSIONS 回まで)
        max_cycles: 精密化 1 回の最小二乗の反復回数の上限
        jobs: 同時に精密化するプロセスの数(1 なら順に。2 以上はスクリプトでは
            ``if __name__ == "__main__":`` の中から呼ぶ)。結果は 1 のときと同じ
        progress: 経過の 1 行ずつを受け取る関数
        cancel: 真を返したら止める(`ScanCancelled`)
        on_point: 1 点終わるたびにその結果を受け取る関数

    Raises:
        ValueError: name が無い、拘束されている、ヒストグラムが無い、自由な変数が無い
        ScanCancelled: 途中で中止された
    """
    from kaisetsu.io.project import clone_project, project_from_dict, project_to_dict

    t0 = time.perf_counter()
    if not project.histograms:
        raise ValueError(tr("この走査は粉末回折のヒストグラムがあるプロジェクトで使えます"))
    if name not in project.params:
        raise ValueError(tr("パラメータ {name} がありません", name=name))
    target = project.params[name]
    if target.locked:
        raise ValueError(
            tr("{name} は対称性などで決まっている量なので、固定して走査できません", name=name)
        )
    if target.tie is not None:
        raise ValueError(
            tr("{name} は他のパラメータに拘束されているので、固定して走査できません", name=name)
        )
    others = [p for p in project.params.free() if p.name != name]
    if not others and not target.vary:
        raise ValueError(tr("精密化する変数がありません(先に精密化してください)"))

    def say(text: str) -> None:
        if progress is not None:
            progress(text)

    def cancelled() -> bool:
        return cancel is not None and cancel()

    def tick(_iteration: int, _value: float) -> None:
        if cancelled():
            raise _Interrupted()

    was_free = bool(target.vary)
    esd = float(target.esd) if was_free and target.esd else None
    lo_lim = float(target.min) if math.isfinite(target.min) else -math.inf
    hi_lim = float(target.max) if math.isfinite(target.max) else math.inf
    pool: TrialPool | None = None
    try:
        # 比べる基準: 今のチェックのまま収束させた状態(name が自由ならそれも動かす)
        base = clone_project(project)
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
        try:
            if base.params.free():
                base.refine(max_cycles=max_cycles, progress=tick)
        except _Interrupted:
            raise ScanCancelled(tr("中止しました")) from None
        v0 = float(base.params[name].value)
        if was_free and base.params[name].esd:
            esd = float(base.params[name].esd or 0.0) or esd
        from kaisetsu.refine.search.assess import assess

        n_obs = assess(base).n_obs
        start = _assess_point(base, v0)
        # 固定する 1 つを除いた変数の数にそろえる(走査の点と同じ数え方)
        n_fixed_free = len([p for p in base.params.free() if p.name != name])
        start = ProfilePoint(v0, start.ssq, start.rwp, start.n_eff, n_fixed_free)
        # 走査の点は、基準の精密化と同じ重みで解く(重みを計算値から作るデータでは、点ごとに重みを
        # 作り直すと残差二乗和どうしが比べられず、最小が基準の値からずれて見える)
        payload = project_to_dict(base, held_weights=True)
        result = ProfileScanResult(
            name=name,
            unit=str(getattr(target, "unit", "") or ""),
            start_value=v0,
            esd=esd,
            limits=(lo_lim, hi_lim),
        )
        done: dict[float, ProfilePoint] = {v0: start}
        if on_point is not None:
            on_point(start)
        say(
            tr(
                "{name} = {value:.6g} を基準にします(Rwp {rwp:.3f}%、変数 {n_free})",
                name=name,
                value=v0,
                rwp=100 * start.rwp,
                n_free=n_fixed_free + 1,
            )
        )

        def clip(vals: Sequence[float]) -> list[float]:
            out: list[float] = []
            for v in vals:
                c = float(min(max(v, lo_lim), hi_lim))
                if c not in done and c not in out:
                    out.append(c)
            return out

        def run(vals: list[float]) -> None:
            """vals の点を精密化して done に入れる。"""
            nonlocal pool
            todo = list(vals)
            if pool is not None and len(todo) > 1:
                try:
                    futures: list[Future[Any]] = [
                        pool.submit(_fit_point_remote, payload, name, v, max_cycles) for v in todo
                    ]
                    for v, fut in zip(list(todo), futures, strict=True):
                        while not fut.done():
                            if cancelled():
                                raise _Interrupted()
                            wait([fut], timeout=POLL_SECONDS)
                        keep(fut.result())
                        todo.remove(v)
                    return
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
            for v in todo:
                if cancelled():
                    raise _Interrupted()
                keep(_fit_point(project_from_dict(payload), name, v, max_cycles, tick))

        def keep(point: ProfilePoint) -> None:
            done[point.value] = point
            if point.ok:
                say(
                    tr(
                        "{name} = {value:.6g}: Rwp {rwp:.3f}%",
                        name=name,
                        value=point.value,
                        rwp=100 * point.rwp,
                    )
                )
            else:
                say(
                    tr(
                        "{name} = {value:.6g}: 精密化に失敗({error})",
                        name=name,
                        value=point.value,
                        error=point.message,
                    )
                )
            if on_point is not None:
                on_point(point)

        def finish() -> ProfileScanResult:
            result.points = sorted(done.values(), key=lambda p: p.value)
            good = result.good
            best = min(good, key=lambda p: p.ssq)
            # ν = 有効データ数 − (固定した 1 つを含む)自由な変数の数
            dof = max(best.n_eff - (best.n_free + 1), MIN_DOF)
            result.need_sigma = f_critical(1, dof, ALPHA_SIGMA) / dof
            result.need_wide = f_critical(1, dof, ALPHA_WIDE) / dof
            p_full = best.n_free + 1
            if best.n_eff > p_full and n_obs > p_full:
                result.correlation_factor = math.sqrt((n_obs - p_full) / (best.n_eff - p_full))
            return result

        try:
            if values is not None:
                run(clip([float(v) for v in values]))
            else:
                n = max(3, int(n_points) | 1)  # 奇数にして、今の値を中央に置く
                half = float(span) if span is not None else default_span(v0, esd)
                if not (math.isfinite(half) and half > 0.0):
                    raise ValueError(tr("走査の幅は正の数にしてください: {span}", span=span))
                side = (n - 1) // 2
                step = half / side
                run(clip([v0 + step * k for k in range(-side, side + 1)]))
                # 端まで残差が有意に増えない側は、幅を 2 倍にして同じ数の点を足す
                reach = {-1: half, +1: half}
                for _ in range(MAX_EXTENSIONS if extend else 0):
                    lo, hi = finish().interval_wide
                    more: list[float] = []
                    for sign, bound in ((-1, lo), (+1, hi)):
                        if bound is not None:
                            continue
                        wider = reach[sign] / side
                        more += clip(
                            [v0 + sign * (reach[sign] + wider * k) for k in range(1, side + 1)]
                        )
                        reach[sign] *= 2.0
                    if not more:
                        break
                    say(tr("端まで残差が有意に増えないので、範囲を広げます"))
                    run(more)
        except _Interrupted:
            raise ScanCancelled(tr("中止しました")) from None
        result = finish()
        result.seconds = time.perf_counter() - t0
        return result
    finally:
        if pool is not None:
            pool.abort()


__all__ = [
    "ALPHA_SIGMA",
    "ALPHA_WIDE",
    "ProfilePoint",
    "ProfileScanResult",
    "ScanCancelled",
    "default_span",
    "profile_scan",
]
