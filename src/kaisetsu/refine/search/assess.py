"""自動探索の評価: 今のプロジェクトの当てはまりと「問題の一覧」(ROADMAP Phase 8)。

`Project.diagnostics()` は初心者向けの文章を返す。探索では、手を選ぶ(どの問題を解くか)・試行を
比べる(物理的にあり得ない値が新しく出たか)ために、種類と対象を持つ `Issue` の一覧にする。
判定の閾値は diagnostics と同じにしてある。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from kaisetsu.refine.project import Project

#: 負とみなす変位パラメータ [Å²](表示の 4 桁で 0 に見える負は数えない。diagnostics と同じ)
NEG_ADP = -5e-5
#: 大きすぎる変位パラメータ [Å²](diagnostics と同じ)
LARGE_ADP = 0.1
#: March-Dollase の r の物理的にありそうな範囲(外なら極端な配向か、別の誤差を吸っている)
MD_R_RANGE = (0.3, 3.0)
#: 変位パラメータの名前の末尾(負・大きすぎるの判定に使う)
ADP_TAILS = ("uiso", "u11", "u22", "u33")


@dataclass(frozen=True)
class Issue:
    """評価で見つかった問題 1 つ。"""

    kind: str
    """種類: unconverged, neg_adp, large_adp, occ_range, at_bound, undetermined, insensitive,
    degenerate, width, position_corr, md_range, hump, unindexed_peak"""
    target: str
    """対象(パラメータ名、ヒストグラム名など)"""
    hard: bool
    """物理的にあり得ない・精密化が壊れている。これが新しく出た試行は採らない"""
    message: str
    #: 手を作るのに使う数値(hump: ヒストグラム番号, 中心, 幅, 高さ, 幅の下限)
    data: tuple[float, ...] = ()

    @property
    def key(self) -> tuple[str, str]:
        return (self.kind, self.target)


@dataclass
class Assessment:
    """プロジェクトの今の状態の評価。"""

    #: Σ w (y_o − y_c)²(全ヒストグラム、weight_factor 込み。最小二乗の目的関数のデータ部分)
    ssq: float
    #: フィットに使った点の数
    n_obs: int
    #: 自由な変数の数
    n_free: int
    rwp: float
    #: 重み付き残差の Durbin–Watson 統計量 d(ヒストグラムごとの値を点数で重み付け平均)
    durbin_watson: float
    issues: list[Issue] = field(default_factory=list)
    #: 自由な変数の名前(試行で新しく動かした変数を見分けるのに使う)
    free: frozenset[str] = frozenset()

    @property
    def rho(self) -> float:
        """隣どうしの残差の相関 ρ = 1 − d/2(0〜0.999 に丸める)。"""
        return min(max(1.0 - 0.5 * self.durbin_watson, 0.0), 0.999)

    @property
    def n_eff(self) -> float:
        """有効データ数 n (1 − ρ)/(1 + ρ)。

        粉末パターンの残差は、ピーク形状や背景の小さな合わなさで隣どうしが強く相関している
        (Rietveld の典型で d = 0.1〜1、ρ = 0.5〜0.95)。相関した残差の有効標本数は 1 次の自己回帰
        (AR(1))で n (1 − ρ)/(1 + ρ)。点の数のまま検定すると、どんな変数でも「有意」になる。
        出典: J.-F. Bérar, P. Lelann, J. Appl. Cryst. 24, 1-5 (1991)(系列相関による esd の
        過小評価)、J. Durbin, G. S. Watson, Biometrika 37, 409-428 (1950)
        """
        r = self.rho
        return self.n_obs * (1.0 - r) / (1.0 + r)

    @property
    def hard_keys(self) -> set[tuple[str, str]]:
        return {i.key for i in self.issues if i.hard}

    def of_kind(self, *kinds: str) -> list[Issue]:
        return [i for i in self.issues if i.kind in kinds]


def _residual_stats(project: Project) -> tuple[float, int, float]:
    """(Σw(y_o − y_c)², 点の数, Durbin–Watson の d)。"""
    ssq = 0.0
    n = 0
    dw_acc = 0.0
    for i, h in enumerate(project.histograms):
        res = h.result if h.result is not None else project.calculate(i)
        m = h.mask()
        assert h.data.weight is not None
        w = np.maximum(h.data.weight[m] * h.weight_factor, 0.0)
        r = np.sqrt(w) * (h.data.y[m] - res.y_calc[m])
        s = float(np.sum(r * r))
        ssq += s
        n += len(r)
        if len(r) > 2 and s > 0.0:
            dw_acc += float(np.sum(np.diff(r) ** 2)) / s * len(r)
        else:
            dw_acc += 2.0 * len(r)
    return ssq, n, (dw_acc / n if n else 2.0)


def _parameter_issues(project: Project) -> list[Issue]:
    out: list[Issue] = []
    free = {p.name for p in project.params.free()}
    for p in project.params:
        tail = p.name.rsplit(":", 1)[-1]
        if tail in ADP_TAILS and p.value < NEG_ADP:
            out.append(Issue("neg_adp", p.name, True, f"{p.name} が負({p.value:.4f} Å²)"))
        elif tail in ADP_TAILS and p.value > LARGE_ADP:
            out.append(Issue("large_adp", p.name, True, f"{p.name} が大きすぎる({p.value:.3f} Å²)"))
        if p.tie is not None and tail == "occ" and not -1e-6 <= p.value <= 1.0 + 1e-6:
            out.append(Issue("occ_range", p.name, True, f"{p.name} が 0〜1 の外({p.value:.4f})"))
        if tail == "md_r" and p.name in free and not MD_R_RANGE[0] <= p.value <= MD_R_RANGE[1]:
            out.append(
                Issue("md_range", p.name, True, f"{p.name} = {p.value:.3f} は配向として極端")
            )
        if p.name not in free:
            continue
        if math.isfinite(p.min) and abs(p.value - p.min) <= 1e-9 * max(1.0, abs(p.min)):
            out.append(Issue("at_bound", p.name, True, f"{p.name} が下限 {p.min:g} に張り付いた"))
        elif math.isfinite(p.max) and abs(p.value - p.max) <= 1e-9 * max(1.0, abs(p.max)):
            out.append(Issue("at_bound", p.name, True, f"{p.name} が上限 {p.max:g} に張り付いた"))
        elif p.esd is not None and p.esd > max(abs(p.value), 10 * p.step):
            out.append(
                Issue(
                    "undetermined",
                    p.name,
                    True,
                    f"{p.name} が決まらない(esd {p.esd:.3g} > 値 {p.value:.3g})",
                )
            )
    return out


def _fit_issues(project: Project) -> list[Issue]:
    from kaisetsu.refine.lsq import position_correlations

    fit = project.last_fit
    if fit is None:
        return []
    out: list[Issue] = []
    if fit.hit_evaluation_limit:
        out.append(Issue("unconverged", "fit", True, "最小二乗が評価回数の上限で止まった"))
    free = {p.name for p in project.params.free()}
    for name in fit.insensitive:
        if name in free:
            out.append(Issue("insensitive", name, True, f"{name} はデータに感度が無い"))
    for group in fit.degenerate:
        if all(n in free for n in group):
            out.append(
                Issue(
                    "degenerate",
                    ",".join(group),
                    True,
                    f"{', '.join(group)} は組み合わせでしか決まらない",
                )
            )
    for z, d, c in position_correlations(fit):
        out.append(
            Issue("position_corr", f"{z},{d}", True, f"{z} と {d} の相関が {c:+.3f}(区別できない)")
        )
    return out


def _width_issues(project: Project) -> list[Issue]:
    from kaisetsu.refine.width_check import width_violations

    out: list[Issue] = []
    for v in width_violations(project):
        out.append(Issue("width", f"h{v.hist}:{v.kind}", True, v.message().split("。", 1)[0]))
    return out


def _residual_issues(project: Project) -> list[Issue]:
    from kaisetsu.refine.recipe import (
        HUMP_MAX_PER_HISTOGRAM,
        HUMP_MIN_FRACTION,
        HUMP_MIN_WIDTH_FACTOR,
    )
    from kaisetsu.refine.residual import find_residual_features

    out: list[Issue] = []
    for i in range(len(project.histograms)):
        try:
            feats = find_residual_features(project, i, hump_min_fraction=HUMP_MIN_FRACTION)
        except (ValueError, IndexError):  # 評価なので失敗しても止めない
            continue
        for hm in feats.humps[:HUMP_MAX_PER_HISTOGRAM]:
            out.append(
                Issue(
                    "hump",
                    f"h{i}:{hm.center:.1f}",
                    False,
                    f"h{i}: {hm.center:.1f}{feats.unit} に幅 {hm.fwhm:.1f}{feats.unit} のこぶ",
                    (float(i), hm.center, hm.fwhm, hm.height, HUMP_MIN_WIDTH_FACTOR * feats.fwhm),
                )
            )
        for pk in feats.unindexed[:3]:
            out.append(
                Issue(
                    "unindexed_peak",
                    f"h{i}:{pk.position:.2f}",
                    False,
                    f"h{i}: {pk.position:.2f}{feats.unit}(d = {pk.d:.3f} Å)に説明できないピーク",
                )
            )
    return out


def assess(project: Project) -> Assessment:
    """今の状態(計算パターンと直近の精密化)を評価する。"""
    if not project.histograms:
        raise ValueError("自動探索は粉末回折のヒストグラムがあるプロジェクトで使えます")
    ssq, n, dw = _residual_stats(project)
    issues = _fit_issues(project) + _parameter_issues(project) + _width_issues(project)
    if project.phases:
        issues += _residual_issues(project)
    free = frozenset(p.name for p in project.params.free())
    return Assessment(
        ssq=ssq,
        n_obs=n,
        n_free=len(free),
        rwp=float(project.rfactors()["total"].rwp),
        durbin_watson=dw,
        issues=issues,
        free=free,
    )
