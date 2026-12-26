"""格子定数の初期値を走査して、計算ピークが観測ピークに重なる谷を見つけてから精密化を始める。

最小二乗は、計算ピークと観測ピークが重なっていないと格子定数を正しい方向に動かせない
(残差の微分が 0 に近い)。合成 LaB6(FWHM 0.03°、放射光級)で初期値が +0.6% ずれると
標準手順の「格子定数とピーク位置」の段階は a を逆方向に動かし(Rwp 71% のまま)、あとの
「ピーク幅 W」の段階で幅が広がった拍子にたまたま戻っていた。±3% では a = 7.1 Å や 2.1 Å に
発散する。相見(電気化学 94, 264 (2026))の AutoRietveld は初期値を大量に振って 1 回ずつ
精密化し最良を採る。ここでは格子定数を等方的に ±span の範囲で振り、相ごとのスケール因子だけを
解析的に最適化した Rwp が最小の点から始める(1 点 = パターン計算 1 回。合成 LaB6 1 万点で
81 点 0.4 秒)。刻みは高角端のピーク幅(Δd/d)の 0.4 倍で、どの刻みでも谷を踏むようにする。
格子定数が独立に 2 つ以上ある系(正方・六方・斜方…)では、等方のあとで各軸を ±span/2 で
個別に走査し、改善が止まるまで最大 CELL_SCAN_AXIS_ROUNDS 周繰り返す(1 周だけだと、他の軸が
ずれたままなので途中までしか寄らない。合成 PbSO4 で a +0.5%、c −0.5% から 1 周で残り 0.1%、
3 周で 0.02%)。角度(単斜の β など)は振らない。

±span の断面に谷(端でない最小で、断面の中央値より CELL_SCAN_VALLEY_DEPTH 以上低い)が無ければ、
初期値が span より外れているとみて ±CELL_SCAN_WIDE_SPAN に広げる(文献と組成が違う、相転移で
1% を超えて跳んだ、など)。相が 2 つ以上あるときは、広げた範囲でも谷が無ければ(平ら、または端の
浅い最小だけ)等方には動かさない(散乱の弱い相では、主相の残差に重なっただけの最小が出る)。
各軸の走査は、そのときも行う(軸ごとに逆向きにずれた相は、等方の断面には谷が出ない)。

スケール因子は相ごとに合わせる。走査が走る時点では相の比が分からない。全部の相に共通の 1 つの
スケールで測ると、少ない相も主な相と同じくらいの強さで計算に入り、その相のピークが主な相の
強いピークに重なる格子定数で Rwp が最小になる(PbSO4 に ZnO が 1%(ピーク高さ)混じった合成で、
正しい初期値の ZnO が −2.7% 動いた)。docs/validation/cell_scan.md 8 節。
谷の有無で決めるのは、走査が背景を合わせる前に走るので Rwp の大きさが
当てにならないため(実データでの確認 2026-12-13、docs/validation/cell_scan.md 6 節)。
広げたときは各軸の走査も広げた範囲の半分(±1.5%)で振る。

採用は Rwp が CELL_SCAN_GAIN(0.2 ポイント)以上下がるときだけ。初期値が既に谷の中なら
何も変えない。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import nnls

from kaisetsu.i18n import tr
from kaisetsu.pattern.instrument import CWInstrument
from kaisetsu.pattern.tof import TOFInstrument

if TYPE_CHECKING:
    from kaisetsu.refine.parameters import Parameter
    from kaisetsu.refine.project import Project

#: 走査の範囲(±)。文献値や前の温度の値からのずれはこの範囲に収まる(熱膨張 1% は 1000 K 級)
CELL_SCAN_SPAN = 0.01
#: 採用の条件: Rwp がこれだけ(0.2 ポイント)下がる
CELL_SCAN_GAIN = 0.002
#: ±span の断面に谷が無ければ範囲を CELL_SCAN_WIDE_SPAN に広げる。谷とみなすのは、両端から
#: 1 刻み以内でない最小で、Rwp が断面の中央値よりこの割合以上低いもの。端の最小は、谷が範囲の
#: 外にあって裾が掛かっているだけ。以前は「±span で採る点が無く Rwp が 25% より悪い」で広げて
#: いたが、背景を合わせる前の実データは初期値が谷の底でも 25% を超えて広げ(11-BM の 2 相で走査
#: 16 → 68 秒)、背景の高いデータは 2〜3% ずれていても 25% を下回って広げず、端の点(±1% ちょうど)
#: を採って止まることもあった(逆向きに採って 3% ずれた例も)。初期値が ±1% 以内の実データ 14 本
#: (15 相)の谷の深さは 0.24〜0.74、1.5〜3% ずらした 18 本(20 相)は最小が端にあるか深さ 0.01 未満
#: (実データでの確認 2026-12-13、docs/validation/cell_scan.md 6 節)
CELL_SCAN_VALLEY_DEPTH = 0.1
CELL_SCAN_WIDE_SPAN = 0.03
#: 広げた範囲の最小が端(両端から 1 刻み以内)にあるときに、採るのに要る谷の深さ。端の最小は、
#: 谷が範囲の外にある相の裾のこともあるが、散乱の弱い相(不純物)では、まだ合っていない主相の残差に
#: その相のピークが重なっただけのこともある。Na2Ca3Al2F14 に CaF2 が少し混じった中性子のデータで、
#: CaF2 の断面の最小が −3.1% の端にあり(深さ 0.12)、採ると格子定数が 5.464 から 5.296 Å に動いて、
#: そのあとの精密化でも戻らなかった(5.345 Å、変位パラメータは負)。実データの本物の谷の深さは
#: 0.24〜0.74(上の 14 本)
CELL_SCAN_EDGE_DEPTH = 0.2
#: 刻み = 高角端の Δd/d × この係数(谷の幅はピーク幅程度なので、半分以下の刻みなら必ず踏む)
CELL_SCAN_STEP_FACTOR = 0.4
#: 刻みの下限と点数の上限(放射光の極端に鋭いピークで走査が長くならないように)
CELL_SCAN_MIN_STEP = 2e-5
CELL_SCAN_MAX_POINTS = 801
#: TOF で幅を出せないときの Δd/d
CELL_SCAN_TOF_DEFAULT = 5e-4
#: 各軸の走査を繰り返す上限
CELL_SCAN_AXIS_ROUNDS = 3


@dataclass
class CellScanResult:
    """1 つの相の走査結果。"""

    phase: str
    names: list[str]
    rwp_before: float
    rwp_after: float
    step: float
    n_points: int
    #: 採用した倍率(名前 → 倍率)。採用しなければ空
    factors: dict[str, float] = field(default_factory=dict)
    message: str = ""

    @property
    def adopted(self) -> bool:
        return bool(self.factors)


def _tch_fwhm(gauss: np.ndarray, lorentz: np.ndarray) -> np.ndarray:
    """Thompson-Cox-Hastings の擬 Voigt 全幅(Γ_G と Γ_L から)。

    出典: P. Thompson, D. E. Cox, J. B. Hastings, J. Appl. Cryst. 20, 79 (1987), 式 (3)
    """
    g, lo = np.asarray(gauss), np.asarray(lorentz)
    return np.asarray(
        (
            g**5
            + 2.69269 * g**4 * lo
            + 2.42843 * g**3 * lo**2
            + 4.47163 * g**2 * lo**3
            + 0.07842 * g * lo**4
            + lo**5
        )
        ** 0.2
    )


def resolution_dd(project: Project, hist: int) -> float:
    """ヒストグラムのフィット範囲の高角端(TOF では d_min)でのピーク幅を Δd/d で返す。"""
    h = project.histograms[hist]
    inst = h.instrument
    if isinstance(inst, CWInstrument):
        tt = float(min(h.x_max, float(h.data.x[-1])))
        tt = min(max(tt, 1.0), 179.0)
        fwhm_deg = float(_tch_fwhm(inst.fwhm_gauss(tt), inst.fwhm_lorentz(tt)))
        theta = math.radians(tt / 2.0)
        return math.radians(fwhm_deg) / (2.0 * math.tan(theta))
    if isinstance(inst, TOFInstrument):
        try:
            d = float(h.effective_d_min())
            sigma2 = float(inst.sigma2_of(np.array([d]))[0])
            t = inst.difc * d
            if sigma2 > 0.0 and t > 0.0:
                return 2.3548 * math.sqrt(sigma2) / t
        except (ValueError, AttributeError, TypeError):
            pass
    return CELL_SCAN_TOF_DEFAULT


def scan_step(project: Project, span: float = CELL_SCAN_SPAN) -> tuple[float, int]:
    """走査の刻み(倍率の差)と片側の点数。全ヒストグラムの中で一番鋭い幅に合わせる。"""
    dd = min(resolution_dd(project, i) for i in range(len(project.histograms)))
    step = max(CELL_SCAN_STEP_FACTOR * dd, CELL_SCAN_MIN_STEP)
    half = math.ceil(span / step)
    if 2 * half + 1 > CELL_SCAN_MAX_POINTS:
        half = (CELL_SCAN_MAX_POINTS - 1) // 2
        step = span / half
    return step, half


@dataclass
class _Frozen:
    """走査中に動かない寄与(走査する相以外の相ごとの Bragg 強度と背景、ヒストグラムごと)。"""

    phase: str
    #: 相ごとの寄与を並べたもの(相の数, 点の数)。スケールを相ごとに合わせるので、足し合わせない
    rest: dict[int, np.ndarray]
    background: dict[int, np.ndarray]


def _freeze_others(project: Project, phase: str) -> _Frozen | None:
    """phase 以外の相の寄与と背景を 1 回だけ計算しておく。

    走査で動くのは 1 相の格子定数だけなのに、各点で全相のパターンを計算していた。天然の砂
    (石英・長石 2 種・方解石・苦灰石・カオリナイトの 6 相、1.5 万点)では 1 点 0.8 秒、相ごとの
    走査で全相を計算し直すので相の数の 2 乗で遅くなった(実データでの確認 2026-12-12)。
    Pawley の相があるヒストグラムは各点で強度を解き直すので使わない(None)。
    """
    # 走査する相の格子定数に、他の相などのパラメータが拘束されていれば、その相も一緒に動くので
    # 使い回せない(Gemini のレビュー 2026-12-13)
    cell = {f"{phase}:cell:{k}" for k in ("a", "b", "c", "alpha", "beta", "gamma")}
    for q in project.params:
        if q.tie is not None and not q.name.startswith(f"{phase}:") and cell & set(q.tie.masters):
            return None
    rest: dict[int, np.ndarray] = {}
    background: dict[int, np.ndarray] = {}
    for i, h in enumerate(project.histograms):
        if any(project.phases[n].pawley for n in h.contributions):
            return None
        res = project.calculate(i)
        others = [
            np.asarray(res.y_phases[j], dtype=np.float64)
            for j, name in enumerate(h.contributions)
            if name != phase
        ]
        rest[i] = np.array(others).reshape(len(others), len(h.data.x))
        background[i] = np.asarray(res.y_background, dtype=np.float64)
    return _Frozen(phase, rest, background)


def _best_scales(columns: np.ndarray, target: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Σ w (target − Σ_j s_j columns[j])² を最小にする、0 以上の s_j(非負の線形最小二乗)。

    強度の無い相(範囲に反射が無いなど)は 0。ピークが全部重なる相どうしは比が決まらないので、
    正規方程式の対角をごくわずかに(1e-10)増やして、1 通りの答えにする。

    出典: C. L. Lawson, R. J. Hanson, Solving Least Squares Problems (1974), 23 章(NNLS)
    """
    root = np.sqrt(weight)
    a = columns * root
    norm = np.sqrt(np.einsum("ij,ij->i", a, a))
    scales = np.zeros(len(columns))
    used = np.flatnonzero(norm > 0.0)
    if used.size == 0:
        return scales
    a = a[used] / norm[used, None]
    lower = np.linalg.cholesky(a @ a.T + 1e-10 * np.eye(used.size))
    solution, _ = nnls(lower.T, np.linalg.solve(lower, a @ (root * target)))
    scales[used] = solution / norm[used]
    return scales


def analytic_rwp(project: Project, frozen: _Frozen | None = None) -> float:
    """各ヒストグラムの、相ごとのスケール因子だけを解析的に最適化した Rwp(全ヒストグラム合計)。

    背景は今の値のまま。相ごとの Bragg 強度に掛ける係数(0 以上)を重み付きの線形最小二乗で
    決める。相が 1 つなら s = Σw(y_obs − bkg)·y_B / Σw·y_B²(負なら 0)。frozen があれば、その相
    だけを計算し直し、他の相と背景は frozen の値を使う(結果は全相を計算したときと同じ)。
    """
    num = 0.0
    den = 0.0
    for i, h in enumerate(project.histograms):
        m = h.mask()
        w = h.fit_weights()[m] * h.weight_factor
        yo = h.data.y[m]
        if frozen is not None:
            bk = frozen.background[i][m]
            columns = frozen.rest[i][:, m]
            if frozen.phase in h.contributions:
                columns = np.vstack([columns, project.phase_pattern(i, frozen.phase)[m]])
        else:
            res = project.calculate(i)
            bk = res.y_background[m]
            columns = np.array(res.y_phases).reshape(len(res.y_phases), len(h.data.x))[:, m]
        net = yo - bk
        num += float(np.sum(w * (net - _best_scales(columns, net, w) @ columns) ** 2))
        den += float(np.sum(w * yo * yo))
    return math.sqrt(num / den) if den > 0.0 else float("nan")


def independent_cell_lengths(project: Project, phase: str) -> list[Parameter]:
    """相の格子定数 a, b, c のうち、拘束も固定もされていないもの。"""
    out: list[Parameter] = []
    for nm in ("a", "b", "c"):
        key = f"{phase}:cell:{nm}"
        if key in project.params:
            p = project.params[key]
            if p.tie is None and not p.locked:
                out.append(p)
    return out


def _set_scaled(
    project: Project, params: Sequence[Parameter], base: Sequence[float], factor: float
) -> None:
    for p, v0 in zip(params, base, strict=True):
        p.value = float(min(max(v0 * factor, p.min), p.max))
    project.params.evaluate_ties()
    project.params.apply_all()


#: Pawley の相の控え(相の名前 → (ヒストグラムごとの |F|² の表, 直近の解))
_PawleyTables = dict[str, tuple[dict[int, dict[tuple[int, int, int], float]], dict[int, Any]]]


def _copy_pawley_tables(project: Project) -> _PawleyTables:
    """Pawley の相の |F|² の表と直近の解を控える。"""
    return {
        name: ({i: dict(t) for i, t in ph.f2_tables.items()}, dict(ph.pawley_solutions))
        for name, ph in project.phases.items()
        if ph.pawley
    }


def _restore_pawley_tables(project: Project, saved: _PawleyTables) -> None:
    """`_copy_pawley_tables` の控えに戻す(表の辞書は差し替えず、中身を書き戻す)。"""
    for name, (tables, solutions) in saved.items():
        ph = project.phases[name]
        for i in [i for i in ph.f2_tables if i not in tables]:
            del ph.f2_tables[i]
        for i, table in tables.items():
            current = ph.f2_tables.setdefault(i, {})
            current.clear()
            current.update(table)
        ph.pawley_solutions = dict(solutions)


def _scan_1d(
    project: Project,
    params: Sequence[Parameter],
    step: float,
    half: int,
    progress: Callable[[int, int], None] | None = None,
    frozen: _Frozen | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """params をまとめて倍率 1 ± k·step(k = −half…half)で振った Rwp の列。"""
    base = [p.value for p in params]
    factors = 1.0 + step * np.arange(-half, half + 1)
    rwp = np.empty(len(factors))
    # Pawley の相は各点の計算で強度を解いて表を書き換える。控えておかないと、最後に試した格子で
    # 解いた表が残り、元の格子では範囲の外に中心がある反射(解き直されない)の裾がその値のまま
    # になる(レビュー 2026-12-16 RB-6)
    tables = _copy_pawley_tables(project)
    try:
        for k, f in enumerate(factors):
            _set_scaled(project, params, base, float(f))
            rwp[k] = analytic_rwp(project, frozen)
            if progress is not None:
                progress(k + 1, len(factors))
    finally:
        # 途中で例外(パターンが大きすぎる等)が出ても格子を元に戻す。戻さないと呼び出し側が
        # 「初期値のまま進めます」と言いながら失敗した倍率の格子で次へ進む(レビュー 2026-10-18 M2)
        _set_scaled(project, params, base, 1.0)
        _restore_pawley_tables(project, tables)
    return factors, rwp


def _valley_index(rwp: np.ndarray, *, edge_depth: float | None = None) -> int | None:
    """断面の谷の底の添字。谷が無ければ None。

    谷は、両端から 1 刻み以内でない最小で、Rwp が断面の中央値より CELL_SCAN_VALLEY_DEPTH 以上
    低いもの。端の最小は、谷が範囲の外にあって裾が掛かっているだけとみなす。edge_depth を与えると
    (広げたあとの範囲)、端の最小も、深さがそれ以上なら採る。
    """
    n = len(rwp)
    k = int(np.argmin(rwp))
    median = float(np.median(rwp))
    if not median > 0.0:
        return None
    depth = 1.0 - float(rwp[k]) / median
    if k <= 1 or k >= n - 2:
        return k if edge_depth is not None and depth >= edge_depth else None
    return k if depth >= CELL_SCAN_VALLEY_DEPTH else None


def scan_cell(
    project: Project,
    phase: str,
    *,
    span: float = CELL_SCAN_SPAN,
    min_gain: float = CELL_SCAN_GAIN,
    progress: Callable[[int, int], None] | None = None,
) -> CellScanResult:
    """1 つの相の格子定数を振って、Rwp が最小の初期値に置き換える(改善が小さければ何もしない)。

    Returns:
        CellScanResult。`factors` に採用した倍率(名前 → 倍率)。
    """
    params = independent_cell_lengths(project, phase)
    if not project.histograms or not params:
        return CellScanResult(phase, [], float("nan"), float("nan"), 0.0, 0, message=tr("対象なし"))
    n_points = 0
    values_before = {p.name: p.value for p in project.params}
    frozen = _freeze_others(project, phase)
    rwp0 = analytic_rwp(project, frozen)
    rwp_now = rwp0
    factors_adopted: dict[str, float] = {}
    notes: list[str] = []
    span_used = span
    step = 0.0
    # 等方。±span の断面に谷が無ければ ±CELL_SCAN_WIDE_SPAN に広げてもう一度(最初から広ければ
    # 1 回だけ。同じ範囲を 2 回走査していた、GLM レビュー 2026-10-17 #6)。広げたあとは一番低い点を
    # 採る。相が 2 つ以上あるときは、谷になっていること(端なら CELL_SCAN_EDGE_DEPTH 以上の深さ)を
    # 条件にする(ほかの相の残差に重なっただけの最小を採らない)
    several_phases = any(len(h.contributions) > 1 for h in project.histograms)
    spans = [span] if span >= CELL_SCAN_WIDE_SPAN else [span, CELL_SCAN_WIDE_SPAN]
    for sp in spans:
        # 刻みは実際に使った範囲のもの。広げたあとも各軸の走査とログが最初の範囲(±span/2、
        # 最初の刻み)のままで、a と b が逆向きに 2% ずれた斜方晶は 3 周しても 0.4% 残った
        # (レビュー 2026-12-16 RB-3)
        step, half_sp = scan_step(project, sp)
        f_iso, rwp_iso = _scan_1d(project, params, step, half_sp, progress, frozen)
        n_points += len(f_iso)
        span_used = sp
        if sp != spans[-1]:
            valley = _valley_index(rwp_iso)
        elif several_phases:
            valley = _valley_index(rwp_iso, edge_depth=CELL_SCAN_EDGE_DEPTH)
        else:
            valley = int(np.argmin(rwp_iso))
        if valley is None:
            continue  # 谷が無い(平ら、または端に向かって下がるだけ): 広げる
        k = valley
        if rwp_now - rwp_iso[k] >= min_gain and abs(f_iso[k] - 1.0) > 0.5 * step:
            base = [p.value for p in params]
            _set_scaled(project, params, base, float(f_iso[k]))
            for p in params:
                factors_adopted[p.name] = factors_adopted.get(p.name, 1.0) * float(f_iso[k])
            notes.append(
                tr(
                    "等方 {change:+.3f}%(Rwp {before:.1f} → {after:.1f}%)",
                    change=100 * (f_iso[k] - 1.0),
                    before=100 * rwp_now,
                    after=100 * rwp_iso[k],
                )
            )
            rwp_now = float(rwp_iso[k])
        break  # 谷があった(初期値が底なら何も変えない)、または広げ終わった
    # 各軸(独立な格子定数が 2 つ以上のとき)。改善が止まるまで繰り返す
    if len(params) > 1:
        half_ax = max(math.ceil(0.5 * span_used / step), 1)
        for _round in range(CELL_SCAN_AXIS_ROUNDS):
            improved = False
            for p in params:
                f_ax, rwp_ax = _scan_1d(project, [p], step, half_ax, progress, frozen)
                n_points += len(f_ax)
                k = int(np.argmin(rwp_ax))
                if rwp_now - rwp_ax[k] >= min_gain and abs(f_ax[k] - 1.0) > 0.5 * step:
                    _set_scaled(project, [p], [p.value], float(f_ax[k]))
                    factors_adopted[p.name] = factors_adopted.get(p.name, 1.0) * float(f_ax[k])
                    tag = p.name.rsplit(":", 1)[-1]
                    notes.append(
                        tr(
                            "{axis} {change:+.3f}%(Rwp {before:.1f} → {after:.1f}%)",
                            axis=tag,
                            change=100 * (f_ax[k] - 1.0),
                            before=100 * rwp_now,
                            after=100 * rwp_ax[k],
                        )
                    )
                    rwp_now = float(rwp_ax[k])
                    improved = True
            if not improved:
                break
    # 構造の格子を今の値にそろえる(最後に試した格子のまま残り、すぐ後の要約の相の行に出た)。
    # 値を変えた格子定数(拘束で連動するものも)の esd は前の値のものなので消す
    # (レビュー 2026-12-16 RB-12)
    for ph in project.phases.values():
        ph.sync()
    for p in project.params:
        if p.value != values_before.get(p.name, p.value):
            p.esd = None
    for h in project.histograms:
        h.result = None
    project.last_fit = None
    sep = tr("、")  # 列挙の区切り(英語では ", ")
    if factors_adopted:
        cells = sep.join(f"{p.name.rsplit(':', 1)[-1]} = {p.value:.5f}" for p in params)
        msg = tr(
            "格子定数の初期値を ±{span:.1f}% の範囲で {n_points} 点(刻み {step:.3f}%)振り、"
            "{changes} を採りました。{cells}",
            span=100 * span_used,
            n_points=n_points,
            step=100 * step,
            changes=sep.join(notes),
            cells=cells,
        )
    else:
        msg = tr(
            "格子定数の初期値を ±{span:.1f}% の範囲で {n_points} 点(刻み {step:.3f}%)振りましたが、"
            "初期値のままが最良です(Rwp {rwp:.1f}%)",
            span=100 * span_used,
            n_points=n_points,
            step=100 * step,
            rwp=100 * rwp0,
        )
    return CellScanResult(
        phase, [p.name for p in params], rwp0, rwp_now, step, n_points, factors_adopted, msg
    )


def scan_all_cells(
    project: Project,
    *,
    span: float = CELL_SCAN_SPAN,
    min_gain: float = CELL_SCAN_GAIN,
    phases: Sequence[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[CellScanResult]:
    """全相(または phases)の格子定数を順に走査する。各相の結果を返す。"""
    names = list(phases) if phases is not None else list(project.phases)
    return [
        scan_cell(project, name, span=span, min_gain=min_gain, progress=progress)
        for name in names
        if name in project.phases
    ]
