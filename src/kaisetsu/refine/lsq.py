"""最小二乗精密化のドライバ(Levenberg-Marquardt / Trust Region Reflective)。

目的関数は重み付き残差 r_i = sqrt(w_i) (y_obs,i - y_calc,i) の二乗和。
ヤコビアンは、呼び出し側が渡した関数(jacobian_fn。`Project` では、変数ごとにパターンを計算し直さずに
求める `kaisetsu.refine.jacobian`)で求める。渡されなければ、パラメータごとの刻み(`Parameter.step`)
による差分(前進。上限に近ければ後退)で求める。
収束後、共分散 (J^T J)^{-1} × χ²_red から esd と相関行列を得る。J^T J は列を正規化して
固有値分解し、特異な方向を捨てた擬似逆行列にする(`covariance_from_jacobian`)。

出典: W. H. Press et al., *Numerical Recipes*, Ch. 15; Young, *The Rietveld Method*, Ch. 1.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares

from kaisetsu.errors import InvalidLatticeError, PatternSizeError
from kaisetsu.i18n import tr
from kaisetsu.refine.parameters import ParameterSet

FloatArray = npt.NDArray[np.float64]


@dataclass
class FitResult:
    """精密化の結果。"""

    names: list[str]
    values: FloatArray
    esd: FloatArray
    covariance: FloatArray
    correlation: FloatArray
    chi2: float
    n_data: int
    n_params: int
    n_evaluations: int
    success: bool
    message: str
    elapsed: float
    history: list[float] = field(default_factory=list)
    #: 微分が 0 でデータに感度の無い変数(esd は 0、相関は 0 にしてある)
    insensitive: list[str] = field(default_factory=list)
    #: J^T J の特異方向ごとの変数の組(このデータでは組み合わせでしか決まらない)
    degenerate: list[list[str]] = field(default_factory=list)
    #: scipy.optimize.least_squares の終了状態(0 = 評価回数の上限で停止、1 = gtol、2 = ftol、
    #: 3 = xtol、4 = ftol と xtol、-1 = 不正な入力)。未収束の種類はこれで判定する
    status: int = -1

    @property
    def hit_evaluation_limit(self) -> bool:
        """評価回数の上限(max_nfev)で止まったか。"""
        return not self.success and self.status == 0

    def high_correlations(self, threshold: float = 0.9) -> list[tuple[str, str, float]]:
        out = []
        n = len(self.names)
        for i in range(n):
            for j in range(i + 1, n):
                c = float(self.correlation[i, j])
                if abs(c) >= threshold:
                    out.append((self.names[i], self.names[j], c))
        return sorted(out, key=lambda t: -abs(t[2]))

    def summary(self) -> str:
        lines = [
            (
                tr("収束: 成功({message})", message=self.message)
                if self.success
                else tr("収束: 未収束({message})", message=self.message)
            ),
            tr(
                "χ² = {chi2:.4f}, データ点 {n_data}, 変数 {n_params}, "
                "関数評価 {n_eval} 回, {elapsed:.1f} 秒",
                chi2=self.chi2,
                n_data=self.n_data,
                n_params=self.n_params,
                n_eval=self.n_evaluations,
                elapsed=self.elapsed,
            ),
        ]
        for n, v, e in zip(self.names, self.values, self.esd, strict=True):
            lines.append(f"  {n:32s} = {v:14.6g} ± {e:.3g}")
        hc = self.high_correlations()
        if hc:
            lines.append(tr("相関の強い組 (|ρ| ≥ 0.9):"))
            for a, b, c in hc[:10]:
                lines.append(f"  {a} – {b}: {c:+.3f}")
        if self.insensitive:
            lines.append(
                tr(
                    "データに感度が無い変数(微分が 0、esd は出せない): {names}",
                    names=", ".join(self.insensitive),
                )
            )
        for group in self.degenerate:
            lines.append(
                tr("組み合わせでしか決まらない変数(行列が特異): {names}", names=", ".join(group))
            )
        return "\n".join(lines)


def bounded_step(value: float, step: float, lower: float, upper: float) -> float:
    """数値微分の刻み(符号付き)。上限に近ければ後退差分、両側に余地が無ければ広い側に縮める。

    上下限が一致していて動かせないときは 0 を返す(呼び出し側は列を 0 にする)。
    以前は後退差分が下限を割ったら下限に丸めて刻みを「下限 − 現在値」にしていたので、
    現在値が下限ちょうどで刻みが上下限の幅より大きいと 0 で割って NaN の列が入った
    (GLM / DeepSeek レビュー 2026-10-17)。
    """
    step = abs(float(step))
    if value + step <= upper:
        return step
    if value - step >= lower:
        return -step
    room_up = max(upper - value, 0.0)
    room_down = max(value - lower, 0.0)
    return room_up if room_up >= room_down else -room_down


def numerical_jacobian(
    fun: Callable[[FloatArray], FloatArray],
    x: FloatArray,
    steps: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    base: FloatArray | None = None,
) -> FloatArray:
    """前進差分ヤコビアン。上限に近いパラメータは後退差分にする(`bounded_step`)。"""
    r0 = fun(x) if base is None else base
    jac = np.empty((len(r0), len(x)))
    for k in range(len(x)):
        h = bounded_step(float(x[k]), float(steps[k]), float(lower[k]), float(upper[k]))
        if h == 0.0:
            jac[:, k] = 0.0  # 上下限が一致していて動かせない
            continue
        xk = x.copy()
        xk[k] += h
        jac[:, k] = (fun(xk) - r0) / h
    return jac


class ResidualReuse(Protocol):
    """直前に計算した点の残差を使い回すための、モデルの側の窓口(`refine_least_squares` の reuse)。

    最小二乗は、同じ点の残差を続けて求めることがある(歩を受け入れた直後のヤコビアンの基準、
    最初の点、最後の点)。全部のパラメータの値が直前の計算と同じで、`state` も同じなら、モデルは
    同じ状態なので、計算し直さずに前の残差を返し、`restore` で計算結果を前のものに戻す。
    """

    def state(self) -> object:
        """パラメータの値だけでは決まらないモデルの状態(== で比べられるもの)。"""
        ...

    def save(self) -> object:
        """残差の計算が書き換えるもの(計算結果)を取っておく。"""
        ...

    def restore(self, saved: object) -> None:
        """`save` で取っておいたものに戻す。"""
        ...


def refine_least_squares(
    params: ParameterSet,
    residual_fn: Callable[[], FloatArray],
    *,
    max_cycles: int = 20,
    ftol: float = 1e-6,
    xtol: float = 1e-8,
    verbose: int = 0,
    progress: Callable[[int, float], None] | None = None,
    jacobian_fn: Callable[[FloatArray], FloatArray] | None = None,
    n_penalty: int = 0,
    reuse: ResidualReuse | None = None,
) -> FitResult:
    """ParameterSet の精密化変数を最小二乗で最適化する。

    Args:
        params: パラメータ集合(vary の立ったものが変数)
        residual_fn: 現在のパラメータでの重み付き残差ベクトルを返す関数
        max_cycles: 反復(ヤコビアン評価)回数の上限
        ftol, xtol: 収束判定(scipy.optimize.least_squares に渡す)
        verbose: 0, 1, 2
        progress: 各反復後に (反復回数, χ²) で呼ばれる関数
        jacobian_fn: 直近の残差(residual_fn の返り値)を受け取り、現在のパラメータでの
            ヤコビアン (N_resid, N_free) を返す関数。None なら前進差分
        n_penalty: residual_fn の末尾にある罰則行の数。最適化には使うが、χ² とデータ点数
            からは除く
        reuse: 渡すと、直前に計算した点と同じ状態での残差を計算し直さない(`ResidualReuse`)。
            residual_fn がモデルの状態だけで決まるときに限る。評価回数は計算し直したときと
            同じに数える

    最初の点で微分が 0 の変数(その変数を動かしても残差が変わらない。Le Bail に切り替えた相の
    原子座標、Bragg-Brentano の disp_x、全範囲で 0 に切られた幅の U, V, W など)は、この精密化の
    間は固定して残りだけを動かす。scipy の TRF は微分が 0 の変数にも歩を出し、値を上下限まで
    飛ばしたり往復させたりする(構造を精密化した後に相を Le Bail にして精密化すると O の x が
    5.9 になり、Rietveld に戻すと Rwp 138%。disp_x を入れただけで収束しなくなる。レビュー
    2026-12-12 RC-1)。外した変数は `FitResult.insensitive` に入り、esd は 0 になる。χ² の自由度は
    データ点数 − (変数の数 − 感度の無い変数の数)。`FitResult.n_params` は感度の無いものも含む数。
    """
    free = params.free()
    if not free:
        raise ValueError(tr("精密化するパラメータがありません(vary を立ててください)"))
    lower, upper = params.bounds()
    x0 = np.clip(params.vector(), lower, upper)
    n_eval = 0
    history: list[float] = []
    t0 = time.perf_counter()
    n_par = len(free)
    # n_used: 自由度に数える変数の数(感度の無い変数を外したら、その分を引く)
    state = {"ssq": float("nan"), "n_data": 0, "n_used": n_par}
    # 直前に残差を計算した点(全パラメータの値、モデルの状態、残差、計算結果)。reuse が無ければ空
    last: dict[str, Any] = {}

    def all_values() -> FloatArray:
        return np.array([p.value for p in params], dtype=np.float64)

    def remembered() -> FloatArray | None:
        """今のモデルが直前に計算した点と同じ状態なら、その残差(計算結果も前のものに戻す)。"""
        if reuse is None or not last:
            return None
        if not np.array_equal(all_values(), last["values"]) or reuse.state() != last["state"]:
            return None
        reuse.restore(last["saved"])
        return np.array(last["r"], dtype=np.float64)

    def remember(r: FloatArray) -> None:
        if reuse is not None:
            last.update(values=all_values(), state=reuse.state(), r=np.array(r), saved=reuse.save())

    def fun(x: FloatArray) -> FloatArray:
        nonlocal n_eval
        n_eval += 1
        params.set_vector(x)
        kept = remembered()
        if kept is not None:
            r = kept
        else:
            try:
                r = residual_fn()
            except (PatternSizeError, InvalidLatticeError):
                # 格子定数や幅が発散した試行点、または実在しない格子(三斜晶の角度が端)。最初の
                # 点なら呼び出し側に知らせ、途中なら「残差が巨大」として扱い、信頼領域を縮めて
                # 別の点を試させる(InvalidLatticeError はレビュー 2026-10-18 M1)
                last.clear()
                if state["n_data"] == 0:
                    raise
                r = np.full(int(state["n_data"]) + n_penalty, 1e10)
            else:
                if np.all(np.isfinite(r)):
                    remember(r)
                else:
                    last.clear()
                    r = np.where(np.isfinite(r), r, 1e10)
        rd = r[: len(r) - n_penalty] if n_penalty else r
        state["ssq"] = float(np.dot(rd, rd))
        state["n_data"] = len(rd)
        return r

    def reduced_chi2() -> float:
        dof = max(state["n_data"] - state["n_used"], 1)
        return state["ssq"] / dof

    def jac(x: FloatArray) -> FloatArray:
        # 上下限と刻みは今の自由変数(感度の無い変数を外した後はその残り)から取る
        base = fun(x)
        if jacobian_fn is not None:
            j = jacobian_fn(base)
            params.set_vector(x)
            return j
        lo, hi = params.bounds()
        j = numerical_jacobian(fun, x, params.steps(), lo, hi, base)
        params.set_vector(x)  # fun の副作用でずれた値を戻す
        return j

    # 最初の点のヤコビアンで感度の無い変数(列が 0)を見つける。このヤコビアンは scipy の
    # 最初の反復にそのまま渡すので、余分な計算は残差 1 回分だけ
    j_first = jac(x0)
    norms = np.linalg.norm(j_first, axis=0)
    alive = np.isfinite(norms) & (norms > 0.0)
    dead = [p for p, ok in zip(free, alive, strict=True) if not ok]
    state["n_used"] = n_par - len(dead)

    kwargs: dict[str, Any] = {}
    if "callback" in inspect.signature(least_squares).parameters:

        def _cb(intermediate_result: Any = None, *args: Any) -> None:
            # SciPy のバージョンにより OptimizeResult か x 配列が渡される。
            # どちらでも直近の残差評価(受理された点)から χ²_red を出す。
            if hasattr(intermediate_result, "cost"):
                dof = max(state["n_data"] - state["n_used"], 1)
                chi2 = float(2.0 * intermediate_result.cost) / dof
            else:
                chi2 = reduced_chi2()
            history.append(chi2)
            if progress is not None:
                progress(len(history), chi2)

        kwargs["callback"] = _cb

    x_final = x0.copy()
    jac_final = np.zeros_like(j_first)
    if not alive.any():
        # どの変数もデータに感度を持たない。動かすものが無いので何もしない
        success, status = True, 1
        message = tr("動かせる変数がありません(どの変数も微分が 0)")
    else:
        # 感度の無い変数は、この精密化の間だけ自由変数から外す(終わったらフラグを戻す)。
        # fun / jac / jacobian_fn は params.free() を見るので、残りの変数だけの問題になる
        for p in dead:
            p.vary = False
        x_start = x0[alive].copy()
        cached: list[FloatArray] = [j_first[:, alive]]

        def jac_start(x: FloatArray) -> FloatArray:
            """最初の点では上で求めたヤコビアンを使い回す(2 回計算しない)。"""
            if cached and np.array_equal(x, x_start):
                return cached.pop()
            return jac(x)

        try:
            lo, hi = params.bounds()
            common: dict[str, Any] = {
                "jac": jac_start, "bounds": (lo, hi), "method": "trf", "x_scale": "jac",
                "ftol": ftol, "xtol": xtol, "gtol": 1e-10,
                "max_nfev": max(3 * max_cycles, 5), "verbose": verbose,
            }  # fmt: skip
            try:
                res = least_squares(fun, x_start, **common, **kwargs)
            except TypeError:
                cached[:] = [j_first[:, alive]]
                res = least_squares(fun, x_start, **common)
        finally:
            for p in dead:
                p.vary = True
        x_final[alive] = res.x
        jac_final[:, alive] = res.jac
        success, message = bool(res.success), str(res.message)
        status = int(getattr(res, "status", -1))

    params.set_vector(x_final)
    kept = remembered()
    r = residual_fn() if kept is None else kept
    if n_penalty:
        r = r[: len(r) - n_penalty]
    n_data = len(r)
    # 感度の無い変数(微分が 0 の列。最初の点で外したものと、最後の点で 0 になったもの)は
    # データから推定していないので自由度に数えない。以前は数えていたので、Le Bail の相の原子座標や
    # Bragg-Brentano の disp_x にチェックが残っていると、その数だけ自由度が減って χ² と esd が
    # 大きめに出た(`covariance_from_jacobian` の感度なしの判定と同じ。レビュー 2026-12-16 RA-8)
    final_norms = np.linalg.norm(jac_final, axis=0)
    n_used = int(np.count_nonzero(np.isfinite(final_norms) & (final_norms > 0.0)))
    dof = max(n_data - n_used, 1)
    chi2 = float(np.sum(r**2) / dof)
    cov, esd, corr, insens, degen = covariance_from_jacobian(jac_final, chi2)
    params.set_esd(esd, cov)
    names = [p.name for p in free]
    return FitResult(
        names=names,
        values=np.asarray(x_final, dtype=np.float64),
        esd=esd,
        covariance=cov,
        correlation=corr,
        chi2=chi2,
        n_data=n_data,
        n_params=n_par,
        n_evaluations=n_eval,
        success=success,
        message=message,
        elapsed=time.perf_counter() - t0,
        history=history,
        insensitive=[names[i] for i in insens],
        degenerate=[[names[i] for i in idx] for idx in degen],
        status=status,
    )


#: 列を正規化した J^T J の固有値が(最大固有値 × この比)より小さい方向は特異として捨てる
COV_RCOND = 1.0e-14
#: 特異方向の固有ベクトルで、この大きさ以上の成分を持つ変数を「組み合わせ」として報告する
DEGENERATE_COMPONENT = 0.3


def covariance_from_jacobian(
    jac: FloatArray, chi2: float, rcond: float = COV_RCOND
) -> tuple[FloatArray, FloatArray, FloatArray, list[int], list[list[int]]]:
    """ヤコビアンから共分散 (J^T J)^{-1} χ²_red、esd、相関行列を安定に求める。

    `np.linalg.inv` は特異に近い行列でも例外を出さずに桁違いの値を返すことがあり、その
    共分散から作った相関係数は |ρ| > 1 になる(ガウス幅 Γ_G² が全範囲で負になって V, W の
    微分が 0 になった CaF2 の実験室データで、|ρ| = 8.9 のような組が 11 組出た)。ここでは

    1. 列をそのノルムで割って J^T J の対角を 1 にし(条件数を下げる)、
    2. 固有値分解で、最大固有値 × rcond より小さい固有値の方向を 0 とする擬似逆行列を作る

    ので共分散は常に半正定値で |ρ| ≤ 1 になる。ノルムが 0 の列(その変数を変えても残差が
    変わらない)は感度無しとして esd = 0、相関 0 にし、捨てた固有方向は成分の大きい変数の
    組として返す(このデータでは組み合わせでしか決まらない)。

    Returns:
        (共分散, esd, 相関行列, 感度の無い変数の添字, 特異方向ごとの変数の添字)

    出典: Press et al., *Numerical Recipes*, Ch. 15.4(共分散)と Ch. 2.6(SVD による擬似逆行列)
    """
    j = np.asarray(jac, dtype=np.float64)
    if j.ndim != 2:
        raise ValueError("ヤコビアンは 2 次元配列でなければなりません")
    n = j.shape[1]
    norms = np.linalg.norm(j, axis=0)
    good = np.isfinite(norms) & (norms > 0.0)
    insens = [int(i) for i in np.flatnonzero(~good)]
    scale = np.where(good, norms, 1.0)
    js = np.where(good[None, :], j / scale, 0.0)
    jtj = js.T @ js
    jtj = 0.5 * (jtj + jtj.T)
    w, v = np.linalg.eigh(jtj)
    w_max = float(w.max()) if n else 0.0
    keep = w > max(rcond * w_max, 0.0)
    inv_w = np.where(keep, 1.0 / np.where(keep, w, 1.0), 0.0)
    cov_s = (v * inv_w) @ v.T
    cov = cov_s / np.outer(scale, scale) * chi2
    cov = 0.5 * (cov + cov.T)
    cov[insens, :] = 0.0
    cov[:, insens] = 0.0
    esd = np.sqrt(np.maximum(np.diag(cov), 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov / np.outer(esd, esd)
    corr[~np.isfinite(corr)] = 0.0
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    degen: list[list[int]] = []
    for k in np.flatnonzero(~keep):
        idx = [
            int(i)
            for i in np.flatnonzero(np.abs(v[:, k]) >= DEGENERATE_COMPONENT)
            if int(i) not in insens
        ]
        if len(idx) >= 2:
            degen.append(idx)
    return cov, esd, corr, insens, degen


#: ゼロ点と試料変位を両方動かしたとき、相関がこれ以上なら「区別できていない」と知らせる
POSITION_CORRELATION_WARN = 0.95


def position_correlations(
    fit: FitResult | None, threshold: float = POSITION_CORRELATION_WARN
) -> list[tuple[str, str, float]]:
    """同じヒストグラムのゼロ点と試料変位が両方動いていて相関が強い組 [(ゼロ点, 変位, ρ)]。

    ゼロ点(定数)と試料変位(平板 cos θ、キャピラリ cos 2θ / sin 2θ)は 2θ 範囲が狭いと
    区別できず、両方動かすと格子定数の esd が膨らむ。標準手順の位置の試行と
    `Project.diagnostics()` が使う(レビュー 2026-10-17 精密化 #1)。
    """
    if fit is None:
        return []
    out: list[tuple[str, str, float]] = []
    for i, z in enumerate(fit.names):
        if not z.endswith(":inst:zero"):
            continue
        head = z.split(":", 1)[0]
        for j, d in enumerate(fit.names):
            if not d.startswith(f"{head}:sample:disp"):
                continue
            c = float(fit.correlation[i, j])
            if abs(c) >= threshold:
                out.append((z, d, c))
    return out


#: 試料変位と格子定数の相関がこれ以上なら「区別できていない」とみなす
DISPLACEMENT_CELL_CORRELATION = 0.99


def displacement_cell_correlations(
    fit: FitResult | None, threshold: float = DISPLACEMENT_CELL_CORRELATION
) -> list[tuple[str, str, float]]:
    """試料変位と格子定数(長さ)の相関が強い組 [(変位, 格子定数, ρ)]。

    キャピラリのビーム方向のずれは Δ2θ ∝ sin 2θ で、低角では 2θ にほぼ比例する。格子が一様に
    伸び縮みしたときのずれ(Δ2θ ∝ tan θ)と形が同じになるので、2θ の範囲が低角に寄った
    データでは 2 つを区別できず、変位が数 mm、格子定数が 1% 以上流れる(COD 7000344、
    7〜60°: ρ = −0.994〜−0.997、変位 3.1 ± 0.4 mm、格子定数は CIF から −1.76%。変位を固定
    すると −0.27%。docs/validation/open_data_checks.md)。標準手順の位置の試行と
    `Project.diagnostics()`、`Project.reach_report()` が使う。
    """
    if fit is None:
        return []
    out: list[tuple[str, str, float]] = []
    for i, d in enumerate(fit.names):
        if ":sample:disp" not in d:
            continue
        for j, c in enumerate(fit.names):
            parts = c.split(":")
            if len(parts) != 3 or parts[1] != "cell" or parts[2] not in ("a", "b", "c"):
                continue
            rho = float(fit.correlation[i, j])
            if abs(rho) >= threshold:
                out.append((d, c, rho))
    return out


def convergence_note(fit: FitResult | None, *, short: bool = False, prefix: bool = True) -> str:
    """未収束の精密化に添える注意(収束していれば空文字)。

    scipy の least_squares は関数評価回数の上限(max_nfev)で止まると success=False を返すが
    例外にはならない。GUI の「完了」、逐次精密化の行、`Project.diagnostics()`(結果の要約、
    CLI)はこの文を添えて利用者に知らせる(レビュー 2026-10-17 #5)。上限で止まったかは
    scipy のメッセージ文字列ではなく `FitResult.status`(0)で判定する。short は表の備考向けの
    短い形。prefix が偽なら文頭の「注意: 」を付けない(呼び出し側が自分で付けるとき。訳した文から
    日本語の接頭辞を removeprefix しても外れないので、こちらで付けないようにする)。
    """
    if fit is None or fit.success:
        return ""
    capped = fit.hit_evaluation_limit
    if short:
        if capped:
            return tr("未収束(評価回数の上限で停止)")
        return tr("未収束({message})", message=fit.message)
    if capped:
        body = tr(
            "評価回数の上限で止まり、収束していません(値は途中のものです)。"
            "「精密化を実行」をもう一度押すと続きから動きます"
        )
    else:
        body = tr("収束していません({message})", message=fit.message)
    return tr("注意: {note}", note=body) if prefix else body
