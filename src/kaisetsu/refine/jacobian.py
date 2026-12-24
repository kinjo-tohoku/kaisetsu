"""半解析的ヤコビアン: パラメータの種類ごとに安い微分を使う。

数値微分では変数 1 個につきパターン全体(プロファイル計算込み)を 1 回計算し直すが、
多くの変数はプロファイルの形を変えない:

- 背景係数 h{i}:bkg:k        ∂y/∂c_k = T_k(x)(Chebyshev 基底)。計算不要
- スケール h{i}:相:scale     ∂y/∂S = y_相 / S。計算不要
- 構造パラメータ 相:サイト:*  強度 I_k ∝ |F_k|² だけが変わる:
                               ∂y/∂p = Σ_k (∂|F_k|²/∂p / |F_k|²) c_k(x)
                               c_k は直近の計算で保存した反射 k の寄与(全波長の和)。
                               ∂|F|²/∂p は構造因子だけを中心差分で求める(プロファイル計算なし)
- 選択配向 h{i}:相:md_r      同様に PO 因子の比で
- それ以外(格子・装置・試料・サイズ・歪み・PDF)は従来どおり残差全体の数値微分

PDF データセットの行は、構造パラメータについても数値微分する(G(r) の計算は安い)。
拘束(tie)は、主パラメータを動かして従属パラメータを評価し直してから構造因子を計算するので
そのまま正しく入る。

出典: 線形パラメータの解析微分は Rietveld 法の標準的な実装(Young, Ch. 1.3)。
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from kaisetsu.errors import InvalidLatticeError, PatternSizeError
from kaisetsu.pattern.calculator import PeakTable, PhaseContribution
from kaisetsu.pattern.peak_windows import assemble_windows
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.profile.texture import coefficient_names
from kaisetsu.refine.lsq import bounded_step
from kaisetsu.reflections.modulated import phase_powder_f2

if TYPE_CHECKING:
    from kaisetsu.refine.parameters import Parameter
    from kaisetsu.refine.project import HistogramEntry, Project

FloatArray = npt.NDArray[np.float64]

_SITE_TAGS = frozenset(
    {"x", "y", "z", "occ", "uiso", "u11", "u22", "u33", "u12", "u13", "u23", "mx", "my", "mz"}
)
_HIST_RE = re.compile(r"^h(\d+):(.+)$")
_WAVE_TAG = re.compile(r"m?[xyz][cs]\d+")


def classify(project: Project, p: Parameter) -> tuple[str, int | None, str | None]:
    """パラメータの種類を返す: ("bkg"|"scale"|"intensity"|"po"|"other", ヒストグラム添字, 相名)。"""
    m = _HIST_RE.match(p.name)
    if m:
        i = int(m.group(1))
        rest = m.group(2)
        if rest.startswith("bkg:"):
            return "bkg", i, None
        parts = rest.split(":")
        if len(parts) == 2 and parts[0] in project.phases:
            if parts[1] == "scale":
                return "scale", i, parts[0]
            if parts[1] == "md_r" or parts[1].startswith("sh"):
                return "po", i, parts[0]
        return "other", i, None
    parts = p.name.split(":")
    if len(parts) == 3 and parts[0] in project.phases and parts[1] not in ("cell", "mod"):
        # サイトの量と、変調の Fourier 係数(xc1、mzs2 など)は強度だけを変える
        if parts[2] in _SITE_TAGS or _WAVE_TAG.fullmatch(parts[2]):
            return "intensity", None, parts[0]
    return "other", None, None


def _set_value(project: Project, p: Parameter, value: float) -> None:
    """p の値を value にし、拘束を評価してモデルに書き込む。

    微分のために動かした値を戻すときは、動かす前の値をそのまま代入する。`p.value += h` のあと
    `p.value -= h` では (v + h) − h が 1 ulp ずれることがあり、後の数値微分の列が僅かに違う状態との
    差になる(感度の無い変数の列が厳密な 0 にならず 1e-9 の雑音になって「感度がありません」の
    判定を逃し、他の変数の esd が数 % 変わった。レビュー 2026-12-12 RC-5)。
    """
    p.value = value
    project.params.evaluate_ties()
    project.params.apply_all()
    for ph in project.phases.values():
        ph.sync()


def _f2_for(project: Project, hist: HistogramEntry, phase: str) -> FloatArray:
    ph = project.phases[phase]
    ph.sync()
    res = hist.result
    assert res is not None
    k = list(hist.contributions).index(phase)
    tbl = res.peaks[k]
    return phase_powder_f2(
        ph.structure,
        tbl.hkl,
        tbl.satellite,
        hist.instrument.radiation,
        anomalous=hist.anomalous,
        override=hist.scattering_overrides(),
    )


def _extinction_for(
    hist: HistogramEntry, pc: PhaseContribution, tbl: PeakTable, f2: FloatArray
) -> FloatArray:
    """反射ごとの Sabine 消衰補正(CW は λ1 の位置、TOF はバンク 2θ と λ = 2 d sinθ)。"""
    inst = hist.instrument
    if isinstance(inst, TOFInstrument):
        tth = abs(inst.two_theta)  # 負のバンク角(レビュー 2026-12-12 PF-4)
        lam = 2.0 * tbl.d * math.sin(math.radians(tth / 2.0))
        return pc.extinction_factor(f2, lam, tth, False)
    pos = np.where(np.isfinite(tbl.two_theta), tbl.two_theta, 90.0)
    return pc.extinction_factor(f2, inst.radiation.wavelength, pos, inst.radiation.is_xray)


def _assemble(hist: HistogramEntry, phase: str, ratio: FloatArray) -> FloatArray:
    """反射ごとの相対変化 ratio_k から ∂y/∂p(全点)を組み立てる。"""
    res = hist.result
    assert res is not None
    k = list(hist.contributions).index(phase)
    tbl = res.peaks[k]
    dy = np.zeros(len(res.x))
    if tbl.contrib_flat is not None and tbl.contrib_offsets is not None:
        # 寄与が 1 本の配列になっていれば、反射ごとの配列をたどらずに同じ順序で足す
        assemble_windows(
            dy,
            np.ascontiguousarray(ratio, dtype=np.float64),
            tbl.contrib_flat,
            tbl.contrib_offsets,
            tbl.window_start,
            tbl.window_stop,
        )
        return dy
    for j in np.nonzero(np.isfinite(ratio) & (ratio != 0.0))[0]:
        a, b = int(tbl.window_start[j]), int(tbl.window_stop[j])
        if b > a and len(tbl.contributions[j]) == b - a:
            dy[a:b] += ratio[j] * tbl.contributions[j]
    return dy


def project_jacobian(
    project: Project,
    numerical_residual: FloatArray | None = None,
    residual_fn: Callable[[], FloatArray] | None = None,
    perturbed_fn: Callable[[], FloatArray] | None = None,
) -> FloatArray:
    """現在のパラメータでの残差ヤコビアン (N_resid, N_free)。

    呼ぶ前に `project.residuals()` が評価されていること(各ヒストグラムの result が現在の状態)。
    residual_fn を渡すと数値微分にそれを使う(ピーク幅の罰則行を含む残差など)。
    罰則行は背景・スケール・構造パラメータに依存しないので、解析列ではデータ行だけ埋める。
    perturbed_fn は、値を動かした先の残差を求める関数(residual_fn と同じ値を返すこと)。動かした
    先の result は列ごとに捨てるので、反射ごとの寄与を作らない安い計算を渡せる。
    """
    fn = residual_fn if residual_fn is not None else project.residuals
    moved_fn = perturbed_fn if perturbed_fn is not None else fn
    params = project.params
    free = params.free()
    hists = project.histograms
    pdfs = project.pdf_datasets
    masks = [h.mask() for h in hists]
    pdf_masks = [g.mask() for g in pdfs]
    sw_h = []
    for h, m in zip(hists, masks, strict=True):
        sw_h.append(np.sqrt(h.fit_weights()[m] * h.weight_factor))
    sw_g = [
        np.sqrt(g.data.weight[m] * g.weight_factor) for g, m in zip(pdfs, pdf_masks, strict=True)
    ]
    offsets_h: list[int] = []
    n = 0
    for m in masks:
        offsets_h.append(n)
        n += int(np.count_nonzero(m))
    offsets_g: list[int] = []
    for m in pdf_masks:
        offsets_g.append(n)
        n += int(np.count_nonzero(m))
    base = numerical_residual if numerical_residual is not None else fn()
    assert len(base) >= n
    # 基準(現在値)の計算結果。数値微分の列は fn() で全ヒストグラムの result を摂動後の値に
    # 書き換えるので、列ごとにこれを戻す(戻さないと後の解析列が摂動後のプロファイル c_k と
    # y_phases で作られ、esd と相関が 0.3% ずれる。レビュー 2026-10-17 #8)
    base_results = [h.result for h in hists]
    base_pdf_results = [g.result for g in pdfs]

    def restore_results() -> None:
        for h, r in zip(hists, base_results, strict=True):
            h.result = r
        for g, gr in zip(pdfs, base_pdf_results, strict=True):
            g.result = gr

    jac = np.zeros((len(base), len(free)))
    # 主パラメータ → それに従属するパラメータ名(拘束の連鎖)
    dependents: dict[str, list[str]] = {}
    for q in params:
        if q.tie is not None:
            for master in q.tie.masters:
                dependents.setdefault(master, []).append(q.name)
    for col, p in enumerate(free):
        kind, hi, phase = classify(project, p)
        deps = dependents.get(p.name, [])
        if deps and (
            hi is not None
            or kind != "intensity"
            or any(classify(project, params[d]) != ("intensity", None, phase) for d in deps)
        ):
            # 背景・スケールの解析列は自分のヒストグラムの行しか埋めず、他のヒストグラムや
            # 他の相に従属パラメータがあっても連鎖が入らない(レビュー 2026-10-17 #3)。
            # 同じ相の構造パラメータ(強度だけを変える量)同士の拘束だけは _set_value → _f2_for で
            # 相ごと再計算されるので解析のまま。従属側が同じ相でも格子定数のように強度以外
            # (ピーク位置・体積)を変える量なら、その分が解析列に入らない(占有率に格子定数を
            # 連動させた拘束で列の 99.99% が欠けた。レビュー 2026-12-12 C-07)。
            # それ以外は残差全体の数値微分に落とす。
            kind = "other"
        if kind == "bkg" and hi is not None:
            h = hists[hi]
            k = int(p.name.rsplit(":", 1)[-1])
            basis = h.background.basis(h.data.x)[:, k]
            o = offsets_h[hi]
            jac[o : o + len(sw_h[hi]), col] = -sw_h[hi] * basis[masks[hi]]
            continue
        if kind == "scale" and hi is not None and phase is not None and p.value > 0:
            h = hists[hi]
            res = h.result
            assert res is not None
            k = list(h.contributions).index(phase)
            o = offsets_h[hi]
            jac[o : o + len(sw_h[hi]), col] = -sw_h[hi] * (res.y_phases[k][masks[hi]] / p.value)
            continue
        if kind in ("intensity", "po") and phase is not None:
            ph = project.phases[phase]
            if not ph.uses_f2_table:
                step = p.step
                targets = [(hi, hists[hi])] if hi is not None else list(enumerate(hists))
                for i, h in targets:
                    if phase not in h.contributions or h.result is None:
                        continue
                    if kind == "intensity":
                        v0 = p.value
                        _set_value(project, p, v0 + step)
                        f2_plus = _f2_for(project, h, phase)
                        _set_value(project, p, v0 - step)
                        f2_minus = _f2_for(project, h, phase)
                        _set_value(project, p, v0)
                        tbl = h.result.peaks[list(h.contributions).index(phase)]
                        pc = h.contributions[phase]
                        if pc.extinction != 0.0:
                            # 消衰は |F|² に依存するので、強度 |F|² E(|F|²) ごと差分を取る
                            f2_plus = f2_plus * _extinction_for(h, pc, tbl, f2_plus)
                            f2_minus = f2_minus * _extinction_for(h, pc, tbl, f2_minus)
                            f2_base = tbl.f2 * _extinction_for(h, pc, tbl, tbl.f2)
                        else:
                            f2_base = tbl.f2
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ratio = np.where(
                                f2_base > 0, (f2_plus - f2_minus) / (2.0 * step * f2_base), 0.0
                            )
                    else:
                        pc = h.contributions[phase]
                        tbl = h.result.peaks[list(h.contributions).index(phase)]
                        pc.structure = ph.structure
                        if p.name.endswith(":md_r"):
                            po0 = pc.orientation_factor(tbl.hkl)
                            po1 = pc.orientation_factor(tbl.hkl, march_dollase_r=p.value + step)
                        else:
                            # 球面調和関数の係数: O は係数に線形なので差分が厳密
                            assert pc.sh_coefficients is not None
                            k_sh = coefficient_names(pc.texture_basis()).index(
                                p.name.split(":")[-1]
                            )
                            c1 = pc.sh_coefficients.copy()
                            c1[k_sh] += step
                            po0 = pc.orientation_factor(tbl.hkl)
                            po1 = pc.orientation_factor(tbl.hkl, sh_coefficients=c1)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ratio = np.where(po0 > 0, (po1 - po0) / (step * po0), 0.0)
                    dy = _assemble(h, phase, ratio)
                    o = offsets_h[i]
                    jac[o : o + len(sw_h[i]), col] = -sw_h[i] * dy[masks[i]]
                if pdfs and kind == "intensity":
                    # PDF の行は数値微分
                    v0 = p.value
                    _set_value(project, p, v0 + step)
                    for gi, g in enumerate(pdfs):
                        gres = project.calculate_pdf(gi)
                        o = offsets_g[gi]
                        base_g = base[o : o + len(sw_g[gi])]
                        new_g = sw_g[gi] * (g.data.g[pdf_masks[gi]] - gres.g_calc[pdf_masks[gi]])
                        jac[o : o + len(sw_g[gi]), col] = (new_g - base_g) / step
                    _set_value(project, p, v0)
                    restore_results()
                # 相がどのヒストグラムにも入っていなければ列は 0 のまま(数値微分でも 0 になる)
                continue
        # それ以外は数値微分(前進差分、上限に近ければ後退。両側に余地が無ければ広い側に縮める)
        step = bounded_step(p.value, p.step, p.min, p.max)
        if step == 0.0:
            continue  # 上下限が一致していて動かせない(列は 0 のまま)
        r1: FloatArray | None
        v0 = p.value
        try:
            _set_value(project, p, v0 + step)
            r1 = moved_fn()
        except (PatternSizeError, InvalidLatticeError):
            # 動かした先が実在しない格子か巨大なパターン(三斜晶の角度が端にあるとき)。
            # 列は 0 のままにして、最小二乗にその方向を使わせない(レビュー 2026-10-18 M1)
            r1 = None
        _set_value(project, p, v0)
        restore_results()
        if r1 is not None:
            jac[:, col] = (r1 - base) / step
    # 数値微分で動かした結果は列ごとに基準の result に戻してあるので、最後の再計算は要らない
    return jac
