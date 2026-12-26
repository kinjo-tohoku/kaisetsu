"""Rietveld 結果から MEM の入力を作る。MEM パターンフィッティング(MPF)。

観測構造因子: Rietveld 分配で得た "観測" 積分強度 I_obs,k から
    |F_obs|² = |F_calc|² I_obs / I_calc、位相はモデル(初回)または前回の MEM 密度(2 回目以降)から。
    σ(|F|) は I_obs の誤差伝播 σ(I_obs) から(σ(F²) = F²_calc σ(I)/I_calc、σ(|F|) = σ(F²)/(2|F|))。
    X 線では異常分散 f′, f″ を除く: MEM の密度は f0 だけの電子密度(F000 = Σ f0(0) = 電子数)なので
    |F_obs|² に |F_calc(f0)|² / |F_calc(f0 + f′ + if″)|² を掛け、位相も f0 だけの F_calc から取る
    (RIETAN-FP / Dysnomia と同じ扱い。F. Izumi & R. A. Dilanian, Recent Res. Devel. Phys. 3,
    699 (2002))。

MPF(Takata, Nishibori & Sakata, Z. Kristallogr. 216, 71 (2001)):
    1. Rietveld 精密化 → F_obs(位相はモデル)
    2. MEM → 密度 ρ_MEM → F_MEM(h)
    3. |F_MEM|² を固定した構造因子表としてパターンフィッティング(既定で動かすのはスケール・背景・
       格子定数。`run_mpf` の fit_patterns で変えられる)
       → 重なった反射を F_MEM の比で再分配した新しい F_obs(位相は F_MEM)。
       X 線では表に |F_calc(f0 + f′ + if″)|² / |F_calc(f0)|² を掛けて異常分散を戻す
       (F_MEM は f0 だけの電子密度の構造因子、観測強度には f′, f″ が入っている)
    4. 2 に戻る。Rwp の変化が小さくなるか、回数の上限(n_cycles)まで繰り返す。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.structure import Structure
from kaisetsu.i18n import tr
from kaisetsu.mem.core import MEMInput, MEMResult, run_mem
from kaisetsu.pdf.calculator import scattering_lengths
from kaisetsu.refine.project import Project
from kaisetsu.refine.rfactors import (
    partition_intensities,
    partition_uncertainties,
    reflections_inside,
)
from kaisetsu.reflections.structure_factor import (
    powder_structure_factor_squared,
    species_scattering_factors,
    structure_factors,
)
from kaisetsu.scattering import Radiation

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
ComplexArray = npt.NDArray[np.complex128]

HklKey = tuple[int, int, int]


@dataclass
class ObservedStructureFactors:
    hkl: IntArray
    f_obs: ComplexArray
    sigma: FloatArray
    f2_calc: FloatArray
    f000: float
    f000_negative: float
    radiation: str


def total_scattering_f000(project: Project, phase: str, hist: int) -> tuple[float, float]:
    """F(000) の正側・負側の総量(X 線: 電子数、中性子: 散乱長 [fm])。"""
    ph = project.phases[phase]
    ph.sync()
    st = ph.structure
    ex = st.expand()
    h = project.histograms[hist]
    rad = h.instrument.radiation
    kind = "neutron" if rad.is_neutron else "xray"
    per_species = np.asarray(scattering_lengths(ex.species, kind), dtype=np.float64)
    overrides = h.scattering_overrides()
    if overrides and rad.is_neutron:
        # 同位体の選択(¹¹B など)と散乱長の上書きを F(000) にも効かせる。F_obs・F_calc は上書きした
        # 散乱長なのに F(000) だけ天然の値だと、強く拘束される F(000) と矛盾する(¹¹B の LaB6 で
        # 17% 過小、⁶²Ni では符号まで逆。Gemini のレビュー 2026-12-13)
        sf = species_scattering_factors(ex.species, np.zeros(1), rad, override=overrides)
        per_species = sf[0].real.astype(np.float64)
    b = per_species[ex.species_index] * ex.occupancy
    pos = float(np.sum(b[b > 0]))
    neg = float(-np.sum(b[b < 0]))
    return pos, neg


def _refuse_magnetic(project: Project, hist: int, phase: str) -> None:
    """磁気構造の相の中性子データを断る(観測強度から核の分 |F_N|² だけを取り出せない)。"""
    if project.phases[phase].structure.modulation is not None:
        raise ValueError(
            tr(
                "変調構造の相 {phase} では MEM を使えません(3 次元の周期の密度になりません)",
                phase=phase,
            )
        )
    if project.histograms[hist].is_neutron and project.phases[phase].structure.is_magnetic:
        raise ValueError(
            tr(
                "磁気構造の相 {phase} の中性子データでは MEM を使えません"
                "(観測強度に磁気散乱が入っていて、核の散乱長密度の構造因子に分けられません)",
                phase=phase,
            )
        )


def observed_structure_factors(
    project: Project,
    hist: int,
    phase: str,
    *,
    phases: Mapping[HklKey, complex] | None = None,
    min_rel_sigma: float = 0.01,
    min_abs_sigma: float | None = None,
) -> ObservedStructureFactors:
    """Rietveld 分配から MEM 用の観測構造因子を作る。

    Args:
        phases: 代表 hkl → 位相を取る複素数(None ならモデルの構造因子。X 線では異常分散を除いた
            f0 だけの構造因子)
        min_rel_sigma: σ(|F|) の下限(|F| に対する比)
        min_abs_sigma: σ(|F|) の絶対値の下限(None なら |F| の最大値の 1e-3)

    X 線では |F_obs|² と σ に |F_calc(f0)|² / |F_calc(f0 + f′ + if″)|² を掛けて異常分散を除く
    (モジュールの docstring)。MPF の 2 周目以降は tbl.f2 が |F_MEM|² になるが、観測強度には
    異常分散が残っているので同じ比を掛ける。比は構造モデルから計算し、MPF では構造を動かさない
    ので 1 周目と同じ値になる。
    """
    _refuse_magnetic(project, hist, phase)
    h = project.histograms[hist]
    res = project.calculate(hist)
    names = list(h.contributions)
    k = names.index(phase)
    tbl = res.peaks[k]
    # フィット範囲の点だけで分配し、中心が範囲外の反射は計算値 ± 100% にする
    mask = h.mask()
    inside = reflections_inside(h.data.x, tbl.two_theta, h.range_mask())
    i_obs = partition_intensities(
        h.data.y,
        res.y_calc,
        res.y_background,
        tbl.windows(),
        tbl.contributions,
        tbl.intensity_total,
        mask=mask,
        inside=inside,
    )
    sig_i = partition_uncertainties(
        h.data.sigma, res.y_calc, res.y_background, tbl.windows(), tbl.contributions,
        tbl.intensity_total, mask=mask, inside=inside,
    )  # fmt: skip
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(tbl.intensity_total > 0, i_obs / tbl.intensity_total, 0.0)
        ratio_s = np.where(tbl.intensity_total > 0, sig_i / tbl.intensity_total, 0.0)

    ph = project.phases[phase]
    ph.sync()
    rad = h.instrument.radiation
    fc0: ComplexArray | None = None
    corr = np.ones(len(tbl.hkl))
    if rad.is_xray:
        fc0, corr = anomalous_correction(
            ph.structure, tbl.hkl, rad, anomalous=h.anomalous, override=h.scattering_overrides()
        )
    f2_obs = np.maximum(tbl.f2 * ratio * corr, 0.0)
    f_abs = np.sqrt(f2_obs)
    sig_f2 = tbl.f2 * ratio_s * corr
    with np.errstate(divide="ignore", invalid="ignore"):
        sig_f = np.where(f_abs > 0, sig_f2 / (2.0 * f_abs), np.sqrt(np.maximum(sig_f2, 0.0)))
    fmax = float(f_abs.max()) if len(f_abs) else 1.0
    floor_abs = min_abs_sigma if min_abs_sigma is not None else 1e-3 * fmax
    sig_f = np.maximum(np.maximum(sig_f, min_rel_sigma * f_abs), floor_abs)
    # 中心が測定範囲外の反射は観測していないので σ = inf(MEM の拘束に入れず N_F にも数えない。
    # 値は計算値のまま残すので位相と振幅の参考にはなる)
    sig_f = np.where(inside, sig_f, np.inf)

    fc = (
        fc0
        if fc0 is not None
        else structure_factors(
            ph.structure, tbl.hkl, rad, anomalous=h.anomalous, override=h.scattering_overrides()
        )
    )
    unit = np.where(np.abs(fc) > 0, fc / np.maximum(np.abs(fc), 1e-300), 1.0 + 0j)
    if phases is not None:
        # MPF の 2 周目以降: F_MEM の表に無い反射(格子が動いて範囲の端から入った)はモデルの位相に。
        # 以前は 0° にして「位相が対称性と矛盾」で止まることがあった(レビュー 2026-12-12 PM-6)
        unit = np.array(
            [
                _unit(phases[(int(a), int(b), int(c))])
                if (int(a), int(b), int(c)) in phases
                else unit[i]
                for i, (a, b, c) in enumerate(tbl.hkl)
            ],
            dtype=np.complex128,
        )
    f_obs = f_abs * unit
    pos, neg = total_scattering_f000(project, phase, hist)
    return ObservedStructureFactors(
        hkl=tbl.hkl.copy(),
        f_obs=f_obs,
        sigma=sig_f,
        f2_calc=tbl.f2.copy(),
        f000=pos - neg,
        f000_negative=neg,
        radiation="neutron" if rad.is_neutron else "xray",
    )


def _unit(z: complex) -> complex:
    a = abs(z)
    return z / a if a > 0 else 1.0 + 0j


def anomalous_correction(
    structure: Structure,
    hkl: IntArray,
    radiation: Radiation,
    *,
    anomalous: Mapping[str, complex] | None = None,
    override: Mapping[str, npt.ArrayLike] | None = None,
) -> tuple[ComplexArray, FloatArray]:
    """X 線の構造因子から異常分散を除く比と、f0 だけの構造因子。

    Returns:
        fc0: f′ = f″ = 0 で計算した構造因子(位相用)
        corr: |F_calc(f0)|² / |F_calc(f0 + f′ + if″)|²(粉末の Friedel 平均)。|F_obs|² と σ(|F|²) に
            掛ける。分母がほぼ 0 の反射(観測できない)は 1

    MEM の密度は f0 だけの電子密度で F000 = Σ f0(0) = 電子数なので、|F_obs| もそれに合わせる
    (RIETAN-FP / Dysnomia の流儀)。Cu Kα で Pb、Fe、Co、Mn、ランタノイドなどを測ると
    f′ が −2〜−10 e になり、補正しないと重原子の電子数が数 % 少なく、密度が歪む。
    """
    no_anom = dict.fromkeys(structure.species_list(), 0j)
    fc0 = structure_factors(structure, hkl, radiation, anomalous=no_anom, override=override)
    f2_anom = powder_structure_factor_squared(
        structure, hkl, radiation, anomalous=anomalous, override=override
    )
    f2_f0 = np.abs(fc0) ** 2
    top = max(float(f2_anom.max()) if len(f2_anom) else 0.0, 1e-300)
    # どちらかがほぼ 0 の反射(観測できない、または比が不安定)は補正しない。逆数も使うので両方見る
    safe = (f2_anom > 1e-9 * top) & (f2_f0 > 1e-9 * top)
    corr = np.where(safe, f2_f0 / np.where(safe, f2_anom, 1.0), 1.0)
    return fc0, np.asarray(corr, dtype=np.float64)


def overlap_groups_from_project(
    project: Project, hist: int, phase: str, overlap_fwhm: float = 0.5
) -> list[tuple[IntArray, float, float, IntArray]]:
    """ピーク位置の差が FWHM × overlap_fwhm 以内で連なる反射を群にまとめる(G 拘束用)。

    群の観測値 G_obs = Σ_h m_h |F_obs,h|²(Rietveld 分配の値の和。分配の仮定によらず群の和は決まる)、
    σ_G は各反射の σ(|F|²) m_h を二乗和した値。
    """
    h = project.histograms[hist]
    res = project.calculate(hist)
    k = list(h.contributions).index(phase)
    tbl = res.peaks[k]
    obs = observed_structure_factors(project, hist, phase)
    return _overlap_groups(
        tbl.two_theta, tbl.fwhm, tbl.multiplicity, np.abs(obs.f_obs), obs.sigma, overlap_fwhm
    )


def _overlap_groups(
    pos: FloatArray,
    fwhm: FloatArray,
    multiplicity: npt.ArrayLike,
    f_abs: FloatArray,
    sigma: FloatArray,
    overlap_fwhm: float,
) -> list[tuple[IntArray, float, float, IntArray]]:
    """位置の差が FWHM × overlap_fwhm 以内で連なる反射の群(G_obs、σ_G、多重度)。"""
    mult_all = np.asarray(multiplicity)
    order = np.argsort(pos)
    groups: list[list[int]] = []
    current: list[int] = []
    for j in order:
        # 位置が無い反射と測定範囲外(σ = inf)の反射は群に入れない
        if not np.isfinite(pos[j]) or not np.isfinite(sigma[j]):
            continue
        if current:
            prev = current[-1]
            if abs(pos[j] - pos[prev]) <= overlap_fwhm * 0.5 * (fwhm[j] + fwhm[prev]):
                current.append(int(j))
                continue
            if len(current) > 1:
                groups.append(current)
        current = [int(j)]
    if len(current) > 1:
        groups.append(current)
    if not groups:
        return []
    sig_f2 = 2.0 * f_abs * sigma
    out: list[tuple[IntArray, float, float, IntArray]] = []
    for g in groups:
        idx = np.asarray(g, dtype=np.int64)
        mult = mult_all[idx].astype(np.int64)
        g_obs = float(np.sum(mult * f_abs[idx] ** 2))
        sig_g = float(np.sqrt(np.sum((mult * sig_f2[idx]) ** 2)))
        out.append((idx, g_obs, max(sig_g, 1e-3 * max(g_obs, 1.0)), mult))
    return out


def mem_from_project(
    project: Project,
    hist: int,
    phase: str,
    grid: tuple[int, int, int] = (64, 64, 64),
    *,
    two_channel: bool | None = None,
    phases: Mapping[HklKey, complex] | None = None,
    min_rel_sigma: float = 0.01,
    group_overlaps: bool = False,
    overlap_fwhm: float = 0.5,
    **mem_kwargs: Any,
) -> MEMResult:
    """Rietveld 結果(現在のモデルと観測)から MEM 密度を求める。

    two_channel を省略すると、負の散乱長があるとき(中性子)だけ 2 チャンネルにする。
    group_overlaps が真なら、重なった反射(位置の差が FWHM × overlap_fwhm 以内)を G 拘束にする。
    """
    obs = observed_structure_factors(
        project, hist, phase, phases=phases, min_rel_sigma=min_rel_sigma
    )
    ph = project.phases[phase]
    two = two_channel if two_channel is not None else obs.f000_negative > 0
    groups = (
        overlap_groups_from_project(project, hist, phase, overlap_fwhm) if group_overlaps else []
    )
    inp = MEMInput(
        lattice=ph.structure.lattice,
        spacegroup=ph.structure.spacegroup,
        hkl=obs.hkl,
        f_obs=obs.f_obs,
        sigma=obs.sigma,
        f000=obs.f000,
        grid=grid,
        two_channel=two,
        f000_negative=obs.f000_negative if two else 0.0,
        overlap_groups=groups,
    )
    return run_mem(inp, **mem_kwargs)


def mem_input_from_pawley(
    project: Project,
    hist: int,
    phase: str,
    grid: tuple[int, int, int] = (64, 64, 64),
    *,
    two_channel: bool | None = None,
    group_overlaps: bool = False,
    overlap_fwhm: float = 0.5,
    min_rel_sigma: float = 0.01,
) -> MEMInput:
    """Pawley 法の結果(|F|² と σ)から MEM の入力を作る。

    Rietveld の経路(`observed_structure_factors`)と同じ扱いにそろえる(レビュー 2026-12-12):

    - X 線では異常分散の比 |F(f0)|² / ⟨|F(f0 + f′ + if″)|²⟩ を |F|² と σ(|F|²) に掛ける(C-10。
      以前は Pawley の経路だけ補正が無く、Cu Kα の Pb で電子数が 73.6(正しくは 76.4)になった)
    - 強度 0 と解けた反射も σ_F = sqrt(σ(|F|²)) で拘束に入れる(PM-5。以前は σ = inf で落ちた)
    - 重なった反射(位置の差が FWHM × overlap_fwhm 以内)は G 拘束にできる(C-11。以前は
      「強度の和だけを拘束する」を選んでも Pawley の経路では無視された)
    位相は f0 だけのモデルの構造因子(X 線)か、モデルの構造因子(中性子)から取る。
    """
    _refuse_magnetic(project, hist, phase)
    tbl, _sol = project._pawley_raw(hist, phase)
    hkl, f2, sig2 = project.pawley_structure_factors(hist, phase)
    h = project.histograms[hist]
    ph = project.phases[phase]
    ph.sync()
    rad = h.instrument.radiation
    if rad.is_xray:
        model, corr = anomalous_correction(
            ph.structure, hkl, rad, anomalous=h.anomalous, override=h.scattering_overrides()
        )
        f2 = f2 * corr
        sig2 = sig2 * corr
    else:
        model = structure_factors(
            ph.structure, hkl, rad, anomalous=h.anomalous, override=h.scattering_overrides()
        )
    f_abs = np.sqrt(np.maximum(f2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        sig_f = np.where(f_abs > 0, sig2 / (2.0 * f_abs), np.sqrt(np.maximum(sig2, 0.0)))
    fmax = float(f_abs.max()) if len(f_abs) else 1.0
    sig_f = np.where(
        np.isfinite(sig_f),
        np.maximum(np.maximum(sig_f, min_rel_sigma * f_abs), 1e-3 * max(fmax, 1e-12)),
        np.inf,
    )
    unit = np.where(np.abs(model) > 0, model / np.maximum(np.abs(model), 1e-300), 1.0 + 0j)
    pos, neg = total_scattering_f000(project, phase, hist)
    two = two_channel if two_channel is not None else neg > 0
    groups = (
        _overlap_groups(tbl.two_theta, tbl.fwhm, tbl.multiplicity, f_abs, sig_f, overlap_fwhm)
        if group_overlaps
        else []
    )
    return MEMInput(
        lattice=ph.structure.lattice,
        spacegroup=ph.structure.spacegroup,
        hkl=hkl,
        f_obs=f_abs * unit,
        sigma=sig_f,
        f000=pos - neg,
        grid=grid,
        two_channel=two,
        f000_negative=neg if two else 0.0,
        overlap_groups=groups,
    )


@dataclass
class MPFResult:
    densities: list[MEMResult]
    rwp_history: list[float]
    chi2_history: list[float]
    f_mem: dict[HklKey, complex]
    log: list[str] = field(default_factory=list)

    @property
    def final(self) -> MEMResult:
        return self.densities[-1]


def run_mpf(
    project: Project,
    hist: int,
    phase: str,
    *,
    grid: tuple[int, int, int] = (64, 64, 64),
    n_cycles: int = 3,
    fit_patterns: Sequence[str] = ("h{i}:bkg:*", "h{i}:{p}:scale", "{p}:cell:*"),
    max_cycles_fit: int = 10,
    rwp_tol: float = 1e-4,
    progress: Callable[[str], None] | None = None,
    **mem_kwargs: Any,
) -> MPFResult:
    """MEM パターンフィッティングを行う。

    Args:
        grid: MEM の格子点数
        n_cycles: MEM ↔ パターンフィッティングの往復回数の上限
        fit_patterns: パターンフィッティングで動かすパラメータ(h{i}, {p} は置き換える)
        rwp_tol: Rwp の変化がこれ以下なら終了
        mem_kwargs: run_mem に渡す(method, max_outer, target_chi2 など)

    終了後、相は |F_MEM|² を固定した表(le_bail=True, f2_update=False)のままになる。
    モデルに戻すには ``project.phases[phase].le_bail = False``。
    """
    ph = project.phases[phase]
    h = project.histograms[hist]
    rad = h.instrument.radiation
    log: list[str] = []

    def say(msg: str) -> None:
        log.append(msg)
        if progress is not None:
            progress(msg)

    rwp0 = project.rfactors()[project.histograms[hist].name].rwp
    say(tr("MPF 開始: Rwp = {rwp:.3f}%(Rietveld)", rwp=100 * rwp0))
    densities: list[MEMResult] = []
    rwp_hist = [rwp0]
    chi2_hist: list[float] = []
    f_mem: dict[HklKey, complex] = {}
    phases: Mapping[HklKey, complex] | None = None
    saved_vary = {p.name: p.vary for p in project.params}
    for cycle in range(1, n_cycles + 1):
        mem = mem_from_project(project, hist, phase, grid, phases=phases, **mem_kwargs)
        densities.append(mem)
        chi2_hist.append(mem.chi2)
        say(
            tr(
                "サイクル {cycle}: MEM C = {chi2:.3f}, R_F(MEM) = {rf:.2f}%({message})",
                cycle=cycle,
                chi2=mem.chi2,
                rf=100 * mem.r_factor(),
                message=mem.message,
            )
        )
        f_mem = {
            (int(a), int(b), int(c)): complex(f)
            for (a, b, c), f in zip(mem.hkl, mem.f_calc, strict=True)
        }
        # |F_MEM|² を固定した構造因子表でパターンフィッティング。X 線では F_MEM が f0 だけの
        # 電子密度の構造因子なので、観測強度に合わせて異常分散の比を戻す(|F_MEM|² / corr)。
        # 次の周の observed_structure_factors が同じ比を掛けるので
        # |F_obs|² = |F_MEM|² I_obs / I_calc になる
        table = {k: abs(v) ** 2 for k, v in f_mem.items()}
        if rad.is_xray:
            _fc0, corr = anomalous_correction(
                ph.structure, mem.hkl, rad, anomalous=h.anomalous, override=h.scattering_overrides()
            )
            table = {k: f2 / c for (k, f2), c in zip(table.items(), corr, strict=True)}
        ph.le_bail = True
        ph.f2_update = False
        # Pawley 相のままだと次の計算で Pawley が解き直して固定した表を上書きする(レビュー
        # 2026-12-12 C-13)
        ph.pawley = False
        ph.f2_tables[hist] = table
        # 表に無い反射(格子が動いて新しく現れた)には既定の 1.0 ではなく表の平均を使う
        # (レビュー 2026-10-18 その他)
        project.histograms[hist].contributions[phase].f2_default = (
            float(np.mean(list(table.values()))) if table else 1.0
        )
        project.fix_all()
        pats = [s.format(i=hist, p=phase) for s in fit_patterns]
        for pat in pats:
            if project.params.select(pat):
                project.vary(pat)
        if project.params.free():
            project.refine(max_cycles=max_cycles_fit)
        rwp = project.rfactors()[project.histograms[hist].name].rwp
        rwp_hist.append(rwp)
        say(
            tr(
                "サイクル {cycle}: パターンフィッティング Rwp = {rwp:.3f}%",
                cycle=cycle,
                rwp=100 * rwp,
            )
        )
        phases = f_mem
        if abs(rwp_hist[-2] - rwp) < rwp_tol and cycle > 1:
            say(tr("Rwp の変化が小さいので終了"))
            break
    for p in project.params:
        if p.name in saved_vary and p.tie is None and not p.locked:
            p.vary = saved_vary[p.name]
    return MPFResult(densities, rwp_hist, chi2_hist, f_mem, log)


def phase_angle_deg(z: complex) -> float:
    return math.degrees(math.atan2(z.imag, z.real))
