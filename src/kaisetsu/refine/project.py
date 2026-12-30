"""精密化プロジェクト: 相・ヒストグラム・パラメータをまとめ、計算と精密化を行う。

使い方(スクリプト):

    proj = Project("PbSO4")
    proj.add_phase(Structure.from_cif("PbSO4.cif"), name="PbSO4")
    proj.add_histogram(read_powder_data("PBSO4.XRA"), CWInstrument(...), SampleGeometry(),
                       n_background=6)
    proj.vary("h0:bkg:*", "h0:PbSO4:scale")
    proj.refine()
    proj.vary("PbSO4:cell:*", "h0:inst:zero")
    proj.refine()
    print(proj.summary())

パラメータ名の規則:
    {相}:cell:{a|b|c|alpha|beta|gamma}      格子定数
    {相}:{サイト}:{x|y|z|occ|uiso|u11..u23}  原子
    {相}:{サイト}:{mx|my|mz}                 磁気モーメント(格子ベクトルの向きの成分 [μB])
    {相}:mod:{qx|qy|qz}                      変調ベクトル(変調構造)
    {相}:{サイト}:{x|y|z}{c|s}{n}            位置の変調の第 n 高調波(c = cos、s = sin。xc1 など)
    {相}:{サイト}:{mx|my|mz}{c|s}{n}         モーメントの変調の第 n 高調波(mxc1 など)
    h{i}:inst:{zero|u|v|w|x|y|sh_l|pol|kb_ratio}  装置(詳細: p, z。kb_ratio は Kβ の強度比)
    h{i}:inst:{difc|difa|difb|zero|alpha|beta0|beta1|betaq|sig0|sig1|sig2|sigq|x|y|z}  TOF 装置
    h{i}:inst:zr_{alpha1|alpha2|beta1|beta0_0|beta0_1|r01|r02|r03}  TOF 装置(Z-Rietveld の Type0m)
    h{i}:sample:{displacement|transparency|rough_a|rough_b|disp_x|disp_y|mu_r}  試料
    h{i}:bkg:{k}                           バックグラウンド係数(Chebyshev または固定点の高さ)
    h{i}:hump{k}:{center|fwhm|height}      非晶質ハンプ(ガウス関数)
    h{i}:{相}:{scale|md_r|size|strain|ext} 相-ヒストグラム(ext は Sabine 消衰係数)
    h{i}:{相}:size_ax                      一軸異方的サイズの軸方向成分(有効にしたとき)
    h{i}:{相}:S_{HKL}                      Stephens 異方的歪み(有効にしたとき。ラウエ群で拘束)
    h{i}:{相}:sh{l}_{j}                    球面調和関数の集合組織の係数(有効にしたとき)
    g{i}:pdf:{scale|qdamp|qbroad}          PDF データセット(G(r))
    g{i}:{相}:{scale|delta1|delta2|sratio|spdiameter}  相-PDF
"""

from __future__ import annotations

import copy
import logging
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.lattice import CrystalSystem, Lattice
from kaisetsu.crystal.modulation import wave_constraint_projector
from kaisetsu.crystal.structure import Structure
from kaisetsu.i18n import tr
from kaisetsu.pattern.calculator import PatternResult, PhaseContribution, calculate_pattern
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.pattern.instrument import CWInstrument, SampleGeometry
from kaisetsu.pattern.tof import TOFInstrument, calculate_pattern_tof
from kaisetsu.pdf.calculator import PairList, PDFPhase, PDFResult, calculate_pdf, pair_distribution
from kaisetsu.pdf.data import PDFData
from kaisetsu.profile.background import (
    BackgroundModel,
    ChebyshevBackground,
    GaussianHump,
    InterpolatedBackground,
    estimate_chebyshev_background,
)
from kaisetsu.profile.stephens import MONOMIALS, monomial_name, stephens_constraint
from kaisetsu.profile.texture import basis_size, coefficient_names, texture_index
from kaisetsu.refine.constraints import (
    SymmetryConstraint,
    adp_constraint,
    constraint_from_projector,
    lattice_constraint,
    lattice_parameter_names,
    moment_constraint,
    position_constraint,
)
from kaisetsu.refine.fractions import Microabsorption, fraction_jacobians, weight_fractions
from kaisetsu.refine.lsq import FitResult, refine_least_squares
from kaisetsu.refine.parameters import Parameter, ParameterSet
from kaisetsu.refine.pawley import PawleySolution, solve_pawley
from kaisetsu.refine.restraints import Restraint, RestraintReport, find_distances
from kaisetsu.refine.rfactors import (
    RFactors,
    bragg_rfactor,
    partition_intensities,
    powder_rfactors,
    reflections_inside,
    reflections_with_points,
    structure_rfactor,
)
from kaisetsu.reflections.hkl import canonical_hkl
from kaisetsu.reflections.structure_factor import powder_structure_factor_squared
from kaisetsu.scattering.magnetic import resolve_magnetic_ion
from kaisetsu.scattering.neutron import NeutronScatteringLengths

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

log = logging.getLogger(__name__)

#: 対称性で決まる格子の角度(90°、120°)からこの幅 [°] の中のずれは、丸めとみなしてその角度に直す
FIXED_ANGLE_TOL = 0.2

_ADP_NAMES = ("u11", "u22", "u33", "u12", "u13", "u23")
_MOMENT_NAMES = ("mx", "my", "mz")

#: Le Bail の分配更新を最小二乗の前後に回す回数の上限と、止める条件(Σ|ΔF²| / ΣF²)
LE_BAIL_UPDATE_MAX = 10
LE_BAIL_UPDATE_TOL = 1e-3
#: `Project.refine(le_bail_cycles=0)` で Le Bail 相があるときの外側反復の上限と、
#: 止める条件(Rwp の改善がこれ未満)
LE_BAIL_AUTO_CYCLES = 5
LE_BAIL_AUTO_TOL = 1e-4
#: 結晶子サイズ h{i}:相:size を 0(= 広がりなし)から動かすときの初期値 [μm]。0 のまま前進差分を
#: 取ると 1 歩目が「1 nm の結晶子」になって微分が意味を失い、0.0001 μm に潰れたまま
#: success=True で終わる(レビュー 2026-10-17 #5)。`enable_uniaxial_size` と同じ 1 μm から始める
SIZE_START_UM = 1.0
#: 結晶子サイズがこれ未満 [μm] まで小さくなったら診断で知らせる(2 nm。幅のモデルが疑わしい)
SIZE_COLLAPSE_UM = 2e-3
#: Pawley で強度 0 と解けた反射を表に残すときの下限(|F|² の最大値に対する比)。0 のままだと
#: 次の計算でプロファイルが作られず、二度と強度をもらえない。パターンへの寄与は無視できる大きさ
PAWLEY_F2_FLOOR = 1e-10
#: PDF の粒子直径 g{i}:相:spdiameter を 0(= バルク)から動かすときの初期値(フィット範囲の
#: 上限 r_max の何倍か)。0 のすぐ隣(1e-10 Å など)では全範囲で形状関数が 0 になり、微分も 0 で
#: Rw = 100% のまま「成功」する(レビュー 2026-12-12 C-05)
SPDIAMETER_START_FACTOR = 2.0
#: これより Q_max が低い PDF は終端効果で偏るので注意を出す [Å^-1](PM-4)
PDF_LOW_QMAX = 10.0
#: PDF のフィット範囲の上限の既定 [Å]。原子対の数は r の 3 乗で増えるので、60 Å まであるデータを
#: 全部使うと、標準の手順に 4〜12 分かかった。局所構造を見るには 30 Å で足りる
PDF_DEFAULT_R_MAX = 30.0
#: PDF の計算をフィット範囲の上限からどこまで先に延ばすか [Å](図で少し先まで見えるように)
PDF_CALC_MARGIN = 5.0
#: PDF の Rw がこれを超えたら、合っていないと注意する
PDF_RW_POOR = 0.30
#: 格子定数の長さが読み込み時の値からこれだけ(5%)動いたら注意する(実データでの確認 2026-12-12)
CELL_DRIFT_WARN = 0.05
#: 結合の長さの点検で見る結合の長さの上限 [Å]。PO4・SO4・SiO4・CO3 のような強い結合(1.2〜1.8 Å)は
#: 化合物が変わっても長さがほとんど変わらない(±0.03 Å)。金属–酸素(2 Å 以上)は元素を置き換えれば
#: 本当に変わるので見ない
BOND_CHECK_MAX = 1.9
#: 短い結合の長さが読み込み時からこれ [Å] 以上変わったら注意する。モナズ石型の固溶体の実験室
#: X 線(P–O の距離を拘束した人の解析は 1.51〜1.53 Å)で、拘束なしの標準手順は 9 試料のうち
#: 5 試料で 1.38〜1.46 Å まで縮んだ。合っている試料の変化は 0.03 Å 以内
#: (docs/validation/analogue_start.md 7 節)
BOND_DRIFT_WARN = 0.08
#: 結合の長さの点検をする相のサイト数の上限(結果の要約のたびに数えるので、大きな構造では省く)
BOND_CHECK_MAX_SITES = 60
#: 「どこまで決まったか」の報告に但し書きを付ける χ²(残差が標準不確かさの 3 倍)。これより
#: 合っていないフィットでは、標準不確かさが小さく出ていて「決まりました」が当てにならない
REACH_CHI2_CAUTION = 9.0
#: 同じ但し書きを付ける Rwp の下限。χ² だけで見ると、計数の多いデータや、ファイルに書かれた重みが
#: 計数の統計と合わないデータ(COD の粉末データ入り CIF に多い)で、Rwp 2.6% のよく合った
#: フィットにも「合っていません」と出る。両方を超えたときだけ言う
REACH_RWP_CAUTION = 0.15
#: 「どこまで決まったか」の報告に、強度の合わない反射の但し書きを付ける残差の高さ(正味の最大強度に
#: 対する割合)。選択配向のある方解石・石膏の混合物では、主な相の割合が量った値から最大 10 wt%
#: ずれた(付属のフッ素アパタイトで残る 6% の残差では出さない)
REACH_MISFIT_FRACTION = 0.10
#: 「どこまで決まったか」の報告で、格子定数を「粗くしか決まっていない」と言う標準不確かさ
#: (長さに対する割合)。普通の実験室データの主な相は 0.001〜0.03%。試料変位と区別できて
#: いないキャピラリのデータで 0.16〜0.18%、反射が 2 本しか無いデータで 0.24〜1%
REACH_CELL_COARSE = 1.0e-3
#: 「どこまで決まったか」の報告で、相の割合を「おおよその値」と言う標準不確かさ [wt% の差]。
#: Rowles の定量データ(docs/validation/rowles_qpa.md 8 節)で、秤量値から 5 wt% より外れた割合は
#: ほとんどがこれを超え、1 wt% 以内に合っていた割合で超えるものは少ない
REACH_FRACTION_COARSE = 0.02
#: 強い反射の半値幅のあいだの点がこれより少ないと、刻みが粗いと注意する(`_sampling_notes`)
SAMPLING_POINTS_COARSE = 2.0
#: これより少ないと、ピークに点が乗るかどうかなので、相の割合を「おおよその値」と言う
SAMPLING_POINTS_SPARSE = 1.0
#: 計算値から重みを作るときの、計算値の下限 [カウント](`HistogramEntry.weights_from_model`)
MODEL_WEIGHT_FLOOR = 0.05
#: 計算値から重みを作るときに、観測が計算値よりこれだけ高い点は観測からの重みのままにする
#: [計算値の標準偏差 √max(y_calc, 1) の何倍か]。モデルが合っていれば、計数の揺らぎでここまで
#: 高くなる点は 1 万点に 1 点もない(平均 1 カウントの点が 8 カウント以上になる確率は 1×10⁻⁵)
MODEL_WEIGHT_OUTLIER = 6.0
#: カウントが少ないデータとみなす条件(`is_low_count_data`): フィットに使う点のうち、
#: `LOW_COUNT_LEVEL` カウントより少ない点の割合がこれ以上。観測のカウントから作った重みは、
#: 平均 μ カウントの点を約 1 カウント低く合わせる(μ = 10 で 1 割)
LOW_COUNT_SHARE = 0.10
LOW_COUNT_LEVEL = 10.0
_XYZ = ("x", "y", "z")
#: 相の名前に使えない予約語(ヒストグラム側のパラメータ名の接頭辞・R 因子の辞書のキーと重なる)
_RESERVED_PHASE_NAME = re.compile(r"^(bkg|inst|sample|total|hump\d*|h\d+|g\d+)$")


def safe_phase_name(name: str) -> str:
    """相の名前に使える形に直す(CIF の名前やファイル名から既定の名前を作るとき用)。

    パラメータ名の区切りとパターン文字(: * ? [ ])は _ に置き換え、空なら "phase"、予約語
    (bkg、inst、sample、total、hump0…、h0…、g0…)と重なれば前に "phase_" を付ける。
    `Project.add_phase` が受け付ける名前になる。
    """
    out = "".join("_" if ch in ":*?[]" else ch for ch in name).strip()
    if not out:
        return "phase"
    if _RESERVED_PHASE_NAME.match(out):
        return f"phase_{out}"
    return out


def check_data_matches_instrument(
    data: PowderData, instrument: CWInstrument | TOFInstrument
) -> None:
    """データの横軸の単位(metadata["xunit"])と装置の種類が合わなければ ValueError。

    単位が記録されていないデータ(xy など)は確かめない。
    """
    xunit = data.metadata.get("xunit")
    tof_inst = isinstance(instrument, TOFInstrument)
    if xunit == "tof_us" and not tof_inst:
        raise ValueError(
            tr(
                "このデータは TOF(飛行時間、μs)です。定波長(2θ)の装置では扱えません。"
                "TOF の装置パラメータ(GSAS-II の .instprm や Z-Rietveld の .zDiffractometer)を"
                "指定してください"
            )
        )
    if xunit == "two_theta_deg" and tof_inst:
        raise ValueError(
            tr(
                "このデータは 2θ(定波長)です。TOF の装置パラメータでは扱えません。"
                "定波長の装置(波長、ピーク幅)を指定してください"
            )
        )


def lower_bound_note(name: str, lower: float) -> str:
    """「下限に張り付いた」の注意文。

    `Project.diagnostics` と Le Bail の格子定数(`kaisetsu.refine.lattice`、試料の広がりが
    下限のままなのは正常なので言い換える)で同じ文を作り、文の一致で見分けるために共通にする。
    """
    return tr(
        "{name} が下限 {lower:g} に張り付いています。初期値を見直してください",
        name=name,
        lower=lower,
    )


def _scale_description(phase: str, extracted: bool) -> str:
    """相-ヒストグラムのスケール因子の説明(Le Bail / Pawley では固定の理由を添える)。"""
    text = tr("{phase} のスケール因子", phase=phase)
    if extracted:
        text += tr("(Le Bail / Pawley では抽出強度に含まれるので固定)")
    return text


def _attr_setter(obj: object, attr: str) -> Callable[[float], None]:
    def _set(v: float) -> None:
        setattr(obj, attr, v)

    return _set


def _shared_position_groups(sites: Sequence[Any], tol: float = 1e-4) -> list[list[Any]]:
    """同じ分率座標(格子並進を除く)にあるサイトをまとめる。2 個以上の組だけ返す。"""
    groups: list[list[Any]] = []
    used: set[int] = set()
    for i, a in enumerate(sites):
        if i in used:
            continue
        group = [a]
        for j in range(i + 1, len(sites)):
            if j in used:
                continue
            d = np.asarray(sites[j].position, dtype=float) - np.asarray(a.position, dtype=float)
            d -= np.round(d)
            if np.all(np.abs(d) < tol):
                group.append(sites[j])
                used.add(j)
        if len(group) > 1:
            used.add(i)
            groups.append(group)
    return groups


def _mirror_parameter(ps: ParameterSet, master: str, dependent: str) -> None:
    """dependent を master と常に同じ値に保つ。master が拘束・固定されていればそれを写す。"""
    m = ps[master]
    d = ps[dependent]
    if m.locked:
        d.locked = True
        d.value = m.value
        d.apply()
        return
    if m.tie is not None:
        ps.tie(dependent, m.tie.masters, m.tie.coeffs, m.tie.offset)
    else:
        ps.tie(dependent, [master], [1.0], 0.0)
    d.apply()


def _pdf_refuses_modulation(phase: str) -> str:
    return tr(
        "変調構造の相 {phase} は PDF のデータと一緒には使えません"
        "(PDF の計算は基本構造だけを見るので、変調が入りません)",
        phase=phase,
    )


def _item_setter(arr: Any, k: int) -> Callable[[float], None]:
    def _set(v: float) -> None:
        arr[k] = v

    return _set


def _cell_setter(ph: PhaseEntry, k: int) -> Callable[[float], None]:
    def _set(v: float) -> None:
        ph.set_cell(k, v)

    return _set


def _kbeta_setter(inst: CWInstrument) -> Callable[[float], None]:
    """Kβ の強度比を書き込む(Radiation は不変なので差し替える)。"""

    def _set(v: float) -> None:
        from dataclasses import replace

        rad = inst.radiation
        if rad.wavelength3 is not None:
            inst.radiation = replace(rad, ratio3=max(v, 0.0))

    return _set


def _size_setter(pc: PhaseContribution) -> Callable[[float], None]:
    def _set(v: float) -> None:
        pc.size_um = v if v > 0 else None

    return _set


def _size_axial_setter(pc: PhaseContribution) -> Callable[[float], None]:
    def _set(v: float) -> None:
        pc.size_axial_um = max(v, 1e-6)

    return _set


@dataclass
class PhaseEntry:
    """プロジェクト内の 1 相。"""

    name: str
    structure: Structure
    le_bail: bool = False
    #: Le Bail 用の抽出強度(ヒストグラム添字 → 代表 hkl → |F|^2)
    f2_tables: dict[int, dict[tuple[int, int, int], float]] = field(default_factory=dict)
    #: 偽なら f2_tables を Le Bail で更新せず固定の |F|² 表として使う(MPF 用)
    f2_update: bool = True
    #: Pawley 法(残差評価のたびに反射強度を線形最小二乗で解く)。le_bail と排他
    pawley: bool = False
    #: Pawley 法の直近の解(ヒストグラム添字 → 解)
    pawley_solutions: dict[int, PawleySolution] = field(default_factory=dict)
    #: Brindley 微小吸収補正の粒子半径 [μm](0 で補正なし)
    brindley_radius_um: float = 0.0

    @property
    def uses_f2_table(self) -> bool:
        return self.le_bail or self.pawley

    position_constraints: dict[str, SymmetryConstraint] = field(default_factory=dict)
    adp_constraints: dict[str, SymmetryConstraint] = field(default_factory=dict)
    moment_constraints: dict[str, SymmetryConstraint] = field(default_factory=dict)
    _cell: FloatArray = field(default_factory=lambda: np.zeros(6), repr=False)
    _cell_dirty: bool = field(default=False, repr=False)

    def set_cell(self, k: int, value: float) -> None:
        self._cell[k] = value
        self._cell_dirty = True

    def sync(self) -> None:
        if self._cell_dirty:
            self.structure.lattice = Lattice.from_parameters(self._cell)
            self._cell_dirty = False


class _ResultKeeper:
    """最小二乗が同じ点の残差を計算し直さないための窓口(`kaisetsu.refine.lsq.ResidualReuse`)。"""

    def __init__(self, project: Project) -> None:
        self._project = project

    def state(self) -> object:
        """パラメータの値だけでは決まらないモデルの状態。

        値をモデルに書き込む関数は、FCJ 非対称の SH/L を除いて値をそのまま代入する。SH/L は
        書き込むたびに今の S/L と H/L の比から分け直す(`CWInstrument.sh_l`)ので、比が 1 : 1 で
        ない装置では、同じ値を書いても内訳が丸めの分だけ動くことがある。その内訳を返す。
        """
        out: list[float] = []
        for h in self._project.histograms:
            inst = h.instrument
            if isinstance(inst, CWInstrument):
                out += [inst.s_l, inst.h_l]
        return tuple(out)

    def save(self) -> object:
        p = self._project
        return [h.result for h in p.histograms], [g.result for g in p.pdf_datasets]

    def restore(self, saved: object) -> None:
        p = self._project
        hist_results, pdf_results = cast(tuple[list[Any], list[Any]], saved)
        for h, r in zip(p.histograms, hist_results, strict=True):
            h.result = r
        for g, gr in zip(p.pdf_datasets, pdf_results, strict=True):
            g.result = gr


def merge_ranges(ranges: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """区間の一覧を正規化する: 逆順は直し、幅 0 は捨て、重なる・接する区間はまとめて昇順に。"""
    items: list[tuple[float, float]] = []
    for a, b in ranges:
        lo, hi = (float(a), float(b)) if a <= b else (float(b), float(a))
        if hi > lo:
            items.append((lo, hi))
    items.sort()
    out: list[tuple[float, float]] = []
    for lo, hi in items:
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


@dataclass
class HistogramEntry:
    """プロジェクト内の 1 ヒストグラム(観測データ + 装置 + 試料 + 背景 + 相の寄与)。"""

    name: str
    data: PowderData
    instrument: CWInstrument | TOFInstrument
    sample: SampleGeometry
    background: BackgroundModel
    contributions: dict[str, PhaseContribution]
    x_min: float
    x_max: float
    excluded: list[tuple[float, float]] = field(default_factory=list)
    weight_factor: float = 1.0
    kalpha2_mode: str = "exact"
    fcj_method: str = "accurate"
    d_min: float | None = None
    d_min_margin_deg: float = 2.0
    anomalous: dict[str, complex] | None = None
    scattering_override: dict[str, complex] | None = None
    result: PatternResult | None = None
    #: 非晶質ハンプ(背景に加える)
    humps: list[GaussianHump] = field(default_factory=list)
    #: 中性子の同位体の選択(元素記号 → 同位体のラベル、例 {"B": "11B"})。X 線では使わない
    isotopes: dict[str, str] = field(default_factory=dict)
    #: 真なら、最小二乗と R 因子の重みを、観測のカウントでなく計算値から作る
    #: (`weights_from_model`)。カウントの少ない計数データで、標準の手順が入れる
    model_weights: bool = False
    #: `model_weights` のときに最小二乗が使う重み。1 回の精密化の間は変えない(`Project.refine` が
    #: 始めに、そのときの計算値から作る)
    frozen_weight: FloatArray | None = field(default=None, repr=False, compare=False)

    @property
    def is_neutron(self) -> bool:
        return isinstance(self.instrument, TOFInstrument) or self.instrument.radiation.is_neutron

    def weights_from_model(self, y_calc: npt.ArrayLike) -> FloatArray:
        """計算値から作った重み 1 / max(y_calc, `MODEL_WEIGHT_FLOOR`)。観測の重みが 0 の点は 0。

        計数の分散は期待値に等しい。期待値の代わりに観測のカウントを使うと(重み 1/y_obs)、
        たまたま少なく数えた点ほど重くなり、合わせた曲線は平均より約 1 カウント低くなる。
        十分なカウントがあれば無視できるが、数カウントの背景の上の弱い反射では強度が大きく
        減り、変位パラメータが大きい側に偏る。重みを計算値から作って精密化のたびに作り直すと、
        収束した解は Poisson 分布の最尤推定と同じ式を満たす(Antoniadis, Berruyer & Filhol
        (1990), Acta Cryst. A46, 692–711)。重みは精密化の間は固定する。計算値を分母に入れたまま
        微分すると、逆に高い側に偏る。

        ただし、観測が計算値より `MODEL_WEIGHT_OUTLIER` σ(σ = √max(y_calc, 1))を超えて高い点は、
        観測からの重み(1/y_obs)のままにする。モデルに無い相のピークや飛び値の所では、計算値が
        背景だけなので 1/y_calc は 1/y_obs の何十倍にもなり、そこに合わせようとしてスケール・
        格子定数・原子座標が引きずられる(入れていない相が 2 割ある最大 3000 カウント・背景
        3 カウントの合成データで、座標のずれが 0.009 → 0.032 Å)。モデルが合っているデータでは、
        計数の揺らぎでこの条件に入る点はほとんど無いので、上の性質は変わらない。
        """
        assert self.data.weight is not None
        yc = np.asarray(y_calc, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            yc = np.maximum(np.where(np.isfinite(yc), yc, 0.0), MODEL_WEIGHT_FLOOR)
            w = 1.0 / yc
            far = self.data.y > yc + MODEL_WEIGHT_OUTLIER * np.sqrt(np.maximum(yc, 1.0))
        w = np.where(far, np.minimum(w, self.data.weight), w)
        return np.asarray(np.where(self.data.weight > 0, w, 0.0), dtype=np.float64)

    def low_count_share(self) -> float | None:
        """フィットに使う点のうち、`LOW_COUNT_LEVEL` カウントより少ない点の割合。

        数えたままの計数(0 以上の整数)で、重みが計数統計のデータでだけ値を返す。規格化した強度、
        σ の列のあるデータ、TOF のデータは None(カウントの大きさがわからない)。

        0 カウントの点の扱いが今の規則(`poisson_weights`)と違うデータも None。0.1.27 までに
        保存したプロジェクトでは、0 カウントの点が全部外れている(重み 0 のまま保存されている)。
        その点を外したまま重みだけ計算値から作ると、背景を高く見積もったまま弱い反射が重くなり、
        どちらの版の結果よりも悪くなる(平均 0.4 カウントの背景が 1.16 と出た)。
        """
        from kaisetsu.pattern.histogram import ZERO_COUNT_VARIANCE, is_count_data, poisson_weights

        assert self.data.weight is not None
        m = self.mask()
        if self.is_tof or not np.any(m):
            return None
        y = self.data.y[m]
        if not is_count_data(y):
            return None
        poisson = 1.0 / np.where(y > 0, y, ZERO_COUNT_VARIANCE)
        if not np.allclose(self.data.weight[m], poisson, rtol=1e-9, atol=0.0):
            return None
        counted = self.range_mask() & (poisson_weights(self.data.y) > 0)
        if np.any(counted & ~m):
            return None
        return float(np.mean(y < LOW_COUNT_LEVEL))

    def has_frozen_weight(self) -> bool:
        """計算値から作った重みが固定してあるか(点の数がデータと合うもの)。"""
        assert self.data.weight is not None
        frozen = self.frozen_weight
        return frozen is not None and frozen.shape == self.data.weight.shape

    def ensure_model_weights(self, y_calc: npt.ArrayLike) -> None:
        """計算値からの重みを使うのに、まだ固定していなければ、y_calc から作って固定する。

        固定した重みはファイルに保存しないので、開いた直後・複製・元に戻したあとには無い。精密化の
        外で重みを使う所(残差、Pawley 法の強度)は、先にこれを呼ぶ。呼ばないと観測の重みで解いて、
        Pawley 法の強度が開き直すたびに小さい側に変わる。
        """
        if self.model_weights and not self.has_frozen_weight():
            self.frozen_weight = self.weights_from_model(y_calc)

    def fit_weights(self) -> FloatArray:
        """最小二乗に使う重み(全点の長さ)。`model_weights` なら固定してある計算値からの重み。"""
        assert self.data.weight is not None
        frozen = self.frozen_weight
        if self.model_weights and frozen is not None and frozen.shape == self.data.weight.shape:
            return frozen
        return self.data.weight

    def report_weights(self, result: PatternResult) -> FloatArray:
        """R 因子に使う重み。`model_weights` なら、その計算パターンから作った重み。"""
        assert self.data.weight is not None
        if self.model_weights and len(result.y_calc) == len(self.data.weight):
            return self.weights_from_model(result.y_calc)
        return self.data.weight

    def scattering_overrides(self) -> dict[str, complex] | None:
        """計算に渡す散乱因子の上書き。中性子なら同位体の選択を元素ごとの散乱長として加える。

        scattering_override に同じキーがあればそちらを優先する。中性子用の LaB6 標準は ¹¹B で
        作ってあり、天然の B の散乱長(5.30 − 0.21i fm)のままだと強度が合わない(Echidna の
        実データで R_Bragg 5.1% → ¹¹B で 1.2%。実データでの確認 2026-12-12)。
        """
        if not self.isotopes or not self.is_neutron:
            return self.scattering_override
        table = NeutronScatteringLengths()
        out = {el: table.scattering_length(iso) for el, iso in self.isotopes.items()}
        out.update(self.scattering_override or {})
        return out

    def background_total(self, x: npt.ArrayLike) -> FloatArray:
        """背景関数 + ハンプ。"""
        y = np.asarray(self.background(x), dtype=np.float64)
        for hmp in self.humps:
            y = y + hmp(x)
        return y

    def set_excluded(self, ranges: Iterable[tuple[float, float]]) -> None:
        """除外領域を設定する(逆順は直し、空・重なり・隣接は 1 つにまとめる)。"""
        self.excluded = merge_ranges(ranges)

    def range_mask(self) -> BoolArray:
        """フィット範囲(x_min〜x_max、除外領域の外)の点。重みは見ない。

        反射の中心が範囲の中かどうかはこれで決める。`mask` を使うと、中心に最も近い点がたまたま
        計数 0(Poisson の重み 0)だった弱い反射が「範囲外」になり、Pawley で解かれず、
        R_Bragg からも外れた。
        """
        x = self.data.x
        m = (x >= self.x_min) & (x <= self.x_max)
        for lo, hi in self.excluded:
            m &= ~((x >= lo) & (x <= hi))
        return np.asarray(m)

    def mask(self) -> BoolArray:
        """フィットに使う点(フィット範囲の中で、重みが正)。"""
        assert self.data.weight is not None
        return np.asarray(self.range_mask() & (self.data.weight > 0))

    @property
    def is_tof(self) -> bool:
        return isinstance(self.instrument, TOFInstrument)

    def effective_d_min(self) -> float:
        if self.d_min is not None:
            return self.d_min
        if isinstance(self.instrument, TOFInstrument):
            return float(self.instrument.d_from_tof(np.array([self.x_min]))[0]) * 0.98
        # いちばん短い波長で決める。Kβ(λ3 < λ1)を入れているとき λ1 で切ると、Kα1 の位置は
        # 範囲外でも Kβ のピークが範囲内に来る反射が落ちる(Ni 220: Kα1 76.4°、Kβ 67.9°、
        # 範囲 20〜70°。レビュー 2026-12-12 C-06)
        lam = min(wl for wl, _ratio in self.instrument.radiation.wavelengths)
        tt = min(self.x_max + self.d_min_margin_deg, 179.0)
        return lam / (2.0 * math.sin(math.radians(tt / 2.0)))

    def effective_d_max(self) -> float | None:
        if isinstance(self.instrument, TOFInstrument):
            return float(self.instrument.d_from_tof(np.array([self.x_max]))[0]) * 1.02
        # 低角側も高角側と同じ余白を取り、いちばん長い波長で決める。データの始まりのすぐ外に
        # 中心がある反射の裾と、その Kα2(λ2 > λ1 なので高角側 = データの中に来る)を計算に入れる
        lam = max(wl for wl, _ratio in self.instrument.radiation.wavelengths)
        x0 = float(self.data.x[0]) if len(self.data.x) else self.x_min
        tt = x0 - self.d_min_margin_deg
        if tt <= 0.01:
            return None
        return lam / (2.0 * math.sin(math.radians(tt / 2.0)))


def _structure_key(st: Structure) -> bytes:
    """原子対リストの再利用判定用: 空間群・格子・散乱種・座標・占有率・変位パラメータのバイト列。"""
    parts = [
        st.spacegroup.hm.encode("utf-8"),
        np.ascontiguousarray(st.lattice.parameters, dtype=np.float64).tobytes(),
    ]
    for site in st.sites:
        parts.append(site.species.encode("utf-8") + b"\0")
        parts.append(np.ascontiguousarray(site.position, dtype=np.float64).tobytes())
        parts.append(np.array([site.occupancy, site.u_iso], dtype=np.float64).tobytes())
        if site.u_aniso is not None:
            parts.append(np.ascontiguousarray(site.u_aniso, dtype=np.float64).tobytes())
    return b"".join(parts)


@dataclass
class PDFEntry:
    """プロジェクト内の 1 つの PDF データセット(観測 G(r) + 変換条件 + 相の寄与)。

    Attributes:
        radiation: 'xray' または 'neutron'
        qmax, qmin: 変換に使った Q の範囲 [Å^-1](終端効果の計算に使う)
        qdamp, qbroad: 装置分解能のパラメータ
        lorch: 変換で Lorch 窓を掛けたなら真(モデルにも同じ窓を掛ける)
        scale: データセットのスケール因子(PDFfit2 の dscale)
        phases: 相の名前 → PDF 用パラメータ
        r_min, r_max: フィットに使う r の範囲 [Å]
    """

    name: str
    data: PDFData
    radiation: str
    qmax: float
    phases: dict[str, PDFPhase]
    r_min: float
    r_max: float
    qmin: float = 0.0
    qdamp: float = 0.0
    qbroad: float = 0.0
    lorch: bool = False
    scale: float = 1.0
    weight_factor: float = 1.0
    dr_fine: float = 0.01
    result: PDFResult | None = None
    _pair_cache: dict[str, tuple[bytes, float, PairList]] = field(default_factory=dict, repr=False)

    def mask(self) -> BoolArray:
        r = self.data.r
        return (r >= self.r_min) & (r <= self.r_max) & (r > 0.0) & (self.data.weight > 0.0)

    def pairs_for(self, name: str, structure: Structure, r_max: float) -> PairList:
        """構造と放射線が変わっていなければ前回の原子対リストを使い回す。

        対の重み b_i b_j / ⟨b⟩² は放射線(X 線 / 中性子)で変わるので、キーに含める(含めないと
        radiation を変えても前の重みのまま計算していた。レビュー 2026-12-12 C-23)。
        """
        key = self.radiation.encode("utf-8") + b"\0" + _structure_key(structure)
        hit = self._pair_cache.get(name)
        if hit is not None and hit[0] == key and hit[1] >= r_max:
            return hit[2]
        pl = pair_distribution(structure, r_max, self.radiation)
        self._pair_cache[name] = (key, r_max, pl)
        return pl


@dataclass
class ReflectionReport:
    """反射ごとの計算・観測量。

    `observed` が偽の反射は観測できていない(中心がフィット範囲の外か除外領域の中にある、
    計算の窓にデータが 1 点も掛からない、または中心部の点がすべて重み 0)。その行の
    i_obs / f2_obs は計算値のままか 0 で意味を持たないので、R_Bragg と R_F は `observed` が
    真の反射だけで集計する。Le Bail / Pawley の相の `r_f` は NaN(構造モデルと比べていない)。
    """

    hkl: npt.NDArray[np.int64]
    d: FloatArray
    two_theta: FloatArray
    multiplicity: npt.NDArray[np.int64]
    f2_calc: FloatArray
    f2_obs: FloatArray
    i_calc: FloatArray
    i_obs: FloatArray
    fwhm: FloatArray
    r_bragg: float
    r_f: float
    observed: BoolArray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    #: 変調構造の衛星反射の次数 m(散乱ベクトルは hkl + m q)。変調構造でなければ None
    satellite: npt.NDArray[np.int64] | None = None

    def rfactor_text(self) -> str:
        """「R_B = …%  R_F = …%」。値が無い(Le Bail / Pawley の相の R_F など)ときは「—」と書く。"""

        def percent(value: float) -> str:
            return "—" if math.isnan(value) else f"{100 * value:.2f}%"

        return f"R_B = {percent(self.r_bragg)}  R_F = {percent(self.r_f)}"


class Project:
    """Rietveld 精密化プロジェクト。"""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.phases: dict[str, PhaseEntry] = {}
        self.histograms: list[HistogramEntry] = []
        self.pdf_datasets: list[PDFEntry] = []
        self.params = ParameterSet()
        #: 距離・結合角のソフト拘束(`kaisetsu.refine.restraints`)と、拘束全体の重み f
        self.restraints: list[Restraint] = []
        self.restraint_weight: float = 1.0
        self.last_fit: FitResult | None = None
        #: 標準手順の点検が「このデータでは決まらない」として出発の値に戻して固定した
        #: パラメータ(名前 → そのときの標準不確かさ。座標は Å、変位パラメータは Å²)。
        #: いま固定されているものだけが意味を持つ(`reach_report`)
        self.undetermined: dict[str, float] = {}
        #: Le Bail / Pawley でスケールを固定する前の vary(構造に戻したときに戻す)
        self._scale_vary_before: dict[str, bool] = {}
        #: 真なら、計算値から作った重み(`HistogramEntry.frozen_weight`)を精密化のたびに作り直さず、
        #: 固定してあるものを使い続ける。同じデータを出発の値やモデルを変えて解き直し、残差
        #: 二乗和どうしを比べる処理(結果の確かさの点検、値を固定した走査)が、複製に立てる
        self.hold_model_weights: bool = False
        self.log: list[str] = []

    # ------------------------------------------------------------------
    # 構築
    # ------------------------------------------------------------------
    def add_phase(
        self, structure: Structure, name: str | None = None, le_bail: bool = False
    ) -> PhaseEntry:
        name = name or structure.name or f"phase{len(self.phases) + 1}"
        if name in self.phases:
            raise ValueError(tr("相の名前が重複しています: {name}", name=name))
        # パラメータ名は "相:サイト:x" / "h0:相:scale" のようにコロンで区切り、レシピは
        # "h*:bkg:*" のようなパターンで選ぶので、区切りとパターン文字は使えない。bkg や h0 の
        # ような予約語を相の名前にすると "h0:bkg:scale" が背景と誤判定されて精密化が落ちる
        # (レビュー 2026-10-18 その他)
        if not name.strip() or any(ch in name for ch in ":*?[]"):
            raise ValueError(
                tr(
                    "相の名前 {name!r} は使えません(':' とパターン文字 * ? [ ] は不可、空も不可)。"
                    "別の名前を付けてください",
                    name=name,
                )
            )
        if _RESERVED_PHASE_NAME.match(name):
            raise ValueError(
                tr(
                    "相の名前 {name!r} はパラメータ名の予約語(bkg、inst、sample、total、hump0…、"
                    "h0…、g0…)と重なるので使えません。別の名前を付けてください",
                    name=name,
                )
            )
        if structure.modulation is not None and self.pdf_datasets:
            raise ValueError(_pdf_refuses_modulation(name))
        entry = PhaseEntry(name=name, structure=structure, le_bail=le_bail)
        entry._cell = structure.lattice.parameters.copy()
        self.phases[name] = entry
        for h in self.histograms:
            h.contributions[name] = PhaseContribution(structure)
        for g in self.pdf_datasets:
            g.phases[name] = PDFPhase(structure)
        self.build_parameters()
        return entry

    def add_histogram(
        self,
        data: PowderData,
        instrument: CWInstrument | TOFInstrument,
        sample: SampleGeometry | None = None,
        background: BackgroundModel | None = None,
        *,
        n_background: int = 8,
        name: str | None = None,
        phases: Iterable[str] | None = None,
        x_min: float | None = None,
        x_max: float | None = None,
        excluded: Sequence[tuple[float, float]] = (),
        kalpha2_mode: str = "exact",
        weight_factor: float = 1.0,
        check_units: bool = True,
    ) -> HistogramEntry:
        """ヒストグラムを追加する。

        background を省略すると、観測パターンからピークを避けて推定した Chebyshev 背景
        (n_background 項)を初期値にする。名前は name、無ければデータの名前(ファイル名の stem)。
        既にある名前や予約名("total"、PDF の "g0" など)と重なれば `unique_histogram_name` で
        一意にする(R 因子の辞書 `rfactors()` が名前をキーにするため。レビュー 2026-10-17 #6)。

        リーダーが横軸の単位を記録しているデータ(metadata["xunit"])は、装置の種類と合うか
        確かめる。TOF(飛行時間 μs)のデータに定波長の装置を付けると、μs を度として計算して
        意味の無いパターンになり、ピーク幅によっては計算が終わらない(レビュー 2026-12-12 GD-9)。
        check_units=False で確かめない(保存済みのプロジェクトを開くとき用)。
        """
        if check_units:
            check_data_matches_instrument(data, instrument)
        lo = float(data.x[0]) if x_min is None else float(x_min)
        hi = float(data.x[-1]) if x_max is None else float(x_max)
        if background is None:
            background = _initial_background(data, max(n_background, 1), lo, hi)
        else:
            # 装置・試料と同じく複製して持つ。同じ背景オブジェクトを 2 つのヒストグラムに渡すと
            # 係数の配列を共有し、h0:bkg:0 を変えると h1 の背景も一緒に変わった
            # (レビュー 2026-12-16 RA-12)
            background = copy.deepcopy(background)
        names = list(phases) if phases is not None else list(self.phases)
        for n in names:
            if n not in self.phases:
                raise KeyError(tr("相 {name!r} はプロジェクトにありません", name=n))
        contributions = {n: PhaseContribution(self.phases[n].structure) for n in names}
        h = HistogramEntry(
            name=self.unique_histogram_name(name or data.name or f"h{len(self.histograms)}", data),
            data=data,
            # 呼び出し側のオブジェクトを使い回しても別のプロジェクトに影響しないようコピーする
            instrument=copy.deepcopy(instrument),
            sample=copy.deepcopy(sample) if sample is not None else SampleGeometry(),
            background=background,
            contributions=contributions,
            x_min=lo,
            x_max=hi,
            excluded=list(excluded),
            weight_factor=weight_factor,
            kalpha2_mode=kalpha2_mode,
        )
        self.histograms.append(h)
        self.build_parameters()
        return h

    def unique_histogram_name(self, base: str, data: PowderData | None = None) -> str:
        """既存のヒストグラム名・予約名と重ならない名前を作る。

        同じ stem のファイル(PBSO4.XRA と PBSO4.CWN、同じファイルを 2 回)は同じ名前になり、
        `rfactors()` の辞書で片方が上書きされていた。GSAS の複数 BANK(metadata["bank"])は
        "{stem} bank{k}"(k は BANK 行の番号)、それ以外は "{stem} (2)" のように番号を足す。
        "total"(全体の R 因子)と
        "g0" 形式(PDF データセット)は予約名として避ける。
        """
        taken = {h.name for h in self.histograms}
        taken.add("total")

        def reserved(n: str) -> bool:
            return n in taken or (n.startswith("g") and n[1:].isdigit())

        if not reserved(base):
            return base
        meta = {} if data is None else data.metadata
        bank = meta.get("bank")
        if isinstance(bank, int) and not isinstance(bank, bool):
            # 同じファイルの別 BANK なら "bank{k}"(同じ BANK を 2 回読んだのなら番号にする)
            same_bank = any(
                h.name.startswith(base) and h.data.metadata.get("bank") == bank
                for h in self.histograms
            )
            cand = f"{base} bank{meta.get('bank_number', bank)}"
            if not same_bank and not reserved(cand):
                return cand
        k = 2
        while reserved(f"{base} ({k})"):
            k += 1
        return f"{base} ({k})"

    def phase_contribution(self, hist: int, phase: str) -> PhaseContribution:
        return self.histograms[hist].contributions[phase]

    def add_pdf(
        self,
        data: PDFData,
        radiation: str = "xray",
        *,
        qmax: float | None = None,
        qmin: float | None = None,
        qdamp: float | None = None,
        qbroad: float | None = None,
        name: str | None = None,
        phases: Iterable[str] | None = None,
        r_min: float | None = None,
        r_max: float | None = None,
        weight_factor: float = 1.0,
        lorch: bool | None = None,
    ) -> PDFEntry:
        """PDF データセット G(r) を追加する。

        qmax / qmin / lorch を省略するとデータのメタデータ(.gr ヘッダ、I(Q) 変換の記録)から取り、
        無ければ 0 / 0 / 偽(終端効果なし・窓なし)。I(Q) 変換の qmax はデータの上限で切った値。
        qdamp / qbroad も省略するとヘッダの値(0〜1 Å⁻¹ の数のときだけ)を使い、無ければ 0。
        r_min の既定は 1.0 Å(それより内側は終端リップルだけで情報が無い)。r_max の既定は
        データの終わりか PDF_DEFAULT_R_MAX(30 Å)の小さい方(計算時間は r の 3 乗で増える)。
        """
        if radiation not in ("xray", "neutron"):
            raise ValueError(tr("radiation は xray か neutron です"))
        names = list(phases) if phases is not None else list(self.phases)
        for n in names:
            if n in self.phases and self.phases[n].structure.modulation is not None:
                raise ValueError(_pdf_refuses_modulation(n))
        for n in names:
            if n not in self.phases:
                raise KeyError(tr("相 {name!r} はプロジェクトにありません", name=n))
        if qmax is None:
            q = data.metadata.get("qmax", 0.0)
            qmax = float(q) if isinstance(q, int | float) else 0.0
        # qmin と Lorch 窓は kaisetsu の I(Q) 変換が記録したものだけ引き継ぐ。PDFgetX3 などの .gr
        # ヘッダにも qmin はあるが、PDFfit2 は Q_min の帯域制限をしないので(検証の参照)、外部の
        # G(r) は従来どおり qmin = 0、窓なしで扱う
        own = data.metadata.get("format") == "kaisetsu-transform"
        if qmin is None:
            q0 = data.metadata.get("qmin", 0.0) if own else 0.0
            qmin = float(q0) if isinstance(q0, int | float) else 0.0
        if lorch is None:
            lorch = bool(data.metadata.get("lorch", False)) if own else False

        def header_resolution(key: str) -> float:
            # ヘッダの Qdamp / Qbroad(標準試料で決めた分解能)。以前は読み込むだけで使わず、
            # 省略すると 0 になった(レビュー 2026-12-16 MI-9)
            v = data.metadata.get(key)
            if isinstance(v, bool) or not isinstance(v, int | float):
                return 0.0
            return float(v) if 0.0 <= v <= 1.0 else 0.0

        if qdamp is None:
            qdamp = header_resolution("qdamp")
        if qbroad is None:
            qbroad = header_resolution("qbroad")
        r_lo = max(float(data.r[0]), 1.0) if r_min is None else float(r_min)
        r_hi = min(float(data.r[-1]), PDF_DEFAULT_R_MAX) if r_max is None else float(r_max)
        if not r_hi > r_lo:
            # 逆順のまま受けると mask が空になり、Rw = nan のまま精密化で初めて止まる
            # (レビュー 2026-10-18 その他)
            raise ValueError(
                tr(
                    "PDF のフィット範囲が不正です(r_min = {r_min:g} Å、r_max = {r_max:g} Å)。"
                    "r_max は r_min より大きくしてください",
                    r_min=r_lo,
                    r_max=r_hi,
                )
            )
        g = PDFEntry(
            name=name or data.name or f"g{len(self.pdf_datasets)}",
            data=data,
            radiation=radiation,
            qmax=qmax,
            qmin=qmin,
            qdamp=qdamp,
            qbroad=qbroad,
            lorch=lorch,
            phases={n: PDFPhase(self.phases[n].structure) for n in names},
            r_min=r_lo,
            r_max=r_hi,
            weight_factor=weight_factor,
        )
        self.pdf_datasets.append(g)
        self.build_parameters()
        return g

    def pdf_phase(self, dataset: int, phase: str) -> PDFPhase:
        return self.pdf_datasets[dataset].phases[phase]

    def reset_background(
        self,
        hist: int,
        n_terms: int | None = None,
        estimate: bool = True,
        kind: str | None = None,
    ) -> None:
        """背景の項数(固定点の数)を変える、種類を変える、または観測から推定し直す。

        kind は 'chebyshev' か 'points'(None なら今のまま)。estimate が偽で種類を変えるときは、
        いまの背景の曲線を、新しい種類で表し直す(固定点なら点の位置での値、Chebyshev なら最小二乗)。
        """
        h = self.histograms[hist]
        current = getattr(h.background, "kind", "chebyshev")
        kind = kind or current
        # 今の背景の項が全部「精密化する」なら、増やした項も同じ扱いにする(名前が新しい項は
        # フラグを引き継げず、黙って固定のまま残っていた。レビュー 2026-12-12 RC-7)
        old_flags = [p.vary for p in self.params.select(f"h{hist}:bkg:*")]
        n = max(
            n_terms if n_terms is not None else h.background.order, 1 if kind == "chebyshev" else 2
        )
        if not estimate and kind != current:
            h.background = _convert_background(h, kind, n)
        elif estimate:
            if kind == "points":
                # 固定点もフィット範囲の中に置く(以前はデータ全体に置いていて、範囲を狭めた
                # あとに頼んだ点数のうち範囲に入る数点しか効かなかった。レビュー 2026-12-16 PT-8)
                m = (h.data.x >= h.x_min) & (h.data.x <= h.x_max)
                x, y = (
                    (h.data.x[m], h.data.y[m]) if np.count_nonzero(m) >= 2 else (h.data.x, h.data.y)
                )
                h.background = InterpolatedBackground.from_pattern(x, y, n)
            else:
                h.background = _initial_background(h.data, n, h.x_min, h.x_max)
        elif kind == "points":
            old_b = h.background
            assert isinstance(old_b, InterpolatedBackground)
            px = np.linspace(old_b.x_min, old_b.x_max, n)
            h.background = InterpolatedBackground(px, old_b(px), old_b.x_min, old_b.x_max)
        else:
            old = h.background.coefficients
            coeffs = np.zeros(n)
            coeffs[: min(n, len(old))] = old[: min(n, len(old))]
            h.background = ChebyshevBackground(coeffs, h.background.x_min, h.background.x_max)
        self.build_parameters()
        if old_flags and all(old_flags):
            self.params.vary(f"h{hist}:bkg:*")

    def set_range(self, hist: int, x_min: float, x_max: float) -> None:
        """フィット範囲を変える。Chebyshev 背景は同じ曲線のまま新しい範囲を定義域に書き直す。

        定義域が範囲より広いままだと多項式がほぼ線形従属になり、係数の相関が 1.000、esd が
        10⁶ になる(11-BM の NAC を 0.5〜60° のうち 30° までで合わせたとき)。
        """
        if x_max <= x_min:
            raise ValueError(tr("x_max は x_min より大きくなければなりません"))
        h = self.histograms[hist]
        h.x_min, h.x_max = float(x_min), float(x_max)
        if isinstance(h.background, ChebyshevBackground):
            h.background = h.background.with_domain(h.x_min, h.x_max)
        self.build_parameters()

    def enable_stephens(self, hist: int, phase: str, enable: bool = True) -> None:
        """相-ヒストグラムの歪み広がりを Stephens の異方的モデルにする(等方 strain から初期化)。"""
        pc = self.histograms[hist].contributions[phase]
        if enable:
            if pc.stephens is None:
                from kaisetsu.profile.stephens import isotropic_coefficients

                st = self.phases[phase].structure
                pc.stephens = isotropic_coefficients(
                    pc.strain_e6, st.lattice.reciprocal_metric_tensor
                )
        else:
            pc.stephens = None
        self.build_parameters()

    def enable_uniaxial_size(
        self,
        hist: int,
        phase: str,
        axis: tuple[int, int, int] | None = None,
        enable: bool = True,
    ) -> None:
        """相-ヒストグラムの結晶子サイズ広がりを一軸異方的にする(板状・針状)。

        axis は板の法線または針の方向(逆格子の hkl)。軸方向のサイズ h{i}:相:size_ax は
        現在の等方サイズから初期化する。等方サイズが無ければ 1 μm にする。
        """
        pc = self.histograms[hist].contributions[phase]
        if enable:
            if axis is not None:
                pc.size_axis = (int(axis[0]), int(axis[1]), int(axis[2]))
            if pc.size_um is None or pc.size_um <= 0:
                pc.size_um = 1.0
            if pc.size_axial_um is None:
                pc.size_axial_um = pc.size_um
        else:
            pc.size_axial_um = None
        self.build_parameters()

    def enable_texture(self, hist: int, phase: str, order: int = 4, enable: bool = True) -> None:
        """相-ヒストグラムに球面調和関数の集合組織(次数 order、偶数)を入れる。

        係数 h{i}:相:sh{l}_{j} はすべて 0(無配向)から始める。次数を変えると係数は 0 に戻る。
        March-Dollase と併用もできるが、通常は md_r を 1 に固定しておく。
        """
        pc = self.histograms[hist].contributions[phase]
        if enable:
            order = int(order)
            if order < 2 or order % 2:
                raise ValueError(tr("球面調和関数の次数は 2 以上の偶数にしてください"))
            st = self.phases[phase].structure
            pc.structure = st
            pc.sh_order = order
            n = basis_size(pc.texture_basis())
            if pc.sh_coefficients is None or len(pc.sh_coefficients) != n:
                pc.sh_coefficients = np.zeros(n)
        else:
            pc.sh_order = 0
            pc.sh_coefficients = None
        self.build_parameters()

    def _modulation_summary(self, ph: PhaseEntry) -> list[str]:
        """変調構造の相の要約の行: 変調ベクトルと、サイトごとの変調の振幅。"""
        st = ph.structure
        mod = st.modulation
        if mod is None:
            return []

        def with_esd(name: str, digits: int) -> str:
            p = self.params[name] if name in self.params else None
            if p is None:
                return "?"
            text = f"{p.value:.{digits}f}"
            return text if p.esd is None else f"{text} ± {p.esd:.{digits}f}"

        def components(site: str, tags: str, digits: int, scale: FloatArray) -> str:
            """Fourier 係数の 3 成分(パラメータ名の末尾 tags、例 'c1')を ± つきで並べる。"""
            out = []
            for axis, factor in zip("xyz", scale, strict=True):
                name = f"{pre}:{site}:{tags[:-2]}{axis}{tags[-2:]}"
                p = self.params[name] if name in self.params else None
                if p is None:
                    out.append("?")
                    continue
                text = f"{p.value * factor + 0.0:.{digits}f}"
                if text.startswith("-") and float(text) == 0.0:
                    text = text[1:]
                if p.esd is not None and p.esd > 0:
                    text += f" ± {p.esd * factor:.{digits}f}"
                out.append(text)
            return ", ".join(out)

        pre = ph.name
        lines = [
            "  "
            + tr(
                "変調ベクトル q = ({qx}, {qy}, {qz})(逆格子の単位。周期 {period:.2f} Å、"
                "衛星反射は {order} 次まで)",
                qx=with_esd(f"{pre}:mod:qx", 5),
                qy=with_esd(f"{pre}:mod:qy", 5),
                qz=with_esd(f"{pre}:mod:qz", 5),
                period=float(st.lattice.d_spacing(mod.q)),
                order=mod.max_order,
            )
        ]
        lat = st.lattice
        lengths = np.array([lat.a, lat.b, lat.c])
        for site in st.sites:
            if site.displacement_cos is not None and site.displacement_sin is not None:
                for n in range(1, len(site.displacement_cos) + 1):
                    lines.append(
                        "  "
                        + tr(
                            "{site} の位置の変調(第 {n} 高調波): 余弦 {cos} Å、正弦 {sin} Å"
                            "(a, b, c の向きの成分)",
                            site=site.label,
                            n=n,
                            cos=components(site.label, f"c{n}", 4, lengths),
                            sin=components(site.label, f"s{n}", 4, lengths),
                        )
                    )
            if site.moment_cos is not None and site.moment_sin is not None:
                unit = lat.orthogonalization_matrix / lengths[None, :]
                for n, (c, s) in enumerate(
                    zip(site.moment_cos, site.moment_sin, strict=True), start=1
                ):
                    lines.append(
                        "  "
                        + tr(
                            "{site} のモーメントの変調(第 {n} 高調波): 余弦 {cos} μB"
                            "(大きさ {csize:.3f})、正弦 {sin} μB(大きさ {ssize:.3f})",
                            site=site.label,
                            n=n,
                            cos=components(site.label, f"mc{n}", 3, np.ones(3)),
                            sin=components(site.label, f"ms{n}", 3, np.ones(3)),
                            csize=float(np.linalg.norm(unit @ c)),
                            ssize=float(np.linalg.norm(unit @ s)),
                        )
                    )
        return lines

    def moment_magnitudes(self, phase: str) -> dict[str, tuple[float, float | None]]:
        """相の磁性サイトごとの磁気モーメントの大きさ [μB] と標準不確かさ(サイト名 → (|m|, σ))。

        |m|² = Σ m_i m_j cos(軸 i と軸 j のなす角)(成分は結晶軸の向きの単位ベクトルに沿う)。
        標準不確かさは、直近の精密化の共分散から、成分どうしの相関と拘束を含めて伝える。
        動かした成分が無ければ None。
        """
        ph = self.phases[phase]
        lat = ph.structure.lattice
        lengths = np.array([lat.a, lat.b, lat.c])
        ghat = lat.metric_tensor / np.outer(lengths, lengths)
        fit = self.last_fit
        variables = {n: k for k, n in enumerate(fit.names)} if fit is not None else {}
        out: dict[str, tuple[float, float | None]] = {}
        for site in ph.structure.sites:
            if site.moment is None:
                continue
            m = np.asarray(site.moment, dtype=np.float64)
            value = float(math.sqrt(max(float(m @ ghat @ m), 0.0)))
            esd: float | None = None
            if fit is not None and value > 0.0:
                grad = (ghat @ m) / value  # ∂|m|/∂m_i
                jac = np.zeros(len(fit.names))
                for i, tag in enumerate(_MOMENT_NAMES):
                    dep = self._linear_dependence(f"{phase}:{site.label}:{tag}", variables)
                    for var, c in dep.items():
                        jac[variables[var]] += grad[i] * c
                cov = np.asarray(fit.covariance, dtype=np.float64)
                if np.any(jac != 0.0) and cov.shape == (len(jac), len(jac)):
                    variance = float(jac @ cov @ jac)
                    if math.isfinite(variance) and variance >= 0.0:
                        esd = math.sqrt(variance)
            out[site.label] = (value, esd)
        return out

    def texture_index(self, hist: int, phase: str) -> float:
        """集合組織指数 J = 1 + Σ C²(球面調和関数を使っていなければ 1)。"""
        pc = self.histograms[hist].contributions[phase]
        if pc.sh_order <= 0 or pc.sh_coefficients is None:
            return 1.0
        return texture_index(pc.sh_coefficients)

    def add_hump(self, hist: int, center: float, fwhm: float, height: float) -> GaussianHump:
        """非晶質ハンプを背景に加える(パラメータ h{i}:hump{k}:center|fwhm|height)。"""
        hmp = GaussianHump(center, fwhm, height)
        self.histograms[hist].humps.append(hmp)
        self.build_parameters()
        return hmp

    def clear_humps(self, hist: int) -> None:
        self.histograms[hist].humps.clear()
        self.build_parameters()

    # ------------------------------------------------------------------
    # パラメータ
    # ------------------------------------------------------------------
    def build_parameters(self) -> ParameterSet:
        """モデルからパラメータ集合を(再)構築する。

        既存の vary フラグと拘束は名前が同じなら引き継ぐ。初期値(`Parameter.initial`)も、
        値がパラメータ系の外で変わっていなければ引き継ぐ。値が変わっていれば(装置ダイアログ、
        背景の推定し直し、範囲の変更など)設定し直したとみなして、今の値を初期値にする。
        上下限は作り直すたびに既定から決め直すが、`Parameter.limit` で狭めたもの(標準手順が
        共通化した軽原子 U の「0 以上」など)は引き継ぐ。
        """
        old = self.params
        ps = self._fresh_parameters()
        for p in ps:
            if p.name in old:
                op = old[p.name]
                if p.tie is None and not p.locked:
                    p.vary = op.vary
                if op.tie is not None and p.tie is None and all(m in ps for m in op.tie.masters):
                    ps.tie(p.name, op.tie.masters, op.tie.coeffs, op.tie.offset, auto=op.tie.auto)
                if op.initial is not None and p.value == op.value:
                    p.initial = op.initial
                if op.min_limit is not None or op.max_limit is not None:
                    lo, hi = p.min, p.max
                    p.limit(lower=op.min_limit, upper=op.max_limit)
                    if p.min > p.max:
                        # 既定の範囲が変わって両立しなくなった(混合サイトの占有率の和など)。
                        # 古い指定は捨てて既定に戻す
                        p.min, p.max, p.min_limit, p.max_limit = lo, hi, None, None
            if p.initial is None:
                p.initial = p.value
        self.params = ps
        self.invalidate_results()
        # 直近の精密化の記録(収束の注意、相関、感度の無い変数)は作り直す前のパラメータ集合の
        # ものなので捨てる。残すと、モデルを変えた後も `diagnostics()` が前の精密化の注意を
        # 出し続けた(レビュー 2026-12-12 RC-7)
        self.last_fit = None
        return ps

    def _fresh_parameters(self) -> ParameterSet:
        """今のモデルから、何も引き継がないパラメータ集合を作る(拘束は対称性などモデルから決まるものだけ)。"""
        ps = ParameterSet()
        for ph in self.phases.values():
            self._build_phase_params(ps, ph)
        for i, h in enumerate(self.histograms):
            self._build_hist_params(ps, i, h)
        for i, g in enumerate(self.pdf_datasets):
            self._build_pdf_params(ps, i, g)
        return ps

    def invalidate_results(self) -> None:
        """直近の計算パターン(`HistogramEntry.result` / `PDFEntry.result`)を捨てる。

        `rfactors()` は result があればそれを使うので、モデルを変えた(パラメータの作り直し、
        値の復元)後に、表示していないヒストグラムの Rwp・χ² が古いまま返っていた
        (レビュー 2026-10-18 M4)。パラメータの値を直接書き換えたとき(GUI の表の編集、
        スクリプトでの `p.value = …; p.apply()`)も、これを呼べば次の `rfactors()` が計算し直す。
        """
        for h in self.histograms:
            h.result = None
        for g in self.pdf_datasets:
            g.result = None

    def _build_phase_params(self, ps: ParameterSet, ph: PhaseEntry) -> None:
        # 表や API で格子定数を変えた(set_cell)直後に、計算を挟まずに相やヒストグラムを足すと、
        # 下の `ph._cell = st.lattice.parameters.copy()` が同期前の格子で上書きして編集が消えて
        # いた(レビュー 2026-10-18 H2)。先に structure.lattice へ書き込んでから作り直す
        ph.sync()
        st = ph.structure
        pre = ph.name
        # 格子
        system = st.spacegroup.crystal_system
        unique = "b"
        if system is CrystalSystem.MONOCLINIC:
            unique = st.spacegroup.monoclinic_unique_axis()
        # 三方晶の軸の取り方は角度の形で決める(菱面体軸は α = β = γ、六方軸は 90°, 90°, 120°)。
        # 以前は γ が 120° から 0.001° ずれると菱面体軸とみなしていて、γ = 119.99° と書かれた
        # 六方軸の CIF で c が a に、β と γ が α に拘束された(レビュー 2026-12-16 の対応中に確認)
        rhombo = system is CrystalSystem.TRIGONAL and abs(st.lattice.alpha - st.lattice.gamma) < 1.0
        lc = lattice_constraint(system, unique, rhombo)
        ph._cell = st.lattice.parameters.copy()
        # 対称性で決まる角度(90°、六方軸の γ = 120°)が丸めて書かれていたら、その角度に直す。
        # 固定の量なので、ずれたままだと精密化しても直らない
        hexagonal_axes = system is CrystalSystem.HEXAGONAL or (
            system is CrystalSystem.TRIGONAL and not rhombo
        )
        for k in lc.fixed:
            ideal = 120.0 if (k == 5 and hexagonal_axes) else 90.0
            if 0.0 < abs(float(ph._cell[k]) - ideal) < FIXED_ANGLE_TOL:
                log.info(
                    "%s の格子の角度 %s を %s° に直しました(%s)",
                    pre,
                    lattice_parameter_names()[k],
                    ideal,
                    float(ph._cell[k]),
                )
                ph.set_cell(k, ideal)
        ph.sync()
        names = lattice_parameter_names()
        for k, nm in enumerate(names):
            unit = "Å" if k < 3 else "deg"
            v0 = float(ph._cell[k])
            # 格子定数は初期値の 0.5〜2 倍に限る。Le Bail は反射が増えるほど合うので、強度が
            # 崩れると格子が大きくなる方向に止まらず(opXRD 416 で体積 6 倍)、反射の数と
            # メモリが増え続ける。Rietveld で格子が 2 倍動くことは無い
            p = Parameter(
                f"{pre}:cell:{nm}",
                v0,
                step=1e-5 if k < 3 else 1e-4,
                min=0.5 * v0 if k < 3 else 10.0,
                max=2.0 * v0 if k < 3 else 170.0,
                setter=_cell_setter(ph, k),
                unit=unit,
                description=tr("格子定数 {name}", name=nm),
            )
            if k in lc.fixed:
                p.locked = True
            ps.add(p)
        for dep, master in lc.ties.items():
            ps.tie(f"{pre}:cell:{names[dep]}", f"{pre}:cell:{names[master]}")
        # 原子
        for site in st.sites:
            spre = f"{pre}:{site.label}"
            pc = position_constraint(st.spacegroup, site.position, lattice=st.lattice)
            if not np.allclose(pc.symmetrized, site.position, atol=1e-6):
                log.info(
                    "%s の座標を特殊位置に乗せ直しました: %s -> %s",
                    spre,
                    site.position,
                    pc.symmetrized,
                )
            site.position[:] = pc.symmetrized
            ph.position_constraints[site.label] = pc
            for k, nm in enumerate(_XYZ):
                p = Parameter(
                    f"{spre}:{nm}",
                    float(site.position[k]),
                    step=5e-5,
                    setter=_item_setter(site.position, k),
                    description=tr("{site} の分率座標 {axis}", site=site.label, axis=nm),
                )
                if k in pc.fixed:
                    p.locked = True
                ps.add(p)
            for j, rel in pc.dependent.items():
                ps.tie(
                    f"{spre}:{_XYZ[j]}",
                    [f"{spre}:{_XYZ[k]}" for k in rel.pivots],
                    rel.coeffs,
                    rel.offset,
                )
            ps.add(
                Parameter(
                    f"{spre}:occ",
                    site.occupancy,
                    min=0.0,
                    max=1.0,
                    step=1e-3,
                    setter=_attr_setter(site, "occupancy"),
                    description=tr("{site} の占有率", site=site.label),
                )
            )
            if site.u_aniso is None:
                ps.add(
                    Parameter(
                        f"{spre}:uiso",
                        site.u_iso,
                        min=-0.05,
                        max=2.0,
                        step=2e-4,
                        setter=_attr_setter(site, "u_iso"),
                        unit="Å²",
                        description=tr("{site} の等方性変位パラメータ U_iso", site=site.label),
                    )
                )
            else:
                # サイト対称は座標と同じ許容差(距離 0.01 Å)で決める。lattice を渡さないと分率座標の
                # 差 5e-4 で判定するので、軸の長い格子では、座標は一般位置なのに U_ij だけが
                # 特殊位置として固定・拘束された(a = 50 Å で軸から 0.012 Å。
                # レビュー 2026-12-16 RA-9)
                ac = adp_constraint(st.spacegroup, site.position, site.u_aniso, lattice=st.lattice)
                site.u_aniso[:] = ac.symmetrized
                ph.adp_constraints[site.label] = ac
                for k, nm in enumerate(_ADP_NAMES):
                    p = Parameter(
                        f"{spre}:{nm}",
                        float(site.u_aniso[k]),
                        min=-0.1,
                        max=2.0,
                        step=2e-4,
                        setter=_item_setter(site.u_aniso, k),
                        unit="Å²",
                        description=tr(
                            "{site} の異方性変位パラメータ {name}", site=site.label, name=nm.upper()
                        ),
                    )
                    if k in ac.fixed:
                        p.locked = True
                    ps.add(p)
                for j, rel in ac.dependent.items():
                    ps.tie(
                        f"{spre}:{_ADP_NAMES[j]}",
                        [f"{spre}:{_ADP_NAMES[k]}" for k in rel.pivots],
                        rel.coeffs,
                        rel.offset,
                    )
            if site.moment is not None:
                # 磁気モーメント(結晶軸の向きの成分)。磁気空間群のサイト対称で許される成分だけ動く
                mc = moment_constraint(
                    st.spacegroup, site.position, site.moment, lattice=st.lattice
                )
                if st.modulation is not None and st.modulation.time_reversal_shift:
                    # 時間反転と x4 の半周期の並進の組がある群: 平均のモーメントは 0
                    mc = SymmetryConstraint((), {}, (0, 1, 2), np.zeros(3))
                site.moment[:] = mc.symmetrized
                ph.moment_constraints[site.label] = mc
                for k, nm in enumerate(_MOMENT_NAMES):
                    p = Parameter(
                        f"{spre}:{nm}",
                        float(site.moment[k]),
                        min=-20.0,
                        max=20.0,
                        step=1e-3,
                        setter=_item_setter(site.moment, k),
                        unit="μB",
                        description=tr(
                            "{site} の磁気モーメントの {axis} 軸の向きの成分",
                            site=site.label,
                            axis="abc"[k],
                        ),
                    )
                    if k in mc.fixed:
                        p.locked = True
                    ps.add(p)
                for j, rel in mc.dependent.items():
                    ps.tie(
                        f"{spre}:{_MOMENT_NAMES[j]}",
                        [f"{spre}:{_MOMENT_NAMES[k]}" for k in rel.pivots],
                        rel.coeffs,
                        rel.offset,
                    )
        if st.modulation is not None:
            self._build_modulation_params(ps, ph)
        # 混合サイト(同じ座標に複数の散乱種): 座標と変位パラメータは先頭の種と同じ値に保ち、
        # 占有率は和を保つ(最後の種を他に従属させる)
        for group in _shared_position_groups(st.sites):
            first = group[0]
            for site in group[1:]:
                mirrored: list[str] = [*_XYZ]
                if first.u_aniso is None and site.u_aniso is None:
                    mirrored.append("uiso")
                elif first.u_aniso is not None and site.u_aniso is not None:
                    mirrored.extend(_ADP_NAMES)
                for nm in mirrored:
                    _mirror_parameter(ps, f"{pre}:{first.label}:{nm}", f"{pre}:{site.label}:{nm}")
            total = sum(site.occupancy for site in group)
            ps.tie(
                f"{pre}:{group[-1].label}:occ",
                [f"{pre}:{site.label}:occ" for site in group[:-1]],
                [-1.0] * (len(group) - 1),
                total,
            )
            # 従属側(最後の種)の占有率は最小二乗の変数ではないので上下限 [0, 1] が効かず、
            # 主側が 1 まで動くと負になっていた(レビュー 2026-10-18 H3)。主側の上下限を
            # 「従属側が 0〜1 に収まる範囲」に狭める。2 種なら厳密、3 種以上は各主側の上限だけ
            # (和の条件は 1 変数の上下限では書けないので diagnostics で知らせる)
            for site in group[:-1]:
                m = ps[f"{pre}:{site.label}:occ"]
                lo = max(m.min, total - 1.0) if len(group) == 2 else m.min
                hi = min(m.max, total)
                if hi - lo > 1e-9:
                    m.min, m.max = lo, hi
                else:
                    m.locked = True

    def _build_tof_inst_params(self, ps: ParameterSet, pre: str, inst: TOFInstrument) -> None:
        spec: list[tuple[str, str, float, float, float, str, str]] = [
            ("difc", "difc", 1e-2, 1.0, 1e6, "μs/Å", tr("DIFC(d の係数)")),
            ("difa", "difa", 1e-3, -1e4, 1e4, "μs/Å²", tr("DIFA(d² の係数)")),
            ("difb", "difb", 1e-3, -1e4, 1e4, "μs·Å", tr("DIFB(1/d の係数)")),
            ("zero", "zero", 1e-2, -1e4, 1e4, "μs", tr("ゼロ点")),
        ]  # fmt: skip
        if inst.is_zrietveld:
            # Z-Rietveld Type0m: 時定数の係数(モジュール kaisetsu.pattern.tof の docstring)
            spec += [
                ("zr_alpha1", "zr_alpha1", 1e-3, 1e-3, 100.0, "", "Type0m Alpha1"),
                ("zr_alpha2", "zr_alpha2", 1e-3, -50.0, 50.0, "1/Å", tr("Type0m の Alpha2")),
                ("zr_beta1", "zr_beta1", 1e-3, 1e-3, 100.0, "", tr("Type0m Beta1_0(短い裾 β₁')")),
                ("zr_beta0_0", "zr_beta0_0", 1e-3, 1e-3, 100.0, "", "Type0m Beta0_0"),
                ("zr_beta0_1", "zr_beta0_1", 1e-3, -100.0, 100.0, "Å", tr("Type0m の Beta0_1")),
                ("zr_r01", "zr_r01", 1e-3, 0.0, 1.0, "",
                 tr("Type0m r01(R = r01 exp(−r02/d^r03))")),
                ("zr_r02", "zr_r02", 1e-3, 0.0, 100.0, "Å^r03", tr("Type0m の r02")),
                ("zr_r03", "zr_r03", 1e-3, 0.0, 20.0, "", tr("Type0m の r03")),
            ]  # fmt: skip
        else:
            spec += [
                ("alpha", "alpha", 1e-4, 1e-4, 10.0, "1/μs·Å", tr("立ち上がり α = alpha / d")),
                ("beta0", "beta0", 1e-4, 0.0, 10.0, "1/μs", tr("減衰 β の定数項")),
                ("beta1", "beta1", 1e-5, 0.0, 10.0, "Å⁴/μs", tr("減衰 β の 1/d⁴ の係数")),
                ("betaq", "betaq", 1e-5, 0.0, 10.0, "Å²/μs", tr("減衰 β の 1/d² の係数")),
            ]  # fmt: skip
        spec += [
            ("sig0", "sig0", 1e-1, -1e6, 1e6, "μs²", tr("ガウス分散 σ² の定数項")),
            ("sig1", "sig1", 1e-1, -1e6, 1e6, "μs²/Å²", tr("σ² の d² の係数")),
            ("sig2", "sig2", 1e-1, -1e6, 1e6, "μs²/Å⁴", tr("σ² の d⁴ の係数")),
            ("sigq", "sigq", 1e-1, -1e6, 1e6, "μs²/Å", tr("σ² の d の係数")),
            ("x", "x", 1e-2, 0.0, 1e4, "μs/Å", tr("ローレンツ幅 γ の d の係数(歪み)")),
            ("y", "y", 1e-2, 0.0, 1e4, "μs/Å²", tr("γ の d² の係数(サイズ)")),
            ("z", "z", 1e-2, -1e4, 1e4, "μs",
             tr("γ の定数項(Z-Rietveld の Gamma0 は負のことがある)")),
        ]  # fmt: skip
        for nm, attr, step, lo, hi, unit, desc in spec:
            ps.add(
                Parameter(
                    f"{pre}:inst:{nm}",
                    float(getattr(inst, attr)),
                    step=step,
                    min=lo,
                    max=hi,
                    setter=_attr_setter(inst, attr),
                    unit=unit,
                    description=desc,
                )
            )

    def _build_hist_params(self, ps: ParameterSet, i: int, h: HistogramEntry) -> None:
        pre = f"h{i}"
        inst = h.instrument
        if isinstance(inst, TOFInstrument):
            self._build_tof_inst_params(ps, pre, inst)
            self._build_hist_common_params(ps, i, h)
            return
        spec: list[tuple[str, str, float, float, float, str, str]] = [
            # (名前, 属性, step, min, max, unit, 説明)
            ("zero", "zero", 1e-4, -5.0, 5.0, "deg", tr("ゼロ点シフト")),
            ("u", "u", 1e-5, -10.0, 10.0, "deg²", tr("ガウス幅 U (tan²θ)")),
            ("v", "v", 1e-5, -10.0, 10.0, "deg²", tr("ガウス幅 V (tanθ)")),
            ("w", "w", 1e-5, -1.0, 10.0, "deg²", tr("ガウス幅 W")),
            ("p", "p", 1e-5, -1.0, 10.0, "deg²", tr("ガウス幅 P (1/cos²θ)(詳細。通常は 0)")),
            ("x", "x", 1e-4, -1.0, 5.0, "deg", tr("ローレンツ幅 X (tanθ, 歪み)")),
            ("y", "y", 1e-4, -1.0, 5.0, "deg", tr("ローレンツ幅 Y (1/cosθ, サイズ)")),
            ("z", "z", 1e-4, -1.0, 5.0, "deg", tr("ローレンツ幅 Z (定数、詳細。通常は不要)")),
            ("sh_l", "sh_l", 1e-4, 0.0, 0.4, "", tr("軸発散 SH/L (= S/L + H/L、FCJ 非対称)")),
            ("pol", "polarization", 1e-3, 0.0, 1.0, "", tr("偏光係数")),
        ]
        advanced = {"p": 0.0, "z": 0.0}  # 詳細扱い(この値なら表に出さない)
        for nm, attr, step, lo, hi, unit, desc in spec:
            ps.add(
                Parameter(
                    f"{pre}:inst:{nm}",
                    float(getattr(inst, attr)),
                    step=step,
                    min=lo,
                    max=hi,
                    setter=_attr_setter(inst, attr),
                    unit=unit,
                    description=desc,
                    advanced=nm in advanced,
                    neutral_value=advanced.get(nm),
                )
            )
        if inst.radiation.wavelength3 is not None:
            ps.add(
                Parameter(
                    f"{pre}:inst:kb_ratio",
                    float(inst.radiation.ratio3),
                    step=1e-4,
                    min=0.0,
                    max=0.5,
                    setter=_kbeta_setter(inst),
                    description=tr("Kβ 線の強度比 I(Kβ)/I(Kα1)(フィルタ漏れ)"),
                )
            )
        self._build_hist_common_params(ps, i, h)

    def _build_hist_common_params(self, ps: ParameterSet, i: int, h: HistogramEntry) -> None:
        """試料・背景・相ごとのパラメータ(CW と TOF で共通)。"""
        pre = f"h{i}"
        smp = h.sample
        sspec: list[tuple[str, str, float, float, float, str, str]] = [
            ("displacement", "displacement_mm", 1e-4, -5.0, 5.0, "mm", tr("試料高さずれ (BB)")),
            ("transparency", "transparency_mm", 1e-3, 0.0, 10.0, "mm",
             tr("透過補正 1/μ_eff (BB)")),
            ("rough_a", "roughness_a", 1e-3, 0.0, 1.0, "",
             tr("表面粗さ a (1 = なし、小さいほど粗い)")),
            ("rough_b", "roughness_b", 1e-2, 0.01, 10.0, "",
             tr("表面粗さ b (詳細。通常 1 に固定)")),
            ("disp_x", "displace_x_mm", 1e-4, -5.0, 5.0, "mm", tr("試料位置ずれ x (DS)")),
            ("disp_y", "displace_y_mm", 1e-4, -5.0, 5.0, "mm", tr("試料位置ずれ y (DS)")),
            ("mu_r", "mu_r", 1e-3, 0.0, 20.0, "",
             tr("円筒試料の μR(λ = 1 Å での値。λ に比例)") if h.is_tof
             else tr("円筒試料の μR (DS)")),
        ]  # fmt: skip
        for nm, attr, step, lo, hi, unit, desc in sspec:
            ps.add(
                Parameter(
                    f"{pre}:sample:{nm}",
                    float(getattr(smp, attr)),
                    step=step,
                    min=lo,
                    max=hi,
                    setter=_attr_setter(smp, attr),
                    unit=unit,
                    description=desc,
                    advanced=nm == "rough_b",
                )
            )
        scale_y = float(np.mean(np.abs(h.data.y))) + 1e-6
        bk = h.background
        is_points = getattr(bk, "kind", "chebyshev") == "points"
        for k in range(bk.order):
            if is_points:
                px = bk.points_x[k]  # type: ignore[attr-defined]
                desc = (
                    tr("背景 固定点 {k} の高さ(TOF = {x:.0f} μs)", k=k, x=px)
                    if h.is_tof
                    else tr("背景 固定点 {k} の高さ(2θ = {x:.2f}°)", k=k, x=px)
                )
            else:
                desc = tr("背景 Chebyshev 係数 {k}", k=k)
            ps.add(
                Parameter(
                    f"{pre}:bkg:{k}",
                    float(bk.coefficients[k]),
                    step=1e-3 * scale_y,
                    setter=_item_setter(bk.coefficients, k),
                    description=desc,
                )
            )
        span = float(h.data.x[-1] - h.data.x[0])
        # ハンプの中心・幅は x 軸の単位(2θ は deg、TOF は μs)。刻みも x の幅に合わせる
        xunit = "μs" if isinstance(h.instrument, TOFInstrument) else "deg"
        xstep = max(1e-4 * span, 1e-3)
        for k, hmp in enumerate(h.humps):
            hpre = f"{pre}:hump{k}"
            ps.add(
                Parameter(
                    f"{hpre}:center",
                    hmp.center,
                    min=float(h.data.x[0]) - span,
                    max=float(h.data.x[-1]) + span,
                    step=xstep,
                    setter=_attr_setter(hmp, "center"),
                    unit=xunit,
                    description=tr("非晶質ハンプ {k} の中心", k=k),
                )
            )
            ps.add(
                Parameter(
                    f"{hpre}:fwhm",
                    hmp.fwhm,
                    min=0.1,
                    max=4.0 * span,
                    step=xstep,
                    setter=_attr_setter(hmp, "fwhm"),
                    unit=xunit,
                    description=tr("非晶質ハンプ {k} の半値全幅", k=k),
                )
            )
            ps.add(
                Parameter(
                    f"{hpre}:height",
                    hmp.height,
                    min=0.0,
                    step=1e-3 * scale_y,
                    setter=_attr_setter(hmp, "height"),
                    description=tr("非晶質ハンプ {k} の高さ", k=k),
                )
            )
        for pname, pc in h.contributions.items():
            ppre = f"{pre}:{pname}"
            phase_entry = self.phases.get(pname)
            extracted = phase_entry is not None and (phase_entry.le_bail or phase_entry.pawley)
            ps.add(
                Parameter(
                    f"{ppre}:scale",
                    pc.scale,
                    min=0.0,
                    step=max(1e-3 * abs(pc.scale), 1e-9),
                    setter=_attr_setter(pc, "scale"),
                    # Le Bail / Pawley では抽出強度がスケールを含むので、動かすと縮退して
                    # スケール → 0、強度 → ∞ に流れて発散する(スクロース 11-BM で確認)
                    locked=extracted,
                    description=_scale_description(pname, extracted),
                )
            )
            ps.add(
                Parameter(
                    f"{ppre}:md_r",
                    pc.march_dollase_r,
                    min=0.1,
                    max=10.0,
                    step=1e-3,
                    setter=_attr_setter(pc, "march_dollase_r"),
                    description=tr("{phase} の March-Dollase 配向パラメータ r", phase=pname),
                )
            )
            size_desc = tr("{phase} の結晶子サイズ(0 で広がりなし)", phase=pname)
            if pc.size_axial_um is not None:
                size_desc += tr("。一軸モデルでは軸に垂直な方向")
            ps.add(
                Parameter(
                    f"{ppre}:size",
                    pc.size_um if pc.size_um is not None else 0.0,
                    min=0.0,
                    max=100.0,
                    step=1e-3,
                    setter=_size_setter(pc),
                    unit="μm",
                    description=size_desc,
                )
            )
            ps.add(
                Parameter(
                    f"{ppre}:ext",
                    pc.extinction,
                    min=0.0,
                    max=1e5,
                    step=1e-2,
                    setter=_attr_setter(pc, "extinction"),
                    description=tr(
                        "{phase} の Sabine 消衰係数(GSAS-II の Extinction と同じ単位)", phase=pname
                    ),
                )
            )
            if pc.size_axial_um is not None:
                ps.add(
                    Parameter(
                        f"{ppre}:size_ax",
                        float(pc.size_axial_um),
                        min=1e-3,
                        max=100.0,
                        step=1e-3,
                        setter=_size_axial_setter(pc),
                        unit="μm",
                        description=tr(
                            "{phase} の結晶子サイズ(軸 {axis} 方向)",
                            phase=pname,
                            axis=pc.size_axis,
                        ),
                    )
                )
            ps.add(
                Parameter(
                    f"{ppre}:strain",
                    pc.strain_e6,
                    min=0.0,
                    max=1e5,
                    step=1.0,
                    setter=_attr_setter(pc, "strain_e6"),
                    unit="×1e-6",
                    description=tr(
                        "{phase} の微小歪み(等方。Stephens を使うときは無視)", phase=pname
                    ),
                )
            )
            if pc.stephens is not None:
                sc = stephens_constraint(self.phases[pname].structure.spacegroup, pc.stephens)
                pc.stephens[:] = sc.symmetrized
                for k, mono in enumerate(MONOMIALS):
                    par = Parameter(
                        f"{ppre}:{monomial_name(mono)}",
                        float(pc.stephens[k]),
                        min=-1e12,
                        max=1e12,
                        step=max(1e-3 * abs(float(pc.stephens[k])), 1e-3),
                        setter=_item_setter(pc.stephens, k),
                        description=tr(
                            "{phase} の Stephens 異方的歪み {term}",
                            phase=pname,
                            term=monomial_name(mono),
                        ),
                    )
                    if k in sc.fixed:
                        par.locked = True
                    ps.add(par)
                for j, rel in sc.dependent.items():
                    ps.tie(
                        f"{ppre}:{monomial_name(MONOMIALS[j])}",
                        [f"{ppre}:{monomial_name(MONOMIALS[k])}" for k in rel.pivots],
                        rel.coeffs,
                        rel.offset,
                    )
            if pc.sh_order > 0:
                pc.structure = self.phases[pname].structure
                basis = pc.texture_basis()
                n_sh = basis_size(basis)
                if pc.sh_coefficients is not None and len(pc.sh_coefficients) != n_sh:
                    # 空間群や次数を変えた後は基底の数が変わる。黙って捨てずに記録する
                    # (DeepSeek レビュー 2026-10-17 #1)
                    self.log.append(
                        tr(
                            "{target}: 球面調和関数の係数の数({n_old})が今の"
                            "対称性の基底の数({n_new})と合わないので、"
                            "選択配向の係数を 0 に戻しました",
                            target=ppre,
                            n_old=len(pc.sh_coefficients),
                            n_new=n_sh,
                        )
                    )
                    pc.sh_coefficients = None
                if pc.sh_coefficients is None:
                    pc.sh_coefficients = np.zeros(n_sh)
                for k, nm in enumerate(coefficient_names(basis)):
                    ell = nm[2:].split("_")[0]
                    ps.add(
                        Parameter(
                            f"{ppre}:{nm}",
                            float(pc.sh_coefficients[k]),
                            min=-10.0,
                            max=10.0,
                            step=1e-3,
                            setter=_item_setter(pc.sh_coefficients, k),
                            description=tr(
                                "{phase} の集合組織(球面調和関数 l = {ell})", phase=pname, ell=ell
                            ),
                        )
                    )

    def _build_pdf_params(self, ps: ParameterSet, i: int, g: PDFEntry) -> None:
        pre = f"g{i}"
        ps.add(
            Parameter(
                f"{pre}:pdf:scale",
                g.scale,
                min=0.0,
                step=max(1e-3 * abs(g.scale), 1e-6),
                setter=_attr_setter(g, "scale"),
                description=tr("PDF データセットのスケール因子"),
            )
        )
        ps.add(
            Parameter(
                f"{pre}:pdf:qdamp",
                g.qdamp,
                min=0.0,
                max=1.0,
                step=1e-4,
                setter=_attr_setter(g, "qdamp"),
                unit="Å⁻¹",
                description=tr("装置分解能による G(r) の減衰 Q_damp"),
            )
        )
        ps.add(
            Parameter(
                f"{pre}:pdf:qbroad",
                g.qbroad,
                min=0.0,
                max=1.0,
                step=1e-4,
                setter=_attr_setter(g, "qbroad"),
                unit="Å⁻¹",
                description=tr("装置分解能によるピーク幅の広がり Q_broad"),
            )
        )
        for pname, pp in g.phases.items():
            ppre = f"{pre}:{pname}"
            spec: list[tuple[str, str, float, float, float, str, str]] = [
                ("scale", "scale", 1e-3, 0.0, 1e6, "",
                 tr("{phase} の PDF スケール因子(pscale)", phase=pname)),
                ("delta1", "delta1", 1e-3, 0.0, 10.0, "Å",
                 tr("{phase} の相関運動補正 δ1 (1/r)", phase=pname)),
                ("delta2", "delta2", 1e-3, 0.0, 50.0, "Å²",
                 tr("{phase} の相関運動補正 δ2 (1/r²)", phase=pname)),
                ("sratio", "sratio", 1e-3, 0.1, 2.0, "",
                 tr("{phase} の近距離ピーク幅比(r < rcut)", phase=pname)),
                ("spdiameter", "spdiameter", 1e-2, 0.0, 1e4, "Å",
                 tr("{phase} の粒子直径(0=バルク)", phase=pname)),
            ]  # fmt: skip
            for nm, attr, step, lo, hi, unit, desc in spec:
                ps.add(
                    Parameter(
                        f"{ppre}:{nm}",
                        float(getattr(pp, attr)),
                        step=step,
                        min=lo,
                        max=hi,
                        setter=_attr_setter(pp, attr),
                        unit=unit,
                        description=desc,
                    )
                )

    def vary(self, *patterns: str) -> list[str]:
        names = self.params.vary(*patterns)
        self._start_size_from_zero(names)
        return names

    def fix(self, *patterns: str) -> list[str]:
        return self.params.fix(*patterns)

    def _start_size_from_zero(self, names: Iterable[str] | None = None) -> list[str]:
        """動かす結晶子サイズ h{i}:相:size が 0(= 広がりなし)なら SIZE_START_UM から始める。

        0 は「無限大」の意味で、そこから前進差分を取ると 1 歩目が 1 nm の結晶子になり、
        0.0001 μm に潰れたまま success=True で終わる(レビュー 2026-10-17 #5)。GUI の表で
        チェックを入れた場合も拾えるように `refine` の最初でも呼ぶ。直した名前を返す。

        PDF の粒子直径 g{i}:相:spdiameter も同じ(0 = バルク。0 の隣は「直径 0 の粒子」で全範囲の
        G(r) が 0 になる)。フィット範囲の上限 r_max の SPDIAMETER_START_FACTOR 倍から始める
        """
        out: list[str] = []
        for p in self._named(names):
            if not p.is_free or p.value > 0.0:
                continue
            parts = p.name.split(":")
            if len(parts) != 3 or parts[1] not in self.phases:
                continue
            if parts[2] == "size":
                p.value = SIZE_START_UM
                p.apply()
                out.append(p.name)
                self.log.append(
                    tr(
                        "{name} は 0(広がりなし)から動かせないので {start:g} μm から始めます",
                        name=p.name,
                        start=SIZE_START_UM,
                    )
                )
            elif parts[2] == "spdiameter" and parts[0][:1] == "g" and parts[0][1:].isdigit():
                i = int(parts[0][1:])
                if i >= len(self.pdf_datasets):
                    continue
                start = SPDIAMETER_START_FACTOR * float(self.pdf_datasets[i].r_max)
                p.value = min(max(start, p.min), p.max)
                p.apply()
                out.append(p.name)
                self.log.append(
                    tr(
                        "{name} は 0(バルク)から動かせないので {start:g} Å"
                        "(フィット範囲の上限の {factor:g} 倍)から始めます",
                        name=p.name,
                        start=p.value,
                        factor=SPDIAMETER_START_FACTOR,
                    )
                )
        return out

    def fix_all(self) -> None:
        self.params.fix_all()

    # ------------------------------------------------------------------
    # 値の保存と復元(初期値に戻す、精密化前に戻す)
    # ------------------------------------------------------------------
    def _named(self, names: Iterable[str] | None) -> list[Parameter]:
        if names is None:
            return list(self.params)
        return [self.params[n] for n in names if n in self.params]

    def mark_initial(self, names: Iterable[str] | None = None) -> None:
        """今の値を初期値として覚える(names が None なら全部)。"""
        for p in self._named(names):
            p.initial = p.value

    def snapshot(self) -> dict[str, float]:
        """全パラメータの現在値(名前 → 値)。`restore` で戻せる。"""
        return {p.name: p.value for p in self.params}

    def restore(self, values: dict[str, float]) -> list[str]:
        """値を戻す(名前が一致し、拘束されていないものだけ)。esd と直近の精密化結果は消す。

        Le Bail / Pawley の抽出強度はそのまま(次の精密化で更新される)。戻した名前を返す。
        """
        names: list[str] = []
        for p in self.params:
            if p.name in values and p.tie is None:
                p.value = float(values[p.name])
                p.esd = None
                names.append(p.name)
        self.params.evaluate_ties()
        # 戻した量に従属する量(立方晶の b, c、特殊位置の y = x など)の esd も消す。値は主に
        # 追従して変わるのに、前の精密化の esd だけ残っていた(レビュー 2026-12-12 C-26)
        restored = set(names)
        for p in self.params:
            if p.tie is not None and restored.intersection(p.tie.masters):
                p.esd = None
        self.params.apply_all()
        self.invalidate_results()
        if names:
            self.last_fit = None
        return names

    def reset_to_initial(self, names: Iterable[str] | None = None) -> list[str]:
        """初期値(`Parameter.initial`)に戻す。names が None なら全部。戻した名前を返す。"""
        values = {p.name: p.initial for p in self._named(names) if p.initial is not None}
        return self.restore(values)

    def drop_added_constraints(self, names: Iterable[str] | None = None) -> list[str]:
        """あとから足した拘束と、`Parameter.limit` で狭めた上下限を外す。外した名前を返す。

        モデルから決まる拘束(格子の対称性、特殊位置、混合サイトの占有率)は残す。標準手順は
        軽原子の U_iso を拘束で共通にして「0 以上」に限る。GUI には拘束を外す操作が無いので、
        「すべて初期値に戻す」のあとも共通のまま残り、読み込んだときの状態に戻せなかった
        (レビュー 2026-12-16 の対応中に確認)。値は変えないので、続けて `reset_to_initial` を呼ぶ。
        """
        fresh = self._fresh_parameters()
        dropped: list[str] = []
        for p in self._named(names):
            if p.name not in fresh:
                continue
            fp = fresh[p.name]
            changed = False
            if p.tie is not None and fp.tie is None:
                self.params.untie(p.name)
                changed = True
            if p.min_limit is not None or p.max_limit is not None:
                p.min, p.max, p.min_limit, p.max_limit = fp.min, fp.max, None, None
                changed = True
            if changed:
                dropped.append(p.name)
        if dropped:
            self.last_fit = None
            self.invalidate_results()
        return dropped

    def tie(
        self,
        name: str,
        masters: str | Iterable[str],
        coeffs: float | Iterable[float] = 1.0,
        offset: float = 0.0,
        *,
        auto: bool = False,
    ) -> None:
        """name を主パラメータに線形拘束する(従属側の値は主から決まる値になる)。

        auto は標準の手順が自分で付ける拘束の印(`Tie.auto`)。スクリプトから付ける拘束には付けない。

        決まった値はすぐモデルに書き込み、直近の計算パターンは捨てる(以前は表の値だけが変わり、
        モデルは次に何かが `apply_all` するまで古い値のままで、Rwp も古かった。レビュー
        2026-12-12 RC-6)。name に従属している量(立方晶の a を拘束したときの b, c)も一緒に
        決め直す。拘束する前の精密化の記録と、値の変わった量の esd は今のモデルのものではないので
        捨てる(拘束した後も `diagnostics()` が「ゼロ点と試料変位のどちらかを固定してください」と
        言い続け、拘束した量に前の esd が残った。レビュー 2026-12-16 RA-4 / RA-5)。
        """
        before = self.snapshot()
        self.params.tie(name, masters, coeffs, offset, auto=auto)
        self.params.evaluate_ties()
        self.params.apply_all()
        for p in self.params:
            if p.tie is not None and p.value != before[p.name]:
                p.esd = None
        self.params[name].esd = None
        self.invalidate_results()
        self.last_fit = None

    # ------------------------------------------------------------------
    # 計算
    # ------------------------------------------------------------------
    def _contributions_for(self, i: int, h: HistogramEntry) -> list[PhaseContribution]:
        out = []
        for pname, pc in h.contributions.items():
            ph = self.phases[pname]
            ph.sync()
            pc.structure = ph.structure
            if ph.uses_f2_table:
                if i not in ph.f2_tables:
                    self._init_f2_table(pname, i)
                pc.f2_table = ph.f2_tables[i]
            else:
                pc.f2_table = None
            out.append(pc)
        return out

    def calculate(self, hist: int = 0, *, pawley: bool = True, peaks: bool = True) -> PatternResult:
        """パターンを計算する。Pawley 相があれば反射強度を線形最小二乗で解いて反映する。

        peaks が偽なら、反射ごとの寄与の配列を作らない(計算値は同じ)。数値微分の列のように、
        計算値だけを使ってすぐ捨てる計算のためのもの。Pawley の相があるヒストグラム(強度を解くのに
        寄与が要る)と TOF では、peaks が偽でも寄与を作る。
        """
        h = self.histograms[hist]
        has_pawley = any(self.phases[n].pawley for n in h.contributions)
        res = self._calculate_raw(hist, h, peaks=peaks or has_pawley)
        if pawley and has_pawley:
            self._pawley_solve(hist, h, res)
        h.result = res
        return res

    def _calculate_raw(self, hist: int, h: HistogramEntry, *, peaks: bool = True) -> PatternResult:
        """Pawley の線形解を含まない素のパターン計算(CW / TOF で分岐)。"""
        if isinstance(h.instrument, TOFInstrument):
            return calculate_pattern_tof(
                h.data.x,
                self._contributions_for(hist, h),
                h.instrument,
                h.background_total,
                d_min=h.effective_d_min(),
                d_max=h.effective_d_max(),
                anomalous=h.anomalous,
                scattering_override=h.scattering_overrides(),
                sample=h.sample,
            )
        return calculate_pattern(
            h.data.x,
            self._contributions_for(hist, h),
            h.instrument,
            h.sample,
            h.background_total,
            d_min=h.effective_d_min(),
            d_max=h.effective_d_max(),
            kalpha2_mode=h.kalpha2_mode,
            fcj_method=h.fcj_method,
            anomalous=h.anomalous,
            scattering_override=h.scattering_overrides(),
            store_peaks=peaks,
        )

    def phase_pattern(self, hist: int, phase: str) -> FloatArray:
        """ヒストグラム hist での相 phase だけの Bragg 強度(背景・他の相を含まない)。

        格子定数の初期値の走査で、動かない相を各点で計算し直さないために使う
        (`kaisetsu.refine.cell_scan`)。Pawley の相の強度は解き直さないので、呼び出し側で除く。
        """
        h = self.histograms[hist]
        if phase not in h.contributions:
            return np.zeros(len(h.data.x), dtype=np.float64)
        contribs = [
            pc
            for name, pc in zip(h.contributions, self._contributions_for(hist, h), strict=True)
            if name == phase
        ]
        if isinstance(h.instrument, TOFInstrument):
            res = calculate_pattern_tof(
                h.data.x,
                contribs,
                h.instrument,
                None,
                d_min=h.effective_d_min(),
                d_max=h.effective_d_max(),
                anomalous=h.anomalous,
                scattering_override=h.scattering_overrides(),
                sample=h.sample,
            )
        else:
            res = calculate_pattern(
                h.data.x,
                contribs,
                h.instrument,
                h.sample,
                None,
                d_min=h.effective_d_min(),
                d_max=h.effective_d_max(),
                kalpha2_mode=h.kalpha2_mode,
                fcj_method=h.fcj_method,
                anomalous=h.anomalous,
                scattering_override=h.scattering_overrides(),
                store_peaks=False,
            )
        return np.asarray(res.y_bragg, dtype=np.float64)

    def _pawley_solve(self, i: int, h: HistogramEntry, res: PatternResult) -> None:
        """Pawley 相の反射強度を解き、f2_tables と計算パターンを更新する。

        Pawley 相が複数あれば、全相の反射を 1 つの線形最小二乗で同時に解く。相ごとに他の相を
        固定して順に解くと、位置の近いピークを先の相が取り切ってしまい、相の順序で解が変わる
        (Ni と格子定数が 0.1% 違う相を合成した例で 1 回目の Rwp が 7% と 14%。レビュー
        2026-12-12 C-09)。1 相だけなら従来と同じ解。
        """
        names = list(h.contributions)
        idx = [k for k, n in enumerate(names) if self.phases[n].pawley]
        if not idx:
            return
        assert h.data.weight is not None
        h.ensure_model_weights(res.y_calc)
        mask = h.mask()
        y_fixed = res.y_calc.copy()
        for k in idx:
            y_fixed = y_fixed - res.y_phases[k]
        windows: list[tuple[int, int]] = []
        profiles: list[FloatArray] = []
        shapes: list[FloatArray] = []
        split: list[float] = []
        # 中心がフィット範囲の外の反射は解かず、今の強度のまま裾だけ固定して含める。裾しか見えない
        # 反射の強度は決まらず、範囲の端のすぐ外で |F|² が中央値の 10⁶ 倍まで暴走して、後で
        # Le Bail に切り替えると Rwp が 4 万 % になった(Le Bail の更新と同じ扱い。
        # レビュー 2026-12-12 GD)
        outside_tails = np.zeros(len(res.x))
        insides: list[npt.NDArray[np.bool_]] = []
        for k in idx:
            tbl = res.peaks[k]
            inside = reflections_inside(h.data.x, tbl.two_theta, h.range_mask())
            insides.append(inside)
            windows.extend(tbl.windows())
            for (i0, i1), c, it, ok in zip(
                tbl.windows(), tbl.contributions, tbl.intensity_total, inside, strict=True
            ):
                shape = c / it if it > 0 and len(c) else np.zeros(0)
                shapes.append(shape)
                profiles.append(shape if ok else np.zeros(0))
                if not ok and len(c):
                    outside_tails[i0:i1] += c
            split.extend(float(v) for v in tbl.intensity_total)
        # 強度も最小二乗と同じ重みで解く(重みを計算値から作るデータで、ここだけ観測からの重みの
        # ままだと、弱い反射の強度が小さく出る)
        sol = solve_pawley(
            h.data.y, h.fit_weights(), y_fixed + outside_tails, windows, profiles, mask=mask,
            compute_sigma=False, split_weights=np.asarray(split, dtype=np.float64),
        )  # fmt: skip
        y_calc = y_fixed
        pos = 0
        for k, inside in zip(idx, insides, strict=True):
            ph = self.phases[names[k]]
            tbl = res.peaks[k]
            n = len(tbl.hkl)
            a = np.where(
                inside, np.asarray(sol.intensity[pos : pos + n], dtype=np.float64),
                tbl.intensity_total,
            )  # fmt: skip
            profs = shapes[pos : pos + n]
            sig = np.where(inside, np.asarray(sol.sigma[pos : pos + n], dtype=np.float64), np.inf)
            pos += n
            y_phase = np.zeros(len(res.x))
            for (i0, i1), p, ak in zip(tbl.windows(), profs, a, strict=True):
                if len(p):
                    y_phase[i0:i1] += ak * p
            table = ph.f2_tables.setdefault(i, {})
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(tbl.intensity_total > 0, a / tbl.intensity_total, 1.0)
            new_f2 = tbl.f2 * ratio
            # 0 と解けた反射を表に 0 のまま残すと、次の計算で強度 0 → 窓もプロファイルも作られず、
            # 線形最小二乗の列が無くなって二度と強度をもらえない(除外領域を解いた後や、格子定数が
            # ずれていた段階で 0 になった反射。レビュー 2026-12-12 C-08)。パターンに影響しない
            # 下限を置いて列を残す(Le Bail の更新の下限と同じ考え方)
            top = max(float(new_f2.max()) if n else 0.0, float(tbl.f2.max()) if n else 0.0)
            floor = PAWLEY_F2_FLOOR * top
            for hk, f2 in zip(tbl.hkl, new_f2, strict=True):
                table[(int(hk[0]), int(hk[1]), int(hk[2]))] = max(float(f2), floor)
            # 計算パターンを解いた強度で置き換える(表はこの比で更新済み)
            res.y_phases[k] = y_phase
            y_calc = y_calc + y_phase
            tbl.intensity_total = a
            tbl.f2 = new_f2
            tbl.contributions = [p * ak if len(p) else p for p, ak in zip(profs, a, strict=True)]
            tbl.contrib_flat = None
            tbl.contrib_offsets = None
            ph.pawley_solutions[i] = PawleySolution(a, sig, y_phase, sol.chi2, [])
        res.y_calc = y_calc

    def _pawley_raw(self, hist: int, phase: str) -> tuple[Any, PawleySolution]:
        """解く前の表で計算した反射の表と、その相だけを解いた解(σ と相関込み)。"""
        h = self.histograms[hist]
        res = self._calculate_raw(hist, h)
        names = list(h.contributions)
        k = names.index(phase)
        tbl = res.peaks[k]
        assert h.data.weight is not None
        h.ensure_model_weights(res.y_calc)
        mask = h.mask()
        inside = reflections_inside(h.data.x, tbl.two_theta, h.range_mask())
        profiles = [
            c / it if ok and it > 0 and len(c) else np.zeros(0)
            for c, it, ok in zip(tbl.contributions, tbl.intensity_total, inside, strict=True)
        ]
        # 中心が範囲外の反射は解かない(`_pawley_solve` と同じ)。裾は今の強度で固定に含める
        tails = np.zeros(len(res.x))
        for (i0, i1), c, ok in zip(tbl.windows(), tbl.contributions, inside, strict=True):
            if not ok and len(c):
                tails[i0:i1] += c
        sol = solve_pawley(
            h.data.y, h.fit_weights(), res.y_calc - res.y_phases[k] + tails, tbl.windows(),
            profiles, mask=mask, compute_sigma=True, split_weights=tbl.intensity_total,
        )  # fmt: skip
        sol.intensity = np.where(inside, sol.intensity, tbl.intensity_total)
        sol.sigma = np.where(inside, sol.sigma, np.inf)
        return tbl, sol

    def pawley_report(self, hist: int, phase: str) -> PawleySolution:
        """Pawley 法で解いた強度と σ(相関込み)。f2_tables を |F|² の単位に直す前の積分強度。

        他の相(Pawley 相も含む)は今の強度のまま固定して、この相だけを解く。
        """
        return self._pawley_raw(hist, phase)[1]

    def pawley_structure_factors(
        self, hist: int, phase: str
    ) -> tuple[npt.NDArray[np.int64], FloatArray, FloatArray]:
        """Pawley 法の結果を (hkl, |F|², σ(|F|²)) で返す(MEM の入力用)。

        |F|² への換算(|F|² / 積分強度)は解く前の表から取る。解いた後の表では強度 0 と解けた
        反射の比が 0/0 になり、「弱い」という観測(|F|² = 0 ± σ)を MEM に渡せなかった。
        """
        tbl, sol = self._pawley_raw(hist, phase)
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(tbl.intensity_total > 0, tbl.f2 / tbl.intensity_total, 0.0)
            sig = np.where(np.isfinite(sol.sigma) & (scale > 0), sol.sigma * scale, np.inf)
        return tbl.hkl.copy(), sol.intensity * scale, sig

    def calculate_all(self) -> list[PatternResult]:
        return [self.calculate(i) for i in range(len(self.histograms))]

    def calculate_pdf(self, dataset: int = 0) -> PDFResult:
        """PDF データセットの G(r) を現在のモデルで計算する。"""
        g = self.pdf_datasets[dataset]
        phases: list[PDFPhase] = []
        pairs: list[PairList] = []
        # 計算するのはフィット範囲の少し先まで。以前はファイルの r の終わりまで原子対を数えて
        # いて、時間とメモリがフィット範囲ではなくファイルの長さで決まった(対の数は r³ で増える。
        # CeO2 でフィットを 1〜40 Å にしたまま、ファイルが 46 Å までなら 1 回 3.3 秒・77 MB、
        # 120 Å までなら 28 秒・1.07 GB。500 Å まである公開データは計算できなかった)
        r_all = g.data.r
        r_end = min(float(r_all[-1]), g.r_max + PDF_CALC_MARGIN)
        n_use = max(int(np.searchsorted(r_all, r_end, side="right")), min(2, r_all.size))
        r_use = r_all[:n_use]
        r_pair = float(r_use[-1]) + 6.0
        for pname, pp in g.phases.items():
            ph = self.phases[pname]
            ph.sync()
            pp.structure = ph.structure
            phases.append(pp)
            pairs.append(g.pairs_for(pname, ph.structure, r_pair))
        res = calculate_pdf(
            r_use,
            phases,
            g.radiation,
            qmax=g.qmax,
            qmin=g.qmin,
            qdamp=g.qdamp,
            qbroad=g.qbroad,
            scale=g.scale,
            dr_fine=g.dr_fine,
            pairs=pairs,
            lorch=g.lorch,
        )
        if n_use < r_all.size:
            # 計算していない範囲は NaN(図と書き出しは有限の所だけを使う)
            tail = np.full(r_all.size - n_use, np.nan)
            res = PDFResult(
                r_all,
                np.concatenate([res.g_calc, tail]),
                [np.concatenate([gp, tail]) for gp in res.g_phases],
                res.pairs,
            )
        g.result = res
        return res

    def _pdf_result(self, dataset: int) -> PDFResult:
        """PDF の計算結果(前の結果がフィット範囲を覆っていれば、それを使う)。

        計算はフィット範囲の少し先までで、その先は NaN にしてある。前の結果のあとでフィット範囲を
        広げると(スクリプトで `r_max` を変えたとき)、広げた分が NaN のまま R 因子に入っていた。
        """
        g = self.pdf_datasets[dataset]
        res = g.result
        if res is None or not bool(np.all(np.isfinite(res.g_calc[g.mask()]))):
            res = self.calculate_pdf(dataset)
        return res

    #: 真なら精密化でピーク幅(Γ_G², Γ_L, TOF σ²)が負にならないよう罰則で拘束する
    #: (`kaisetsu.refine.width_check`)。既定は偽: GSAS-II と同じく負の範囲はその成分を 0 と
    #: して計算し、diagnostics で知らせる。拘束すると Rwp が悪くなることがある(PbSO4 で 9.9→14%)
    penalize_negative_widths: bool = False

    def jacobian(self, base: FloatArray | None = None, *, with_penalty: bool = False) -> FloatArray:
        """現在のパラメータでの残差ヤコビアン(半解析的)。base は直近の残差。

        with_penalty が真なら `residuals_with_penalty` に対するヤコビアン(罰則行を含む)。
        """
        from kaisetsu.refine.jacobian import project_jacobian

        fn = self.residuals_with_penalty if with_penalty else self.residuals

        def widths() -> FloatArray:
            """残差の、データの行のすぐ後ろに並ぶ罰則の行(ピーク幅の罰則。無効なら空)。"""
            return self.width_penalty() if self.penalize_negative_widths else np.zeros(0)

        # 数値微分の列は残差しか使わないので、反射ごとの寄与を作らない計算で済ませる
        jac = project_jacobian(
            self, base, residual_fn=fn, perturbed_fn=lambda: fn(peaks=False), penalty_fn=widths
        )
        if with_penalty and self.restraints:
            # 解析列(背景・スケール・構造パラメータ)はデータの行しか埋めない。ソフト拘束の行は
            # 座標と格子定数に依存するので、拘束の残差だけを微分して入れ直す
            from kaisetsu.refine.restraints import restraint_jacobian

            jac[len(jac) - len(self.restraints) :, :] = restraint_jacobian(self)
        return jac

    def n_fit_points(self) -> int:
        """フィットに使われるデータ点の総数(範囲内・除外領域外・重み > 0、PDF も含む)。"""
        n = sum(int(np.count_nonzero(h.mask())) for h in self.histograms)
        n += sum(int(np.count_nonzero(g.mask())) for g in self.pdf_datasets)
        return n

    def width_penalty(self) -> FloatArray:
        """ピーク幅(Γ_G², Γ_L, TOF σ²)が負になった分の罰則残差。可行なら全部 0。"""
        from kaisetsu.refine.width_check import width_penalty

        return width_penalty(self)

    def n_penalty_rows(self) -> int:
        """残差の末尾に付ける行の数: 幅の罰則(無効なら 0)とソフト拘束。"""
        from kaisetsu.refine.width_check import n_penalty_rows

        n = n_penalty_rows(self) if self.penalize_negative_widths else 0
        return n + len(self.restraints)

    def residuals_with_penalty(self, *, peaks: bool = True) -> FloatArray:
        """残差の末尾に幅の罰則行とソフト拘束の行を付けたもの(精密化の目的関数)。

        peaks は `residuals` と同じ。
        """
        r = self.residuals(peaks=peaks)
        parts = [r]
        if self.penalize_negative_widths:
            pen = self.width_penalty()
            if pen.size:
                parts.append(pen)
        if self.restraints:
            from kaisetsu.refine.restraints import restraint_residuals

            parts.append(restraint_residuals(self))
        return np.concatenate(parts) if len(parts) > 1 else r

    # ------------------------------------------------------------------
    # 距離・結合角のソフト拘束
    # ------------------------------------------------------------------
    def add_distance_restraint(
        self,
        phase: str,
        atom1: str,
        atom2: str,
        target: float | None = None,
        sigma: float | None = None,
    ) -> Restraint:
        """サイト atom1 と、それにいちばん近い atom2 の像との距離をゆるく拘束する。

        target を省くと今の距離、sigma を省くと 0.02 Å。データが強く言えば目標から離れられる
        (値を固定する拘束ではない)。
        """
        from kaisetsu.refine.restraints import DEFAULT_DISTANCE_SIGMA, AtomRef, nearest_image

        st = self.phases[phase].structure
        a = AtomRef(atom1)
        st.site(atom1)
        b = nearest_image(st, a, atom2)
        probe = Restraint("distance", phase, (a, b), 1.0, 1.0)
        r = Restraint(
            "distance",
            phase,
            (a, b),
            probe.value(st) if target is None else float(target),
            DEFAULT_DISTANCE_SIGMA if sigma is None else float(sigma),
        )
        self.restraints.append(r)
        self.last_fit = None
        return r

    def add_angle_restraint(
        self,
        phase: str,
        atom1: str,
        vertex: str,
        atom3: str,
        target: float | None = None,
        sigma: float | None = None,
    ) -> Restraint:
        """頂点 vertex と、それにいちばん近い atom1・atom3 の像が作る角をゆるく拘束する。

        atom1 と atom3 が同じサイトなら、近い順に 2 つの像を使う。target を省くと今の角度、
        sigma を省くと 2°。
        """
        from kaisetsu.refine.restraints import DEFAULT_ANGLE_SIGMA, AtomRef, nearest_image

        st = self.phases[phase].structure
        v = AtomRef(vertex)
        st.site(vertex)
        a = nearest_image(st, v, atom1)
        c = nearest_image(st, v, atom3, skip=(a,))
        probe = Restraint("angle", phase, (a, v, c), 1.0, 1.0)
        r = Restraint(
            "angle",
            phase,
            (a, v, c),
            probe.value(st) if target is None else float(target),
            DEFAULT_ANGLE_SIGMA if sigma is None else float(sigma),
        )
        self.restraints.append(r)
        self.last_fit = None
        return r

    def restraint_report(self) -> RestraintReport:
        """拘束ごとの今の値とずれ、回折データ・拘束それぞれの残差二乗和。"""
        from kaisetsu.refine.restraints import restraint_report

        return restraint_report(self)

    def freeze_model_weights(self) -> None:
        """重みを計算値から作るヒストグラム(`HistogramEntry.model_weights`)の重みを、今の計算値で
        作り直して固定する。精密化の始めに呼ぶ。

        `hold_model_weights` が真なら、すでに固定してある重みはそのまま使う。重みを作り直すと、
        最小にする量そのものが変わる。出発の値をずらして解き直した残差二乗和を、元の解のものと
        比べるときは、同じ重みでなければ比べられない(ずらした出発の計算値から作った重みでは、
        同じ解に戻っても残差二乗和が数 % から数十 % 違った)。
        """
        for i, h in enumerate(self.histograms):
            if not h.model_weights:
                h.frozen_weight = None
            elif not (self.hold_model_weights and h.has_frozen_weight()):
                h.frozen_weight = h.weights_from_model(self.calculate(i).y_calc)

    def residuals(self, *, peaks: bool = True) -> FloatArray:
        """重み付きの残差(全ヒストグラムと PDF)。各ヒストグラムの result を今の状態にする。

        peaks が偽なら、result に反射ごとの寄与を作らない(`calculate` を参照。残差は同じ)。
        その result は微分の解析列や報告には使えないので、呼んだ側が前の result に戻すこと。
        """
        parts = []
        for i, h in enumerate(self.histograms):
            res = self.calculate(i, peaks=peaks)
            m = h.mask()
            h.ensure_model_weights(res.y_calc)  # 開いた直後の走査など、精密化の外から呼ばれたとき
            w = h.fit_weights()[m] * h.weight_factor
            parts.append(np.sqrt(w) * (h.data.y[m] - res.y_calc[m]))
        for i, g in enumerate(self.pdf_datasets):
            pres = self.calculate_pdf(i)
            m = g.mask()
            w = g.data.weight[m] * g.weight_factor
            parts.append(np.sqrt(w) * (g.data.g[m] - pres.g_calc[m]))
        if not parts:
            raise ValueError(tr("ヒストグラムも PDF データもありません"))
        return np.concatenate(parts)

    # ------------------------------------------------------------------
    # 精密化
    # ------------------------------------------------------------------
    def refine(
        self,
        max_cycles: int = 20,
        *,
        verbose: int = 0,
        progress: Callable[[int, float], None] | None = None,
        le_bail_cycles: int = 0,
        ftol: float = 1e-6,
        xtol: float = 1e-8,
        analytic_jacobian: bool = True,
    ) -> FitResult:
        """vary の立ったパラメータを最小二乗で精密化する。

        Le Bail 相があれば、最小二乗の前に分配更新を収束まで回し(`le_bail_update`)、
        最小二乗のあとにもう一度回す。le_bail_cycles > 0 ならその回数だけ繰り返し、
        0 なら Rwp の改善が LE_BAIL_AUTO_TOL 未満になるまで(最大 LE_BAIL_AUTO_CYCLES 回)
        繰り返す。終わったときの計算パターン(`HistogramEntry.result`)は更新後の強度で
        計算し直してあるので、Rwp と図は返り値の最小二乗と同じ強度を見ている。返り値の
        `FitResult.chi2` と esd は最後の最小二乗の時点の値(その後の分配更新で `rfactors()` の
        χ² とはわずかにずれる。PbSO4 の Le Bail で 37.27 と 37.16)。esd は最小二乗の
        ヤコビアンから決まるものなので、こちらは更新しない(レビュー 2026-10-18 その他)。
        analytic_jacobian が真なら、変数ごとにパターンを計算し直さずに微分を求める
        (`kaisetsu.refine.jacobian`)。Pawley 相があるときは数値微分に戻す。
        """
        if not self.histograms and not self.pdf_datasets:
            raise ValueError(tr("ヒストグラムも PDF データもありません"))
        self._start_size_from_zero()
        self.params.evaluate_ties()
        self.params.apply_all()
        n_free = len(self.params.free())
        n_data = self.n_fit_points()
        if n_free and n_data == 0:
            raise ValueError(
                tr(
                    "フィットに使えるデータ点がありません。データ範囲(x_min, x_max)と除外領域を"
                    "確認してください"
                )
            )
        if n_free > n_data:
            raise ValueError(
                tr(
                    "動かすパラメータ({n_free} 個)がデータ点({n_data} 点)より多く、"
                    "最小二乗が決まりません。データ範囲・除外領域を広げるか、"
                    "動かす量を減らしてください",
                    n_free=n_free,
                    n_data=n_data,
                )
            )
        self.freeze_model_weights()
        updating = any(ph.le_bail and ph.f2_update for ph in self.phases.values())
        auto = updating and le_bail_cycles <= 0
        n_outer = (LE_BAIL_AUTO_CYCLES if auto else max(le_bail_cycles, 1)) if updating else 1
        result: FitResult | None = None
        rwp_prev: float | None = None
        for outer in range(n_outer):
            if updating:
                # 抽出強度を今のプロファイル・背景に合わせてから動かす(構造から作った初期値や
                # 前の段階の強度のまま最小二乗を始めると、幅と背景がそれに引きずられる)。
                # 最初の周期は幅が外れていても正しい面積合わせ、以後は最小二乗と同じ重み
                self.le_bail_update(max_iter=LE_BAIL_UPDATE_MAX, weighted=outer > 0)
            if self.params.free():
                use_analytic = analytic_jacobian and not any(
                    ph.pawley for ph in self.phases.values()
                )
                n_pen = self.n_penalty_rows()
                result = refine_least_squares(
                    self.params,
                    self.residuals_with_penalty,
                    max_cycles=max_cycles,
                    verbose=verbose,
                    progress=progress,
                    ftol=ftol,
                    xtol=xtol,
                    jacobian_fn=(
                        partial(self.jacobian, with_penalty=n_pen > 0) if use_analytic else None
                    ),
                    n_penalty=n_pen,
                    # Pawley の相は残差を求めるたびに強度の表を書き換えるので、同じ点でも
                    # 計算し直す
                    reuse=(
                        None
                        if any(ph.pawley for ph in self.phases.values())
                        else _ResultKeeper(self)
                    ),
                )
            if auto:
                rwp = self.rfactors()["total"].rwp
                if rwp_prev is not None and rwp_prev - rwp < LE_BAIL_AUTO_TOL:
                    break
                rwp_prev = rwp
        if result is None:
            raise ValueError(tr("精密化するパラメータがありません(vary を立ててください)"))
        if updating:
            self.le_bail_update(max_iter=LE_BAIL_UPDATE_MAX)
            for i in range(len(self.histograms)):
                self.calculate(i)
        self.last_fit = result
        rf = self.rfactors()
        self.log.append(
            tr("精密化: {names} → {rfactors}", names=result.names, rfactors=rf["total"])
        )
        return result

    # ------------------------------------------------------------------
    # Le Bail
    # ------------------------------------------------------------------
    def start_pawley(
        self, phase: str, hist: int | None = None, from_structure: bool = True
    ) -> None:
        """相を Pawley モードにする(反射強度は残差評価のたびに線形最小二乗で決まる)。"""
        ph = self.phases[phase]
        before = (ph.pawley, ph.le_bail)
        ph.pawley = True
        ph.le_bail = False
        try:
            self._init_f2_table(phase, hist, from_structure)
        except Exception:
            # 表を作れなかったら相の扱いを元に戻す。旗だけ変わると、以後の計算のたびに表を作ろうと
            # して同じ例外で落ち続けた(レビュー 2026-12-16 GB-5)
            ph.pawley, ph.le_bail = before
            raise
        self._lock_extracted_scale(phase)
        # 強度の出どころを変えたので、直近の計算パターンは使えない(rfactors() が古い Rwp を
        # 返していた。build_parameters / restore と同じ扱い。レビュー 2026-12-12 RC-6)
        self.invalidate_results()

    def start_le_bail(
        self,
        phase: str,
        hist: int | None = None,
        from_structure: bool = True,
        update: bool = True,
    ) -> None:
        """相を Le Bail モードにし、抽出強度の初期値を作る。

        update が真なら、初期値(構造から、または一様)を分配更新で観測に合わせておく。
        スケールは固定されるので、構造の強度のままだと計算パターンの大きさが観測と
        何桁も違うことがある(切り替えた直後の図と、最初の最小二乗のため)。
        """
        ph = self.phases[phase]
        before = (ph.le_bail, ph.pawley)
        ph.le_bail = True
        ph.pawley = False
        try:
            self._init_f2_table(phase, hist, from_structure)
        except Exception:
            ph.le_bail, ph.pawley = before  # start_pawley と同じ(レビュー 2026-12-16 GB-5)
            raise
        self._lock_extracted_scale(phase)
        self.invalidate_results()
        if update and self.histograms:
            self.le_bail_update(max_iter=LE_BAIL_UPDATE_MAX, weighted=False)

    def stop_extraction(self, phase: str) -> None:
        """Le Bail / Pawley をやめて構造からの強度計算に戻す(スケールの固定も解く)。"""
        ph = self.phases[phase]
        ph.le_bail = False
        ph.pawley = False
        ph.f2_update = True
        self._lock_extracted_scale(phase)
        self.invalidate_results()

    def _lock_extracted_scale(self, phase: str) -> None:
        """相のスケール因子を、Le Bail / Pawley なら固定、そうでなければ解除する。

        強度の出どころを切り替えるたびに通るので、直近の精密化の記録もここで捨てる(切り替える前の
        モデルのもの。Le Bail で「感度が無い」とされた原子座標は、構造に戻せば効く)。
        """
        self.last_fit = None
        ph = self.phases[phase]
        extracted = ph.le_bail or ph.pawley
        for p in self.params:
            parts = p.name.split(":")
            # 粉末ヒストグラムのスケール h{i}:相:scale だけ。PDF の g{i}:相:scale は抽出強度と
            # 無関係なので固定しない(以前は名前の後ろだけで判定して PDF 側も固定していた。
            # 作り直すと外れるので状態も食い違った。レビュー 2026-12-12 C-24)
            if (
                len(parts) == 3
                and parts[1] == phase
                and parts[2] == "scale"
                and parts[0][:1] == "h"
                and parts[0][1:].isdigit()
            ):
                if extracted:
                    if not p.locked:
                        # 構造に戻したときに元の vary に戻す(以前は Le Bail / Pawley を通ると
                        # スケールの精密化のチェックが消えた。レビュー 2026-12-12 GD-小)
                        self._scale_vary_before[p.name] = p.vary
                    p.vary = False
                elif p.locked:
                    p.vary = self._scale_vary_before.pop(p.name, p.vary)
                p.locked = extracted
                p.description = _scale_description(phase, extracted)

    def _init_f2_table(
        self, phase: str, hist: int | None = None, from_structure: bool = True
    ) -> None:
        """f2_tables の初期値(構造から、または一様)を作る。"""
        ph = self.phases[phase]
        if ph.structure.modulation is not None:
            raise ValueError(
                tr(
                    "変調構造の相 {phase} では Le Bail / Pawley を使えません"
                    "(衛星反射の強度を主反射と別に持つ表がありません)",
                    phase=phase,
                )
            )
        hists = range(len(self.histograms)) if hist is None else [hist]
        for i in hists:
            h = self.histograms[i]
            if phase not in h.contributions:
                # その相を含まないヒストグラム(add_histogram(phases=...) で限った。レビュー
                # 2026-10-18 M5)
                continue
            pc = h.contributions[phase]
            ph.sync()
            from kaisetsu.reflections.hkl import generate_reflections

            refl = generate_reflections(
                ph.structure.lattice,
                ph.structure.spacegroup,
                h.effective_d_min(),
                h.effective_d_max() or math.inf,
                magnetic=h.is_neutron and ph.structure.is_magnetic,
            )
            # 範囲に反射が 1 本も無いとき(狭い範囲、格子定数や波長の取り違え)は空の表にする。
            # 以前は空の配列の max() が例外になった(レビュー 2026-12-16 GB-5)
            if from_structure and ph.structure.sites and len(refl):
                f2 = powder_structure_factor_squared(
                    ph.structure,
                    refl.hkl,
                    h.instrument.radiation,
                    anomalous=h.anomalous,
                    override=h.scattering_overrides(),
                )
                f2 = np.maximum(f2, 1e-3 * max(float(f2.max()), 1e-30))
            else:
                f2 = np.ones(len(refl))
            ph.f2_tables[i] = {
                (int(hk[0]), int(hk[1]), int(hk[2])): float(val)
                for hk, val in zip(refl.hkl, f2, strict=True)
            }
            pc.f2_table = ph.f2_tables[i]
            pc.f2_default = float(np.mean(f2)) if len(f2) else 1.0

    def le_bail_update(
        self, *, max_iter: int = 1, tol: float = LE_BAIL_UPDATE_TOL, weighted: bool = True
    ) -> int:
        """Rietveld 分配で "観測" 強度を求め、Le Bail 相の |F|^2 を更新する。

        Le Bail (1988) の反復: 今の強度で計算した各反射の寄与の比で観測の正味強度を分け、
        それを新しい強度にする。孤立した反射は 1 回で決まり、重なった反射はモデルの比から
        幾何級数的に近づく。max_iter > 1 なら、全相・全ヒストグラムで Σ|ΔF²| / ΣF² が tol
        未満になるまで繰り返す。返り値は回した回数。

        分配にはフィット範囲(x_min, x_max、除外領域、重み 0 の点)の点だけを使う。weighted が
        真なら点ごとの観測/計算比を最小二乗と同じ重み(w c²、w は `HistogramEntry.fit_weights`)で
        平均する(`partition_intensities` の weights)。孤立した反射では重み付き最小二乗の
        スケールと同じになり、プロファイルや背景の最小二乗と同じ解に落ち着く。Rietveld の分配
        (面積合わせ、weighted=False)はピーク形が合わないデータで「強度が面積に合わせて下がる →
        最小二乗が背景を上げて裾を埋める → 強度がさらに下がる」の循環で発散する(COD 1508532、
        放射光、幅 0.02°: 5 周で Rwp 6.6 → 12.6%)。
        一方、幅が大きく外れているとき(表を作った直後)は面積合わせの方が強度の初期値として
        正しいので、`start_le_bail` と `refine` の最初の周期は weighted=False で回す(PbSO4 20–60° で
        幅 W だけの初期値から全部動かすと、重み付きだけでは負の X, Y の極小に落ちて Rwp 19%、
        面積合わせから始めると 8.7%)。
        中心が範囲の外にある反射(x_max + マージンまでの反射、除外領域の中の反射)は裾しか
        データに掛からず、分配で決めると意味の無い値に暴走するので、範囲内の反射の |F|² の
        中央値にする(`kaisetsu.refine.rfactors.reflections_inside`)。
        """
        n_done = 0
        for _ in range(max(max_iter, 1)):
            change = 0.0
            weight = 0.0
            for i, h in enumerate(self.histograms):
                res = self.calculate(i)
                mask = h.mask()
                for k, (pname, _pc) in enumerate(h.contributions.items()):
                    ph = self.phases[pname]
                    if not (ph.le_bail and ph.f2_update):
                        continue
                    tbl = res.peaks[k]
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
                        weights=h.fit_weights() if weighted else None,
                    )
                    table = ph.f2_tables.setdefault(i, {})
                    new: dict[tuple[int, int, int], float | None] = {}
                    outside: list[tuple[int, int, int]] = []
                    for hk, f2c, ic, io, ins in zip(
                        tbl.hkl, tbl.f2, tbl.intensity_total, i_obs, inside, strict=True
                    ):
                        key = (int(hk[0]), int(hk[1]), int(hk[2]))
                        if not ins:
                            outside.append(key)
                            continue
                        new[key] = (
                            max(float(f2c * io / ic), 0.0) if ic > 0 and np.isfinite(io) else None
                        )
                    # 0 になった反射は計算強度も 0 になり、分配で二度と強度をもらえない(格子定数の
                    # 初期値が 0.2% ずれていた CeO2 で (533) が消えた)。最大値の 1e-4 を下限にする
                    values = [v for v in new.values() if v is not None]
                    floor = 1e-4 * max(values, default=0.0)
                    for key, val in new.items():
                        table[key] = floor if val is None or val < floor else val
                    if outside:
                        typical = float(np.median(values)) if values else None
                        for key in outside:
                            if typical is not None:
                                table[key] = typical
                            else:
                                table.setdefault(key, 1.0)
                    old = np.asarray(tbl.f2, dtype=np.float64)
                    cur = np.asarray(
                        [table[(int(hk[0]), int(hk[1]), int(hk[2]))] for hk in tbl.hkl]
                    )
                    change += float(np.sum(np.abs(cur - old)[inside]))
                    weight += float(np.sum(cur[inside]))
            n_done += 1
            if weight <= 0 or change <= tol * weight:
                break
        # 最後の更新は表を書き換えた後に計算し直していないので、残っている計算パターンは 1 つ前の
        # 強度のもの。捨てておけば次の rfactors() / 図が今の表で計算し直す(レビュー 2026-12-12 RC-6)
        self.invalidate_results()
        return n_done

    # ------------------------------------------------------------------
    # 結果
    # ------------------------------------------------------------------
    def rfactors(self, *, observed_weights: bool = False) -> dict[str, RFactors]:
        """ヒストグラムごと(名前)・PDF ごと(g0, g1, …)・全体("total")の R 因子。

        observed_weights が真なら、重みを計算値から作るヒストグラム(`HistogramEntry.model_weights`)
        でも、観測のカウントからの重みで計算する。重みの違う別の精密化の Rwp と比べるときに使う
        (重みが違う Rwp どうしは、同じ計算パターンでも値が違う)。

        R_exp と χ² の自由度は、ヒストグラムごとの値でもプロジェクト全体の変数の数で引く
        (FullProf の多パターン精密化と同じ約束。複数ヒストグラムではヒストグラムごとの χ² が
        少し小さめに出る。Rwp は自由度を含まないので影響しない)。ヒストグラムごとの値には
        `weight_factor`(ヒストグラム間の相対重み)を掛けない(そのデータ単独の統計として読める
        ように)。"total" だけが重み付きで、最小二乗が最小化している量と同じ。
        変数の数には、直近の精密化でデータに感度が無かったもの(`FitResult.insensitive`。最小二乗が
        動かさなかった変数)を数えない(最小二乗の χ² と同じ自由度。レビュー 2026-12-16 RA-8)。
        """
        insensitive = set(self.last_fit.insensitive) if self.last_fit is not None else set()
        n_par = sum(1 for p in self.params.free() if p.name not in insensitive)
        out: dict[str, RFactors] = {}
        all_o: list[FloatArray] = []
        all_c: list[FloatArray] = []
        all_w: list[FloatArray] = []
        all_b: list[FloatArray] = []
        for i, h in enumerate(self.histograms):
            res = h.result if h.result is not None else self.calculate(i)
            m = h.mask()
            # 重みを計算値から作るヒストグラムでは、この計算パターンから作った重みで見る
            # (最小二乗が収束した所では、最小二乗の重みと同じになる)
            assert h.data.weight is not None
            w_h = (h.data.weight if observed_weights else h.report_weights(res))[m]
            out[h.name] = powder_rfactors(
                h.data.y[m], res.y_calc[m], w_h, n_par, res.y_background[m]
            )
            all_o.append(h.data.y[m])
            all_c.append(res.y_calc[m])
            all_w.append(w_h * h.weight_factor)
            all_b.append(res.y_background[m])
        for i, g in enumerate(self.pdf_datasets):
            pres = self._pdf_result(i)
            m = g.mask()
            out[f"g{i}"] = powder_rfactors(g.data.g[m], pres.g_calc[m], g.data.weight[m], n_par)
            all_o.append(g.data.g[m])
            all_c.append(pres.g_calc[m])
            all_w.append(g.data.weight[m] * g.weight_factor)
            all_b.append(np.zeros(int(np.count_nonzero(m))))
        if not all_o:
            return out
        out["total"] = powder_rfactors(
            np.concatenate(all_o),
            np.concatenate(all_c),
            np.concatenate(all_w),
            n_par,
            # PDF だけなら背景は無いので、背景差引の R 因子は出さない(0 の背景を渡すと
            # 「背景差引」が Rp と同じ値で表示されていた。Gemini のレビュー 2026-12-13)
            np.concatenate(all_b) if self.histograms else None,
        )
        return out

    def reflection_report(self, hist: int = 0, phase: str | None = None) -> ReflectionReport:
        h = self.histograms[hist]
        res = self.calculate(hist)
        names = list(h.contributions)
        pname = phase or names[0]
        k = names.index(pname)
        tbl = res.peaks[k]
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
        with np.errstate(divide="ignore", invalid="ignore"):
            f2_obs = np.where(tbl.intensity_total > 0, tbl.f2 * i_obs / tbl.intensity_total, 0.0)
        # R 因子は観測できた反射だけで集計する。反射は x_max + 余白(d_min_margin_deg)まで作るので、
        # 窓がデータに届かない反射は I_calc = 0・F²_obs = 0 のまま |F_calc| だけが R_F の分子に入り
        # (Ni、Cu Kα1、20〜75° の完全に合ったデータで R_F = 36%)、中心が範囲外・除外領域の反射は
        # I_obs = I_calc として分母だけを増やして R_Bragg を薄めていた(レビュー 2026-12-12 C-01)
        # 中心部の点がすべて重み 0(計数 0 など)の反射も、分配が計算値をそのまま返すので外す
        # (レビュー 2026-12-16 RA-7)
        usable = reflections_with_points(
            res.y_calc, res.y_background, tbl.windows(), tbl.contributions, mask=mask
        )
        observed = np.asarray(inside & (tbl.intensity_total > 0) & usable, dtype=bool)
        # Le Bail / Pawley の相の |F|² は観測から抽出した表そのもので、「観測」はその表を強度比で
        # 伸び縮みさせたもの。構造モデルが無いのに小さな R_F が出て、構造の一致度と読めてしまう
        # ので出さない(NaN。表示は「—」。レビュー 2026-12-16 RA-10)
        extracted = self.phases[pname].uses_f2_table
        return ReflectionReport(
            hkl=tbl.hkl,
            d=tbl.d,
            two_theta=tbl.two_theta,
            multiplicity=tbl.multiplicity,
            f2_calc=tbl.f2,
            f2_obs=f2_obs,
            i_calc=tbl.intensity_total,
            i_obs=i_obs,
            fwhm=tbl.fwhm,
            r_bragg=bragg_rfactor(i_obs[observed], tbl.intensity_total[observed]),
            r_f=(
                float("nan") if extracted else structure_rfactor(f2_obs[observed], tbl.f2[observed])
            ),
            observed=observed,
            satellite=tbl.satellite,
        )

    def canonical(self, phase: str, hkl: npt.ArrayLike) -> npt.NDArray[np.int64]:
        return canonical_hkl(self.phases[phase].structure.spacegroup, hkl)

    def _isotope_notes(self) -> list[str]:
        """中性子のヒストグラムで、吸収の強い元素を天然の組成のまま計算しているときの注意。

        天然の B・Li・Cd・Sm・Eu・Gd・Dy は中性子をよく吸収するので、中性子の試料はふつう
        同位体で作る(中性子用の LaB6 標準は ¹¹B)。気付かずに天然の散乱長で計算すると強度が
        合わず、U が負に流れる(Echidna の LaB6: R_Bragg 5.1%、U(B) −0.005 Å²)。
        案内するのは同位体の表で選べる B・Li・Cd・Gd(`STRONG_ABSORBERS`)だけ。
        """
        from kaisetsu.crystal.atoms import normalize_species, split_species
        from kaisetsu.scattering.neutron import STRONG_ABSORBERS, isotopes_of

        notes: list[str] = []
        for i, h in enumerate(self.histograms):
            if not h.is_neutron:
                continue
            # Le Bail / Pawley の相は構造(元素)を強度に使わないので除く
            elements = {
                split_species(normalize_species(site.species))[0]
                for name in h.contributions
                if not self.phases[name].uses_f2_table
                for site in self.phases[name].structure.sites
            }
            overridden = set(h.scattering_override or {})
            for el in sorted(elements):
                if el in STRONG_ABSORBERS and el not in h.isotopes and el not in overridden:
                    choices = tr("・").join(isotopes_of(el))
                    hint = tr("({choices} が選べます)", choices=choices) if choices else ""
                    notes.append(
                        tr(
                            "h{hist}: {element} を天然の組成の散乱長で計算しています。"
                            "天然の {element} は中性子をよく吸収するので、中性子の試料はふつう"
                            "同位体で作ります(中性子用の LaB6 標準は ¹¹B)。同位体の試料なら"
                            "「データ → 中性子の同位体」で選んでください{hint}",
                            hist=i,
                            element=el,
                            hint=hint,
                        )
                    )
        return notes

    def _cell_drift_notes(self) -> list[str]:
        """格子定数の長さが読み込み時の値(CIF など)から CELL_DRIFT_WARN 以上動いた相の注意。

        実際の試料の格子定数は文献値から数 % 以内に収まる(固溶体の Bi2Te3 → Sb2Te3 でも a は
        2.8%、熱膨張は 1000 K で 1% 程度)。それより大きく動いたのは、相の選び間違いか、ピークが
        太く強度が自由な Le Bail で格子定数が流れたとき(Fe3O4@MoS2/MoO3 のナノ複合体で 3 相とも
        約 10% 縮み、Rwp 3.3% のまま注意が出なかった。実データでの確認 2026-12-12)。
        """
        notes: list[str] = []
        for name in self.phases:
            moved: list[str] = []
            for axis in ("a", "b", "c"):
                key = f"{name}:cell:{axis}"
                if key not in self.params:
                    continue
                p = self.params[key]
                if p.tie is not None or p.initial is None or p.initial <= 0.0:
                    continue
                rel = p.value / p.initial - 1.0
                if abs(rel) >= CELL_DRIFT_WARN:
                    moved.append(f"{axis}: {p.initial:.4f} → {p.value:.4f} Å, {100 * rel:+.1f}%")
            if moved:
                notes.append(
                    tr(
                        "相 {phase} の格子定数が読み込み時の値から大きく動きました"
                        "({changes})。実際の試料では文献値から数 % 以内に収まります。"
                        "相の選び間違い(別の相・組成)か、ピークが太いデータで格子定数が流れた"
                        "可能性があります。格子定数を CIF の値に戻し、固定したまま強度と幅を"
                        "合わせてから動かしてみてください",
                        phase=name,
                        changes=tr("、").join(moved),
                    )
                )
        return notes

    def _pdf_notes(self) -> list[str]:
        """PDF のフィットの注意: δ2 が最近接距離の 2 乗を超えた、Rw が大きい。

        相関運動の補正は σ² → σ²(1 − δ1/r − δ2/r²) で、δ2 が最近接距離の 2 乗を超えると最近接の
        ピークの幅が 0 になり、それ以上 δ2 を上げても計算は変わらない。スケールや Q_damp と
        相関して流れた値で、止まる所が無い(Pt ナノ粒子で Q_damp と粒子径を両方動かした例:
        δ2 = 11.4 Å²、最近接距離の 2 乗は 7.7 Å²)。PDFgui の解答の δ2 は最近接距離の 2 乗の
        0.3〜0.8 倍(Ni 1.7 / 6.2、Pt 3.6 / 7.7、CdSe 5.7 / 6.9)。
        """
        notes: list[str] = []
        if not self.pdf_datasets or not any(p.esd for p in self.params):
            return notes
        rf = self.rfactors()
        for i, g in enumerate(self.pdf_datasets):
            pres = self._pdf_result(i)
            for (pname, pp), pl in zip(g.phases.items(), pres.pairs, strict=False):
                near = pl.distance[pl.distance > 0.5]
                if pp.delta2 <= 0.0 or near.size == 0:
                    continue
                limit = float(near.min()) ** 2
                if pp.delta2 >= limit:
                    notes.append(
                        tr(
                            "g{index}:{phase}: δ2 = {delta2:.2f} Å² が、最近接距離の 2 乗"
                            "({limit:.2f} Å²)を超えています。最近接のピークの幅が 0 になっていて、"
                            "これ以上 δ2 を上げても計算は変わりません。スケール・Q_damp・変位"
                            "パラメータと相関して流れた値です。δ2 を小さい値(1〜3 Å²)に戻して"
                            "固定するか、動かしている量を減らしてください",
                            index=i,
                            phase=pname,
                            delta2=pp.delta2,
                            limit=limit,
                        )
                    )
            r = rf.get(f"g{i}")
            if r is not None and r.rwp > PDF_RW_POOR:
                notes.append(
                    tr(
                        "g{index}: Rw が {rw:.0f}% と大きく、計算が観測と合っていません。相が"
                        "足りているか、相の割合(相ごとのスケール)、Q_max と Q_damp"
                        "(「PDF データの条件」)、フィット範囲を確かめてください",
                        index=i,
                        rw=100 * r.rwp,
                    )
                )
        return notes

    def _bond_drift_notes(self) -> list[str]:
        """短い結合の長さが、読み込み時の構造から BOND_DRIFT_WARN 以上変わった相の注意。

        重い原子の隣の軽い原子(リン酸塩・硫酸塩・ケイ酸塩の酸素など)は、X 線の粉末データ
        だけでは位置が決まりにくく、Rwp が良いまま多面体が歪むことがある。人はこういうとき距離を
        拘束する。
        """
        hint = (
            tr("(重い原子の隣の軽い原子は、X 線では位置が決まりにくい)")
            if any(not h.is_neutron for h in self.histograms)
            else ""
        )
        notes: list[str] = []
        for name, changes in self._bond_drift().items():
            notes.append(
                tr(
                    "相 {phase} の短い結合の長さが、読み込み時の構造から大きく変わりました"
                    "({changes})。PO4 や SO4 のような強い結合の長さは、化合物が変わっても"
                    "ほとんど変わりません。回折データがその原子の位置を決められていない"
                    "可能性があります{hint}。「精密化 → 距離・結合角をゆるく拘束する」で、"
                    "結合の長さを拘束できます",
                    phase=name,
                    changes=tr("、").join(text for text, _a, _b in changes[:4]),
                    hint=hint,
                )
            )
        return notes

    def _bond_drift(self) -> dict[str, list[tuple[str, str, str]]]:
        """相 → 読み込み時から BOND_DRIFT_WARN 以上変わった短い結合(変化の大きい順)。

        1 つの結合は (文, サイト A のラベル, サイト B のラベル)。読み込み時の座標と格子定数
        (`Parameter.initial`)で作った構造で BOND_CHECK_MAX より短い結合を拾い、同じ原子の組の
        今の距離と比べる。水素を含む結合は見ない(X 線では位置が決まらないのが普通)。
        """
        found: dict[str, list[tuple[str, str, str]]] = {}
        ps = self.params
        for name, entry in self.phases.items():
            st = entry.structure
            if entry.le_bail or not 2 <= len(st.sites) <= BOND_CHECK_MAX_SITES:
                continue
            start = st.copy()
            moved = False
            for site in start.sites:
                pos = np.array(site.position, dtype=np.float64)
                for i, axis in enumerate("xyz"):
                    key = f"{name}:{site.label}:{axis}"
                    if key in ps and ps[key].initial is not None:
                        initial = float(ps[key].initial)  # type: ignore[arg-type]
                        moved = moved or abs(initial - pos[i]) > 1.0e-7
                        pos[i] = initial
                site.position = pos
            if not moved:
                continue
            cell = {}
            for key in ("a", "b", "c", "alpha", "beta", "gamma"):
                q = ps[f"{name}:cell:{key}"] if f"{name}:cell:{key}" in ps else None
                value = q.initial if q is not None and q.initial is not None else None
                cell[key] = float(value) if value else float(getattr(st.lattice, key))
            try:
                start.lattice = Lattice(**cell)
            except ValueError:
                continue
            g = st.lattice.metric_tensor
            changes: list[tuple[float, str, str, str]] = []
            seen: set[tuple[frozenset[str], int]] = set()
            for a, b, d0, _count in find_distances(start, BOND_CHECK_MAX):
                elements = {re.sub(r"[^A-Za-z]", "", st.site(x.label).species) for x in (a, b)}
                if elements & {"H", "D", "T"}:
                    continue
                pair = (frozenset((a.label, b.label)), round(1000 * d0))
                if pair in seen:
                    continue  # A から B と B から A の両方が出る
                seen.add(pair)
                d = b.position(st) - a.position(st)
                d1 = math.sqrt(max(float(d @ g @ d), 0.0))
                if abs(d1 - d0) >= BOND_DRIFT_WARN:
                    text = f"{a.label}–{b.label}: {d0:.2f} → {d1:.2f} Å"
                    changes.append((abs(d1 - d0), text, a.label, b.label))
            if changes:
                changes.sort(reverse=True)
                found[name] = [(text, a, b) for _delta, text, a, b in changes]
        return found

    def reach_report(self) -> list[str]:
        """このデータでどこまで決まったかの報告(先頭が全体の結論、続いて相ごとの内訳)。

        粉末回折のデータが決められる量は、データの質と試料で変わる。相の割合と格子定数までしか
        決まらないデータで原子座標や変位パラメータを報告すると、値はあり得ない所に流れる
        (docs/validation/analogue_start.md 7〜8 節)。どこまでを結果として読んでよいかを、
        サイトごとの標準不確かさと値、標準手順の点検(`Recipe._structure_check`)の記録から言う。

        サイトごとの分類:

        - 決まった: 動かしていて、標準不確かさが点検の基準(座標 0.05 Å、変位パラメータ
          0.005 Å²)以内
        - あり得ない値: 変位パラメータが負・下限か上限に張り付いている・
          STRUCTURE_CHECK_U_MAX を超える。
          座標は、そのサイトの短い結合の長さが読み込み時から大きく変わっている
          (`_bond_drift`)。標準不確かさが小さくても、モデルに無い効果を吸っている印なので
          「決まった」とは言わない(COD の粉末データ 26 件のうち 8 件で、負の変位パラメータを
          「決まりました」と報告していた。docs/validation/open_data_checks.md)
        - 決まっていない: 動かしているが、標準不確かさが基準を超えている。または、行列が
          特異な方向に入っているか、データに感度が無い(`FitResult.degenerate`、
          `insensitive`。標準不確かさは小さく出るが、値はデータから決まっていない)
        - まだ精密化していない: チェックは入っているが、標準不確かさが無い
        - 決まらなかったので固定: 点検が出発の値に戻して固定した(`undetermined`)
        - 動かしていない: 上のどれでもなく固定のまま

        格子定数は、標準不確かさが長さの REACH_CELL_COARSE を超えていれば「粗くしか
        決まっていない」と言う。相の割合は、標準不確かさの 3 倍
        (`STRUCTURE_CHECK_FRACTION_SIGMA`)より小さい相を「有るとは言い切れない」とし、
        標準不確かさが `REACH_FRACTION_COARSE` を超える相があれば「おおよその値」と言う
        (ヒストグラムが 2 本以上あるときは、どの 1 本でもそうなる相だけ)。「有るとは
        言い切れない」は、その相が無いという意味ではない。量の少ない相は、入っていても計数が
        足りなければこうなる。刻みがピークの半値幅より粗いとき(`_sampling_notes`)も、相の割合は
        「おおよその値」と言う。先頭の結論は、格子定数の状態(決まった・粗い・動かしていない・
        戻して固定した)と相の割合の状態に合わせて言う。強い反射の強度が合っていないとき、
        χ² が大きいときは但し書きを付ける。粉末回折のヒストグラムが無い、または精密化して
        いなければ空を返す。
        """
        from kaisetsu.refine.lsq import displacement_cell_correlations, position_correlations
        from kaisetsu.refine.recipe import (
            STRUCTURE_CHECK_FRACTION_SIGMA,
            STRUCTURE_CHECK_POSITION_ESD,
            STRUCTURE_CHECK_U_ESD,
            STRUCTURE_CHECK_U_MAX,
        )
        from kaisetsu.refine.residual import find_residual_features

        if not self.histograms or not self.phases or not any(p.esd for p in self.params):
            return []
        ps = self.params
        sep = tr("、")
        coord_tails = ("x", "y", "z")
        adp_tails = ("uiso", "u11", "u22", "u33")
        # 行列が特異な方向に入っている変数と、データに感度の無い変数。最小二乗は特異な方向を
        # 捨てて解くので、標準不確かさは小さく(感度の無い変数では 0 に)出る。値はデータから
        # 決まっていない(範囲内の反射が 1 本だけのルチル: O の x = 0.3706 ± 0.0006、
        # 本当の値は 0.305)
        unresolved: set[str] = set()
        if self.last_fit is not None:
            unresolved.update(self.last_fit.insensitive)
            for group in self.last_fit.degenerate:
                unresolved.update(group)

        def status(q: Parameter, limit: float, scale: float, adp: bool) -> str | None:
            """パラメータ 1 つの分類(対称性で動かせないものは None)。"""
            if q.locked:
                return None
            if q.tie is not None:
                master = q.tie.masters[0] if q.tie.masters else ""
                return status(ps[master], limit, scale, adp) if master in ps else None
            if not q.is_free:
                return "reverted" if q.name in self.undetermined else "fixed"
            if q.esd is None:
                return "pending"  # チェックを入れただけで、まだ精密化していない
            if q.name in unresolved:
                return "open"
            esd = q.esd * scale
            if not adp:
                return "open" if esd > limit else "determined"
            at_bound = q.value <= q.min + 1e-9 or q.value >= q.max - 1e-9
            if q.value < 0.0 or at_bound or q.value > STRUCTURE_CHECK_U_MAX:
                return "implausible"
            return "open" if esd > limit else "determined"

        order = ("implausible", "open", "pending", "reverted", "determined", "fixed")
        drifted = self._bond_drift()
        body: list[str] = []
        totals = {"determined": 0, "reverted": 0, "open": 0, "implausible": 0}
        #: 格子定数の状態(相のどれか 1 つでも当てはまれば真)。先頭の結論はこれで言い分ける
        cell_state = {"determined": False, "coarse": False, "open": False, "reverted": False}
        odd_adp = False
        for name, entry in self.phases.items():
            lines: list[str] = []
            cell = [ps[k] for k in (f"{name}:cell:{a}" for a in "abc") if k in ps]
            free_cell = [q for q in cell if q.is_free and q.esd is not None and q.value]
            if free_cell and any(q.name in unresolved for q in free_cell):
                cell_state["open"] = True
                lines.append(tr("格子定数: 動かしていますが決まっていません"))
            elif free_cell:
                worst = max((q.esd or 0.0) / abs(q.value) for q in free_cell)
                if worst > REACH_CELL_COARSE:
                    cell_state["coarse"] = True
                    lines.append(
                        tr(
                            "格子定数: 粗くしか決まっていません(標準不確かさは長さの "
                            "{percent:.2g}%)",
                            percent=100 * worst,
                        )
                    )
                else:
                    cell_state["determined"] = True
                    lines.append(
                        tr(
                            "格子定数: 決まりました(標準不確かさは長さの {percent:.2g}% 以内)",
                            percent=100 * worst,
                        )
                    )
            elif any(q.name in self.undetermined and not q.is_free for q in cell):
                cell_state["reverted"] = True
                lines.append(tr("格子定数: 決まらなかったので出発の値に固定しました"))
            elif cell:
                lines.append(tr("格子定数: 動かしていません"))
            if not entry.le_bail and entry.structure.sites:
                lat = entry.structure.lattice
                length = {"x": lat.a, "y": lat.b, "z": lat.c}
                broken = {label for _text, a, b in drifted.get(name, []) for label in (a, b)}
                for title, tails, limit, adp in (
                    (tr("原子座標"), coord_tails, STRUCTURE_CHECK_POSITION_ESD, False),
                    (tr("変位パラメータ"), adp_tails, STRUCTURE_CHECK_U_ESD, True),
                ):
                    groups: dict[str, list[str]] = {k: [] for k in order}
                    for site in entry.structure.sites:
                        found = [
                            s
                            for tail in tails
                            if (key := f"{name}:{site.label}:{tail}") in ps
                            and (s := status(ps[key], limit, length.get(tail, 1.0), adp))
                            is not None
                        ]
                        if not found:
                            continue
                        kind = min(found, key=order.index)
                        if not adp and kind == "determined" and site.label in broken:
                            kind = "implausible"
                        groups[kind].append(site.label)
                    odd = (
                        tr("あり得ない値になっています({sites})")
                        if adp
                        else tr("結合の長さが大きく変わっています({sites})")
                    )
                    parts = [
                        text.format(sites=sep.join(groups[key]))
                        for key, text in (
                            ("determined", tr("決まりました({sites})")),
                            ("implausible", odd),
                            ("reverted", tr("決まらなかったので出発の値に固定しました({sites})")),
                            ("open", tr("動かしていますが決まっていません({sites})")),
                            (
                                "pending",
                                tr("チェックを入れましたが、まだ精密化していません({sites})"),
                            ),
                            ("fixed", tr("動かしていません({sites})")),
                        )
                        if groups[key]
                    ]
                    if parts:
                        lines.append(tr("{title}: {text}", title=title, text=tr("。").join(parts)))
                    odd_adp = odd_adp or (adp and bool(groups["implausible"]))
                    for key in totals:
                        totals[key] += len(groups[key])
            if lines:
                body.append(tr("相 {name}", name=name))
                body.extend("  " + line for line in lines)
        # 割合が標準不確かさの 3 倍(`STRUCTURE_CHECK_FRACTION_SIGMA`。構造の点検と同じ。
        # 以前はここだけ 2 倍だった)に満たない相。ヒストグラムが 2 本以上あるときは、どれか 1 本で
        # はっきり決まっていれば言わない(低角の 1 本で 2.28 ± 0.07 wt% の相を、弱い高角の 1 本の
        # 2.16 ± 8.01 wt% で「言い切れない」としていた)。言うときは、いちばん決まっている値で言う
        #
        # 割合の標準不確かさが大きい相(`REACH_FRACTION_COARSE`)は、有ることは確かでも、割合は
        # おおよその値でしかない。以前は相が 2 つ以上あれば先頭の結論がいつも「相の割合」まで
        # 決まったと言い、76.5 ± 9.4 wt%(秤量値 94.8 wt%)にもそう言っていた。こちらも、どれか
        # 1 本で細かく決まっていれば言わない
        several = False
        present: set[str] = set()
        faint: dict[str, tuple[float, float]] = {}
        fine: set[str] = set()
        rough: dict[str, tuple[float, float]] = {}
        for i in range(len(self.histograms)):
            fractions = self.phase_fractions(i)
            if len(fractions) < 2:
                continue
            several = True
            for pname, (w, e) in fractions.items():
                if e is None:
                    continue
                if w >= STRUCTURE_CHECK_FRACTION_SIGMA * e:
                    present.add(pname)
                elif pname not in faint or w * faint[pname][1] > faint[pname][0] * e:
                    faint[pname] = (w, e)
                if e <= REACH_FRACTION_COARSE:
                    fine.add(pname)
                elif pname not in rough or e < rough[pname][1]:
                    rough[pname] = (w, e)
        faint = {n: v for n, v in faint.items() if n not in present}
        rough = {n: v for n, v in rough.items() if n not in fine}
        for pname, (w, e) in faint.items():
            body.append(
                tr(
                    "相 {name} の割合は {w:.2f} ± {e:.2f} wt% で、このデータからは"
                    "有るとは言い切れません",
                    name=pname,
                    w=100 * w,
                    e=100 * e,
                )
            )
        listed = [
            tr("{name} {w:.1f} ± {e:.1f} wt%", name=n, w=100 * w, e=100 * e)
            for n, (w, e) in rough.items()
            if n not in faint
        ]
        if listed:
            body.append(
                tr(
                    "相の割合はおおよその値です(標準不確かさが {limit:g} wt% より大きい相: "
                    "{phases})",
                    limit=100 * REACH_FRACTION_COARSE,
                    phases=sep.join(listed),
                )
            )
        if odd_adp:
            body.append(
                tr(
                    "負の変位パラメータ、下限に張り付いた値、大きすぎる値({limit:g} Å² 超)は、"
                    "モデルに無い効果(吸収、表面粗さ、選択配向、占有率の違い、足りない相)を"
                    "吸っている印です。その値は結果として読まないでください",
                    limit=STRUCTURE_CHECK_U_MAX,
                )
            )
        free = {p.name for p in ps.free()}
        if any(z in free and d in free for z, d, _c in position_correlations(self.last_fit)):
            body.append(
                tr(
                    "ゼロ点と試料変位を区別できていないので、格子定数の絶対値には"
                    "標準不確かさより大きな不確かさがあります"
                )
            )
        elif cell_state["determined"]:
            # 格子定数の標準不確かさは、基準の値との差や、出発の値を変えた 2 回の解の差より小さい
            # (Rowles の定量データで、基準から標準不確かさの 3 倍以内に入るのは 7 割。
            # docs/validation/rowles_qpa.md 7 節)。Rietveld 法の標準不確かさは系統的なずれを含まない
            # (Bérar & Lelann (1991), J. Appl. Cryst. 24, 1–5)。値を膨らませず、意味を言う
            body.append(
                tr(
                    "格子定数の標準不確かさは、このモデルの中での計数のばらつきの分だけです。"
                    "ゼロ点や試料変位、ピークの形の選び方によるずれは含まないので、ほかの測定や"
                    "文献の値と比べるときの差は、これより大きくなります"
                )
            )
        if any(
            d in free and c in free for d, c, _r in displacement_cell_correlations(self.last_fit)
        ):
            body.append(
                tr(
                    "試料変位と格子定数を区別できていません(2θ の範囲が狭いか、低角だけの"
                    "データ)。試料変位を固定すると、格子定数が決まります"
                )
            )
        if not body:
            return []
        # 先頭の結論は、格子定数の状態を見て言う。動かしていない・戻して固定した・特異で決まって
        # いない格子定数を「決まりました」と言わない
        # 相の割合は、標準不確かさの大きい相があるとき、刻みが粗くてピークに点が乗らないときは
        # 「おおよその値」と言う
        sampling, sparse = self._sampling_notes()
        approx = bool(rough) or sparse
        if several:
            if cell_state["determined"]:
                upto = (
                    tr("格子定数と、相の割合のおおよその値") if approx else tr("相の割合と格子定数")
                )
            elif cell_state["coarse"]:
                upto = (
                    tr("相の割合と格子定数の、どちらもおおよその値")
                    if approx
                    else tr("相の割合と格子定数のおおよその値")
                )
            else:
                upto = tr("相の割合のおおよその値") if approx else tr("相の割合")
        elif cell_state["determined"]:
            upto = tr("格子定数の値")
        elif cell_state["coarse"]:
            upto = tr("格子定数のおおよその値")
        else:
            upto = ""
        unreadable = totals["open"] or totals["implausible"]
        if not upto:
            # 相が 1 つで、格子定数が決まっていない。格子定数のことを先に言う
            if cell_state["reverted"]:
                lead = tr("格子定数は、このデータでは決まらなかったので、出発の値に固定しました")
            elif cell_state["open"]:
                lead = tr("格子定数は、動かしていますが決まっていません")
            else:
                lead = tr("格子定数は動かしていません")
            if totals["determined"] and (unreadable or totals["reverted"]):
                rest = tr(
                    "構造のパラメータは一部だけ決まりました(下の内訳で「決まりました」以外の"
                    "ものは、結果として読まないでください)"
                )
            elif unreadable:
                rest = tr("原子座標と変位パラメータの値は、結果として読まないでください")
            elif totals["reverted"]:
                rest = tr("原子座標と変位パラメータは決まらないので、出発の値のままです")
            elif totals["determined"]:
                rest = tr("動かした構造のパラメータは決まりました")
            else:
                rest = tr("構造のパラメータは動かしていません")
            head = tr("{lead}。{rest}", lead=lead, rest=rest)
        elif unreadable and totals["determined"]:
            head = tr(
                "このデータで決まったのは、{upto}と、構造のパラメータの一部です"
                "(下の内訳で「決まりました」以外のものは、結果として読まないでください)",
                upto=upto,
            )
        elif unreadable:
            head = tr(
                "このデータで決まるのは、{upto}までです(原子座標と変位パラメータの値は、"
                "結果として読まないでください)",
                upto=upto,
            )
        elif totals["reverted"] and totals["determined"]:
            head = tr(
                "このデータで決まったのは、{upto}と、構造のパラメータの一部です"
                "(決まらなかったものは出発の値のままです)",
                upto=upto,
            )
        elif totals["reverted"]:
            head = tr(
                "このデータで決まるのは、{upto}までです(原子座標と変位パラメータは"
                "決まらないので、出発の値のままです)",
                upto=upto,
            )
        elif totals["determined"]:
            head = tr("このデータで、{upto}と、動かした構造のパラメータまで決まりました", upto=upto)
        else:
            head = tr(
                "このデータで、{upto}が決まりました(構造のパラメータは動かしていません)", upto=upto
            )
        strong: list[str] = []
        for i in range(len(self.histograms)):
            feats = find_residual_features(self, i)
            strong += [
                f"{p.position:.1f}{feats.unit}"
                for p in feats.misfit
                if not p.line and p.height >= REACH_MISFIT_FRACTION * feats.net_max
            ]
        if strong:
            body.insert(
                0,
                tr(
                    "強い反射の強度が合っていません({positions})。選択配向などが残っていると、"
                    "相の割合と変位パラメータは偏ります。「精密化 → じっくり自動探索」で、"
                    "選択配向などの補正を試せます",
                    positions=sep.join(strong[:4]),
                ),
            )
        body[0:0] = sampling
        rf = self.rfactors().get("total")
        if rf is not None and rf.chi2 > REACH_CHI2_CAUTION and rf.rwp > REACH_RWP_CAUTION:
            # 判定は標準不確かさだけで決めている。合っていないフィットでは標準不確かさが小さく
            # 出るので、そのまま「決まりました」と言うと誤解を招く(Kα2 のあるデータを Kα2 なしで
            # 合わせた例: Rwp 26.6%、χ² 22.6 で「決まりました」)
            caution = tr(
                "計算が観測とよく合っていません(Rwp {rwp:.1f}%、χ² {chi2:.1f})。標準不確かさは"
                "実際より小さく出るので、下の「決まりました」は、モデルが合っていることを前提に"
                "した目安です",
                rwp=100 * rf.rwp,
                chi2=rf.chi2,
            )
            return [head, caution, *body]
        return [head, *body]

    def points_per_fwhm(self, hist: int = 0) -> tuple[float, float, float] | None:
        """強い反射の半値幅のあいだに入るデータ点の数と、その半値幅・刻み [deg]。

        定波長のヒストグラムだけ(TOF、反射の無いパターンは None)。半値幅は、計算パターンの強い
        反射(各相の最大の 10% 以上)の中央値。刻みは、フィットに使う点の間隔の中央値。
        """
        h = self.histograms[hist]
        if h.is_tof:
            return None
        res = h.result
        if res is None or len(res.x) != len(h.data.x):
            res = self.calculate(hist)
        strong = [
            pk.fwhm[pk.intensity_total >= 0.1 * pk.intensity_total.max()]
            for pk in res.peaks
            if len(pk.intensity_total) and pk.intensity_total.max() > 0
        ]
        x = h.data.x[h.mask()]
        if not strong or len(x) < 3:
            return None
        widths = np.concatenate(strong)
        widths = widths[np.isfinite(widths) & (widths > 0)]
        step = float(np.median(np.diff(x)))
        if not len(widths) or step <= 0.0:
            return None
        fwhm = float(np.median(widths))
        return fwhm / step, fwhm, step

    def _sampling_notes(self) -> tuple[list[str], bool]:
        """刻みがピークの幅に比べて粗いヒストグラムの注意と、ピークに点が乗らないほど粗いかどうか。

        半値幅のあいだの点が `SAMPLING_POINTS_COARSE` より少ないと、ピークの幅と形はデータから
        細かくは決まらない。`SAMPLING_POINTS_SPARSE` より少ないと、ピークの頂上に点が乗るか
        どうかになり、強度の見積もりが「どの角度に点があるか」で変わる。細かく測ったパターンから
        点を間引いた Rowles のデータでは、刻みが半値幅の 2 倍を超えると、相の割合が計数によらず
        同じ向きに 1〜2 wt% ずれ、間引く位置を変えるとずれ方が変わった
        (docs/validation/rowles_qpa.md 8 節)。
        """
        notes: list[str] = []
        sparse = False
        for i in range(len(self.histograms)):
            found = self.points_per_fwhm(i)
            if found is None:
                continue
            n, fwhm, step = found
            if n < SAMPLING_POINTS_SPARSE:
                sparse = True
                notes.append(
                    tr(
                        "h{index}: 刻み({step:.3g}°)がピークの半値幅(約 {fwhm:.2g}°)より粗く、"
                        "ピークの頂上に点が乗るとは限りません。ピークの形はこのデータからは"
                        "決まらず、相の割合・変位パラメータは、どの角度に点があるかで変わります。"
                        "値は目安として読んでください",
                        index=i,
                        step=step,
                        fwhm=fwhm,
                    )
                )
            elif n < SAMPLING_POINTS_COARSE:
                notes.append(
                    tr(
                        "h{index}: 刻み({step:.3g}°)がピークの半値幅(約 {fwhm:.2g}°)に近く、"
                        "半値幅のあいだに点が {n:.1f} 個しかありません。ピークの幅と形は細かくは"
                        "決まりません",
                        index=i,
                        step=step,
                        fwhm=fwhm,
                        n=n,
                    )
                )
        return notes, sparse

    def diagnostics(self) -> list[str]:
        """精密化結果の簡単な点検。初心者向けの注意点を日本語で返す(問題が無ければ空)。

        直近の精密化が評価回数の上限で止まって収束していなければ、その注意を先頭に入れる
        (結果の要約、CLI、Le Bail 一括処理の warnings にまとめて出すため。レビュー 2026-10-17)。
        """
        from kaisetsu.refine.lsq import (
            convergence_note,
            displacement_cell_correlations,
            position_correlations,
        )

        notes: list[str] = []
        # 呼び出し側が「注意:」を付けて出すので、文頭の接頭辞は付けない
        unconverged = convergence_note(self.last_fit, prefix=False)
        if unconverged:
            notes.append(unconverged)
        if self.restraints:
            try:
                large = self.restraint_report().large
            except ValueError as exc:  # 相やサイトを消したあとに残った拘束
                notes.append(str(exc))
                large = []
            for row in large:
                notes.append(
                    tr(
                        "ソフト拘束 {name} が目標から {deviation:.1f}σ ずれています"
                        "(今の値 {value}、目標 {target} ± {sigma})。回折データがこの拘束と"
                        "合わないか、目標値が違います",
                        name=row.restraint.label(),
                        deviation=abs(row.deviation),
                        value=f"{row.value:.4g}",
                        target=f"{row.restraint.target:.4g}",
                        sigma=f"{row.restraint.sigma:g}",
                    )
                )
        for i, g in enumerate(self.pdf_datasets):
            if 0.0 < g.qmax < PDF_LOW_QMAX:
                # 終端効果の扱いは PDFgui / PDFfit2 と同じ(帯域制限 → Q_damp)にしてあるが、Q_max が
                # 低いと真のパラメータでも Rw で 3〜6% ずれ、格子定数が数百 ppm、U が 1 割以上偏る
                # (Ni、Q_max 7.5〜8.4。12 で約 2%、17 以上で 1% 未満。レビュー 2026-12-12 PM-4)
                notes.append(
                    tr(
                        "g{index}: Q_max が {qmax:.1f} Å⁻¹ と低いので、終端効果(打ち切りのさざ波)の"
                        "影響で格子定数が数百 ppm、変位パラメータが 1 割ほど偏ることがあります。"
                        "PDF には Mo・Ag 線源(Q_max 15〜20 Å⁻¹)か放射光のデータを使ってください",
                        index=i,
                        qmax=g.qmax,
                    )
                )
        notes.extend(self._pdf_notes())
        notes.extend(self._sampling_notes()[0])
        notes.extend(self._cell_drift_notes())
        notes.extend(self._bond_drift_notes())
        notes.extend(self._isotope_notes())
        still_free = {p.name for p in self.params.free()}
        for z, d, c in position_correlations(self.last_fit):
            if z not in still_free or d not in still_free:
                # 精密化の後で片方を固定した(この注意に従った)なら、もう言わない
                # (レビュー 2026-12-16 RA-4)
                continue
            notes.append(
                tr(
                    "{zero} と {displacement} の相関が {rho:+.3f} と強く、ゼロ点と試料変位は"
                    "区別できていません(2θ 範囲が狭いか反射が少ない)。格子定数の esd が膨らむ"
                    "ので、どちらかを固定してください(平板なら試料変位を残し、標準試料で校正した"
                    "ゼロ点があればその値に固定)。",
                    zero=z,
                    displacement=d,
                    rho=c,
                )
            )
        stuck = [
            item
            for item in displacement_cell_correlations(self.last_fit)
            if item[0] in still_free and item[1] in still_free
        ]
        if stuck:
            disp_name, cell_name, rho = stuck[0]
            notes.append(
                tr(
                    "{displacement} と {cell} の相関が {rho:+.3f} と強く、試料変位と格子定数を"
                    "区別できていません(2θ の範囲が狭いか、低角だけのデータ)。格子定数が"
                    "流れるので、試料変位を 0 に固定して、ゼロ点だけを動かしてください",
                    displacement=disp_name,
                    cell=cell_name,
                    rho=rho,
                )
            )
        ps = self.params
        for p in ps.free():
            parts = p.name.split(":")
            if (
                len(parts) == 3
                and parts[2] == "size"
                and parts[1] in self.phases
                and 0.0 < p.value < SIZE_COLLAPSE_UM
            ):
                notes.append(
                    tr(
                        "{name} が {size:.2f} nm まで小さくなりました。結晶子サイズでは"
                        "説明できない幅のずれ(U, V, W, X, Y の初期値、装置の幅)を疑ってください。",
                        name=p.name,
                        size=1000 * p.value,
                    )
                )
        adp_tags = ("uiso", "u11", "u22", "u33")
        for p in ps:
            tail = p.name.rsplit(":", 1)[-1]
            # 表示の桁(小数 4 桁)で 0 に見える負(−0.00003 など)は知らせない。「−0.0000 Å² が負です」
            # と出て、付属のガーネット(中性子)の Al / Fe 混合サイトで初心者を惑わせていた
            if tail in adp_tags and p.value < -5e-5:
                notes.append(
                    tr(
                        "{name} が負({value:.4f} Å²)です。平板試料(Bragg-Brentano)なら"
                        "表面粗さ(sample:rough_a)を、キャピラリなら吸収 μR を動かして"
                        "みてください。背景が高すぎる、偏光係数が合っていないときにも起こります。",
                        name=p.name,
                        value=p.value,
                    )
                )
            elif tail in adp_tags and p.value > 0.1:
                notes.append(
                    tr(
                        "{name} が大きすぎます({value:.3f} Å²)。"
                        "そのサイトの元素や占有率、初期モデルの空間群を疑ってください。",
                        name=p.name,
                        value=p.value,
                    )
                )
        for p in ps:
            if p.tie is not None and p.name.endswith(":occ") and not -1e-6 <= p.value <= 1.0 + 1e-6:
                # 混合サイト(3 種以上)の従属側は上下限で守れない(_build_phase_params の注記)
                notes.append(
                    tr(
                        "{name} が占有率の範囲 0〜1 の外({value:.4f})です。同じ位置の他の種の"
                        "占有率が大きすぎます。和が合うように初期値を見直すか、"
                        "どれかを固定してください。",
                        name=p.name,
                        value=p.value,
                    )
                )
        notes.extend(self._uiso_outliers())
        for p in ps.free():
            if math.isfinite(p.min) and abs(p.value - p.min) <= 1e-9 * max(1.0, abs(p.min)):
                notes.append(lower_bound_note(p.name, p.min))
            elif math.isfinite(p.max) and abs(p.value - p.max) <= 1e-9 * max(1.0, abs(p.max)):
                notes.append(
                    tr(
                        "{name} が上限 {upper:g} に張り付いています。初期値を見直してください",
                        name=p.name,
                        upper=p.max,
                    )
                )
            elif p.esd is not None and p.esd > max(abs(p.value), 10 * p.step):
                notes.append(
                    tr(
                        "{name} は決まっていません(esd {esd:.3g} が値 {value:.3g} より大きい)。"
                        "他のパラメータと強く相関しているか、データに感度がありません。"
                        "固定を検討してください。",
                        name=p.name,
                        esd=p.esd,
                        value=p.value,
                    )
                )
        fit = self.last_fit
        if fit is not None:
            free_names = {p.name for p in ps.free()}
            for name in fit.insensitive:
                if name in free_names:
                    notes.append(
                        tr(
                            "{name} はデータに感度がありません(変えても計算パターンが変わらない"
                            "ので esd を出せません)。ピーク幅が負の範囲で 0 に切られているときに"
                            "起こります。固定してください。",
                            name=name,
                        )
                    )
            for group in fit.degenerate:
                if all(n in free_names for n in group):
                    text = tr(
                        "{names} はこのデータでは組み合わせでしか決まりません"
                        "(最小二乗の行列が特異)。どれか 1 つを固定してください。",
                        names=", ".join(group),
                    )
                    hint = self._polar_origin_hint(group)
                    notes.append(f"{text} {hint}" if hint else text)
        from kaisetsu.refine.width_check import width_violations

        for v in width_violations(self):
            notes.append(v.message())
        if self.histograms and self.phases and fit is not None:
            from kaisetsu.refine.residual import find_residual_features

            for i, h in enumerate(self.histograms):
                if h.result is None:
                    continue
                try:
                    notes.extend(find_residual_features(self, i).notes())
                except (ValueError, IndexError):  # 診断なので失敗しても止めない
                    pass
        if self.histograms and self.phases:
            rf = self.rfactors()["total"]
            if rf.chi2 > 10.0 and not self.pdf_datasets:
                notes.append(
                    tr(
                        "χ² = {chi2:.1f} と大きめです。計数が多いデータでは普通ですが、"
                        "差のプロットに系統的な残差があれば、ピーク形状(U, V, W, X, Y)・"
                        "背景の項数・未同定のピーク(別の相)を確認してください。",
                        chi2=rf.chi2,
                    )
                )
        return notes

    def _uiso_outliers(self) -> list[str]:
        """同じ相の他のサイトに比べて U_iso が目立って大きいサイト(構造モデルの誤りのサイン)。

        R 因子が良くても、空間群が違うと特定のサイトの変位パラメータが異常に大きくなる
        (相見, 電気化学 94, 264 (2026): PbNiO3 を Pnma で解くと Ni の B 1.4 Å²、O 3.9 Å²、
        Pbn21 なら正常)。最小の U_iso の 4 倍を超え、かつ 0.03 Å²(B ≈ 2.4 Å²)より大きい
        サイトを知らせる。軽原子の U が重原子の 2〜3 倍になるのは普通なので 4 倍にしている。
        """
        notes: list[str] = []
        for name in self.phases:
            vals = {
                p.name: p.value
                for p in self.params
                if p.name.startswith(f"{name}:") and p.name.endswith(":uiso") and p.value > 1e-6
            }
            if len(vals) < 2:
                continue
            lo = min(vals.values())
            for pname, v in vals.items():
                if v > 4.0 * lo and v > 0.03:
                    notes.append(
                        tr(
                            "{name} = {value:.3f} Å²(B ≈ {b:.1f} Å²)は同じ相の"
                            "他のサイト(最小 {lowest:.3f} Å²)より目立って大きいです。"
                            "R 因子が良くても、初期モデルの空間群が違う、サイトの元素や占有率が"
                            "違う可能性があります(変位パラメータの異常は構造モデルの誤りの"
                            "サインです)。",
                            name=pname,
                            value=v,
                            b=8 * math.pi**2 * v,
                            lowest=lo,
                        )
                    )
        return notes

    def phase_fractions(self, hist: int = 0) -> dict[str, tuple[float, float | None]]:
        """ヒストグラム hist での各相の重量分率と標準不確かさ(相の名前 → (W, σ_W))。

        W_p = S_p M_p / Σ_j S_j M_j(Hill & Howard, J. Appl. Cryst. 20, 467 (1987) の
        W_p ∝ S_p (ZMV)_p を、スケール因子が 1/V を陽に含むこのプログラムの定義に直したもの。
        M は単位胞の質量)。Le Bail / Pawley 相はスケールに意味が無いので除外する。

        相に Brindley の粒子半径が設定されていれば(X 線のみ)、微小吸収因子 τ_p で
        W_p ∝ S_p M_p / τ_p と補正する。τ_p は混合物の平均線吸収係数 μ̄ = Σ W_p μ_p に
        依存するので数回反復する(`kaisetsu.refine.fractions`)。

        σ_W は直近の精密化の共分散 C から J C Jᵀ で求める(J は重量分率の精密化変数についての
        微分)。ピークが重なる相どうしはスケール因子に負の相関があり、esd だけを二乗和で伝播すると
        小さく出る(格子定数の差 0.01 % の合成 2 相で 1.77 wt%、反復試行のばらつきは 2.49 wt%。
        docs/validation/phase_fraction_esd.md)。拘束したスケール因子と、占有率を動かした相の
        単位胞の質量も、精密化変数を通して入る。直近の精密化の記録が無いとき、その精密化で
        スケール因子も占有率も動かしていないときは σ_W を None にする(0 と区別する)。
        """
        h = self.histograms[hist]
        names = [n for n in h.contributions if not self.phases[n].uses_f2_table]
        scales = np.array(
            [self.params[f"h{hist}:{n}:scale"].value for n in names], dtype=np.float64
        )
        masses = np.array([self.phases[n].structure.cell_mass() for n in names], dtype=np.float64)
        micro = self._microabsorption(hist, names)
        w = weight_fractions(scales, masses, micro)
        esd = None
        if float(np.sum(w)) > 0:
            esd = self._phase_fraction_esd(hist, names, scales, masses, micro)
        return {
            n: (float(w[i]), None if esd is None else float(esd[i])) for i, n in enumerate(names)
        }

    def _microabsorption(self, hist: int, names: Sequence[str]) -> Microabsorption | None:
        """Brindley の補正に使う量。X 線で、2 相以上あり、粒子半径の入った相があるときだけ。"""
        rad = self.histograms[hist].instrument.radiation
        radii = [self.phases[n].brindley_radius_um for n in names]
        if not rad.is_xray or len(names) < 2 or not any(r > 0 for r in radii):
            return None
        structures = [self.phases[n].structure for n in names]
        return Microabsorption(
            mu=np.array(
                [st.linear_absorption_coefficient(rad.wavelength) for st in structures],
                dtype=np.float64,
            ),
            volume=np.array([st.lattice.volume for st in structures], dtype=np.float64),
            radius=np.array([r * 1.0e-4 for r in radii], dtype=np.float64),
        )

    def _polar_origin_hint(self, names: Sequence[str]) -> str:
        """組み合わせでしか決まらない変数が、極性の空間群の原点方向の座標なら、その説明。違えば空。"""
        parts = [n.split(":") for n in names]
        if len(parts) < 2 or any(len(p) != 3 or p[2] not in ("x", "y", "z") for p in parts):
            return ""
        phase, tag = parts[0][0], parts[0][2]
        if any(p[0] != phase or p[2] != tag for p in parts) or phase not in self.phases:
            return ""
        axis = "xyz".index(tag)
        if axis not in self.phases[phase].structure.spacegroup.polar_axes:
            return ""
        return tr(
            "相 {phase} は {axis} 軸の向きの原点が対称性で決まらない空間群(極性)なので、"
            "その向きの座標は原子どうしの差しか決まりません。"
            "いちばん重い原子の {tag} を固定するのがふつうです(標準の手順は自動で固定します)。",
            phase=phase,
            axis="abc"[axis],
            tag=tag,
        )

    def _build_modulation_params(self, ps: ParameterSet, ph: PhaseEntry) -> None:
        """変調構造の量: 変調ベクトル q(`相:mod:qx|qy|qz`)と、サイトの Fourier 係数。

        変位の変調は `相:サイト:xc1|yc1|zc1|xs1|ys1|zs1`(分率座標。c = 余弦、s = 正弦、数字は
        高調波の次数)、モーメントの変調は `相:サイト:mxc1|…|mzs1` [μB]。超空間群のサイト対称で
        許されない成分は固定し、従属する成分は拘束する。
        """
        st = ph.structure
        mod = st.modulation
        assert mod is not None
        pre = ph.name
        lat = st.lattice
        # q に有理数の成分(½ など)がある設定では、その成分は 0 でない値に固定される。
        # 今の q を不変点として渡す(射影すると固定の成分が消える)
        qc = constraint_from_projector(mod.allowed_q(st.spacegroup), mod.q, project_values=False)
        mod.q[:] = qc.symmetrized
        for k, axis in enumerate("xyz"):
            p = Parameter(
                f"{pre}:mod:q{axis}",
                float(mod.q[k]),
                min=-1.0,
                max=1.0,
                # 数値微分の刻み。衛星反射の位置が動く量がピーク幅よりずっと小さくなるようにする
                # (1e-4 では前進差分の誤差が 2% あった)
                step=1e-5,
                setter=_item_setter(mod.q, k),
                description=tr(
                    "{phase} の変調ベクトル q の {axis}* 成分(逆格子の単位)",
                    phase=pre,
                    axis="abc"[k],
                ),
            )
            if k in qc.fixed:
                p.locked = True
            ps.add(p)
        for j, rel in qc.dependent.items():
            ps.tie(
                f"{pre}:mod:q{'xyz'[j]}",
                [f"{pre}:mod:q{'xyz'[k]}" for k in rel.pivots],
                rel.coeffs,
                rel.offset,
            )
        lengths = np.array([lat.a, lat.b, lat.c])
        scale = np.concatenate([lengths, lengths])
        for site in st.sites:
            spre = f"{pre}:{site.label}"
            waves = (
                ("", site.displacement_cos, site.displacement_sin, False),
                ("m", site.moment_cos, site.moment_sin, True),
            )
            for prefix, cos, sin, magnetic in waves:
                if cos is None or sin is None:
                    continue
                for n in range(1, len(cos) + 1):
                    proj = wave_constraint_projector(
                        st.spacegroup, mod, site.position, n, lattice=lat, magnetic=magnetic
                    )
                    if magnetic:
                        # モーメントは結晶軸の向きの成分で持つ(射影は格子ベクトルの成分でのもの)
                        proj = (scale[:, None] * proj) / scale[None, :]
                    values = np.concatenate([cos[n - 1], sin[n - 1]])
                    wc = constraint_from_projector(proj, values)
                    # 射影の丸め誤差(1e-17 程度)を、許されない成分に残さない
                    symmetric = np.where(np.abs(wc.symmetrized) < 1e-12, 0.0, wc.symmetrized)
                    cos[n - 1] = symmetric[:3]
                    sin[n - 1] = symmetric[3:]
                    names = [f"{spre}:{prefix}{a}{f}{n}" for f in "cs" for a in "xyz"]
                    for k, name in enumerate(names):
                        row = cos[n - 1] if k < 3 else sin[n - 1]
                        p = Parameter(
                            name,
                            float(row[k % 3]),
                            min=-20.0 if magnetic else -0.5,
                            max=20.0 if magnetic else 0.5,
                            step=1e-3 if magnetic else 1e-4,
                            setter=_item_setter(row, k % 3),
                            unit="μB" if magnetic else "",
                            description=(
                                tr(
                                    "{site} の磁気モーメントの変調: {wave} の振幅、{axis} 軸の"
                                    "向きの成分(第 {n} 高調波)",
                                    site=site.label,
                                    wave="cos" if k < 3 else "sin",
                                    axis="abc"[k % 3],
                                    n=n,
                                )
                                if magnetic
                                else tr(
                                    "{site} の位置の変調: {wave} の振幅、{axis} 軸の成分"
                                    "(分率座標。第 {n} 高調波)",
                                    site=site.label,
                                    wave="cos" if k < 3 else "sin",
                                    axis="abc"[k % 3],
                                    n=n,
                                )
                            ),
                        )
                        if k in wc.fixed:
                            p.locked = True
                        ps.add(p)
                    for j, rel in wc.dependent.items():
                        ps.tie(names[j], [names[k] for k in rel.pivots], rel.coeffs, rel.offset)

    def _linear_dependence(
        self, name: str, variables: dict[str, int], _seen: frozenset[str] = frozenset()
    ) -> dict[str, float]:
        """パラメータ name を精密化変数 variables の一次式で書いたときの係数(変数名 → 係数)。

        精密化変数そのものなら 1、線形の拘束(連鎖を含む)で従属していれば主の係数をたどった値、
        固定なら空。
        """
        if name in variables:
            return {name: 1.0}
        if name not in self.params or name in _seen:
            return {}
        tie = self.params[name].tie
        if tie is None:
            return {}
        out: dict[str, float] = {}
        for master, coeff in zip(tie.masters, tie.coeffs, strict=True):
            for var, c in self._linear_dependence(master, variables, _seen | {name}).items():
                out[var] = out.get(var, 0.0) + coeff * c
        return out

    def insensitive_names(self) -> tuple[str, ...]:
        """直近の精密化でデータに感度が無く、esd が求まらなかった量(拘束で従うものも含む)。

        `FitResult.insensitive` にあるのは精密化変数だけ。それに拘束で従う量(立方晶の b, c など)の
        esd も、求まっていないのに 0 で入っている。
        """
        fit = self.last_fit
        if fit is None or not fit.insensitive:
            return ()
        insensitive = set(fit.insensitive)
        variables = {n: k for k, n in enumerate(fit.names)}
        return tuple(
            p.name
            for p in self.params
            if any(
                c != 0.0 and var in insensitive
                for var, c in self._linear_dependence(p.name, variables).items()
            )
        )

    def _phase_fraction_esd(
        self,
        hist: int,
        names: Sequence[str],
        scales: npt.NDArray[np.float64],
        masses: npt.NDArray[np.float64],
        micro: Microabsorption | None,
    ) -> npt.NDArray[np.float64] | None:
        """重量分率の標準不確かさ。直近の精密化の共分散から伝播できなければ None。"""
        fit = self.last_fit
        if fit is None:
            return None
        variables = {n: k for k, n in enumerate(fit.names)}
        cov = np.asarray(fit.covariance, dtype=np.float64)
        if cov.shape != (len(variables), len(variables)):
            return None
        # スケール因子 S_p と単位胞の質量 M_p の、精密化変数についての微分
        d_scale = np.zeros((len(names), len(variables)))
        d_mass = np.zeros((len(names), len(variables)))
        for i, pname in enumerate(names):
            for var, c in self._linear_dependence(f"h{hist}:{pname}:scale", variables).items():
                d_scale[i, variables[var]] += c
            st = self.phases[pname].structure
            by_site = [
                self._linear_dependence(f"{pname}:{site.label}:occ", variables) for site in st.sites
            ]
            if not any(by_site):
                continue
            for dep, site_mass in zip(by_site, st.site_masses(), strict=True):
                for var, c in dep.items():
                    d_mass[i, variables[var]] += float(site_mass) * c
        used = np.flatnonzero(np.any(d_scale != 0, axis=0) | np.any(d_mass != 0, axis=0))
        if used.size == 0:
            return None
        by_scale, by_mass = fraction_jacobians(scales, masses, micro)
        jac = by_scale @ d_scale[:, used] + by_mass @ d_mass[:, used]
        var = np.einsum("ij,jk,ik->i", jac, cov[np.ix_(used, used)], jac)
        if not np.all(np.isfinite(var)):
            return None
        return np.asarray(np.sqrt(np.clip(var, 0.0, None)), dtype=np.float64)

    def summary(self) -> str:
        """結果の要約(相、ヒストグラムごとの R 因子と R_Bragg / R_F、重量分率、パラメータ)。

        必ず今のモデルで計算し直した値を出す(前の計算パターンが残っていると、値を書き換えた
        直後は R 因子だけ古く、R_Bragg は新しい、という食い違った要約になった。レビュー
        2026-12-12 GM-6)。
        """
        self.invalidate_results()
        lines = [tr("プロジェクト {name}", name=self.name or tr("(無名)"))]
        for ph in self.phases.values():
            lines.append(
                tr(
                    "相 {name}: {spacegroup}, {lattice}",
                    name=ph.name,
                    spacegroup=ph.structure.spacegroup.symbol,
                    lattice=str(ph.structure.lattice),
                )
            )
            if ph.structure.is_magnetic:
                sg = ph.structure.spacegroup
                if sg.magnetic_name:
                    lines.append("  " + tr("磁気空間群 {name}", name=sg.magnetic_name))
                elif sg.has_time_reversal:
                    lines.append(
                        "  "
                        + tr(
                            "磁気空間群: 対称操作 {n} 個(時間反転を伴うもの {primed} 個)",
                            n=sg.n_operations,
                            primed=int(np.sum(sg.time_reversals < 0)),
                        )
                    )
                for label, (value, esd) in self.moment_magnitudes(ph.name).items():
                    site = ph.structure.site(label)
                    assert site.moment is not None
                    if site.has_moment_wave and not np.any(site.moment):
                        continue  # 変調だけのモーメント(下の変調の行に出す)
                    comp = ", ".join(f"{v:.3f}" for v in site.moment)
                    size = f"{value:.3f}" if esd is None else f"{value:.3f} ± {esd:.3f}"
                    form = resolve_magnetic_ion(site.magnetic_ion) or site.magnetic_ion
                    if abs(site.lande_g - 2.0) > 1e-9:
                        form += f", g = {site.lande_g:.4f}"
                    lines.append(
                        "  "
                        + tr(
                            "{site} の磁気モーメント: {size} μB(a, b, c の向きの成分 {components}。"
                            "磁気形状因子 {form})",
                            site=label,
                            size=size,
                            components=comp,
                            form=form,
                        )
                    )
            lines += self._modulation_summary(ph)
        rf = self.rfactors() if (self.histograms or self.pdf_datasets) else {}
        for i, h in enumerate(self.histograms):
            lines.append(
                tr(
                    "ヒストグラム h{index} ({name}): {n} 点, {rfactors}",
                    index=i,
                    name=h.name,
                    n=len(h.data),
                    rfactors=rf[h.name],
                )
            )
            if h.model_weights:
                # 観測のカウントからの重みの R 因子とは値が違うので、どちらの重みかを書く
                lines.append(
                    "  "
                    + tr(
                        "点ごとの重みは計算値から作っています(カウントの少ないデータ)。"
                        "上の R 因子もこの重みで計算した値です"
                    )
                )
            for pname, pc in h.contributions.items():
                rep = self.reflection_report(i, pname)
                extra = ""
                if pc.sh_order > 0:
                    extra = "  " + tr("集合組織指数 J = {j:.3f}", j=self.texture_index(i, pname))
                lines.append(f"  {pname}: {rep.rfactor_text()}{extra}")
            fractions = self.phase_fractions(i)
            if len(fractions) > 1:
                line = tr(
                    "重量分率: {fractions}",
                    fractions=", ".join(
                        f"{n} {100 * w:.2f} wt%"
                        if e is None
                        else f"{n} {100 * w:.2f} ± {100 * e:.2f} wt%"
                        for n, (w, e) in fractions.items()
                    ),
                )
                if all(e is None for _, e in fractions.values()):
                    line += tr("(± はスケール因子を精密化すると出ます)")
                lines.append("  " + line)
        for i, g in enumerate(self.pdf_datasets):
            r = rf[f"g{i}"]
            lines.append(
                tr(
                    "PDF g{index} ({name}): {n} 点 (r = {r_min:.2f}〜{r_max:.2f} Å), "
                    "Rw = {rw:.3f}%  χ² = {chi2:.3f}",
                    index=i,
                    name=g.name,
                    n=int(np.count_nonzero(g.mask())),
                    r_min=g.r_min,
                    r_max=g.r_max,
                    rw=100 * r.rwp,
                    chi2=r.chi2,
                )
            )
        if "total" in rf and len(self.histograms) + len(self.pdf_datasets) > 1:
            lines.append(tr("全体: {rfactors}", rfactors=rf["total"]))
        if self.restraints:
            lines.extend(self.restraint_report().lines())
        reach = self.reach_report()
        if reach:
            lines.append(tr("どこまで決まったか:"))
            lines.extend("  " + line for line in reach)
        lines.append(tr("パラメータ(* 精密化中, = 拘束):"))
        lines.append(self.params.summary())
        return "\n".join(lines)


def _convert_background(h: HistogramEntry, kind: str, n: int) -> BackgroundModel:
    """いまの背景(ハンプは含まない)の曲線を、種類 kind、項数 n の背景で表し直す。

    合わせるのはフィット範囲の中(点が 2 点に満たなければデータ全体)。固定点は範囲に等間隔に置き、
    その位置での値を高さにする。Chebyshev は範囲の点での最小二乗(項数が足りなければ近似になる)。
    """
    m = (h.data.x >= h.x_min) & (h.data.x <= h.x_max)
    enough = np.count_nonzero(m) >= 2
    x = h.data.x[m] if enough else h.data.x
    old = h.background
    lo, hi = float(x[0]), float(x[-1])
    if kind == "points":
        px = np.linspace(lo, hi, n)
        return InterpolatedBackground(px, old(px), lo, hi)
    # 定義域は `_initial_background` と同じくフィット範囲
    new = ChebyshevBackground(np.zeros(n), *((h.x_min, h.x_max) if enough else (lo, hi)))
    new.coefficients = np.linalg.lstsq(new.basis(x), old(x), rcond=None)[0]
    return new


def _initial_background(
    data: PowderData, n_terms: int, x_min: float | None = None, x_max: float | None = None
) -> ChebyshevBackground:
    """観測からの背景推定。定義域はフィット範囲 [x_min, x_max]。失敗したら中央値の定数にする。

    GSAS-II も Limits の範囲で Chebyshev を定義する。データ全体を定義域にすると、範囲を狭めた
    ときに多項式がほぼ線形従属になり係数が決まらない(11-BM の NAC を 30° で切って相関 1.000)。
    """
    lo = float(data.x[0]) if x_min is None else float(x_min)
    hi = float(data.x[-1]) if x_max is None else float(x_max)
    if hi <= lo:
        lo, hi = float(data.x[0]), float(data.x[-1])
    m = (data.x >= lo) & (data.x <= hi)
    x, y = (data.x[m], data.y[m]) if np.count_nonzero(m) >= 2 else (data.x, data.y)
    try:
        return estimate_chebyshev_background(x, y, n_terms).with_domain(lo, hi)
    except (ValueError, np.linalg.LinAlgError):
        coeffs = np.zeros(n_terms)
        coeffs[0] = float(np.median(y))
        return ChebyshevBackground(coeffs, lo, hi)
