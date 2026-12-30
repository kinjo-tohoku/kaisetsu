"""残差のヤコビアン: パラメータの種類ごとに、パターンを計算し直さずに微分を求める。

数値微分では変数 1 個につきパターン全体(プロファイル計算込み)を 1 回計算し直すが、どの変数も
次のどれかを通してしかパターンに効かない:

- 背景係数 h{i}:bkg:k        ∂y/∂c_k = T_k(x)(Chebyshev 基底)。計算不要
- スケール h{i}:相:scale     ∂y/∂S = y_相 / S。計算不要
- 構造パラメータ 相:サイト:*  強度 I_k ∝ |F_k|² だけが変わる:
                               ∂y/∂p = Σ_k (∂|F_k|²/∂p / |F_k|²) c_k(x)
                               c_k は直近の計算で保存した反射 k の寄与(全波長の和)。
                               ∂|F|²/∂p は式で求める(`structure_factor.powder_f2_derivatives`)。
                               磁気構造(中性子)と変調構造では、構造因子だけの中心差分
- 選択配向 h{i}:相:md_r、sh* 同様に PO 因子の比で
- それ以外(格子・装置・試料・サイズ・歪み・ハンプ)
                               反射ごとのピークの位置・幅・強度と、背景の関数が変わる。形の微分
                               (`profile.fcj_derivative`)を反射ごとに 1 回だけ計算し、
                               ∂(位置、幅、強度)/∂p を係数にして足す。係数は、反射の本数分の安い
                               計算の細かい差分で求める(`_PeakModel`)

次の場合の「それ以外」は、残差全体の数値微分(前進差分)にする: TOF のヒストグラムか PDF が
あるとき、GSAS 流の FCJ 積分のとき、変調構造の相があるとき、軸発散が 0 に近いときの SH/L
(`_ASYMMETRY_LEAST`)、ピークの強度が全部 0 の相を動かすとき。

PDF データセットの行は、構造パラメータについても数値微分する(G(r) の計算は安い)。
拘束(tie)で従属するパラメータの分は、連鎖もたどって入れる。

出典: 線形パラメータの解析微分は Rietveld 法の標準的な実装(Young, Ch. 1.3)。
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.lattice import Lattice
from kaisetsu.crystal.structure import Structure
from kaisetsu.errors import InvalidLatticeError, PatternSizeError
from kaisetsu.pattern.calculator import (
    PeakComponent,
    PeakTable,
    PhaseContribution,
    peak_windows,
    phase_peaks,
)
from kaisetsu.pattern.instrument import CWInstrument
from kaisetsu.pattern.peak_windows import assemble_columns
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.profile.fcj_derivative import (
    ASYMMETRY,
    ETA,
    FWHM,
    INTENSITY,
    POSITION,
    add_peak_derivatives,
)
from kaisetsu.profile.pseudo_voigt import tch_fwhm_eta_each
from kaisetsu.profile.texture import coefficient_names
from kaisetsu.refine.lsq import bounded_step
from kaisetsu.reflections.modulated import phase_powder_f2
from kaisetsu.reflections.structure_factor import F2Derivatives, powder_f2_derivatives
from kaisetsu.threads import point_shares, run_shares

if TYPE_CHECKING:
    from kaisetsu.refine.parameters import Parameter
    from kaisetsu.refine.project import HistogramEntry, PhaseEntry, Project

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

#: サイトの量の名前。微分を足す順番にもなるので、集合にはしない。文字列の集合を回す順番は
#: プロセスごとに変わり、1 つの変数がいくつもの量を動かすとき((x, x, x) の原子など)に和の最後の
#: 桁が変わって、手順の判断が実行のたびに分かれる
_SITE_TAGS = (
    "x", "y", "z", "occ", "uiso", "u11", "u22", "u33", "u12", "u13", "u23", "mx", "my", "mz",
)  # fmt: skip
_HIST_RE = re.compile(r"^h(\d+):(.+)$")
_WAVE_TAG = re.compile(r"m?[xyz][cs]\d+")

#: 反射ごとの量(位置・幅・強度)の差分の刻みは、`Parameter.step` のこの倍率にする。パターンの計算と
#: 違って窓の端の出入りなどの雑音が無いので、刻みを小さくして打ち切り誤差を減らせる
_FINE_STEP = 1.0e-3
#: 軸発散 SH/L がこれより小さいときは、SH/L の列をパターン全体の差分(刻み `Parameter.step`)で
#: 求める。非対称の効き方は SH/L の 2 乗で、0 の近くでは正確な微分がほぼ 0 になり、最小二乗が
#: そこから動き出せない。刻みの分だけ離れた点を見る差分なら、動かす向きが分かる
_ASYMMETRY_LEAST = 1.0e-3
#: 格子の角度が 90° からこれ以内 [deg] のときは、角度の列をパターン全体の差分(刻み
#: `Parameter.step`)で求める。斜方晶に近い単斜晶の β = 90° では、hkl と hk−l のずれが打ち消し合って
#: 正確な微分がほぼ 0 になる。残った微分の向きは強度のわずかな違いで決まるので、鏡に映した側
#: (180° − β)へ進み、原子の座標まで合わせて収束する。刻みの分だけ離れた点を見る差分なら、
#: いつも大きい側(β > 90° に取る慣例の側)へ動き出す
_RIGHT_ANGLE_RANGE = 1.0e-3
_ANGLE_RE = re.compile(r":cell:(alpha|beta|gamma)$")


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


def _set_value(
    project: Project, p: Parameter, value: float, moved: Sequence[Parameter] | None = None
) -> None:
    """p の値を value にし、拘束を評価してモデルに書き込む。

    moved は、書き込むパラメータ(p とその従属)。None なら全部。

    微分のために動かした値を戻すときは、動かす前の値をそのまま代入する。`p.value += h` のあと
    `p.value -= h` では (v + h) − h が 1 ulp ずれることがあり、後の数値微分の列が僅かに違う状態との
    差になる(感度の無い変数の列が厳密な 0 にならず 1e-9 の雑音になって「感度がありません」の
    判定を逃し、他の変数の esd が数 % 変わった。レビュー 2026-12-12 RC-5)。
    """
    p.value = value
    project.params.evaluate_ties()
    for q in project.params if moved is None else moved:
        q.apply()
    for ph in project.phases.values():
        ph.sync()


def _f2_for(project: Project, hist: HistogramEntry, phase: str) -> FloatArray:
    ph = project.phases[phase]
    ph.sync()
    tbl = _table(hist, phase)
    return phase_powder_f2(
        ph.structure,
        tbl.hkl,
        tbl.satellite,
        hist.instrument.radiation,
        anomalous=hist.anomalous,
        override=hist.scattering_overrides(),
    )


def _table(hist: HistogramEntry, phase: str) -> PeakTable:
    """直近の計算の、相 phase の反射の表。"""
    assert hist.result is not None
    return hist.result.peaks[list(hist.contributions).index(phase)]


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


def _assemble(hist: HistogramEntry, phase: str, ratios: FloatArray) -> FloatArray:
    """反射ごとの相対変化 ratios(列 × 反射)から ∂y/∂p(列 × 全点)を組み立てる。"""
    assert hist.result is not None
    tbl = _table(hist, phase)
    rows = np.zeros((len(ratios), len(hist.result.x)))
    flat, offsets = tbl.contrib_flat, tbl.contrib_offsets
    if flat is not None and offsets is not None:
        # 寄与が 1 本の配列になっていれば、反射ごとの配列をたどらずに同じ順序で足す
        per_column = np.ascontiguousarray(ratios, dtype=np.float64)
        n_share = point_shares(rows.shape[1])

        def work(begin: int, end: int) -> None:
            assemble_columns(
                begin, end, n_share, rows, per_column, flat, offsets, tbl.window_start,
                tbl.window_stop,
            )  # fmt: skip

        run_shares(work, n_share)
        return rows
    for dy, ratio in zip(rows, ratios, strict=True):
        for j in np.nonzero(np.isfinite(ratio) & (ratio != 0.0))[0]:
            a, b = int(tbl.window_start[j]), int(tbl.window_stop[j])
            if b > a and len(tbl.contributions[j]) == b - a:
                dy[a:b] += ratio[j] * tbl.contributions[j]
    return rows


# ---------------------------------------------------------------- 強度だけが変わる変数
def _site_moves(project: Project, phase: str) -> dict[str, list[tuple[int, str, float]]]:
    """精密化変数の名前 → それが動かすサイトの量 [(サイトの添字, 量の名前, 係数)]。

    係数は、変数を 1 増やしたときの量の増え方(拘束の連鎖をたどったもの)。
    """
    params = project.params
    variables = {p.name: k for k, p in enumerate(params.free())}
    out: dict[str, list[tuple[int, str, float]]] = {}
    for i, site in enumerate(project.phases[phase].structure.sites):
        for tag in _SITE_TAGS:
            name = f"{phase}:{site.label}:{tag}"
            if name not in params:
                continue
            for var, c in project._linear_dependence(name, variables).items():
                out.setdefault(var, []).append((i, tag, c))
    return out


class _StructureDerivatives:
    """構造の量による |F|² の微分(1 回のヤコビアンの間だけ使う。求めたものは使い回す)。"""

    def __init__(self, project: Project) -> None:
        self._project = project
        self._moves: dict[str, dict[str, list[tuple[int, str, float]]]] = {}
        self._tables: dict[tuple[int, str], F2Derivatives | None] = {}

    def _sites(self, phase: str) -> dict[str, list[tuple[int, str, float]]]:
        if phase not in self._moves:
            self._moves[phase] = _site_moves(self._project, phase)
        return self._moves[phase]

    def table(self, i: int, phase: str) -> F2Derivatives | None:
        """ヒストグラム i での微分の表。式で求められない構造(変調、中性子の磁気)なら None。"""
        if (i, phase) not in self._tables:
            h = self._project.histograms[i]
            st = self._project.phases[phase].structure
            rad = h.instrument.radiation
            self._tables[i, phase] = (
                None
                if st.modulation is not None or (rad.is_neutron and st.is_magnetic)
                else powder_f2_derivatives(
                    st,
                    _table(h, phase).hkl,
                    rad,
                    sites={site for v in self._sites(phase).values() for site, _tag, _c in v},
                    anomalous=h.anomalous,
                    override=h.scattering_overrides(),
                )
            )
        return self._tables[i, phase]

    def by_variable(self, i: int, phase: str, name: str) -> FloatArray | None:
        """変数 name による ∂|F|²/∂p。式で求められない構造なら None。"""
        table = self.table(i, phase)
        if table is None:
            return None
        out = np.zeros(len(table.inv_d2))
        for site, tag, c in self._sites(phase).get(name, ()):
            values = table.sites.get((site, tag))
            if values is not None:  # 磁気モーメントは X 線の強度を変えない
                out += c * values
        return out


def _intensity_ratio(
    project: Project, structures: _StructureDerivatives, i: int, phase: str, p: Parameter
) -> FloatArray:
    """構造パラメータ p による、反射ごとの強度の相対変化 (∂I/∂p) / I。"""
    h = project.histograms[i]
    tbl = _table(h, phase)
    pc = h.contributions[phase]
    step = p.step
    d_f2 = structures.by_variable(i, phase, p.name)
    if d_f2 is not None:
        f2_plus = tbl.f2 + step * d_f2
        f2_minus = tbl.f2 - step * d_f2
    else:
        v0 = p.value
        _set_value(project, p, v0 + step)
        f2_plus = _f2_for(project, h, phase)
        _set_value(project, p, v0 - step)
        f2_minus = _f2_for(project, h, phase)
        _set_value(project, p, v0)
    base = tbl.f2
    if pc.extinction != 0.0:
        # 消衰は |F|² に依存するので、強度 |F|² E(|F|²) ごと差分を取る
        f2_plus = f2_plus * _extinction_for(h, pc, tbl, f2_plus)
        f2_minus = f2_minus * _extinction_for(h, pc, tbl, f2_minus)
        base = base * _extinction_for(h, pc, tbl, base)
        change = f2_plus - f2_minus
    elif d_f2 is not None:
        change = 2.0 * step * d_f2
    else:
        change = f2_plus - f2_minus
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(base > 0, change / (2.0 * step * base), 0.0))


def _orientation_ratio(project: Project, i: int, phase: str, p: Parameter) -> FloatArray:
    """選択配向のパラメータ p による、反射ごとの強度の相対変化。"""
    h = project.histograms[i]
    tbl = _table(h, phase)
    pc = h.contributions[phase]
    pc.structure = project.phases[phase].structure
    step = _FINE_STEP * p.step
    po0 = pc.orientation_factor(tbl.hkl)
    if p.name.endswith(":md_r"):
        po1 = pc.orientation_factor(tbl.hkl, march_dollase_r=p.value + step)
    else:
        # 球面調和関数の係数: O は係数に線形なので差分が厳密
        assert pc.sh_coefficients is not None
        k_sh = coefficient_names(pc.texture_basis()).index(p.name.split(":")[-1])
        c1 = pc.sh_coefficients.copy()
        c1[k_sh] += step
        po1 = pc.orientation_factor(tbl.hkl, sh_coefficients=c1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.where(po0 > 0, (po1 - po0) / (step * po0), 0.0))


# --------------------------------------------------------------- ピークの位置・幅・強度が変わる変数
@dataclass
class _PhasePeaks:
    """1 相の、波長の成分ごとの、反射ごとのピークの量。"""

    #: この値を決めた入力(同じなら計算し直さない)
    state: tuple[object, ...]
    lattice: Lattice
    atoms: tuple[object, ...]
    texture: tuple[object, ...]
    orientation: FloatArray
    components: list[PeakComponent]
    #: 成分ごとの (全 FWHM, 混合比 η)
    shape: list[tuple[FloatArray, FloatArray]]


def _atom_state(st: Structure) -> tuple[object, ...]:
    """格子のほかに |F|² を決める値(サイトの値)。"""
    return tuple(
        (
            s.position.tobytes(),
            s.occupancy,
            s.u_iso,
            None if s.u_aniso is None else s.u_aniso.tobytes(),
            None if s.moment is None else s.moment.tobytes(),
        )
        for s in st.sites
    )


def _array_state(a: FloatArray | None) -> bytes | None:
    return None if a is None else np.asarray(a, dtype=np.float64).tobytes()


class _PeakModel:
    """ヒストグラム 1 つの、反射ごとのピークの位置・幅・強度を、今のパラメータで求める。

    反射の一覧は、作ったとき(ヤコビアンを求める点)の計算結果のものに固定する。作ったときから
    変わっていない部分(構造が同じなら |F|²、格子が同じなら面間隔と選択配向)は使い回す。格子だけが
    変わったときの |F|² は、式で求めた微分から出す(動かす幅が小さいので 1 次で足りる)。

    lattices は、格子を動かす相の名前。その相の微分の表は、格子を動かす前のここで作っておく。
    """

    def __init__(
        self, project: Project, i: int, structures: _StructureDerivatives, lattices: Collection[str]
    ) -> None:
        h = project.histograms[i]
        assert h.result is not None and isinstance(h.instrument, CWInstrument)
        self._h = h
        self._tables = {
            name: structures.table(i, name)
            for name in h.contributions
            if name in lattices and not project.phases[name].uses_f2_table
        }
        self._entries: list[tuple[PhaseEntry, PhaseContribution, PeakTable]] = [
            (project.phases[name], pc, tbl)
            for (name, pc), tbl in zip(h.contributions.items(), h.result.peaks, strict=True)
        ]
        self.base: list[_PhasePeaks] = []
        self.base = self.peaks()

    def asymmetry(self) -> tuple[float, float]:
        inst = self._h.instrument
        assert isinstance(inst, CWInstrument)
        return inst.s_l, inst.h_l

    def peaks(self) -> list[_PhasePeaks]:
        """相ごとのピークの量。作ったときから何も変わっていない相は、`base` のものそのもの。"""
        h = self._h
        inst = h.instrument
        assert isinstance(inst, CWInstrument)
        machine = (
            inst.zero, inst.u, inst.v, inst.w, inst.p, inst.x, inst.y, inst.z, inst.polarization,
            inst.radiation, *vars(h.sample).values(),
        )  # fmt: skip
        out: list[_PhasePeaks] = []
        for k, (ph, pc, tbl) in enumerate(self._entries):
            ph.sync()
            st = ph.structure
            atoms = _atom_state(st)
            texture = (
                st.lattice, pc.march_dollase_r, pc.march_dollase_axis, pc.sh_order,
                _array_state(pc.sh_coefficients),
            )  # fmt: skip
            state = (
                machine, atoms, texture, pc.scale, pc.size_um, pc.size_axis, pc.size_axial_um,
                pc.strain_e6, pc.size_lorentz_fraction, pc.strain_lorentz_fraction,
                _array_state(pc.stephens), pc.extinction,
            )  # fmt: skip
            base = self.base[k] if self.base else None
            if base is not None and state == base.state:
                out.append(base)
                continue
            same_lattice = base is None or st.lattice == base.lattice
            d = tbl.d if same_lattice else st.lattice.d_spacing(tbl.hkl)
            if base is not None and texture == base.texture:
                orientation = base.orientation
            else:
                orientation = pc.orientation_factor(tbl.hkl)
            f2 = tbl.f2
            if base is not None and not ph.uses_f2_table:
                f2 = self._f2(ph, tbl, same_atoms=atoms == base.atoms, same_lattice=same_lattice)
            components = phase_peaks(
                pc,
                tbl.hkl,
                d,
                tbl.multiplicity,
                f2,
                inst,
                h.sample,
                kalpha2_mode=h.kalpha2_mode,
                orientation=orientation,
            )
            shape = [
                tch_fwhm_eta_each(
                    np.ascontiguousarray(c.fwhm_gauss, dtype=np.float64),
                    np.ascontiguousarray(c.fwhm_lorentz, dtype=np.float64),
                )
                for c in components
            ]
            out.append(
                _PhasePeaks(state, st.lattice, atoms, texture, orientation, components, shape)
            )
        return out

    def _f2(
        self, ph: PhaseEntry, tbl: PeakTable, *, same_atoms: bool, same_lattice: bool
    ) -> FloatArray:
        """今の構造の |F|²。"""
        if same_atoms and same_lattice:
            return tbl.f2
        table = self._tables.get(ph.name)
        if same_atoms and table is not None:
            return np.asarray(tbl.f2 + table.f2_change(ph.structure.lattice, tbl.hkl))
        h = self._h
        return phase_powder_f2(
            ph.structure,
            tbl.hkl,
            tbl.satellite,
            h.instrument.radiation,
            anomalous=h.anomalous,
            override=h.scattering_overrides(),
        )


def _supports_peak_derivatives(project: Project) -> bool:
    """「それ以外」の変数の微分を、形の微分から組み立てられるか(できなければ数値微分)。"""
    if project.pdf_datasets:
        return False
    for h in project.histograms:
        x = h.data.x
        if not isinstance(h.instrument, CWInstrument) or h.fcj_method != "accurate":
            return False
        if len(x) > 1 and not bool(np.all(x[1:] >= x[:-1])):
            return False
        if any(project.phases[name].structure.modulation is not None for name in h.contributions):
            return False
    return True


@dataclass
class _Response:
    """変数 1 つを width だけ動かしたときの、動かした先の値。"""

    width: float
    #: ヒストグラムごと・相ごとのピークの量
    peaks: list[list[_PhasePeaks]]
    #: ヒストグラムごとの (S/L, H/L) の変化
    asymmetry: FloatArray
    #: 背景の関数が変わるヒストグラムだけ、背景の変化
    background: dict[int, FloatArray]
    #: 罰則の行の変化
    penalty: FloatArray


def _coefficients(base: _PhasePeaks, after: _PhasePeaks, c: int, width: float) -> FloatArray:
    """波長の成分 c の、反射ごとの係数(反射, 5)。`add_peak_derivatives` の coef の 1 列分。

    軸発散の分(5 つ目)は 0 のまま。
    """
    comp, now = base.components[c], after.components[c]
    out = np.zeros((len(comp.position), 5))
    with np.errstate(invalid="ignore"):
        out[:, INTENSITY] = now.intensity - comp.intensity
        out[:, POSITION] = comp.intensity * (now.position - comp.position)
        out[:, FWHM] = comp.intensity * (after.shape[c][0] - base.shape[c][0])
        out[:, ETA] = comp.intensity * (after.shape[c][1] - base.shape[c][1])
    out[~np.isfinite(out).all(axis=1)] = 0.0  # この波長では届かない反射
    return out / width


class _PeakColumns:
    """格子・装置・試料などの列を、形の微分から組み立てる。"""

    def __init__(
        self,
        project: Project,
        structures: _StructureDerivatives,
        moving: Collection[str],
        penalty_fn: Callable[[], FloatArray] | None,
    ) -> None:
        """moving は、動かすパラメータ(従属も含む)の名前。"""
        self._project = project
        lattices = {nm.split(":")[0] for nm in moving if ":cell:" in nm}
        self._models = [
            _PeakModel(project, i, structures, lattices) for i in range(len(project.histograms))
        ]
        self._split = [m.asymmetry() for m in self._models]
        self._penalty_fn = penalty_fn
        self._penalty = penalty_fn() if penalty_fn is not None else np.zeros(0)

    def respond(self, p: Parameter, deps: Sequence[str], step: float) -> _Response:
        """p を step だけ動かした先の値を求めて、p を元に戻す。"""
        project = self._project
        hists = project.histograms
        names = (p.name, *deps)
        moved = [project.params[nm] for nm in names]
        smooth = [
            i
            for i in range(len(hists))
            if any(nm.startswith((f"h{i}:hump", f"h{i}:bkg:")) for nm in names)
        ]
        before = {i: hists[i].background_total(hists[i].data.x) for i in smooth}
        v0 = p.value
        try:
            _set_value(project, p, v0 + step, moved)
            asymmetry = np.array([m.asymmetry() for m in self._models]) - np.array(self._split)
            return _Response(
                (v0 + step) - v0,
                [m.peaks() for m in self._models],
                asymmetry,
                {i: hists[i].background_total(hists[i].data.x) - y for i, y in before.items()},
                np.zeros(0) if self._penalty_fn is None else self._penalty_fn() - self._penalty,
            )
        finally:
            _set_value(project, p, v0, moved)
            # SH/L は書き込むたびに S/L と H/L に分け直されるので、丸めの分のずれも戻す
            for h, (s_l, h_l) in zip(hists, self._split, strict=True):
                assert isinstance(h.instrument, CWInstrument)
                h.instrument.s_l, h.instrument.h_l = s_l, h_l

    def coefficients(self, r: _Response) -> dict[tuple[int, int, int], FloatArray]:
        """変化のある (ヒストグラム, 相, 波長の成分) → 反射ごとの係数。"""
        out: dict[tuple[int, int, int], FloatArray] = {}
        for i, model in enumerate(self._models):
            for k, base in enumerate(model.base):
                if r.peaks[i][k] is base:
                    continue
                for c in range(len(base.components)):
                    coef = _coefficients(base, r.peaks[i][k], c, r.width)
                    if coef.any():
                        out[i, k, c] = coef
        return out

    def starts_at_right_angle(self, p: Parameter, deps: Sequence[str]) -> bool:
        """p が動かす格子の角度に、90° ちょうどのものがあるか(`_RIGHT_ANGLE_RANGE`)。"""
        params = self._project.params
        return any(
            abs(params[nm].value - 90.0) < _RIGHT_ANGLE_RANGE
            for nm in (p.name, *deps)
            if _ANGLE_RE.search(nm)
        )

    def needs_recalculation(self, r: _Response) -> bool:
        """今の点の形の微分では表せない動きか(パターンを計算し直す差分が要るか)。

        - 軸発散が 0 に近い点の SH/L(`_ASYMMETRY_LEAST`)
        - ピークの強度が全部 0 の相(スケールが 0 など): 今は計算の窓が無い
        - 波長の成分が増える動き(強度比 0 の Kβ は、今は成分に入っていない)
        """
        for i, model in enumerate(self._models):
            if sum(self._split[i]) < _ASYMMETRY_LEAST and r.asymmetry[i].any():
                return True
            for base, after in zip(model.base, r.peaks[i], strict=True):
                if len(base.components) != len(after.components):
                    return True
                for comp, now in zip(base.components, after.components, strict=True):
                    if not np.any(comp.intensity > 0.0) and np.any(now.intensity > 0.0):
                        return True
        return False

    def rows(
        self,
        i: int,
        coefs: Sequence[dict[tuple[int, int, int], FloatArray]],
        slopes: FloatArray,
    ) -> FloatArray:
        """ヒストグラム i の、列ごとの ∂y/∂p(ピークの分)。slopes は列ごとの S/L と H/L の微分。"""
        h = self._project.histograms[i]
        inst = h.instrument
        assert isinstance(inst, CWInstrument)
        out = np.zeros((len(coefs), len(h.data.x)))
        # 軸発散を動かす向き(SH/L は 1 つの変数なので、どの列でも同じ向き)
        turning = np.flatnonzero(np.any(slopes != 0.0, axis=1))
        direction: tuple[float, float] | None = None
        amount = np.zeros(len(coefs))
        if turning.size:
            u = slopes[turning[0]]
            direction = (float(u[0]), float(u[1]))
            amount = slopes @ u / float(u @ u)
        for k, base in enumerate(self._models[i].base):
            for c, comp in enumerate(base.components):
                active = [
                    j for j, coef in enumerate(coefs) if (i, k, c) in coef or amount[j] != 0.0
                ]
                start, stop, _width = peak_windows(h.data.x, comp, inst)
                used = stop > start
                if not active or not used.any():
                    continue
                coef = np.zeros((len(comp.position), len(active), 5))
                for n, j in enumerate(active):
                    if (i, k, c) in coefs[j]:
                        coef[:, n] = coefs[j][i, k, c]
                    coef[used, n, ASYMMETRY] = comp.intensity[used] * amount[j]
                part = np.zeros((len(active), len(h.data.x)))
                add_peak_derivatives(
                    part, h.data.x, np.where(used, comp.position, 0.0), *base.shape[c],
                    start, stop, inst.s_l, inst.h_l, coef, direction,
                )  # fmt: skip
                out[active] += part
        return out


def _peak_columns(
    project: Project,
    structures: _StructureDerivatives,
    columns: Sequence[tuple[int, Parameter, Sequence[str]]],
    jac: FloatArray,
    offsets: Sequence[int],
    masks: Sequence[BoolArray],
    sqrt_weights: Sequence[FloatArray],
    penalty_fn: Callable[[], FloatArray] | None,
    n_data: int,
) -> list[int]:
    """格子・装置・試料などの列を、形の微分から組み立てて jac に入れる。

    columns は (列の番号, 変数, その変数に従属するパラメータの名前)。ここで求められず、パターン
    全体の数値微分が要る列の番号を返す(`_PeakColumns.needs_recalculation`)。
    """
    hists = project.histograms
    moving = {nm for _col, p, deps in columns for nm in (p.name, *deps)}
    work = _PeakColumns(project, structures, moving, penalty_fn)
    coefs: list[dict[tuple[int, int, int], FloatArray]] = [{} for _ in columns]
    slopes = np.zeros((len(hists), len(columns), 2))
    background: list[dict[int, FloatArray]] = [{} for _ in columns]
    left: list[int] = []
    for j, (col, p, deps) in enumerate(columns):
        if work.starts_at_right_angle(p, deps):
            left.append(col)
            continue
        for fraction in (_FINE_STEP, 1.0):
            # 上限に近ければ後ろへ動かす。上下限が一致していて動かせなければ、列は 0 のまま
            step = bounded_step(p.value, fraction * p.step, p.min, p.max)
            if step == 0.0:
                break
            try:
                r = work.respond(p, deps, step)
            except (PatternSizeError, InvalidLatticeError):
                # 動かした先が実在しない格子(三斜晶の角度が端にあるとき)。列は 0 のままにして、
                # 最小二乗にその方向を使わせない(レビュー 2026-10-18 M1)
                break
            if work.needs_recalculation(r):
                left.append(col)
                break
            coefs[j] = work.coefficients(r)
            slopes[:, j] = r.asymmetry / r.width
            background[j] = {i: y / r.width for i, y in r.background.items()}
            jac[n_data : n_data + len(r.penalty), col] = r.penalty / r.width
            if (
                coefs[j]
                or slopes[:, j].any()
                or any(y.any() for y in background[j].values())
                or r.penalty.any()
            ):
                break
            # 細かい刻みでは何も変わらない。幅の下限(X = Y = 0 など)の中に収まっているだけのことが
            # あるので、元の刻みでも見る(それでも変わらなければ、効かない変数)
    for i in range(len(hists)):
        rows = work.rows(i, coefs, slopes[i])
        o, m = offsets[i], masks[i]
        for j, (col, _p, _deps) in enumerate(columns):
            if col in left:
                continue
            if i in background[j]:
                rows[j] += background[j][i]
            jac[o : o + len(sqrt_weights[i]), col] = -sqrt_weights[i] * rows[j][m]
    return left


def project_jacobian(
    project: Project,
    numerical_residual: FloatArray | None = None,
    residual_fn: Callable[[], FloatArray] | None = None,
    perturbed_fn: Callable[[], FloatArray] | None = None,
    penalty_fn: Callable[[], FloatArray] | None = None,
) -> FloatArray:
    """現在のパラメータでの残差ヤコビアン (N_resid, N_free)。

    呼ぶ前に `project.residuals()` が評価されていること(各ヒストグラムの result が現在の状態)。
    residual_fn を渡すと数値微分にそれを使う(ピーク幅の罰則行を含む残差など)。
    罰則行は背景・スケール・構造パラメータに依存しないので、解析列ではデータ行だけ埋める。
    perturbed_fn は、値を動かした先の残差を求める関数(residual_fn と同じ値を返すこと)。動かした
    先の result は列ごとに捨てるので、反射ごとの寄与を作らない安い計算を渡せる。
    penalty_fn は、残差のデータの行のすぐ後ろに並ぶ罰則の行(ピーク幅)を返す関数。残差にデータ以外の
    行があるのに渡さなければ、格子・装置・試料などの列は数値微分で求める。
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
    # 主パラメータ → それに従属するパラメータ名(拘束の連鎖も含む)
    links: dict[str, list[str]] = {}
    for q in params:
        if q.tie is not None:
            for master in q.tie.masters:
                links.setdefault(master, []).append(q.name)

    def dependents(name: str) -> list[str]:
        found: list[str] = []
        todo = list(links.get(name, ()))
        while todo:
            d = todo.pop()
            if d not in found:
                found.append(d)
                todo.extend(links.get(d, ()))
        return found

    structures = _StructureDerivatives(project)
    bases: dict[int, FloatArray] = {}  # ヒストグラムごとの背景の基底
    # 強度だけが変わる列: (ヒストグラム, 相) → [(列, 反射ごとの強度の相対変化)]
    ratios: dict[tuple[int, str], list[tuple[int, FloatArray]]] = {}
    others: list[tuple[int, Parameter, Sequence[str]]] = []
    for col, p in enumerate(free):
        kind, hi, phase = classify(project, p)
        deps = dependents(p.name) if p.name in links else []
        if deps and (
            hi is not None
            or kind != "intensity"
            or any(classify(project, params[d]) != ("intensity", None, phase) for d in deps)
        ):
            # 背景・スケールの解析列は自分のヒストグラムの行しか埋めず、他のヒストグラムや
            # 他の相に従属パラメータがあっても連鎖が入らない(レビュー 2026-10-17 #3)。
            # 同じ相の構造パラメータ(強度だけを変える量)同士の拘束だけは |F|² の微分に入るので
            # 解析のまま。従属側が同じ相でも格子定数のように強度以外(ピーク位置・体積)を変える量
            # なら、その分が解析列に入らない(占有率に格子定数を連動させた拘束で列の 99.99% が
            # 欠けた。レビュー 2026-12-12 C-07)。それ以外は、動かす前と後の差で求める。
            kind = "other"
        if kind == "bkg" and hi is not None:
            h = hists[hi]
            k = int(p.name.rsplit(":", 1)[-1])
            if hi not in bases:
                bases[hi] = h.background.basis(h.data.x)
            o = offsets_h[hi]
            jac[o : o + len(sw_h[hi]), col] = -sw_h[hi] * bases[hi][:, k][masks[hi]]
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
                targets = [(hi, hists[hi])] if hi is not None else list(enumerate(hists))
                for i, h in targets:
                    if phase not in h.contributions or h.result is None:
                        continue
                    if kind == "intensity":
                        ratio = _intensity_ratio(project, structures, i, phase, p)
                    else:
                        ratio = _orientation_ratio(project, i, phase, p)
                    ratios.setdefault((i, phase), []).append((col, ratio))
                if pdfs and kind == "intensity":
                    # PDF の行は数値微分
                    step = p.step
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
        others.append((col, p, deps))

    for (i, phase), items in ratios.items():
        dys = _assemble(hists[i], phase, np.stack([ratio for _col, ratio in items]))
        o = offsets_h[i]
        for (col, _ratio), dy in zip(items, dys, strict=True):
            jac[o : o + len(sw_h[i]), col] = -sw_h[i] * dy[masks[i]]

    by_peaks = bool(others) and _supports_peak_derivatives(project)
    if by_peaks and (len(base) == n or penalty_fn is not None):
        rows_fn = penalty_fn if len(base) > n else None
        left = _peak_columns(project, structures, others, jac, offsets_h, masks, sw_h, rows_fn, n)
        others = [item for item in others if item[0] in left]
    for col, p, _deps in others:
        # 残差全体の数値微分(前進差分、上限に近ければ後退。両側に余地が無ければ広い側に縮める)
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
