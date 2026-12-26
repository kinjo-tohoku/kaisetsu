"""残差に残った、相の反射で説明できない特徴(未同定ピーク・非晶質のこぶ)の検出。

opXRD の公開データ 13 本の比較(docs/validation/opxrd_cases.md)で、一発の標準解析が外れる主因は
不純物・試料台のピーク(6 本)と非晶質のこぶ(2 本)だった。ここでは候補を出すだけで、除外や
ハンプの追加は人が選ぶ。自動で除外すると、構造モデルの強度が合わない反射まで異物とみなして
しまう(同じ比較で 2 本がそうなった)。

手順(2 段構え):

1. 残差 (obs − calc) を前後 10 FWHM ずつ(窓の全体で約 20 FWHM)の移動平均で平滑化し、半値幅が
   4 FWHM より広い山を「こぶ」とする。
2. こぶをガウスで引いた残差から、2 FWHM の窓で局所最大となる鋭いピークを拾う。近くに計算反射が
   あって、そこで計算の正味強度が残差の 1 割(UNINDEXED_CALC_FRACTION)以上なら「強度の不一致」
   (構造や選択配向の問題、除外しない)、それ以外を「未同定」(除外の候補)とする。

しきい値は統計誤差の 8 倍、かつ正味の最大強度の 4%(雑音の多いデータで小さな山を拾わない)。
こぶは平滑化した残差で見るので、最大強度の 1% から拾う。

「近くの計算反射」には Kα1 だけでなく、計算に入っている Kα2・Kβ の線の位置も含める。さらに、
強い反射の Kα2・Kβ の位置にちょうど残った山で、計算がその線を説明していないもの(線が装置の
設定に入っていない、強度比が足りない)は、未同定ではなく「その線の位置」として知らせる。
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from kaisetsu.i18n import tr
from kaisetsu.pattern.instrument import CWInstrument
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.scattering.radiation import (
    CHARACTERISTIC_WAVELENGTHS,
    KBETA_WAVELENGTHS,
    Radiation,
)

if TYPE_CHECKING:
    from kaisetsu.pattern.calculator import PatternResult
    from kaisetsu.refine.project import HistogramEntry, Project

FloatArray = npt.NDArray[np.float64]
#: 一覧の 1 マスの値
Cell = float | int | str | None

#: 残差の山を「強い反射の Kα2 / Kβ の線」とみなせる高さの上限(親の反射の Kα1 の位置の正味の
#: 観測強度に対する比)。Kα2/Kα1 は約 0.5、フィルタもモノクロメータも無いときの Kβ/Kα1 は約 0.2
LINE_MAX_RATIO = {"Kα2": 0.8, "Kβ": 0.4}
#: 線の位置と残差の山の位置のずれの上限(その反射の FWHM に対する比)
LINE_POSITION_TOL = 0.5
#: λ1 を特性 X 線の Kα1 とみなす許容差 [Å](1.5406、1.54056、1.54059 のどれで書いてあっても合う)
LINE_WAVELENGTH_TOL = 5e-4


#: 反射の位置にある残差を「強度の合わない反射」とみなす、計算の正味強度の残差に対する下限。
#: これより計算が弱ければ、たまたま弱い反射の近くにある別の相の山とみなす
UNINDEXED_CALC_FRACTION = 0.1


@dataclass(frozen=True)
class ResidualPeak:
    """残差に残った鋭いピーク。"""

    hist: int
    position: float
    """位置(2θ [°] か TOF [μs])"""
    height: float
    """残差の高さ(計数)"""
    lo: float
    hi: float
    """除外するならこの範囲(±2.5 FWHM)"""
    sigma: float
    """高さ / その点の統計誤差"""
    nearest_reflection: float | None
    """最も近い計算のピーク(計算に入っている Kα2・Kβ の線も含む)を出す反射の、Kα1 の位置"""
    calc_fraction: float
    """その点の計算の正味強度 / 残差"""
    unindexed: bool
    """真: 相の反射で説明できない(不純物・試料台の候補)。偽: 反射はあるが強度が合わない"""
    d: float = float("nan")
    """観測位置の d 値 [Å](ゼロ点・試料位置の補正を外したもの。他のソフトで第二相を探す用)。
    Kα2・Kβ の線の位置にある山は、その線の波長で計算する"""
    line: str = ""
    """空でなければ、強い反射の別の波長の線("Kα2" か "Kβ")の位置にあり、計算がその線を
    説明していない。このとき unindexed は偽で、nearest_reflection は親の反射(Kα1)の位置"""
    line_modeled: bool = False
    """line の線が計算に入っている(強度比 > 0)なら真。偽なら装置の設定に入っていない"""


@dataclass(frozen=True)
class ResidualHump:
    """残差に残った広い山(非晶質のこぶ、背景の不足)。"""

    hist: int
    center: float
    fwhm: float
    height: float


@dataclass
class ResidualFeatures:
    """1 つのヒストグラムの残差の点検結果。"""

    hist: int
    fwhm: float
    """代表のピーク幅(反射の FWHM の中央値)"""
    net_max: float
    """正味(背景を引いた)の観測強度の最大値"""
    unit: str = "°"
    peaks: list[ResidualPeak] = field(default_factory=list)
    humps: list[ResidualHump] = field(default_factory=list)

    @property
    def unindexed(self) -> list[ResidualPeak]:
        return [p for p in self.peaks if p.unindexed]

    @property
    def misfit(self) -> list[ResidualPeak]:
        return [p for p in self.peaks if not p.unindexed]

    def unexplained(self, *, include_misfit: bool = True) -> list[ResidualPeak]:
        """書き出す対象のピーク(未同定、include_misfit なら強度の不一致も)。高い順。"""
        return [p for p in self.peaks if p.unindexed or include_misfit]

    def notes(self, max_items: int = 3) -> list[str]:
        """初心者向けの注意文(問題が無ければ空)。"""
        out: list[str] = []
        tag = f"h{self.hist}"
        u = self.unit
        for p in self.unindexed[:max_items]:
            out.append(
                tr(
                    "{hist}: {position:.2f}{unit} に相の反射で説明できないピークがあります"
                    "(高さは最大ピークの {height:.0f}%)。不純物や試料台なら"
                    "「精密化 → 残差の点検」で除外領域にできます(自動では除外しません)。"
                    "第二相なら CIF を追加してください",
                    hist=tag,
                    position=p.position,
                    unit=u,
                    height=100 * p.height / self.net_max,
                )
            )
        rest = len(self.unindexed) - max_items
        if rest > 0:
            out.append(
                tr(
                    "{hist}: ほかにも説明できないピークが {n} 本あります(残差の点検を参照)",
                    hist=tag,
                    n=rest,
                )
            )
        sep = tr("、")
        for line, modeled in dict.fromkeys((p.line, p.line_modeled) for p in self.peaks if p.line):
            group = [p for p in self.peaks if p.line == line]
            positions = sep.join(f"{p.position:.2f}{u}" for p in group[:max_items])
            if modeled:
                out.append(
                    tr(
                        "{hist}: {positions} の残差のピークは、強い反射の {line} 線の位置に"
                        "あります。不純物ではなく、{line} 線の強度比が合っていないためと"
                        "考えられます。「データ → 装置と試料の設定」で強度比を確かめてください",
                        hist=tag,
                        positions=positions,
                        line=line,
                    )
                )
            else:
                out.append(
                    tr(
                        "{hist}: {positions} の残差のピークは、強い反射の {line} 線の位置に"
                        "あります。不純物ではなく、計算に {line} 線が入っていないためと"
                        "考えられます。「データ → 装置と試料の設定」で {line} を入れてください",
                        hist=tag,
                        positions=positions,
                        line=line,
                    )
                )
        for p in [q for q in self.misfit if not q.line][:2]:
            out.append(
                tr(
                    "{hist}: {position:.2f}{unit} の反射は観測が計算より強いです"
                    "(残差は最大ピークの {height:.0f}%)。占有率・選択配向・第二相の重なりを"
                    "疑ってください",
                    hist=tag,
                    position=p.position,
                    unit=u,
                    height=100 * p.height / self.net_max,
                )
            )
        for h in self.humps[:max_items]:
            out.append(
                tr(
                    "{hist}: {center:.1f}{unit} を中心に幅 {fwhm:.1f}{unit} のこぶが残っています"
                    "(高さは最大ピークの {height:.0f}%)。非晶質成分"
                    "(ガラスキャピラリなど)なら「精密化 → 残差の点検」で背景のハンプにできます。"
                    "背景の項数を増やすのも手です",
                    hist=tag,
                    center=h.center,
                    unit=u,
                    fwhm=h.fwhm,
                    height=100 * h.height / self.net_max,
                )
            )
        return out


def observed_d_spacing(
    h: HistogramEntry, positions: npt.ArrayLike, wavelength: float | None = None
) -> FloatArray:
    """観測ピークの位置(2θ [°] か TOF [μs])を d 値 [Å] に直す。

    精密化したゼロ点と試料位置のずれ(平板の変位・透過、キャピラリの x, y)の分を外してから
    Bragg の式で d にする。試料位置の補正は 2θ に依存するので 3 回の反復で逆算する
    (補正は 0.1° 以下なので 1 回でほぼ収束)。TOF は `TOFInstrument.d_from_tof`。
    他のソフトで第二相を探すときの d と相対強度の一覧に使う。
    wavelength を省略すると λ1(Kα1)。Kα2・Kβ の線の位置ならその波長 [Å] を渡す(TOF では見ない)。
    """
    pos = np.asarray(positions, dtype=np.float64)
    inst = h.instrument
    if isinstance(inst, TOFInstrument):
        return inst.d_from_tof(pos)
    assert isinstance(inst, CWInstrument)
    lam = inst.radiation.wavelength if wavelength is None else float(wavelength)
    tt = pos - inst.zero
    for _ in range(3):
        tt = pos - inst.zero - h.sample.position_shift(tt)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = lam / (2.0 * np.sin(np.radians(tt / 2.0)))
    return np.asarray(np.where(np.isfinite(d) & (d > 0), d, np.nan))


def _characteristic_lines(rad: Radiation) -> list[tuple[str, float, float]]:
    """X 線の λ1 以外の線の候補 (名前, 波長 [Å], 計算での強度比)。X 線でなければ空。

    波長は装置の設定(λ2, λ3。強度比が 0 でも)から取り、設定に無ければ、λ1 が特性 X 線の Kα1 に
    一致する線源の表から取る(Kα1 だけの設定で Kα1 + Kα2 のデータを読んだときのため)。
    """
    if not rad.is_xray:
        return []
    table2: float | None = None
    table3: float | None = None
    for target, (l1, l2) in CHARACTERISTIC_WAVELENGTHS.items():
        if abs(l1 - rad.wavelength) < LINE_WAVELENGTH_TOL:
            table2, table3 = l2, KBETA_WAVELENGTHS.get(target)
    out: list[tuple[str, float, float]] = []
    for name, wl, ratio, fallback in (
        ("Kα2", rad.wavelength2, rad.ratio2, table2),
        ("Kβ", rad.wavelength3, rad.ratio3, table3),
    ):
        if wl is not None:
            out.append((name, wl, ratio))
        elif fallback is not None:
            out.append((name, fallback, 0.0))
    return out


def _line_positions(h: HistogramEntry, d: FloatArray, wavelength: float) -> FloatArray:
    """面間隔 d [Å] の反射が波長 wavelength [Å] で出る位置 [°](ゼロ点と試料位置のずれ込み)。

    その波長で反射が出ない(λ > 2d)ところは NaN。
    """
    inst = h.instrument
    assert isinstance(inst, CWInstrument)
    with np.errstate(invalid="ignore", divide="ignore"):
        tt = 2.0 * np.degrees(np.arcsin(wavelength / (2.0 * d)))
        return np.asarray(tt + h.sample.position_shift(tt) + inst.zero)


#: 説明できないピーク一覧の列(CSV と表計算ソフト向けの文字列で共通)
UNEXPLAINED_COLUMNS = (
    "hist",
    "kind",
    "position",
    "unit",
    "d",
    "height",
    "rel_height_pct",
    "sigma",
    "nearest_reflection",
    "lo",
    "hi",
)
#: 一覧の見出し(日本語。表示するときは `tr` で今の言語にする)
UNEXPLAINED_LABELS_JA = (
    "データ",
    "種類",
    "位置",
    "単位",
    "d (Å)",
    "高さ",
    "最大比 (%)",
    "高さ/σ",
    "近い反射",
    "範囲(下)",
    "範囲(上)",
)


def unexplained_peak_rows(
    features: Iterable[ResidualFeatures], *, include_misfit: bool = True
) -> list[dict[str, Cell]]:
    """説明できないピーク(と強度の不一致)の一覧を、列名 → 値の辞書の並びで返す。

    kind は "unindexed"(相の反射で説明できない)か "misfit"(反射はあるが観測が計算より強い)。
    ヒストグラムの順、各ヒストグラムの中は高い順。
    """
    rows: list[dict[str, Cell]] = []
    for f in features:
        for p in f.unexplained(include_misfit=include_misfit):
            rows.append(
                {
                    "hist": f.hist,
                    "kind": "unindexed" if p.unindexed else "misfit",
                    "position": p.position,
                    "unit": f.unit.strip(),
                    "d": p.d,
                    "height": p.height,
                    "rel_height_pct": 100.0 * p.height / f.net_max if f.net_max > 0 else 0.0,
                    "sigma": p.sigma,
                    "nearest_reflection": p.nearest_reflection,
                    "lo": p.lo,
                    "hi": p.hi,
                }
            )
    return rows


def _fmt_cell(key: str, value: Cell) -> str:
    if value is None:
        return ""
    if key == "hist":
        return f"h{value}"
    if key in ("kind", "unit") or isinstance(value, str):
        return str(value)
    if key == "d":
        return f"{float(value):.5f}" if math.isfinite(float(value)) else ""
    if key in ("position", "nearest_reflection"):
        return f"{float(value):.4f}"
    if key in ("lo", "hi"):
        return f"{float(value):.3f}"
    if key == "sigma":
        v = float(value)
        return f"{v:.1f}" if math.isfinite(v) else "inf"
    return f"{float(value):.1f}"


def format_unexplained_peaks(
    features: Iterable[ResidualFeatures],
    *,
    sep: str = "\t",
    include_misfit: bool = True,
    japanese: bool = True,
) -> str:
    """一覧を区切り文字で並べた文字列(先頭行は列名)。既定はタブ区切りで表計算ソフトに貼れる。

    japanese が真なら見出しと種類を表示の言語で書く(名前は以前のまま。日本語のときは日本語)。
    偽なら英字の列名と kind の値(CSV と同じ)。
    """
    rows = unexplained_peak_rows(features, include_misfit=include_misfit)
    labels = tuple(tr(s) for s in UNEXPLAINED_LABELS_JA) if japanese else UNEXPLAINED_COLUMNS
    lines = [sep.join(labels)]
    for r in rows:
        cells = [_fmt_cell(k, r[k]) for k in UNEXPLAINED_COLUMNS]
        if japanese:
            cells[1] = tr("未同定") if r["kind"] == "unindexed" else tr("強度の不一致")
        lines.append(sep.join(cells))
    return "\n".join(lines) + "\n"


@dataclass
class _Lines:
    """計算に入っている線の位置と、Kα2・Kβ の線の候補(反射 × 線)。"""

    refl: FloatArray
    """計算に入っている線の位置(Kα1 と、強度比 > 0 の Kα2・Kβ)"""
    refl_wavelength: FloatArray
    refl_parent: FloatArray
    """その線を出す反射の Kα1 の位置(Kα1 の線なら refl と同じ)"""
    position: FloatArray
    """候補の線(計算に入っていないものも含む Kα2・Kβ)の位置"""
    tolerance: FloatArray
    parent: FloatArray
    """親の反射(Kα1)の位置"""
    max_height: FloatArray
    """その線とみなせる残差の高さの上限(親の反射の強さから)"""
    min_height: FloatArray
    """これ以下の残差は、親の反射そのものの強度の不一致か、両側に出る裾のずれで説明できる"""
    wavelength: FloatArray
    name: list[str]
    modeled: list[bool]


def _lines(h: HistogramEntry, res: PatternResult, fw: float) -> _Lines:
    """残差の山と照合する線の位置を作る(定波長だけ。TOF は反射の位置だけ)。

    以前は Kα1 の位置しか見ていなかったので、Kα2 が分かれる高角の強い反射では、Kα2 の位置の
    残差(強度の合わない反射の Kα2、計算に入っていない Kα2)を「相の反射で説明できないピーク」
    とし、d 値も Kα1 の波長で出していた(レビュー 2026-12-16 RB-5)。
    """
    tt1 = np.concatenate([pk.two_theta for pk in res.peaks]) if res.peaks else np.zeros(0)
    inst = h.instrument
    refl, refl_wl, refl_parent = [tt1], [np.zeros(len(tt1))], [tt1]
    parts: dict[str, list[FloatArray]] = {
        k: [] for k in ("position", "tolerance", "parent", "max_height", "min_height", "wavelength")
    }
    names: list[str] = []
    modeled: list[bool] = []
    if isinstance(inst, CWInstrument) and len(tt1):
        rad = inst.radiation
        refl_wl = [np.full(len(tt1), rad.wavelength)]
        d = np.concatenate([pk.d for pk in res.peaks])
        fwhm = np.concatenate([pk.fwhm for pk in res.peaks])
        for wl, _ratio in rad.wavelengths[1:]:
            refl.append(_line_positions(h, d, wl))
            refl_wl.append(np.full(len(d), wl))
            refl_parent.append(tt1)
        resid = h.data.y - res.y_calc
        parent_net = np.interp(tt1, res.x, h.data.y - res.y_background, left=0.0, right=0.0)
        parent_resid = np.maximum(np.interp(tt1, res.x, resid, left=0.0, right=0.0), 0.0)
        for name, wl, ratio in _characteristic_lines(rad):
            pos = _line_positions(h, d, wl)
            # 親の反射をはさんだ反対側にも同じくらいの残差があれば、線ではなくピークの形のずれ
            mirror = np.maximum(np.interp(2.0 * tt1 - pos, res.x, resid, left=0.0, right=0.0), 0.0)
            parts["position"].append(pos)
            parts["tolerance"].append(LINE_POSITION_TOL * np.maximum(fw, fwhm))
            parts["parent"].append(tt1)
            parts["max_height"].append(LINE_MAX_RATIO[name] * parent_net)
            parts["min_height"].append(2.0 * np.maximum(ratio * parent_resid, mirror))
            parts["wavelength"].append(np.full(len(d), wl))
            names += [name] * len(d)
            modeled += [ratio > 0.0] * len(d)
    refl_all, wl_all = np.concatenate(refl), np.concatenate(refl_wl)
    parent_all = np.concatenate(refl_parent)
    ok = np.isfinite(refl_all)

    def cat(key: str) -> FloatArray:
        return np.concatenate(parts[key]) if parts[key] else np.zeros(0)

    return _Lines(
        refl_all[ok],
        wl_all[ok],
        parent_all[ok],
        cat("position"),
        cat("tolerance"),
        cat("parent"),
        cat("max_height"),
        cat("min_height"),
        cat("wavelength"),
        names,
        modeled,
    )


def _boxcar(a: np.ndarray, half: int) -> np.ndarray:
    """端を繰り返して埋める移動平均(窓 2 half + 1)。"""
    n = 2 * half + 1
    if n <= 1 or len(a) < n:
        return a.copy()
    padded = np.pad(a, (half, half), mode="edge")
    return np.asarray(np.convolve(padded, np.ones(n) / n, mode="valid"))


def _gauss(x: np.ndarray, center: float, fwhm: float, height: float) -> np.ndarray:
    sigma = max(fwhm, 1e-9) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    return np.asarray(height * np.exp(-0.5 * ((x - center) / sigma) ** 2))


def find_residual_features(
    project: Project,
    hist: int = 0,
    *,
    min_sigma: float = 8.0,
    min_fraction: float = 0.04,
    hump_min_fraction: float = 0.01,
    max_peaks: int = 12,
    max_humps: int = 6,
) -> ResidualFeatures:
    """残差の未同定ピークとこぶを探す(候補を返すだけで、プロジェクトは変えない)。

    Args:
        project, hist: 対象(最後の計算結果 `HistogramEntry.result` を使う。無ければ計算する)
        min_sigma: 残差が統計誤差の何倍以上なら拾うか
        min_fraction: 鋭いピークの残差が正味の最大強度の何割以上なら拾うか
        hump_min_fraction: こぶの高さが正味の最大強度の何割以上なら拾うか。こぶは平滑化した残差で
            見る(雑音は min_sigma で既に抑えてある)ので鋭いピークより低くてよい。背景の多項式が
            こぶを半分吸ったあとの残りは最強ピークの 1〜3% で、それでも Rwp には大きく効く
            (COD 2240592 の Ba(ClO4)2: ハンプ無し 11.5%、ハンプ有り 7.0%)
        max_peaks, max_humps: 返す数の上限(高い順)
    """
    h = project.histograms[hist]
    res = h.result
    if res is None or len(res.x) != len(h.data.x):
        res = project.calculate(hist)
    unit = " μs" if h.is_tof else "°"
    m = h.mask()
    # 代表のピーク幅: 強い反射(最大の 10% 以上)の FWHM の中央値。弱い高角反射まで含めた中央値は
    # 幅の大きい反射に引きずられる(opXRD の Li2TeC2 で 1.1°。本当のピーク幅は 0.2°)
    fw_all = np.zeros(0)
    if res.peaks:
        strong = [
            pk.fwhm[pk.intensity_total >= 0.1 * pk.intensity_total.max()]
            for pk in res.peaks
            if len(pk.intensity_total) and pk.intensity_total.max() > 0
        ]
        fw_all = np.concatenate(strong) if strong else np.concatenate([pk.fwhm for pk in res.peaks])
    fw_all = fw_all[np.isfinite(fw_all) & (fw_all > 0)]
    n_in = int(np.count_nonzero(m))
    if n_in < 10:
        return ResidualFeatures(hist, float(np.median(fw_all)) if len(fw_all) else 0.0, 1.0, unit)
    x = res.x[m]
    yo = h.data.y[m]
    yc = res.y_calc[m]
    yb = res.y_background[m]
    step = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
    step = max(step, 1e-9)
    fw = float(np.median(fw_all)) if len(fw_all) else 10.0 * step
    fw = max(fw, 2.5 * step)
    net = yo - yb
    net_max = float(net.max()) if len(net) else 1.0
    if not np.isfinite(net_max) or net_max <= 0:
        net_max = max(float(yo.max()), 1.0)
    weight = h.data.weight[m] if h.data.weight is not None else None
    if weight is not None and np.all(weight > 0):
        sig = 1.0 / np.sqrt(weight)
    else:
        sig = np.sqrt(np.maximum(yo, 1.0))
    resid = yo - yc
    d_obs = observed_d_spacing(h, x)
    ln = _lines(h, res, fw)
    refl = ln.refl
    lam1 = h.instrument.radiation.wavelength if isinstance(h.instrument, CWInstrument) else 0.0
    feats = ResidualFeatures(hist, fw, net_max, unit)

    # 1) こぶ: 前後 10 FWHM ずつで平滑化した残差の、幅 4 FWHM を超える山
    k = max(round(10.0 * fw / step), 3)
    sm = _boxcar(resid, k)
    sig_sm = sig / math.sqrt(2 * k + 1)
    span = float(x[-1] - x[0])
    n = len(x)
    i = k
    while i < n - k:
        v = sm[i]
        if (
            v >= max(min_sigma * sig_sm[i], hump_min_fraction * net_max)
            and v >= sm[i - k : i + k + 1].max()
        ):
            hv = 0.5 * v
            a = i
            while a > 0 and sm[a] > hv:
                a -= 1
            b = i
            while b < n - 1 and sm[b] > hv:
                b += 1
            width = float(x[b] - x[a])
            if 4.0 * fw < width < 0.5 * span and not any(
                abs(hm.center - x[i]) < 0.5 * (hm.fwhm + width) for hm in feats.humps
            ):
                feats.humps.append(ResidualHump(hist, float(x[i]), width, float(v)))
            i = b + 1
            continue
        i += 1
    feats.humps.sort(key=lambda hm: -hm.height)
    del feats.humps[max_humps:]

    # 2) 鋭いピーク: こぶを引いた残差の局所最大(窓 2 FWHM)
    r2 = resid.copy()
    for hm in feats.humps:
        r2 -= _gauss(x, hm.center, hm.fwhm, hm.height)
    half = max(round(fw / step), 2)
    for i in range(half, n - half):
        v = r2[i]
        if v < max(min_sigma * sig[i], min_fraction * net_max):
            continue
        if v < r2[i - half : i + half + 1].max():
            continue
        calc_here = float(yc[i] - yb[i])
        nearest: float | None = None
        near = False
        wl_near = lam1
        if len(refl):
            j = int(np.argmin(np.abs(refl - x[i])))
            near = abs(float(refl[j]) - x[i]) < 1.5 * fw
            wl_near = float(ln.refl_wavelength[j])
            # 一覧に出すのは、その線を出す反射の Kα1 の位置(反射の一覧と突き合わせられる)
            parent = float(ln.refl_parent[j])
            nearest = parent if math.isfinite(parent) else float(refl[j])
        unindexed = not (near and calc_here > 0.5 * v)
        # 計算が残差の半分に満たなくても、反射の位置にあって 1 割以上あれば、未同定ではなく強度の
        # 合わない反射(下で、Kα2・Kβ の線ではないと分かったあとに決める)。以前は半分以上だけを
        # 見ていて、選択配向で 3 倍以上強くなった反射(石膏の (020) など)を「相の反射で説明
        # できないピーク。第二相なら CIF を追加」と案内していた
        weak = near and calc_here > UNINDEXED_CALC_FRACTION * v
        d_here = float(d_obs[i])
        line, line_modeled = "", False
        if unindexed or wl_near != lam1:
            # Kα1 の反射では説明できない山。強い反射の Kα2・Kβ の線の位置にあって、計算がその線を
            # 説明していない(入っていない、強度比が足りない)なら、未同定ではなくその線とする
            off = np.abs(ln.position - x[i])
            hit = (off < ln.tolerance) & (v <= ln.max_height) & (v > ln.min_height)
            if hit.any():
                c = int(np.argmin(np.where(hit, off, np.inf)))
                unindexed = False
                line, line_modeled = ln.name[c], ln.modeled[c]
                nearest = float(ln.parent[c])
                wl_near = float(ln.wavelength[c])
            elif unindexed and weak:
                unindexed = False
            if not unindexed:
                d_here = float(observed_d_spacing(h, [x[i]], wl_near)[0])
        feats.peaks.append(
            ResidualPeak(
                hist,
                float(x[i]),
                float(v),
                float(x[i] - 2.5 * fw),
                float(x[i] + 2.5 * fw),
                float(v / sig[i]) if sig[i] > 0 else float("inf"),
                nearest,
                calc_here / v if v > 0 else 0.0,
                unindexed,
                d_here,
                line,
                line_modeled,
            )
        )
    feats.peaks.sort(key=lambda p: -p.height)
    del feats.peaks[max_peaks:]
    return feats


__all__ = [
    "UNEXPLAINED_COLUMNS",
    "ResidualFeatures",
    "ResidualHump",
    "ResidualPeak",
    "find_residual_features",
    "format_unexplained_peaks",
    "observed_d_spacing",
    "unexplained_peak_rows",
]
