"""自動探索の説明: 改善がどの反射に集中したか、新しく動かした変数と強く相関する変数(Phase 8)。

選択配向のような強度の補正は、少数の反射の強度のずれを吸うだけでも有意になる。LaB6 の実験室データ
(`data/public/lab6`)では、表面粗さ a のあとの配向の軸の順位を (220) の 1 本が決めていた((110) の
板は改善の 30% が (220)、(111) の板は 4% で代わりに (210) が 36%。外部の検討 2026-12-14、
`docs/validation/auto_search.md` 4 節)。採った理由に「どの反射で良くなったか」と「何と強く相関して
いるか」を添えて、初心者が配向をそのまま信じないようにする。
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from kaisetsu.reflections.modulated import satellite_suffix

if TYPE_CHECKING:
    from kaisetsu.refine.project import Project

#: 同じ位置とみなして 1 組にまとめる反射の間隔(FWHM に対する比。立方晶の (221) と (300) のような
#: d の等しい反射、分けて見られないほど重なった反射)
MERGE_FWHM = 0.5
#: 点をその反射に割り当てる下限(その反射の寄与の最大値に対する比)。どの反射もこれに届かない点は
#: 「ピークの無いところ」にする
OWN_FRACTION = 0.02
#: 説明に添える強い相関(`FitResult.summary` の 0.9 より厳しくする。表面粗さの a と b は 0.995)
STRONG_CORRELATION = 0.95


@dataclass(frozen=True)
class Focus:
    """改善がいちばん大きかった反射の組。"""

    hist: int
    label: str
    """"(220)"、"(221)+(300)"(相が 2 つ以上なら相の名前を前に付ける)"""
    position: float
    """位置(2θ [°]、組の中で最も強い反射)"""
    share: float
    """組ごとの Σw(y_o − y_c)² の減少のうち、正のものの和に占める割合(0〜1)"""


def hkl_label(hkl: Iterable[int]) -> str:
    """(2, 2, 0) → "(220)"。2 桁の指数があればカンマで区切る。"""
    h = [int(v) for v in hkl]
    sep = "," if any(abs(v) >= 10 for v in h) else ""
    return "(" + sep.join(str(v) for v in h) + ")"


def reflection_groups(
    project: Project, hist: int
) -> tuple[npt.NDArray[np.int64], list[tuple[str, float]]]:
    """点ごとの反射の組の番号(-1 はピークの無いところ)と、組ごとの (ラベル, 位置)。

    各点は、そこで計算の寄与が最も大きい反射に割り当てる(Kα2・非対称の裾も寄与の配列に入って
    いるので、窓を決め打ちするより確か)。位置が FWHM の MERGE_FWHM 倍より近い反射は 1 組にする。
    """
    h = project.histograms[hist]
    res = h.result if h.result is not None else project.calculate(hist)
    n = len(h.data.x)
    owner = np.full(n, -1, dtype=np.int64)
    if h.is_tof:  # TOF の表は寄与の配列が反射と揃っていないことがある。説明は定波長だけ
        return owner, []
    many = len(res.peaks) > 1
    refl: list[tuple[float, float, str, int, int]] = []
    names = list(h.contributions)
    for t, tbl in enumerate(res.peaks):
        if len(tbl.contributions) != len(tbl.hkl):
            continue
        prefix = f"{names[t]} " if many and t < len(names) else ""
        for k in range(len(tbl.hkl)):
            if len(tbl.contributions[k]) == 0:
                continue
            label = prefix + hkl_label(tbl.hkl[k])
            if tbl.satellite is not None:
                label += satellite_suffix(int(tbl.satellite[k])).replace(" ", "")
            refl.append((float(tbl.two_theta[k]), float(tbl.fwhm[k]), label, t, k))
    refl.sort(key=lambda r: r[0])
    groups: list[tuple[str, float]] = []
    members: list[list[str]] = []
    strongest: list[float] = []
    gid: dict[tuple[int, int], int] = {}
    last = -np.inf
    for pos, fwhm, lab, t, k in refl:
        inten = float(res.peaks[t].intensity_total[k]) if len(res.peaks[t].intensity_total) else 0.0
        if groups and pos - last < MERGE_FWHM * max(fwhm, 1e-6):
            g = len(groups) - 1
            if lab not in members[g]:
                members[g].append(lab)
            if inten > strongest[g]:
                strongest[g] = inten
                groups[g] = (groups[g][0], pos)
        else:
            groups.append((lab, pos))
            members.append([lab])
            strongest.append(inten)
            g = len(groups) - 1
        gid[(t, k)] = g
        last = pos
    # 組の中の名前は並べ替える(d の等しい (221) と (300) は丸めの差で順が入れ替わる)
    groups = [
        ("+".join(sorted(m)[:3]) + ("…" if len(m) > 3 else ""), gp[1])
        for m, gp in zip(members, groups, strict=True)
    ]
    best = np.zeros(n)
    for _pos, _fwhm, _lab, t, k in refl:
        tbl = res.peaks[t]
        a, b = int(tbl.window_start[k]), int(tbl.window_stop[k])
        c = tbl.contributions[k]
        if b <= a or len(c) != b - a:
            continue
        seg_best = best[a:b]
        take = (c >= OWN_FRACTION * float(c.max())) & (c > seg_best)
        best[a:b] = np.where(take, c, seg_best)
        owner[a:b] = np.where(take, gid[(t, k)], owner[a:b])
    return owner, groups


def improvement_shares(before: Project, after: Project) -> list[Focus]:
    """before → after で Σw(y_o − y_c)² が減った反射の組を、減った量の多い順に。

    割合は、組ごとの減少のうち正のものの和(ピークの無いところも含む)に対する比。どこかが
    悪くなっても 0〜1 に収まる。減らなかった組は入れない。定波長のヒストグラムだけ。
    """
    found: list[tuple[float, int, str, float]] = []
    gross = 0.0
    for i, (hb, ha) in enumerate(zip(before.histograms, after.histograms, strict=False)):
        if ha.is_tof or len(hb.data.x) != len(ha.data.x):
            continue
        rb = hb.result if hb.result is not None else before.calculate(i)
        ra = ha.result if ha.result is not None else after.calculate(i)
        assert ha.data.weight is not None
        m = ha.mask()
        w = np.where(m, np.maximum(ha.data.weight * ha.weight_factor, 0.0), 0.0)
        y = ha.data.y
        d = w * ((y - rb.y_calc) ** 2 - (y - ra.y_calc) ** 2)
        owner, groups = reflection_groups(after, i)
        sums = np.bincount(owner + 1, weights=d, minlength=len(groups) + 1)
        gross += float(np.sum(np.maximum(sums, 0.0)))
        for k, (label, pos) in enumerate(groups, start=1):
            if sums[k] > 0.0:
                found.append((float(sums[k]), i, label, pos))
    if gross <= 0.0:
        return []
    found.sort(key=lambda f: -f[0])
    return [Focus(i, label, pos, s / gross) for s, i, label, pos in found]


def strong_correlations(
    project: Project, names: Iterable[str], threshold: float = STRONG_CORRELATION
) -> list[tuple[str, str, float]]:
    """names の変数と |相関| が threshold 以上の変数の組(直近の精密化の相関行列から、強い順)。"""
    fit = project.last_fit
    if fit is None:
        return []
    index = {n: k for k, n in enumerate(fit.names)}
    targets = [n for n in names if n in index]
    out: list[tuple[str, str, float]] = []
    seen: set[frozenset[str]] = set()
    for n in targets:
        i = index[n]
        for j, other in enumerate(fit.names):
            pair = frozenset((n, other))
            if j == i or pair in seen:
                continue
            c = float(fit.correlation[i, j])
            if abs(c) >= threshold:
                seen.add(pair)
                out.append((n, other, c))
    return sorted(out, key=lambda t: -abs(t[2]))
