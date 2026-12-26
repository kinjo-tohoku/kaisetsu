"""距離・結合角のソフト拘束(restraint)。

回折データだけでは決まりにくい量(実験室 X 線での軽原子の座標など)に、化学的に分かっている
結合距離や結合角を「目標値 ± 標準偏差」として足す。拘束 1 つにつき残差

    r = √f (g_calc − g_target) / σ

を最小二乗の残差の末尾に加える(g は距離 [Å] か角度 [°]、f は拘束全体の重み)。回折データの残差
√w (y_o − y_c) と同じ「標準偏差を単位にしたずれ」なので、f = 1 なら拘束 1 つがデータ 1 点と同じ
重さになる。値を固定する拘束(constraint)と違って、データが強く言えば目標から離れられる。

回折データの R 因子と χ² には拘束の残差を入れない(データとの合い方と、拘束からのずれを別々に
報告する)。標準不確かさは拘束を含めたヤコビアンから出すので、拘束を掛けた分だけ小さくなる。

出典: J. Waser, Acta Cryst. 16, 1091-1094 (1963)(最小二乗に観測方程式として足す拘束)。
Ch. Baerlocher, "Restraints and constraints in Rietveld refinement", in The Rietveld Method
(ed. R. A. Young, Oxford University Press, 1993) 10 章。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from kaisetsu.i18n import tr

if TYPE_CHECKING:
    from kaisetsu.crystal.structure import Structure
    from kaisetsu.refine.project import Project

FloatArray = npt.NDArray[np.float64]

#: 距離の拘束の標準偏差の既定 [Å](SHELXL の DFIX の既定と同じ)
DEFAULT_DISTANCE_SIGMA = 0.02
#: 結合角の拘束の標準偏差の既定 [°]
DEFAULT_ANGLE_SIGMA = 2.0
#: 結合の候補を探す距離の上限の既定 [Å]
DEFAULT_MAX_DISTANCE = 2.6
#: これより近い像は同じ原子とみなす [Å]
SAME_ATOM = 0.05
#: 拘束からのずれがこの σ を超えたら知らせる
LARGE_DEVIATION = 3.0


@dataclass(frozen=True)
class AtomRef:
    """拘束に使う原子: サイトのラベルと、どの像か(対称操作の番号と格子並進)。"""

    label: str
    symop: int = 0
    """空間群の対称操作の番号(`SpaceGroup.operations` の添字。0 は恒等)"""
    cell: tuple[int, int, int] = (0, 0, 0)

    def position(self, structure: Structure) -> FloatArray:
        """この像の分率座標。"""
        site = structure.site(self.label)
        ops = structure.spacegroup.operations
        if not 0 <= self.symop < len(ops):
            raise ValueError(
                tr("拘束の対称操作の番号 {symop} が空間群にありません", symop=self.symop)
            )
        pos = np.asarray(ops[self.symop].apply(site.position), dtype=np.float64)
        return pos + np.asarray(self.cell, dtype=np.float64)

    def code(self) -> str:
        """CIF の対称操作の符号("3_655": 3 番目の操作、a に +1)。恒等で並進なしなら "."。"""
        if self.symop == 0 and self.cell == (0, 0, 0):
            return "."
        return f"{self.symop + 1}_" + "".join(str(5 + int(t)) for t in self.cell)

    def text(self) -> str:
        code = self.code()
        return self.label if code == "." else f"{self.label}[{code}]"

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "symop": int(self.symop), "cell": [int(t) for t in self.cell]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AtomRef:
        cell = d.get("cell", (0, 0, 0))
        return cls(
            str(d["label"]), int(d.get("symop", 0)), (int(cell[0]), int(cell[1]), int(cell[2]))
        )


@dataclass(frozen=True)
class Restraint:
    """距離(原子 2 つ)か結合角(原子 3 つ、真ん中が頂点)のソフト拘束。"""

    kind: str
    """ "distance" か "angle" """
    phase: str
    atoms: tuple[AtomRef, ...]
    target: float
    """目標値(距離は Å、角度は °)"""
    sigma: float
    """標準偏差(目標値と同じ単位)"""

    def __post_init__(self) -> None:
        if self.kind not in ("distance", "angle"):
            raise ValueError(tr("拘束の種類は distance か angle です: {kind!r}", kind=self.kind))
        need = 2 if self.kind == "distance" else 3
        if len(self.atoms) != need:
            raise ValueError(tr("拘束の原子の数が違います({n} 個要ります)", n=need))
        if not (math.isfinite(self.sigma) and self.sigma > 0.0):
            raise ValueError(tr("拘束の標準偏差は正の数にしてください: {sigma}", sigma=self.sigma))
        if not math.isfinite(self.target):
            raise ValueError(tr("拘束の目標値が数ではありません: {target}", target=self.target))

    @property
    def unit(self) -> str:
        return "Å" if self.kind == "distance" else "°"

    def label(self) -> str:
        """ "S–O1"、"O1–S–O2[3_655]" の形の名前。"""
        return "–".join(a.text() for a in self.atoms)

    def value(self, structure: Structure) -> float:
        """今の構造での距離 [Å] か角度 [°]。"""
        g = structure.lattice.metric_tensor
        pos = [a.position(structure) for a in self.atoms]
        if self.kind == "distance":
            d = pos[1] - pos[0]
            return float(math.sqrt(max(float(d @ g @ d), 0.0)))
        u = pos[0] - pos[1]
        v = pos[2] - pos[1]
        nu = math.sqrt(max(float(u @ g @ u), 0.0))
        nv = math.sqrt(max(float(v @ g @ v), 0.0))
        if nu == 0.0 or nv == 0.0:
            raise ValueError(tr("結合角の拘束 {name} の原子が重なっています", name=self.label()))
        cos = float(u @ g @ v) / (nu * nv)
        return math.degrees(math.acos(min(max(cos, -1.0), 1.0)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "phase": self.phase,
            "atoms": [a.to_dict() for a in self.atoms],
            "target": float(self.target),
            "sigma": float(self.sigma),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Restraint:
        return cls(
            str(d["kind"]),
            str(d["phase"]),
            tuple(AtomRef.from_dict(a) for a in d["atoms"]),
            float(d["target"]),
            float(d["sigma"]),
        )


@dataclass(frozen=True)
class RestraintRow:
    """拘束 1 つの今の状態。"""

    restraint: Restraint
    value: float
    """今の構造での値"""

    @property
    def deviation(self) -> float:
        """(今の値 − 目標) / σ。"""
        return (self.value - self.restraint.target) / self.restraint.sigma

    def text(self) -> str:
        r = self.restraint
        kind = tr("距離") if r.kind == "distance" else tr("結合角")
        digits = 4 if r.kind == "distance" else 2
        return tr(
            "{kind} {name}({phase}): {value} {unit}"
            "(目標 {target} ± {sigma}、ずれ {deviation:+.1f}σ)",
            kind=kind,
            name=r.label(),
            phase=r.phase,
            value=f"{self.value:.{digits}f}",
            unit=r.unit,
            target=f"{r.target:.{digits}f}",
            sigma=f"{r.sigma:g}",
            deviation=self.deviation,
        )


@dataclass(frozen=True)
class RestraintReport:
    """拘束の報告: 拘束ごとの今の値と、回折データ・拘束それぞれの残差二乗和。"""

    rows: tuple[RestraintRow, ...]
    weight: float
    ssq_data: float
    """回折データの Σw(y_o − y_c)²(拘束を含まない)"""

    @property
    def ssq_restraints(self) -> float:
        """拘束の Σ[(g_calc − g_target)/σ]²(重み f を掛ける前)。"""
        return float(sum(r.deviation**2 for r in self.rows))

    @property
    def large(self) -> list[RestraintRow]:
        return [r for r in self.rows if abs(r.deviation) > LARGE_DEVIATION]

    def lines(self) -> list[str]:
        if not self.rows:
            return []
        out = [
            tr(
                "ソフト拘束 {n} 個(重み {weight:g}): 回折データの残差二乗和 {data:.4g}、"
                "拘束の残差二乗和 {restraints:.3g}",
                n=len(self.rows),
                weight=self.weight,
                data=self.ssq_data,
                restraints=self.ssq_restraints,
            )
        ]
        out.extend("  " + r.text() for r in self.rows)
        return out


def restraint_values(project: Project) -> FloatArray:
    """全部の拘束の今の値(距離 [Å]、角度 [°])。相やサイトが無ければ ValueError。"""
    out = np.zeros(len(project.restraints), dtype=np.float64)
    for k, r in enumerate(project.restraints):
        if r.phase not in project.phases:
            raise ValueError(
                tr("拘束 {name} の相 {phase} がありません", name=r.label(), phase=r.phase)
            )
        try:
            out[k] = r.value(project.phases[r.phase].structure)
        except KeyError:
            raise ValueError(
                tr("拘束 {name} の原子が相 {phase} にありません", name=r.label(), phase=r.phase)
            ) from None
    return out


def restraint_residuals(project: Project) -> FloatArray:
    """拘束の残差 √f (g_calc − g_target) / σ(拘束が無ければ長さ 0)。"""
    if not project.restraints:
        return np.zeros(0, dtype=np.float64)
    values = restraint_values(project)
    target = np.array([r.target for r in project.restraints], dtype=np.float64)
    sigma = np.array([r.sigma for r in project.restraints], dtype=np.float64)
    weight = math.sqrt(max(float(project.restraint_weight), 0.0))
    return np.asarray(weight * (values - target) / sigma, dtype=np.float64)


def _variables_of_phases(project: Project, phases: set[str]) -> set[str]:
    """相 phases のパラメータと、それらが従属している主(連鎖の先、別の相のものも)の名前。"""
    params = project.params
    found: set[str] = set()
    todo = [q.name for q in params if q.name.split(":", 1)[0] in phases]
    while todo:
        name = todo.pop()
        if name in found or name not in params:
            continue
        found.add(name)
        tie = params[name].tie
        if tie is not None:
            todo.extend(tie.masters)
    return found


def restraint_jacobian(project: Project) -> FloatArray:
    """拘束の残差の、自由な変数についての微分 (拘束の数, 自由な変数の数)。

    拘束は構造だけの関数なので、拘束のある相の値を動かす変数(その相の格子定数と座標、それらが
    従っている別の相の変数)だけを中心差分で動かす。従属するパラメータ(拘束された座標など)は
    `evaluate_ties` で一緒に動く。
    """
    from kaisetsu.refine.jacobian import _set_value

    free = project.params.free()
    n = len(project.restraints)
    jac = np.zeros((n, len(free)), dtype=np.float64)
    if n == 0:
        return jac
    # 拘束のある相の座標が別の相の座標に従っていると、動かすのは別の相の変数。相の名前だけで
    # 選ぶと、その列が 0 になる
    names = _variables_of_phases(project, {r.phase for r in project.restraints})
    for col, p in enumerate(free):
        if p.name not in names:
            continue
        v0 = float(p.value)
        step = float(p.step) if p.step > 0.0 else 1.0e-4
        _set_value(project, p, v0 + step)
        plus = restraint_residuals(project)
        _set_value(project, p, v0 - step)
        minus = restraint_residuals(project)
        _set_value(project, p, v0)
        jac[:, col] = (plus - minus) / (2.0 * step)
    return jac


def restraint_report(project: Project) -> RestraintReport:
    """拘束ごとの今の値と、回折データ・拘束それぞれの残差二乗和。"""
    values = restraint_values(project)
    rows = tuple(RestraintRow(r, float(v)) for r, v in zip(project.restraints, values, strict=True))
    ssq = 0.0
    if rows and (project.histograms or project.pdf_datasets):
        r = project.residuals()
        ssq = float(r @ r)
    return RestraintReport(rows, float(project.restraint_weight), ssq)


# ---------------------------------------------------------------- 候補を探す
def _images(
    structure: Structure,
    center: FloatArray,
    label: str,
    max_distance: float,
    cache: dict[object, FloatArray] | None = None,
) -> list[tuple[float, AtomRef]]:
    """center から max_distance 以内にある、サイト label の像(距離の近い順)。

    cache は、同じ構造について続けて呼ぶときに渡す空の辞書(並進の表と、サイトごとの対称操作の
    像を覚えておく)。全部の対称操作をまとめて計算する。操作ごと・呼び出しごとに作り直すと、サイトと
    操作の多い構造で遅い(サイト 58 個・操作 192 個で、短い結合を探すのに 13.5 秒 → 1.8 秒)。
    """
    lat = structure.lattice
    g = lat.metric_tensor
    if cache is None:
        cache = {}
    shortest = min(lat.a, lat.b, lat.c)
    reach = min(math.ceil(max_distance / shortest) + 1, 4)
    shifts = cache.get(("shifts", reach))
    if shifts is None:
        shifts = np.array(
            [
                (i, j, k)
                for i in range(-reach, reach + 1)
                for j in range(-reach, reach + 1)
                for k in range(-reach, reach + 1)
            ],
            dtype=np.float64,
        )
        cache[("shifts", reach)] = shifts
    base = cache.get(("site", label))
    if base is None:
        rot = cache.get("rot")
        trans = cache.get("trans")
        if rot is None or trans is None:
            ops = structure.spacegroup.operations
            rot = cache["rot"] = np.array([op.rot for op in ops], dtype=np.float64)
            trans = cache["trans"] = np.array([op.trans for op in ops], dtype=np.float64)
        base = rot @ np.asarray(structure.site(label).position, dtype=np.float64) + trans
        cache[("site", label)] = base
    found: list[tuple[float, AtomRef]] = []
    seen: list[FloatArray] = []
    # 単位胞の中に寄せてから並進を振る(並進の番号を小さく保つ)
    wrap = np.floor(base - center + 0.5)
    pos = (base - wrap)[:, None, :] + shifts[None, :, :]
    d = pos - center
    # 速い式でおおまかに絞り、残った候補だけを元の式で計算する(丸めの違いで、同じ長さの像の
    # 並びや、境目の採否が変わらないように)
    rough = np.einsum("nsi,nsi->ns", d @ g, d)
    hits = np.nonzero(rough <= (max_distance + 1.0e-6) ** 2)
    near = d[hits]
    exact = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", near, g, near), 0.0))
    for n, k, dist_nk in zip(*hits, exact, strict=True):
        if dist_nk > max_distance:
            continue
        p = pos[n, k]
        # 特殊位置では別の操作が同じ像を作る。同じ場所は 1 回だけ
        if any(float((p - q) @ g @ (p - q)) < SAME_ATOM**2 for q in seen):
            continue
        seen.append(p)
        cell = tuple(round(float(v)) for v in (shifts[k] - wrap[n]))
        found.append((float(dist_nk), AtomRef(label, int(n), (cell[0], cell[1], cell[2]))))
    return sorted(found, key=lambda t: t[0])


def find_distances(
    structure: Structure, max_distance: float = DEFAULT_MAX_DISTANCE
) -> list[tuple[AtomRef, AtomRef, float, int]]:
    """結合の候補: 各サイトから max_distance 以内にある原子の像。

    Returns:
        (中心の原子, 相手の像, 距離 [Å], 同じ長さの本数) の一覧。中心のサイトから見て同じサイトへの
        同じ長さの結合(対称性で等価)は 1 つにまとめ、本数を付ける。サイト A から B と、B から A の
        両方が出る(どちらを中心にしても選べるように)。
    """
    out: list[tuple[AtomRef, AtomRef, float, int]] = []
    cache: dict[object, FloatArray] = {}
    for site in structure.sites:
        center = np.asarray(site.position, dtype=np.float64)
        origin = AtomRef(site.label)
        for other in structure.sites:
            groups: list[tuple[float, AtomRef, int]] = []
            for dist, ref in _images(structure, center, other.label, max_distance, cache):
                if dist < SAME_ATOM:
                    continue  # 自分自身
                for k, (d0, ref0, count) in enumerate(groups):
                    if abs(dist - d0) < 1.0e-4:
                        groups[k] = (d0, ref0, count + 1)
                        break
                else:
                    groups.append((dist, ref, 1))
            out.extend((origin, ref, dist, count) for dist, ref, count in groups)
    return sorted(out, key=lambda t: (structure_index(structure, t[0].label), t[2]))


def structure_index(structure: Structure, label: str) -> int:
    for k, s in enumerate(structure.sites):
        if s.label == label:
            return k
    return len(structure.sites)


def find_angles(
    structure: Structure, max_distance: float = DEFAULT_MAX_DISTANCE
) -> list[tuple[AtomRef, AtomRef, AtomRef, float]]:
    """結合角の候補: 各サイトを頂点に、max_distance 以内の原子 2 つが作る角。

    Returns:
        (端の原子の像, 頂点の原子, もう一方の端の像, 角度 [°]) の一覧。同じサイトの組で同じ角度
        (対称性で等価)のものは 1 つにまとめる。
    """
    out: list[tuple[AtomRef, AtomRef, AtomRef, float]] = []
    g = structure.lattice.metric_tensor
    cache: dict[object, FloatArray] = {}
    for site in structure.sites:
        center = np.asarray(site.position, dtype=np.float64)
        vertex = AtomRef(site.label)
        near: list[tuple[AtomRef, FloatArray, float]] = []
        for other in structure.sites:
            for dist, ref in _images(structure, center, other.label, max_distance, cache):
                if dist >= SAME_ATOM:
                    near.append((ref, ref.position(structure) - center, dist))
        seen: list[tuple[str, str, float]] = []
        for i in range(len(near)):
            for j in range(i + 1, len(near)):
                a, u, du = near[i]
                c, v, dv = near[j]
                cos = float(u @ g @ v) / (du * dv)
                angle = math.degrees(math.acos(min(max(cos, -1.0), 1.0)))
                key = tuple(sorted((a.label, c.label)))
                if any(
                    k[0] == key[0] and k[1] == key[1] and abs(k[2] - angle) < 1e-3 for k in seen
                ):
                    continue
                seen.append((key[0], key[1], angle))
                out.append((a, vertex, c, angle))
    return out


def nearest_image(
    structure: Structure, center: AtomRef, label: str, *, skip: Sequence[AtomRef] = ()
) -> AtomRef:
    """center にいちばん近い、サイト label の像(center 自身と skip の像は除く)。"""
    origin = center.position(structure)
    g = structure.lattice.metric_tensor
    skipped = [s.position(structure) for s in skip]
    lat = structure.lattice
    reach = 2.0 * max(lat.a, lat.b, lat.c)
    for dist, ref in _images(structure, origin, label, reach):
        if dist < SAME_ATOM:
            continue
        pos = ref.position(structure)
        if any(float((pos - q) @ g @ (pos - q)) < SAME_ATOM**2 for q in skipped):
            continue
        return ref
    raise ValueError(tr("サイト {label} の像が近くに見つかりません", label=label))


__all__ = [
    "DEFAULT_ANGLE_SIGMA",
    "DEFAULT_DISTANCE_SIGMA",
    "DEFAULT_MAX_DISTANCE",
    "AtomRef",
    "Restraint",
    "RestraintReport",
    "RestraintRow",
    "find_angles",
    "find_distances",
    "nearest_image",
    "restraint_jacobian",
    "restraint_report",
    "restraint_residuals",
    "restraint_values",
]
