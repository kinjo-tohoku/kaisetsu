"""自動探索の手の一覧(ルール表)と、手をプロジェクトに当てる関数(ROADMAP Phase 8)。

手(`Move`)は種類と引数だけのデータにしてある(関数を持たない)。段階 2 で試行を別プロセスで
回すとき、複製したプロジェクト(保存形式の辞書)と一緒にそのまま渡せる。

`propose` が今の状態と問題の一覧から候補を出し、`apply_move` が複製に当てる。当てたあとは
呼び出し側が全部の自由な変数で精密化し、`criteria.judge` で採否を決める。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from kaisetsu.crystal.lattice import CrystalSystem
from kaisetsu.i18n import tr
from kaisetsu.pattern.instrument import CWInstrument, GeometryKind
from kaisetsu.profile.background import ChebyshevBackground

if TYPE_CHECKING:
    from kaisetsu.refine.project import Project
    from kaisetsu.refine.search.assess import Assessment

#: 選択配向(March-Dollase)の軸の候補(結晶系ごと。よく出る板・針の向きから、物理的に自然な順)。
#: 六方晶・三方晶は (001) だけ: 面内の軸 (100)・(110) は等価な反射の平均で c 軸まわりの対称な分布に
#: なり、(001) とほぼ同じモデルになる(Sb2Te3: (001)・(100)・(110) で Rwp 9.48・9.47・9.48%。差の
#: 無い (100) が選ばれて「層状なのに (100)」と紛らわしかった)。(001) で板(r < 1)も c 軸方向の
#: 針(r > 1)も表せる
PO_AXES: dict[CrystalSystem, tuple[tuple[int, int, int], ...]] = {
    CrystalSystem.CUBIC: ((1, 0, 0), (1, 1, 1), (1, 1, 0)),
    CrystalSystem.TETRAGONAL: ((0, 0, 1), (1, 0, 0)),
    CrystalSystem.HEXAGONAL: ((0, 0, 1),),
    CrystalSystem.TRIGONAL: ((0, 0, 1),),
    CrystalSystem.ORTHORHOMBIC: ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
    CrystalSystem.MONOCLINIC: ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    CrystalSystem.TRICLINIC: ((1, 0, 0), (0, 1, 0), (0, 0, 1)),
}
#: Sabine の消衰係数の初期値。下限 0 から始めると、消衰が無いときに下限に張り付いたのか
#: 動けなかったのか区別できない。少し正から始め、消衰が無ければ 0 に戻って採られない
EXT_START = 1.0
#: 背景(Chebyshev)の項数をこれより増やさない(多すぎるとピークの裾まで吸う。recipe の
#: ハンプの試行の説明: 20 項でピークの裾を吸い始めた)
MAX_BACKGROUND_TERMS = 16
#: 背景の項を一度に足す数
BACKGROUND_STEP = 4
#: 特異な組・決まらない変数から固定を試す変数の数の上限(組ごと)
MAX_FIX_PER_GROUP = 3
#: 選択配向の r の初期値。r = 1(配向なし)からだと、立方晶では等価な反射の平均で r の微分が
#: 0 になって動かない(cos²α の等価反射の平均が 1/3 になり、dP/dr ∝ 3cos²α − 1 が消える。
#: DyAl2 の (111)・(110) で esd が値の 83・22 倍)。少しずらして始める
MD_START = 0.9


@dataclass(frozen=True)
class Move:
    """探索の手 1 つ(データだけ)。"""

    kind: str
    """po, extinction, asymmetry, roughness, absorption, polarization, hump, background, fix,
    combo"""
    args: tuple[Any, ...] = ()
    title: str = ""
    """ログに出す名前(作ったときの表示の言語。key には使わない)"""
    reason: str = ""
    """この手を試す理由(どの問題・状態から出したか。表示の言語)"""

    @property
    def key(self) -> str:
        if self.kind == "combo":
            return "combo(" + "+".join(m.key for m in self.args) + ")"
        return ":".join([self.kind, *(str(a) for a in self.args)])


def _free_names(project: Project) -> set[str]:
    return {p.name for p in project.params.free()}


def _has(project: Project, name: str) -> bool:
    return name in project.params


def _po_moves(project: Project, free: set[str]) -> list[Move]:
    out: list[Move] = []
    for i, h in enumerate(project.histograms):
        for pname in h.contributions:
            ph = project.phases[pname]
            if ph.uses_f2_table:  # Le Bail / Pawley は強度が自由なので配向は意味が無い
                continue
            name = f"h{i}:{pname}:md_r"
            if not _has(project, name) or name in free:
                continue
            system = ph.structure.spacegroup.crystal_system
            for axis in PO_AXES.get(system, PO_AXES[CrystalSystem.TRICLINIC]):
                hkl = "".join(str(v) for v in axis)
                out.append(
                    Move(
                        "po",
                        (i, pname, axis),
                        tr("選択配向 ({hkl})(h{hist} の {phase})", hkl=hkl, hist=i, phase=pname),
                        tr("板・針状の粒子は平板試料で特定の面が揃い、強度が系統的にずれる"),
                    )
                )
            ext = f"h{i}:{pname}:ext"
            if _has(project, ext) and ext not in free:
                out.append(
                    Move(
                        "extinction",
                        (i, pname),
                        tr("消衰(Sabine、h{hist} の {phase})", hist=i, phase=pname),
                        tr("結晶粒が大きいと強い反射ほど弱くなる(配向と紛れやすいので比べる)"),
                    )
                )
    return out


def _instrument_moves(project: Project, free: set[str], neg_adp: bool) -> list[Move]:
    out: list[Move] = []
    for i, h in enumerate(project.histograms):
        if h.is_tof or not isinstance(h.instrument, CWInstrument):
            continue
        sh = f"h{i}:inst:sh_l"
        if _has(project, sh) and sh not in free:
            out.append(
                Move(
                    "asymmetry",
                    (i,),
                    tr("非対称(軸発散 SH/L、h{hist})", hist=i),
                    tr("低角のピークの裾の非対称"),
                )
            )
        if not neg_adp:
            continue
        # 負の U は強度の角度依存の誤り(表面粗さ・吸収・偏光)を U が吸っていることが多い
        kind = h.sample.kind
        rough = f"h{i}:sample:rough_a"
        if kind is GeometryKind.BRAGG_BRENTANO and _has(project, rough) and rough not in free:
            out.append(
                Move(
                    "roughness",
                    (i,),
                    tr("表面粗さ(h{hist})", hist=i),
                    tr("負の U(平板の表面粗さを U が吸う)"),
                )
            )
        mu = f"h{i}:sample:mu_r"
        if kind is GeometryKind.DEBYE_SCHERRER and _has(project, mu) and mu not in free:
            out.append(
                Move(
                    "absorption",
                    (i,),
                    tr("吸収 μR(h{hist})", hist=i),
                    tr("負の U(吸収を U が吸う)"),
                )
            )
        pol = f"h{i}:inst:pol"
        rad = h.instrument.radiation
        if rad.is_xray and _has(project, pol) and pol not in free:
            out.append(
                Move(
                    "polarization",
                    (i,),
                    tr("偏光(h{hist})", hist=i),
                    tr("負の U(偏光の仮定の誤りを U が吸う)"),
                )
            )
    return out


def _background_moves(project: Project, a: Assessment) -> list[Move]:
    out: list[Move] = []
    for i, h in enumerate(project.histograms):
        bg = h.background
        if not isinstance(bg, ChebyshevBackground):
            continue
        n = len(bg.coefficients)
        if n + BACKGROUND_STEP > MAX_BACKGROUND_TERMS:
            continue
        out.append(
            Move(
                "background",
                (i, BACKGROUND_STEP),
                tr("背景の項を {n} → {m}(h{hist})", n=n, m=n + BACKGROUND_STEP, hist=i),
                tr("背景の形が合っていない"),
            )
        )
    for issue in a.of_kind("hump"):
        hist, center, fwhm, height, lower = issue.data
        out.append(
            Move(
                "hump",
                (int(hist), round(center, 3), round(fwhm, 3), round(height, 3), round(lower, 4)),
                tr("非晶質のこぶ({issue})", issue=issue.message),
                tr("残差に広いこぶ(ガラスキャピラリ・非晶質成分)"),
            )
        )
    return out


def _fix_moves(project: Project, a: Assessment, free: set[str]) -> list[Move]:
    out: list[Move] = []
    seen: set[str] = set()

    def add(name: str, why: str) -> None:
        if name in free and name not in seen:
            seen.add(name)
            out.append(Move("fix", (name,), tr("{name} を固定", name=name), why))

    for issue in a.of_kind("undetermined", "insensitive", "at_bound"):
        add(issue.target, issue.message)
    for issue in a.of_kind("degenerate", "position_corr"):
        for name in issue.target.split(",")[:MAX_FIX_PER_GROUP]:
            add(name, issue.message)
    return out


def propose(project: Project, a: Assessment) -> list[Move]:
    """今の状態と問題の一覧から、試す手の候補を出す(順番は試す順)。"""
    free = _free_names(project)
    neg_adp = bool(a.of_kind("neg_adp"))
    moves = _fix_moves(project, a, free)
    moves += _instrument_moves(project, free, neg_adp)
    moves += _po_moves(project, free)
    moves += _background_moves(project, a)
    return moves


def apply_move(project: Project, move: Move) -> None:
    """手をプロジェクトに当てる(変数の vary・モデルの部品を変える。精密化はしない)。"""
    k, args = move.kind, move.args
    if k == "combo":
        for m in args:
            apply_move(project, m)
        return
    if k == "po":
        i, pname, axis = args
        pc = project.histograms[i].contributions[pname]
        pc.march_dollase_axis = (int(axis[0]), int(axis[1]), int(axis[2]))
        name = f"h{i}:{pname}:md_r"
        project.params[name].value = MD_START
        project.params.apply_all()
        project.vary(name)
        return
    if k == "extinction":
        i, pname = args
        name = f"h{i}:{pname}:ext"
        project.params[name].value = EXT_START
        project.params.apply_all()
        project.vary(name)
        return
    if k in ("asymmetry", "roughness", "absorption", "polarization"):
        (i,) = args
        tail = {
            "asymmetry": "inst:sh_l",
            "roughness": "sample:rough_a",
            "absorption": "sample:mu_r",
            "polarization": "inst:pol",
        }[k]
        project.vary(f"h{i}:{tail}")
        return
    if k == "background":
        i, add = args
        h = project.histograms[i]
        bg = h.background
        assert isinstance(bg, ChebyshevBackground)
        h.background = ChebyshevBackground(
            np.concatenate([bg.coefficients, np.zeros(int(add))]), bg.x_min, bg.x_max
        )
        project.build_parameters()  # vary の旗は名前で引き継がれる
        project.vary(f"h{i}:bkg:*")
        return
    if k == "hump":
        i, center, fwhm, height, lower = args
        project.add_hump(int(i), float(center), max(float(fwhm), float(lower)), float(height))
        n = len(project.histograms[int(i)].humps) - 1
        project.params[f"h{i}:hump{n}:fwhm"].limit(lower=float(lower))
        project.vary(f"h{i}:hump{n}:*")
        return
    if k == "fix":
        (name,) = args
        project.fix(name)
        return
    raise ValueError(f"知らない手の種類です: {k}")
