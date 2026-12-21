"""自動探索の手の一覧(ルール表)と、手をプロジェクトに当てる関数(ROADMAP Phase 8)。

手(`Move`)は種類と引数だけのデータにしてある(関数を持たない)。段階 2 で試行を別プロセスで
回すとき、複製したプロジェクト(保存形式の辞書)と一緒にそのまま渡せる。

`propose` が今の状態と問題の一覧から候補を出し、`apply_move` が複製に当てる。当てたあとは
呼び出し側が全部の自由な変数で精密化し、`criteria.judge` で採否を決める。
"""

from __future__ import annotations

import math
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
#: 選択配向は板(r < 1)と針(r > 1)の両側から試す。同じ軸でも両側が別の谷になる(LaB6 の表面粗さ
#: a のあと: (111) は 0.9 からだと r = 0.83・Rwp 4.03%、1.1 からだと r = 1.23・3.98%。(110) は
#: 0.75・3.99% と 1.30・4.12%。収束条件を厳しくしても同じ谷に落ちる)。片側だけだと軸の順位が
#: 初期値で決まってしまう(外部の検討 2026-12-14)
MD_STARTS = (MD_START, 1.1)
#: 採った選択配向をやめる手を出す範囲: r と 1 の差が esd の DROP_PO_SIGMA 倍以内か DROP_PO_TOL 以内
#: (後から採った別の補正で配向が要らなくなった。LaB6 で表面粗さ b を足すと r は 0.998)
DROP_PO_SIGMA = 2.0
DROP_PO_TOL = 0.02


@dataclass(frozen=True)
class Move:
    """探索の手 1 つ(データだけ)。"""

    kind: str
    """po, drop_po, extinction, asymmetry, roughness, roughness_b, absorption, polarization, hump,
    background, fix, combo, drop(補正をやめて初期値に固定。結果の確かさの点検用)、
    recheck(標準の手順の点検が固定した値をもう一度動かして点検し直す)"""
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
                # 名前は初期値で呼ぶ。立方晶以外では r の微分が r = 1 で消えないので、0.9 から
                # 始めて 1 を越えることがある(Ba(ClO4)2 の (010): 0.9 から r = 1.038)。板・針は
                # 結果の r で言う
                for r0 in MD_STARTS:
                    out.append(
                        Move(
                            "po",
                            (i, pname, axis, r0),
                            tr(
                                "選択配向 ({hkl})、r = {r0} から(h{hist} の {phase})",
                                hkl=hkl,
                                r0=f"{r0:g}",
                                hist=i,
                                phase=pname,
                            ),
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
        kind = h.sample.kind
        rough = f"h{i}:sample:rough_a"
        rough_b = f"h{i}:sample:rough_b"
        # 表面粗さ a を採ったあと(負の U は解けている)も、角度依存の鋭さ b を試す。b = 1 のままだと
        # 形が合わず、残ったずれを選択配向が吸うことがある(LaB6: a のあと (110) の配向で Rwp 3.99%、
        # b を足すと配向なしで 3.86%、そこに配向を足しても r は 1 に戻る。外部の検討 2026-12-14)
        if (
            kind is GeometryKind.BRAGG_BRENTANO
            and rough in free
            and _has(project, rough_b)
            and rough_b not in free
        ):
            out.append(
                Move(
                    "roughness_b",
                    (i,),
                    tr("表面粗さの角度依存 b(h{hist})", hist=i),
                    tr(
                        "表面粗さ a だけでは強度の角度依存の形が合わないことがある"
                        "(b は a と強く相関する)"
                    ),
                )
            )
        if not neg_adp:
            continue
        # 負の U は強度の角度依存の誤り(表面粗さ・吸収・偏光)を U が吸っていることが多い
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


def _drop_moves(project: Project, free: set[str]) -> list[Move]:
    """採った選択配向のうち、r が 1(配向なし)とほとんど変わらなくなったものをやめる手。"""
    out: list[Move] = []
    for i, h in enumerate(project.histograms):
        for pname in h.contributions:
            name = f"h{i}:{pname}:md_r"
            if name not in free:
                continue
            p = project.params[name]
            esd = p.esd if p.esd is not None and math.isfinite(p.esd) else 0.0
            if abs(p.value - 1.0) <= max(DROP_PO_SIGMA * esd, DROP_PO_TOL):
                out.append(
                    Move(
                        "drop_po",
                        (i, pname),
                        tr(
                            "選択配向をやめる(h{hist} の {phase}、r = {r:.3f})",
                            hist=i,
                            phase=pname,
                            r=p.value,
                        ),
                        tr("r が 1(配向なし)とほとんど変わらない"),
                    )
                )
    return out


def _fix_moves(
    project: Project, a: Assessment, free: set[str], skip: set[str] | None = None
) -> list[Move]:
    out: list[Move] = []
    seen: set[str] = set(skip or ())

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


def _drop_variants(project: Project, free: set[str]) -> list[Move]:
    """いま動かしている補正を 1 つずつやめる手(補正の変数を初期値に戻して固定する)。"""
    out: list[Move] = []

    def add(title: str, names: list[str]) -> None:
        used = [n for n in names if n in free]
        values: list[float] = []
        for n in used:
            p = project.params[n]
            v = p.initial if p.initial is not None else p.neutral_value
            if v is None:
                return
            values.append(float(v))
        if used:
            out.append(
                Move(
                    "drop",
                    (tuple(used), tuple(values)),
                    tr("{title} を使わない", title=title),
                    tr("この補正が無いと、ほかの値がどれだけ変わるかを見る"),
                )
            )

    for i, h in enumerate(project.histograms):
        if f"h{i}:inst:sh_l" in free:
            add(tr("非対称(軸発散 SH/L、h{hist})", hist=i), [f"h{i}:inst:sh_l"])
        rough, rough_b = f"h{i}:sample:rough_a", f"h{i}:sample:rough_b"
        if rough in free:
            add(tr("表面粗さ(h{hist})", hist=i), [rough, rough_b])
        if rough_b in free:
            add(tr("表面粗さの角度依存 b(h{hist})", hist=i), [rough_b])
        if f"h{i}:sample:mu_r" in free:
            add(tr("吸収 μR(h{hist})", hist=i), [f"h{i}:sample:mu_r"])
        if f"h{i}:inst:pol" in free:
            add(tr("偏光(h{hist})", hist=i), [f"h{i}:inst:pol"])
        for pname, pc in h.contributions.items():
            if f"h{i}:{pname}:md_r" in free:
                hkl = "".join(str(v) for v in pc.march_dollase_axis)
                add(
                    tr("選択配向 ({hkl})(h{hist} の {phase})", hkl=hkl, hist=i, phase=pname),
                    [f"h{i}:{pname}:md_r"],
                )
            if f"h{i}:{pname}:ext" in free:
                add(
                    tr("消衰(Sabine、h{hist} の {phase})", hist=i, phase=pname),
                    [f"h{i}:{pname}:ext"],
                )
    return out


#: 標準の手順の点検(`Recipe._structure_check`)が見る、サイトのパラメータの名前の末尾
_SITE_TAILS = ("x", "y", "z", "uiso", "u11", "u22", "u33", "u12", "u13", "u23")


def recheck_moves(project: Project) -> list[Move]:
    """標準の手順の点検が出発の値に固定した原子座標・変位パラメータを、もう一度動かす手。

    点検は、補正を足す前のモデルで決まらなかった値を固定する。選択配向のある試料では、配向を
    入れる前は変位パラメータが強度のずれを吸って大きな値になり、点検が出発の値に戻す。配向を
    採ったあとなら決まるので、補正を採るたびに動かし直して点検し直す((001) 配向 r = 0.35 の
    合成データ: 固定のままだと 3 サイトとも CIF の 0.010 Å²、動かし直すと 0.013〜0.017 Å² で、
    本当の値は 0.015 Å²)。格子定数は対象にしない(流れた格子定数を動かし直すと、また流れる)。
    """
    names = tuple(
        sorted(
            name
            for name in project.undetermined
            if name in project.params
            and not project.params[name].is_free
            and not project.params[name].locked
            and project.params[name].tie is None
            and name.count(":") == 2
            and name.split(":")[0] in project.phases
            and name.rsplit(":", 1)[1] in _SITE_TAILS
        )
    )
    if not names:
        return []
    return [
        Move(
            "recheck",
            (names,),
            tr("点検が固定した原子座標・変位パラメータをもう一度動かす"),
            tr("補正を採る前のモデルで決まらなかった値は、補正を採ると決まることがある"),
        )
    ]


def correction_variants(project: Project, a: Assessment) -> list[Move]:
    """補正モデルを変えた比べ方に使う手: 使っている補正をやめる手と、使っていない補正を足す手。

    `propose` と違って、問題(負の U など)の有無によらず、当てはまる補正を全部出す。結果の確かさの
    点検(`reliability.stability_check`)が、補正の選び方で構造の値がどれだけ変わるかを見るのに使う。
    """
    free = _free_names(project)
    return (
        _drop_variants(project, free)
        + _instrument_moves(project, free, True)
        + _po_moves(project, free)
        + _background_moves(project, a)
    )


def propose(project: Project, a: Assessment) -> list[Move]:
    """今の状態と問題の一覧から、試す手の候補を出す(順番は試す順)。"""
    free = _free_names(project)
    neg_adp = bool(a.of_kind("neg_adp"))
    moves = _drop_moves(project, free)
    # やめる手を出した配向の r は「決まらない」でも固定の手を重ねて出さない(r が 1 のまま残るだけ)
    dropped = {f"h{m.args[0]}:{m.args[1]}:md_r" for m in moves}
    moves += _fix_moves(project, a, free, dropped)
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
        i, pname, axis = args[:3]
        r0 = float(args[3]) if len(args) > 3 else MD_START
        pc = project.histograms[i].contributions[pname]
        pc.march_dollase_axis = (int(axis[0]), int(axis[1]), int(axis[2]))
        name = f"h{i}:{pname}:md_r"
        project.params[name].value = r0
        project.params.apply_all()
        project.vary(name)
        return
    if k == "drop_po":
        i, pname = args
        name = f"h{i}:{pname}:md_r"
        project.params[name].value = 1.0
        project.params.apply_all()
        project.fix(name)
        return
    if k == "drop":
        names, values = args
        for name, value in zip(names, values, strict=True):
            project.params[name].value = float(value)
        project.params.apply_all()
        project.fix(*names)
        return
    if k == "extinction":
        i, pname = args
        name = f"h{i}:{pname}:ext"
        project.params[name].value = EXT_START
        project.params.apply_all()
        project.vary(name)
        return
    if k in ("asymmetry", "roughness", "roughness_b", "absorption", "polarization"):
        (i,) = args
        tail = {
            "asymmetry": "inst:sh_l",
            "roughness": "sample:rough_a",
            "roughness_b": "sample:rough_b",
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
    if k == "recheck":
        # 動かし直すだけ。精密化のあとの点検は、試行の側(`engine._recheck`)がやる
        (names,) = args
        project.vary(*names)
        return
    raise ValueError(f"知らない手の種類です: {k}")
