"""「直前の精密化の前に戻す」(GUI の Ctrl+Z)のためのモデルの状態。

パラメータの値だけでは戻らない変更がある: 標準手順は Kα2 を外したり(Kα2 の強度比はパラメータでは
ない)、残差のこぶを背景のハンプにしたり(パラメータの数が変わる)する。以前の Ctrl+Z は値だけを
戻していたので、Kα2 なしのまま・ハンプが残ったままになり、戻したつもりの計算パターンが精密化前と
違っていた(レビュー 2026-12-12 GM-3)。

標準手順はほかに、軽原子の U_iso を拘束で共通にして「0 以上」に限り、動かす量(「精密化」の
チェック)を選び直し、Le Bail / Pawley の相では抽出強度の表を更新する。これらも戻さないと、
拘束が残って従属にされたサイトの個別の値が戻らず、表は精密化後の強度のままで、戻したあとの Rwp が
精密化前と合わなかった(レビュー 2026-12-16 RA-2 / RA-3)。逐次精密化の振り直しもこの状態で戻す。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from kaisetsu.pattern.instrument import CWInstrument
from kaisetsu.profile.background import GaussianHump
from kaisetsu.refine.parameters import Tie

if TYPE_CHECKING:
    from kaisetsu.refine.lsq import FitResult
    from kaisetsu.refine.project import Project
    from kaisetsu.scattering.radiation import Radiation

#: 相 → ヒストグラム添字 → 代表 hkl → |F|²
F2Tables = dict[str, dict[int, dict[tuple[int, int, int], float]]]


def _copy_tie(tie: Tie | None) -> Tie | None:
    if tie is None:
        return None
    return Tie(tuple(tie.masters), tuple(tie.coeffs), tie.offset, tie.auto)


@dataclass(frozen=True)
class UndoState:
    """パラメータの値・「精密化」のチェック・拘束・上下限、各ヒストグラムの放射線(Kα2 の比を含む)と
    ハンプ、Le Bail / Pawley の抽出強度の表。"""

    values: dict[str, float]
    radiations: tuple[Radiation | None, ...]
    humps: tuple[tuple[tuple[float, float, float], ...], ...]
    vary: dict[str, bool] = field(default_factory=dict)
    ties: dict[str, Tie | None] = field(default_factory=dict)
    #: 名前 → (min, max, min_limit, max_limit)
    limits: dict[str, tuple[float, float, float | None, float | None]] = field(default_factory=dict)
    f2_tables: F2Tables = field(default_factory=dict)
    #: 標準手順の点検が出発の値に戻して固定したパラメータ(`Project.undetermined`)。戻さないと、
    #: 精密化の前に戻したあとの報告に、前の実行の「決まらなかったので固定」が出続けた
    undetermined: dict[str, float] = field(default_factory=dict)
    #: 標準不確かさと直近の精密化の記録。値を戻すと `Project.restore` がこれらを消すので、
    #: 「戻す」→「もう一度戻す」で精密化のあとに戻ったときに、どこまで決まったかの報告と注意が
    #: 出なくなっていた
    esds: dict[str, float | None] = field(default_factory=dict)
    last_fit: FitResult | None = None
    #: ヒストグラムごとの、重みを計算値から作るかどうか(`HistogramEntry.model_weights`)。
    #: 戻さないと、標準の手順の前に戻したあとの R 因子が、手順が入れた重みのままになる
    model_weights: tuple[bool, ...] = ()

    @classmethod
    def capture(cls, project: Project) -> UndoState:
        return cls(
            values=project.snapshot(),
            radiations=tuple(
                h.instrument.radiation if isinstance(h.instrument, CWInstrument) else None
                for h in project.histograms
            ),
            humps=tuple(
                tuple((g.center, g.fwhm, g.height) for g in h.humps) for h in project.histograms
            ),
            vary={p.name: p.vary for p in project.params},
            ties={p.name: _copy_tie(p.tie) for p in project.params},
            limits={p.name: (p.min, p.max, p.min_limit, p.max_limit) for p in project.params},
            f2_tables={
                name: {i: dict(t) for i, t in ph.f2_tables.items()}
                for name, ph in project.phases.items()
            },
            undetermined=dict(project.undetermined),
            esds={p.name: p.esd for p in project.params},
            last_fit=project.last_fit,
            model_weights=tuple(h.model_weights for h in project.histograms),
        )

    def restore(self, project: Project) -> list[str]:
        """この状態に戻す。値を戻したパラメータの名前を返す(`Project.restore` と同じ)。

        取ったあとにヒストグラム・相・パラメータが増えていたら、増えた分はそのまま。
        """
        rebuild = False
        for h, rad, humps in zip(project.histograms, self.radiations, self.humps, strict=False):
            if rad is not None and isinstance(h.instrument, CWInstrument):
                h.instrument.radiation = rad
            if tuple((g.center, g.fwhm, g.height) for g in h.humps) != humps:
                h.humps[:] = [GaussianHump(c, w, ht) for c, w, ht in humps]
                rebuild = True
        if rebuild:
            project.build_parameters()
        for h, flag in zip(project.histograms, self.model_weights, strict=False):
            if h.model_weights != flag:
                h.model_weights = flag
                h.frozen_weight = None
        params = project.params
        # 拘束は値より先に戻す(`Project.restore` は拘束されていない量の値だけを戻すので、
        # 拘束を外してからでないと、従属にされていたサイトの個別の値が戻らない)
        for p in params:
            if p.name in self.ties:
                tie = self.ties[p.name]
                if tie is None or all(m in params for m in tie.masters):
                    p.tie = _copy_tie(tie)
            if p.name in self.limits:
                p.min, p.max, p.min_limit, p.max_limit = self.limits[p.name]
            if p.name in self.vary:
                p.vary = self.vary[p.name]
        for name, tables in self.f2_tables.items():
            if name in project.phases:
                project.phases[name].f2_tables = {i: dict(t) for i, t in tables.items()}
        names = project.restore(self.values)
        project.undetermined = dict(self.undetermined)
        for p in project.params:
            if p.name in self.esds:
                p.esd = self.esds[p.name]
        project.last_fit = self.last_fit
        return names


__all__ = ["UndoState"]
