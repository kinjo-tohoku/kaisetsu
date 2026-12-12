"""「直前の精密化の前に戻す」(GUI の Ctrl+Z)のためのモデルの状態。

パラメータの値だけでは戻らない変更がある: 標準手順は Kα2 を外したり(Kα2 の強度比はパラメータでは
ない)、残差のこぶを背景のハンプにしたり(パラメータの数が変わる)する。以前の Ctrl+Z は値だけを
戻していたので、Kα2 なしのまま・ハンプが残ったままになり、戻したつもりの計算パターンが精密化前と
違っていた(レビュー 2026-12-12 GM-3)。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from kaisetsu.pattern.instrument import CWInstrument
from kaisetsu.profile.background import GaussianHump

if TYPE_CHECKING:
    from kaisetsu.refine.project import Project
    from kaisetsu.scattering.radiation import Radiation


@dataclass(frozen=True)
class UndoState:
    """パラメータの値、各ヒストグラムの放射線(Kα2 の比を含む)とハンプ。"""

    values: dict[str, float]
    radiations: tuple[Radiation | None, ...]
    humps: tuple[tuple[tuple[float, float, float], ...], ...]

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
        )

    def restore(self, project: Project) -> list[str]:
        """この状態に戻す。値を戻したパラメータの名前を返す(`Project.restore` と同じ)。

        取ったあとにヒストグラムが増えていたら、増えた分はそのまま。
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
        return project.restore(self.values)


__all__ = ["UndoState"]
