"""外部レビュー(2026-12-16)の回帰テスト: 精密化の中心と、状態の保存・復元。

ID は指摘の番号(RA = 精密化の核、P = 同じ範囲の別の指摘、RB = 手順と逐次精密化、
GA / GB = GUI、IO = 入出力、MI = その他)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
    read_powder_data,
)
from kaisetsu.refine.project import HistogramEntry
from kaisetsu.refine.recipe import _tie_uiso_group
from kaisetsu.refine.undo import UndoState


def _pbso4(data_dir: Path, lo: float = 20.0, hi: float = 60.0) -> Project:
    """PbSO4(実験室 X 線、Cu Kα)。Pb が散乱を支配し、O の U_iso は標準手順が共通化する。"""
    proj = Project("pbso4")
    proj.add_phase(Structure.from_cif(str(data_dir / "pbso4" / "PbSO4-Wyckoff.cif")), name="PbSO4")
    proj.add_histogram(
        read_powder_data(data_dir / "pbso4" / "PBSO4.XRA").cropped(lo, hi),
        CWInstrument(Radiation.xray(1.5405, 1.5443, 0.5), u=0.002, v=-0.002, w=0.004),
        SampleGeometry(),
        n_background=3,
    )
    return proj


def _ni(a: float = 3.524) -> Structure:
    return Structure(
        Lattice.cubic(a),
        SpaceGroup.from_symbol("Fm-3m"),
        [AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)],
        name="Ni",
    )


def _nickel(
    end: float = 60.0, w: float = 0.004, start: float = 20.0
) -> tuple[Project, HistogramEntry]:
    """Ni(Cu Kα1、定数背景 10)の計算パターンをそのまま観測にしたプロジェクト。"""
    p = Project()
    p.add_phase(_ni(), name="Ni")
    x = np.linspace(start, end, round((end - start) * 100) + 1)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=w),
        background=ChebyshevBackground([10.0], start, end),
    )
    h.data.y[:] = p.calculate().y_calc
    return p, h


def _o_uiso(proj: Project) -> list[str]:
    return [
        p.name for p in proj.params if p.name.startswith("PbSO4:O") and p.name.endswith(":uiso")
    ]


# ----------------------------------------------------------------------
# RA-2: Ctrl+Z は標準手順の張った拘束・上下限・「精密化」のチェックも戻す
# ----------------------------------------------------------------------
def test_undo_state_restores_ties_limits_and_vary(data_dir: Path) -> None:
    proj = _pbso4(data_dir)
    names = _o_uiso(proj)
    for n, v in zip(names, (0.004, 0.012, 0.020), strict=True):
        proj.params[n].value = v
    proj.params.apply_all()
    proj.vary("h0:bkg:*", names[1])
    before = UndoState.capture(proj)
    values0 = proj.snapshot()
    vary0 = {p.name: p.vary for p in proj.params}
    y0 = proj.calculate(0).y_calc.copy()

    # 標準手順がすること: 軽原子の U_iso を共通にして 0 以上に限り、動かす量を選び直す
    tied = _tie_uiso_group(proj, "PbSO4", [n.split(":")[1] for n in names])
    assert tied is not None
    master, dependents = tied
    proj.fix_all()
    proj.vary("h0:inst:w", master)
    after = UndoState.capture(proj)
    values1 = proj.snapshot()
    vary1 = {p.name: p.vary for p in proj.params}
    assert values1 != values0

    before.restore(proj)
    assert all(proj.params[n].tie is None for n in names)
    assert proj.snapshot() == values0  # 従属にされていたサイトも個別の値に戻る
    assert proj.params[master].min == -0.05 and proj.params[master].min_limit is None
    assert {p.name: p.vary for p in proj.params} == vary0
    assert np.allclose(proj.calculate(0).y_calc, y0)
    # 作り直しても拘束と「0 以上」は戻ってこない
    proj.build_parameters()
    assert all(proj.params[n].tie is None for n in names)
    assert proj.params[master].min == -0.05

    # もう一度(やり直し)で、戻す前の状態に
    after.restore(proj)
    assert all(proj.params[n].tie is not None for n in dependents)
    assert proj.params[master].tie is None
    assert proj.params[master].min == 0.0 and proj.params[master].min_limit == 0.0
    assert proj.snapshot() == values1
    assert {p.name: p.vary for p in proj.params} == vary1


# ----------------------------------------------------------------------
# RA-3: Ctrl+Z は Le Bail の抽出強度の表も戻す
# ----------------------------------------------------------------------
def test_undo_state_restores_extracted_intensities(data_dir: Path) -> None:
    proj = _pbso4(data_dir, 20.0, 40.0)
    proj.start_le_bail("PbSO4")
    before = UndoState.capture(proj)
    table0 = dict(proj.phases["PbSO4"].f2_tables[0])
    rwp0 = proj.rfactors()["total"].rwp

    proj.vary("h0:bkg:*", "h0:inst:w")
    proj.refine(max_cycles=3)
    after = UndoState.capture(proj)
    table1 = dict(proj.phases["PbSO4"].f2_tables[0])
    rwp1 = proj.rfactors()["total"].rwp
    assert table1 != table0 and rwp1 < rwp0

    before.restore(proj)
    assert proj.phases["PbSO4"].f2_tables[0] == table0
    assert proj.rfactors()["total"].rwp == rwp0
    assert not proj.params.free()
    after.restore(proj)
    assert proj.phases["PbSO4"].f2_tables[0] == table1
    assert proj.rfactors()["total"].rwp == rwp1
