"""刻みがピークの幅より粗いデータの注意。

細かく測ったパターンから点を間引いたデータでは、刻みが半値幅の 2 倍を超えると、相の割合が計数に
よらず 1〜2 wt% ずれ、間引く位置でずれ方が変わった(記録: docs/validation/rowles_qpa.md 8 節)。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kaisetsu.api import CWInstrument, PowderData, Project, Radiation, SampleGeometry, Structure


def _project(data_dir: Path, step: float) -> Project:
    x = np.arange(35.0, 150.0, step)
    inst = CWInstrument(Radiation.xray(1.5405929), u=0.004, v=-0.003, w=0.004, x=0.02, y=0.03)
    p = Project()
    p.add_histogram(PowderData(x, np.full_like(x, 100.0)), inst, SampleGeometry(), n_background=1)
    p.add_phase(Structure.from_cif(str(data_dir / "pdf" / "Ni.cif")), name="Ni")
    p.build_parameters()
    return p


def test_points_per_fwhm_follows_the_step(data_dir: Path) -> None:
    fine = _project(data_dir, 0.01).points_per_fwhm(0)
    coarse = _project(data_dir, 0.32).points_per_fwhm(0)
    assert fine is not None and coarse is not None
    assert fine[0] > 5.0 and coarse[0] < 1.0
    # 半値幅は同じモデルなので同じ、刻みだけが違う
    assert abs(fine[1] - coarse[1]) < 1e-9
    assert abs(fine[2] - 0.01) < 1e-9 and abs(coarse[2] - 0.32) < 1e-9


def test_notes_only_when_the_step_is_coarse(data_dir: Path) -> None:
    assert not [n for n in _project(data_dir, 0.01).diagnostics() if "刻み" in n]
    sparse = [n for n in _project(data_dir, 0.32).diagnostics() if "刻み" in n]
    assert len(sparse) == 1 and "ピークの頂上に点が乗るとは限りません" in sparse[0]
    p = _project(data_dir, 0.01)
    found = p.points_per_fwhm(0)
    assert found is not None
    near = [n for n in _project(data_dir, found[1] / 1.5).diagnostics() if "刻み" in n]
    assert len(near) == 1 and "半値幅のあいだに点が 1.5 個しかありません" in near[0]
