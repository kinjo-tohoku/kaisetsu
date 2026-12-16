"""コードレビュー(2026-12-16)の結晶学・散乱の回帰テスト。

CR-2(サイト名のパターン文字)、CR-3(重複ラベルと B / β の表)、CR-4(nan / inf の波長)、
CR-5(D / T の原子番号)、CR-7(α = 90° の菱面体格子)。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    ChebyshevBackground,
    CWInstrument,
    PowderData,
    Project,
    Radiation,
)
from kaisetsu.crystal.cif import read_structure
from kaisetsu.crystal.lattice import CrystalSystem, Lattice
from kaisetsu.scattering.xray import XrayScatteringFactors

_CELL = """data_t
_cell_length_a 5
_cell_length_b 6
_cell_length_c 7
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
"""


# ---------------------------------------------------------------- CR-2: サイト名のパターン文字
def test_cif_labels_with_pattern_characters_are_renamed(tmp_path: Path) -> None:
    """CR-2: 'O[1]' のようなラベルは、パラメータ名にしたとき自分自身を選べない。"""
    p = tmp_path / "labels.cif"
    p.write_text(
        _CELL
        + "'O[1]' O 0.11 0.21 0.31\n"
        + "O_1_ O 0.61 0.72 0.83\n"  # 置き換えたあとの名前と重なる
        + "Fe* Fe 0.05 0.45 0.25\n"
        + "'O:a?' O 0.35 0.15 0.65\n"
        + "Fe2 Fe 0.55 0.85 0.45\n",
        encoding="utf-8",
    )
    notes: list[str] = []
    st = read_structure(p, warnings=notes)
    labels = [s.label for s in st.sites]
    assert len(set(labels)) == 5
    assert not any(ch in label for label in labels for ch in ":*?[]")
    assert labels[2:] == ["Fe_", "O_a_", "Fe2"]
    assert sum("O[1]" in n for n in notes) == 1 and any("Fe*" in n for n in notes)

    project = Project()
    project.add_phase(st, name="ph")
    x = np.linspace(20.0, 60.0, 401)
    project.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.004),
        background=ChebyshevBackground([10.0], 20.0, 60.0),
    )
    names = [q.name for q in project.params.select("ph:*:x")]
    assert len(names) == 5
    # 標準手順は選んだパラメータの名前をもう一度パターンとして渡す。どの名前も自分だけを選ぶ
    for name in names:
        assert [q.name for q in project.params.select(name)] == [name]
    project.vary(*names)
    assert {q.name for q in project.params.free()} >= set(names)


# ---------------------------------------------------------------- CR-3: 重複ラベルと B の表
def test_aniso_b_rows_follow_duplicate_labels_in_order(tmp_path: Path) -> None:
    """CR-3: 同じラベルが 2 回ある CIF の B_ij は、表の行を出てくる順に対応させる(U_ij と同じ)。"""
    b1, b2, b3 = (8 * math.pi**2 * u for u in (0.01, 0.05, 0.02))
    aniso = "loop_\n_atom_site_aniso_label\n" + "".join(
        f"_atom_site_aniso_B_{ij}\n" for ij in ("11", "22", "33", "12", "13", "23")
    )
    p = tmp_path / "dup.cif"
    p.write_text(
        _CELL
        + "O O 0.1 0.2 0.3\nO O 0.6 0.7 0.8\nFe Fe 0.05 0.45 0.25\n"
        + aniso
        + f"O {b1} {b1} {b1} 0 0 0\nO {b2} {b2} {b2} 0 0 0\nFe {b3} {b3} {b3} 0 0 0\n",
        encoding="utf-8",
    )
    st = read_structure(p)
    u = {s.label: s.u_aniso for s in st.sites}
    assert set(u) == {"O_1", "O_2", "Fe"}
    assert u["O_1"] is not None and u["O_1"][0] == pytest.approx(0.01)
    assert u["O_2"] is not None and u["O_2"][0] == pytest.approx(0.05)  # 以前は 0.01
    assert u["Fe"] is not None and u["Fe"][0] == pytest.approx(0.02)


# ---------------------------------------------------------------- CR-4: nan / inf の波長
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0, 0.0])
def test_radiation_rejects_non_finite_wavelengths(bad: float) -> None:
    """CR-4: nan は「<= 0」の検査を素通りしていた。"""
    with pytest.raises(ValueError):
        Radiation.xray(bad)
    with pytest.raises(ValueError):
        Radiation.neutron(bad)
    with pytest.raises(ValueError):
        Radiation.xray(1.5406, bad)
    with pytest.raises(ValueError):
        Radiation.xray(1.5406, 1.5444, 0.5, bad, 0.01)
    assert Radiation.xray(1.5406, 1.5444).wavelength2 == pytest.approx(1.5444)


# ---------------------------------------------------------------- CR-5: D / T の原子番号
def test_atomic_number_of_hydrogen_isotopes() -> None:
    """CR-5: D は gemmi が知っている(原子番号 1)。T は読めずに止まっていたので H と同じにする。"""
    tab = XrayScatteringFactors()
    assert tab.atomic_number("D") == 1 and tab.atomic_number("T") == 1
    assert tab.anomalous("T", 1.5406) == tab.anomalous("H", 1.5406)
    assert tab.anomalous("D", 1.5406) == tab.anomalous("H", 1.5406)


# ---------------------------------------------------------------- CR-7: 三方晶の軸の判定
def test_constrained_trigonal_keeps_rhombohedral_axes_at_90_degrees() -> None:
    """CR-7: α = 90° の菱面体格子(立方晶に近い三方晶)を六方軸の格子にしない。"""
    rh = Lattice(5.0, 5.0, 5.0, 90.0, 90.0, 90.0).constrained(CrystalSystem.TRIGONAL)
    assert (rh.a, rh.b, rh.c) == (5.0, 5.0, 5.0)
    assert (rh.alpha, rh.beta, rh.gamma) == (90.0, 90.0, 90.0)
    rh2 = Lattice(5.0, 5.01, 5.02, 60.2, 60.1, 60.0).constrained(CrystalSystem.TRIGONAL)
    assert (rh2.b, rh2.c, rh2.beta, rh2.gamma) == (5.0, 5.0, 60.2, 60.2)
    # 六方軸(γ = 120°、丸めた 119.9995° も)は今までどおり
    hx = Lattice(5.0, 5.0, 13.0, 90.0, 90.0, 119.9995).constrained(CrystalSystem.TRIGONAL)
    assert (hx.a, hx.b, hx.c, hx.gamma) == (5.0, 5.0, 13.0, 120.0)
