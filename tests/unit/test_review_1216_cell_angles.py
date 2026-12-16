"""三方晶の軸の取り方の判定と、丸めて書かれた対称性で決まる角度。

レビュー 2026-12-16 の対応中に確認した点。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kaisetsu.api import AtomSite, Lattice, Project, SpaceGroup, Structure
from kaisetsu.crystal.cif import read_structure

_CIF = """data_corundum
_cell_length_a 4.759
_cell_length_b 4.759
_cell_length_c 12.991
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma {gamma}
_symmetry_space_group_name_H-M 'R -3 c'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Al1 Al 0 0 0.352
O1 O 0.306 0 0.25
"""


@pytest.mark.parametrize("gamma", ["120", "119.999", "119.99", "119.9"])
def test_trigonal_cif_with_rounded_gamma_stays_on_hexagonal_axes(
    tmp_path: Path, gamma: str
) -> None:
    """γ が 120° から少しずれて書かれた六方軸の CIF で、c が a に拘束されない。"""
    path = tmp_path / "al2o3.cif"
    path.write_text(_CIF.format(gamma=gamma), encoding="utf-8")
    proj = Project()
    proj.add_phase(read_structure(path), name="A")
    ps = proj.params
    assert ps["A:cell:c"].tie is None and ps["A:cell:c"].value == pytest.approx(12.991)
    assert ps["A:cell:b"].tie is not None
    assert ps["A:cell:gamma"].locked and ps["A:cell:gamma"].value == 120.0
    assert proj.phases["A"].structure.lattice.gamma == 120.0


def test_rhombohedral_axes_are_still_recognised() -> None:
    st = Structure(
        Lattice(5.128, 5.128, 5.128, 55.28, 55.28, 55.28),
        SpaceGroup.from_symbol("R -3 c:R"),
        [AtomSite("Al", "Al", [0.352, 0.352, 0.352], u_iso=0.003)],
    )
    proj = Project()
    proj.add_phase(st, name="A")
    ps = proj.params
    assert ps["A:cell:c"].tie is not None and ps["A:cell:gamma"].tie is not None
    assert not ps["A:cell:alpha"].locked and ps["A:cell:alpha"].value == pytest.approx(55.28)


def test_rounded_right_angle_is_put_back_to_90() -> None:
    st = Structure(
        Lattice(8.48, 5.40, 6.96, 90.0, 89.99, 90.0),
        SpaceGroup.from_symbol("P n m a"),
        [AtomSite("Pb", "Pb", [0.188, 0.25, 0.167], u_iso=0.01)],
    )
    proj = Project()
    proj.add_phase(st, name="A")
    assert proj.params["A:cell:beta"].locked and proj.params["A:cell:beta"].value == 90.0
    # 丸めとは言えないずれ(0.2° 以上)はそのまま
    st2 = Structure(
        Lattice(8.48, 5.40, 6.96, 90.0, 89.5, 90.0),
        SpaceGroup.from_symbol("P n m a"),
        [AtomSite("Pb", "Pb", [0.188, 0.25, 0.167], u_iso=0.01)],
    )
    proj2 = Project()
    proj2.add_phase(st2, name="A")
    assert proj2.params["A:cell:beta"].value == pytest.approx(89.5)
