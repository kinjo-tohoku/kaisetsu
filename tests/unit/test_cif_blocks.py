"""CIF のデータブロックの選び方: 同じ名前のブロックが複数ある、相が 2 つ以上ある。"""

from __future__ import annotations

from pathlib import Path

import pytest

from kaisetsu.crystal.cif import _rename_duplicate_blocks, read_structure

PHASE = """_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {a}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M '{sg}'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
{atoms}
"""
NACL = PHASE.format(a=5.64, sg="F m -3 m", atoms="Na1 Na 0 0 0 0.01\nCl1 Cl 0.5 0.5 0.5 0.01")
VANADIUM = PHASE.format(a=3.03, sg="I m -3 m", atoms="V1 V 0 0 0 0.005")
#: FullProf が複数相の精密化で書く CIF の形: 先頭と、2 つ目以降の相の前に data_global がある
TWO_PHASES = (
    'data_global\n_audit_creation_method "FullProf Suite"\n'
    f"data_nucl\n{NACL}"
    "data_global\n"
    f"data_V\n{VANADIUM}"
)


def test_repeated_block_names_are_read(tmp_path: Path) -> None:
    """同じ名前のブロック(data_global)が繰り返されるファイルは、以前は読めなかった。"""
    path = tmp_path / "two_phases.cif"
    path.write_text(TWO_PHASES, encoding="utf-8")
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    assert [s.label for s in st.sites] == ["Na1", "Cl1"]
    assert st.lattice.a == pytest.approx(5.64)
    # 2 つ目の相があることを知らせる。名前を指定すれば読める
    assert any("2 個" in n and "nucl" in n and "V" in n for n in notes)
    second = read_structure(path, block="V")
    assert [s.label for s in second.sites] == ["V1"]
    assert second.lattice.a == pytest.approx(3.03)


def test_one_structure_block_gives_no_note_about_blocks(tmp_path: Path) -> None:
    path = tmp_path / "one_phase.cif"
    path.write_text(f"data_global\n_publ_section_title 'test'\ndata_I\n{NACL}", encoding="utf-8")
    notes: list[str] = []
    read_structure(path, warnings=notes)
    assert not any("データブロック" in n for n in notes)


def test_rename_duplicate_blocks() -> None:
    text = (
        "data_global\n_a 1\n"
        "DATA_Global\n_a 2\n"
        "data_global_2\n_a 3\n"
        "data_x\n_note\n;\ndata_global\n;\n"
        "  data_global  # 3 つ目\n"
    )
    renamed = _rename_duplicate_blocks(text).splitlines()
    headings = [ln for ln in renamed if ln.strip().lower().startswith("data_")]
    assert headings == [
        "data_global",
        "DATA_Global_2",
        "data_global_2_2",  # 付け直した名前と重なる元の名前も付け直す
        "data_x",
        "data_global",  # セミコロンの文章の中はそのまま
        "  data_global_3  # 3 つ目",
    ]
    unique = "data_a\n_a 1\ndata_b\n_a 2\n"
    assert _rename_duplicate_blocks(unique) == unique


def test_other_errors_are_still_reported(tmp_path: Path) -> None:
    """ブロックの名前を付け直しても読めないファイル(同じ項目が 2 回)は、これまでどおり断る。"""
    path = tmp_path / "broken.cif"
    path.write_text(f"data_a\n_cell_length_a 1\n_cell_length_a 2\ndata_a\n{NACL}", encoding="utf-8")
    with pytest.raises(ValueError, match="解釈できません"):
        read_structure(path)
