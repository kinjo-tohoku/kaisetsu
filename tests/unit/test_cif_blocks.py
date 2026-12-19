"""CIF のデータブロックの選び方と、書式の崩れたファイルの読み方。

同じ名前のブロックが複数ある、相が 2 つ以上ある、見出しだけの loop_ や値の無い項目がある
(どれも FullProf が書く CIF にある)、崩れたブロックを飛ばして残りを読む。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kaisetsu.crystal.cif import (
    _drop_valueless_items,
    _rename_duplicate_blocks,
    _separate_glued_unknowns,
    read_structure,
)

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
    """構造のブロックそのものに直せない誤り(同じ項目が 2 回)があれば、これまでどおり断る。"""
    path = tmp_path / "broken.cif"
    path.write_text(f"data_a\n_cell_length_a 1\n{NACL}", encoding="utf-8")
    with pytest.raises(ValueError, match="解釈できません"):
        read_structure(path)


#: FullProf が 2 つ目以降の相のブロックに書く、見出しだけの loop_ と、値の無い項目
HEADER_ONLY_LOOP = """loop_
    _atom_type_symbol
    _atom_type_scat_length_neutron
    _atom_type_scat_source

# 6. POWDER SPECIMEN AND CRYSTAL DATA

_symmetry_cell_setting
"""


def test_header_only_loops_and_valueless_items_are_repaired(tmp_path: Path) -> None:
    """2 つ目の相のブロックに見出しだけの loop_ があるファイル。以前は全体が読めなかった。"""
    path = tmp_path / "fullprof.cif"
    path.write_text(
        f"data_global\ndata_first\n{NACL}data_global\ndata_second\n{HEADER_ONLY_LOOP}{VANADIUM}",
        encoding="utf-8",
    )
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    assert [s.label for s in st.sites] == ["Na1", "Cl1"]
    assert any("2 個" in n and "second" in n for n in notes)
    assert not any("飛ばしました" in n for n in notes)
    assert [s.label for s in read_structure(path, block="second").sites] == ["V1"]


def test_malformed_block_is_skipped(tmp_path: Path) -> None:
    """直せない崩れ(値の数が合わない loop_)のあるブロックは飛ばして、残りを読み、知らせる。"""
    broken = "loop_\n_refln_index_h\n_refln_index_k\n1 2 3\n"
    path = tmp_path / "one_bad_block.cif"
    path.write_text(f"data_good\n{NACL}data_bad\n{VANADIUM}{broken}", encoding="utf-8")
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    assert [s.label for s in st.sites] == ["Na1", "Cl1"]
    skipped = [n for n in notes if "飛ばしました" in n]
    assert len(skipped) == 1 and "bad" in skipped[0]
    # 読みたい構造のブロックが崩れているときは、その理由を出して断る
    only_bad = tmp_path / "structure_block_bad.cif"
    only_bad.write_text(
        f"data_info\n_publ_section_title 'x'\ndata_bad\n{VANADIUM}{broken}", "utf-8"
    )
    with pytest.raises(ValueError, match=r"解釈できません.*data_bad"):
        read_structure(only_bad)


def test_separate_glued_unknowns(tmp_path: Path) -> None:
    """項目の名前のすぐ後ろに ? が付いた行(FullProf のプロファイルの CIF)。"""
    text = (
        "_diffrn_source                 ?\n_diffrn_measurement_device_type?   \n_note\n;\n_a?\n;\n"
    )
    fixed = _separate_glued_unknowns(text)
    assert fixed.splitlines() == [
        "_diffrn_source                 ?",
        "_diffrn_measurement_device_type ?   ",
        "_note",
        ";",
        "_a?",  # セミコロンの文章の中はそのまま
        ";",
    ]
    path = tmp_path / "glued.cif"
    path.write_text(f"data_x\n_diffrn_measurement_device_type?\n{NACL}", encoding="utf-8")
    assert len(read_structure(path).sites) == 2


def test_drop_valueless_items() -> None:
    text = (
        "data_x\n"
        "_kept_text\n; 次の行からの文章\n;\n"
        "_kept_next_line  # 値は次の行\n'value'\n"
        "_dropped\n\n# 注釈\n"
        "loop_\n_a\n_b\n1 2\n3 4\n"
        "loop_\n_empty_1\n_empty_2\n\n"
        "_after 5\n"
        "_dropped_before_loop\n\nloop_\n_c\n7\n"
        "loop_\n_empty_at_end\n"
    )
    kept = [ln for ln in _drop_valueless_items(text).splitlines() if ln.startswith(("_", "loop_"))]
    assert kept == [
        "_kept_text",
        "_kept_next_line  # 値は次の行",
        "loop_",
        "_a",
        "_b",
        "_after 5",
        "loop_",
        "_c",
    ]
    good = "data_x\nloop_\n_a\n_b\n1 2\n_c 3\n_d\n;\ntext\n;\n"
    assert _drop_valueless_items(good) == good
