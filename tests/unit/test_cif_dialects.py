"""いろいろなソフトが書く CIF の書き方: 公開されている実物の CIF で読めなかった・読み違えた形。

元のファイルは同梱せず、同じ形を手で書いたもので確かめる(Zenodo の計算・実験のデータ、FullProf の
書き出し。記録は docs/validation/cif_real_files.md)。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kaisetsu.crystal.cif import _quote_multiword_values, read_structure

HEAD = """_cell_length_a 5.64
_cell_length_b 5.64
_cell_length_c 5.64
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
"""
FM3M = "_symmetry_space_group_name_H-M 'F m -3 m'\n"
ATOMS = """loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na1 Na 0 0 0
Cl1 Cl 0.5 0.5 0.5
"""
NACL = "data_nacl\n" + HEAD + FM3M + ATOMS


def _read(tmp_path: Path, text: str) -> tuple[list[tuple[str, str]], str, list[str]]:
    path = tmp_path / "t.cif"
    path.write_text(text, encoding="utf-8")
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    return [(s.label, s.species) for s in st.sites], st.spacegroup.hm, notes


@pytest.mark.parametrize(
    ("label", "symbol", "element"),
    [
        ("OAl", "Unknown", "O"),
        ("O1W", "Wat", "O"),
        ("Si12", "Dummy", "Si"),
        # 全部大文字の 2 文字は 2 文字の元素(元素記号の列が無いときの gemmi の読み方と同じ)。
        # 以前は先頭の 1 文字で決めていて、SI1 が S、CA1 が C になった
        ("SI1", "Unknown", "Si"),
        ("CA1", "Unknown", "Ca"),
        ("OW1", "Unknown", "O"),
        ("HA", "Unknown", "H"),
        # 英語の元素名なら、ラベルによらずその元素
        ("SI1", "Silicon", "Si"),
        ("HO1", "Hydrogen", "H"),
        # 先頭の 2 文字が別の元素になる名前(gemmi の読み方では Ca、Ni、Co、Ti)
        ("CD1", "CARBON", "C"),
        ("N1", "Nitrogen", "N"),
        ("Cu1", "Copper", "Cu"),
        ("Sn1", "Tin", "Sn"),
        ("M1", "aluminum", "Al"),
    ],
)
def test_type_symbol_that_is_a_word_uses_the_label(
    label: str, symbol: str, element: str, tmp_path: Path
) -> None:
    """元素記号の欄が語のとき、先頭の 1 文字の元素(Unknown → U)にせず、語かラベルから決める。"""
    text = NACL.replace("Cl1 Cl ", f"{label} {symbol} ")
    sites, _sg, notes = _read(tmp_path, text)
    assert sites[1] == (label, element)
    assert any(symbol in n and element in n for n in notes)


def test_atom_table_without_labels(tmp_path: Path) -> None:
    """ラベルの列が無い原子の表(元素記号と座標だけ)。以前は「原子サイトがありません」。"""
    atoms = "loop_\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n"
    atoms += "_atom_site_fract_z\nNa 0 0 0\nCl 0.5 0.5 0.5\n"
    sites, _sg, notes = _read(tmp_path, "data_x\n" + HEAD + FM3M + atoms)
    assert sites == [("Na1", "Na"), ("Cl2", "Cl")]
    assert any("ラベル" in n for n in notes)


def test_missing_symmetry_is_read_as_p1(tmp_path: Path) -> None:
    """対称性が何も書かれていない CIF(計算の出力に多い)は P 1 として読み、知らせる。"""
    sites, sg, notes = _read(tmp_path, "data_x\n" + HEAD + ATOMS)
    assert sg == "P 1" and len(sites) == 2
    assert any("P 1 とみなしました" in n for n in notes)


BAD_OPERATIONS = "loop_\n_space_group_symop_operation_xyz\n'x, y, z'\n'x+2/3t, y+1/3t, z+1/3t'\n"


def test_unreadable_symmetry_operations(tmp_path: Path) -> None:
    """読めない対称操作: 記号があればそれを使って知らせる。無ければ理由を出して断る(落ちない)。"""
    _sites, sg, notes = _read(tmp_path, "data_x\n" + HEAD + FM3M + BAD_OPERATIONS + ATOMS)
    assert sg == "F m -3 m"
    assert any("対称操作を解釈できない" in n for n in notes)
    path = tmp_path / "no_name.cif"
    path.write_text("data_x\n" + HEAD + BAD_OPERATIONS + ATOMS, encoding="utf-8")
    with pytest.raises(ValueError, match="対称操作を解釈できません"):
        read_structure(path)


@pytest.mark.parametrize(
    "heading", ["data_refined_a.res in Pbca", "data_'CIF file proposed by someone'"]
)
def test_block_heading_with_spaces_or_quotes(heading: str, tmp_path: Path) -> None:
    sites, _sg, _notes = _read(tmp_path, NACL.replace("data_nacl", heading))
    assert len(sites) == 2


def test_unquoted_value_with_several_words(tmp_path: Path) -> None:
    name = "_chemical_name_systematic   catena-(bis(m2-glycyl-N,N',O)-nickel(II) heptahydrate)\n"
    sites, _sg, _notes = _read(tmp_path, "data_x\n" + name + HEAD + FM3M + ATOMS)
    assert len(sites) == 2
    # 値が次の行にある項目(注釈だけが同じ行にある)、引用符つきの値、同じ行の 2 つの項目は触らない
    kept = (
        "_pd_spec_mounting          # This field should be\n; ?\n;\n"
        "_a 'two words'\n_b 1 _c 2\n_d 5.64(2)  # two words\n"
    )
    assert _quote_multiword_values(kept) == kept
    assert _quote_multiword_values("_x  two words  # note\n") == '_x  "two words"  # note\n'


def test_repeated_item_keeps_the_first_value(tmp_path: Path) -> None:
    """構造を決めない項目の重複(JANA2020 の電子回折の CIF にある)は、最初の値を使って知らせる。"""
    twice = "_diffrn_radiation_monochromator 'a'\n_diffrn_radiation_monochromator 'b'\n"
    sites, _sg, notes = _read(tmp_path, "data_x\n" + twice + HEAD + FM3M + ATOMS)
    assert len(sites) == 2
    assert any("2 回" in n and "_diffrn_radiation_monochromator" in n for n in notes)
    # 格子定数が違う値で 2 回あるときは、どちらが正しいか決められないので断る
    path = tmp_path / "cell_twice.cif"
    path.write_text("data_x\n_cell_length_a 5.0\n" + HEAD + FM3M + ATOMS, encoding="utf-8")
    with pytest.raises(ValueError, match="解釈できません"):
        read_structure(path)


def test_sites_written_twice_are_merged(tmp_path: Path) -> None:
    """対称操作で重なる原子を別のサイトとして書いたファイル(単位胞の原子を全部並べた表)。

    以前はそのまま対称操作を掛けて、原子が 2 倍・4 倍あるものとして計算していた。
    """
    # F 格子の並進で Na1 と重なる 3 つと、Cl1 と重なる 1 つ
    extra = "Na2 Na 0.5 0.5 0\nNa3 Na 0.5 0 0.5\nNa4 Na 0 0.5 0.5\nCl2 Cl 0 0 0.5\n"
    sites, _sg, notes = _read(tmp_path, "data_x\n" + HEAD + FM3M + ATOMS + extra)
    assert sites == [("Na1", "Na"), ("Cl1", "Cl")]
    merged = [n for n in notes if "まとめました" in n]
    assert len(merged) == 1 and "4 個" in merged[0] and "Na2 (= Na1)" in merged[0]
    assert not any("同じ位置にあり" in n for n in notes)


def test_different_species_at_one_position(tmp_path: Path) -> None:
    """違う元素が同じ位置で占有率の合計が 1 を超えるときは、まとめずに知らせる(混合サイトは別)。"""
    with_occ = ATOMS.replace("_atom_site_fract_z\n", "_atom_site_fract_z\n_atom_site_occupancy\n")
    with_occ = with_occ.replace("Cl1 Cl 0.5 0.5 0.5", "Cl1 Cl 0.5 0.5 0.5 1")
    both = with_occ.replace("Na1 Na 0 0 0", "Na1 Na 0 0 0 1.0\nK1 K 0 0 0 1.0")
    sites, _sg, notes = _read(tmp_path, "data_x\n" + HEAD + FM3M + both)
    assert len(sites) == 3
    assert any("Na1" in n and "K1" in n and "2.00" in n for n in notes)
    mixed = with_occ.replace("Na1 Na 0 0 0", "Na1 Na 0 0 0 0.6\nK1 K 0 0 0 0.4")
    sites, _sg, notes = _read(tmp_path, "data_x\n" + HEAD + FM3M + mixed)
    assert len(sites) == 3
    assert not any("同じ位置" in n or "まとめました" in n for n in notes)


def test_atom_table_without_coordinates(tmp_path: Path) -> None:
    """座標が登録されていない(? だけの行の)原子の表は、原子サイトが無いと断る。"""
    empty = "loop_\n_atom_site_label\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\n"
    path = tmp_path / "no_coordinates.cif"
    path.write_text("data_x\n" + HEAD + FM3M + empty + "? ? ? ?\n", encoding="utf-8")
    with pytest.raises(ValueError, match="原子サイトがありません"):
        read_structure(path)


def test_boundary_atoms_written_on_both_sides_in_p1(tmp_path: Path) -> None:
    """P 1 で、単位胞の境界の原子を両側に書いたファイル(x = 0.03 と 1.03)。"""
    atoms = ATOMS.replace("Na1 Na 0 0 0", "Na1 Na 0.03 0.2 0.1\nNa2 Na 1.03 0.2 0.1")
    sites, sg, notes = _read(
        tmp_path, "data_x\n" + HEAD + "_symmetry_space_group_name_H-M 'P 1'\n" + atoms
    )
    assert sg == "P 1" and sites == [("Na1", "Na"), ("Cl1", "Cl")]
    assert any("まとめました" in n and "Na2 (= Na1)" in n for n in notes)
