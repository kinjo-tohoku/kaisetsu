"""CIF から決める相の名前: データベースの番号ではなく組成式にする。"""

from __future__ import annotations

from pathlib import Path

from kaisetsu.crystal.cif import _formula_counts, _formula_name, _looks_like_id, read_structure

CIF = """data_{block}
{extra}
_chemical_formula_sum 'Cl Na'
_cell_length_a 5.64
_cell_length_b 5.64
_cell_length_c 5.64
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F m -3 m'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Na Na 0 0 0
Cl Cl 0.5 0.5 0.5
"""


def _name(tmp_path: Path, block: str, extra: str = "") -> str:
    path = tmp_path / "x.cif"
    path.write_text(CIF.format(block=block, extra=extra), encoding="utf-8")
    return read_structure(path).name


def test_numeric_block_name_becomes_the_formula(tmp_path: Path, data_dir: Path) -> None:
    """COD の CIF(data_1000055)の相が「1000055」ではなく「LaB6」になる。

    番号のままだと、パラメータ名が「1000055:La:uiso」、注意が「相 1000055 の格子定数が…」になる。
    """
    assert read_structure(data_dir / "lab6" / "LaB6_COD1000055.cif").name == "LaB6"
    assert _name(tmp_path, "9008678") == "NaCl"
    assert _name(tmp_path, "53815-ICSD") == "NaCl"


def test_names_given_in_the_cif_are_kept(tmp_path: Path, data_dir: Path) -> None:
    # 名前のタグがあればそれを使う(番号のブロック名でも)
    assert _name(tmp_path, "9008678", "_chemical_name_mineral Halite") == "Halite"
    # 番号でないブロック名はそのまま
    assert _name(tmp_path, "my_sample") == "my_sample"
    assert read_structure(data_dir / "fap" / "fluorapatite_COD9001232.cif").name == "Fluorapatite"
    assert read_structure(data_dir / "pbso4" / "PbSO4-Wyckoff.cif").name == "PbSO4"


def test_formula_name_order() -> None:
    """Hill の順("B6 La")を、金属 → 非金属 → 酸素 → ハロゲンの順に並べ直す。"""

    def name(text: str) -> str:
        return _formula_name(_formula_counts(text))

    assert name("B6 La") == "LaB6"
    assert name("O4 Pb S") == "PbSO4"
    assert name("Ca5 F O12 P3") == "Ca5P3O12F"
    assert name("Ce O2") == "CeO2"
    assert name("Si") == "Si"
    # 有機物(C と H がある)は Hill の順のまま
    assert name("C6 H12 O6") == "C6H12O6"
    # 小数の組成
    assert name("Al1.333 Ca2 F9.333 Na1.333") == "Al1.333Ca2Na1.333F9.333"


def test_looks_like_id() -> None:
    assert _looks_like_id("1000055") and _looks_like_id("12345-ICSD")
    assert not _looks_like_id("global") and not _looks_like_id("pbso4-phase")
    assert not _looks_like_id("NaCl2") and not _looks_like_id("I")
