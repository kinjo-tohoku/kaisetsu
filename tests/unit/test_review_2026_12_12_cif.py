"""コードレビュー(2026-12-12)の CIF の読み込みの回帰テスト(CR-2、CR-3、CR-4)。

記録: docs/validation/review_2026-12-12.md。
"""

from __future__ import annotations

import codecs
from pathlib import Path

import pytest

from kaisetsu.crystal.cif import read_structure

# GSAS2CIF / GSAS-II の書く形: 先頭は論文の情報だけのブロック、構造は 2 つ目
NACL = """data_global
_publ_section_title 'test'

data_I
_cell_length_a 5.64
_cell_length_b 5.64
_cell_length_c 5.64
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'F m -3 m'
_pd_phase_name 'NaCl'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
Na1 Na 0 0 0 0.01
Cl1 Cl 0.5 0.5 0.5 0.01
"""


def _drop_line(text: str, start: str) -> str:
    return "".join(ln for ln in text.splitlines(keepends=True) if not ln.startswith(start))


def test_structure_is_read_from_the_block_with_atoms(tmp_path: Path) -> None:
    p = tmp_path / "gsas2cif.cif"
    p.write_text(NACL, encoding="utf-8")
    st = read_structure(p)  # CR-2: 以前は「原子サイトがありません」
    assert len(st.sites) == 2 and st.lattice.a == pytest.approx(5.64)
    assert read_structure(p, block="I").lattice.a == pytest.approx(5.64)


def test_missing_cell_tags(tmp_path: Path) -> None:
    q = tmp_path / "no_b.cif"
    q.write_text(_drop_line(NACL, "_cell_length_b"), encoding="utf-8")
    with pytest.raises(ValueError, match="_cell_length_b"):
        read_structure(q)  # CR-3: 以前は b = 1 Å のまま黙って読んだ
    r = tmp_path / "no_beta.cif"
    r.write_text(_drop_line(NACL, "_cell_angle_beta"), encoding="utf-8")
    notes: list[str] = []
    st = read_structure(r, warnings=notes)
    assert st.lattice.beta == pytest.approx(90.0)
    assert any("_cell_angle_beta" in s for s in notes)


@pytest.mark.parametrize("encoding", ["utf-8-bom", "utf-16", "cp932", "latin-1"])
def test_cif_encodings(tmp_path: Path, encoding: str) -> None:
    name = "Natriumchlorid é" if encoding == "latin-1" else "塩化ナトリウム"
    text = NACL.replace("_pd_phase_name 'NaCl'", f"_chemical_name_common '{name}'")
    if encoding == "utf-8-bom":
        raw = codecs.BOM_UTF8 + text.encode("utf-8")
    else:
        raw = text.encode(encoding)
    f = tmp_path / "enc.cif"
    f.write_bytes(raw)
    st = read_structure(f)  # CR-4: 以前は解釈エラーか UnicodeDecodeError
    assert len(st.sites) == 2
    assert name in st.name
