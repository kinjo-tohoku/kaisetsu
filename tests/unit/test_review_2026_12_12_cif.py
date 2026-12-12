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


HEX = """data_hex
_cell_length_a 3.25
_cell_length_b 3.25
_cell_length_c 5.21
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_symmetry_space_group_name_H-M 'P 63 m c'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
_atom_site_B_iso_or_equiv
Zn1 Zn 0.3333 0.6667 0.0 ? 0.6
O1 O 0.3333 0.6667 0.382 ? 0.8
"""


def test_isotropic_and_anisotropic_conversions_on_hexagonal_lattice() -> None:
    """C-15 / CR-8: 等方 ↔ 異方の換算は格子の計量で(六方晶の U12 = U/2)。"""
    from kaisetsu.api import Lattice

    hexa = Lattice.hexagonal(3.25, 5.21)
    uij = hexa.isotropic_uij(0.01)
    assert uij == pytest.approx([0.01, 0.01, 0.01, 0.005, 0.0, 0.0], abs=1e-12)
    assert hexa.u_equivalent(uij) == pytest.approx(0.01)
    tric = Lattice(5.1, 6.2, 7.3, 81.0, 97.0, 106.0)
    assert tric.u_equivalent(tric.isotropic_uij(0.02)) == pytest.approx(0.02)
    # 対角の平均(以前の U_eq)とは違う
    u = [0.01, 0.012, 0.015, 0.004, 0.0, 0.0]
    assert hexa.u_equivalent(u) != pytest.approx(sum(u[:3]) / 3)


def test_b_iso_is_used_when_u_iso_is_unknown(tmp_path: Path) -> None:
    """CR-6: U の列が ? で B の列に値があれば B / (8π²)。以前は U = 0。"""
    import math

    p = tmp_path / "zno.cif"
    p.write_text(HEX, encoding="utf-8")
    st = read_structure(p)
    assert st.sites[0].u_iso == pytest.approx(0.6 / (8 * math.pi**2))
    assert st.sites[1].u_iso == pytest.approx(0.8 / (8 * math.pi**2))


@pytest.mark.parametrize("kind", ["B", "beta"])
def test_anisotropic_b_and_beta_are_read(tmp_path: Path, kind: str) -> None:
    """C-14: _atom_site_aniso_B_ij と _atom_site_aniso_beta_ij を U_ij にする(gemmi は U だけ)。"""
    import math

    from kaisetsu.api import Lattice

    lat = Lattice.orthorhombic(5.64, 5.64, 5.64)
    u = [0.01, 0.012, 0.014, 0.0, 0.0, 0.0]
    if kind == "B":
        vals = [8 * math.pi**2 * v for v in u]
    else:
        a_star = [1 / 5.64] * 3
        vals = [2 * math.pi**2 * a_star[0] * a_star[0] * v for v in u]
    loop = (
        "loop_\n_atom_site_aniso_label\n"
        + "".join(f"_atom_site_aniso_{kind}_{o}\n" for o in ("11", "22", "33", "12", "13", "23"))
        + "Na1 "
        + " ".join(f"{v:.8f}" for v in vals)
        + "\n"
    )
    p = tmp_path / "aniso.cif"
    p.write_text(NACL + loop, encoding="utf-8")
    st = read_structure(p)
    na = next(s for s in st.sites if s.label == "Na1")
    assert na.u_aniso is not None and na.u_aniso == pytest.approx(u, abs=1e-7)
    assert lat.u_equivalent(na.u_aniso) == pytest.approx(0.012)


@pytest.mark.parametrize(
    ("symbol", "expect"),
    [("H2O", "H"), ("B11", "B"), ("Ow", "O"), ("NH4", None), ("O2-", "O2-")],
)
def test_type_symbols_that_are_not_elements(
    tmp_path: Path, symbol: str, expect: str | None
) -> None:
    """CR-7: 元素でない type_symbol を黙って別の元素にしない(NH4 → ニホニウムはエラー)。"""
    text = NACL.replace("Cl1 Cl ", f"Cl1 {symbol} ")
    p = tmp_path / "t.cif"
    p.write_text(text, encoding="utf-8")
    notes: list[str] = []
    if expect is None:
        with pytest.raises(ValueError, match="元素として"):
            read_structure(p, warnings=notes)
        return
    st = read_structure(p, warnings=notes)
    assert next(s for s in st.sites if s.label == "Cl1").species == expect
    assert any(symbol in n for n in notes) == (expect != symbol)


def test_shelxl_site_symmetry_order_column_is_not_flagged(tmp_path: Path) -> None:
    """CR-5: SHELXL-97 の _atom_site_symmetry_multiplicity はサイト対称の位数(NaCl の 4a で 48)。"""
    text = NACL.replace(
        "_atom_site_U_iso_or_equiv\n",
        "_atom_site_U_iso_or_equiv\n_atom_site_symmetry_multiplicity\n",
    )
    text = text.replace("0 0 0 0.01\n", "0 0 0 0.01 48\n").replace(
        "0.5 0.5 0.5 0.01\n", "0.5 0.5 0.5 0.01 48\n"
    )
    p = tmp_path / "shelx.cif"
    p.write_text(text, encoding="utf-8")
    notes: list[str] = []
    st = read_structure(p, warnings=notes)
    assert len(st.sites) == 2 and not any("多重度" in n for n in notes)


def test_phase_names_round_trip_and_odd_name_fields(tmp_path: Path) -> None:
    """CR-10: 引用符・日本語の名前を正しい CIF に書く(ブロック名は ASCII)。複数行・? の名前欄。"""
    from kaisetsu.crystal.cif import write_structure

    st = read_structure(_write(tmp_path / "a.cif", NACL))
    st.name = "O'Brien の化合物"
    out = tmp_path / "out.cif"
    write_structure(st, out)
    head = out.read_text(encoding="utf-8").splitlines()[0]
    assert head.startswith("data_") and head.isascii()
    assert read_structure(out).name == "O'Brien の化合物"
    multi = NACL.replace("_pd_phase_name 'NaCl'", "_pd_phase_name\n;\nHalite\nsecond line\n;")
    assert read_structure(_write(tmp_path / "m.cif", multi)).name == "Halite"
    unknown = NACL.replace(
        "_pd_phase_name 'NaCl'", "_pd_phase_name ?\n_chemical_name_mineral Halite"
    )
    assert read_structure(_write(tmp_path / "u.cif", unknown)).name == "Halite"


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("ops", "axis"),
    [
        (["x,y,z", "-x,-y,z", "-x,-y,-z", "x,y,-z"], "c"),
        (["x,y,z", "-x,y,-z", "-x,-y,-z", "x,-y,z"], "b"),
    ],
)
def test_monoclinic_unique_axis_from_rotations(ops: list[str], axis: str) -> None:
    """CR-12: 単斜晶の unique 軸は 2 回軸の向きから(群が特定できなくても b と決め打ちしない)。"""
    from kaisetsu.api import SpaceGroup

    assert SpaceGroup.from_symops(ops).monoclinic_unique_axis() == axis


CU2O_ORIGIN1 = """data_cu2o
_cell_length_a 4.2696
_cell_length_b 4.2696
_cell_length_c 4.2696
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P n -3 m'
FORMULA
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
O1 OTYPE 0 0 0
Cu1 CUTYPE 0.25 0.25 0.25
"""


@pytest.mark.parametrize(
    ("formula", "o_type", "cu_type"),
    [("_chemical_formula_sum 'Cu2 O'", "O", "Cu"), ("", "O2-", "Cu1+")],
)
def test_origin_choice_uses_formula_or_charge_balance(
    tmp_path: Path, formula: str, o_type: str, cu_type: str
) -> None:
    """CR-11: 原点選択 1 の座標の Cu2O(記号に原点なし)。取り違えると Cu と O のサイトが入れ替わる
    だけで距離が同じなので、組成式か電荷の釣り合いで決める。"""
    text = (
        CU2O_ORIGIN1.replace("FORMULA", formula).replace("OTYPE", o_type).replace("CUTYPE", cu_type)
    )
    st = read_structure(_write(tmp_path / "c.cif", text))
    assert st.multiplicities().tolist() == [2, 4]  # O 2a、Cu 4b


def test_origin_choice_prefers_fewer_atoms_when_distances_tie(tmp_path: Path) -> None:
    """CR-11: 距離で決まらなければ、単位胞の原子数が少ない(特殊位置に乗る)設定。"""
    import gemmi

    from kaisetsu.api import Lattice, SpaceGroup
    from kaisetsu.crystal.atoms import AtomSite
    from kaisetsu.crystal.cif import _choose_origin, _Notes

    sites = [
        AtomSite("Ca", "Ca", [0.0, 0.0, 0.5]),
        AtomSite("W", "W", [0.0, 0.0, 0.0]),
        AtomSite("O", "O", [0.15, 0.0, 0.21]),
    ]
    cands = [gemmi.find_spacegroup_by_name("I 41/a:2"), gemmi.find_spacegroup_by_name("I 41/a:1")]
    sg = _choose_origin(cands, Lattice.tetragonal(5.24, 11.37), sites, [None] * 3, _Notes("t", []))
    assert sg.multiplicity(sites[0].position, lattice=Lattice.tetragonal(5.24, 11.37)) == 4
    assert isinstance(sg, SpaceGroup)
