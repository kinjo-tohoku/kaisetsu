"""CIF の書き出し: 空白や記号を含むサイトの名前でも、書いた CIF を読み直せる。

以前はサイトの名前を引用符で囲まずに書いていたので、名前に空白のある構造('Pb 1' など。CIF では
引用符で囲めば使える)を書き出すと、表の列がずれて、自分でも読めない CIF になった。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.crystal import AtomSite, Lattice, SpaceGroup, Structure
from kaisetsu.crystal.cif import read_structure, write_structure
from kaisetsu.crystal.modulation import superspace_group

#: 空白、引用符、行頭で特別な意味を持つ字、表の見出しに見える語
LABELS = ["Pb 1", "O'", "#Fe", "_O2", "loop_", "Si;1", 'S"a b']


def _sites(**kw: object) -> list[AtomSite]:
    x = np.linspace(0.05, 0.85, len(LABELS))
    return [
        AtomSite(label, "Fe", [xi, 0.1, 0.2], u_iso=0.005, **kw)  # type: ignore[arg-type]
        for label, xi in zip(LABELS, x, strict=True)
    ]


def _check(st: Structure, path: Path) -> Structure:
    write_structure(st, path)
    back = read_structure(path)
    assert [s.label for s in back.sites] == LABELS
    for a, b in zip(st.sites, back.sites, strict=True):
        np.testing.assert_allclose(b.position, a.position, atol=1e-6)
    return back


@pytest.mark.parametrize("anisotropic", [False, True])
def test_labels_survive_a_round_trip(anisotropic: bool, tmp_path: Path) -> None:
    u = [0.005, 0.006, 0.007, 0.001, 0.0, 0.002] if anisotropic else None
    st = Structure(Lattice.orthorhombic(9.0, 5.0, 6.0), SpaceGroup.from_symbol("P 1"), _sites())
    for s in st.sites:
        s.u_aniso = None if u is None else np.array(u)
    back = _check(st, tmp_path / "plain.cif")
    for s in back.sites:
        assert s.is_anisotropic is anisotropic
        if u is not None:
            np.testing.assert_allclose(s.u_aniso, u, atol=1e-5)


def test_labels_survive_in_a_magnetic_structure(tmp_path: Path) -> None:
    group = SpaceGroup.from_magnetic_symops(["x,y,z,+1"])
    st = Structure(Lattice.orthorhombic(9.0, 5.0, 6.0), group, _sites(moment=[0.0, 0.5, 1.5]))
    for s in st.sites:
        s.u_aniso = np.array([0.005, 0.006, 0.007, 0.0, 0.0, 0.0])
    back = _check(st, tmp_path / "magnetic.mcif")
    for s in back.sites:
        assert s.moment is not None and s.is_anisotropic
        np.testing.assert_allclose(s.moment, [0.0, 0.5, 1.5], atol=1e-5)


def test_labels_survive_in_a_modulated_structure(tmp_path: Path) -> None:
    group, modulation = superspace_group(["x1,x2,x3,x4,+1"], [0.0, 0.0, 0.283])
    waves = {
        "displacement_cos": [[0.01, 0.0, 0.02]],
        "displacement_sin": [[0.0, 0.03, 0.0]],
        "moment_cos": [[0.0, 0.0, 1.2]],
        "moment_sin": [[0.0, 0.4, 0.0]],
    }
    lattice = Lattice.orthorhombic(9.0, 5.0, 6.0)
    st = Structure(lattice, group, _sites(**waves), modulation=modulation)
    back = _check(st, tmp_path / "modulated.cif")
    for s in back.sites:
        for name, value in waves.items():
            np.testing.assert_allclose(getattr(s, name), value, atol=1e-5)
