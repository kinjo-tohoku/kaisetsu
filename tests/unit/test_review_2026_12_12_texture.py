"""コードレビュー(2026-12-12)PF-1 / RA-3: 球面調和関数の集合組織の基底を一意に決める。

記録: docs/validation/review_2026-12-12.md。
"""

from __future__ import annotations

import numpy as np
import pytest

from kaisetsu.api import Lattice, SpaceGroup
from kaisetsu.profile.texture import (
    cartesian_laue_rotations,
    real_spherical_harmonics,
    symmetrized_basis,
    symmetrized_harmonics,
)


@pytest.mark.parametrize(
    ("symbol", "lattice"),
    [
        ("Pnma", Lattice.orthorhombic(8.48, 5.40, 6.96)),
        ("P 1 21/c 1", Lattice.monoclinic(5.1, 6.2, 7.3, 101.0)),
        ("P 4/m", Lattice.tetragonal(5.0, 7.0)),
        ("R -3", Lattice.hexagonal(5.0, 13.0)),
    ],
)
def test_basis_is_unique_and_continuous(symbol: str, lattice: Lattice) -> None:
    sg = SpaceGroup.from_symbol(symbol)
    rots = cartesian_laue_rotations(sg, lattice)
    for order in (2, 4, 6):
        u = symmetrized_basis(order, rots)
        if u.shape[1] == 0:
            continue
        # 回転の並べ方(足し算の順)を変えても同じ基底(以前は縮退した固有空間の中で回った)
        assert np.allclose(symmetrized_basis(order, rots[::-1]), u, atol=1e-9)
        assert np.allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-9)
        # ラウエ群で不変
        pts = np.random.default_rng(0).normal(size=(20, 3))
        pts /= np.linalg.norm(pts, axis=1)[:, None]
        k0 = real_spherical_harmonics(order, pts) @ u
        for q in rots:
            assert np.allclose(real_spherical_harmonics(order, pts @ q.T) @ u, k0, atol=1e-8)
    # 格子定数が 0.1% 動いて(キャッシュのキーが変わって)も同じ基底
    a, b, c, al, be, ga = lattice.parameters
    moved = Lattice(a * 1.001, b, c * 0.999, al, be, ga)
    for (l1, u1), (l2, u2) in zip(
        symmetrized_harmonics(sg, lattice, 6), symmetrized_harmonics(sg, moved, 6), strict=True
    ):
        assert l1 == l2 and np.allclose(u1, u2, atol=1e-8)


def test_old_texture_coefficients_are_flagged_on_load() -> None:
    import numpy as np

    from kaisetsu.api import (
        AtomSite,
        ChebyshevBackground,
        CWInstrument,
        PowderData,
        Project,
        Radiation,
        Structure,
    )
    from kaisetsu.io.project import compatibility_notes

    p = Project()
    p.add_phase(
        Structure(
            Lattice.orthorhombic(5.0, 6.0, 7.0),
            SpaceGroup.from_symbol("Pnma"),
            [AtomSite("Pb1", "Pb", [0.1, 0.25, 0.2])],
            name="X",
        ),
        name="X",
    )
    x = np.linspace(20, 60, 401)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x)),
        CWInstrument(Radiation.xray(1.5406)),
        background=ChebyshevBackground([1.0], 20, 60),
    )
    pc = h.contributions["X"]
    pc.sh_order = 2
    pc.sh_coefficients = np.array([0.1, 0.0, 0.0])
    notes = compatibility_notes({"version": "0.1.17"}, p)
    assert any("球面調和関数" in n for n in notes)
    assert not compatibility_notes({"version": "0.1.18"}, p)
