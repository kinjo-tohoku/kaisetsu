"""ラウエ等価な反射をまとめて求める計算が、反射 1 本ずつの計算とビットまで同じこと。"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest

from kaisetsu.api import Lattice, SpaceGroup
from kaisetsu.crystal.spacegroup import forget_equivalent_positions
from kaisetsu.profile.corrections import axis_cos2, march_dollase
from kaisetsu.reflections.hkl import generate_reflections

CASES = [
    ("F m -3 m", Lattice.cubic(5.43)),
    ("P a -3", Lattice.cubic(5.4)),
    ("P 63/m", Lattice.hexagonal(9.37, 6.88)),
    ("R -3 c:H", Lattice.hexagonal(4.99, 17.06)),
    ("I 41/a m d:2", Lattice.tetragonal(3.78, 9.51)),
    ("P 1 21/c 1", Lattice.monoclinic(5.1, 7.3, 9.2, 101.3)),
    ("P -1", Lattice(5.3, 6.1, 7.7, 81.0, 97.5, 104.2)),
]


def _one_by_one(
    hkl: npt.NDArray[np.int64],
    lattice: Lattice,
    sg: SpaceGroup,
    axis: tuple[int, int, int],
    r: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """反射 1 本ずつの March-Dollase の補正と cos² の平均。"""
    gs = lattice.reciprocal_metric_tensor
    ax = np.asarray(axis, dtype=np.float64)
    ax_len = math.sqrt(float(ax @ gs @ ax))
    po, c2 = np.ones(len(hkl)), np.zeros(len(hkl))
    for i, h in enumerate(hkl):
        eq = sg.laue_equivalents(h).astype(np.float64)
        lens = np.sqrt(np.einsum("ij,jk,ik->i", eq, gs, eq))
        cos_a = np.clip((eq @ gs @ ax) / (lens * ax_len), -1.0, 1.0)
        po[i] = np.mean((r * r * cos_a**2 + (1.0 - cos_a**2) / r) ** -1.5)
        c2[i] = np.mean(cos_a**2)
    return po, c2


@pytest.mark.parametrize(("symbol", "lattice"), CASES)
def test_orbits_match_the_reflection_by_reflection_calculation(
    symbol: str, lattice: Lattice
) -> None:
    sg = SpaceGroup.from_symbol(symbol)
    refl = generate_reflections(lattice, sg, 0.95)
    orbits = sg.laue_orbits(refl.hkl)
    seen = np.concatenate([idx for idx, _eq in orbits])
    assert sorted(seen.tolist()) == list(range(len(refl)))
    for idx, eq in orbits:
        for i, members in zip(idx, eq, strict=True):
            assert np.array_equal(members, sg.laue_equivalents(refl.hkl[i]))
            assert len(members) == refl.multiplicity[i]
    for axis, r in (((0, 0, 1), 0.7), ((1, 1, 0), 1.6), ((2, -1, 3), 0.4)):
        po, c2 = _one_by_one(refl.hkl, lattice, sg, axis, r)
        assert march_dollase(refl.hkl, lattice, sg, axis, r).tobytes() == po.tobytes()
        assert axis_cos2(refl.hkl, lattice, sg, axis).tobytes() == c2.tobytes()


def test_orbits_are_reused_and_read_only() -> None:
    sg = SpaceGroup.from_symbol("P 63/m")
    hkl = generate_reflections(Lattice.hexagonal(9.37, 6.88), sg, 1.2).hkl
    first = sg.laue_orbits(hkl)
    assert sg.laue_orbits(hkl.copy()) is first
    with pytest.raises(ValueError):
        first[0][1][0, 0, 0] = 5.0
    # 反射の一覧や空間群が違えば別のもの
    assert sg.laue_orbits(hkl[:-1]) is not first
    assert SpaceGroup.from_symbol("P 6/m m m").laue_orbits(hkl) is not first
    forget_equivalent_positions()
    again = sg.laue_orbits(hkl)
    assert again is not first
    for (i, a), (j, b) in zip(first, again, strict=True):
        assert np.array_equal(i, j) and np.array_equal(a, b)
