import numpy as np
import pytest

from kaisetsu.crystal import Lattice, SpaceGroup
from kaisetsu.reflections import canonical_hkl, generate_reflections


def _brute_force_count(lattice: Lattice, sg: SpaceGroup, d_min: float) -> int:
    """球内の全格子点のうち消滅しないものの個数(多重度の和に一致するはず)。"""
    n = int(max(lattice.a, lattice.b, lattice.c) / d_min) + 2
    r = np.arange(-n, n + 1)
    grid = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    grid = grid[np.any(grid != 0, axis=1)]
    d = lattice.d_spacing(grid)
    inside = grid[d >= d_min * (1 - 1e-12)]
    return int(np.sum(~sg.is_absent(inside)))


@pytest.mark.parametrize(
    ("lattice", "symbol"),
    [
        (Lattice.cubic(4.0), "Pm-3m"),
        (Lattice.cubic(5.43), "Fd-3m"),
        (Lattice.cubic(3.0), "Im-3m"),
        (Lattice.tetragonal(4.0, 6.0), "I41/amd"),
        (Lattice.hexagonal(3.2, 5.2), "P63/mmc"),
        (Lattice.hexagonal(5.0, 13.0), "R-3c"),
        (Lattice.orthorhombic(8.48, 5.398, 6.958), "Pnma"),
        (Lattice.monoclinic(5.0, 6.0, 7.0, 100.0), "P21/c"),
        (Lattice(5.1, 6.2, 7.3, 81.0, 95.0, 103.0), "P-1"),
    ],
)
def test_multiplicity_sum_matches_brute_force(lattice: Lattice, symbol: str) -> None:
    sg = SpaceGroup.from_symbol(symbol)
    d_min = 1.2
    refl = generate_reflections(lattice, sg, d_min)
    assert len(refl) > 0
    assert refl.d.min() >= d_min * (1 - 1e-9)
    assert np.all(np.diff(refl.d) <= 1e-12)  # d 降順
    assert int(refl.multiplicity.sum()) == _brute_force_count(lattice, sg, d_min)
    # 代表 hkl は自分自身が代表
    assert np.array_equal(canonical_hkl(sg, refl.hkl), refl.hkl)
    # 消滅反射は含まれない
    assert not sg.is_absent(refl.hkl).any()
    # 重複なし
    assert len({tuple(h) for h in refl.hkl}) == len(refl)


def test_simple_cubic_first_reflections() -> None:
    refl = generate_reflections(Lattice.cubic(4.0), SpaceGroup.from_symbol("Pm-3m"), 1.0)
    first = [tuple(h) for h in refl.hkl[:6]]
    assert first == [(1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 0, 0), (2, 1, 0), (2, 1, 1)]
    assert list(refl.multiplicity[:6]) == [6, 12, 8, 6, 24, 24]
    assert refl.d[0] == pytest.approx(4.0)
    assert refl.index_of(1, 1, 0) == 1
    assert refl.index_of(9, 9, 9) == -1


def test_fcc_absences_and_d_max() -> None:
    refl = generate_reflections(Lattice.cubic(5.43), SpaceGroup.from_symbol("Fd-3m"), 0.8)
    hkls = {tuple(h) for h in refl.hkl}
    assert (1, 1, 1) in hkls and (2, 2, 0) in hkls and (3, 1, 1) in hkls
    assert (1, 0, 0) not in hkls and (2, 0, 0) not in hkls and (1, 1, 0) not in hkls
    limited = generate_reflections(
        Lattice.cubic(5.43), SpaceGroup.from_symbol("Fd-3m"), 0.8, d_max=2.0
    )
    assert limited.d.max() <= 2.0 and (1, 1, 1) not in {tuple(h) for h in limited.hkl}
    with_absent = generate_reflections(
        Lattice.cubic(5.43), SpaceGroup.from_symbol("Fd-3m"), 0.8, include_absent=True
    )
    assert len(with_absent) > len(refl)


def test_canonical_hkl_maps_equivalents() -> None:
    sg = SpaceGroup.from_symbol("Pm-3m")
    eq = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    assert np.array_equal(canonical_hkl(sg, eq), np.tile([1, 0, 0], (4, 1)))
    hexa = SpaceGroup.from_symbol("P6/mmm")
    assert np.array_equal(canonical_hkl(hexa, [[-1, 1, 0]]), [[1, 0, 0]])


def test_two_theta_and_invalid_dmin() -> None:
    refl = generate_reflections(Lattice.cubic(5.43094), SpaceGroup.from_symbol("Fd-3m"), 1.0)
    tt = refl.two_theta(1.5405929)
    assert tt[0] == pytest.approx(28.44, abs=0.01)
    with pytest.raises(ValueError):
        generate_reflections(Lattice.cubic(4.0), SpaceGroup.from_symbol("Pm-3m"), 0.0)


@pytest.mark.parametrize(
    ("lattice", "symbol"),
    [
        (Lattice.cubic(5.43), "Fd-3m"),
        (Lattice.hexagonal(4.76, 12.99), "R-3c"),
        (Lattice.monoclinic(5.0, 6.0, 7.0, 100.0), "P21/c"),
        (Lattice(5.1, 6.2, 7.3, 81.0, 95.0, 103.0), "P-1"),
    ],
)
def test_reused_box_gives_identical_lists(
    lattice: Lattice, symbol: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 箱の中の代表の反射を覚えておく経路と、毎回 d の範囲で絞ってから選ぶ経路で、反射の一覧が
    # 1 ビットまで同じ(格子定数を少し動かしたあとも、箱の大きさが変わったあとも)
    import kaisetsu.reflections.hkl as hkl_module

    sg = SpaceGroup.from_symbol(symbol)
    p = lattice.parameters
    lattices = [lattice] + [
        Lattice(p[0] * f, p[1] * f, p[2] * f, p[3], p[4], p[5]) for f in (1.0 + 1e-7, 0.9997, 1.02)
    ]
    cases = [
        (lat, d_min, d_max)
        for lat in lattices
        for d_min in (0.9, 1.3)
        for d_max in (float("inf"), 4.0)
    ]
    reused = [generate_reflections(lat, sg, d_min, d_max) for lat, d_min, d_max in cases]
    again = [generate_reflections(lat, sg, d_min, d_max) for lat, d_min, d_max in cases]
    monkeypatch.setattr(hkl_module, "CANDIDATE_CACHE_MAX_BOX", 0)
    direct = [generate_reflections(lat, sg, d_min, d_max) for lat, d_min, d_max in cases]
    for a, b, c in zip(reused, again, direct, strict=True):
        assert len(a) > 0
        for name in ("hkl", "d", "multiplicity"):
            x, y, z = getattr(a, name), getattr(b, name), getattr(c, name)
            assert x.dtype == z.dtype
            assert x.tobytes() == y.tobytes() == z.tobytes()


def test_reflection_list_does_not_share_arrays_with_the_cache() -> None:
    # 返った配列を書き換えても、次に同じ条件で作った一覧は変わらない
    lat, sg = Lattice.cubic(5.43094), SpaceGroup.from_symbol("Fd-3m")
    first = generate_reflections(lat, sg, 1.0)
    expected = first.hkl.copy()
    first.hkl[:] = 0
    first.multiplicity[:] = 0
    second = generate_reflections(lat, sg, 1.0)
    assert np.array_equal(second.hkl, expected)
    assert np.all(second.multiplicity > 0)


def test_reused_box_tells_magnetic_groups_apart() -> None:
    # 操作の並びが同じで時間反転だけが違う群は、覚えた候補を取り違えない。体心の並進が時間反転
    # つきなら h + k + l が奇数の反射(磁気反射の出る場所)を残し、時間反転なしなら落とす
    lat = Lattice.orthorhombic(4.0, 5.0, 6.0)
    centred = ["x,y,z,+1", "x+1/2,y+1/2,z+1/2,{}"]
    anti = SpaceGroup.from_magnetic_symops(
        ["x,y,z,+1"], [c.format("-1") for c in centred], name="P_I 1"
    )
    plain = SpaceGroup.from_magnetic_symops(
        ["x,y,z,+1"], [c.format("+1") for c in centred], name="I 1"
    )
    assert anti.operations_key != plain.operations_key
    odd_anti = generate_reflections(lat, anti, 1.2, magnetic=True).hkl.sum(axis=1) % 2
    odd_plain = generate_reflections(lat, plain, 1.2, magnetic=True).hkl.sum(axis=1) % 2
    assert odd_anti.any()
    assert not odd_plain.any()
