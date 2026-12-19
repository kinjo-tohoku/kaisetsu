"""位置の変調の構造因子の GSAS-II 突き合わせ((3+1) 次元、主反射と 2 次までの衛星反射)。

参照値は `uv run python validation/gsas2/modulated_reference.py`。

- GSAS-II は超空間群の操作を記号から自分の表で作り、kaisetsu は CIF に書いた操作を使う。変調の
  係数の読み方、対称操作で移した原子の変調、衛星反射の位置での散乱因子と温度因子が同じなら、
  |F|² が合う。
- 同じ CIF の文字列(参照値の JSON に入れてある)を kaisetsu の読み込みに通すので、msCIF の読み方
  (項と係数が 1 つの loop_、ID なし)も一緒に確かめる。
- X 線は散乱因子の表と異常分散の値が GSAS-II と少し違うので、相対 10⁻³ で比べる(実際の差は
  10⁻⁴)。中性子は GSAS-II の表の散乱長を渡して(Te が 5.68 fm と 5.80 fm で違う)、10⁻⁴ で
  比べる(実際の差は 10⁻⁵ 以下)。
- 反射の一覧は d と衛星の次数の絶対値で対応づける。GSAS-II の一覧には原点の衛星 (0 0 0) ± m q が
  無い。多重度は、主反射 H を動かさずに q を −q に移す操作がある反射((0 k 0) ± m q など)で
  GSAS-II が半分になる。この反射では (H, +m) と (H, −m) が別の逆格子点で、等価な点の数は 2 倍
  あるので、等価な点を数えた値(このテストの中で数える)と kaisetsu の多重度が合うことを確かめる。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kaisetsu.api import Radiation, Structure
from kaisetsu.crystal.cif import read_structure
from kaisetsu.reflections.modulated import generate_modulated_reflections, modulated_powder_f2
from tests.conftest import load_reference

pytestmark = pytest.mark.validation

CASES = ("monoclinic_mirror", "monoclinic_glide", "orthorhombic_shift")
#: |F|² の相対の許容(線源ごと)
TOLERANCE = {"xray": 1e-3, "neutron": 1e-4}
#: GSAS-II の中性子の Fc² は (10⁻¹² cm)²、こちらは fm²
SCALE = {"xray": 1.0, "neutron": 100.0}


def _case(name: str) -> dict[str, Any]:
    ref = load_reference("modulated_gsas2")
    return next(c for c in ref["cases"] if c["name"] == name)


def _read(case: dict[str, Any], tmp_path: Path) -> Structure:
    path = tmp_path / f"{case['name']}.cif"
    path.write_text(case["cif"], encoding="utf-8")
    notes: list[str] = []
    st = read_structure(path, warnings=notes)
    assert notes == []
    return st


def _radiation(case: dict[str, Any]) -> Radiation:
    wavelength = float(case["wavelength"])
    if case["radiation"] == "neutron":
        return Radiation.neutron(wavelength)
    return Radiation.xray(wavelength)


@pytest.mark.parametrize("name", CASES)
def test_structure_factors_match_gsas2(name: str, tmp_path: Path) -> None:
    case = _case(name)
    st = _read(case, tmp_path)
    mod = st.modulation
    assert mod is not None
    np.testing.assert_allclose(mod.q, case["q"])
    assert st.spacegroup.n_operations == len(case["operations"])
    hkl = np.asarray(case["hkl"], dtype=np.float64)
    m = np.asarray(case["satellite"], dtype=np.int64)
    expected = np.asarray(case["f2"], dtype=np.float64) * SCALE[case["radiation"]]
    assert np.any(m == 0) and np.any(np.abs(m) == 1) and np.any(np.abs(m) == 2)
    lengths = {el: float(b) for el, b in case["scattering_length_fm"].items()}
    f2 = modulated_powder_f2(st, hkl, m, _radiation(case), override=lengths or None)
    tol = TOLERANCE[case["radiation"]]
    for order in (0, 1, 2):
        sel = np.abs(m) == order
        # 弱い反射は、その次数でいちばん強い反射に対する差で比べる
        np.testing.assert_allclose(
            f2[sel],
            expected[sel],
            rtol=tol,
            atol=tol * expected[sel].max(),
            err_msg=f"|m| = {order}",
        )
    # 衛星反射が全体として合っていること(強い反射だけの一致ではない)
    sat = m != 0
    r1 = np.sum(np.abs(np.sqrt(f2[sat]) - np.sqrt(expected[sat]))) / np.sum(np.sqrt(expected[sat]))
    assert r1 < tol


Index = tuple[int, int, int, int]


def _star(st: Structure, h: Index) -> frozenset[Index]:
    """(h k l m) と対称操作(と反転)で等価な指数の組。

    操作 (R, ε) は散乱ベクトル H + m q を (H R + m n) + ε m q に移す(q R = ε q + n)。
    """
    mod = st.modulation
    assert mod is not None
    sg = st.spacegroup
    eps, mixing = mod.epsilons(sg), mod.mixing(sg)
    hkl, m = np.array(h[:3], dtype=np.int64), int(h[3])
    out: set[Index] = set()
    for rot, e, n in zip(sg.rotations, eps, mixing, strict=True):
        image = hkl @ rot + m * n
        for sign in (1, -1):
            out.add((*(int(sign * v) for v in image), int(sign * e * m)))
    return frozenset(out)


@pytest.mark.parametrize("name", CASES)
def test_reflection_list_matches_gsas2(name: str, tmp_path: Path) -> None:
    """消滅則と多重度: GSAS-II の反射が全部あり、多重度は等価な逆格子点の数。"""
    case = _case(name)
    st = _read(case, tmp_path)
    mod = st.modulation
    assert mod is not None
    mod.max_order = 2
    d_ref = np.asarray(case["d"], dtype=np.float64)
    refl = generate_modulated_reflections(st, float(d_ref.min()) * 0.999)
    assert refl.satellite is not None
    ours: dict[frozenset[Index], int] = {}
    for h, m, mult in zip(refl.hkl, refl.satellite, refl.multiplicity, strict=True):
        star = _star(st, (int(h[0]), int(h[1]), int(h[2]), int(m)))
        assert star not in ours  # 等価な反射は 1 つにまとまっている
        ours[star] = int(mult)
        # 多重度は、等価な逆格子点の数
        assert int(mult) == len(star)
    eps = mod.epsilons(st.spacegroup)
    seen: set[frozenset[Index]] = set()
    halved = 0
    for h_ref, m_ref, mult_ref in zip(
        case["hkl"], case["satellite"], case["multiplicity"], strict=True
    ):
        star = _star(st, (int(h_ref[0]), int(h_ref[1]), int(h_ref[2]), int(m_ref)))
        assert star in ours, f"GSAS-II の反射 {h_ref} {m_ref:+d} が一覧にありません"
        assert star not in seen
        seen.add(star)
        if ours[star] == mult_ref:
            continue
        # GSAS-II が半分に数える反射: 衛星で、主反射 H を動かさずに q を −q に移す操作がある
        assert ours[star] == 2 * mult_ref and m_ref != 0, (h_ref, m_ref, ours[star], mult_ref)
        images = np.asarray(h_ref, dtype=np.int64) @ st.spacegroup.rotations
        assert np.any((eps < 0) & np.all(images == np.asarray(h_ref), axis=1))
        halved += 1
    assert len(seen) == len(d_ref) > 300
    assert 0 < halved < 0.15 * len(d_ref)
    # GSAS-II の一覧に無いのは、原点の衛星と、GSAS-II が 2θ の範囲で切った端だけ
    lo, hi = d_ref.min() * 1.001, d_ref.max() * 0.999
    for h, m, d in zip(refl.hkl, refl.satellite, refl.d, strict=True):
        star = _star(st, (int(h[0]), int(h[1]), int(h[2]), int(m)))
        if star not in seen and lo < float(d) < hi:
            assert not np.any(h), f"GSAS-II の一覧に無い反射: {h} {int(m):+d}"
