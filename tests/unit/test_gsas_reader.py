"""GSAS 形式リーダーの細部: CONS 略記、FXYE の centidegree、STD の計数回数。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.io import read_powder_data

FXYE = """NAC 11-BM test
# comment line
BANK  1    4   4 CONS      50.00      0.10 0 0 FXYE
             50        239.933       16.08
           50.1        244.123       16.18
           50.2         224.02        15.6
           50.3        202.751       14.79
"""

STD = """garnet test
BANK 1 4 1 CONST 2400 5 0 0
 1   162 1   178 2   310 1   166
"""


def test_fxye_with_cons_abbreviation(tmp_path: Path) -> None:
    p = tmp_path / "a.fxye"
    p.write_text(FXYE, encoding="utf-8")
    d = read_powder_data(p)
    assert len(d) == 4
    assert np.allclose(d.x, [0.5, 0.501, 0.502, 0.503])
    assert d.y[0] == pytest.approx(239.933)
    assert d.weight[0] == pytest.approx(1 / 16.08**2)


def test_std_with_count_prefix(tmp_path: Path) -> None:
    p = tmp_path / "g.raw"
    p.write_text(STD, encoding="utf-8")
    d = read_powder_data(p)
    assert np.allclose(d.x, [24.0, 24.05, 24.10, 24.15])
    assert np.allclose(d.y, [162, 178, 310, 166])
    assert d.weight[2] == pytest.approx(2 / 310)


def test_std_keeps_zero_counts_like_two_column_text(tmp_path: Path) -> None:
    """検出器の数がどの点も 1 の STD 形式は、数えたままのカウント。0 の点の扱いを xy とそろえる。

    STD 形式だけ 0 カウントの点を全部外していたので、同じカウントを 2 列のテキストで読んだ
    ときと背景が違った(平均 0.4 カウントの背景が 1.16 と出た)。
    """
    rng = np.random.default_rng(0)
    x = 20.0 + 0.02 * np.arange(400)
    y = rng.poisson(0.4, size=len(x))
    assert np.count_nonzero(y == 0) > 200
    lines = ["low counts", f"BANK 1 {len(x)} {len(x) // 10} CONST 2000.00 2.0 0 0 STD"]
    for i in range(0, len(x), 10):
        lines.append("".join(f"{1:2d}{v:6d}" for v in y[i : i + 10]).ljust(80))
    std = tmp_path / "low.gsa"
    std.write_text("\n".join(lines) + "\n", encoding="ascii")
    xy = tmp_path / "low.xy"
    np.savetxt(xy, np.column_stack([x, y]), fmt="%.4f %d")
    a, b = read_powder_data(std), read_powder_data(xy)
    assert np.allclose(a.x, b.x) and np.array_equal(a.y, b.y)
    assert np.array_equal(a.weight, b.weight)
    assert np.all(a.weight > 0)
