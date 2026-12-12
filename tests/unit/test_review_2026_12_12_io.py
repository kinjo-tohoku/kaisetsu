"""コードレビュー(2026-12-12)で見つかった不具合の回帰テスト(読み書き)。

記録: docs/validation/review_2026-12-12.md。ID はその表のもの(C = Codex、IO = データの読み書き、
CR = 結晶・CIF、PM = PDF・MEM、RA = 保存・書き出し・CLI)。
"""

from __future__ import annotations

import codecs
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import Lattice
from kaisetsu.io import read_powder_data
from kaisetsu.io.readers.fullprof import detect_fullprof
from kaisetsu.mem.io import write_grd, write_xplor


# ----------------------------------------------------------------------
# PM-1: VESTA の .grd は z が最も速く変わる順
# ----------------------------------------------------------------------
def test_grd_values_are_written_with_z_fastest(tmp_path: Path) -> None:
    n1, n2, n3 = 3, 4, 5
    rho = np.arange(n1 * n2 * n3, dtype=np.float64).reshape(n1, n2, n3)  # rho[i, j, k]
    lat = Lattice(4.0, 5.0, 6.0, 90.0, 100.0, 90.0)
    g = write_grd(rho, lat, tmp_path / "d.grd")
    lines = g.read_text(encoding="ascii").splitlines()
    assert lines[2].split() == ["3", "4", "5"]
    vals = np.array([float(v) for line in lines[3:] for v in line.split()])
    # VESTA の読み方: (((rho(i,j,k), k=1,NZ), j=1,NY), i=1,NX)
    back = np.empty_like(rho)
    pos = 0
    for i in range(n1):
        for j in range(n2):
            for k in range(n3):
                back[i, j, k] = vals[pos]
                pos += 1
    assert np.array_equal(back, rho)
    # XPLOR は逆(z 断面ごとに y、y ごとに x が最も速い)
    x = write_xplor(rho, lat, tmp_path / "d.xplor")
    text = x.read_text(encoding="ascii").splitlines()
    start = text.index("ZYX") + 1
    back2 = np.empty_like(rho)
    for k in range(n3):
        assert int(text[start]) == k
        n_lines = -(-n1 * n2 // 6)
        sec = [float(v) for line in text[start + 1 : start + 1 + n_lines] for v in _fields(line)]
        start += 1 + n_lines
        pos = 0
        for j in range(n2):
            for i in range(n1):
                back2[i, j, k] = sec[pos]
                pos += 1
    assert np.array_equal(back2, rho)


def _fields(line: str, width: int = 12) -> list[str]:
    return [line[i : i + width] for i in range(0, len(line), width)]


# ----------------------------------------------------------------------
# IO-1: FullProf の自由形式で強度が 8 桁幅の整数(10I8)
# ----------------------------------------------------------------------
def test_fullprof_free_format_with_eight_digit_integers(tmp_path: Path) -> None:
    n = 301
    x = 10.0 + 0.02 * np.arange(n)
    y = np.round(120 + 7000 * np.exp(-0.5 * ((x - 13.0) / 0.05) ** 2))
    body = "".join("".join(f"{v:8.0f}" for v in y[i : i + 10]) + "\n" for i in range(0, n, 10))
    p = tmp_path / "si.dat"
    p.write_text(f"  {x[0]:.4f}  0.0200  {x[-1]:.4f}  Si standard\n" + body, encoding="utf-8")
    assert detect_fullprof(p.read_text(encoding="utf-8")) == "free"
    d = read_powder_data(p)
    assert d.metadata["format"] == "fullprof-free"
    assert np.array_equal(d.y, y) and bool(np.all(d.weight > 0))
    assert d.x[-1] == pytest.approx(x[-1])
    # 本物の組形式(n の欄が 1 以上で揃う)は今までどおり
    pairs = "".join(f"{2:2d}{int(v):6d}" for v in y[:10]) + "\n"
    q = tmp_path / "d1a.dat"
    q.write_text(f"  {x[0]:.4f}  0.0200  {x[9]:.4f}\n" + pairs, encoding="utf-8")
    assert detect_fullprof(q.read_text(encoding="utf-8")) == "pairs"


# ----------------------------------------------------------------------
# RA-9: 逐次精密化の CSV も BOM 付き(Excel の日本語版で文字化けしない)
# ----------------------------------------------------------------------
def test_sequence_csv_has_bom(tmp_path: Path) -> None:
    from kaisetsu.refine.sequential import SequenceResult, SequenceRow

    row = SequenceRow("試料1", "a.xy", True, 0.1, 1.0, {"x": 1.0}, {"x": None}, 0.1)
    out = SequenceResult([row], ["x"]).to_csv(tmp_path / "s.csv")
    assert out.read_bytes().startswith(codecs.BOM_UTF8)
