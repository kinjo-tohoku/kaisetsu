"""tools/d1b_to_xye.py: ILL の D1B / D20 の古い形式(FullProf の INSTRM = 3)の変換。"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from kaisetsu.api import read_powder_data

TOOL = Path(__file__).resolve().parents[2] / "tools" / "d1b_to_xye.py"


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location("d1b_to_xye", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _d1b_text(counts: list[int], detectors: list[int], start: float, step: float) -> str:
    """D1B 形式の文字列(見出し 5 行、(検出器の数 2 桁, 計数 8 桁)の組が 1 行に 10 個)。"""
    lines = [
        "    1",
        " 01-JAN-90 00:00:00  TEST  made-up pattern",
        "  1  10000    10001",
        f"     1000000.     600.   {start:.3f}  -69.110    0.000    0.000    0.000    0.000"
        f"    {step:.3f}    1.400    1.488    1.422",
        f" {len(counts)} 0.000E+00 0.000E+00 0.000E+00 0.000E+00 0.000E+00 NOTE",
    ]
    pairs = [f"{n:2d}{y:8d}" for n, y in zip(detectors, counts, strict=True)]
    lines += ["".join(pairs[k : k + 10]) for k in range(0, len(pairs), 10)]
    lines += ["     -1000", "    -10000"]
    return "\n".join(lines) + "\n"


def test_d1b_is_read_and_converted(tmp_path: Path) -> None:
    tool = _tool()
    rng = np.random.default_rng(0)
    counts = [int(v) for v in rng.integers(50, 200000, size=57)]
    detectors = [1] * 50 + [4] * 7  # 終わりの 7 点は 4 個の検出器の平均
    src = tmp_path / "made_up.dat"
    src.write_text(_d1b_text(counts, detectors, 10.01, 0.2), encoding="ascii")
    x, y, sigma = tool.read_d1b(src)
    assert (
        len(x) == 57 and x[0] == pytest.approx(10.01) and x[-1] == pytest.approx(10.01 + 56 * 0.2)
    )
    assert y == [float(c) for c in counts]
    assert sigma[0] == pytest.approx(math.sqrt(counts[0]))
    assert sigma[-1] == pytest.approx(math.sqrt(counts[-1] / 4))
    # 3 列のテキストにして、kaisetsu の読み込みで読める
    dst = tmp_path / "made_up.xye"
    assert tool.convert(src, dst) == 57
    data = read_powder_data(str(dst))
    np.testing.assert_allclose(data.x, x, atol=1e-4)
    np.testing.assert_allclose(data.y, y)
    np.testing.assert_allclose(data.sigma, sigma, rtol=1e-4)


def test_d1b_errors_are_explained(tmp_path: Path) -> None:
    tool = _tool()
    short = tmp_path / "short.dat"
    short.write_text("1\n2\n3\n", encoding="ascii")
    with pytest.raises(ValueError, match="行が足りません"):
        tool.read_d1b(short)
    text = _d1b_text([100] * 20, [1] * 20, 5.0, 0.1)
    truncated = tmp_path / "truncated.dat"
    truncated.write_text("\n".join(text.splitlines()[:6]) + "\n", encoding="ascii")
    with pytest.raises(ValueError, match="点の数が 20 のはずが 10 個"):
        tool.read_d1b(truncated)
    broken = tmp_path / "broken.dat"
    broken.write_text(text.replace(" 1     100", " 1     1x0", 1), encoding="ascii")
    with pytest.raises(ValueError, match="組を読めません"):
        tool.read_d1b(broken)
