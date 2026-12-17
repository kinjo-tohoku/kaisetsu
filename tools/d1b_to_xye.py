"""ILL の D1B / D20 の古い形式の粉末データ(FullProf の INSTRM = 3)を、3 列のテキストに直す。

使い方:
    python tools/d1b_to_xye.py 入力.dat 出力.xye

出力は「2θ [°]、強度、標準偏差」の 3 列(kaisetsu の「回折データを読み込む」でそのまま読める)。

入力の形(FullProf の例題 hobk.dat など):
    1 行目      番号
    2 行目      日付と題名
    3 行目      測定番号
    4 行目      モニタ、時間、開始角 2θ₀、…、9 番目が刻み、…
    5 行目      点の数(先頭の整数)と注記
    6 行目から  (検出器の数 n、計数 y)の組が 1 行に 10 個。幅は n が 2 桁、y が 8 桁
    末尾        -1000、-10000 の行
標準偏差は sqrt(y / n)(n 個の検出器の平均。n が 1 なら sqrt(y))。FullProf もこの重みを使う
(例題 hobk の R_exp が一致することを確かめた)。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path


def read_d1b(path: str | Path) -> tuple[list[float], list[float], list[float]]:
    """D1B / D20 の古い形式を読む。戻り値は (2θ、強度、標準偏差) のリスト。"""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    if len(lines) < 6:
        raise ValueError(f"{path}: D1B 形式にしては行が足りません")
    try:
        header = [float(v) for v in lines[3].split()]
        start, step = header[2], header[8]
        n_points = int(lines[4].split()[0])
    except (ValueError, IndexError):
        raise ValueError(f"{path}: 4・5 行目から開始角・刻み・点の数を読めません") from None
    if not (step > 0.0 and n_points > 0):
        raise ValueError(f"{path}: 刻み {step}、点の数 {n_points} が正ではありません")
    counts: list[float] = []
    sigma: list[float] = []
    for line in lines[5:]:
        if len(counts) >= n_points:
            break
        for k in range(0, len(line.rstrip()), 10):
            chunk = line[k : k + 10]
            if not chunk.strip():
                continue
            try:
                n, y = int(chunk[:2]), float(chunk[2:])
            except ValueError:
                raise ValueError(f"{path}: 検出器の数と計数の組を読めません: {chunk!r}") from None
            counts.append(y)
            sigma.append(math.sqrt(max(y, 1.0) / max(n, 1)))
            if len(counts) >= n_points:
                break
    if len(counts) != n_points:
        raise ValueError(f"{path}: 点の数が {n_points} のはずが {len(counts)} 個しかありません")
    two_theta = [start + i * step for i in range(n_points)]
    return two_theta, counts, sigma


def convert(src: str | Path, dst: str | Path) -> int:
    """src(D1B 形式)を dst(3 列のテキスト)に書く。点の数を返す。"""
    x, y, s = read_d1b(src)
    rows = [f"{a:.4f} {b:.2f} {c:.4f}" for a, b, c in zip(x, y, s, strict=True)]
    Path(dst).write_text("\n".join(rows) + "\n", encoding="ascii", newline="\n")
    return len(rows)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    n = convert(sys.argv[1], sys.argv[2])
    print(f"{sys.argv[2]}: {n} 点")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
