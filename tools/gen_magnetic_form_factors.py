"""periodictable の配布物から磁気形状因子の係数の表を生成する(開発時のみ使用)。

使い方:
    python -I tools/gen_magnetic_form_factors.py <入力> <出力ファイル>
    ruff format <出力ファイル>

入力: periodictable(https://github.com/python-periodictable/periodictable、パブリックドメイン)の
    配布物(.whl)か、その中の periodictable/magnetic_ff.py。
    `add_form_factor("j0", "MN", 2, (A, a, B, b, C, c, D))` の行をテキストとして読む
    (入力のコードは実行しない)。

出力: src/kaisetsu/scattering/tables/brown_magnetic.py(純粋な Python 辞書)。

イオンごとに使う係数:
    - ⟨j0⟩ と ⟨j2⟩ がそろっていれば、その 2 つ(g 因子で重みを付けて足す)
    - ⟨j2⟩ が無く、双極子近似の全体をまとめた係数 J があれば J(Ce3+、Pr3+)。⟨j2⟩ は無し
    - どちらも無ければ ⟨j0⟩ だけ
元の表の "O1"(酸素。価数の符号が分からない)は入れない。
"""

from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path

_LINE = re.compile(r'^\s*add_form_factor\("(\w+)",\s*"(\w+)",\s*(-?\d+),\s*\(([^)]*)\)\s*\)\s*$')
_MEMBER = "periodictable/magnetic_ff.py"


def read_source(path: Path) -> tuple[str, str]:
    """(magnetic_ff.py の本文, 配布物の版)。"""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            text = z.read(_MEMBER).decode("utf-8")
        m = re.match(r"periodictable-([\d.]+)-", path.name)
        return text, m.group(1) if m else "?"
    return path.read_text(encoding="utf-8"), "?"


def parse(text: str) -> dict[str, dict[str, tuple[float, ...]]]:
    """イオンの名前('Mn2+'、中性は 'Mn0')→ 種類('j0'、'j2'、'J')→ 係数 7 個。"""
    table: dict[str, dict[str, tuple[float, ...]]] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        kind, symbol, charge = m.group(1), m.group(2).capitalize(), int(m.group(3))
        values = tuple(float(v) for v in m.group(4).split(",") if v.strip())
        if len(values) != 7:
            raise SystemExit(f"係数が 7 個ではありません: {line.strip()}")
        if symbol == "O" or kind not in ("j0", "j2", "J"):
            continue
        ion = f"{symbol}0" if charge == 0 else f"{symbol}{charge}+"
        table.setdefault(ion, {}).setdefault(kind, values)  # 同じ行が 2 回あるものは先のもの
    return table


def choose(
    entry: dict[str, tuple[float, ...]],
) -> tuple[tuple[float, ...], tuple[float, ...] | None]:
    if "j0" in entry and "j2" in entry:
        return entry["j0"], entry["j2"]
    if "J" in entry:
        return entry["J"], None
    return entry["j0"], None


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    text, version = read_source(Path(sys.argv[1]))
    table = parse(text)
    lines = [
        '"""中性子の磁気形状因子の係数(⟨j0⟩ と ⟨j2⟩ の解析近似)。',
        "",
        "このファイルは tools/gen_magnetic_form_factors.py により自動生成されたもの。"
        "手で編集しないこと。",
        "",
        'データ出典: P. J. Brown, "Magnetic form factors", International Tables for',
        "    Crystallography Vol. C (2006), 4.4.5 節の表。",
        f"取り込み元: periodictable {version} (periodictable/magnetic_ff.py)、パブリックドメイン、",
        "    Paul Kienzle。同ファイルの注記によると、係数は CrysFML の Fortran の表を"
        "書き写したもの。",
        "",
        "値: イオン -> (⟨j0⟩ の係数, ⟨j2⟩ の係数)。係数は (A, a, B, b, C, c, D) で、",
        "    ⟨j0⟩(s) = A exp(-a s²) + B exp(-b s²) + C exp(-c s²) + D",
        "    ⟨j2⟩(s) = [A exp(-a s²) + B exp(-b s²) + C exp(-c s²) + D] s²      s = sinθ/λ [Å⁻¹]",
        "イオンの名前は 'Mn2+'、中性の原子は 'Mn0'。",
        "⟨j2⟩ が None で 1 つ目が双極子近似の全体をまとめた係数(元の表の J)になっているイオン:",
        "    " + ", ".join(ion for ion, e in table.items() if "j2" not in e and "J" in e) + "。",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "BROWN_MAGNETIC: dict[str, tuple[tuple[float, ...], tuple[float, ...] | None]] = {",
    ]
    for ion, entry in table.items():
        j0, j2 = choose(entry)
        lines.append(f"    {ion!r}: ({j0!r}, {j2!r}),")
    lines.append("}")
    Path(sys.argv[2]).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{sys.argv[2]}: {len(table)} イオン")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
