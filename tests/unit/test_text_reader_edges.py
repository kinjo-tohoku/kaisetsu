"""テキスト形式のリーダーの端のケース(レビュー 2026-10-17 GUI #5, #17)。

- ヘッダ無しの 3 列 .xye(「10.000 1234 35.1」で始まる)を RIETAN の「点数 開始角 刻み」と誤判定しない
- BOM 付き UTF-8 で最初の 1 点を落とさない、UTF-16 も読める
- 小数点カンマのデータは日本語のメッセージで止める
- 未知のバイナリ・Excel(zip)を 2 点のデータとして読まない
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.io.readers import MIN_POINTS, read_powder_data, too_few_points_message
from kaisetsu.io.readers.rietan import is_rietan_block
from kaisetsu.io.readers.xy import decode_text, looks_binary

X = np.round(np.arange(10.0, 90.0001, 0.02), 4)
Y = np.round(100 + 900 * np.exp(-0.5 * ((X - 30) / 0.05) ** 2)).astype(int)
S = np.sqrt(Y)


def _write(tmp_path: Path, name: str, text: str, encoding: str = "utf-8") -> Path:
    p = tmp_path / name
    p.write_bytes(text.encode(encoding))
    return p


def _xye(x: np.ndarray) -> str:
    return "".join(f"{a:.3f} {b} {c:.2f}\n" for a, b, c in zip(x, Y, S, strict=True))


def _xy(x: np.ndarray = X) -> str:
    return "".join(f"{a:.3f} {b}\n" for a, b in zip(x, Y, strict=True))


@pytest.mark.parametrize("start", [10.0, 20.0, 10.01])
def test_headerless_three_column_xye_is_not_rietan(tmp_path: Path, start: float) -> None:
    """1 行目が「10.000 1234 35.1」でも、2 行目以降が 3 列・総数が点数と違うので xy として読む。"""
    p = _write(tmp_path, "b.xye", _xye(X + (start - 10.0)))
    assert not is_rietan_block(p.read_text(encoding="utf-8"), complete=True)
    d = read_powder_data(p)
    assert d.metadata["format"] == "xy" and len(d) == len(X)
    assert d.x[0] == pytest.approx(start) and d.x[-1] == pytest.approx(start + 80.0)
    assert d.weight[0] == pytest.approx(1.0 / S[0] ** 2)


def test_rietan_block_still_detected(tmp_path: Path) -> None:
    text = (
        "* Cu3Fe4(PO4)6, CuKa1\n   12    10.000     0.010\n"
        "   9104   9375   9335   9396   9149   9450   9180   9274   9158   9382   9192\n"
        "   9115\n"
    )
    assert is_rietan_block(text) and is_rietan_block(text, complete=True)
    d = read_powder_data(_write(tmp_path, "a.int", text))
    assert d.metadata["format"] == "rietan" and len(d) == 12
    # 開始角が角度でない(1234)、2 行目以降の列数がばらつく、総数が点数より多い → 対象外
    assert not is_rietan_block("10 1234 35.1\n100 200 300\n100 200 300\n")
    assert not is_rietan_block("12 10.0 0.01\n1 2 3\n4 5\n6 7 8\n")
    assert not is_rietan_block("12 10.0 0.01\n" + "1 2 3 4 5 6\n" * 10)
    assert not is_rietan_block("12 10.0 0.01\n1 2 3\n4 5 6\n", complete=True)  # 6 点しかない


def test_text_on_the_second_line_is_not_rietan(tmp_path: Path) -> None:
    """2 行目が列の名前(文字 2 語)でも落ちずに、RIETAN の形式ではないと判定する。

    以前は、数かどうかを確かめる前に 2 行目の 1 語目を数に直していて、英語の
    「could not convert string to float」で読み込みが止まった。
    """
    assert not is_rietan_block("100 10.0 0.02\nangle intensity\n" + _xy())
    assert not is_rietan_block("100 10.0 0.02\n1.0D1 100\n")


@pytest.mark.parametrize(
    "header",
    [
        "4001 10.0 0.02\nangle intensity\n",  # 点数、開始角、刻み
        "40 40 1.0\nAngle Intensity\n",  # 電圧、電流、時間
        "100 10.0 0.02\n2theta counts esd\n",
        "sample A\n1.5406 1.5444\n10.0 90.0 0.02\n2theta, counts\n",
        "1.5406 1.5444 0.5\n2026-12-30\n",
        "10.0,90.0,0.02\nangle,intensity\n",
    ],
)
def test_numbers_in_the_header_are_not_data(tmp_path: Path, header: str) -> None:
    """列の名前などの文字の行より前にある数の行は、測定点として読まない。"""
    d = read_powder_data(_write(tmp_path, "named.txt", header + _xy()))
    assert len(d) == len(X) and d.metadata.get("xunit") != "tof_us"
    assert (d.x[0], d.x[-1]) == (pytest.approx(X[0]), pytest.approx(X[-1]))
    assert np.array_equal(d.y, Y)


def test_text_between_the_data_rows_drops_nothing(tmp_path: Path) -> None:
    """測定点が始まったあとの文字の行(継ぎ目の見出し、終わりの印)では、点を捨てない。"""
    rows = _xy().splitlines(keepends=True)
    text = "".join([*rows[:300], "range 2\n", *rows[300:], "END\n"])
    assert len(read_powder_data(_write(tmp_path, "a.xy", text))) == len(X)
    # 点の少ないファイルでは、見出しか点かを決めない
    few = "".join(rows[:3]) + "next\n" + "".join(rows[3:9])
    assert len(read_powder_data(_write(tmp_path, "b.xy", few))) == 9


def test_bom_keeps_first_point(tmp_path: Path) -> None:
    d = read_powder_data(_write(tmp_path, "e.xy", "﻿" + _xy()))
    assert len(d) == len(X) and d.x[0] == pytest.approx(10.0)


def test_utf16_text_is_read(tmp_path: Path) -> None:
    p = _write(tmp_path, "u.txt", "2theta\tI\n" + _xy().replace(" ", "\t"), "utf-16")
    d = read_powder_data(p)
    assert len(d) == len(X) and d.x[0] == pytest.approx(10.0) and d.y[-1] == Y[-1]
    assert decode_text(p.read_bytes()).startswith("2theta")


@pytest.mark.parametrize("sep", ["\t", ";", " "])
def test_decimal_comma_with_other_separator_is_read(tmp_path: Path, sep: str) -> None:
    """小数点がカンマでも、列がタブ・セミコロン・空白で区切られていれば読む(欧州設定の書き出し。
    実データでの確認 2026-12-12)。ヘッダの「Step<TAB>0,05」なども読み飛ばす。"""
    head = "ScanningMode\t2Theta/Theta\nDivSlit\t5,00mm\nDivH,L,Slit\t5,00mm\nStep\t0,05\n"
    text = head + "".join(
        f"{a:.3f}{sep}{b:.1f}\n".replace(".", ",") for a, b in zip(X, Y, strict=True)
    )
    d = read_powder_data(_write(tmp_path, "i.txt", text))
    assert len(d) == len(X) and d.x[1] == pytest.approx(X[1]) and d.y[-1] == pytest.approx(Y[-1])
    assert d.metadata.get("decimal_comma") is True


def test_ambiguous_decimal_comma_is_reported(tmp_path: Path) -> None:
    """カンマが小数点にも区切りにも使われている(10,250,1234,5)と決められないので断る。"""
    text = "".join(f"{a:.3f},{b:.1f}\n".replace(".", ",") for a, b in zip(X, Y, strict=True))
    with pytest.raises(ValueError, match="小数点がカンマ"):
        read_powder_data(_write(tmp_path, "i.txt", text))


def test_integer_csv_is_not_mistaken_for_decimal_comma(tmp_path: Path) -> None:
    text = "".join(f"{10 + i},{b}\n" for i, b in enumerate(Y[:200]))
    d = read_powder_data(_write(tmp_path, "int.csv", text))
    assert len(d) == 200 and d.x[0] == 10.0 and d.y[0] == Y[0]


def test_csv_rows_with_integer_angle_are_not_read_as_thousands(tmp_path: Path) -> None:
    """カンマ区切りの「10,128」は 2θ = 10、強度 128(千の位の 10128 と読んで行ごと抜けていた)。"""
    rows = [(9.0 + 0.25 * i, 100 + 7 * i) for i in range(40)]
    d = read_powder_data(_write(tmp_path, "c.csv", "".join(f"{x:g},{y}\n" for x, y in rows)))
    assert len(d) == 40 and list(d.x[:5]) == [9.0, 9.25, 9.5, 9.75, 10.0]
    assert d.y[4] == 128.0
    three = "".join(f"{x:g},{y},{14:03d}\n" for x, y in rows)  # 3 列目(σ)も 3 桁
    assert len(read_powder_data(_write(tmp_path, "c3.csv", three))) == 40
    # 列が空白・タブで区切られていれば、千の位のカンマはこれまでどおり
    tab = "".join(f"{x:.2f}\t{5100 + 10 * i:,}\n" for i, (x, _y) in enumerate(rows))
    assert read_powder_data(_write(tmp_path, "t.txt", tab)).y[0] == 5100.0


def test_joined_scans_are_averaged(tmp_path: Path) -> None:
    d = read_powder_data(_write(tmp_path, "p.xy", _xy() * 3))
    assert len(d) == len(X)


def test_binary_and_excel_are_rejected(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    counts = (100 + 1000 * rng.random(4000)).astype("<f4").tobytes()
    unknown = tmp_path / "unknown.raw"
    unknown.write_bytes(b"RINT2000 RAW FILE".ljust(512, b"\0") + counts)
    assert looks_binary(unknown.read_bytes()[:4000])
    with pytest.raises(ValueError, match="バイナリ"):
        read_powder_data(unknown)
    mixed = tmp_path / "mixed.raw"
    mixed.write_bytes(b"10.00 0.02 90.00\r\n12 34\r\n" + counts)  # ASCII が 2 行あるだけ
    with pytest.raises(ValueError, match="バイナリ"):
        read_powder_data(mixed)
    xlsx = tmp_path / "data.csv"
    with zipfile.ZipFile(xlsx, "w") as z:
        z.writestr("xl/worksheets/sheet1.xml", "<sheetData/>")
    with pytest.raises(ValueError, match="Excel"):
        read_powder_data(xlsx)
    # UTF-16 は NUL を含むがバイナリではない
    assert not looks_binary("10.0 1\n".encode("utf-16"))


def test_too_few_points_message(tmp_path: Path) -> None:
    d = read_powder_data(_write(tmp_path, "t.xy", "10.0 100\n10.1 0\n10.2 50\n"))
    msg = too_few_points_message(d, "t.xy")
    assert msg is not None and "3 点" in msg and len(d) < MIN_POINTS
    assert too_few_points_message(read_powder_data(_write(tmp_path, "a.xy", _xy())), "a") is None


def test_decimal_comma_edge_cases(tmp_path: Path) -> None:
    """小数点カンマの判定の境界(Gemini のレビュー 2026-12-13)。"""
    # ヘッダにピリオドがあっても、データの行だけで判定する
    rows = "".join(
        f"{a:.2f}\t{b:.3f}\n".replace(".", ",") for a, b in zip(X[:300], Y[:300], strict=True)
    )
    d = read_powder_data(_write(tmp_path, "h.txt", "# Wavelength 1.5406\n# v2.1\n" + rows))
    assert d.metadata.get("decimal_comma") and d.x[1] == pytest.approx(round(X[1], 2))
    # 刻みが粗い(10,0 / 10,5)ときも小数点として読む(以前は y = 0、σ = 183 になった)
    coarse = "".join(f"{10 + 0.5 * i:.1f}\t{100 + i:.1f}\n".replace(".", ",") for i in range(60))
    d = read_powder_data(_write(tmp_path, "c.txt", coarse))
    assert d.x[1] == pytest.approx(10.5) and d.y[0] == pytest.approx(100.0)
    # カンマの後ろがどれも 3 桁(千の位とも小数 3 桁とも読める)なら決めずに断る
    thousands = "".join(f"{1000 + 5 * i:,}\t{1234 + i:,}\n" for i in range(60))
    with pytest.raises(ValueError, match="小数点がカンマ"):
        read_powder_data(_write(tmp_path, "t.txt", thousands))
    mixed = "".join(f"{1000 + i}\t{183 + i},167\n" for i in range(60))
    with pytest.raises(ValueError, match="小数点がカンマ"):
        read_powder_data(_write(tmp_path, "m.txt", mixed))  # 以前は y = 183、σ = 167
    # 数値で始まるヘッダに桁区切りの多い数があっても、ファイル全体は読める
    d = read_powder_data(_write(tmp_path, "g.txt", "2026 1,234,567 counts\n" + rows))
    assert d.metadata.get("decimal_comma") and len(d) == 300


def test_decimal_comma_detection_second_review(tmp_path: Path) -> None:
    """小数点カンマの判定の境界(Gemini のレビュー 2 回目、2026-12-13)。"""
    csv_rows = "".join(f"{10 + i},{100 + i}\n" for i in range(60))
    # 数字やハイフンで始まるヘッダ、行末のコメント、カンマのあとの空白の普通の CSV は読める
    for head in ("2026-12-13 Cu Kalpha\n", "--- data ---\n"):
        d = read_powder_data(_write(tmp_path, "a.csv", head + csv_rows))
        assert len(d) == 60 and d.x[0] == 10.0 and d.y[0] == 100.0
    d = read_powder_data(_write(tmp_path, "b.csv", "10,100 # start\n" + csv_rows[7:]))
    assert d.x[0] == 10.0 and d.y[0] == 100.0
    spaced = "".join(f"{10 + i},{100 + i}, {10 + i % 3}\n" for i in range(60))
    d = read_powder_data(_write(tmp_path, "c.csv", spaced))
    assert d.x[0] == 10.0 and d.y[0] == 100.0
    # 欧州式の日付の行があっても、小数点カンマと判定する
    rows = "".join(f"{10 + 0.02 * i:.2f}\t{100.5 + i:.1f}\n".replace(".", ",") for i in range(60))
    d = read_powder_data(_write(tmp_path, "d.txt", "13.12.2026 14:30\n" + rows))
    assert d.metadata.get("decimal_comma") and d.x[1] == pytest.approx(10.02)
    # 採らなかったヘッダの「1,5406」を手がかりにしない(3 桁ばかりのデータは決めずに断る)
    three = "".join(f"{10 + i},000\t{100 + i}\n" for i in range(60))
    with pytest.raises(ValueError, match="小数点がカンマ"):
        read_powder_data(_write(tmp_path, "e.txt", "1,5406 Angstrom\n" + three))
    # 指数表記の小数点カンマは千の位になりえないので読む
    expo = "".join(f"{1 + 0.002 * i:.3e}\t{1.234 + i:.3e}\n".replace(".", ",") for i in range(60))
    d = read_powder_data(_write(tmp_path, "f.txt", expo))
    assert d.x[0] == pytest.approx(1.0) and d.y[0] == pytest.approx(1.234)


def test_decimal_comma_rows_are_not_fullprof(tmp_path: Path) -> None:
    """1 行目が整数の 3 つでも、続く行が小数点カンマなら FullProf の自由形式とみなさない。"""
    rows = "".join(f"{5 + 0.02 * i:.2f}\t{1.5 + i:.1f}\n".replace(".", ",") for i in range(60))
    d = read_powder_data(_write(tmp_path, "g.txt", "5\t1\t10\n" + rows))
    assert d.metadata.get("format") == "xy" and d.x[1] == pytest.approx(5.02)
    rows2 = "".join(
        f"{10 + 0.02 * i:.2f}\t{101.234 + i:.3f}\n".replace(".", ",") for i in range(60)
    )
    d = read_powder_data(_write(tmp_path, "h.txt", rows2.replace("\n", " # deg.\n", 1)))
    assert d.metadata.get("format") == "xy" and d.x[1] == pytest.approx(10.02)
