"""コードレビュー(2026-12-16)の回折データ・装置ファイルの読み込みの回帰テスト。

IO-2(CSV の引用符)、IO-3(数で始まる見出しと小数点のカンマ)、IO-4(3 列の XYE と RIETAN)、
IO-5(pdCIF の文字コード)、IO-6(Z-Rietveld の σ² = 0)、IO-8 / IO-9(BOM)、
IO-10(Rigaku の複数スキャン)。
"""

from __future__ import annotations

import codecs
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.io import read_powder_data
from kaisetsu.io.readers.opxrd import read_opxrd
from kaisetsu.io.readers.pdcif import read_pdcif
from kaisetsu.io.readers.rietan import is_rietan_block
from kaisetsu.io.readers.vendors import parse_ras_text
from kaisetsu.io.readers.xy import parse_xy_text
from kaisetsu.pattern.instrument import CWInstrument
from kaisetsu.pattern.tof import TOFInstrument

N = 60


# ---------------------------------------------------------------- IO-2: CSV の引用符
def test_csv_with_every_field_quoted(tmp_path: Path) -> None:
    """IO-2: "10.00","1234" の形の CSV(以前は「数値データが読めませんでした」)。"""
    rows = ['"2theta","Intensity"'] + [f'"{10 + 0.02 * i:.2f}","{1000 + i}"' for i in range(N)]
    p = tmp_path / "quoted.csv"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    d = read_powder_data(p)
    assert len(d) == N
    assert d.x[0] == pytest.approx(10.0) and d.x[-1] == pytest.approx(10 + 0.02 * (N - 1))
    assert np.array_equal(d.y, 1000.0 + np.arange(N))


def test_csv_with_quoted_thousands_separator(tmp_path: Path) -> None:
    """IO-2: Excel は桁区切りのある数だけ "1,234" と書く(以前はその行だけ黙って抜けた)。"""
    counts = [900 + 5 * i for i in range(N)]  # 900〜1195: 途中から引用符付きになる
    rows = []
    for i, c in enumerate(counts):
        cell = f'"{c:,}"' if c >= 1000 else str(c)
        rows.append(f"{10 + 0.02 * i:.2f},{cell}")
    assert '"1,000"' in rows[20] and '"' not in rows[19]
    p = tmp_path / "excel.csv"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    d = read_powder_data(p)
    assert len(d) == N  # 行が抜けない
    assert np.array_equal(d.y, np.array(counts, dtype=float))
    assert np.allclose(np.diff(d.x), 0.02)
    # 角度が整数だけの表(ピリオドがどこにも無い)でも、列の区切りがカンマなら千の位
    d2 = parse_xy_text("\n".join(f'{10 + i},"{1000 + i:,}"' for i in range(N)), "t")
    assert len(d2) == N and d2.y[0] == 1000.0 and d2.x[1] == 11.0


def test_quoted_decimal_comma_fields() -> None:
    """IO-2: 引用符の中のカンマは、列の区切りがセミコロンなら小数点のまま読む。"""
    text = "\n".join(f'"{10 + 0.05 * i:.2f}";"{183.5 + i:.1f}"' for i in range(N)).replace(".", ",")
    d = parse_xy_text(text, "t")
    assert len(d) == N and d.metadata.get("decimal_comma") is True
    assert d.x[1] == pytest.approx(10.05) and d.y[0] == pytest.approx(183.5)


# ---------------------------------------------------------------- IO-3: 数で始まる見出し
def test_header_starting_with_number_keeps_decimal_comma() -> None:
    """IO-3: 「1.5406 wavelength」のピリオドで、本文の小数点のカンマを区切りと読まない。

    以前は「10,0 100,5」を x = 10、y = 0、σ = 100 と読み、y が全部 0 のデータになった。
    """
    rows = ["1.5406 wavelength"] + [
        f"{10 + i:.1f} {100.5 + i:.1f}".replace(".", ",") for i in range(N)
    ]
    d = parse_xy_text("\n".join(rows), "t")
    assert len(d) == N and d.metadata.get("decimal_comma") is True
    assert np.allclose(d.x, 10.0 + np.arange(N))
    assert np.allclose(d.y, 100.5 + np.arange(N))


def test_header_starting_with_number_keeps_thousands_reading() -> None:
    """IO-3 の裏: 本文の小数点がピリオドなら、千の位のカンマは今までどおり読む。"""
    rows = ["1.5406 wavelength"] + [f"{10 + 0.02 * i:.2f} {5000 + i:,}" for i in range(N)]
    d = parse_xy_text("\n".join(rows), "t")
    assert len(d) == N and d.y[0] == 5000.0 and "decimal_comma" not in d.metadata


# ---------------------------------------------------------------- IO-4: 3 列の XYE と RIETAN
def test_three_column_xye_is_not_a_rietan_block(tmp_path: Path) -> None:
    """IO-4: 「50.00 12 3.5」で始まる 18 行の XYE を「点数 50、開始角 12、刻み 3.5」と読まない。"""
    rows = [f"{50 + 0.01 * i:.2f} {12 + (i % 3)} {3.5:.1f}" for i in range(18)]
    text = "\n".join(rows) + "\n"
    assert not is_rietan_block(text, complete=True)
    p = tmp_path / "short.xye"
    p.write_text(text, encoding="utf-8")
    d = read_powder_data(p)
    assert len(d) == 18 and d.metadata["format"] == "xy"
    assert d.x[0] == pytest.approx(50.0) and d.x[-1] == pytest.approx(50.17)


def test_rietan_block_with_three_values_per_line_still_read(tmp_path: Path) -> None:
    """IO-4 の裏: 1 行に強度が 3 個ずつの「点数 開始角 刻み」形式は今までどおり RIETAN。"""
    rng = np.random.default_rng(1)
    y = rng.integers(100, 900, 51)
    body = "\n".join(" ".join(str(v) for v in y[i : i + 3]) for i in range(0, 51, 3))
    p = tmp_path / "block.int"
    p.write_text(f"51 10.0 0.02\n{body}\n", encoding="utf-8")
    d = read_powder_data(p)
    assert d.metadata["format"] == "rietan" and len(d) == 51
    assert np.array_equal(d.y, y.astype(float))


# ---------------------------------------------------------------- IO-5: pdCIF の文字コード
_PDCIF = """data_test
_pd_phase_name 'NAME'
_diffrn_radiation_probe 'PROBE'
_diffrn_radiation_wavelength 1.5406
loop_
_pd_meas_2theta_scan
_pd_meas_intensity_total
10.0 100
10.1 110
10.2 120
10.3 130
"""


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16", "cp932"])
def test_pdcif_encodings(tmp_path: Path, encoding: str) -> None:
    """IO-5: BOM 付き UTF-8、UTF-16、cp932 の pdCIF(構造の CIF と同じ扱い)。

    BOM 付きと UTF-16 は解釈できず、cp932 は日本語の入った値を取り出すところで止まっていた。
    """
    p = tmp_path / "t.cif"
    text = _PDCIF.replace("NAME", "酸化物の試料").replace("PROBE", "X線")
    p.write_bytes(text.encode(encoding))
    d = read_pdcif(p)
    assert list(d.x) == [10.0, 10.1, 10.2, 10.3] and d.y[-1] == 130.0
    assert d.metadata["wavelength"] == pytest.approx(1.5406)
    assert d.metadata["probe"] == "X線"
    assert len(read_powder_data(p)) == 4


# ---------------------------------------------------------------- IO-8: opXRD の BOM
def test_opxrd_json_with_bom(tmp_path: Path) -> None:
    """IO-8: BOM 付きの opXRD JSON(判定は通るのに読み込みで JSON のエラーになっていた)。"""
    x = (10 + 0.02 * np.arange(N)).round(4).tolist()
    y = (100.0 + np.arange(N)).tolist()
    p = tmp_path / "pattern.json"
    p.write_bytes(codecs.BOM_UTF8 + json.dumps({"two_theta_values": x, "intensities": y}).encode())
    assert len(read_opxrd(p).data) == N
    d = read_powder_data(p)
    assert d.metadata["format"] == "opXRD" and len(d) == N and d.y[0] == 100.0


# ---------------------------------------------------------------- IO-9 / IO-6: Z-Rietveld
_ZD_CW = "\r".join(
    [
        "[File format version] 1",
        "[Beam type] X-Ray",
        "[Measurement method] Dispersive Conventional Slit",
        "\t[Wave length]",
        "\t\t[Value] 1.54056",
        "\t[End]",
        "[Profile function initial value]",
        "\t[Identifier] TypeA1FCJ",
        "\t[W]",
        "\t\t[Value] 0.001297",
        "\t[End]",
        "[End]",
    ]
)


def _zd_tof(sig: tuple[float, float, float], gamma: tuple[float, float, float]) -> str:
    lines = [
        "[File format version] 1",
        "[Beam type] Neutron",
        "[Measurement method] Time Of Flight",
        "\t[Diffraction angle] 155",
        "[Conversion parameters]",
        "\t[Value] -1.78",
        "[Conversion parameters]",
        "\t[Value] 14174.08",
        "[End]",
        "[Default profile model function identifier] Type0m",
        "[Profile function]",
        "\t[Identifier] Type0m",
    ]
    for k, v in enumerate(sig):
        lines += [f"\t[SigmaSquare{k}]", f"\t\t[Value] {v}", "\t[End]"]
    for k, v in enumerate(gamma):
        lines += [f"\t[Gamma{k}]", f"\t\t[Value] {v}", "\t[End]"]
    return "\r".join([*lines, "[End]"])


def test_zdiffractometer_with_bom(tmp_path: Path) -> None:
    """IO-9: BOM 付きの .zDiffractometer(以前は GSAS-II の .instprm として読もうとして断った)。"""
    cw = tmp_path / "lab.zDiffractometer"
    cw.write_bytes(codecs.BOM_UTF8 + _ZD_CW.encode("utf-8"))
    inst = CWInstrument.from_instrument_file(cw)
    assert inst.radiation.wavelength == pytest.approx(1.54056)
    tof = tmp_path / "tof.zDiffractometer"
    tof.write_bytes(codecs.BOM_UTF8 + _zd_tof((0.5, 33.7, 0.0), (0.1, 2.3, 0.0)).encode("utf-8"))
    t = TOFInstrument.from_instrument_file(tof)
    assert t.difc == pytest.approx(14174.08) and t.sig1 == pytest.approx(33.7)


def test_gsas_prm_with_bom(tmp_path: Path) -> None:
    """IO-9: BOM 付きの GSAS .prm は 1 行目(INS で始まる)も読む。"""
    text = (
        "INS   HTYPE   PXCR\n"
        "INS  1 ICONS  1.540500  1.544300    0.0000               0.780    0     0.500\n"
        "INS  1PRCF1     3   19   0.00100\n"
        "INS  1PRCF11       2.000000      -2.000000       5.000000   0.000000E+00\n"
        "INS  1PRCF12       1.000000       2.000000       0.010000       0.020000\n"
    )
    p = tmp_path / "lab.prm"
    p.write_bytes(codecs.BOM_UTF8 + text.encode("utf-8"))
    inst = CWInstrument.from_instrument_file(p)
    assert inst.radiation.wavelength == pytest.approx(1.5405)
    assert inst.radiation.wavelength2 == pytest.approx(1.5443)


def test_zdiffractometer_explicit_zero_sigma(tmp_path: Path) -> None:
    """IO-6: SigmaSquare が 3 つとも 0 と書かれていれば 0 にする(既定の sig1 = 50 を残さない)。"""
    p = tmp_path / "lorentz.zDiffractometer"
    p.write_text(_zd_tof((0.0, 0.0, 0.0), (0.2, 2.3, 0.0)), encoding="utf-8")
    inst = TOFInstrument.from_instrument_file(p)
    assert (inst.sig0, inst.sig1, inst.sig2) == (0.0, 0.0, 0.0)
    assert inst.x == pytest.approx(2.3)
    # 幅が何も書かれていない(σ² も γ も 0)なら、幅 0 のピークにせず既定のまま
    q = tmp_path / "empty.zDiffractometer"
    q.write_text(_zd_tof((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), encoding="utf-8")
    assert TOFInstrument.from_instrument_file(q).sig1 == pytest.approx(TOFInstrument(1.0).sig1)


# ---------------------------------------------------------------- IO-10: Rigaku の複数スキャン
def _ras_scan(start: float, base: int) -> str:
    rows = "".join(f"{start + 0.02 * i:.4f} {base + i:.4f} 1.0000\n" for i in range(5))
    return (
        "*RAS_HEADER_START\n"
        '*HW_XG_TARGET_NAME "Cu"\n'
        '*MEAS_COND_XG_WAVE_LENGTH_ALPHA1 "1.540593"\n'
        "*RAS_HEADER_END\n"
        "*RAS_INT_START\n" + rows + "*RAS_INT_END\n"
    )


def test_ras_with_several_scans_records_the_count(tmp_path: Path) -> None:
    """IO-10: 複数のスキャンがある .ras は 1 つ目を読み、数を metadata["n_scans"] に残す。"""
    text = "*RAS_DATA_START\n" + _ras_scan(10.0, 100) + _ras_scan(40.0, 500) + "*RAS_DATA_END\n"
    p = tmp_path / "two.ras"
    p.write_text(text, encoding="utf-8")
    d = read_powder_data(p)
    assert d.metadata["n_scans"] == 2
    assert len(d) == 5 and d.x[0] == pytest.approx(10.0) and d.y[0] == 100.0
    one = parse_ras_text("*RAS_DATA_START\n" + _ras_scan(10.0, 100) + "*RAS_DATA_END\n", "one")
    assert one.metadata["n_scans"] == 1


def test_rasx_with_several_scans_records_the_count(tmp_path: Path) -> None:
    """IO-10: Data0、Data1、… に分かれた .rasx も同じ(Data10 より Data2 が先)。"""
    p = tmp_path / "many.rasx"
    with zipfile.ZipFile(p, "w") as zf:
        for k in (10, 2, 1, 0):  # zip の中の並びは番号順とは限らない
            zf.writestr(
                f"Data{k}/Profile0.txt",
                "".join(f"{10 + k + 0.02 * i:.4f}\t{100 * (k + 1) + i}\t1.0\n" for i in range(4)),
            )
            zf.writestr(
                f"Data{k}/MesurementConditions0.xml",
                '<?xml version="1.0"?><MeasurementConditions><XrayGenerator>'
                f"<TargetName>Cu</TargetName><WavelengthKalpha1>{1.54 + 0.001 * k:.4f}"
                "</WavelengthKalpha1></XrayGenerator></MeasurementConditions>",
            )
    d = read_powder_data(p)
    assert d.metadata["n_scans"] == 4
    assert len(d) == 4 and d.x[0] == pytest.approx(10.0) and d.y[0] == 100.0
    assert d.metadata["wavelength"] == pytest.approx(1.54)  # 読んだスキャン(Data0)の条件
