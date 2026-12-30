"""コードレビュー(2026-12-12)のデータ・装置ファイルの読み込みの回帰テスト。

IO-3、IO-4、IO-5、IO-7、IO-8 / C-16、IO-9、IO-10、C-17、PF-2、PF-4。
記録: docs/validation/review_2026-12-12.md。
"""

from __future__ import annotations

import codecs
import zipfile
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.io import read_powder_data
from kaisetsu.io.readers import bank_count, bank_numbers
from kaisetsu.io.readers.gsas import gsas_bank_of
from kaisetsu.io.readers.vendors import parse_ras_text
from kaisetsu.io.readers.xy import parse_xy_text
from kaisetsu.pattern.instrument import CWInstrument
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.pdf.data import read_pdf_data

COUNTS = [165, 165, 174, 137, 158, 145, 168, 166, 140, 156, 115, 160, 145]


def _asc_text(groups: int = 1) -> str:
    head = (
        "*TYPE\t\t=  Raw\n*SAMPLE\t\t=  Si\n*GROUP_COUNT\t=  {g}\n*XRAY_CHAR\t=  K-ALPHA\n"
        "*WAVE_LENGTH1\t=  1.54056\n*WAVE_LENGTH2\t=  1.5444\n*XUNIT\t\t=  deg.\n*BEGIN\n"
    ).replace("{g}", str(groups))
    body = ""
    for g in range(groups):
        body += (
            f"*GROUP\t\t=  {g}\n*START\t\t=  {10.0 + g:.4f}\n*STOP\t\t=  90.0000\n"
            f"*STEP\t\t=  0.0200\n*COUNT\t\t=  {len(COUNTS)}\n"
        )
        rows = [COUNTS[i : i + 4] for i in range(0, len(COUNTS), 4)]
        body += "".join(", ".join(str(c + 1000 * g) for c in r) + "\n" for r in rows)
        body += "*END\n"
    return head + body + "*EOF\n"


def test_rigaku_asc_counts_only(tmp_path: Path) -> None:
    """IO-4: 本文の「165, 165, 174, 137」を (2θ, 強度, σ) と読まない。2 グループなら 1 つ目。"""
    p = tmp_path / "si.asc"
    p.write_text(_asc_text(groups=2), encoding="utf-8")
    d = read_powder_data(p)
    assert d.metadata["format"] == "rigaku-asc" and d.metadata["n_groups"] == 2
    assert np.array_equal(d.y, COUNTS)
    assert d.x[0] == pytest.approx(10.0) and d.x[1] - d.x[0] == pytest.approx(0.02)
    assert d.metadata["wavelength"] == pytest.approx(1.54056)
    assert d.metadata["wavelength2"] == pytest.approx(1.5444)


def test_bruker_uxd_counts_only(tmp_path: Path) -> None:
    """IO-4: UXD の _COUNTS の後の強度の並び。"""
    lines = "".join(" ".join(f"{c:8d}" for c in COUNTS[i : i + 8]) + "\n" for i in range(0, 13, 8))
    text = (
        "; converted by XCH V1.0\n_FILEVERSION=1\n_ANODE='Cu'\n_WL1=1.5406\n_WL2=1.54439\n"
        "; Data for range 1\n_STEPSIZE=0.02\n_START=10.0\n_2THETA=10.0\n_COUNTS\n" + lines
    )
    p = tmp_path / "si.uxd"
    p.write_text(text, encoding="utf-8")
    d = read_powder_data(p)
    assert d.metadata["format"] == "bruker-uxd" and d.metadata["target"] == "Cu"
    assert np.array_equal(d.y, COUNTS) and d.x[-1] == pytest.approx(10.0 + 0.02 * 12)


def test_xy_rejects_first_column_that_is_not_an_angle() -> None:
    """IO-4: ファイルの順で 1 列目が増えも減りもしないなら角度ではない。"""
    rng = np.random.default_rng(0)
    text = "".join(f"{v:.0f} {w:.0f} {u:.0f}\n" for v, w, u in rng.integers(100, 200, (40, 3)))
    with pytest.raises(ValueError, match="順に増えていません"):
        parse_xy_text(text, "t")


def test_xy_thousands_separator() -> None:
    """IO-4: 「10.00 5,100」の 5,100 は千の位のカンマ(以前は y = 5、σ = 100)。"""
    text = "".join(f"{10 + 0.02 * i:.2f} {5000 + i:,}\n" for i in range(20))
    d = parse_xy_text(text, "t")
    assert d.y[0] == 5000 and d.y[-1] == 5019


def test_tof_histogram_igor_and_large_x_are_marked_as_tof() -> None:
    """IO-3: Z-Rietveld の TOF の .histogramIgor("WAVES tof, …")と、x が 360 を超えるデータ。"""
    body = "".join(f"{1501 + 2 * i} 0.07 0.02 1\n" for i in range(20))
    d = parse_xy_text("IGOR\nWAVES tof, yint, yerr, nc\nBEGIN\n" + body + "END\n", "t")
    assert d.metadata["xunit"] == "tof_us"
    d2 = parse_xy_text("".join(f"{5000 + 3 * i} {100 + i}\n" for i in range(20)), "t")
    assert d2.metadata["xunit"] == "tof_us"
    d3 = parse_xy_text("".join(f"{10 + 0.02 * i:.2f} {100 + i}\n" for i in range(20)), "t")
    assert "xunit" not in d3.metadata


def test_sigma_column_with_a_missing_value() -> None:
    """IO-7: σ に nan が 1 つあっても σ 列は使う(その点だけ計数統計)。σ ≤ 0 は重み 0。"""
    rows = [f"{10 + 0.02 * i:.2f} {400 + i} 5\n" for i in range(12)]
    rows[3] = "10.06 403 nan\n"
    rows[5] = "10.10 405 0\n"
    d = parse_xy_text("".join(rows), "t")
    assert d.weight is not None
    assert d.weight[0] == pytest.approx(1 / 25)
    assert d.weight[3] == pytest.approx(1 / 403)
    assert d.weight[5] == 0.0


def test_duplicate_angles_use_weighted_mean() -> None:
    """C-17: 同じ 2θ の点は重み付き平均(重み 0 の点は効かない)。"""
    text = "10.0 100 1\n10.0 110 10\n10.02 200 2\n10.02 1000 0\n" + "".join(
        f"{10.04 + 0.02 * i:.2f} 300 3\n" for i in range(10)
    )
    d = parse_xy_text(text, "t")
    assert d.y[0] == pytest.approx((100 * 1 + 110 * 0.01) / 1.01)
    assert d.y[1] == pytest.approx(200.0)
    assert d.weight is not None
    assert d.weight[0] == pytest.approx(1.01) and d.weight[1] == pytest.approx(0.25)


def test_three_column_xye_with_bom_is_not_fullprof(tmp_path: Path) -> None:
    """IO-8 / C-16: BOM + CRLF + 行末の空白の 3 列 XYE を FullProf の自由形式と取り違えない。"""
    x = 5.0 + 0.02 * np.arange(1001)
    text = "".join(f"{v:.2f} {0.1 * (i + 1):.1f} 20.0  \r\n" for i, v in enumerate(x))
    p = tmp_path / "a.xye"
    p.write_bytes(codecs.BOM_UTF8 + text.encode("utf-8"))
    d = read_powder_data(p)
    assert d.metadata["format"] == "xy" and len(d) == 1001


def test_fullprof_free_format_with_bom(tmp_path: Path) -> None:
    """IO-8: 判定と読み込みの復号をそろえる(BOM 付きの FullProf 自由形式)。"""
    y = np.arange(100, 400, 3)
    body = "".join(" ".join(f"{v:7d}" for v in y[i : i + 10]) + "\n" for i in range(0, len(y), 10))
    p = tmp_path / "fp.dat"
    p.write_bytes(
        codecs.BOM_UTF8 + f"  10.0  0.02  {10 + 0.02 * (len(y) - 1):.2f}\n{body}".encode()
    )
    d = read_powder_data(p)
    assert d.metadata["format"] == "fullprof-free" and np.array_equal(d.y, y)


def test_rasx_profile_with_bom(tmp_path: Path) -> None:
    """IO-5: .rasx の Profile0.txt が BOM 付きでも 1 点目を落とさない。"""
    prof = "".join(f"{10 + 0.02 * i:.2f}\t{100 + i}\t1.0\n" for i in range(60))
    p = tmp_path / "a.rasx"
    with zipfile.ZipFile(p, "w") as zf:
        zf.writestr("Data0/Profile0.txt", codecs.BOM_UTF8 + prof.encode("utf-8"))
    d = read_powder_data(p)
    assert len(d) == 60 and d.x[0] == pytest.approx(10.0)


def test_ras_header_with_empty_value() -> None:
    """IO-10: .ras のヘッダの値が空("")でも読める。"""
    body = "".join(f"{10 + 0.02 * i:.4f} {100 + i} 1.0000\n" for i in range(60))
    text = (
        '*RAS_DATA_START\n*RAS_HEADER_START\n*MEAS_COND_XG_WAVE_LENGTH_ALPHA1 ""\n'
        '*MEAS_SCAN_STEP ""\n*RAS_HEADER_END\n*RAS_INT_START\n' + body + "*RAS_INT_END\n"
    )
    d = parse_ras_text(text, "t")
    assert len(d) == 60 and "wavelength" not in d.metadata


def test_gr_with_bom_and_blank_line_in_the_middle(tmp_path: Path) -> None:
    """IO-9: G(r) の BOM と、データの途中の空行。"""
    r = 0.01 * np.arange(1, 301)
    rows = [f"{v:.2f} {np.sin(v):.5f}\n" for v in r]
    rows.insert(150, "\n")
    p = tmp_path / "a.gr"
    p.write_bytes(codecs.BOM_UTF8 + "".join(rows).encode("utf-8"))
    d = read_pdf_data(p)
    assert len(d.r) == 300 and d.r[0] == pytest.approx(0.01)


def _tof_bank(n: int, difc: float, tth: float) -> str:
    return (
        f"#Bank {n}: GSAS-II instrument parameter file; do not add/delete items!\n"
        f"Type:PNT\nBank:{n}\nfltPath:25.0\n2-theta:{tth}\ndifC:{difc}\ndifA:0.0\ndifB:0.0\n"
        "Zero:0.0\nalpha:0.1\nbeta-0:0.03\nbeta-1:0.002\nbeta-q:0.0\nsig-0:0.0\nsig-1:150.0\n"
        "sig-2:0.0\nsig-q:0.0\nX:0.0\nY:0.0\nZ:0.0\n"
    )


def test_instprm_bank_is_chosen_by_its_number(tmp_path: Path) -> None:
    """複数バンクの .instprm は、`#Bank n:` に書いてある番号で選ぶ(GSAS-II と同じ)。

    以前は上から何番目かで選んでいたので、バンク 2 と 3 だけのファイルで、バンク 2 を頼むと
    バンク 3 の値が返り、バンク 3 は「ありません」になった。
    """
    p = tmp_path / "two.instprm"
    p.write_text(_tof_bank(3, 3000.0, 60.0) + _tof_bank(2, 2000.0, 90.0), encoding="utf-8")
    assert TOFInstrument.from_instrument_file(p, bank=2).difc == 2000.0
    assert TOFInstrument.from_instrument_file(p, bank=3).difc == 3000.0
    # 番号を決めなければ、いちばん小さい番号(GSAS-II と同じ)
    assert TOFInstrument.from_instrument_file(p).difc == 2000.0
    with pytest.raises(ValueError, match=r"バンク 1 .*バンク 2, 3"):
        TOFInstrument.from_instrument_file(p, bank=1)
    # 番号の無い区切り、同じ番号が 2 つあるファイルは、上から何番目かで選ぶ
    text = p.read_text(encoding="utf-8")
    p.write_text(text.replace("#Bank 3:", "#Bank:").replace("Bank:3", ""), encoding="utf-8")
    assert TOFInstrument.from_instrument_file(p, bank=1).difc == 3000.0
    p.write_text(_tof_bank(1, 3000.0, 60.0) + _tof_bank(1, 2000.0, 90.0), encoding="utf-8")
    assert TOFInstrument.from_instrument_file(p, bank=2).difc == 2000.0


def test_gsas_data_carries_the_number_on_its_bank_line(tmp_path: Path) -> None:
    """データの BANK 行の番号を残す(装置ファイルのバンクと照らすのは、並び順でなくこの番号)。"""
    line = "BANK {n} 4 1 CONST 2400 5 0 0\n 1   100 1   200 1   300 1   400\n"
    p = tmp_path / "banks.gsa"
    p.write_text("title\n" + line.format(n=2) + line.format(n=5), encoding="latin-1")
    assert bank_numbers(p) == [2, 5] and bank_count(p) == 2
    second = read_powder_data(p, bank=2)  # 読むときは、上から何番目か
    assert second.metadata["bank"] == 2 and second.metadata["bank_number"] == 5
    # 同じ番号が並ぶファイルは、選ぶための番号としては使えないので、並び順にする
    p.write_text("title\n" + line.format(n=1) + line.format(n=1), encoding="latin-1")
    assert bank_numbers(p) == [1, 2]
    assert read_powder_data(p, bank=2).metadata["bank_number"] == 2
    p.write_text("title\n" + line.format(n="A"), encoding="latin-1")
    assert bank_numbers(p) == [1] and read_powder_data(p).metadata["bank_number"] == 1
    assert bank_numbers(tmp_path) == [1]


def test_bank_number_of_data_saved_without_one(tmp_path: Path) -> None:
    """番号を残していなかった版(0.1.28 まで)のデータは、元のファイルから番号を引く。"""
    line = "BANK {n} 4 1 CONST 2400 5 0 0\n 1   100 1   200 1   300 1   400\n"
    p = tmp_path / "banks.gsa"
    p.write_text("title\n" + line.format(n=2) + line.format(n=3), encoding="latin-1")
    meta = dict(read_powder_data(p, bank=2).metadata)
    assert gsas_bank_of(meta) == 3
    del meta["bank_number"]
    assert gsas_bank_of(meta) == 3
    p.unlink()
    assert gsas_bank_of(meta) is None  # 元のファイルが無ければ分からない
    assert gsas_bank_of({"format": "xy"}) is None


def test_constant_wavelength_files_with_several_banks(tmp_path: Path, data_dir: Path) -> None:
    """定波長の装置ファイルも、データの番号のバンクを読む(1 バンクだけなら番号によらない)。"""
    bank = (
        "#Bank {n}: GSAS-II instrument parameter file; do not add/delete items!\n"
        "Type:PNC\nBank:{n}\nLam:{lam}\nZero:0.0\nPolariz.:0.0\nU:100.0\nV:-100.0\nW:100.0\n"
        "X:0.0\nY:0.0\nZ:0.0\nSH/L:0.02\nAzimuth:0.0\n"
    )
    p = tmp_path / "two.instprm"
    p.write_text(bank.format(n=1, lam=1.5) + bank.format(n=2, lam=2.4), encoding="utf-8")
    assert CWInstrument.from_instrument_file(p).radiation.wavelength == 1.5
    assert CWInstrument.from_instrument_file(p, bank=2).radiation.wavelength == 2.4
    one = data_dir / "pbso4" / "INST_XRY.PRM"
    expected = CWInstrument.from_instrument_file(one)
    assert CWInstrument.from_instrument_file(one, bank=2) == expected


def test_instprm_banks_and_semicolons(tmp_path: Path) -> None:
    """PF-2: 複数バンクの .instprm はデータのバンク。; 区切りも読む。difC が無ければエラー。"""
    p = tmp_path / "two.instprm"
    p.write_text(_tof_bank(1, 9000.0, 90.0) + _tof_bank(2, 5000.0, 150.0), encoding="utf-8")
    assert TOFInstrument.from_instrument_file(p).difc == 9000.0  # 以前は最後のバンク(5000)
    t2 = TOFInstrument.from_instrument_file(p, bank=2)
    assert t2.difc == 5000.0 and t2.two_theta == 150.0
    with pytest.raises(ValueError, match="バンク 3"):
        TOFInstrument.from_instrument_file(p, bank=3)
    # 1 バンク分のファイル(バンクごとに別ファイルで配られる形)は、データのバンク番号によらず使う
    one = tmp_path / "bank3.instprm"
    one.write_text(_tof_bank(3, 7000.0, 120.0), encoding="utf-8")
    assert TOFInstrument.from_instrument_file(one, bank=3).difc == 7000.0
    s = tmp_path / "semi.instprm"
    s.write_text(
        "#GSAS-II instrument parameter file; do not add/delete items!\n"
        "Type:PNT;Bank:1;fltPath:25.0;2-theta:90.0;difC:9000.0;difA:0.0;difB:0.0;Zero:0.0\n"
        "alpha:0.1;beta-0:0.03;beta-1:0.002;sig-1:150.0\n",
        encoding="utf-8",
    )
    t = TOFInstrument.from_instrument_file(s)
    assert t.difc == 9000.0 and t.sig1 == 150.0
    c = tmp_path / "semi_cw.instprm"
    c.write_text(
        "#GSAS-II instrument parameter file; do not add/delete items!\n"
        "Type:PXC;Bank:1;Lam1:1.5405;Lam2:1.5443;Zero:0.0;Polariz.:0.7;I(L2)/I(L1):0.5\n"
        "U:2.0;V:-2.0;W:5.0;X:0.5;Y:1.0;Z:0.0;SH/L:0.03;Azimuth:0.0\n",
        encoding="utf-8",
    )
    assert CWInstrument.from_instrument_file(c).radiation.wavelength == pytest.approx(1.5405)
    bad = tmp_path / "nodifc.instprm"
    bad.write_text("Type:PNT\nBank:1\n2-theta:90.0\nsig-1:150.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="difC"):
        TOFInstrument.from_instrument_file(bad)


def test_negative_tof_bank_angle_uses_its_magnitude() -> None:
    """PF-4: バンクの 2θ が負(-90)でも強度が 0 にならない(|2θ| を使う。GSAS-II と同じ)。"""
    from kaisetsu.api import AtomSite, Lattice, PhaseContribution, SpaceGroup, Structure
    from kaisetsu.pattern.tof import calculate_pattern_tof

    st = Structure(
        Lattice.cubic(3.524),
        SpaceGroup.from_symbol("Fm-3m"),
        [AtomSite("Ni", "Ni", [0, 0, 0], u_iso=0.005)],
    )
    x = np.linspace(4000.0, 12000.0, 2000)
    ys = []
    for tth in (90.0, -90.0):
        inst = TOFInstrument(difc=6000.0, two_theta=tth)
        ys.append(calculate_pattern_tof(x, [PhaseContribution(st, scale=1.0)], inst).y_calc)
    assert ys[0].max() > 0 and np.allclose(ys[0], ys[1])
