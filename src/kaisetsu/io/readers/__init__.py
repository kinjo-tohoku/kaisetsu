"""回折データのリーダー。拡張子と中身から形式を判定する。"""

from __future__ import annotations

import zipfile
from pathlib import Path

from kaisetsu.i18n import tr
from kaisetsu.io.readers.bruker import is_bruker_raw, read_bruker_raw
from kaisetsu.io.readers.fullprof import detect_fullprof, read_fullprof
from kaisetsu.io.readers.gsas import gsas_bank_numbers, is_gsas_file, read_gsas
from kaisetsu.io.readers.opxrd import is_opxrd, read_opxrd
from kaisetsu.io.readers.pdcif import read_pdcif
from kaisetsu.io.readers.rietan import is_rietan_block, read_rietan_block
from kaisetsu.io.readers.vendors import is_ras_text, read_ras, read_rasx, read_xrdml
from kaisetsu.io.readers.xy import binary_message, decode_text, looks_binary, read_xy
from kaisetsu.pattern.histogram import PowderData

SUPPORTED_EXTENSIONS = (
    ".xy", ".xye", ".chi", ".dat", ".txt", ".csv", ".asc",
    ".gsa", ".gsas", ".fxye", ".raw", ".xra", ".cwn",
    ".ras", ".rasx", ".xrdml", ".int", ".histogramigor",
)  # fmt: skip

#: これより点数が少ないデータは、形式を読み違えている可能性が高い(GUI は読み込みを拒む)
MIN_POINTS = 50
#: 点数の少なさを疑う形式。ヘッダで点数が決まる形式(GSAS の BANK 行、Bruker、Rigaku、
#: PANalytical、pdCIF)は読み違えようがないので対象にしない
_AMBIGUOUS_FORMATS = ("xy", "rietan", "fullprof")


def bank_numbers(path: str | Path) -> list[int]:
    """読み込めるバンク(複数レンジの Bruker .raw ではレンジ)の、人に見せる番号。並んでいる順。

    GSAS 形式なら BANK 行に書いてある番号(同じ番号が 2 つ以上あれば区別できないので、上から
    何番目か)、Bruker のレンジは上から何番目か、ほかの形式は [1]。k 番目は
    `read_powder_data(path, bank=k)` で読む(番号ではなく順番。1 始まり)。

    Bruker の複数レンジは、以前は GUI から 1 つ目しか読めなかった(レビュー 2026-12-12 IO-13)。
    """
    p = Path(path)
    if not p.is_file():
        return [1]
    try:
        if is_gsas_file(p):
            numbers = gsas_bank_numbers(p)
            if not numbers or len(set(numbers)) < len(numbers):
                return list(range(1, max(len(numbers), 1) + 1))
            return numbers
        with p.open("rb") as f:
            head = f.read(4000)
    except OSError:
        # 読めないファイル(権限など)はここで止めず、読み込みの側でわかる言葉で断る
        # (Gemini のレビュー 2026-12-13)
        return [1]
    if is_bruker_raw(head):
        try:
            n = read_bruker_raw(p).metadata.get("n_scans", 1)
        except (OSError, ValueError):
            return [1]
        return list(range(1, max(int(n) if isinstance(n, int) else 1, 1) + 1))
    return [1]


def bank_count(path: str | Path) -> int:
    """読み込めるバンク(Bruker ではレンジ)の数。`bank_numbers` の長さ。"""
    return len(bank_numbers(path))


def too_few_points_message(data: PowderData, name: str) -> str | None:
    """点数が極端に少ない(MIN_POINTS 未満)ときの説明(表示の言語)。問題なければ None。

    テキスト形式(xy / RIETAN / FullProf)だけを疑う。GSAS や装置メーカーの形式は
    ヘッダで点数が決まるので、小さなファイルでもそのまま通す。
    """
    fmt = str(data.metadata.get("format", "xy") or "xy").lower()
    if not fmt.startswith(_AMBIGUOUS_FORMATS):
        return None
    if len(data) >= MIN_POINTS:
        return None
    return tr(
        "{name}: 読み込めた点数が {n} 点しかありません。ファイルの形式を正しく読めて"
        "いない可能性があります(ヘッダの書き方、小数点のカンマ、対応していない形式など)。"
        "2θ と強度を空白かカンマで区切ったテキストで保存し直してください",
        name=name,
        n=len(data),
    )


def read_powder_data(path: str | Path, **kwargs: object) -> PowderData:
    """粉末回折データを読む。

    対応形式:
        - ASCII 2〜3 列(.xy/.xye/.dat/.txt/.csv: 2θ, 強度[, σ])。先頭のヘッダ行は読み飛ばす。
          Fit2D / Dioptas / pyFAI が 2 次元画像を積分して書く .chi / .xy(ヘッダ付き)も同じ。
          文字コードは UTF-8(BOM 付き可)と UTF-16(BOM 付き)
        - GSAS 標準形式(.gsa/.gsas/.fxye/.raw/.xra/.cwn 等、BANK 行を持つもの)
        - Bruker / Siemens DIFFRAC .raw(バイナリ。RAW1.01 は実ファイルで確認済み)
        - Rigaku .ras(テキスト)、.rasx(zip)
        - PANalytical / Malvern Panalytical .xrdml
        - RIETAN-FP の .int(GENERAL / IGOR / GSAS 形式と「点数 開始角 刻み」形式)
        - FullProf の自由形式(開始角 刻み 終了角 + 強度)、D1A/D2B の検出器数と強度の組
        - Z-Rietveld の .histogramIgor(IGOR テキスト。TOF は 4 列目の計数を無視)
        - pdCIF(COD や Acta Cryst. E に付く、測定した粉末データ入りの .cif)
        - opXRD の JSON(1 ファイル 1 パターン)

    対応していないバイナリ(古い装置の .raw、Excel の .xlsx など)は 2 点のゴミとして読まずに
    エラーにする。kwargs は形式ごとの選択肢(GSAS: bank=、Bruker: scan=)に渡す。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(tr("データファイルが見つかりません: {path}", path=p))
    suffix = p.suffix.lower()
    if suffix == ".xrdml":
        return read_xrdml(p)
    if suffix == ".rasx" or (suffix == ".ras" and zipfile.is_zipfile(p)):
        return read_rasx(p)
    raw = p.read_bytes()
    raw_head = raw[:4000]
    if is_bruker_raw(raw_head):
        kw = dict(kwargs)
        if "bank" in kw:
            kw["scan"] = kw.pop("bank")  # Bruker のレンジは GSAS の BANK と同じ選び方(IO-13)
        return read_bruker_raw(p, **kw)  # type: ignore[arg-type]
    if zipfile.is_zipfile(p) and suffix == ".brml":
        raise ValueError(
            tr(
                "{name}: Bruker DIFFRAC の .brml にはまだ対応していません。DIFFRAC.EVA などで"
                " .raw か、2θ と強度のテキスト(.xy)に書き出してください",
                name=p.name,
            )
        )
    if zipfile.is_zipfile(p):
        raise ValueError(
            tr(
                "{name}: zip 形式のファイルです(Excel の .xlsx をそのまま選んでいませんか?)。"
                "テキスト(CSV)で保存し直してください",
                name=p.name,
            )
        )
    head = decode_text(raw_head)
    if suffix == ".ras" or is_ras_text(head):
        return read_ras(p)
    if head.lstrip().startswith("<?xml") and "xrdMeasurement" in head:
        return read_xrdml(p)
    if suffix == ".cif":
        return read_pdcif(p)  # pdCIF(COD や Acta E に付く GSAS2CIF 出力の粉末データ)
    if is_gsas_file(p):
        return read_gsas(p, **kwargs)  # type: ignore[arg-type]
    if looks_binary(raw_head):
        raise ValueError(binary_message(p.name))
    if is_rietan_block(decode_text(raw), complete=True):
        return read_rietan_block(p)
    if is_opxrd(head):
        return read_opxrd(p).data
    if detect_fullprof(head) is not None:
        return read_fullprof(p)
    return read_xy(p)
