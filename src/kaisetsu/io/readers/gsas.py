"""GSAS 標準粉末データ形式(BANK 行で始まるブロック)のリーダー。

対応:
    - BANK n NCHAN NREC CONST START STEP 0 0 [STD|ESD|FXYE|FXY]
      START, STEP は centidegree。
    - TOF: BANK n NCHAN NREC SLOG|RALF|... START END STEP 0 FXYE|FXY(x は μs、そのまま使う)。
    - ALT(ISIS の古い形式): 1 行 4 組の (TOF [1/32 μs] F8.0, 強度 F7.4, σ F5.4)。
      RALF でも CONST でも可。
    - CONST ビニングでも範囲が 180° を超えるなら TOF(μs)と見なす。
      metadata["xunit"] = "tof_us"。タイトル行や BANK 行が無くても 2θ か TOF かは
      ビニングの種類(CONST 以外は TOF)で判定する。
    - STD: 8 文字固定幅 (I2, F6.0) × 10 / 行。I2 は計数回数 n、強度 y、分散 y / n。
    - ESD: 16 文字 (F8.0 強度, F8.0 σ) × 5 / 行。
    - FXYE: 自由形式 (2θ(centideg), 強度, σ)。FXY: (2θ(centideg), 強度)。

GSAS-II の G2pwd_fxye.py と同じ解釈(強度 0 の点は重み 0)。

出典: GSAS Technical Manual (Larson & Von Dreele, 2004) Section "Powder data file formats"
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from kaisetsu.i18n import tr
from kaisetsu.pattern.histogram import PowderData, poisson_weights


def is_gsas_file(path: Path) -> bool:
    try:
        with path.open(encoding="latin-1") as f:
            for _ in range(200):
                line = f.readline()
                if not line:
                    break
                if line.startswith("BANK"):
                    return True
    except OSError:
        return False
    return False


def _sfloat(s: str) -> float:
    s = s.strip()
    return float(s) if s else 0.0


def _fortran_f(s: str, decimals: int) -> float:
    """Fortran の Fw.d 入力: 小数点が無ければ 10^d で割る。空なら 0。"""
    t = s.strip()
    if not t:
        return 0.0
    try:
        v = float(t)
    except ValueError:
        return 0.0
    return v if "." in t or decimals == 0 else v / 10**decimals


def _sint(s: str) -> int:
    s = s.strip()
    return int(s) if s else 0


def _bank_number(header: list[str], position: int) -> int:
    """BANK 行(空白で区切ったもの)に書いてある番号。数でなければ、上から何番目か(position)。"""
    try:
        return int(header[1])
    except (IndexError, ValueError):
        return position


def _bank_labels(lines: list[str]) -> list[int]:
    """BANK 行の番号(並んでいる順)。同じ番号が 2 つ以上あれば区別できないので、上から何番目か。"""
    headers = [line.split() for line in lines if line.startswith("BANK")]
    numbers = [_bank_number(header, k) for k, header in enumerate(headers, start=1)]
    return numbers if len(set(numbers)) == len(numbers) else list(range(1, len(numbers) + 1))


def _text_lines(path: Path) -> list[str]:
    """ファイルの行。DOS の EOF(Ctrl-Z、0x1A)で終わる古いファイルは、そこまで。"""
    # そこから先は読まない(そのまま数値にしようとして ValueError になっていた。GSAS-II も 0x1A で
    # 読み終える。レビュー 2026-12-12 IO-6)
    return path.read_text(encoding="latin-1").split(chr(26), 1)[0].splitlines()


def gsas_bank_numbers(path: str | Path) -> list[int]:
    """GSAS 形式ファイルのバンクの番号(並んでいる順。GSAS 形式でなければ空)。

    BANK 行に書いてある番号。同じ番号が 2 つ以上あるファイルでは、上から何番目か(1 始まり)。
    """
    try:
        return _bank_labels(_text_lines(Path(path)))
    except OSError:
        return []


def gsas_bank_of(metadata: Mapping[str, object]) -> int | None:
    """読み込んだデータのバンクの番号(`gsas_bank_numbers` の番号)。GSAS 形式でなければ None。

    番号を残していなかった版(0.1.28 まで)で保存したプロジェクトのデータには、上から何番目かしか
    無い。元のファイルがあれば番号を引き、無ければ分からないので None。
    """
    number, position = metadata.get("bank_number"), metadata.get("bank")
    if isinstance(number, int) and not isinstance(number, bool):
        return number
    if not isinstance(position, int) or isinstance(position, bool):
        return None
    path = metadata.get("path")
    numbers = gsas_bank_numbers(str(path)) if path else []
    return numbers[position - 1] if 1 <= position <= len(numbers) else None


def read_gsas(path: str | Path, bank: int = 1) -> PowderData:
    """GSAS 形式を読む。複数 BANK があれば、上から bank 番目(1 始まり)を読む。

    metadata の "bank" は上から何番目か(同じ所を読み直すため)、"bank_number" はバンクの番号
    (`gsas_bank_numbers`。装置ファイルのバンクと照らすため)。
    """
    p = Path(path)
    lines = _text_lines(p)
    title = lines[0].strip() if lines else ""
    bank_lines = [i for i, line in enumerate(lines) if line.startswith("BANK")]
    if not bank_lines:
        raise ValueError(tr("{name}: BANK 行がありません(GSAS 形式ではありません)", name=p.name))
    if not 1 <= bank <= len(bank_lines):
        raise ValueError(
            tr(
                "{name}: BANK {bank} はありません(BANK 数 {n})",
                name=p.name,
                bank=bank,
                n=len(bank_lines),
            )
        )
    start_idx = bank_lines[bank - 1]
    end_idx = bank_lines[bank] if bank < len(bank_lines) else len(lines)
    header = lines[start_idx].split()
    body = [line for line in lines[start_idx + 1 : end_idx] if line and not line.startswith("#")]

    nchan = int(header[2])
    binning = header[4].upper() if len(header) > 4 else "CONST"
    is_tof = not binning.startswith("CONS")  # GSAS は "CONS" と略すこともある
    fmt = header[9].upper() if len(header) > 9 else "STD"
    if fmt == "ALT":
        is_tof = True  # ALT 形式は ISIS の TOF でしか使われない
    if not is_tof and len(header) > 6:
        # CONST ビニングでも TOF(μs)のことがある(ISIS の古いファイル)。
        # centidegree と見なして最後の点が 180° を超えるなら TOF。
        # 「開始 + 点数 × 刻み」で見ると 180° ちょうどで終わる走査が 1 刻み分だけ超えて
        # TOF と誤判定され、x が 100 倍になっていた(レビュー 2026-10-18 H1)
        last = (float(header[5]) + (nchan - 1) * float(header[6])) / 100.0
        if last > 180.0 + 1e-6:
            is_tof = True
    if is_tof and fmt not in ("FXYE", "FXY", "ALT", "STD", "ESD"):
        raise ValueError(
            tr(
                "{name}: TOF の {binning} ビニングで {fmt} 形式は読めません",
                name=p.name,
                binning=binning,
                fmt=fmt,
            )
        )
    if is_tof and fmt in ("STD", "ESD") and not binning.startswith("CONS"):
        raise ValueError(
            tr(
                "{name}: ビニング {binning} は FXYE/FXY/ALT 形式(x の値を含む)のときだけ読めます",
                name=p.name,
                binning=binning,
            )
        )
    if is_tof:
        # CONST の TOF は μs のまま(ALT / FXYE では各点の x を使う)
        start = float(header[5]) if len(header) > 5 else 0.0
        step = float(header[6]) if len(header) > 6 else 0.0
        xscale = 1.0
    else:
        start = float(header[5]) / 100.0
        step = float(header[6]) / 100.0
        xscale = 0.01  # 2θ は centidegree

    x: list[float] = []
    y: list[float] = []
    w: list[float] = []
    #: STD 形式で、検出器の数がどの点も 1(数えたままのカウント)
    single_detector = fmt == "STD"
    if fmt == "STD":
        j = 0
        for line in body:
            line = line.rstrip("\n")
            for i in range(0, 80, 8):
                field = line[i : i + 8]
                if len(field.strip()) == 0:
                    break
                n = max(_sint(field[:2]), 1)
                single_detector = single_detector and n == 1
                yi = max(_sfloat(field[2:8]), 0.0)
                x.append(start + step * j)
                y.append(yi)
                w.append(n / yi if yi > 0 else 0.0)
                j += 1
    elif fmt == "ESD":
        j = 0
        for line in body:
            for i in range(0, 80, 16):
                field = line[i : i + 16]
                if len(field.strip()) == 0:
                    break
                yi = _sfloat(field[:8])
                ei = _sfloat(field[8:16])
                x.append(start + step * j)
                if yi > 0 and ei > 0:
                    y.append(yi)
                    w.append(1.0 / ei**2)
                else:
                    y.append(0.0)
                    w.append(0.0)
                j += 1
    elif fmt in ("FXYE", "FXY"):
        for line in body:
            parts = line.split()
            if len(parts) < 2:
                continue
            x.append(float(parts[0]) * xscale)
            yi = float(parts[1])
            y.append(yi)
            if fmt == "FXYE" and len(parts) >= 3:
                ei = float(parts[2])
                w.append(1.0 / ei**2 if ei > 0 else 0.0)
            else:
                w.append(1.0 / yi if yi > 0 else 0.0)
    elif fmt == "ALT":
        # ISIS の古い形式: 1 行に 4 組の (TOF [1/32 μs] F8.0, 強度 F7.4, σ F5.4)。
        # Fortran の F 書式なので小数点が無ければ暗黙の小数桁で割る
        for line in body:
            for i in range(0, 80, 20):
                fx = line[i : i + 8]
                if len(fx.strip()) == 0:
                    break
                xi = _fortran_f(fx, 0) / 32.0
                yi = _fortran_f(line[i + 8 : i + 15], 4)
                ei = _fortran_f(line[i + 15 : i + 20], 4)
                x.append(xi)
                y.append(yi)
                w.append(1.0 / ei**2 if ei > 0 else 0.0)
    else:
        raise ValueError(tr("{name}: データ形式 {fmt} は未対応です", name=p.name, fmt=fmt))

    if len(x) > nchan:
        x, y, w = x[:nchan], y[:nchan], w[:nchan]
    xa, ya, wa = np.array(x), np.array(y), np.array(w)
    if (fmt == "FXY" or single_detector) and not is_tof:
        # σ の無い定波長のデータ(STD 形式は、検出器の数がどの点も 1 のとき)。0 カウントの点の
        # 扱いをほかの形式とそろえる。STD 形式だけ 0 の点を全部外していたので、同じカウントを
        # 2 列のテキストで読んだときと背景が違った(平均 0.4 カウントの背景が 1.16 と出た)
        wa = poisson_weights(ya)
    if is_tof and len(xa) > 1:
        # GSAS 形式の TOF データは x がビンの左端で、強度はビンあたりの計数。
        # ビン幅が変わる(SLOG 等)とプロファイル(μs あたりで規格化)と合わないので、
        # GSAS-II と同じくビン中心に移し、強度と esd をビン幅で割って counts/μs にする
        cw = np.diff(xa)
        xa = xa[:-1] + 0.5 * cw
        ya = ya[:-1] / cw
        wa = wa[:-1] * cw * cw
    meta: dict[str, object] = {
        "format": "GSAS",
        "subformat": fmt,
        "title": title,
        "bank": bank,
        "bank_number": _bank_labels(lines)[bank - 1],
        "path": str(p),
        "binning": binning,
        "xunit": "tof_us" if is_tof else "two_theta_deg",
    }
    if is_tof:
        meta["yunit"] = "counts/us"
        # Mantid の出力はコメントに DIFC や 2θ を書く(装置設定の目安)
        for line in lines[:start_idx]:
            if "DIFC" in line and "tth" in line:
                meta["comment"] = line.strip("# ").strip()
    return PowderData(xa, ya, wa, name=p.stem, metadata=meta)
