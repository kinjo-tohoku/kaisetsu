"""FullProf の例題に多い強度データ形式。

FullProf は PCR の INSTRM で形式を指定するが、ここでは中身の構造で判定する:

1. 自由形式(INSTRM = 0 など): 先頭に「開始角 刻み 終了角 [題名]」の行(その前にコメント行や
   空行、題名行があってもよい)、以降は強度を 1 行に何個でも。2θ は 開始角 + 刻み × i。
   PSI HRPT や D1A の出力にも同じ構造のものがある(題名 2 行の後に「開始角 刻み 終了角 モニタ」)。
2. 検出器数と強度の組(ILL D1A/D2B 流): 同じ「開始角 刻み 終了角」の行の後に、Fortran の
   (10(I2, I6)) で "n I n I …"(n = その点に寄与した検出器の数、I = 計数の和)。固定桁なので
   n が 2 桁になると空白で区切れない。強度は I のまま、分散は I/n(GSAS の STD と同じ)。
   負の値は終端記号。
   古い ILL 形式では題名、「… 刻み …」の行、開始角の行、モニタの行の後に同じ組が続く。

RIETAN-FP の「点数 開始角 刻み」形式は `rietan` モジュール、X Y [σ] の列は `xy` モジュール。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from kaisetsu.i18n import tr
from kaisetsu.io.readers.xy import decode_text
from kaisetsu.pattern.histogram import PowderData, poisson_weights

_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eEdD][-+]?\d+)?$")
_DECIMAL_COMMA_ONLY = re.compile(r"\d,\d")


def _is_num(tok: str) -> bool:
    return bool(_NUM.match(tok))


def _tokens(line: str) -> list[str]:
    return line.replace(",", " ").split()


def _leading_numbers(line: str) -> list[float]:
    """行頭から連続する数値トークンを返す(題名などの文字列が続いてもよい)。"""
    out: list[float] = []
    for tok in _tokens(line):
        if not _is_num(tok):
            break
        out.append(float(tok.replace("D", "E").replace("d", "e")))
    return out


def _is_comment(line: str) -> bool:
    s = line.strip()
    return not s or s[0] in "#!/;'*"


def _is_decimal_comma_line(line: str) -> bool:
    """小数点がカンマに見える数の行か(行末のコメントは除いて、ピリオドが無く「数,数」がある)。"""
    body = re.split(r"[#!]", line, maxsplit=1)[0]
    return bool(_DECIMAL_COMMA_ONLY.search(body)) and "." not in body


def _find_header(lines: list[str]) -> int | None:
    """「開始角 刻み 終了角」で始まる行の添字(コメント・空行を除き先頭 6 行以内)。無ければ None。"""
    seen = 0
    for i, line in enumerate(lines[:40]):
        if _is_comment(line):
            continue
        seen += 1
        if seen > 6:
            break
        if _is_decimal_comma_line(line):
            # 小数点がカンマの 2〜3 列のデータ(「10,02(タブ)101,234」)。カンマも区切りとして
            # 読むと「開始角 10 刻み 2 終了角 101」に見えて自由形式と誤認していた(実データでの確認
            # 2026-12-13)。FullProf の見出しは Fortran の自由形式なので小数点はピリオド
            continue
        nums = _leading_numbers(line)
        if len(nums) >= 3 and nums[1] > 0 and nums[2] > nums[0]:
            n = (nums[2] - nums[0]) / nums[1]
            if 5 <= n <= 1_000_000:
                return i
    return None


def _all_numeric_line(line: str) -> bool:
    toks = _tokens(line)
    return bool(toks) and all(_is_num(t) for t in toks)


def _pairs_in_line(line: str) -> list[tuple[int, int]] | None:
    """(I2, I6) の固定桁で "n I" の組を読む。形が合わなければ None。"""
    s = line.rstrip("\r\n")
    if not s.strip() or len(s) % 8 or len(s) > 80:
        return None
    out: list[tuple[int, int]] = []
    for i in range(0, len(s), 8):
        a, b = s[i : i + 2].strip(), s[i + 2 : i + 8].strip()
        if not a and not b:
            break
        try:
            out.append((int(a or 0), int(b or 0)))
        except ValueError:
            return None
    return out or None


def _looks_like_pairs(line: str) -> bool:
    """ "n I n I …" の組か(固定桁で読めて、n が全部同じ 1〜99 の整数)。

    n の欄(各 8 桁の先頭 2 桁)が空白なら組ではない。自由形式の強度を 8 桁幅の整数(10I8)で
    書いたファイルは、2 桁 + 6 桁に切ると n = 空白(0)、I = 強度になって組に見え、強度も重みも
    全部 0 で読み込まれていた(FullProf の例題 pbsox.dat、ceo2.dat。レビュー 2026-12-12 IO-1)。
    """
    s = line.rstrip("\r\n")
    pairs = _pairs_in_line(s)
    if not pairs or len(pairs) < 2:
        return False
    if any(not s[i : i + 2].strip() for i in range(0, 8 * len(pairs), 8)):
        return False
    ns = {n for n, _ in pairs}
    return len(ns) == 1 and 1 <= next(iter(ns)) <= 99


def _looks_like_columns(header: str, body: list[str]) -> bool:
    """「開始角 刻み 終了角」に見えた行が、実は 2〜4 列(2θ, 強度[, σ])のデータの 1 行目か。

    3 列の XYE は 1 行目が「5.00 0.1 20.0」(2θ, 強度, σ)だと見出しの形に合ってしまい、2 行目以降の
    2θ・強度・σ を強度の羅列として読んで 1001 点が 76 点になっていた。続く行も同じ列数で、1 列目が
    見出しの値から同じ刻みで増えていれば列のデータとみなす(レビュー 2026-12-12 C-16)。
    """
    head = _leading_numbers(header)
    rows = [_leading_numbers(ln) for ln in body]
    n = len(head)
    if n not in (2, 3, 4) or len(rows) < 2 or any(len(r) != n for r in rows):
        return False
    d = np.diff([head[0]] + [r[0] for r in rows])
    return bool(np.all(d > 0) and np.ptp(d) <= 0.05 * float(np.mean(d)) + 1e-9)


def detect_fullprof(head: str) -> str | None:
    """先頭部分から形式を判定する: 'free'、'pairs'、'ill_d1a'、または None。"""
    lines = head.splitlines()
    k = _find_header(lines)
    if k is not None:
        body = [ln for ln in lines[k + 1 : k + 6] if ln.strip()]
        if not body or not all(_all_numeric_line(ln) for ln in body):
            return None
        if any(_is_decimal_comma_line(ln) for ln in body):
            # 1 行目が整数の 3 つ(「5 1 10」)で、続く行が小数点カンマの 2〜3 列のデータ
            # (Gemini のレビュー 2026-12-13)
            return None
        if _looks_like_columns(lines[k], body):
            return None
        if _looks_like_pairs(body[0]):
            return "pairs"
        toks = _tokens(body[0])
        # 2 列(2θ 強度)の X-Y データは対象外(xy モジュールが読む)
        if len(toks) == 2 and abs(float(toks[0]) - _leading_numbers(lines[k])[0]) < 1e-9:
            return None
        return "free"
    # 古い ILL D1A/D2B 形式: 題名、7 個の数(3 番目が刻み)、開始角、モニタ、組
    if len(lines) >= 5:
        nums = _leading_numbers(lines[1])
        if len(nums) >= 6 and 0 < nums[2] < 5 and len(_leading_numbers(lines[2])) == 1:
            if _looks_like_pairs(lines[4]):
                return "ill_d1a"
    return None


def _collect_free(lines: list[str]) -> list[float]:
    """数値だけの行から強度を集める(数値でない行が来たら終わり)。"""
    vals: list[float] = []
    for ln in lines:
        if not ln.strip():
            continue
        if not _all_numeric_line(ln):
            break
        vals.extend(float(t.replace("D", "E").replace("d", "e")) for t in _tokens(ln))
    return vals


def _collect_pairs(lines: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(I2, I6) の組を集める。負の値(終端記号)か形の合わない行で終わり。"""
    n_det: list[int] = []
    counts: list[int] = []
    for ln in lines:
        if not ln.strip():
            continue
        pairs = _pairs_in_line(ln)
        if pairs is None:
            break
        stop = False
        for n, c in pairs:
            if n < 0 or c < 0:
                stop = True
                break
            n_det.append(n)
            counts.append(c)
        if stop:
            break
    return np.array(n_det, dtype=float), np.array(counts, dtype=float)


def read_fullprof(path: str | Path) -> PowderData:
    """FullProf の自由形式 / 組形式 / 古い ILL D1A 形式を読む。"""
    p = Path(path)
    # 判定(read_powder_data)と同じ復号にする。utf-8 で読み直すと BOM が残って 1 行目が数値に見えず、
    # 2 行目を見出しと取り違えていた(レビュー 2026-12-12 IO-8 / C-16)。UTF-16 も読める
    text = decode_text(p.read_bytes())
    lines = text.splitlines()
    kind = detect_fullprof(text[:6000])
    if kind is None:
        raise ValueError(
            tr("{name}: FullProf の強度データ形式として認識できませんでした", name=p.name)
        )
    meta: dict[str, object] = {"format": f"fullprof-{kind}"}
    n_expected: int | None = None
    if kind == "ill_d1a":
        meta["comment"] = lines[0].strip()
        step = _leading_numbers(lines[1])[2]
        start = _leading_numbers(lines[2])[0]
        body_lines = lines[4:]
    else:
        k = _find_header(lines)
        assert k is not None
        hdr = _leading_numbers(lines[k])
        start, step, end = hdr[0], hdr[1], hdr[2]
        rest = lines[k].split(None, 3)
        tail = rest[3].strip() if len(rest) > 3 else ""
        if tail and not _is_num(tail.split()[0]):
            meta["comment"] = tail
        elif k > 0:
            meta["comment"] = " ".join(ln.strip() for ln in lines[:k] if not _is_comment(ln))
        n_expected = round((end - start) / step) + 1
        meta["n_expected"] = n_expected
        body_lines = lines[k + 1 :]
    if kind in ("pairs", "ill_d1a"):
        n_det, counts = _collect_pairs(body_lines)
        # 強度 I はそのまま(GSAS の STD 形式と同じ: 同じ測定の PBSO4.CWN と一致する)。
        # n は分散の重み付けにだけ使う(分散 = I / n)。I/n に直すと Rwp が 4% → 14% に悪化した
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.where(n_det > 0, counts, 0.0)
            w = np.where((n_det > 0) & (counts > 0), n_det / np.maximum(counts, 1e-300), 0.0)
        if np.all(n_det == 1):
            # 検出器の数がどの点も 1 なら、数えたままのカウント。0 カウントの点の扱いを、σ の無い
            # ほかの形式とそろえる(`poisson_weights`)
            w = poisson_weights(y)
    else:
        y = np.array(_collect_free(body_lines), dtype=float)
        w = poisson_weights(y)
    if n_expected is not None and len(y) > n_expected:
        y, w = y[:n_expected], w[:n_expected]
    if len(y) < 2:
        raise ValueError(tr("{name}: 強度が読めませんでした", name=p.name))
    x = start + step * np.arange(len(y), dtype=float)
    return PowderData(
        x, np.asarray(y, dtype=float), np.asarray(w, dtype=float), name=p.stem, metadata=meta
    )
