"""ASCII 2〜3 列(2θ, 強度[, σ])のリーダー。

'#', '!', '/', ';' で始まる行とヘッダ文字列は読み飛ばす。区切りは空白・カンマ・タブ。
文字コードは UTF-8(BOM 付きも可)と UTF-16(BOM で判定。Excel の「Unicode テキスト」)。
cp932 などの日本語ヘッダは読めない文字として読み飛ばす(数値の行には影響しない)。

開始角・刻みをヘッダに書いて本文は強度だけ、という形式(Rigaku の .asc、Bruker の UXD の
``_COUNTS``)も `parse_header_counts` で読む。以前は本文の 1 行を (2θ, 強度, σ) の 3 つ組と読んで、
意味の無いデータを黙って受け付けていた(レビュー 2026-12-12 IO-4)。
"""

from __future__ import annotations

import codecs
import re
from pathlib import Path

import numpy as np

from kaisetsu.pattern.histogram import PowderData

_SPLIT = re.compile(r"[\s,;]+")
_SPLIT_NO_COMMA = re.compile(r"[\s;]+")
_DECIMAL_COMMA = re.compile(r"\d,\d")
_DECIMAL_POINT = re.compile(r"\d\.\d")
#: 千の位のカンマ(5,100、12,345,678)。小数点がピリオドのファイルでだけ千の位とみなす
_THOUSANDS = re.compile(r"^[-+]?\d{1,3}(,\d{3})+$")
#: IGOR テキスト(Z-Rietveld の .histogramIgor、RIETAN の IGOR 形式)の列名の行。"WAVES/O tof, …" など
_IGOR_WAVES = re.compile(r"^WAVES(/\w+)*[\s,]+(\w+)", re.IGNORECASE)
_ASC_KEY = re.compile(r"^\*(\w+)\s*=\s*(.*)$")
_UXD_KEY = re.compile(r"^_(\w+)\s*=\s*(.*)$")
_UTF16_BOMS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)
#: x がこれを超えたら 2θ [deg] ではない(TOF [μs] とみなす)
_MAX_TWO_THETA = 360.0


def decode_text(raw: bytes) -> str:
    """バイト列を文字列にする。UTF-16 は BOM で判定し、UTF-8 の BOM は取り除く。

    BOM 付き UTF-8 を utf-8 で読むと先頭行が "\\ufeff10.000 …" になって最初の 1 点が落ちる
    (レビュー 2026-10-17 GUI #17)。
    """
    if raw.startswith(_UTF16_BOMS):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8-sig", errors="replace")


def looks_binary(raw: bytes) -> bool:
    """テキストではなくバイナリらしいか(UTF-16 以外で NUL バイトを含む)。"""
    if raw.startswith(_UTF16_BOMS):
        return False
    return b"\x00" in raw


def binary_message(name: str) -> str:
    return (
        f"{name}: テキストではなくバイナリのファイルのようです(対応していない装置の形式か、"
        "Excel などのファイル)。装置のソフトでテキスト(2θ, 強度)に書き出してください"
    )


def _float_or_none(s: str) -> float | None:
    try:
        return float(s.strip().strip('"').strip("'").split()[0])
    except (ValueError, IndexError):
        return None


def parse_header_counts(text: str, name: str, path: str = "") -> PowderData | None:
    """ヘッダに開始角と刻み、本文は強度だけの形式を読む。該当しなければ None。

    - Rigaku の .asc(``*START``、``*STEP``、``*COUNT`` と、カンマ区切りの強度)。
      グループが複数あれば最初のグループだけ(metadata["n_groups"])
    - Bruker / Siemens の UXD(``_START=10.0``、``_STEPSIZE=0.02`` の後に ``_COUNTS`` か ``_CPS``
      の行、続いて強度)。2θ と強度の組(``_2THETACOUNTS``)は普通の 2 列として `parse_xy_text` が読む
    """
    asc: dict[str, str] = {}
    uxd: dict[str, str] = {}
    counts: list[float] = []
    in_body = False
    done = False  # 最初のグループ・レンジの本文を読み終えた
    is_uxd_counts = False
    n_groups = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _ASC_KEY.match(line)
        if m:
            key = m.group(1).upper()
            if key == "GROUP":
                n_groups += 1
            if in_body or done:
                in_body, done = False, True
                continue
            asc.setdefault(key, m.group(2).strip())
            continue
        if line.startswith("*"):  # *BEGIN、*END、*EOF
            if in_body:
                in_body, done = False, True
            continue
        m = _UXD_KEY.match(line)
        if m:
            if in_body or done:
                break  # 次のレンジ
            uxd.setdefault(m.group(1).upper(), m.group(2).strip())
            continue
        if line.startswith("_"):
            flag = line[1:].strip().upper()
            if flag in ("COUNTS", "CPS") and not done:
                is_uxd_counts = True
                in_body = True
                continue
            if in_body:
                break
            continue
        if line[0] in ";#!'" or done:
            continue
        toks = [t for t in _SPLIT.split(line) if t]
        vals = [_float_or_none(t) for t in toks]
        if not toks or any(v is None for v in vals):
            if in_body:
                in_body, done = False, True
            continue
        if not in_body and "START" in asc and "STEP" in asc:
            in_body = True
        if in_body:
            counts.extend(float(v) for v in vals if v is not None)
    meta: dict[str, object] = {"path": path}
    if "START" in asc and "STEP" in asc and not is_uxd_counts:
        start = _float_or_none(asc["START"])
        step = _float_or_none(asc["STEP"])
        expected = _float_or_none(asc.get("COUNT", ""))
        meta["format"] = "rigaku-asc"
        meta["n_groups"] = max(n_groups, 1)
        for key, mkey in (("WAVE_LENGTH1", "wavelength"), ("WAVE_LENGTH2", "wavelength2")):
            v = _float_or_none(asc.get(key, ""))
            if v is not None and v > 0:
                meta[mkey] = v
        if "K-ALPHA1" in asc.get("XRAY_CHAR", "").upper().replace(" ", ""):
            meta["monochromatic"] = True
            meta.pop("wavelength2", None)
    elif is_uxd_counts:
        start = _float_or_none(uxd.get("START", uxd.get("2THETA", "")))
        step = _float_or_none(uxd.get("STEPSIZE", ""))
        expected = _float_or_none(uxd.get("STEPCOUNT", ""))
        meta["format"] = "bruker-uxd"
        for key, mkey in (("WL1", "wavelength"), ("WL2", "wavelength2")):
            v = _float_or_none(uxd.get(key, ""))
            if v is not None and v > 0:
                meta[mkey] = v
        anode = uxd.get("ANODE", "").strip("'\" ")
        if anode:
            meta["target"] = anode
    else:
        return None
    if start is None or step is None or step <= 0:
        raise ValueError(f"{name}: ヘッダの開始角・刻み({meta['format']})が読めません")
    if expected is not None and expected >= 2 and len(counts) > expected:
        counts = counts[: int(expected)]
    if len(counts) < 2:
        raise ValueError(f"{name}: 強度が読めませんでした({meta['format']})")
    if "wavelength" in meta and "wavelength2" in meta:
        meta["ratio2"] = 0.5
    y = np.asarray(counts, dtype=np.float64)
    x = start + step * np.arange(len(y), dtype=np.float64)
    with np.errstate(divide="ignore"):
        w = np.where(y > 0, 1.0 / np.maximum(y, 1e-300), 0.0)
    return PowderData(x, y, w, name=name, metadata=meta)


def _tokens(line: str, thousands: bool) -> list[str]:
    if not thousands:
        return [t for t in _SPLIT.split(line) if t]
    out: list[str] = []
    for part in _SPLIT_NO_COMMA.split(line):
        if not part:
            continue
        if _THOUSANDS.match(part):
            out.append(part.replace(",", ""))
        else:
            out.extend(t for t in part.split(",") if t)
    return out


_SPLIT_FIELDS = re.compile(r"[\s;]+")
_DIGITS_COMMAS = re.compile(r"^[-+]?[\d,]+$")


def _parse_decimal_comma(text: str) -> tuple[list[float], list[float], list[float]] | None:
    """小数点がカンマで、列がタブ・セミコロン・空白で区切られたテキストを読む。

    欧州などの地域設定の PC で装置のソフトが書き出すと「10,05<TAB>183,167」になる(実データの
    確認 2026-12-12 で Zenodo 15730474 の書き出しが読めなかった)。1 つの数にカンマが 2 個以上
    ある(千の位か区切りか決まらない)、列の区切りがカンマしか無い、のどちらかなら None を返す。
    """
    xs: list[float] = []
    ys: list[float] = []
    es: list[float] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#!/;'":
            continue
        vals: list[float] = []
        for t in [t for t in _SPLIT_FIELDS.split(line) if t][:3]:
            if t.count(",") > 1 and _DIGITS_COMMAS.match(t):
                return None  # 数のほうで曖昧(ヘッダの「DivH,L,Slit」などは文字なので読み飛ばす)
            try:
                vals.append(float(t.replace(",", ".")))
            except ValueError:
                break
        if len(vals) < 2:
            continue
        xs.append(vals[0])
        ys.append(vals[1])
        es.append(vals[2] if len(vals) >= 3 else float("nan"))
    if len(xs) < 2 or len(set(xs)) < 0.5 * len(xs):
        return None
    return xs, ys, es


def parse_xy_text(text: str, name: str, path: str = "") -> PowderData:
    """文字列から 2〜3 列(2θ, 強度[, σ])を読む。"""
    xs: list[float] = []
    ys: list[float] = []
    es: list[float] = []
    meta: dict[str, object] = {"format": "xy", "path": path}
    has_point = bool(_DECIMAL_POINT.search(text))
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#!/;'":
            continue
        m = _IGOR_WAVES.match(line)
        if m:
            # Z-Rietveld の TOF の .histogramIgor は "WAVES tof, yint, yerr, nc"。x は μs
            # (以前は 2θ [deg] として読んでいた。レビュー 2026-12-12 IO-3)
            if m.group(2).lower().startswith("tof"):
                meta["xunit"] = "tof_us"
            continue
        # 先頭から数値の続く分(3 列まで)を使う。行末のコメント("10.0 100 # 注")や 4 列目以降の
        # 文字で行ごと捨てない(レビュー 2026-10-18 その他)。先頭が数値でなければヘッダ行
        vals: list[float] = []
        for t in _tokens(line, has_point):
            try:
                vals.append(float(t))
            except ValueError:
                break
            if len(vals) == 3:
                break
        if len(vals) < 2:
            continue
        xs.append(vals[0])
        ys.append(vals[1])
        es.append(vals[2] if len(vals) >= 3 else float("nan"))
    x = np.array(xs)
    n_unique = len(np.unique(x)) if x.size else 0
    if _DECIMAL_COMMA.search(text) and not has_point:
        # 「10,250 1234」や「10,250;1234,0」はカンマを区切りと解釈してしまい、x が整数だけ
        # (同じ値が何十回も)になる。小数点がピリオドの普通のデータなら \d\.\d がある
        if len(xs) < 2 or n_unique < 0.5 * len(xs):
            alt = _parse_decimal_comma(text)
            if alt is None:
                raise ValueError(
                    f"{name}: 小数点がカンマ(10,250 のような書き方)になっているようです。"
                    "小数点をピリオド(10.250)にして保存し直してください"
                )
            xs, ys, es = alt
            x = np.array(xs)
            n_unique = len(np.unique(x))
            meta["decimal_comma"] = True
    if len(xs) < 2:
        raise ValueError(f"{name}: 数値データが読めませんでした")
    if n_unique < 0.2 * len(xs):
        # 走査を 2〜3 回継いだファイルは平均するが、同じ 2θ が平均 5 回以上なら列の読み違い
        raise ValueError(
            f"{name}: 同じ 2θ の点が多すぎます({len(xs)} 点中 {n_unique} 種類)。"
            "列の区切りや小数点の書き方が想定と違うかもしれません"
            "(2θ, 強度[, σ] を空白かカンマで区切ったテキストにしてください)"
        )
    steps = np.diff(x)
    steps = steps[steps != 0.0]  # 同じ 2θ の繰り返し(複数回の測定)は数えない
    up = float(np.mean(steps > 0)) if len(steps) else 1.0
    if len(steps) >= 10 and 0.1 < up < 0.9:
        # ファイルの順で 1 列目が増えも減りもしていない: 1 列目は角度ではない(強度だけの形式を
        # 3 つ組として読んだ、など。レビュー 2026-12-12 IO-4)
        raise ValueError(
            f"{name}: 1 列目(2θ)が順に増えていません(増えるのは {100 * up:.0f}% の行だけ)。"
            "強度だけが並んだ形式かもしれません。2θ と強度の 2 列のテキストにしてください"
        )
    if "xunit" not in meta and float(np.nanmax(x)) > _MAX_TWO_THETA:
        # 2θ [deg] は 180° を超えない。μs の TOF を 2θ として読むと計算が全部 0 になる
        meta["xunit"] = "tof_us"
    y = np.array(ys)
    e = np.array(es)
    good_e = np.isfinite(e) & (e > 0)
    has_sigma = bool(np.any(good_e))
    with np.errstate(divide="ignore"):
        poisson = np.where(y > 0, 1.0 / np.maximum(y, 1e-300), 0.0)
    if np.any(good_e):
        # σ が読めない点(nan、空欄)だけ計数統計にする。以前は 1 点でも nan があると σ 列ごと
        # 捨てていた(レビュー 2026-12-12 IO-7)。σ ≤ 0 は今までどおり重み 0(除外した点の印)
        w = np.where(
            np.isfinite(e), np.where(good_e, 1.0 / np.where(good_e, e, 1.0) ** 2, 0.0), poisson
        )
    else:
        w = poisson
    order = np.argsort(x, kind="stable")
    x, y, w = x[order], y[order], w[order]
    if np.any(np.diff(x) == 0.0):
        # 同じ 2θ が重複している(複数の走査を継いだファイルなど)→ 1 点にまとめ、分散は 1/Σw。
        # ファイルに σ があれば y は重み付き平均(以前は単純平均で、σ の大きい点・重み 0 の点も
        # 同じだけ効いた。レビュー 2026-12-12 C-17)。σ が無い(計数統計の重み 1/y)ときは単純平均
        # (1/y で重み付けすると平均が低い方に偏る)。重みが全部 0 の組も単純平均・重み 0
        ux, inv = np.unique(x, return_inverse=True)
        sw = np.bincount(inv, weights=w)
        cnt = np.bincount(inv).astype(float)
        mean = np.bincount(inv, weights=y) / cnt
        if has_sigma:
            swy = np.bincount(inv, weights=w * y)
            y = np.where(sw > 0, swy / np.where(sw > 0, sw, 1.0), mean)
        else:
            y = mean
        w = sw
        x = ux
    return PowderData(x, y, w, name=name, metadata=meta)


def read_xy(path: str | Path) -> PowderData:
    p = Path(path)
    raw = p.read_bytes()
    if looks_binary(raw[:4000]):
        raise ValueError(binary_message(p.name))
    text = decode_text(raw)
    counted = parse_header_counts(text, p.stem, str(p))
    if counted is not None:
        return counted
    return parse_xy_text(text, p.stem, str(p))
