"""ASCII 2〜3 列(2θ, 強度[, σ])のリーダー。

'#', '!', '/', ';' で始まる行とヘッダ文字列は読み飛ばす。区切りは空白・カンマ・タブ
(CSV の引用符 "10.00","1,234" も可)。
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

from kaisetsu.i18n import tr
from kaisetsu.pattern.histogram import PowderData, poisson_weights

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
    return tr(
        "{name}: テキストではなくバイナリのファイルのようです(対応していない装置の形式か、"
        "Excel などのファイル)。装置のソフトでテキスト(2θ, 強度)に書き出してください",
        name=name,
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
        raise ValueError(
            tr("{name}: ヘッダの開始角・刻み({fmt})が読めません", name=name, fmt=meta["format"])
        )
    if expected is not None and expected >= 2 and len(counts) > expected:
        counts = counts[: int(expected)]
    if len(counts) < 2:
        raise ValueError(tr("{name}: 強度が読めませんでした({fmt})", name=name, fmt=meta["format"]))
    if "wavelength" in meta and "wavelength2" in meta:
        meta["ratio2"] = 0.5
    y = np.asarray(counts, dtype=np.float64)
    x = start + step * np.arange(len(y), dtype=np.float64)
    return PowderData(x, y, poisson_weights(y), name=name, metadata=meta)


def _leading_numbers(tokens: list[str]) -> int:
    """先頭から続く、数として読める欄の数。"""
    n = 0
    for t in tokens:
        try:
            float(t)
        except ValueError:
            break
        n += 1
    return n


def _tokens(line: str, thousands: bool) -> list[str]:
    plain = [t for t in _SPLIT.split(line) if t]
    if not thousands:
        return plain
    out: list[str] = []
    for part in _SPLIT_NO_COMMA.split(line):
        if not part:
            continue
        if _THOUSANDS.match(part):
            out.append(part.replace(",", ""))
        else:
            out.extend(t for t in part.split(",") if t)
    # 千の位と読むと数が 1 つしか残らない行は、カンマが列の区切り(CSV の「10,128」は 2θ = 10、
    # 強度 128。10128 の 1 列と読むと、角度が整数の行だけが黙って抜けた)
    if _leading_numbers(out) < 2 <= _leading_numbers(plain):
        return plain
    return out


_SPLIT_FIELDS = re.compile(r"[\s;]+")
#: 行頭の数(小数点はピリオドかカンマ 1 個、指数可)。そのあとは区切りか行末
#: (「2026-12-13」「13.12.2026」は外す)
_LEADING_NUM = re.compile(r"^[-+]?(\d+([.,]\d+)?|[.,]\d+)([eE][-+]?\d+)?(?=$|[\s;,])")
#: 行末のコメント(空白のあとの # か !)
_COMMENT_TAIL = re.compile(r"\s[#!].*$")
#: カンマの後ろがちょうど 3 桁(千の位とも小数 3 桁とも読める)。指数付きは千の位に
#: なりえないので含めない
_COMMA3 = re.compile(r"^[-+]?\d{1,3},\d{3}$")


def _strip_comment(line: str) -> str:
    return _COMMENT_TAIL.sub("", line.strip()).strip()


def _decimal_comma_message(name: str) -> str:
    return tr(
        "{name}: 小数点がカンマ(10,250 のような書き方)になっているようです。"
        "小数点をピリオド(10.250)にして保存し直してください",
        name=name,
    )


def _num(field: str) -> float | None:
    """欄が数として読めれば値(小数点はピリオドかカンマのどちらか 1 個)。"""
    if field.count(",") + field.count(".") > 1:
        return None
    try:
        return float(field.replace(",", "."))
    except ValueError:
        return None


def _data_lines(text: str) -> list[str]:
    """データの行の候補(行末のコメントを外し、行頭が数で始まる行)。

    ヘッダの「Wavelength 1.5406」、欧州式の日付「13.12.2026」、「2026-12-13」などは含めない
    (Gemini のレビュー 2026-12-13)。
    """
    out = []
    for raw in text.splitlines():
        line = _strip_comment(raw)
        if line and _LEADING_NUM.match(line):
            out.append(line)
    return out


def _column_lines(lines: list[str]) -> list[str]:
    """データの行の候補のうち、数が 2 つ以上並ぶ行(列のデータ)。

    小数点の書き方はこの行だけで判定する。「1.5406 wavelength」のような数で始まる見出しの
    ピリオドで本文の小数点のカンマを列の区切りと読み、「10,0 100,5」が x = 10、y = 0 になっていた
    (レビュー 2026-12-16 IO-3)。
    """
    return [ln for ln in lines if _leading_numbers([t for t in _SPLIT.split(ln) if t]) >= 2]


#: 見出しの中の数の行(点数・範囲・波長など)とみなす行数の上限
_MAX_HEADER_ROWS = 4


def _without_header_numbers(text: str) -> str:
    """列の名前などの文字の行より前にある、数の行を外す。

    「3000 40.0 0.02」(点数、開始角、刻み)や波長の行のあとに列の名前が続くファイルで、見出しの
    数を測定点として読んでいた(点数が 180 を超えると、飛行時間のデータにも見えた)。数が 2 つ
    以上並ぶ行が、文字の行より前には 4 行までしか無く、あとにはその 3 倍以上(10 行以上)続く
    ときだけ外す。
    """
    lines = text.splitlines()
    rows = before = cut = 0
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line or line[0] in "#!/;'":
            continue
        numbers = _leading_numbers([t for t in _SPLIT.split(line) if t])
        if numbers >= 2:
            rows += 1
        elif numbers == 0 and 0 < rows <= _MAX_HEADER_ROWS:
            before, cut = rows, i
    if not cut or rows - before < max(3 * before, 10):
        return text
    return "\n".join(lines[cut:])


#: CSV の引用符で囲んだ欄("10.00"、"1,234")
_QUOTED = re.compile(r'"([^"\n]*)"')
#: 引用符の中の、千の位のカンマが付いた数(1,234、12,345.6)
_QUOTED_THOUSANDS = re.compile(r"^[-+]?\d{1,3}(,\d{3})+(\.\d+)?$")


def _unquote(text: str) -> str:
    """CSV の引用符を外す(「"10.00","1234"」→「10.00,1234」)。

    Excel は桁区切りを付けた数を「10.00,"1,234"」と書く。引用符の中のカンマは列の区切りでは
    ないので、小数点がピリオドのファイルか、その行の列の区切りがカンマなら、千の位として取り除く
    (それ以外は小数点のカンマかもしれないので残す)。以前は引用符の付いた行だけが黙って抜け、
    全部の欄に引用符が付いたファイルは 1 点も読めなかった(レビュー 2026-12-16 IO-2)。
    """
    plain = _column_lines(_data_lines(text.replace('"', "")))
    has_point = bool(_DECIMAL_POINT.search("\n".join(plain)))

    def unquote_line(line: str) -> str:
        thousands = has_point or "," in _QUOTED.sub("", line)

        def field(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            if thousands and _QUOTED_THOUSANDS.match(inner):
                return inner.replace(",", "")
            return inner

        return _QUOTED.sub(field, line)

    return "\n".join(unquote_line(ln) if '"' in ln else ln for ln in text.splitlines())


def _numeric_fields(line: str) -> list[str]:
    """空白・タブ・セミコロンで区切った欄のうち、先頭から続く数の欄(3 つまで)。"""
    out = []
    for f in [f for f in _SPLIT_FIELDS.split(line) if f][:3]:
        if _num(f) is None:
            break
        out.append(f)
    return out


def _parse_decimal_comma(text: str) -> tuple[list[float], list[float], list[float]] | None:
    """小数点がカンマで、列がタブ・セミコロン・空白で区切られたテキストを読む。

    欧州などの地域設定の PC で装置のソフトが書き出すと「10,05(タブ)183,167」になる(実データの
    確認 2026-12-12 で Zenodo 15730474 の書き出しが読めなかった)。次のときは None を返す:
    列の区切りがカンマしか無い(普通の CSV)、採った行のカンマの後ろがどれもちょうど 3 桁(千の位の
    「1,000」とも小数 3 桁とも読めて決められない)。
    """
    xs: list[float] = []
    ys: list[float] = []
    es: list[float] = []
    decisive = False  # 採った行に、カンマの後ろが 3 桁でない数があった(小数点のカンマと決まる)
    for line in _data_lines(text):
        fields = _numeric_fields(line)
        if len(fields) < 2:
            continue  # ヘッダの「1,5406 Angstrom」などは採らない(手がかりにも数えない)
        vals = [float(f.replace(",", ".")) for f in fields]
        if any("," in f and not _COMMA3.match(f) for f in fields):
            decisive = True
        xs.append(vals[0])
        ys.append(vals[1])
        es.append(vals[2] if len(vals) >= 3 else float("nan"))
    if not decisive or len(xs) < 2 or len(set(xs)) < 0.2 * len(xs):
        return None
    return xs, ys, es


def parse_xy_text(text: str, name: str, path: str = "") -> PowderData:
    """文字列から 2〜3 列(2θ, 強度[, σ])を読む。"""
    xs: list[float] = []
    ys: list[float] = []
    es: list[float] = []
    meta: dict[str, object] = {"format": "xy", "path": path}
    if '"' in text:
        text = _unquote(text)
    text = _without_header_numbers(text)
    data = _data_lines(text)
    data_text = "\n".join(_column_lines(data))
    # 小数点の有無はデータの行だけで見る(ヘッダの「1.5406」で千の位のカンマと誤解しない。
    # Gemini のレビュー 2026-12-13)
    has_point = bool(_DECIMAL_POINT.search(data_text))
    decimal_comma = not has_point and bool(_DECIMAL_COMMA.search(data_text))
    lines_to_read: list[str] = text.splitlines()
    if decimal_comma:
        alt = _parse_decimal_comma(text)
        if alt is not None:
            xs, ys, es = alt
            meta["decimal_comma"] = True
            lines_to_read = []
        elif any(len(fs) >= 2 and any("," in f for f in fs) for fs in map(_numeric_fields, data)):
            # 列は空白・タブ・セミコロンで区切られているのに、カンマが千の位か小数点か決められない
            # (「1000(タブ)183,167」を y = 183、σ = 167 と読んでいた)。区切りに使わず断る
            raise ValueError(_decimal_comma_message(name))
    for raw in lines_to_read:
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
    if decimal_comma and "decimal_comma" not in meta and (len(xs) < 2 or n_unique < 0.5 * len(xs)):
        # カンマだけで区切った「10,250,1234」はカンマを区切りと解釈してしまい、x が整数だけ
        # (同じ値が何十回も)になる。小数点がピリオドの普通のデータなら \d\.\d がある
        raise ValueError(_decimal_comma_message(name))
    if len(xs) < 2:
        raise ValueError(tr("{name}: 数値データが読めませんでした", name=name))
    if n_unique < 0.2 * len(xs):
        # 走査を 2〜3 回継いだファイルは平均するが、同じ 2θ が平均 5 回以上なら列の読み違い
        raise ValueError(
            tr(
                "{name}: 同じ 2θ の点が多すぎます({n} 点中 {unique} 種類)。"
                "列の区切りや小数点の書き方が想定と違うかもしれません"
                "(2θ, 強度[, σ] を空白かカンマで区切ったテキストにしてください)",
                name=name,
                n=len(xs),
                unique=n_unique,
            )
        )
    steps = np.diff(x)
    steps = steps[steps != 0.0]  # 同じ 2θ の繰り返し(複数回の測定)は数えない
    up = float(np.mean(steps > 0)) if len(steps) else 1.0
    if len(steps) >= 10 and 0.1 < up < 0.9:
        # ファイルの順で 1 列目が増えも減りもしていない: 1 列目は角度ではない(強度だけの形式を
        # 3 つ組として読んだ、など。レビュー 2026-12-12 IO-4)
        raise ValueError(
            tr(
                "{name}: 1 列目(2θ)が順に増えていません(増えるのは {percent:.0f}% の行だけ)。"
                "強度だけが並んだ形式かもしれません。2θ と強度の 2 列のテキストにしてください",
                name=name,
                percent=100 * up,
            )
        )
    if "xunit" not in meta and float(np.nanmax(x)) > _MAX_TWO_THETA:
        # 2θ [deg] は 180° を超えない。μs の TOF を 2θ として読むと計算が全部 0 になる
        meta["xunit"] = "tof_us"
    y = np.array(ys)
    e = np.array(es)
    good_e = np.isfinite(e) & (e > 0)
    has_sigma = bool(np.any(good_e))
    order = np.argsort(x, kind="stable")
    x, y, e, good_e = x[order], y[order], e[order], good_e[order]
    if np.any(good_e):
        # σ が読めない点(nan、空欄)だけ計数統計にする。以前は 1 点でも nan があると σ 列ごと
        # 捨てていた(レビュー 2026-12-12 IO-7)。σ ≤ 0 は今までどおり重み 0(除外した点の印)。
        # σ の列があるファイルでは、0 カウントの点は入れない(σ が計数統計とは限らない)
        with np.errstate(divide="ignore"):
            poisson = np.where(y > 0, 1.0 / np.maximum(y, 1e-300), 0.0)
        w = np.where(
            np.isfinite(e), np.where(good_e, 1.0 / np.where(good_e, e, 1.0) ** 2, 0.0), poisson
        )
    else:
        # 角度の順に並べてから作る(0 カウントの点を入れるかどうかは両隣の点で決まる)
        w = poisson_weights(y)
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
