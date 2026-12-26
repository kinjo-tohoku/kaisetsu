"""pdCIF(粉末回折 CIF)の測定データを読む。

IUCr の Acta Cryst. E や COD に付く GSAS2CIF / GSAS-II の出力には、構造だけでなく測定した粉末
パターン(``_pd_meas_counts_total`` など)が入っていることがある(例: COD 2240592 の Ba(ClO4)2)。
公開データで練習・検証するときにそのまま読めるようにする。

- 強度: ``_pd_meas_counts_total`` / ``_pd_meas_intensity_total`` /
  ``_pd_proc_intensity_total`` / ``_pd_proc_intensity_net`` の順に探す
- 2θ: 同じ loop の ``_pd_meas_2theta_scan`` / ``_pd_proc_2theta_corrected`` /
  ``_pd_meas_2theta_corrected``。無ければ ``_pd_meas_2theta_range_min`` と
  ``_pd_meas_2theta_range_inc``(または ``_pd_proc_`` 版)から等間隔
- 重み: ``_pd_proc_ls_weight`` があればそれ(0 の点は精密化から除外された点なので落とす)。
  無ければ、強度の値の括弧の中の標準不確かさ(``4327(70)`` の 70。全部の点に書かれているとき)から
  1/σ²。それも無ければ Poisson。規格化した強度(多検出器の中性子など)は σ が √y と違うので、
  書かれた不確かさを使わないと重みが変わる
- 欠損(``.``、``?``)の点は落とす
"""

from __future__ import annotations

import re
from pathlib import Path

import gemmi
import numpy as np

from kaisetsu.crystal.cif import read_cif_document
from kaisetsu.i18n import tr
from kaisetsu.pattern.histogram import PowderData

INTENSITY_TAGS = (
    "_pd_meas_counts_total",
    "_pd_meas_intensity_total",
    "_pd_proc_intensity_total",
    "_pd_proc_intensity_net",
)
TWO_THETA_TAGS = (
    "_pd_meas_2theta_scan",
    "_pd_proc_2theta_corrected",
    "_pd_meas_2theta_corrected",
)


def _column(block: gemmi.cif.Block, tag: str) -> np.ndarray | None:
    vals = list(block.find_loop(tag))
    if not vals:
        return None
    return np.array(
        [float(v.split("(")[0]) if v not in (".", "?") else np.nan for v in vals],
        dtype=np.float64,
    )


_VALUE_WITH_SU_RE = re.compile(r"[+-]?\d*(?:\.(\d*))?\((\d+)\)")


def _column_su(block: gemmi.cif.Block, tag: str) -> np.ndarray | None:
    """列の値の括弧の中の標準不確かさ('4327(70)' → 70、'0.486(12)' → 0.012)。無い点は NaN。"""
    vals = list(block.find_loop(tag))
    if not vals:
        return None
    out = np.full(len(vals), np.nan)
    for i, v in enumerate(vals):
        m = _VALUE_WITH_SU_RE.fullmatch(v.strip())
        if m is not None:
            out[i] = int(m.group(2)) * 10.0 ** (-len(m.group(1) or ""))
    return out


def _number(block: gemmi.cif.Block, tag: str) -> float | None:
    v = block.find_value(tag)
    if v is None or v in (".", "?"):
        return None
    try:
        return float(v.split("(")[0])
    except ValueError:
        return None


def _wavelength_loop(block: gemmi.cif.Block) -> list[tuple[float, float, str]]:
    """loop に書かれた波長を、重みの大きい順に [(波長 [Å], 重み, 線種)] で返す。

    `_diffrn_radiation_wavelength` が loop にあるとき(Kα1 と Kα2 など)に使う。重み
    (`_diffrn_radiation_wavelength_wt`)が無ければ書かれた順で、重みは 0 にする。
    """
    table = block.find(
        "_diffrn_radiation_",
        ["wavelength", "?wavelength_wt", "?type"],
    )
    rows: list[tuple[float, float, str]] = []
    for row in table:
        try:
            lam = float(row[0].split("(")[0])
        except ValueError:
            continue
        weight = 0.0
        if row.has(1):
            try:
                weight = float(row[1].split("(")[0])
            except ValueError:
                weight = 0.0
        kind = gemmi.cif.as_string(row[2]) if row.has(2) and row[2] not in (".", "?") else ""
        if lam > 0.0:
            rows.append((lam, weight, kind))
    if any(w > 0.0 for _lam, w, _kind in rows):
        rows.sort(key=lambda item: -item[1])
    return rows


def read_pdcif(path: str | Path) -> PowderData:
    """pdCIF の粉末データを読む。粉末データの loop が無ければ ValueError。"""
    p = Path(path)
    # 構造の CIF と同じ読み方(BOM 付き UTF-8、UTF-16、cp932)。以前は gemmi にファイルをそのまま
    # 渡していて、Windows のメモ帳で保存し直した pdCIF が読めなかった(レビュー 2026-12-16 IO-5)
    doc = read_cif_document(p)
    for block in doc:
        y: np.ndarray | None = None
        used = ""
        for tag in INTENSITY_TAGS:
            y = _column(block, tag)
            if y is not None:
                used = tag
                break
        if y is None:
            continue
        n = len(y)
        x: np.ndarray | None = None
        for t in TWO_THETA_TAGS:
            c = _column(block, t)
            if c is not None and len(c) == n:
                x = c
                break
        if x is None:
            for pre in ("_pd_meas", "_pd_proc"):
                lo = _number(block, f"{pre}_2theta_range_min")
                inc = _number(block, f"{pre}_2theta_range_inc")
                if lo is not None and inc is not None:
                    x = lo + inc * np.arange(n, dtype=np.float64)
                    break
        if x is None:
            raise ValueError(
                tr(
                    "pdCIF {name}: 2θ の情報(_pd_meas_2theta_scan か "
                    "_pd_meas_2theta_range_min/inc)がありません",
                    name=p.name,
                )
            )
        w = _column(block, "_pd_proc_ls_weight")
        keep = np.isfinite(x) & np.isfinite(y)
        weight_source = "_pd_proc_ls_weight"
        if w is not None and len(w) == n:
            keep &= np.isfinite(w) & (w > 0)
        else:
            w = None
            weight_source = "Poisson"
            su = _column_su(block, used)
            if su is not None and np.any(keep) and np.all(np.isfinite(su[keep]) & (su[keep] > 0)):
                # 全部の点に標準不確かさが書かれている: 重みは 1/σ²
                w = np.where(keep, 1.0 / np.where(su > 0, su, 1.0) ** 2, 0.0)
                weight_source = "standard uncertainty"
        meta: dict[str, object] = {
            "format": "pdCIF",
            "block": block.name,
            "intensity_tag": used,
            "weight_source": weight_source,
            "n_dropped": int(np.count_nonzero(~keep)),
        }
        lam = _number(block, "_diffrn_radiation_wavelength")
        rtype: str | None = None
        rt: str | None = block.find_value("_diffrn_radiation_type")
        if rt is not None:
            rtype = gemmi.cif.as_string(rt)
        if lam is None:
            # 波長が loop に書かれているファイル(Kα1 と Kα2 を 1 行ずつ。GSAS-II や TOPAS の
            # 出力に多い)。pair だけを見ていて、Mo のデータが波長なし → Cu として解析されていた
            lines = _wavelength_loop(block)
            if lines:
                lam = lines[0][0]
                meta["wavelength"] = lam
                if len(lines) > 1:
                    meta["wavelength2"] = lines[1][0]
                    if lines[0][1] and lines[1][1]:
                        meta["ratio2"] = lines[1][1] / lines[0][1]
                if rtype is None:
                    rtype = ", ".join(t for _lam, _wt, t in lines if t) or None
        else:
            meta["wavelength"] = lam
        if rtype is not None:
            meta["radiation_type"] = rtype
            # CIF の表記で Kα1 だけ(K + バックスラッシュ a + ~1~、または Kα1)なら
            # 単色化されたデータ。
            # GUI は Kα2 なしで始める。英数字とカンマだけ残して "cuka1" の形で判定する
            flat = "".join(ch for ch in rtype.lower() if ch.isalnum() or ch == ",")
            flat = flat.replace("α", "a")
            if "ka1" in flat and not any(k in flat for k in ("ka2", "ka1,2", "ka12")):
                meta["monochromatic"] = True
        probe = block.find_value("_diffrn_radiation_probe")
        if probe is not None:
            meta["probe"] = gemmi.cif.as_string(probe)
        x, y = x[keep], y[keep]
        order = np.argsort(x, kind="stable")
        weight = w[keep][order] if w is not None else None
        return PowderData(x[order], y[order], weight, p.name, meta)
    raise ValueError(
        tr(
            "{name}: 粉末データの loop(_pd_meas_counts_total など)がありません。"
            "構造だけの CIF は「データ → CIF から相を追加」で読んでください",
            name=p.name,
        )
    )


__all__ = ["read_pdcif"]
