"""PDF データ G(r) の入れ物と読み込み。

対応形式:
    - PDFgetX2 / PDFgetN の .gr(ヘッダの後に ``#### start data``、``#L r G(r) dr dG(r)``)
    - PDFgetX3 / xPDFsuite の .gr(``[PDFgetX3]`` ヘッダ、``#### start data``、2 列)
    - 2〜4 列のテキスト(r, G[, dr][, dG])。'#' で始まる行は読み飛ばす
ヘッダから qmax, qmin, qdamp, qbroad, composition, wavelength を拾えれば metadata に入れる。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from kaisetsu.i18n import tr

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_SPLIT = re.compile(r"[\s,;]+")
_KEYS = ("qmax", "qmin", "qdamp", "qbroad", "rpoly", "rstep", "rmin", "rmax", "bgscale")
_KV = re.compile(r"(?i)\b(" + "|".join(_KEYS) + r"|wavelength|composition)\s*=\s*([^\s,;#]+)")


@dataclass
class PDFData:
    """観測 PDF。

    Attributes:
        r: 距離 r [Å](昇順、等間隔が望ましい)
        g: G(r) [Å^-2]
        dg: G(r) の標準偏差(無ければ None。重みは 1 になる)
        name: 表示名
        metadata: 読み込み元の情報(qmax 等)
    """

    r: FloatArray
    g: FloatArray
    dg: FloatArray | None = None
    name: str = ""
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.r = np.asarray(self.r, dtype=np.float64).ravel()
        self.g = np.asarray(self.g, dtype=np.float64).ravel()
        if self.r.shape != self.g.shape:
            raise ValueError(tr("r と G(r) の長さが一致しません"))
        if len(self.r) < 4:
            raise ValueError(tr("PDF のデータ点が少なすぎます"))
        if not (np.all(np.isfinite(self.r)) and np.all(np.isfinite(self.g))):
            # nan は下の単調増加の検査も通り、Rw と χ² が nan になった(レビュー 2026-12-16 MI-2)
            raise ValueError(
                tr("r か G(r) に数値でない値(nan、inf)があります。データを確かめてください")
            )
        if np.any(np.diff(self.r) <= 0):
            raise ValueError(tr("r は単調増加でなければなりません"))
        if self.dg is not None:
            self.dg = np.asarray(self.dg, dtype=np.float64).ravel()
            if self.dg.shape != self.r.shape:
                raise ValueError(tr("dG の長さが r と一致しません"))
            if not np.any(self.dg > 0):
                self.dg = None

    def __len__(self) -> int:
        return len(self.r)

    @property
    def step(self) -> float:
        return float((self.r[-1] - self.r[0]) / (len(self.r) - 1))

    @property
    def weight(self) -> FloatArray:
        """最小二乗の重み。dG があれば 1/dG²、無ければ 1。"""
        if self.dg is None:
            return np.ones_like(self.r)
        with np.errstate(divide="ignore"):
            return np.asarray(np.where(self.dg > 0, 1.0 / np.maximum(self.dg, 1e-300) ** 2, 0.0))

    def mask_range(self, r_min: float | None = None, r_max: float | None = None) -> BoolArray:
        m = np.ones(len(self.r), dtype=bool)
        if r_min is not None:
            m &= self.r >= r_min
        if r_max is not None:
            m &= self.r <= r_max
        return m

    def cropped(self, r_min: float | None = None, r_max: float | None = None) -> PDFData:
        m = self.mask_range(r_min, r_max)
        return PDFData(
            self.r[m],
            self.g[m],
            None if self.dg is None else self.dg[m],
            self.name,
            dict(self.metadata),
        )


def _parse_header(lines: list[str]) -> dict[str, object]:
    meta: dict[str, object] = {}
    for line in lines:
        for key, val in _KV.findall(line):
            k = key.lower()
            if k in meta:
                continue
            try:
                meta[k] = float(val)
            except ValueError:
                meta[k] = val
    return meta


def _join_blocks(blocks: list[list[list[float]]]) -> list[list[float]]:
    """空行などで分かれた数値ブロックのうち、r が同じ刻みで続いているもの(データの途中の空行)は
    つなぎ、いちばん長いものを返す。以前は切れ目で分けて長い方だけを黙って使い、G(r) の一部が
    消えることがあった(レビュー 2026-12-12 IO-9)。"""
    if not blocks:
        return []
    merged: list[list[list[float]]] = [list(blocks[0])]
    for b in blocks[1:]:
        prev = merged[-1]
        if (
            len(prev) >= 2
            and len(b[0]) == len(prev[-1])
            and b[0][0] > prev[-1][0]
            and b[0][0] - prev[-1][0] <= 1.5 * (prev[-1][0] - prev[-2][0]) + 1e-12
        ):
            prev.extend(b)
        else:
            merged.append(list(b))
    return max(merged, key=len)


def read_pdf_data(path: str | Path) -> PDFData:
    """G(r) ファイルを読む。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(tr("PDF データファイルが見つかりません: {path}", path=p))
    from kaisetsu.io.readers.xy import decode_text

    # BOM 付き・UTF-16 も読む(以前は BOM で 1 点目が落ちた。レビュー 2026-12-12 IO-9)
    text = decode_text(p.read_bytes()).splitlines()
    header: list[str] = []
    columns: list[str] = []
    blocks: list[list[list[float]]] = [[]]
    after_marker: list[list[float]] = []
    in_data = False
    for raw in text:
        line = raw.strip()
        if not line:
            blocks.append([])
            continue
        if line.startswith("#L"):
            columns = line[2:].split()
            continue
        if line.startswith("#### start data") or line.startswith("##### start data"):
            in_data = True
            continue
        if line[0] in "#!/;'[":
            header.append(line)
            blocks.append([])
            continue
        parts = [t for t in _SPLIT.split(line) if t]
        try:
            vals = [float(t) for t in parts]
        except ValueError:
            header.append(line)
            blocks.append([])
            continue
        if len(vals) < 2:
            blocks.append([])
            continue
        if in_data:
            after_marker.append(vals)
        else:
            blocks[-1].append(vals)
    # ``#### start data`` があればその後だけ。無ければ r が続くブロックをつないだ最長のもの
    rows = after_marker if after_marker else _join_blocks([b for b in blocks if b])
    if len(rows) < 4:
        raise ValueError(tr("{name}: PDF の数値データが読めませんでした", name=p.name))
    ncol = min(len(r) for r in rows)
    arr = np.array([r[:ncol] for r in rows], dtype=np.float64)
    r = arr[:, 0]
    g = arr[:, 1]
    dg: FloatArray | None = None
    lower = [c.lower() for c in columns]
    if ncol >= 4:
        dg = arr[:, 3]
    elif ncol == 3:
        # 3 列目が dr(PDFgetN の古い形式)でなければ dG と見なす
        dg = None if "dr" in lower[2:3] else arr[:, 2]
    if dg is not None and not np.any(dg > 0):
        dg = None
    order = np.argsort(r, kind="stable")
    meta = _parse_header(header)
    meta.update({"format": "gr", "path": str(p)})
    return PDFData(
        r[order], g[order], None if dg is None else dg[order], name=p.stem, metadata=meta
    )
