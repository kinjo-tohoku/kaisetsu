"""CIF の読み書き(gemmi を利用)。

読み込みの方針:
    - 対称操作は CIF に明示されていればそれを優先する(設定・原点の取り違えを防ぐ)。
      無ければ H-M 記号、Hall 記号、国際番号の順に解釈する。原点選択が 2 つある群
      (Fd-3m、Pnnn、I41/amd など)で原点が書かれていなければ両方を試し、CIF の多重度
      (`_atom_site_symmetry_multiplicity`)、組成式、電荷の釣り合い、最短原子間距離、単位胞の
      原子数の順に見て、合う方を選ぶ(`_choose_origin`)。
    - ADP は U_iso / U_ij を使う。B_iso しか無い場合は gemmi が U に換算する。
    - 座標の '1/3' のような分数は小数に直して受け付け、'?' は誤りとして止める。
    - 読み込んだ後に CIF の多重度と計算した多重度を照合し、合わなければ警告する。
      対称等価な像どうしが 0.3 Å 以内に残っている(特殊位置から僅かにずれた座標)ときも警告する。

警告は `logging`(logger 名 `kaisetsu.crystal.cif`)に出し、`read_structure(..., warnings=[])`
のようにリストを渡せば利用者向けのメッセージ(表示の言語。`kaisetsu.i18n`)として受け取れる。
"""

from __future__ import annotations

import codecs
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import cast

import gemmi
import numpy as np
import numpy.typing as npt

from kaisetsu.crystal.atoms import AtomSite, normalize_species
from kaisetsu.crystal.lattice import Lattice
from kaisetsu.crystal.modulation import (
    Modulation,
    n_harmonics_of,
    superspace_group,
    superspace_triplets,
)
from kaisetsu.crystal.spacegroup import SpaceGroup
from kaisetsu.crystal.structure import Structure
from kaisetsu.i18n import tr

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
log = logging.getLogger(__name__)

#: 原点選択が 2 つある空間群の国際番号(ITA の origin choice 1 / 2)
ORIGIN_CHOICE_NUMBERS = frozenset(
    {48, 50, 59, 68, 70, 85, 86, 88, 125, 126, 129, 130, 133, 134, 137, 138, 141, 142}
    | {201, 203, 222, 224, 227, 228}
)
#: 原点選択が CIF に無いときに使う設定(現代の文献・ICSD の既定は原点選択 2)
DEFAULT_ORIGIN_CHOICE = "2"
#: ICSD 流の記号の末尾(例 'F d -3 m Z' = 原点選択 2、'S' = 原点選択 1、'R -3 c H' = 六方軸)
_ICSD_SETTING_SUFFIX = {"S": "1", "Z": "2", "H": "H", "R": "R"}
#: CIF の多重度と合わないサイトを特殊位置へ乗せ直すときの許容 [Å](2 桁の座標 0.33 でも届く)
SNAP_TOL = 0.1
#: 対称等価な像どうしがこれより近ければ警告する [Å]
OVERLAP_WARN_DISTANCE = 0.3
#: 原点選択を最短原子間距離で決めるとき、差がこの比に届かなければ、次の決め方(単位胞の原子数が
#: 少ない方、それも同じなら既定の設定)に進む
_DISTANCE_DECISION_RATIO = 1.2

_FRACTION_RE = re.compile(r"^\s*([+-]?\d+)\s*/\s*(\d+)\s*$")


class _Notes:
    """読み込み中の注意を logging と呼び出し側のリストの両方に流す。"""

    def __init__(self, fname: str, out: list[str] | None) -> None:
        self.fname = fname
        self.out = out

    def warn(self, message: str) -> None:
        text = tr("CIF {name}: {message}", name=self.fname, message=message)
        log.warning(text)
        if self.out is not None:
            self.out.append(text)


def read_structure(
    path: str | Path, block: str | None = None, *, warnings: list[str] | None = None
) -> Structure:
    """CIF ファイルから結晶構造を読む。

    Args:
        path: CIF ファイル
        block: 読み込むデータブロック名。None なら最初のブロック。
        warnings: 与えると、読み込み中の注意(原点選択の推定、分数座標の解釈、ラベルの付け直し、
            多重度の不一致、特殊位置のずれ)を表示の言語の文字列として追加する。logging にも出る。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(tr("CIF ファイルが見つかりません: {path}", path=path))
    skipped: list[tuple[str, str]] = []
    remarks: list[str] = []
    doc = read_cif_document(path, skipped, remarks)
    cif_block = _structure_block(doc) if block is None else doc.find_block(block)
    if skipped and (cif_block is None or len(cif_block.find_values("_atom_site_fract_x")) == 0):
        # 読めたブロックに構造が無い: 飛ばしたブロック(書式の崩れ)が読みたかったもの
        name, reason = skipped[0]
        raise ValueError(
            tr(
                "CIF {name} を解釈できません: {error}",
                name=path.name,
                error=f"data_{name}: {reason}",
            )
        )
    if cif_block is None:
        raise ValueError(tr("CIF にブロック {block!r} がありません", block=block))
    notes = _Notes(path.name, warnings)
    for remark in remarks:
        notes.warn(remark)
    if _add_missing_labels(cif_block):
        notes.warn(tr("原子の表にラベル(_atom_site_label)が無いので、元素記号と番号で付けました"))
    st = gemmi.make_small_structure_from_block(cif_block)
    for name, reason in skipped:
        notes.warn(
            tr(
                "データブロック {block} は書式が崩れていて読めないので、飛ばしました({reason})",
                block=name,
                reason=reason,
            )
        )
    if block is None:
        # 相が 2 つ以上入った CIF(複数相の精密化の書き出しなど)は、最初の相だけを読む
        others = [
            b.name
            for b in doc
            if b.name != cif_block.name and len(b.find_values("_atom_site_fract_x")) > 0
        ]
        if others:
            notes.warn(
                tr(
                    "原子の表のあるデータブロックが {n} 個あります。最初の {name} だけを読みました"
                    "(読んでいないブロック: {others})",
                    n=len(others) + 1,
                    name=cif_block.name,
                    others=", ".join(others),
                )
            )

    # 格子定数のタグが欠けていると gemmi は 1 Å・90° のまま返す(黙って別の格子になる)。
    # 長さは必須、角度は欠けていれば 90° とみなして知らせる(レビュー 2026-12-12 CR-3)
    missing = [t for t in _CELL_LENGTH_TAGS if not _has_number(cif_block, t)]
    if missing:
        raise ValueError(
            tr(
                "CIF {name}: 格子定数 {tags} がありません(ブロック {block})",
                name=path.name,
                tags=", ".join(missing),
                block=cif_block.name,
            )
        )
    no_angle = [t for t in _CELL_ANGLE_TAGS if not _has_number(cif_block, t)]
    if no_angle:
        notes.warn(tr("{tags} が無いので 90° とみなしました", tags=", ".join(no_angle)))
    cell = st.cell
    if cell.a <= 0 or cell.b <= 0 or cell.c <= 0:
        raise ValueError(tr("CIF {name}: 格子定数が読めません", name=path.name))
    lattice = Lattice(cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma)

    raw = _RawSites.from_block(cif_block, len(st.sites))
    sites = _read_sites(st, cif_block, raw, notes, lattice)
    if not sites:
        raise ValueError(tr("CIF {name}: 原子サイトがありません", name=path.name))
    _sanitize_labels(sites, notes)
    _rename_duplicate_labels(sites, notes)

    formula_value = cif_block.find_value("_chemical_formula_sum")
    formula = _formula_counts(gemmi.cif.as_string(formula_value)) if formula_value else {}
    magnetic = _magnetic_spacegroup(cif_block, notes)
    modulated = _modulated_spacegroup(cif_block, notes)
    modulation: Modulation | None = None
    if modulated is not None:
        # 変調構造(msCIF、変調のある magCIF): 超空間の対称操作と、サイトの変調の Fourier 係数
        spacegroup, modulation = modulated
        if _first_values(cif_block, _MOMENT_LABEL_TAGS):
            _read_moments(cif_block, sites, notes)
        _read_modulation_waves(cif_block, sites, modulation, notes)
    elif magnetic is not None:
        # magCIF: 磁気の単位胞と磁気対称操作(時間反転つき)。原子の位置には時間反転を無視した
        # 操作が効くので、核の構造もこの操作で展開する
        spacegroup = magnetic
        _read_moments(cif_block, sites, notes)
    else:
        spacegroup = _resolve_spacegroup(st, lattice, sites, raw.multiplicity, notes, formula)
        if _first_values(cif_block, _MOMENT_LABEL_TAGS):
            notes.warn(
                tr(
                    "磁気モーメントの表がありますが、磁気対称操作"
                    "(_space_group_symop_magn_operation.xyz)が書かれていないので、磁気構造としては"
                    "読みませんでした(核の構造だけを読みました)"
                )
            )
    _check_multiplicities(spacegroup, lattice, sites, raw.multiplicity, notes)
    if modulation is None:
        sites = _merge_duplicated_sites(spacegroup, lattice, sites, notes)

    name = cif_block.name
    for tag in ("_pd_phase_name", "_chemical_name_mineral", "_chemical_name_common"):
        v = cif_block.find_value(tag)
        if not v:
            continue
        # ? や . は値が無い印なので次のタグへ。複数行のテキスト欄は最初の行だけ(名前に改行が
        # 入ると表や保存で崩れた。レビュー 2026-12-12 CR-10)
        text = gemmi.cif.as_string(v).strip()
        first = text.splitlines()[0].strip() if text else ""
        if first and first not in ("?", "."):
            name = first
            break
    else:
        # 名前のタグが無く、ブロック名がデータベースの番号(COD の data_1000055 など)のときは
        # 組成式を名前にする。番号のままだと、相の名前もパラメータ名も「1000055:La:uiso」になる
        if _looks_like_id(name) and formula:
            name = _formula_name(formula)
    structure = Structure(lattice, spacegroup, sites, name=name, modulation=modulation)
    _check_overlapping_images(structure, notes)
    _check_overlapping_sites(structure, notes)
    return structure


def _add_missing_labels(block: gemmi.cif.Block) -> bool:
    """原子の表に座標はあるがラベルの列が無いとき、ラベルの列を足す(足したら True)。

    ラベルは元素記号と通し番号('In1'、'O2')。元素記号の列も無ければ 'X1' から。gemmi の原子の表の
    読み込みはラベルの列を前提にしていて、無いと原子が 1 つも読まれない。
    """
    if len(block.find_values("_atom_site_label")) or not len(
        block.find_values("_atom_site_fract_x")
    ):
        return False
    column = block.find_loop("_atom_site_fract_x")
    loop = column.get_loop() if column else None
    if loop is None:
        return False
    loop.add_columns(["_atom_site_label"], "?", 0)
    table = block.find(["_atom_site_label", "?_atom_site_type_symbol"])
    has_symbol = table.has_column(1)
    for k, row in enumerate(table, start=1):
        symbol = re.sub(r"[^A-Za-z]", "", row.str(1)) if has_symbol else ""
        row[0] = f"{symbol or 'X'}{k}"
    return True


class _RawSites:
    """原子サイトのループの生の文字列(gemmi が数値にできない '1/3' や '?' を見るため)。

    行の対応は、gemmi のサイト数と行数が一致すれば順番で、そうでなければラベルで取る。
    """

    def __init__(self, rows: list[dict[str, str]], by_index: bool) -> None:
        self.rows = rows
        self.by_index = by_index

    @classmethod
    def from_block(cls, block: gemmi.cif.Block, n_sites: int) -> _RawSites:
        tags = [
            "label",
            "?fract_x",
            "?fract_y",
            "?fract_z",
            "?occupancy",
            "?symmetry_multiplicity",
            "?site_symmetry_multiplicity",
            "?U_iso_or_equiv",
            "?B_iso_or_equiv",
        ]
        table = block.find("_atom_site_", tags)
        rows: list[dict[str, str]] = []
        if table:
            for row in table:
                d: dict[str, str] = {}
                for k, tag in enumerate(tags):
                    if row.has(k):
                        d[tag.lstrip("?")] = row[k]
                rows.append(d)
        return cls(rows, by_index=len(rows) == n_sites)

    def row_for(self, index: int, label: str) -> dict[str, str]:
        if self.by_index:
            return self.rows[index]
        for r in self.rows:
            if r.get("label") == label:
                return r
        return {}

    @property
    def multiplicity(self) -> list[int | None]:
        """CIF に書かれたサイト多重度(無ければ None)。順番は rows と同じ。"""
        out: list[int | None] = []
        for r in self.rows:
            v = r.get("symmetry_multiplicity") or r.get("site_symmetry_multiplicity")
            out.append(_as_int(v) if v is not None else None)
        return out


def _as_int(text: str) -> int | None:
    try:
        v = float(gemmi.cif.as_string(text))
    except (ValueError, RuntimeError):
        return None
    if not math.isfinite(v) or v <= 0 or v != round(v):
        return None
    return round(v)


def _number_or_none(text: str) -> float | None:
    """CIF の数値(esd の括弧付き可)。? や . や空なら None。"""
    t = text.strip()
    if not t or t in ("?", "."):
        return None
    try:
        return float(t.split("(")[0])
    except ValueError:
        return None


def _aniso_b_or_beta(
    block: gemmi.cif.Block, lattice: Lattice
) -> dict[str, list[FloatArray | None]]:
    """_atom_site_aniso_B_ij か _atom_site_aniso_beta_ij の表を U_ij に換算する。

    戻り値はラベル → その表の行の順の 6 成分(数値でない行は None)。ラベルが重複した CIF では、
    同じラベルの行を原子サイトの出てくる順に対応させる(gemmi の U_ij と同じ。以前は最初の行を
    同じラベルの全サイトに使っていた。レビュー 2026-12-16 CR-3)。

    gemmi は U_ij しか読まないので、B や β で書かれた CIF では異方性が黙って落ちていた
    (レビュー 2026-12-12 C-14)。U_ij = B_ij / (8π²)、U_ij = β_ij / (2π² a*_i a*_j)。
    出典: K. N. Trueblood et al., Acta Cryst. A52, 770-781 (1996) 表 1
    """
    out: dict[str, list[FloatArray | None]] = {}
    order = ("11", "22", "33", "12", "13", "23")
    idx = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    n = np.sqrt(np.diag(lattice.reciprocal_metric_tensor))
    for kind in ("B", "beta"):
        tags = ["label"] + [f"{kind}_{o}" for o in order]
        table = block.find("_atom_site_aniso_", tags)
        if not table:
            continue
        rows: dict[str, list[FloatArray | None]] = {}
        for row in table:
            vals = [_number_or_none(row[k + 1]) for k in range(6)]
            if any(v is None for v in vals):
                rows.setdefault(row[0], []).append(None)
                continue
            arr = np.array([float(v) for v in vals if v is not None])
            if kind == "B":
                arr = arr / (8.0 * math.pi**2)
            else:
                arr = np.array(
                    [arr[k] / (2.0 * math.pi**2 * n[i] * n[j]) for k, (i, j) in enumerate(idx)]
                )
            rows.setdefault(row[0], []).append(arr)
        for label, arrs in rows.items():
            out.setdefault(label, arrs)  # B と β の両方があれば B
    return out


def _read_sites(
    st: gemmi.SmallStructure,
    block: gemmi.cif.Block,
    raw: _RawSites,
    notes: _Notes,
    lattice: Lattice,
) -> list[AtomSite]:
    # _atom_site_type_symbol が無い CIF(AMCSD 由来の COD エントリに多い)では
    # gemmi がラベルを type_symbol に入れるので、元素記号に落として使う
    has_type_symbol = bool(block.find_values("_atom_site_type_symbol"))
    aniso_other = _aniso_b_or_beta(block, lattice)
    seen: Counter[str] = Counter()  # 同じラベルが何回目か(重複したラベルと B / β の表の対応)
    sites: list[AtomSite] = []
    for i, s in enumerate(st.sites):
        row = raw.row_for(i, s.label)
        if not s.label.strip() and all(
            (row.get(f"fract_{axis}") or "?").strip() in ("?", ".") for axis in "xyz"
        ):
            # ラベルも座標も ? の行: 座標が登録されていない(COD の古い登録にある)
            continue
        species = _species_of(s, has_type_symbol, notes)
        aniso = None
        if s.aniso.nonzero():
            aniso = np.array(
                [s.aniso.u11, s.aniso.u22, s.aniso.u33, s.aniso.u12, s.aniso.u13, s.aniso.u23]
            )
        elif seen[s.label] < len(aniso_other.get(s.label, ())):
            aniso = aniso_other[s.label][seen[s.label]]
        seen[s.label] += 1
        u_iso = float(s.u_iso) if math.isfinite(s.u_iso) else float("nan")
        if not (u_iso > 0.0) and _number_or_none(row.get("U_iso_or_equiv", "")) is None:
            # U の列が ? や . で、B の列に値がある表(gemmi は B を見ない。レビュー 2026-12-12 CR-6)
            b = _number_or_none(row.get("B_iso_or_equiv", ""))
            if b is not None:
                u_iso = b / (8.0 * math.pi**2)
        if not math.isfinite(u_iso) and aniso is not None:
            u_iso = lattice.u_equivalent(aniso)
        pos = np.array([s.fract.x, s.fract.y, s.fract.z], dtype=np.float64)
        for k, axis in enumerate("xyz"):
            if not math.isfinite(pos[k]):
                pos[k] = _coordinate_from_text(row.get(f"fract_{axis}"), s.label, axis, notes)
        # gemmi は占有率の列が無いときと ? や . のとき(そして '1/2' のような分数でも)1.0 を
        # 返し、明示された 0 は 0.0、負の値はそのまま返す。0 は「無いサイト」として正当な値なので
        # 保つ(レビュー 2026-10-17 #4)。分数は生の文字列から読む
        occ_frac = _parse_fraction(row.get("occupancy", ""))
        if occ_frac is not None:
            notes.warn(
                tr(
                    "サイト {label} の占有率 {text!r} を {value:.6f} と解釈しました",
                    label=s.label,
                    text=row["occupancy"],
                    value=occ_frac,
                )
            )
            occ = occ_frac
        else:
            occ = float(s.occ) if math.isfinite(s.occ) else 1.0
        if occ < 0.0:
            raise ValueError(
                tr(
                    "CIF {name}: サイト {label} の占有率が負です({occupancy:g})。"
                    "0 以上 1 以下に直してください",
                    name=notes.fname,
                    label=s.label,
                    occupancy=occ,
                )
            )
        if occ > 1.0 + 1e-6:
            # 精密化の結果で 1.02 のような値はあり得るので止めずに 1 にするが、黙っては通さない
            # (入力ミスを隠す。レビュー 2026-10-18 その他)
            notes.warn(
                tr(
                    "サイト {label} の占有率 {occupancy:g} が 1 を超えているので 1 にしました",
                    label=s.label,
                    occupancy=occ,
                )
            )
        try:
            site = AtomSite(
                label=s.label,
                species=species,
                position=pos,
                occupancy=min(occ, 1.0),
                u_iso=u_iso if math.isfinite(u_iso) else 0.0,
                u_aniso=aniso,
            )
        except ValueError as exc:
            raise ValueError(tr("CIF {name}: {message}", name=notes.fname, message=exc)) from exc
        sites.append(site)
    return sites


def _parse_fraction(text: str) -> float | None:
    """'1/3' のような単純な分数を小数にする。分数でなければ None。"""
    m = _FRACTION_RE.match(text)
    if m is None or int(m.group(2)) == 0:
        return None
    return int(m.group(1)) / int(m.group(2))


def _coordinate_from_text(text: str | None, label: str, axis: str, notes: _Notes) -> float:
    """gemmi が数値にできなかった座標の文字列を解釈する。分数は受け付け、'?' は誤り。"""
    shown = "?" if text is None else text.strip()
    if text is not None:
        frac = _parse_fraction(text)
        if frac is not None:
            notes.warn(
                tr(
                    "サイト {label} の座標 {axis} = {text!r} を {value:.6f} と解釈しました",
                    label=label,
                    axis=axis,
                    text=shown,
                    value=frac,
                )
            )
            return frac
    raise ValueError(
        tr(
            "CIF {name}: サイト {label} の座標 {axis} が {text!r} で数値になっていません。"
            "'1/3' や '?' ではなく 0.333333 のように小数で書いてください",
            name=notes.fname,
            label=label,
            axis=axis,
            text=shown,
        )
    )


#: パラメータ名("相:サイト:x")の区切りと、パラメータを選ぶパターンの文字
_LABEL_UNSAFE = ":*?[]"


def _sanitize_labels(sites: list[AtomSite], notes: _Notes) -> None:
    """ラベルの : * ? [ ] を _ に置き換える(相の名前の `safe_phase_name` と同じ文字)。

    ラベルはパラメータ名("相:ラベル:x")になり、精密化で動かすパラメータはパターン("相:*:x")で
    選ぶ。'O[1]' のようなラベルは名前そのものがパターンとして解釈されて自分自身に一致せず、標準
    手順でそのサイトだけ動かない(サイトが 1 つなら段階ごと止まる)ことがあった
    (レビュー 2026-12-16 CR-2)。置き換えで重なったラベルは `_rename_duplicate_labels` が付け直す。
    """
    for s in sites:
        new = "".join("_" if ch in _LABEL_UNSAFE else ch for ch in s.label)
        if new != s.label:
            notes.warn(
                tr(
                    "ラベル {label!r} の記号(: * ? [ ])はパラメータ名に使えないので"
                    " {new!r} に付け直しました",
                    label=s.label,
                    new=new,
                )
            )
            s.label = new


def _rename_duplicate_labels(sites: list[AtomSite], notes: _Notes) -> None:
    """重複したラベルを 'O_1', 'O_2' のように付け直す(手書きの CIF で 'O O O' のように起きる)。"""
    counts = Counter(s.label for s in sites)
    taken = set(counts)
    for label, n in counts.items():
        if n < 2:
            continue
        renamed: list[str] = []
        k = 0
        for s in sites:
            if s.label != label:
                continue
            k += 1
            new = f"{label}_{k}"
            while new in taken:
                k += 1
                new = f"{label}_{k}"
            taken.add(new)
            s.label = new
            renamed.append(new)
        notes.warn(
            tr(
                "ラベル {label!r} が {n} 回あるので {labels} に付け直しました",
                label=label,
                n=n,
                labels=", ".join(renamed),
            )
        )


_CELL_LENGTH_TAGS = ("_cell_length_a", "_cell_length_b", "_cell_length_c")
_CELL_ANGLE_TAGS = ("_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma")


def _has_number(block: gemmi.cif.Block, tag: str) -> bool:
    v = block.find_value(tag)
    if v is None or v in ("?", "."):
        return False
    try:
        float(v.split("(")[0])
    except ValueError:
        return False
    return True


def _structure_block(doc: gemmi.cif.Document) -> gemmi.cif.Block:
    """ブロック名の指定が無いときに読むブロック: 原子サイト(_atom_site_fract_x)を持つ最初のもの。

    GSAS2CIF・GSAS-II が書く CIF は先頭が data_global(論文の情報だけ)で、構造は 2 つ目以降の
    ブロックにある。先頭のブロックを決め打ちすると「原子サイトがありません」で読めなかった
    (COD や Acta Cryst. E の付録に多い。レビュー 2026-12-12 CR-2)。
    """
    for b in doc:
        if len(b.find_values("_atom_site_fract_x")) > 0:
            return b
    return doc[0]


def _decode_cif(raw: bytes) -> str:
    """CIF のバイト列を文字列にする: UTF-8(BOM 付き可)、UTF-16(BOM)、cp932、Latin-1 の順。

    gemmi はバイト列を UTF-8 として扱うので、BOM 付きや UTF-16 は解釈エラー、名前のタグに
    cp932 や Latin-1 の文字があると値を取り出すときに UnicodeDecodeError になった
    (Windows のメモ帳や古いソフトで保存した CIF。レビュー 2026-12-12 CR-4)。
    """
    if raw.startswith(codecs.BOM_UTF8):
        return raw[len(codecs.BOM_UTF8) :].decode("utf-8", errors="replace")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace")
    for enc in ("utf-8", "cp932"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


_DATA_HEADING_RE = re.compile(r"^(\s*data_)(\S*)", flags=re.IGNORECASE)


def _rename_duplicate_blocks(text: str) -> str:
    """同じ名前のデータブロックが複数あるとき、2 つ目以降の名前に番号を付ける(global_2 など)。

    FullProf が書く CIF は、相が 2 つ以上あると `data_global`(中身は空)を相ごとに繰り返す。gemmi は
    同じ名前のブロックがあるファイルを読まないので、名前を付け直して読めるようにする。見出しの名前に
    空白や引用符がある書き方(`data_xxx.res in Pbca`、`data_'CIF file for …'`)は、引用符を外して
    空白を下線にする。セミコロンで囲んだ文章の中の行は見出しとみなさない。
    """
    seen: set[str] = set()
    out: list[str] = []
    in_text_field = False
    for line in text.splitlines(keepends=True):
        if line.startswith(";"):
            in_text_field = not in_text_field
        elif not in_text_field:
            m = _DATA_HEADING_RE.match(line)
            if m is not None:
                name = m.group(2)
                body = line.rstrip("\r\n")
                words = body[m.end() :].split()
                if words and not any(
                    w.startswith(("_", "#")) or w.lower() == "loop_" for w in words
                ):
                    # 見出しの後ろに語が続く: 名前に空白が入っている
                    name = "_".join([name, *words]).replace("'", "").replace('"', "")
                    line = m.group(1) + name + line[len(body) :]
                    m = _DATA_HEADING_RE.match(line)
                    assert m is not None
                if name.lower() in seen:
                    k = 2
                    while f"{name}_{k}".lower() in seen:
                        k += 1
                    name = f"{name}_{k}"
                    line = m.group(1) + name + line[m.end() :]
                seen.add(name.lower())
        out.append(line)
    return "".join(out)


_GLUED_UNKNOWN_RE = re.compile(r"^(\s*_[^\s?]+)\?(\s*(?:#.*)?)$")


def _separate_glued_unknowns(text: str) -> str:
    """項目の名前のすぐ後ろに値の「?」が付いた行(`_tag?`)を、`_tag ?` に直す。

    FullProf が書くプロファイルの CIF(`…_prof.cif`)は、桁をそろえた書式で名前が長い項目の空白が
    無くなる(`_diffrn_measurement_device_type?`)。gemmi は値の無い項目として読まない。
    """
    out: list[str] = []
    in_text_field = False
    for line in text.splitlines(keepends=True):
        if line.startswith(";"):
            in_text_field = not in_text_field
        elif not in_text_field:
            body = line.rstrip("\r\n")
            m = _GLUED_UNKNOWN_RE.match(body)
            if m is not None:
                line = f"{m.group(1)} ?{m.group(2)}" + line[len(body) :]
        out.append(line)
    return "".join(out)


def _drop_valueless_items(text: str) -> str:
    """値の無い項目の行と、行の無い `loop_`(見出しだけ)を落とす。

    FullProf は、複数相の CIF の 2 つ目以降の相に見出しだけの `loop_` を書き、飛行時間法の
    プロファイルの CIF では `loop_` の前に名前だけの行を書く。どちらも gemmi は読まない。値が次の
    行にある書き方(セミコロンの文章、次の行の値)は落とさない。
    """
    lines = text.splitlines(keepends=True)

    def bare(line: str) -> str:
        return line.split("#", 1)[0].strip()

    keep = [True] * len(lines)
    in_text_field = False
    header: list[
        int
    ] = []  # 読んでいる途中の loop_ の見出しの行(loop_ の行を含む)。空なら見出しの外
    for i, line in enumerate(lines):
        if line.startswith(";"):
            in_text_field = not in_text_field
            header = []
            continue
        token = bare(line)
        if in_text_field or not token:
            continue
        words = token.split()
        keyword = words[0].lower()
        starts_item = words[0].startswith("_") or keyword == "loop_" or keyword.startswith("data_")
        if header:
            if all(w.startswith("_") for w in words):
                header.append(i)
                continue
            if starts_item:
                # 値が 1 つも無いまま次の項目に来た: この loop_ は見出しだけ
                for k in header:
                    keep[k] = False
            header = []
        if keyword == "loop_":
            header = [i] if all(w.startswith("_") for w in words[1:]) else []
            continue
        if len(words) == 1 and words[0].startswith("_"):
            j = i + 1
            while j < len(lines) and not lines[j].startswith(";") and not bare(lines[j]):
                j += 1
            if j >= len(lines):
                keep[i] = False
            elif not lines[j].startswith(";"):
                following = bare(lines[j]).lower()
                keep[i] = not following.startswith(("_", "loop_", "data_"))
    for k in header:  # 見出しだけでファイルが終わった
        keep[k] = False
    return "".join(line for line, k in zip(lines, keep, strict=True) if k)


_PAIR_LINE_RE = re.compile(r"^(\s*_\S+\s+)(\S.*?)(\s*)$")


def _quote_multiword_values(text: str) -> str:
    """項目の値が引用符の無い複数の語になっている行を、引用符で囲む。

    `_chemical_name_systematic  catena-(bis(…)-nickel(II) heptahydrate)` のような行。CIF では
    空白を含む値は引用符で囲むので、gemmi は 2 つ目の語で読むのをやめる。`loop_` の中の行や、
    同じ行に次の項目がある書き方には触らない。
    """
    out: list[str] = []
    in_text_field = False
    for line in text.splitlines(keepends=True):
        if line.startswith(";"):
            in_text_field = not in_text_field
        elif not in_text_field:
            body = line.rstrip("\r\n")
            m = _PAIR_LINE_RE.match(body)
            if m is not None:
                value = re.split(r"\s#", m.group(2), maxsplit=1)[0].rstrip()
                words = value.split()
                # 引用符で始まる値、注釈だけ(値は次の行)、同じ行に次の項目がある書き方は触らない
                plain = value[:1] not in ("'", '"', ";", "#") and not any(
                    w.startswith("_") for w in words
                )
                if len(words) >= 2 and plain:
                    quote = '"' if '"' not in value else ("'" if "'" not in value else "")
                    if quote:
                        rest = m.group(2)[len(value) :]
                        line = (
                            f"{m.group(1)}{quote}{value}{quote}{rest}{m.group(3)}"
                            + line[len(body) :]
                        )
        out.append(line)
    return "".join(out)


#: 重複していたら値を選べない項目の頭(構造そのものを決める)
_STRUCTURAL_TAG_PREFIXES = ("_cell_", "_symmetry", "_space_group", "_atom_site", "_atom_type")


def _drop_duplicate_items(text: str, remarks: list[str] | None) -> gemmi.cif.Document | None:
    """同じ項目が 2 回書かれたファイルを、最初の値だけ残して読む。読めなければ None。

    JANA2020 が書く電子回折の CIF は `_diffrn_radiation_monochromator` を 2 回書く。gemmi は重複の
    あるファイルを読まない。構造を決める項目(格子、対称性、原子)が違う値で 2 回あるときは、どちらが
    正しいか決められないので読まない。
    """
    try:
        doc = gemmi.cif.read_string(text, check_level=0)
    except (ValueError, RuntimeError):
        return None
    dropped: list[str] = []
    for block in doc:
        seen: dict[str, str] = {}
        for item in list(block):
            if item.pair is None:
                continue
            pair = cast("list[str]", item.pair)  # gemmi の型の定義では object
            tag, value = pair[0], gemmi.cif.as_string(pair[1]).strip()
            key = tag.lower()
            if key not in seen:
                seen[key] = value
                continue
            if seen[key] != value and key.startswith(_STRUCTURAL_TAG_PREFIXES):
                return None
            item.erase()
            dropped.append(tag)
    if not dropped:
        return None
    try:
        doc.check_for_duplicates()
        doc.check_for_missing_values()
    except (ValueError, RuntimeError):
        return None
    if remarks is not None:
        remarks.append(
            tr(
                "同じ項目が 2 回書かれているので、最初の値を使いました: {tags}",
                tags=", ".join(dict.fromkeys(dropped)),
            )
        )
    return doc


def _parse_leniently(text: str, remarks: list[str] | None) -> gemmi.cif.Document:
    """gemmi で読む。重複した項目だけが理由で読めないときは、最初の値を残して読む。"""
    try:
        return gemmi.cif.read_string(text)
    except (ValueError, RuntimeError):
        doc = _drop_duplicate_items(text, remarks)
        if doc is None:
            raise
        return doc


def _split_data_blocks(text: str) -> list[str]:
    """`data_` の見出しごとに文字列を分ける(最初の見出しより前の行は最初のブロックに付ける)。"""
    starts: list[int] = []
    pos = 0
    in_text_field = False
    for line in text.splitlines(keepends=True):
        if line.startswith(";"):
            in_text_field = not in_text_field
        elif not in_text_field and _DATA_HEADING_RE.match(line) is not None:
            starts.append(pos)
        pos += len(line)
    if len(starts) < 2:
        return [text]
    pieces = [text[a:b] for a, b in zip(starts, [*starts[1:], len(text)], strict=True)]
    pieces[0] = text[: starts[0]] + pieces[0]
    return pieces


def _salvage_blocks(
    text: str, skipped: list[tuple[str, str]], remarks: list[str] | None
) -> gemmi.cif.Document | None:
    """ブロックごとに読んで、読めたブロックだけの文書を返す。飛ばしたブロックは skipped に足す。

    読めるブロックが無いか、ブロックが 1 つだけなら None。FullProf は、磁気の相のブロックに行の無い
    `loop_` と値の無い項目を書く(核の相のブロックは正しい)。1 つのブロックの崩れで全体が読めない
    ことを避ける。
    """
    pieces = _split_data_blocks(text)
    if len(pieces) < 2:
        return None
    good: list[str] = []
    dropped: list[tuple[str, str]] = []
    for piece in pieces:
        try:
            _parse_leniently(piece, None)
        except (ValueError, RuntimeError) as exc:
            m = next(
                (h for h in map(_DATA_HEADING_RE.match, piece.splitlines()) if h is not None), None
            )
            # gemmi の文言の頭の「string:行:桁(位置):」は、分けた文字列の中の位置なので落とす
            reason = re.sub(r"^string:[\d:()]*\s*(in data_\S*:\s*)?", "", str(exc))
            dropped.append((m.group(2) if m is not None else "?", reason))
        else:
            good.append(piece)
    if not good or not dropped:
        return None
    try:
        doc = _parse_leniently("".join(good), remarks)
    except (ValueError, RuntimeError):
        return None
    skipped.extend(dropped)
    return doc


def read_cif_document(
    path: Path,
    skipped: list[tuple[str, str]] | None = None,
    remarks: list[str] | None = None,
) -> gemmi.cif.Document:
    """CIF を gemmi で読む。`data_` 見出しの無いファイル(一部のソフトが書き出す)は見出しを補う。

    そのままでは読めないファイルは、直せる崩れを直して読む(正しい書式のファイルの読み方は変わらない)。

    - ブロックの見出し: 同じ名前、名前の中の空白や引用符(`_rename_duplicate_blocks`)
    - 名前に付いた「?」(`_separate_glued_unknowns`)、値の無い項目と見出しだけの `loop_`
      (`_drop_valueless_items`)、引用符の無い複数の語の値(`_quote_multiword_values`)
    - 同じ項目の重複(`_drop_duplicate_items`。知らせを remarks に足す)

    それでも読めなければ、書式の崩れたブロックを飛ばして残りを読む(`_salvage_blocks`。飛ばした
    ブロックの名前と理由を skipped に足す)。文字コードは `_decode_cif` で判定する。pdCIF の
    粉末データの読み込み(`io.readers.pdcif`)も使う。
    """
    text = _decode_cif(path.read_bytes())
    try:
        return gemmi.cif.read_string(text)
    except (ValueError, RuntimeError) as exc:
        if re.search(r"^\s*data_", text, flags=re.MULTILINE):
            error: Exception = exc
            repaired = _quote_multiword_values(
                _drop_valueless_items(_separate_glued_unknowns(_rename_duplicate_blocks(text)))
            )
            try:
                return _parse_leniently(repaired, remarks)
            except (ValueError, RuntimeError) as exc_repaired:
                if repaired != text:
                    error = exc_repaired
            dropped: list[tuple[str, str]] = []
            doc = _salvage_blocks(repaired, dropped, remarks)
            if doc is not None:
                if skipped is not None:
                    skipped.extend(dropped)
                return doc
            raise ValueError(
                tr("CIF {name} を解釈できません: {error}", name=path.name, error=error)
            ) from error
        try:
            return gemmi.cif.read_string(f"data_{_safe_name(path.stem)}\n{text}")
        except (ValueError, RuntimeError) as exc2:
            raise ValueError(
                tr("CIF {name} を解釈できません: {error}", name=path.name, error=exc2)
            ) from exc2


#: 散乱因子の表(International Tables)がある元素の原子番号の上限(Cf)
_MAX_TABLE_Z = 98


def _known_element(species: str) -> bool:
    el = re.sub(r"[0-9+-]+$", "", species)
    z = gemmi.Element(el).atomic_number
    return 1 <= z <= _MAX_TABLE_Z


#: 元素の英語名(原子番号の順、1 から `_MAX_TABLE_Z` まで)
_ELEMENT_NAMES = (
    "hydrogen helium lithium beryllium boron carbon nitrogen oxygen fluorine neon sodium magnesium"
    " aluminium silicon phosphorus sulfur chlorine argon potassium calcium scandium titanium"
    " vanadium chromium manganese iron cobalt nickel copper zinc gallium germanium arsenic selenium"
    " bromine krypton rubidium strontium yttrium zirconium niobium molybdenum technetium ruthenium"
    " rhodium palladium silver cadmium indium tin antimony tellurium iodine xenon caesium barium"
    " lanthanum cerium praseodymium neodymium promethium samarium europium gadolinium terbium"
    " dysprosium holmium erbium thulium ytterbium lutetium hafnium tantalum tungsten rhenium osmium"
    " iridium platinum gold mercury thallium lead bismuth polonium astatine radon francium radium"
    " actinium thorium protactinium uranium neptunium plutonium americium curium berkelium"
    " californium"
).split()
_NAME_VARIANTS = {"aluminum": "aluminium", "cesium": "caesium", "sulphur": "sulfur"}


def _element_from_name(word: str) -> str:
    """英語の元素名('Silicon' → 'Si')。元素名でなければ空文字。"""
    name = word.lower()
    name = _NAME_VARIANTS.get(name, name)
    if name not in _ELEMENT_NAMES:
        return ""
    return str(gemmi.Element(_ELEMENT_NAMES.index(name) + 1).name)


def _element_from_label(label: str) -> str:
    """ラベルの先頭の元素記号('OAl' → 'O'、'Si12' と 'SI12' → 'Si')。読めなければ空文字。"""
    m = re.match(r"[A-Za-z]+", label.strip())
    if m is None:
        return ""
    word = m.group(0)
    two = word[:2].capitalize()
    # 全部大文字の 2 文字(SI1、CA1)は 2 文字の元素とみなす(元素記号の列が無いときの gemmi と同じ)
    if len(word) >= 2 and (word[1].islower() or len(word) == 2) and _known_element(two):
        return two
    if _known_element(word[0].upper()):
        return word[0].upper()
    return two if len(word) >= 2 and _known_element(two) else ""


def _species_of(site: gemmi.SmallStructure.Site, has_type_symbol: bool, notes: _Notes) -> str:
    """サイトの散乱種を決める。

    _atom_site_type_symbol があればそれを正規化する('Pb2+' など)。
    'La0' のように酸化数 0 を付けた表記や、ラベルしか無い場合は元素記号に落とす。
    元素として読めない type_symbol('NH4'、'H2O'、'Ow' など)は、黙って別の元素(NH4 → ニホニウム、
    H2O → H)にせず、読み替えたら注意を出し、表に無い元素ならエラーにする(レビュー 2026-12-12 CR-7)。
    """
    fname = notes.fname
    sym = site.type_symbol.strip() if has_type_symbol else ""
    if sym and sym not in ("?", ".") and sym.lower() != "x":
        try:
            out = normalize_species(sym)
            if _known_element(out):
                return out
        except ValueError:
            m = re.fullmatch(r"([A-Z][a-z]?)0", sym)
            if m and _known_element(m.group(1)):
                return m.group(1)
        # 英語の元素名('Silicon')ならその元素。gemmi は先頭の 2 文字で読むので、Carbon が Ca、
        # Nitrogen が Ni になる
        el = _element_from_name(sym) or site.element.name
        if el in ("", "X") or not _known_element(el):
            if len(sym) == 2 and sym[1].islower() and _known_element(sym[0]):
                # 'Ow'(水の酸素)のような「元素記号 + 小文字の印 1 文字」は先頭の元素とみなす
                el = sym[0]
            elif sym.isalpha() and len(sym) > 2:
                # 'Unknown' のような語は元素を表していない(先頭の 1 文字で決めると U = ウランに
                # なる)。ラベルの先頭の元素記号を使う。'NH4' のような基の式はここに来ない(エラー)
                el = _element_from_label(site.label)
        if el in ("", "X") or not _known_element(el):
            raise ValueError(
                tr(
                    "CIF {name}: サイト {label!r} の type_symbol {symbol!r} を元素として"
                    "解釈できません。元素記号(イオンなら 'O2-' のように)に直してください。"
                    "NH4 や H2O のような分子・基は、原子ごとのサイトに分けてください",
                    name=fname,
                    label=site.label,
                    symbol=sym,
                )
            )
        notes.warn(
            tr(
                "サイト {label} の type_symbol {symbol!r} は元素記号として読めないので"
                " {element} とみなしました",
                label=site.label,
                symbol=sym,
                element=el,
            )
        )
        return el
    el = site.element.name
    if el in ("", "X"):
        raise ValueError(
            tr(
                "CIF {name}: サイト {label!r} の元素が判別できません"
                "(_atom_site_type_symbol を書いてください)",
                name=fname,
                label=site.label,
            )
        )
    return el


#: magCIF の磁気対称操作のタグ(辞書の版で書き方が違う)
_MAGN_OPERATION_TAGS = (
    "_space_group_symop_magn_operation.xyz",
    "_space_group_symop.magn_operation_xyz",
    "_space_group_symop_magn_operation_xyz",
)
_MAGN_CENTERING_TAGS = (
    "_space_group_symop_magn_centering.xyz",
    "_space_group_symop.magn_centering_xyz",
    "_space_group_symop_magn_centering_xyz",
)
_MAGN_NAME_TAGS = (
    "_space_group_magn.name_BNS",
    "_space_group.magn_name_BNS",
    "_space_group_magn_name_BNS",
)
_MOMENT_LABEL_TAGS = ("_atom_site_moment.label", "_atom_site_moment_label")
_MOMENT_AXIS_TAGS = (
    "_atom_site_moment.crystalaxis_{axis}",
    "_atom_site_moment_crystalaxis_{axis}",
    "_atom_site_moment.crystalaxis_m{axis}",
    "_atom_site_moment_crystalaxis_m{axis}",
)


#: 変調構造(msCIF と、変調のある magCIF)のタグ。新旧の書き方を順に探す
_MODULATION_DIMENSION_TAGS = ("_cell_modulation_dimension", "_cell.modulation_dimension")
_WAVE_VECTOR_TAGS = ("_cell_wave_vector_{axis}", "_cell_wave_vector.{axis}")
_SSG_OPERATION_TAGS = (
    "_space_group_symop_magn_ssg_operation.algebraic",
    "_space_group_symop.magn_ssg_operation_algebraic",
    "_space_group_symop_magn_ssg_operation_algebraic",
    "_space_group_symop_ssg_operation_algebraic",
    "_space_group_symop_ssg.operation_algebraic",
)
_SSG_CENTERING_TAGS = (
    "_space_group_symop_magn_ssg_centering.algebraic",
    "_space_group_symop.magn_ssg_centering_algebraic",
    "_space_group_symop_magn_ssg_centering_algebraic",
)
_SSG_NAME_TAGS = (
    "_space_group_magn.ssg_name",
    "_space_group.magn_ssg_name",
    "_space_group.magn_ssg_name_BNS",
    "_space_group_ssg_name",
    "_space_group_ssg_name_WJJ",
)
_FOURIER_WAVE_ID_TAGS = (
    "_atom_site_Fourier_wave_vector_seq_id",
    "_atom_site_Fourier_wave_vector.seq_id",
)
_FOURIER_WAVE_COEFF_TAGS = (
    "_atom_site_Fourier_wave_vector_q1_coeff",
    "_atom_site_Fourier_wave_vector.q1_coeff",
    "_jana_atom_site_fourier_wave_vector_q1_coeff",
)
_FOURIER_WAVE_AXIS_TAGS = (
    "_atom_site_Fourier_wave_vector_{axis}",
    "_atom_site_Fourier_wave_vector.{axis}",
)
#: 複合結晶(部分構造が 2 つ以上)の印: 部分構造の数と、部分構造ごとの行列 W の表
_SUBSYSTEMS_NUMBER_TAGS = ("_cell_subsystems_number", "_cell_subsystems.number")
_SUBSYSTEM_ROW_TAGS = (
    "_cell_subsystem_code",
    "_cell_subsystem.code",
    "_cell_subsystem_description",
    "_cell_subsystem.description",
    "_cell_subsystem_matrix_W_1_1",
    "_cell_subsystem.matrix_W_1_1",
)
#: サイトの変調の表のタグの頭(変位、モーメント)。このあとに "_" か "." で項目の名前が続く
_DISPLACE_FOURIER = "_atom_site_displace_Fourier"
_MOMENT_FOURIER = "_atom_site_moment_Fourier"
#: 読まない変調(あれば知らせる): 占有率、変位パラメータ、のこぎり波・矩形波
_UNSUPPORTED_MODULATION_TAGS = (
    ("_atom_site_occ_Fourier_atom_site_label", "占有率の変調"),
    ("_atom_site_occ_special_func_atom_site_label", "占有率の矩形波(crenel)"),
    ("_atom_site_U_Fourier_atom_site_label", "変位パラメータの変調"),
    ("_atom_site_displace_special_func_atom_site_label", "変位ののこぎり波"),
)


def _modulated_spacegroup(
    block: gemmi.cif.Block, notes: _Notes
) -> tuple[SpaceGroup, Modulation] | None:
    """変調ベクトルと超空間の対称操作から、基本構造の空間群と変調を作る。

    変調構造でなければ None。複合結晶(部分構造が 2 つ以上ある変調構造)は読まない: 原子の座標と
    変調が部分構造ごとの格子で書かれていて、1 つの格子の変調構造として読むと別の構造になる。
    """
    declared_subsystems = _first_values(block, _SUBSYSTEMS_NUMBER_TAGS)
    n_subsystems = max(
        (_as_int(declared_subsystems[0]) or 0) if declared_subsystems else 0,
        len(_first_values(block, _SUBSYSTEM_ROW_TAGS)),
    )
    if n_subsystems >= 2:
        raise ValueError(
            tr(
                "CIF {name}: 複合結晶(部分構造が {n} 個ある変調構造)は読めません"
                "(原子の座標が部分構造ごとの格子で書かれています)",
                name=notes.fname,
                n=n_subsystems,
            )
        )
    columns = [
        _first_values(block, tuple(t.format(axis=axis) for t in _WAVE_VECTOR_TAGS))
        for axis in "xyz"
    ]
    if not any(columns):
        return None
    dimension = _first_values(block, _MODULATION_DIMENSION_TAGS)
    n_vectors = max(len(c) for c in columns)
    declared = _as_int(dimension[0]) if dimension else None
    if n_vectors != 1 or (declared is not None and declared != 1):
        raise ValueError(
            tr(
                "CIF {name}: 変調ベクトルが {n} 本ある構造は読めません(1 本の変調だけ扱えます)",
                name=notes.fname,
                n=max(n_vectors, declared or 0),
            )
        )
    if any(len(c) != 1 for c in columns):
        raise ValueError(tr("CIF {name}: 変調ベクトルの成分が読めません", name=notes.fname))
    q = np.array([gemmi.cif.as_number(c[0]) for c in columns], dtype=np.float64)
    if not np.all(np.isfinite(q)):
        raise ValueError(tr("CIF {name}: 変調ベクトルの成分が読めません", name=notes.fname))
    operations = _first_values(block, _SSG_OPERATION_TAGS)
    if not operations:
        notes.warn(
            tr(
                "変調ベクトルはありますが、超空間の対称操作"
                "(_space_group_symop_ssg_operation_algebraic など)が書かれていないので、"
                "変調構造としては読みませんでした(基本構造だけを読みました)"
            )
        )
        return None
    centerings = _first_values(block, _SSG_CENTERING_TAGS)
    names = _first_values(block, _SSG_NAME_TAGS)
    name = names[0].strip() if names and names[0].strip() not in ("?", ".") else ""
    try:
        return superspace_group(operations, q, centerings=centerings, name=name)
    except ValueError as exc:
        raise ValueError(tr("CIF {name}: {message}", name=notes.fname, message=exc)) from exc


def _harmonic_numbers(block: gemmi.cif.Block, q: FloatArray) -> dict[str, int]:
    """Fourier の波数ベクトルの番号(_atom_site_Fourier_wave_vector_seq_id)→ 高調波の次数 n。

    波数ベクトルは n q。q1_coeff の列があればそれを、無ければ成分を q と比べて決める。
    成分の列が省かれていれば、その成分は 0 とみなす(JANA2000 は 0 の成分の列を書かないことがある)。
    表が無いファイルでは番号そのものを次数とみなす(呼び出し側)。
    """
    ids = [v.strip() for v in _first_values(block, _FOURIER_WAVE_ID_TAGS)]
    if not ids:
        return {}
    out: dict[str, int] = {}
    coeffs = _first_values(block, _FOURIER_WAVE_COEFF_TAGS)
    if len(coeffs) == len(ids):
        for seq, text in zip(ids, coeffs, strict=True):
            n = _as_int(text)
            if n is not None and n >= 1:
                out[seq] = n
        return out
    comps = [
        _first_values(block, tuple(t.format(axis=axis) for t in _FOURIER_WAVE_AXIS_TAGS))
        for axis in "xyz"
    ]
    if any(comps) and all(len(c) in (0, len(ids)) for c in comps):
        comps = [c if c else ["0"] * len(ids) for c in comps]
        k = int(np.argmax(np.abs(q)))
        for row, seq in enumerate(ids):
            vec = np.array([gemmi.cif.as_number(c[row]) for c in comps], dtype=np.float64)
            if not np.all(np.isfinite(vec)):
                continue
            n = round(float(vec[k] / q[k]))
            if n >= 1 and np.allclose(vec, n * q, atol=1e-4):
                out[seq] = n
    return out


def _first_tag(block: gemmi.cif.Block, tags: tuple[str, ...]) -> str:
    """候補のうち、ブロックにある最初のタグ。どれも無ければ最初の候補(探しても見つからない)。"""
    for tag in tags:
        if len(block.find_values(tag)):
            return tag
    return tags[0]


def _table_cells(table: gemmi.cif.Table) -> list[list[str]]:
    """表の行を、引用符を外した文字列の並びにする。その表に無い列(省略可で探した列)は空文字。"""
    present = [table.has_column(i) for i in range(table.width())]
    return [[row.str(i) if here else "" for i, here in enumerate(present)] for row in table]


def _id_list(ids: list[str], limit: int = 5) -> str:
    """知らせに並べる ID(同じものは 1 回、多ければ先頭だけ)。"""
    unique = list(dict.fromkeys(ids))
    return ", ".join(unique[:limit]) + (", …" if len(unique) > limit else "")


def _fourier_rows(
    block: gemmi.cif.Block, prefix: str, notes: _Notes, what: str
) -> list[tuple[str, str, str, str, str]] | None:
    """サイトの変調の表の行(ラベル、軸、波数の番号、余弦、正弦)を、項と係数を対応づけて返す。

    msCIF / magCIF では、変調の項(…_Fourier: ラベル、軸、波数の番号)と係数(…_Fourier_param:
    余弦、正弦)は別のカテゴリーで、係数の …_Fourier_param_id は項の …_Fourier_id と一致させる
    決まり(msCIF の辞書の _atom_site_displace_Fourier_param_id。International Tables for
    Crystallography G, 4.3 章)。ファイルの書き方は 2 つある。

    - 項と係数を 1 つの loop_ に並べる: 同じ行がそのまま対応する(ID は無くてもよい)。
    - 2 つの loop_ に分ける: ID で対応づける。行の順は意味を持たないので、行の数が同じでも
      行の順では対応づけない。

    対応が決まらないとき(分けてあるのに ID が無い、ID が重複している、片方の表にしか無い、
    同じ行の 2 つの ID が違う)は、その表を全部読まずに知らせる。一部だけ読むと、ファイルのモデル
    とも変調なしとも違うものになるため。表が無ければ空のリスト、読まなかったときは None。
    """

    def tag(item: str, param: bool = False) -> str:
        head = f"{prefix}_param" if param else prefix
        return _first_tag(block, (f"{head}.{item}", f"{head}_{item}"))

    label_tag = tag("atom_site_label")
    if not len(block.find_values(label_tag)):
        return []
    term_tags = [label_tag, tag("axis"), tag("wave_vector_seq_id")]
    param_tags = [tag("cos", param=True), tag("sin", param=True)]
    # "?" を付けたタグは、同じ表にあれば列になり、無くても表は見つかる(gemmi の Block.find)
    term_id, param_id = "?" + tag("id"), "?" + tag("id", param=True)

    def refuse_ids(problems: list[str]) -> None:
        notes.warn(
            tr(
                "{what}の表で、ラベル・軸・波数の番号と係数を結ぶ ID(…Fourier_id と "
                "…Fourier_param_id)が合いません({problems})。このファイルの{what}は"
                "読みませんでした",
                what=what,
                problems="; ".join(problems),
            )
        )

    # Block.find は、全部のタグが同じ loop_ にあるとき(1 行だけなら loop_ なしで並んでいるとき)
    # だけ表を返す。列の長さが同じでも、別の loop_ なら空の表になる
    one = block.find([*term_tags, *param_tags, term_id, param_id])
    if len(one):
        cells = _table_cells(one)
        if one.has_column(5) and one.has_column(6):
            clash = [f"{r[5]} / {r[6]}" for r in cells if r[5].strip() != r[6].strip()]
            if clash:
                refuse_ids([tr("同じ行の 2 つの ID が違う: {ids}", ids=_id_list(clash))])
                return None
        return [(r[0], r[1], r[2], r[3], r[4]) for r in cells]

    terms = block.find([*term_tags, term_id])
    params = block.find([*param_tags, param_id])
    if not len(terms) or not len(params):
        notes.warn(
            tr(
                "{what}の表は、ラベル・軸・波数の番号と、余弦と正弦の係数(…_param_cos、"
                "…_param_sin)がそろったものだけ読めます。このファイルの{what}は読みませんでした",
                what=what,
            )
        )
        return None
    if not (terms.has_column(3) and params.has_column(2)):
        notes.warn(
            tr(
                "{what}の係数が、ラベル・軸・波数の番号とは別の表(loop_)に書かれていますが、"
                "2 つの表の行を結ぶ ID(…Fourier_id と …Fourier_param_id)がありません。"
                "行の順では対応を決められないので、このファイルの{what}は読みませんでした",
                what=what,
            )
        )
        return None
    term_cells, param_cells = _table_cells(terms), _table_cells(params)
    term_ids = [r[3].strip() for r in term_cells]
    param_ids = [r[2].strip() for r in param_cells]
    problems: list[str] = []
    if "" in term_ids or "" in param_ids:
        problems.append(tr("ID が空の行がある"))
    repeated = [i for ids in (term_ids, param_ids) for i, n in Counter(ids).items() if i and n > 1]
    if repeated:
        problems.append(tr("同じ ID が 2 回以上ある: {ids}", ids=_id_list(repeated)))
    term_set, param_set = set(term_ids), set(param_ids)
    no_param = [i for i in term_ids if i and i not in param_set]
    if no_param:
        problems.append(tr("係数の表に無い ID: {ids}", ids=_id_list(no_param)))
    no_term = [i for i in param_ids if i and i not in term_set]
    if no_term:
        problems.append(tr("係数の表にだけある ID: {ids}", ids=_id_list(no_term)))
    if problems:
        refuse_ids(problems)
        return None
    coefficients = {key: (r[0], r[1]) for key, r in zip(param_ids, param_cells, strict=True)}
    return [
        (r[0], r[1], r[2], *coefficients[key]) for key, r in zip(term_ids, term_cells, strict=True)
    ]


def _fourier_table(
    block: gemmi.cif.Block, prefix: str, harmonics: dict[str, int], notes: _Notes, what: str
) -> dict[str, tuple[FloatArray, FloatArray]] | None:
    """サイトの変調の表(ラベル、軸 x/y/z、波数の番号、余弦と正弦の係数)を読む。

    戻り値はラベル → (余弦 (N, 3), 正弦 (N, 3))。変調は Σ_n [cos の係数 cos(2π n x4) +
    sin の係数 sin(2π n x4)]、x4 = q·r(msCIF / magCIF の約束)。項と係数の対応は
    `_fourier_rows`。表はあるが対応が決まらず読まなかったときは None。
    """
    table = _fourier_rows(block, prefix, notes, what)
    if table is None:
        return None
    rows: dict[str, dict[int, tuple[FloatArray, FloatArray]]] = {}
    skipped = False
    for label, axis, seq, c_text, s_text in table:
        k = "xyz".find(axis.strip().lower())
        n = harmonics.get(seq.strip()) if harmonics else _as_int(seq)
        if k < 0 or len(axis.strip()) != 1 or n is None or n < 1:
            skipped = True
            continue
        per_site = rows.setdefault(label.strip(), {})
        c_row, s_row = per_site.setdefault(n, (np.zeros(3), np.zeros(3)))
        c_val, s_val = gemmi.cif.as_number(c_text), gemmi.cif.as_number(s_text)
        c_row[k] = c_val if math.isfinite(c_val) else 0.0
        s_row[k] = s_val if math.isfinite(s_val) else 0.0
    if skipped:
        notes.warn(
            tr(
                "{what}の表に、読めない行がありました(軸は結晶軸の x, y, z、波数は変調ベクトルの"
                "整数倍のものだけ読めます)",
                what=what,
            )
        )
    out: dict[str, tuple[FloatArray, FloatArray]] = {}
    for label, per_site in rows.items():
        n_max = max(per_site)
        c_all, s_all = np.zeros((n_max, 3)), np.zeros((n_max, 3))
        for n, (c_row, s_row) in per_site.items():
            c_all[n - 1], s_all[n - 1] = c_row, s_row
        if np.any(c_all) or np.any(s_all):
            out[label] = (c_all, s_all)
    return out


def _read_modulation_waves(
    block: gemmi.cif.Block, sites: list[AtomSite], modulation: Modulation, notes: _Notes
) -> None:
    """サイトの変位の変調とモーメントの変調(Fourier 係数)を読んでサイトに入れる。"""
    harmonics = _harmonic_numbers(block, modulation.q)
    by_label = {s.label: s for s in sites}
    read_displace = _fourier_table(block, _DISPLACE_FOURIER, harmonics, notes, tr("位置の変調"))
    read_moment = _fourier_table(block, _MOMENT_FOURIER, harmonics, notes, tr("モーメントの変調"))
    # None は「表はあるが読まなかった」(理由は知らせてある)
    refused = read_displace is None or read_moment is None
    displace, moment = read_displace or {}, read_moment or {}
    newly_magnetic: list[AtomSite] = []
    for table, magnetic in ((displace, False), (moment, True)):
        for label, (c_all, s_all) in table.items():
            site = by_label.get(label)
            if site is None:
                notes.warn(tr("変調の表のサイト {label} が原子の表にありません", label=label))
                continue
            if magnetic:
                site.moment_cos, site.moment_sin = c_all, s_all
                if site.moment is None:
                    site.moment = np.zeros(3)
                    newly_magnetic.append(site)
            else:
                site.displacement_cos, site.displacement_sin = c_all, s_all
    if newly_magnetic:
        _choose_magnetic_forms(newly_magnetic, notes)
    for tag, what in _UNSUPPORTED_MODULATION_TAGS:
        if _first_values(block, (tag, tag.replace("_atom_site_label", ".atom_site_label"))):
            notes.warn(tr("{what}は読みません(位置とモーメントの変調だけ読みます)", what=tr(what)))
    modulation.max_order = max(
        1, max((len(c) for c, _ in [*displace.values(), *moment.values()]), default=1)
    )
    if not displace and not moment and not refused:
        notes.warn(
            tr("変調ベクトルと超空間の対称操作はありますが、変調の表(Fourier 係数)がありません")
        )


def _first_values(block: gemmi.cif.Block, tags: tuple[str, ...]) -> list[str]:
    for tag in tags:
        values = [gemmi.cif.as_string(v) for v in block.find_values(tag)]
        if values:
            return values
    return []


def _magnetic_spacegroup(block: gemmi.cif.Block, notes: _Notes) -> SpaceGroup | None:
    """magCIF の磁気対称操作から磁気空間群を作る。磁気対称操作が無ければ None。"""
    operations = _first_values(block, _MAGN_OPERATION_TAGS)
    if not operations:
        return None
    centerings = _first_values(block, _MAGN_CENTERING_TAGS)
    names = _first_values(block, _MAGN_NAME_TAGS)
    name = names[0].strip() if names and names[0].strip() not in ("?", ".") else ""
    try:
        return SpaceGroup.from_magnetic_symops(operations, centerings, name=name)
    except ValueError as exc:
        raise ValueError(tr("CIF {name}: {message}", name=notes.fname, message=exc)) from exc


def _read_moments(block: gemmi.cif.Block, sites: list[AtomSite], notes: _Notes) -> None:
    """magCIF の磁気モーメント(結晶軸の向きの成分 [μB])をサイトに入れる。"""
    from kaisetsu.scattering.magnetic import resolve_magnetic_ion

    labels = _first_values(block, _MOMENT_LABEL_TAGS)
    if not labels:
        notes.warn(tr("磁気対称操作はありますが、磁気モーメントの表がありません"))
        return
    columns: list[list[str]] = []
    for axis in "xyz":
        tags = tuple(t.format(axis=axis) for t in _MOMENT_AXIS_TAGS)
        values = _first_values(block, tags)
        if len(values) != len(labels):
            notes.warn(
                tr(
                    "磁気モーメントは結晶軸の向きの成分(_atom_site_moment.crystalaxis_x, y, z)で"
                    "書かれたものだけ読めます。このファイルのモーメントは読みませんでした"
                )
            )
            return
        columns.append(values)
    by_label = {s.label: s for s in sites}
    magnetic: list[AtomSite] = []
    for k, label in enumerate(labels):
        site = by_label.get(label)
        if site is None:
            notes.warn(tr("磁気モーメントの表のサイト {label} が原子の表にありません", label=label))
            continue
        moment = np.array([gemmi.cif.as_number(col[k]) for col in columns], dtype=np.float64)
        if not np.all(np.isfinite(moment)):
            notes.warn(tr("サイト {label} の磁気モーメントが数値ではありません", label=label))
            continue
        if not np.any(moment) and resolve_magnetic_ion(site.species) is None:
            # 全部の原子をモーメント 0 で並べるファイルがある。磁気形状因子の無い元素(O など)の
            # 0 は非磁性の意味なので、磁性サイトにしない
            continue
        site.moment = moment
        magnetic.append(site)
    _choose_magnetic_forms(magnetic, notes)


def _choose_magnetic_forms(sites: list[AtomSite], notes: _Notes) -> None:
    """モーメントのあるサイトの、磁気形状因子のイオンとランデの g 因子の既定値を決める。

    CIF の元素記号に価数が無い('Mn')か、その価数の係数が表に無いときは、表にあるイオンから選んで
    知らせる(磁気形状因子は価数で変わり、モーメントの大きさに効く)。希土類は g をフント則の
    基底状態の値にする。同じ知らせは、サイトをまとめて 1 回にする(磁気原子を全部並べた P1 の
    magCIF では、同じ元素のサイトが何十もある)。
    """
    # 散乱の表は結晶のモジュールを読むので、ここで読み込む(循環を避ける)
    from kaisetsu.scattering.magnetic import default_lande_g, parse_ion, resolve_magnetic_ion

    missing: dict[str, list[str]] = {}
    chosen: dict[str, list[str]] = {}
    with_g: dict[tuple[str, float], list[str]] = {}
    for site in sites:
        ion = resolve_magnetic_ion(site.species)
        if ion is None:
            missing.setdefault(site.species, []).append(site.label)
            continue
        parsed = parse_ion(site.species)
        if parsed is None or parsed[1] is None or ion != site.species:
            site.magnetic_form = ion
            chosen.setdefault(ion, []).append(site.label)
        g = default_lande_g(ion)
        if abs(g - 2.0) > 1e-9:
            site.lande_g = g
            with_g.setdefault((ion, g), []).append(site.label)

    def names(labels: list[str]) -> str:
        if len(labels) <= 4:
            return ", ".join(labels)
        return tr("{first} など {n} サイト", first=labels[0], n=len(labels))

    for species, labels in missing.items():
        notes.warn(
            tr(
                "{label}: {species} の磁気形状因子の係数がありません(このままでは磁気散乱を"
                "計算できません)",
                label=names(labels),
                species=species,
            )
        )
    for ion, labels in chosen.items():
        notes.warn(
            tr(
                "{label}: 磁気形状因子は {ion} のものを使います(価数が違うときは、"
                "データ → 磁気形状因子の設定 で選び直してください)",
                label=names(labels),
                ion=ion,
            )
        )
    for (ion, g), labels in with_g.items():
        notes.warn(
            tr(
                "{label}: ランデの g 因子を {g:.4f}({ion} の基底状態の値)にしました",
                label=names(labels),
                g=g,
                ion=ion,
            )
        )


def _resolve_spacegroup(
    st: gemmi.SmallStructure,
    lattice: Lattice,
    sites: list[AtomSite],
    cif_mults: list[int | None],
    notes: _Notes,
    formula: dict[str, float] | None = None,
) -> SpaceGroup:
    """CIF の空間群情報を解釈する。対称操作 → H-M 記号 → Hall 記号 → 国際番号の順。

    原点選択が 2 つある群で原点が書かれていなければ、両方の設定を候補にして
    `_choose_origin` で決める(レビュー 2026-10-17 物理 #3)。
    """
    if st.symops:
        try:
            return SpaceGroup.from_symops(st.symops)
        except (ValueError, RuntimeError) as exc:
            named = st.spacegroup_hm.strip() or st.spacegroup_hall.strip() or st.spacegroup_number
            if not named:
                raise ValueError(
                    tr(
                        "CIF {name}: 対称操作を解釈できません: {error}",
                        name=notes.fname,
                        error=exc,
                    )
                ) from exc
            notes.warn(
                tr(
                    "対称操作を解釈できないので({error})、空間群の記号・番号を使います",
                    error=exc,
                )
            )
    candidates = _spacegroup_candidates(st, notes)
    if len(candidates) == 1:
        return SpaceGroup.from_gemmi(candidates[0])
    return _choose_origin(candidates, lattice, sites, cif_mults, notes, formula or {})


def _spacegroup_candidates(st: gemmi.SmallStructure, notes: _Notes) -> list[gemmi.SpaceGroup]:
    """CIF の記号・番号から候補の設定を返す(原点が曖昧なときは 2 つ)。"""
    cell = st.cell
    hm = st.spacegroup_hm.strip()
    hall = st.spacegroup_hall.strip()
    number = int(st.spacegroup_number) if st.spacegroup_number else 0
    if hm:
        sg, explicit = _find_by_hm(hm, cell.alpha, cell.gamma)
        if sg is not None:
            if explicit or sg.number not in ORIGIN_CHOICE_NUMBERS:
                return [sg]
            return _origin_settings(sg)
        if not hall and not number:
            raise ValueError(
                tr(
                    "CIF {name}: 空間群記号を解釈できません: {symbol!r}。"
                    "例: 'P n m a', 'Fd-3m', 'P 63/m m c', 'R -3 c:H', 'F d -3 m:2'",
                    name=notes.fname,
                    symbol=hm,
                )
            )
        notes.warn(
            tr("空間群記号 {symbol!r} を解釈できないので Hall 記号か番号を使います", symbol=hm)
        )
    # gemmi の型スタブは None を返さないことになっているが、見つからなければ None
    found: gemmi.SpaceGroup | None
    if hall:
        try:
            ops = gemmi.symops_from_hall(hall)
        except (ValueError, RuntimeError) as exc:
            if not number:
                raise ValueError(
                    tr(
                        "CIF {name}: Hall 記号を解釈できません: {symbol!r}",
                        name=notes.fname,
                        symbol=hall,
                    )
                ) from exc
        else:
            found = gemmi.find_spacegroup_by_ops(ops)
            if found is not None:
                return [found]  # Hall 記号は原点・設定まで決まる
    if number:
        found = gemmi.find_spacegroup_by_number(number)
        if found is None:
            raise ValueError(
                tr(
                    "CIF {name}: 空間群番号は 1〜230 で指定してください: {number}",
                    name=notes.fname,
                    number=number,
                )
            )
        if number in ORIGIN_CHOICE_NUMBERS:
            return _origin_settings(found)
        # 三方晶の R 格子は格子定数から六方軸か菱面体軸かを決める
        by_cell = _find_by_name(found.hm, cell.alpha, cell.gamma)
        return [by_cell if by_cell is not None else found]
    # 対称性が何も書かれていない CIF(計算の出力、スーパーセルの書き出しに多い)は P 1 として読む
    notes.warn(tr("空間群の情報(対称操作・H-M 記号・番号)が無いので、P 1 とみなしました"))
    return [gemmi.SpaceGroup("P 1")]


def _find_by_hm(hm: str, alpha: float, gamma: float) -> tuple[gemmi.SpaceGroup | None, bool]:
    """H-M 記号を gemmi で引く。戻り値の 2 つ目は原点・軸の設定が明示されていたか。

    'F d -3 m:2' や 'R -3 c:H' のほか、ICSD 流の 'F d -3 m Z'(原点選択 2)、
    'F d -3 m S'(原点選択 1)、'R -3 c H' / 'R -3 c R' も受け付ける。
    """
    sg = _find_by_name(hm, alpha, gamma)
    if sg is not None:
        return sg, ":" in hm
    tokens = hm.split()
    if len(tokens) >= 2 and tokens[-1] in _ICSD_SETTING_SUFFIX:
        base = " ".join(tokens[:-1])
        ext = _ICSD_SETTING_SUFFIX[tokens[-1]]
        with_ext = _find_by_name(f"{base}:{ext}", alpha, gamma)
        if with_ext is not None:
            return with_ext, True
        without = _find_by_name(base, alpha, gamma)
        if without is not None:
            return without, False
    return None, False


def _find_by_name(name: str, alpha: float, gamma: float) -> gemmi.SpaceGroup | None:
    """gemmi の find_spacegroup_by_name(型スタブは None を返さないことになっているが返る)。"""
    found: gemmi.SpaceGroup | None = gemmi.find_spacegroup_by_name(name, alpha, gamma)
    return found


def _origin_settings(sg: gemmi.SpaceGroup) -> list[gemmi.SpaceGroup]:
    """同じ H-M 記号の原点選択 1 と 2 の設定を、既定の設定を先頭にして返す。"""
    found = [
        s
        for s in gemmi.spacegroup_table()
        if s.number == sg.number and s.hm == sg.hm and s.ext in ("1", "2")
    ]
    if len(found) < 2:
        return [sg]
    found.sort(key=lambda s: s.ext != DEFAULT_ORIGIN_CHOICE)
    return found


def _formula_counts(text: str) -> dict[str, float]:
    """_chemical_formula_sum("Cu2 O"、"Ca W O4"、"C6 H12 O6")を元素 → 数にする。読めなければ空。"""
    out: dict[str, float] = {}
    for tok in text.replace("'", " ").split():
        el = tok.rstrip("0123456789.")
        num = tok[len(el) :]
        if not el or not el[0].isupper() or not el.isalpha():
            return {}
        try:
            out[el] = out.get(el, 0.0) + (float(num) if num else 1.0)
        except ValueError:
            return {}
    return out


def _looks_like_id(name: str) -> bool:
    """ブロック名がデータベースの番号らしいか(半分以上が数字。"1000055"、"12345-ICSD")。"""
    return len(name) >= 4 and 2 * sum(ch.isdigit() for ch in name) >= len(name)


def _formula_name(formula: dict[str, float]) -> str:
    """組成(元素 → 数)から相の名前にする式を作る("B6 La" → "LaB6"、"O4 Pb S" → "PbSO4")。

    CIF の _chemical_formula_sum は Hill の順(C、H、あとはアルファベット順)なので、無機物では
    見慣れない並びになる。金属 → ほかの非金属 → 酸素 → ハロゲンの順に並べ直す(同じ組の中は
    元の順)。C と H の両方がある式(有機物)は Hill の順のままにする。名前に使うだけで、
    計算には使わない。
    """

    def text(el: str) -> str:
        n = formula[el]
        if abs(n - 1.0) < 1e-9:
            return el
        return f"{el}{n:g}"

    elements = list(formula)
    if not ("C" in formula and "H" in formula):

        def rank(el: str) -> int:
            if el in ("F", "Cl", "Br", "I"):
                return 3
            if el == "O":
                return 2
            try:
                return 0 if gemmi.Element(el).is_metal else 1
            except Exception:
                return 1

        elements.sort(key=rank)  # 安定な並べ替え(同じ組の中は元の順)
    return "".join(text(el) for el in elements)


def _cell_counts(sg: SpaceGroup, lattice: Lattice, sites: list[AtomSite]) -> dict[str, float]:
    """単位胞の元素ごとの原子数(多重度 × 占有率)。"""
    out: dict[str, float] = {}
    for s in sites:
        el = re.sub(r"[0-9+-]+$", "", s.species)
        out[el] = out.get(el, 0.0) + sg.multiplicity(s.position, lattice=lattice) * s.occupancy
    return out


def _matches_formula(counts: dict[str, float], formula: dict[str, float]) -> bool:
    if set(counts) != set(formula) or not counts:
        return False
    a = sum(counts.values())
    b = sum(formula.values())
    return all(abs(counts[k] / a - formula[k] / b) < 0.02 for k in formula)


def _charge_balance(sg: SpaceGroup, lattice: Lattice, sites: list[AtomSite]) -> float | None:
    """単位胞の電荷の和 / 電荷の絶対値の和(全サイトに電荷が書かれていなければ None)。"""
    total = 0.0
    scale = 0.0
    for s in sites:
        q = s.charge
        if q == 0:
            return None
        n = sg.multiplicity(s.position, lattice=lattice) * s.occupancy
        total += n * q
        scale += n * abs(q)
    return total / scale if scale > 0 else None


def _choose_origin(
    candidates: list[gemmi.SpaceGroup],
    lattice: Lattice,
    sites: list[AtomSite],
    cif_mults: list[int | None],
    notes: _Notes,
    formula: dict[str, float] | None = None,
) -> SpaceGroup:
    """原点選択が書かれていない CIF で、座標に合う設定を選ぶ。

    1. CIF にサイト多重度があれば、計算した多重度が一致するサイトの数が多い設定。
    2. 組成式(_chemical_formula_sum)の比に単位胞の原子数が合う設定がただ 1 つならそれ。
    3. 全サイトにイオンの電荷が書かれていれば、単位胞の電荷が釣り合う設定がただ 1 つならそれ。
       (2, 3 は Cu2O・Ag2O のように、原点を取り違えると陽イオンと陰イオンのサイトが入れ替わる
       だけで距離が同じになる場合のため。レビュー 2026-12-12 CR-11)
    4. 最短原子間距離が長い設定(差がはっきりしているとき)。間違った原点では原子が本来とは
       別のサイトに乗り、近すぎる原子対ができることが多い。
    5. それでも決まらなければ、単位胞の原子数が少ない設定(正しい原点では特殊位置に乗っていた
       原子が、間違った原点では一般位置になって数が増える: 灰重石、β-クリストバライト、Fddd)。
    6. 原子数も同じなら既定(原点選択 2)。
    """
    groups = [SpaceGroup.from_gemmi(c) for c in candidates]
    names = [c.xhm() for c in candidates]
    known = [m for m in cif_mults if m is not None]
    if known and len(cif_mults) == len(sites):
        scores: list[int] = []
        for sg in groups:
            n = 0
            for s, cm in zip(sites, cif_mults, strict=True):
                if cm is not None and sg.multiplicity(s.position, lattice=lattice) == cm:
                    n += 1
            scores.append(n)
        best = max(scores)
        if scores.count(best) == 1 and best > 0:
            k = scores.index(best)
            notes.warn(
                tr(
                    "空間群の原点選択が書かれていないので、CIF のサイト多重度に合う設定 "
                    "{setting!r} を使います({matched}/{total} サイトが一致)",
                    setting=names[k],
                    matched=best,
                    total=len(known),
                )
            )
            return groups[k]
    counts = [_cell_counts(sg, lattice, sites) for sg in groups]
    if formula:
        ok = [i for i, c in enumerate(counts) if _matches_formula(c, formula)]
        if len(ok) == 1:
            notes.warn(
                tr(
                    "空間群の原点選択が書かれていないので、組成式に単位胞の原子数が合う設定 "
                    "{setting!r} を使います",
                    setting=names[ok[0]],
                )
            )
            return groups[ok[0]]
    balance = [_charge_balance(sg, lattice, sites) for sg in groups]
    if all(b is not None for b in balance):
        ok = [i for i, b in enumerate(balance) if b is not None and abs(b) < 0.01]
        if len(ok) == 1:
            notes.warn(
                tr(
                    "空間群の原点選択が書かれていないので、単位胞の電荷が釣り合う設定 "
                    "{setting!r} を使います",
                    setting=names[ok[0]],
                )
            )
            return groups[ok[0]]
    dists = [_shortest_distance(lattice, sg, sites) for sg in groups]
    order = sorted(range(len(groups)), key=lambda i: -dists[i])
    k0, k1 = order[0], order[1]
    totals = [sum(c.values()) for c in counts]
    fewest = min(range(len(groups)), key=lambda i: totals[i])
    if dists[k1] > 0 and dists[k0] / dists[k1] >= _DISTANCE_DECISION_RATIO:
        k = k0
        reason = tr(
            "最短原子間距離が {distance:.2f} Å({other} では {other_distance:.2f} Å)なので"
            "設定 {setting!r} を使います",
            distance=dists[k0],
            other=names[k1],
            other_distance=dists[k1],
            setting=names[k],
        )
    elif sorted(totals)[0] < sorted(totals)[1] - 1e-6:
        k = fewest
        reason = tr(
            "単位胞の原子数が少ない(特殊位置に乗る)設定 {setting!r} を使います(原子数 {counts})",
            setting=names[k],
            counts=tr("、").join(
                tr("{setting} で {count:g}", setting=n, count=v)
                for n, v in zip(names, totals, strict=True)
            ),
        )
    else:
        k = 0
        reason = tr(
            "既定の設定 {setting!r} を使います(最短原子間距離は {distances})",
            setting=names[k],
            distances=tr("、").join(
                tr("{setting} で {distance:.2f} Å", setting=n, distance=d)
                for n, d in zip(names, dists, strict=True)
            ),
        )
    notes.warn(
        tr(
            "空間群の原点選択が書かれていません。{reason}。"
            "違っていれば記号に ':1' / ':2' を付けるか対称操作を書いてください",
            reason=reason,
        )
    )
    return groups[k]


def _shortest_distance(lattice: Lattice, sg: SpaceGroup, sites: list[AtomSite]) -> float:
    """単位胞内の全原子の最短距離 [Å]。同じ座標に置かれた混合サイトどうしは除く。"""
    g = lattice.metric_tensor
    images = [sg.equivalent_positions(s.position, lattice=lattice)[0] for s in sites]
    best = math.inf
    for i, pi in enumerate(images):
        for j in range(i, len(images)):
            pj = images[j]
            d = pi[:, None, :] - pj[None, :, :]
            d -= np.round(d)
            dist2 = np.einsum("abk,kl,abl->ab", d, g, d)
            if i == j:
                dist2[np.diag_indices(len(pi))] = np.inf
            elif float(dist2.min()) < 1e-6:
                continue  # 混合サイト(同じ座標に別の種)
            best = min(best, float(dist2.min()))
    return math.sqrt(best) if math.isfinite(best) else math.inf


def _check_multiplicities(
    spacegroup: SpaceGroup,
    lattice: Lattice,
    sites: list[AtomSite],
    cif_mults: list[int | None],
    notes: _Notes,
) -> None:
    """CIF の多重度と計算した多重度を照合する。

    合わないとき、SNAP_TOL [Å] 以内の特殊位置に乗せ直して合うなら乗せ直して警告する
    (2 桁に丸めた 0.33 など)。それでも合わなければ原点・設定・座標の確認を促す。
    """
    if len(cif_mults) != len(sites):
        return
    given = [(s, cm) for s, cm in zip(sites, cif_mults, strict=True) if cm is not None]
    n_general = spacegroup.multiplicity(np.array([0.1234, 0.2345, 0.3456]), lattice=lattice)

    def explained_as_multiplicity(s: AtomSite, cm: int) -> bool:
        if spacegroup.multiplicity(s.position, lattice=lattice) == cm:
            return True
        xs = spacegroup.symmetrized_position(s.position, SNAP_TOL, lattice=lattice)
        return spacegroup.multiplicity(xs, lattice=lattice) == cm

    if (
        given
        and all(
            cm * spacegroup.multiplicity(s.position, lattice=lattice) == n_general
            for s, cm in given
        )
        and not all(explained_as_multiplicity(s, cm) for s, cm in given)
    ):
        # SHELXL-97 などは _atom_site_symmetry_multiplicity にサイト対称の位数(一般位置で 1)を
        # 書く。全サイトで「位数 × 多重度 = 一般位置の多重度」で、多重度としては(特殊位置に
        # 乗せ直しても)合わないサイトがあれば位数の列とみなし、照合も乗せ直しもしない(以前は
        # 全サイトに「多重度が合いません」と出ていた。レビュー 2026-12-12 CR-5)
        return
    for s, cm in zip(sites, cif_mults, strict=True):
        if cm is None:
            continue
        m = spacegroup.multiplicity(s.position, lattice=lattice)
        if m == cm:
            continue
        xs = spacegroup.symmetrized_position(s.position, SNAP_TOL, lattice=lattice)
        moved = float(lattice.distance(s.position, xs))
        if moved > 1e-9 and spacegroup.multiplicity(xs, lattice=lattice) == cm:
            notes.warn(
                tr(
                    "サイト {label} の座標 {position} は特殊位置から {moved:.3f} Å "
                    "ずれていた(多重度 {multiplicity})ので、CIF の多重度 {cif_multiplicity} に"
                    "合う {snapped} に乗せ直しました",
                    label=s.label,
                    position=_fmt_xyz(s.position),
                    moved=moved,
                    multiplicity=m,
                    cif_multiplicity=cm,
                    snapped=_fmt_xyz(xs),
                )
            )
            s.position[:] = xs
            continue
        notes.warn(
            tr(
                "サイト {label} の多重度が CIF の {cif_multiplicity} と合いません"
                "(計算では {multiplicity})。空間群の原点選択・設定か座標を確認してください",
                label=s.label,
                cif_multiplicity=cm,
                multiplicity=m,
            )
        )


def _check_overlapping_images(structure: Structure, notes: _Notes) -> None:
    """対称等価な像どうしが近すぎるサイト(特殊位置からのずれ)を警告する。"""
    dists = structure.min_image_distances()
    mults = structure.multiplicities()
    for s, d, m in zip(structure.sites, dists, mults, strict=True):
        if d < OVERLAP_WARN_DISTANCE:
            notes.warn(
                tr(
                    "サイト {label} {position} の対称等価な像どうしが {distance:.3f} Å しか"
                    "離れていません(多重度 {multiplicity})。特殊位置から僅かにずれた座標"
                    "(桁落ち)か、空間群・原点の取り違えの可能性があります",
                    label=s.label,
                    position=_fmt_xyz(s.position),
                    distance=d,
                    multiplicity=m,
                )
            )


#: 同じ位置のサイトの占有率の合計がこれを超えたら、重なりとして扱う(丸めの分を見込む)
_OVERLAP_OCCUPANCY_LIMIT = 1.05
#: 対称操作で重なるサイトとみなす距離 [Å]
_DUPLICATE_SITE_DISTANCE = 0.05
#: 対称操作で重なるサイトを探す、サイトの数の上限
_DUPLICATE_CHECK_MAX_SITES = 3000


def _merge_duplicated_sites(
    spacegroup: SpaceGroup, lattice: Lattice, sites: list[AtomSite], notes: _Notes
) -> list[AtomSite]:
    """対称操作で互いに重なる同じ散乱種のサイトを 1 つにまとめる(まとめたら知らせる)。

    単位胞の原子を全部並べた表に、P 1 でない空間群の対称操作が付いた CIF がある(構造を描くソフトで
    保存し直したファイル、計算の出力に多い)。そのまま対称操作を掛けると、同じ原子が 2 倍・4 倍に
    なる。P 1 でも、単位胞の境界の原子を両側に書いたファイル(x = 0.03 と 1.03)は同じ原子が 2 回に
    なる。同じ位置で占有率の合計が 1 を超えることは無いので、後から出てくる重なったサイトを外す。
    磁気モーメントのあるサイトと、散乱種の違うサイトはまとめない(後者は `_check_overlapping_sites`
    が知らせる)。
    """
    if not 2 <= len(sites) <= _DUPLICATE_CHECK_MAX_SITES:
        return sites
    g = lattice.metric_tensor
    limit2 = _DUPLICATE_SITE_DISTANCE**2
    kept: list[AtomSite] = []
    # 散乱種ごとに、残したサイト(モーメントの無いもの)の像の位置と、その像の持ち主(kept の添字)
    image_blocks: dict[str, list[FloatArray]] = {}
    owner_blocks: dict[str, list[IntArray]] = {}
    merged: list[tuple[str, str]] = []
    for site in sites:
        duplicate_of: AtomSite | None = None
        blocks = image_blocks.get(site.species)
        if site.moment is None and blocks:
            d = np.concatenate(blocks) - site.position
            d -= np.round(d)
            close = np.einsum("ij,jk,ik->i", d, g, d) < limit2
            for k in np.unique(np.concatenate(owner_blocks[site.species])[close]):
                other = kept[int(k)]
                if other.occupancy + site.occupancy > _OVERLAP_OCCUPANCY_LIMIT:
                    duplicate_of = other
                    break
        if duplicate_of is not None:
            merged.append((site.label, duplicate_of.label))
            continue
        kept.append(site)
        if site.moment is None:
            pos = spacegroup.equivalent_positions(site.position, lattice=lattice)[0]
            image_blocks.setdefault(site.species, []).append(pos)
            owner_blocks.setdefault(site.species, []).append(
                np.full(len(pos), len(kept) - 1, dtype=np.int64)
            )
    if merged:
        shown = ", ".join(f"{a} (= {b})" for a, b in merged[:6])
        notes.warn(
            tr(
                "対称操作や格子の並進で互いに重なるサイトが別々に書かれていたので、{n} 個を外して "
                "1 つにまとめました: {sites}。同じ原子が 2 回以上書かれたファイルです"
                "(単位胞の原子を全部並べた表に空間群の対称操作が付いている、境界の原子を両側に"
                "書いている、など)",
                n=len(merged),
                sites=shown + (", …" if len(merged) > 6 else ""),
            )
        )
    return kept


#: 違うサイトの重なりを調べる、単位胞の中の原子の数の上限(これより多い構造は調べない)
_OVERLAP_CHECK_MAX_ATOMS = 4000


def _check_overlapping_sites(structure: Structure, notes: _Notes) -> None:
    """違うサイトが同じ位置を占めていて、占有率の合計が 1 を超える組を知らせる。

    対称操作で互いに重なる原子を別のサイトとして 2 回書いた CIF(手で作ったファイルにある)は、
    その原子が 2 倍あるものとして計算される。混合サイト(合計が 1 以下)は対象外。変調構造は、矩形波で
    分けたサイトが重なるので調べない。
    """
    ex = structure.expand()
    n = len(ex)
    if structure.modulation is not None or not 2 <= n <= _OVERLAP_CHECK_MAX_ATOMS:
        return
    g = structure.lattice.metric_tensor
    limit2 = OVERLAP_WARN_DISTANCE**2
    closest: dict[tuple[int, int], float] = {}
    for a in range(n - 1):
        d = ex.positions[a + 1 :] - ex.positions[a]
        d -= np.round(d)
        dist2 = np.einsum("ij,jk,ik->i", d, g, d)
        for b in np.nonzero(dist2 < limit2)[0]:
            i, j = int(ex.site_index[a]), int(ex.site_index[a + 1 + int(b)])
            if i != j:
                key = (min(i, j), max(i, j))
                closest[key] = min(closest.get(key, math.inf), math.sqrt(float(dist2[b])))
    sites = structure.sites
    pairs = [
        (i, j, dist)
        for (i, j), dist in sorted(closest.items())
        if sites[i].occupancy + sites[j].occupancy > _OVERLAP_OCCUPANCY_LIMIT
    ]
    for i, j, dist in pairs[:5]:
        notes.warn(
            tr(
                "サイト {a} と {b} が同じ位置にあり({distance:.2f} Å)、占有率の合計が "
                "{total:.2f} です。対称操作で重なる原子を 2 回書いていないか、"
                "占有率を確認してください",
                a=sites[i].label,
                b=sites[j].label,
                distance=dist,
                total=sites[i].occupancy + sites[j].occupancy,
            )
        )
    if len(pairs) > 5:
        notes.warn(tr("同じ位置にあるサイトの組は、ほかに {n} 組あります", n=len(pairs) - 5))


def _fmt_xyz(xyz: np.ndarray) -> str:
    return "(" + ", ".join(f"{v:.5f}" for v in xyz) + ")"


def write_structure(structure: Structure, path: str | Path) -> None:
    """結晶構造を簡易な CIF に書き出す(対称操作・原子・ADP を含む)。

    磁気モーメントのある構造は magCIF の形(磁気対称操作と時間反転、モーメントの表)で書く。
    変調構造は超空間の対称操作と Fourier 係数の表を付けて書く(msCIF、磁気なら magCIF のタグ)。
    """
    if structure.modulation is not None:
        _write_modulated_structure(structure, path)
        return
    if structure.is_magnetic or structure.spacegroup.has_time_reversal:
        _write_magnetic_structure(structure, path)
        return
    lat = structure.lattice
    sg = structure.spacegroup
    # 引用符や空白を含む名前(相、サイト)も正しい CIF になるように gemmi で引用する(CR-10)
    q = gemmi.cif.quote
    lines = [
        f"data_{_safe_name(structure.name).strip('_') or 'phase'}",
        f"_pd_phase_name {q(structure.name or 'phase')}",
        f"_cell_length_a {lat.a:.6f}",
        f"_cell_length_b {lat.b:.6f}",
        f"_cell_length_c {lat.c:.6f}",
        f"_cell_angle_alpha {lat.alpha:.5f}",
        f"_cell_angle_beta {lat.beta:.5f}",
        f"_cell_angle_gamma {lat.gamma:.5f}",
        f"_cell_volume {lat.volume:.4f}",
        f"_space_group_IT_number {sg.number}",
        f"_space_group_name_H-M_alt '{sg.hm}'",
        "loop_",
        "_space_group_symop_id",
        "_space_group_symop_operation_xyz",
    ]
    for i, op in enumerate(sg.operations, start=1):
        lines.append(f"{i} '{op.triplet}'")
    lines += [
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_adp_type",
        "_atom_site_U_iso_or_equiv",
        "_atom_site_symmetry_multiplicity",
    ]
    mults = structure.multiplicities()
    for s, m in zip(structure.sites, mults, strict=True):
        x, y, z = s.position
        adp = "Uani" if s.is_anisotropic else "Uiso"
        u = _u_equiv(s, structure.lattice) if s.is_anisotropic else s.u_iso
        lines.append(
            f"{q(s.label)} {s.species} {x:.6f} {y:.6f} {z:.6f} {s.occupancy:.4f} {adp} {u:.5f} {m}"
        )
    aniso_sites = [s for s in structure.sites if s.is_anisotropic]
    if aniso_sites:
        lines += [
            "loop_",
            "_atom_site_aniso_label",
            "_atom_site_aniso_U_11",
            "_atom_site_aniso_U_22",
            "_atom_site_aniso_U_33",
            "_atom_site_aniso_U_12",
            "_atom_site_aniso_U_13",
            "_atom_site_aniso_U_23",
        ]
        for s in aniso_sites:
            assert s.u_aniso is not None
            lines.append(q(s.label) + " " + " ".join(f"{v:.5f}" for v in s.u_aniso))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_magnetic_structure(structure: Structure, path: str | Path) -> None:
    """磁気構造を magCIF に書く(磁気の単位胞、時間反転つきの全操作、モーメント)。"""
    lat = structure.lattice
    sg = structure.spacegroup
    q = gemmi.cif.quote
    lines = [
        f"data_{_safe_name(structure.name).strip('_') or 'phase'}",
        f"_pd_phase_name {q(structure.name or 'phase')}",
    ]
    if sg.magnetic_name:
        lines.append(f"_space_group_magn.name_BNS {q(sg.magnetic_name)}")
    lines += [
        f"_cell_length_a {lat.a:.6f}",
        f"_cell_length_b {lat.b:.6f}",
        f"_cell_length_c {lat.c:.6f}",
        f"_cell_angle_alpha {lat.alpha:.5f}",
        f"_cell_angle_beta {lat.beta:.5f}",
        f"_cell_angle_gamma {lat.gamma:.5f}",
        f"_cell_volume {lat.volume:.4f}",
        "loop_",
        "_space_group_symop_magn_operation.id",
        "_space_group_symop_magn_operation.xyz",
    ]
    lines += [
        f"{i} {op.triplet},{op.time_reversal:+d}" for i, op in enumerate(sg.operations, start=1)
    ]
    lines += [
        "loop_",
        "_space_group_symop_magn_centering.id",
        "_space_group_symop_magn_centering.xyz",
        "1 x,y,z,+1",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_adp_type",
        "_atom_site_U_iso_or_equiv",
    ]
    for s in structure.sites:
        x, y, z = s.position
        adp = "Uani" if s.is_anisotropic else "Uiso"
        u = _u_equiv(s, lat) if s.is_anisotropic else s.u_iso
        lines.append(
            f"{q(s.label)} {s.species} {x:.6f} {y:.6f} {z:.6f} {s.occupancy:.4f} {adp} {u:.5f}"
        )
    aniso_sites = [s for s in structure.sites if s.is_anisotropic]
    if aniso_sites:
        lines += ["loop_", "_atom_site_aniso_label"]
        lines += [f"_atom_site_aniso_U_{ij}" for ij in ("11", "22", "33", "12", "13", "23")]
        for s in aniso_sites:
            assert s.u_aniso is not None
            lines.append(q(s.label) + " " + " ".join(f"{v:.5f}" for v in s.u_aniso))
    magnetic = [s for s in structure.sites if s.moment is not None]
    if magnetic:
        lines += [
            "loop_",
            "_atom_site_moment.label",
            "_atom_site_moment.crystalaxis_x",
            "_atom_site_moment.crystalaxis_y",
            "_atom_site_moment.crystalaxis_z",
        ]
        for s in magnetic:
            assert s.moment is not None
            lines.append(q(s.label) + " " + " ".join(f"{v:.5f}" for v in s.moment))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_modulated_structure(structure: Structure, path: str | Path) -> None:
    """変調構造を CIF に書く(変調ベクトル、超空間の全操作、基本構造の原子、Fourier 係数)。

    変調は Σ_n [cos の係数 cos(2π n x4) + sin の係数 sin(2π n x4)]、x4 = q·r。変位は分率座標、
    モーメントは結晶軸の向きの成分 [μB]。
    """
    lat = structure.lattice
    sg = structure.spacegroup
    mod = structure.modulation
    assert mod is not None
    quote = gemmi.cif.quote
    magnetic = structure.is_magnetic or sg.has_time_reversal or mod.time_reversal_shift
    lines = [
        f"data_{_safe_name(structure.name).strip('_') or 'phase'}",
        f"_pd_phase_name {quote(structure.name or 'phase')}",
    ]
    if magnetic and sg.magnetic_name:
        lines.append(f"_space_group_magn.ssg_name {quote(sg.magnetic_name)}")
    lines += [
        f"_cell_length_a {lat.a:.6f}",
        f"_cell_length_b {lat.b:.6f}",
        f"_cell_length_c {lat.c:.6f}",
        f"_cell_angle_alpha {lat.alpha:.5f}",
        f"_cell_angle_beta {lat.beta:.5f}",
        f"_cell_angle_gamma {lat.gamma:.5f}",
        f"_cell_volume {lat.volume:.4f}",
        "_cell_modulation_dimension 1",
        "loop_",
        "_cell_wave_vector_seq_id",
        "_cell_wave_vector_x",
        "_cell_wave_vector_y",
        "_cell_wave_vector_z",
        "1 " + " ".join(f"{v:.6f}" for v in mod.q),
        "loop_",
    ]
    if magnetic:
        lines += [
            "_space_group_symop_magn_ssg_operation.id",
            "_space_group_symop_magn_ssg_operation.algebraic",
        ]
    else:
        lines += ["_space_group_symop_ssg_id", "_space_group_symop_ssg_operation_algebraic"]
    lines += [
        f"{i} {text}"
        for i, text in enumerate(superspace_triplets(sg, mod, magnetic=magnetic), start=1)
    ]
    if magnetic:
        lines += [
            "loop_",
            "_space_group_symop_magn_ssg_centering.id",
            "_space_group_symop_magn_ssg_centering.algebraic",
            "1 x1,x2,x3,x4,+1",
        ]
    lines += [
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_occupancy",
        "_atom_site_adp_type",
        "_atom_site_U_iso_or_equiv",
    ]
    for s in structure.sites:
        x, y, z = s.position
        adp = "Uani" if s.is_anisotropic else "Uiso"
        u = _u_equiv(s, lat) if s.is_anisotropic else s.u_iso
        lines.append(
            f"{quote(s.label)} {s.species} {x:.6f} {y:.6f} {z:.6f} {s.occupancy:.4f} {adp} {u:.5f}"
        )
    aniso_sites = [s for s in structure.sites if s.is_anisotropic]
    if aniso_sites:
        lines += ["loop_", "_atom_site_aniso_label"]
        lines += [f"_atom_site_aniso_U_{ij}" for ij in ("11", "22", "33", "12", "13", "23")]
        for s in aniso_sites:
            assert s.u_aniso is not None
            lines.append(quote(s.label) + " " + " ".join(f"{v:.5f}" for v in s.u_aniso))
    n_harmonics = n_harmonics_of(structure)
    if n_harmonics:
        lines += [
            "loop_",
            "_atom_site_Fourier_wave_vector_seq_id",
            "_atom_site_Fourier_wave_vector_x",
            "_atom_site_Fourier_wave_vector_y",
            "_atom_site_Fourier_wave_vector_z",
            "_atom_site_Fourier_wave_vector_q1_coeff",
        ]
        lines += [
            f"{n} " + " ".join(f"{n * v:.6f}" for v in mod.q) + f" {n}"
            for n in range(1, n_harmonics + 1)
        ]

    def wave_rows(
        cos: FloatArray | None, sin: FloatArray | None, label: str, start: int, digits: int
    ) -> list[str]:
        if cos is None or sin is None:
            return []
        rows: list[str] = []
        for n, (c_row, s_row) in enumerate(zip(cos, sin, strict=True), start=1):
            for k, axis in enumerate("xyz"):
                rows.append(
                    f"{start + len(rows)} {quote(label)} {axis} {n} "
                    f"{c_row[k]:.{digits}f} {s_row[k]:.{digits}f}"
                )
        return rows

    displace: list[str] = []
    for s in structure.sites:
        displace += wave_rows(s.displacement_cos, s.displacement_sin, s.label, len(displace) + 1, 6)
    if displace:
        lines += ["loop_"]
        lines += [
            f"{_DISPLACE_FOURIER}_{item}"
            for item in ("id", "atom_site_label", "axis", "wave_vector_seq_id")
        ]
        lines += [f"{_DISPLACE_FOURIER}_param_cos", f"{_DISPLACE_FOURIER}_param_sin"]
        lines += displace
    moments = [s for s in structure.sites if s.moment is not None]
    if moments:
        lines += [
            "loop_",
            "_atom_site_moment.label",
            "_atom_site_moment.crystalaxis_x",
            "_atom_site_moment.crystalaxis_y",
            "_atom_site_moment.crystalaxis_z",
        ]
        for s in moments:
            assert s.moment is not None
            lines.append(quote(s.label) + " " + " ".join(f"{v:.5f}" for v in s.moment))
    waves: list[str] = []
    for s in structure.sites:
        waves += wave_rows(s.moment_cos, s.moment_sin, s.label, len(waves) + 1, 5)
    if waves:
        lines += ["loop_"]
        lines += [
            f"{_MOMENT_FOURIER}.{item}"
            for item in ("id", "atom_site_label", "axis", "wave_vector_seq_id")
        ]
        lines += [f"{_MOMENT_FOURIER}_param.cos", f"{_MOMENT_FOURIER}_param.sin"]
        lines += waves
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _u_equiv(site: AtomSite, lattice: Lattice) -> float:
    """U_eq(`Lattice.u_equivalent`。以前は対角の平均で、非直交格子では近似だった。C-15)。"""
    assert site.u_aniso is not None
    return lattice.u_equivalent(site.u_aniso)


def _safe_name(name: str) -> str:
    """データブロック名に使える ASCII の英数字と - _ だけにする(日本語の名前のブロックは
    読めないソフトがある。レビュー 2026-12-12 CR-10)。"""
    return "".join(ch if (ch.isascii() and ch.isalnum()) or ch in "-_" else "_" for ch in name)
