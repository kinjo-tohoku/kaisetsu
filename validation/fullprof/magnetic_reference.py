"""FullProf に磁気構造因子(磁気 F²)を計算させて、参照値の JSON を作る。

    uv run python validation/fullprof/magnetic_reference.py

FullProf Suite は kaisetsu の依存にしない。環境変数 KAISETSU_FULLPROF_DIR(既定は
C:\\FullProf_Suite)の fp2k を、一時フォルダで subprocess として呼ぶ。

入力: validation/reference/magnetic_structure_factors.json(GSAS-II との比較と同じケース。磁気
    空間群の操作・格子・原子)と、このファイルの EXTRA(希土類・金属・J の係数のイオン)。
出力: validation/reference/magnetic_fullprof.json

表の全部のイオンについて、FullProf が出力に書く磁気形状因子の係数(小数 4 桁)も集める
("form_factor_table")。同梱の表(kaisetsu.scattering.tables.brown_magnetic)と FullProf の内部の表を
比べるため。

ケースごとに 2 通りの PCR を書く(中性子の定波長の計算、磁気の相だけ、Jbt = 1、Isy = -1):
    p1   磁気原子を単位胞の中に全部並べる(対称操作は恒等操作だけ)。モーメントは kaisetsu が
         対称操作で展開したもの。FullProf の磁気構造因子の式(磁気形状因子、散乱ベクトルに
         垂直な成分、斜交軸)だけを比べる
    sym  サイト 1 つと全部の対称操作(SYMM / MSYM)。像のモーメントは FullProf が作るので、
         対称操作によるモーメントの変換も比べる
FullProf の出力(.out)の反射の表から、F² = Icalc / (Scale × CORR) を取り出す(CORR は多重度 ×
ローレンツ因子)。Icalc は小数 1 桁で出るので、Scale を大きくして桁を稼ぐ。F² の単位は
(10⁻¹² cm)²。反射は「P -1」で作るので、対称性で等価な反射も 1 本ずつ並ぶ。
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "validation" / "reference" / "magnetic_structure_factors.json"
REF = ROOT / "validation" / "reference" / "magnetic_fullprof.json"

#: 追加のケース: (名前, 元にするケース, イオン, FullProf の磁気形状因子の記号, ランデの g 因子)。
#: FullProf の J で始まる記号は、双極子近似 ⟨j0⟩ + c2⟨j2⟩ の全体をまとめた係数(希土類)
EXTRA: list[tuple[str, str, str, str, float]] = [
    ("hexagonal_Ho3+", "hexagonal_general", "Ho3+", "JHO3", 1.25),
    ("orthorhombic_Nd3+", "orthorhombic_general", "Nd3+", "JND3", 8.0 / 11.0),
    ("monoclinic_Ce3+", "monoclinic_general", "Ce3+", "JCE3", 6.0 / 7.0),
    ("tetragonal_Fe0", "tetragonal_general", "Fe0", "MFE0", 2.0),
    ("cubic_U4+", "cubic_general", "U4+", "MU4", 2.0),
]

WAVELENGTH = 1.5
TWO_THETA = (10.0, 90.0)


def fullprof_dir() -> Path:
    path = Path(os.environ.get("KAISETSU_FULLPROF_DIR", r"C:\FullProf_Suite"))
    if not (path / "fp2k.exe").exists() and not (path / "fp2k").exists():
        raise SystemExit(f"FullProf が見つかりません: {path}(KAISETSU_FULLPROF_DIR で指定します)")
    return path


def fullprof_symbol(ion: str) -> str:
    """'Mn2+' → 'MMN2'、'Fe0' → 'MFE0'(FullProf の ⟨j0⟩ の磁気形状因子の記号)。"""
    m = re.fullmatch(r"([A-Z][a-z]?)(\d*)\+?", ion)
    if not m:
        raise ValueError(ion)
    return f"M{m.group(1).upper()}{m.group(2) or '0'}"


def load_cases() -> list[dict[str, Any]]:
    cases = json.loads(SOURCE.read_text(encoding="utf-8"))["cases"]
    out: list[dict[str, Any]] = []
    for c in cases:
        ion = c["atoms"][0][1]
        out.append(
            {
                "name": c["name"],
                "cell": c["cell"],
                "operations": c["operations"],
                "atoms": c["atoms"],
                "fullprof_type": fullprof_symbol(ion),
                "lande_g": 2.0,
            }
        )
    by_name = {c["name"]: c for c in cases}
    for name, base, ion, symbol, g in EXTRA:
        c = by_name[base]
        atoms = [[lab, ion, xyz, u, m] for lab, _ion, xyz, u, m in c["atoms"]]
        out.append(
            {
                "name": name,
                "cell": c["cell"],
                "operations": c["operations"],
                "atoms": atoms,
                "fullprof_type": symbol,
                "lande_g": g,
            }
        )
    return out


def _msym(rot: np.ndarray, theta: int) -> str:
    """モーメントの成分 (u, v, w) の変換 θ det(R) R を FullProf の MSYM の書き方にする。"""
    m = theta * round(float(np.linalg.det(rot))) * rot
    parts = []
    for row in m:
        text = ""
        for v, ax in zip(row, "uvw", strict=True):
            if v == 0:
                continue
            sign = "-" if v < 0 else ("+" if text else "")
            text += f"{sign}{'' if abs(v) == 1 else abs(int(v))}{ax}"
        parts.append(text or "0")
    return ",".join(parts)


def write_pcr(case: dict[str, Any], mode: str, scale: float, path: Path) -> None:
    from kaisetsu.api import AtomSite, Lattice, SpaceGroup, Structure

    sg = SpaceGroup.from_magnetic_symops(case["operations"])
    lat = Lattice.from_parameters(case["cell"])
    # 展開(像の位置とモーメント)には磁気形状因子は要らないので、散乱種は元素だけにする
    sites = [
        AtomSite(lab, re.sub(r"[\d+]", "", ion), xyz, u_iso=u, moment=np.array(m, dtype=float))
        for lab, ion, xyz, u, m in case["atoms"]
    ]
    st = Structure(lat, sg, sites)
    lengths = np.array([lat.a, lat.b, lat.c])
    unit = lat.orthogonalization_matrix / lengths[None, :]
    typ = case["fullprof_type"]
    types = case.get("fullprof_types", {})  # イオン → 記号(原子ごとに違う記号を使うとき)
    ion_of = {lab: ion for lab, ion, *_ in case["atoms"]}
    zeros = [
        "                      0.00    0.00    0.00    0.00     0.00    0.00    0.00    0.00",
        "     0.000   0.000   0.000   0.000   0.000   0.000  0.00000",
        "      0.00    0.00    0.00    0.00    0.00    0.00     0.00",
    ]
    atoms: list[str] = []
    if mode == "p1":
        ex = st.expand()
        comp = np.linalg.solve(unit, ex.moments.T).T
        ops = [("x,y,z", "u,v,w")]
        for k in range(len(ex)):
            site = sites[int(ex.site_index[k])]
            x, y, z = ex.positions[k] % 1.0
            b = 8 * math.pi**2 * site.u_iso
            symbol = types.get(ion_of[site.label], typ)
            atoms.append(
                f"A{len(atoms) // 4 + 1:<4d} {symbol}  1  0  {x:.6f} {y:.6f} {z:.6f} {b:.5f}"
                f"  1.00000  {comp[k][0]:.6f}  {comp[k][1]:.6f}  {comp[k][2]:.6f}"
            )
            atoms += zeros
    else:
        ops = [(op.triplet, _msym(op.rot, op.time_reversal)) for op in sg.operations]
        for site in sites:
            mult = len(sg.equivalent_positions(site.position, lattice=lat)[0])
            x, y, z = site.position
            b = 8 * math.pi**2 * site.u_iso
            assert site.moment is not None
            mx, my, mz = site.moment
            atoms.append(
                f"{site.label:5s} {typ}  1  0  {x:.6f} {y:.6f} {z:.6f} {b:.5f}"
                f"  {mult / sg.n_operations:.6f}  {mx:.6f}  {my:.6f}  {mz:.6f}"
            )
            atoms += zeros
    a, b_, c, al, be, ga = case["cell"]
    lo, hi = TWO_THETA
    lines = [
        f"COMM {case['name']} ({mode})",
        "!Job Npr Nph Nba Nex Nsc Nor Dum Iwg Ilo Ias Res Ste Nre Cry Uni Cor Opt Aut",
        "   3   7   1   6   2   0   1   0   0   0   0   0   0   0   0   0   0   0   1",
        "!",
        "!Ipr Ppl Ioc Mat Pcr Ls1 Ls2 Ls3 NLI Prf Ins Rpa Sym Hkl Fou Sho Ana",
        "   3   0   1   0   1   0   4   0   0  -3   0   0   0   0   0   0   0",
        "!",
        "! Lambda1  Lambda2    Ratio    Bkpos    Wdt    Cthm     muR   AsyLim   Rpolarz  2nd-muR",
        f" {WAVELENGTH:.6f} {WAVELENGTH:.6f}   0.00000   30.000 15.0000 0.00000  0.0000  180.00"
        "   0.0000   0.0000",
        "!",
        "!NCY  Eps  R_at  R_an  R_pr  R_gl     Thmin       Step       Thmax    PSD    Sent0",
        f"  1  0.02  1.00  1.00  1.00  1.00     {lo:.4f}      0.0500    {hi:.4f}    0.000  0.000",
        "!",
        "!2Theta/TOF/E(Kev)   Background  for Pattern#   1",
        *[f"    {t:7.2f}             100.00         0.00" for t in (lo, 20, 40, 60, 80, hi)],
        "!",
        "! Excluded regions (LowT  HighT) for Pattern#  1",
        f"         0.00       {lo:.2f}",
        f"       {hi:.2f}       180.00",
        "!",
        "!",
        "       0      !Number of refined parameters",
        "!",
        "!  Zero    Code    SyCos    Code   SySin    Code  Lambda     Code MORE ->Patt#  1",
        "   0.00    0.00     0.00    0.00    0.00    0.00  0.00000    0.00   0",
        "!-------------------------------------------------------------------------------",
        "!  Data for PHASE number:  1",
        "!-------------------------------------------------------------------------------",
        f"{case['name']} magnetic",
        "!",
        "!Nat Dis Mom Pr1 Pr2 Pr3 Jbt Irf Isy Str Furth       ATZ    Nvk Npr More",
        f"  {len(atoms) // 4:2d}   0   0 0.0 0.0 1.0   1   0  -1   0   0          0.000"
        "   0   7   0",
        "!",
        "P -1                     <--Space group symbol for hkl generation",
        "!Nsym Cen Laue MagMat",
        f"  {len(ops):2d}   1   1   1",
        "!",
    ]
    for sym, ms in ops:
        lines += [f"SYMM {sym}", f"MSYM {ms},0.0"]
    lines += [
        "!",
        "!Atom   Typ  Mag Vek    X      Y      Z       Biso    Occ      Rx      Ry      Rz",
        "!     Ix     Iy     Iz    beta11  beta22  beta33    MagPh",
        *atoms,
        "!-------> Profile Parameters for Pattern #  1",
        "!  Scale        Shape1      Bov      Str1      Str2      Str3   Strain-Model",
        f"  {scale:.6E}   0.00000   0.00000   0.00000   0.00000   0.00000       0",
        "     0.00000     0.000     0.000     0.000     0.000     0.000",
        "!       U         V          W           X          Y        GauSiz   LorSiz Size-Model",
        "   0.100000  -0.100000   0.100000   0.000000   0.000000   0.000000   0.000000    0",
        "      0.000      0.000      0.000      0.000      0.000      0.000      0.000",
        "!     a          b         c        alpha      beta       gamma      #Cell Info",
        f"   {a:.6f}   {b_:.6f}   {c:.6f}  {al:.6f}  {be:.6f}  {ga:.6f}",
        "    0.00000    0.00000    0.00000    0.00000    0.00000    0.00000",
        "!  Pref1    Pref2      Asy1     Asy2     Asy3     Asy4      S_L      D_L",
        "  0.00000  0.00000  0.00000  0.00000  0.00000  0.00000  0.00000  0.00000",
        "     0.00     0.00     0.00     0.00     0.00     0.00     0.00     0.00",
        "!  2Th1/TOF1    2Th2/TOF2  Pattern #   1",
        f"  {lo:.3f}         {hi:.3f}       1",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\r\n")


_ROW = re.compile(r"^\s*\d+\s+\d+\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(\d+)\s+(.*)$")


def parse_out(text: str) -> dict[str, Any]:
    """.out から、版・磁気形状因子の係数・反射の表(hkl、多重度、Icalc、d、CORR)を取り出す。"""
    version = ""
    m = re.search(r"\*\* PROGRAM FullProf\.2k \(([^)]*)\) \*\*", text)
    if m:
        version = m.group(1).strip()
    coeff: dict[str, list[float]] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "Magnetic form-factor coeff." in line:
            for row in lines[i + 1 : i + 12]:
                parts = row.split()
                if len(parts) == 8 and re.fullmatch(r"[MJ][A-Z]{1,2}\d", parts[0]):
                    coeff[parts[0]] = [float(v) for v in parts[1:]]
    rows: list[tuple[int, int, int, int, float, float, float]] = []
    in_table = False
    for line in lines:
        if "No.  Code" in line and "Icalc" in line and "CORR" in line:
            in_table = True
            continue
        if not in_table:
            continue
        m = _ROW.match(line)
        if m is None:
            if line.strip():
                in_table = False
            continue
        rest = m.group(5).split()
        # Hw 2theta Icalc Iobs Sigma HwG HwL ETA d-hkl CORR
        if len(rest) != 10 or "*" in line:
            raise SystemExit(f"反射の表の行を読めません: {line}")
        h, k, ell, mult = (int(m.group(j)) for j in range(1, 5))
        rows.append((h, k, ell, mult, float(rest[2]), float(rest[8]), float(rest[9])))
    return {"version": version, "form_factor_coefficients": coeff, "rows": rows}


def run_fullprof(case: dict[str, Any], mode: str, scale: float, exe: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="kaisetsu_fp_") as work:
        pcr = Path(work) / "m.pcr"
        write_pcr(case, mode, scale, pcr)
        proc = subprocess.run(
            [str(exe), "m.pcr"],
            cwd=work,
            capture_output=True,
            text=True,
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=300,
            check=False,
        )
        out = Path(work) / "m.out"
        if proc.returncode != 0 or not out.exists():
            print(proc.stdout[-2000:])
            raise SystemExit(f"FullProf の実行に失敗しました: {case['name']} ({mode})")
        parsed = parse_out(out.read_text(encoding="latin-1"))
    if not parsed["rows"]:
        raise SystemExit(f"反射の表がありません: {case['name']} ({mode})")
    return parsed


def reference(case: dict[str, Any], mode: str, exe: Path) -> dict[str, Any]:
    # 1 回目で Icalc の大きさを見て、2 回目は最大の Icalc が 10⁷ 台になる Scale にする
    first = run_fullprof(case, mode, 1.0, exe)
    largest = max(r[4] / r[6] for r in first["rows"])  # F² の最大のおおよそ
    corr_max = max(r[6] for r in first["rows"])
    scale = 10.0 ** math.floor(math.log10(3.0e7 / max(largest * corr_max, 1e-6)))
    res = run_fullprof(case, mode, scale, exe)
    rows = res["rows"]
    return {
        "name": case["name"],
        "mode": mode,
        "cell": case["cell"],
        "operations": case["operations"],
        "atoms": case["atoms"],
        "fullprof_type": case["fullprof_type"],
        "lande_g": case["lande_g"],
        "scale": scale,
        "hkl": [[r[0], r[1], r[2]] for r in rows],
        "multiplicity": [r[3] for r in rows],
        "d": [r[5] for r in rows],
        "f2": [float(f"{r[4] / (scale * r[6]):.9g}") for r in rows],
        # Icalc は小数 1 桁に丸めてある: F² の丸めの幅(± この値)
        "f2_resolution": [float(f"{0.05 / (scale * r[6]):.3g}") for r in rows],
        "form_factor_coefficients": res["form_factor_coefficients"],
        "version": res["version"],
    }


def form_factor_table(exe: Path) -> dict[str, dict[str, Any]]:
    """同梱の表の全部のイオンについて、FullProf の記号と、FullProf が出力に書いた係数。

    ⟨j0⟩ と ⟨j2⟩ のあるイオンは FullProf の ⟨j0⟩ の記号(M…)、まとめた係数だけのイオン(Ce3+、
    Pr3+)は J… の記号で引く。FullProf が知らない記号のイオンは "coefficients" が None になる。
    """
    from kaisetsu.scattering.tables.brown_magnetic import BROWN_MAGNETIC

    symbols = {
        ion: ("J" + fullprof_symbol(ion)[1:] if j2 is None else fullprof_symbol(ion))
        for ion, (_j0, j2) in BROWN_MAGNETIC.items()
    }
    out: dict[str, dict[str, Any]] = {}

    def run(ions: list[str]) -> dict[str, list[float]] | None:
        case = {
            "name": "form factors",
            "cell": [9.0, 9.0, 9.0, 90.0, 90.0, 90.0],
            "operations": ["x,y,z,+1"],
            "atoms": [
                [f"S{k}", ion, [0.1 * k, 0.07 * k, 0.05 * k], 0.0, [0.0, 0.0, 1.0]]
                for k, ion in enumerate(ions)
            ],
            "fullprof_type": "",
            "fullprof_types": symbols,
            "lande_g": 2.0,
        }
        try:
            return dict(run_fullprof(case, "p1", 1.0, exe)["form_factor_coefficients"])
        except SystemExit:
            return None

    ions = list(symbols)
    for start in range(0, len(ions), 6):
        batch = ions[start : start + 6]
        found = run(batch)
        if found is None:  # 知らない記号が混ざっている: 1 つずつ
            found = {}
            for ion in batch:
                found.update(run([ion]) or {})
        for ion in batch:
            out[ion] = {"symbol": symbols[ion], "coefficients": found.get(symbols[ion])}
    return out


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    home = fullprof_dir()
    exe = home / "fp2k.exe" if (home / "fp2k.exe").exists() else home / "fp2k"
    table = form_factor_table(exe)
    missing = [ion for ion, e in table.items() if e["coefficients"] is None]
    print(f"  磁気形状因子の係数: {len(table) - len(missing)} イオン(FullProf に無い: {missing})")
    results = []
    for case in load_cases():
        for mode in ("p1", "sym"):
            r = reference(case, mode, exe)
            results.append(r)
            print(
                f"  {r['name']} ({mode}): 反射 {len(r['hkl'])} 本、Scale {r['scale']:g}、"
                f"F² の最大 {max(r['f2']):.5f}"
            )
    versions = sorted({r.pop("version") for r in results})
    REF.write_text(
        json.dumps(
            {
                "source": "FullProf.2k(fp2k)の .out の反射の表: F² = Icalc / (Scale × CORR)",
                "fullprof_version": versions,
                "unit": "磁気の F²、(10^-12 cm)^2",
                "wavelength": WAVELENGTH,
                "form_factor_table": table,
                "cases": results,
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print(f"書き出し: {REF}({len(results)} 件、FullProf {versions})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
