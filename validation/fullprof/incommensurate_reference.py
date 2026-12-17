"""FullProf に非整合の磁気構造(スピン密度波、らせん、サイクロイド)の磁気 F² を計算させる。

    uv run python validation/fullprof/incommensurate_reference.py

FullProf Suite は kaisetsu の依存にしない(場所は KAISETSU_FULLPROF_DIR、既定は
C:\\FullProf_Suite。その中の fp2k を呼ぶ)。
出力: validation/reference/incommensurate_fullprof.json

FullProf は伝播ベクトル k と Fourier 係数で書く(磁気の相、Jbt = 1、Nvk = −1 で ±k の衛星):

    m_lj = R_j cos{2π (k·R_l + φ_j)} + I_j sin{2π (k·R_l + φ_j)}

kaisetsu は変調関数 M_j(x) = Mc_j cos(2π x) + Ms_j sin(2π x)、x = q·(R_l + r_j) + t で書くので、
R = Mc、I = Ms、φ_j = q·r_j とすれば同じ構造になる(この対応は、原子が 2 個で位相と振幅が違う
ケースの強度が合うことで確かめている)。磁気原子は対称操作なし(恒等操作だけ)で並べる。

F² は .out の反射の表から取り出す。伝播ベクトルのある相の表では CORR の列が 1 のまま出るので
(整合のケースの表では CORR = 多重度 × Lorentz 因子。validation/fullprof/magnetic_reference.py)、
多重度と Lorentz 因子 L = 1 / (2 sin²θ cosθ) を自分で割る: F² = Icalc / (Scale × 多重度 × L)。
θ は表の d と波長から求める。衛星反射の指数は実数(H ± k)で出るので、主反射の指数 H と
次数 m = ±1 に直して保存する。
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
REF = ROOT / "validation" / "reference" / "incommensurate_fullprof.json"
WAVELENGTH = 1.5
TWO_THETA = (5.0, 90.0)

#: ケース: 格子、伝播ベクトル、磁気原子 [ラベル、FullProf の記号、イオン、座標、U_iso、
#: 余弦の振幅 Mc、正弦の振幅 Ms(結晶軸の向きの成分 [μB])]
CASES: list[dict[str, Any]] = [
    {
        # スピン密度波(振幅だけが変わる。モーメントは c 軸の向き、波は c 軸に沿う)
        "name": "sdw_longitudinal",
        "cell": [4.2, 5.1, 6.3, 90.0, 90.0, 90.0],
        "k": [0.0, 0.0, 0.283],
        "atoms": [
            ["Mn1", "MMN2", "Mn2+", [0.0, 0.0, 0.0], 0.004, [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]]
        ],
    },
    {
        # スピン密度波、モーメントは一般の向き、伝播ベクトルも一般の向き
        "name": "sdw_general",
        "cell": [4.2, 5.1, 6.3, 90.0, 90.0, 90.0],
        "k": [0.137, 0.0, 0.283],
        "atoms": [
            ["Mn1", "MMN2", "Mn2+", [0.1, 0.2, 0.3], 0.004, [1.2, 0.5, 2.0], [0.0, 0.0, 0.0]]
        ],
    },
    {
        # らせん(プロパースクリュー): 伝播ベクトルに垂直な面内で回る
        "name": "helix",
        "cell": [4.1, 4.1, 6.3, 90.0, 90.0, 90.0],
        "k": [0.0, 0.0, 0.171],
        "atoms": [
            ["Fe1", "MFE3", "Fe3+", [0.0, 0.0, 0.0], 0.004, [2.5, 0.0, 0.0], [0.0, 2.5, 0.0]]
        ],
    },
    {
        # サイクロイド: 伝播ベクトルを含む面内で回る(楕円)
        "name": "cycloid_elliptical",
        "cell": [4.1, 4.1, 6.3, 90.0, 90.0, 90.0],
        "k": [0.0, 0.0, 0.171],
        "atoms": [
            ["Fe1", "MFE3", "Fe3+", [0.0, 0.0, 0.0], 0.004, [2.5, 0.0, 0.0], [0.0, 0.0, 1.5]]
        ],
    },
    {
        # 単斜晶(斜交軸)、原子 2 個、振幅と位相が違う
        "name": "monoclinic_two_atoms",
        "cell": [5.1, 6.2, 7.3, 90.0, 105.0, 90.0],
        "k": [0.137, 0.0, 0.283],
        "atoms": [
            ["Fe1", "MFE3", "Fe3+", [0.12, 0.23, 0.34], 0.005, [1.5, -1.0, 2.0], [0.5, 1.2, -0.8]],
            ["Ni1", "MNI2", "Ni2+", [0.61, 0.75, 0.18], 0.006, [-0.7, 0.9, 0.4], [1.1, 0.2, 0.6]],
        ],
    },
    {
        # 六方晶(斜交軸)、伝播ベクトルは面内
        "name": "hexagonal_inplane",
        "cell": [5.3, 5.3, 8.1, 90.0, 90.0, 120.0],
        "k": [0.217, 0.0, 0.0],
        "atoms": [
            ["Co1", "MCO2", "Co2+", [0.11, 0.37, 0.08], 0.004, [1.0, 2.0, 1.5], [0.8, -0.4, 1.1]]
        ],
    },
]


def fullprof_dir() -> Path:
    path = Path(os.environ.get("KAISETSU_FULLPROF_DIR", r"C:\FullProf_Suite"))
    if not (path / "fp2k.exe").exists() and not (path / "fp2k").exists():
        raise SystemExit(f"FullProf が見つかりません: {path}(KAISETSU_FULLPROF_DIR で指定します)")
    return path


def write_pcr(case: dict[str, Any], scale: float, path: Path) -> None:
    k = np.array(case["k"], dtype=float)
    atoms: list[str] = []
    for label, symbol, _ion, xyz, u_iso, mc, ms in case["atoms"]:
        phase = float(k @ np.array(xyz)) % 1.0  # φ_j = q·r_j
        b = 8 * math.pi**2 * u_iso
        atoms += [
            f"{label:5s} {symbol}  1  0  {xyz[0]:.6f} {xyz[1]:.6f} {xyz[2]:.6f} {b:.5f}  1.00000"
            f"  {mc[0]:.6f}  {mc[1]:.6f}  {mc[2]:.6f}",
            "                      0.00    0.00    0.00    0.00     0.00    0.00    0.00    0.00",
            f"  {ms[0]:.6f}  {ms[1]:.6f}  {ms[2]:.6f}   0.000   0.000   0.000  {phase:.6f}",
            "      0.00    0.00    0.00    0.00    0.00    0.00     0.00",
        ]
    a, b_, c, al, be, ga = case["cell"]
    lo, hi = TWO_THETA
    lines = [
        f"COMM {case['name']}",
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
        f"  {len(atoms) // 4:2d}   0   0 0.0 0.0 1.0   1  -1  -1   0   0          0.000"
        "  -1   7   0",
        "!",
        "P -1                     <--Space group symbol for hkl generation",
        "!Nsym Cen Laue MagMat",
        "   1   1   1   1",
        "!",
        "SYMM x,y,z",
        "MSYM u,v,w,0.0",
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
        "! Propagation vectors:",
        f"   {k[0]:.7f}   {k[1]:.7f}   {k[2]:.7f}          Propagation Vector  1",
        "    0.000000    0.000000    0.000000",
        "!  2Th1/TOF1    2Th2/TOF2  Pattern #   1",
        f"  {lo:.3f}         {hi:.3f}       1",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\r\n")


def parse_out(text: str) -> dict[str, Any]:
    """.out の反射の表(伝播ベクトルあり)を読む。実数の指数 (H1 H2 H3)、多重度、Icalc、d。"""
    version = ""
    m = re.search(r"\*\* PROGRAM FullProf\.2k \(([^)]*)\) \*\*", text)
    if m:
        version = m.group(1).strip()
    rows: list[dict[str, Any]] = []
    header: list[str] | None = None
    for line in text.splitlines():
        if "No.  Code" in line and "Icalc" in line:
            header = line.split()
            continue
        if header is None:
            continue
        parts = line.split()
        if len(parts) == len(header) and parts[0].isdigit():
            row = dict(zip(header, parts, strict=True))
            if "*" in line:
                raise SystemExit(f"反射の表の行を読めません: {line}")
            rows.append(
                {
                    "index": [float(row["H1"]), float(row["H2"]), float(row["H3"])],
                    "multiplicity": int(row["Mult"]),
                    "two_theta": float(row["2theta/TOF"]),
                    "i_calc": float(row["Icalc"]),
                    "d": float(row["d-hkl"]),
                    "corr": float(row["CORR"]),
                }
            )
        elif line.strip():
            header = None
    return {"version": version, "rows": rows}


def run_fullprof(case: dict[str, Any], scale: float, exe: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="kaisetsu_fp_") as work:
        write_pcr(case, scale, Path(work) / "m.pcr")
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
            raise SystemExit(f"FullProf の実行に失敗しました: {case['name']}")
        parsed = parse_out(out.read_text(encoding="latin-1"))
    if not parsed["rows"]:
        raise SystemExit(f"反射の表がありません: {case['name']}")
    return parsed


def lorentz(d: float) -> float:
    """粉末の Lorentz 因子 1 / (2 sin²θ cosθ)(FullProf の定波長の中性子。Bragg の式で θ を出す)。"""
    sin_theta = WAVELENGTH / (2.0 * d)
    return 1.0 / (2.0 * sin_theta**2 * math.sqrt(1.0 - sin_theta**2))


def reference(case: dict[str, Any], exe: Path) -> dict[str, Any]:
    first = run_fullprof(case, 1.0, exe)
    largest = max(r["i_calc"] for r in first["rows"])
    scale = 10.0 ** math.floor(math.log10(3.0e7 / max(largest, 1e-6)))
    res = run_fullprof(case, scale, exe)
    k = np.array(case["k"], dtype=float)
    hkl, sat, f2, resolution, d, mult = [], [], [], [], [], []
    for r in res["rows"]:
        index = np.array(r["index"])
        for m in (1, -1):
            h = index - m * k
            if np.all(np.abs(h - np.round(h)) < 2e-4):
                hkl.append([int(v) for v in np.round(h)])
                sat.append(m)
                break
        else:
            raise SystemExit(f"衛星反射の指数を主反射 ± k に直せません: {r['index']}")
        if abs(r["corr"] - 1.0) > 1e-9:
            raise SystemExit(f"CORR が 1 でない表です(読み方を見直してください): {r}")
        factor = scale * r["multiplicity"] * lorentz(r["d"])
        f2.append(float(f"{r['i_calc'] / factor:.9g}"))
        # Icalc は小数 1 桁で出る
        resolution.append(float(f"{0.05 / factor:.3g}"))
        d.append(r["d"])
        mult.append(r["multiplicity"])
    return {
        **case,
        "scale": scale,
        "hkl": hkl,
        "satellite": sat,
        "multiplicity": mult,
        "d": d,
        "f2": f2,
        "f2_resolution": resolution,
        "version": res["version"],
    }


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    home = fullprof_dir()
    exe = home / "fp2k.exe" if (home / "fp2k.exe").exists() else home / "fp2k"
    results = []
    for case in CASES:
        r = reference(case, exe)
        results.append(r)
        print(
            f"  {r['name']}: 衛星反射 {len(r['hkl'])} 本、Scale {r['scale']:g}、"
            f"F² の最大 {max(r['f2']):.5f}"
        )
    versions = sorted({r.pop("version") for r in results})
    REF.write_text(
        json.dumps(
            {
                "source": "FullProf.2k(fp2k)の .out の反射の表: "
                "F² = Icalc / (Scale × 多重度 × Lorentz 因子)",
                "fullprof_version": versions,
                "unit": "磁気の F²、(10^-12 cm)^2",
                "wavelength": WAVELENGTH,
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
