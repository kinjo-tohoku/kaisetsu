"""実測の磁気回折データでの FullProf との比較: CuF2(1 K、D1A、FullProf の例題 cuf1k)。

    uv run python validation/fullprof/cuf2_refinement.py

FullProf Suite に同梱の例題(Examples/cuf1k.pcr、cuf1k.dat、d1a_llb.irf)を一時フォルダに写して
fp2k で精密化し、結果(モーメント、格子定数、座標、R 因子)を
validation/reference/cuf2_fullprof.json に書く。続けて同じデータを kaisetsu の標準の手順で精密化し
(そのあと FullProf の例題と同じく異方的な歪み広がりも入れて)、並べて表示する。例題のデータは
FullProf Suite のものなので、このリポジトリには入れない(KAISETSU_FULLPROF_DIR、既定は
C:\\FullProf_Suite から読む)。

CuF2 は単斜晶 P2₁/n で、伝播ベクトル k = (1/2, 0, 1/2) の反強磁性(モーメントは b 軸の向き)。
FullProf は核の単位胞と k で書くが、kaisetsu は磁気の単位胞 2a × b × 2c と磁気空間群の操作で書く。
操作の時間反転は、FullProf が書き出す P1 の magCIF(磁気の単位胞に並べた Cu とモーメント)から決める。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "validation" / "reference" / "cuf2_fullprof.json"
FILES = ("cuf1k.pcr", "cuf1k.dat", "d1a_llb.irf")

#: 核の単位胞の P2₁/n の操作を、磁気の単位胞(X = x/2、Z = z/2)の座標に書き直したもの
PARENT_OPERATIONS = ("x,y,z", "-x+1/4,y+1/2,-z+1/4", "-x,-y,-z", "x+1/4,-y+1/2,z+1/4")
#: 核の単位胞の並進 a、c、a + c(磁気の単位胞では 1/2)
PARENT_TRANSLATIONS = ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.5))


def fullprof_dir() -> Path:
    return Path(os.environ.get("KAISETSU_FULLPROF_DIR", r"C:\FullProf_Suite"))


def example_files() -> list[Path] | None:
    """例題のファイル(無ければ None)。"""
    paths = [fullprof_dir() / "Examples" / name for name in FILES]
    return paths if all(p.exists() for p in paths) else None


def _esd(text: str) -> tuple[float, float]:
    """'0.29440(  15)' → (0.2944, 0.00015)。"""
    m = re.fullmatch(r"\s*(-?\d+\.(\d+))\(\s*(\d+)\)\s*", text)
    if not m:
        raise ValueError(text)
    return float(m.group(1)), int(m.group(3)) * 10.0 ** (-len(m.group(2)))


def run_fullprof() -> dict[str, Any]:
    files = example_files()
    home = fullprof_dir()
    exe = home / "fp2k.exe" if (home / "fp2k.exe").exists() else home / "fp2k"
    if files is None or not exe.exists():
        raise SystemExit(f"FullProf と例題 cuf1k が見つかりません: {home}")
    with tempfile.TemporaryDirectory(prefix="kaisetsu_cuf2_") as work:
        for f in files:
            shutil.copy(f, work)
        proc = subprocess.run(
            [str(exe), "cuf1k.pcr"],
            cwd=work,
            capture_output=True,
            text=True,
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=600,
            check=False,
        )
        if proc.returncode != 0:
            print(proc.stdout[-2000:])
            raise SystemExit("FullProf の実行に失敗しました")
        summary = (Path(work) / "cuf1k.sum").read_text(encoding="latin-1")
        mcif = (Path(work) / "cuf1k2.mcif").read_text(encoding="latin-1")
    version = re.search(r"\*\* PROGRAM FullProf\.2k \(([^)]*)\)", summary)
    num = r"(-?\d+\.\d+\(\s*\d+\))"
    f_site = re.search(rf"^\s*F\s+{num}\s+{num}\s+{num}\s+{num}", summary, flags=re.M)
    magnetic_part = summary[summary.index("MAGNETIC MOMENT PARAMETERS") :]
    moment = re.search(rf"^\s*Cu1\s+{num}\s+{num}\s+{num}\s+{num}", magnetic_part, flags=re.M)
    cell = re.search(r"=> Cell parameters\s*:\s*\n((?:\s+-?\d+\.\d+\s+\d+\.\d+\s*\n){6})", summary)
    # 背景を引かない R 因子(kaisetsu の Rp・Rwp と同じ定義)。最後の周期のもの
    rfac = re.findall(
        r"not corrected for background\)[^\n]*\n\s*=> Rp:\s*([\d.]+)\s+Rwp:\s*([\d.]+)"
        r"\s+Rexp:\s*([\d.]+)\s+Chi2:\s*([\d.]+)",
        summary,
    )
    mag_r = re.search(r"=> Magnetic R-factor:\s*([\d.]+)", summary)
    if not (version and f_site and moment and cell and mag_r and rfac):
        raise SystemExit("FullProf の結果(.sum)を読めません")
    cell_rows = [[float(v) for v in row.split()] for row in cell.group(1).strip().splitlines()]
    # P1 の magCIF: 磁気の単位胞の中の Cu の位置とモーメント(b 軸の向きの成分)の符号
    atoms: dict[str, list[float]] = {}
    signs: list[dict[str, Any]] = []
    for line in mcif.splitlines():
        parts = line.split()
        if len(parts) == 6 and parts[0].startswith("Cu1_") and parts[1] == "Cu":
            atoms[parts[0]] = [float(v) for v in parts[2:5]]
        elif len(parts) == 5 and parts[0] in atoms:
            signs.append({"position": atoms[parts[0]], "sign": 1 if float(parts[2]) > 0 else -1})
    out: dict[str, Any] = {
        "source": "FullProf Suite の例題 cuf1k(CuF2、1 K、D1A)を fp2k で精密化した結果",
        "fullprof_version": version.group(1).strip(),
        "wavelength": 1.9845,
        "nuclear_cell": [row[0] for row in cell_rows],
        "nuclear_cell_esd": [row[1] for row in cell_rows],
        "f_position": [_esd(f_site.group(k))[0] for k in (1, 2, 3)],
        "f_position_esd": [_esd(f_site.group(k))[1] for k in (1, 2, 3)],
        "moment_b": _esd(moment.group(2))[0],
        "moment_b_esd": _esd(moment.group(2))[1],
        "moment_size": _esd(moment.group(4))[0],
        "moment_size_esd": _esd(moment.group(4))[1],
        "magnetic_r_factor": float(mag_r.group(1)),
        "copper_in_magnetic_cell": signs,
    }
    rp, rwp, rexp, chi2 = (float(v) for v in rfac[-1])
    out |= {"rp": rp, "rwp": rwp, "rexp": rexp, "chi2": chi2}
    return out


def magnetic_operations(copper: list[dict[str, Any]]) -> list[str]:
    """磁気の単位胞の操作(時間反転つき)。時間反転は Cu のモーメントの並びから決める。"""
    from kaisetsu.crystal.spacegroup import SymOp

    sign_at = {tuple(round(v, 4) % 1.0 for v in c["position"]): int(c["sign"]) for c in copper}
    ops: list[str] = []
    for triplet in PARENT_OPERATIONS:
        base = SymOp.from_triplet(triplet)
        det = round(float(np.linalg.det(base.rot)))
        for shift in PARENT_TRANSLATIONS:
            trans = (base.trans + np.array(shift)) % 1.0
            thetas = set()
            for pos, sign in sign_at.items():
                image = (base.rot @ np.array(pos) + trans) % 1.0
                key = tuple(round(float(v), 4) % 1.0 for v in image)
                moved = det * (base.rot @ np.array([0.0, float(sign), 0.0]))  # 時間反転なしの像
                thetas.add(round(sign_at[key] / moved[1]))
            if len(thetas) != 1:
                raise SystemExit(f"操作 {triplet} + {shift} はモーメントの並びと合いません")
            ops.append(f"{SymOp(base.rot, trans).triplet},{thetas.pop():+d}")
    return ops


def kaisetsu_project(ref: dict[str, Any], data_path: Path) -> Any:
    """磁気の単位胞 2a × b × 2c で書いた CuF2 と、例題のデータのプロジェクト(精密化の前)。"""
    from kaisetsu.api import (
        AtomSite,
        CWInstrument,
        Lattice,
        Project,
        Radiation,
        SampleGeometry,
        SpaceGroup,
        Structure,
        read_powder_data,
    )
    from kaisetsu.pattern.instrument import GeometryKind

    a, b, c, _al, beta, _ga = ref["nuclear_cell"]
    sg = SpaceGroup.from_magnetic_symops(
        magnetic_operations(ref["copper_in_magnetic_cell"]), name="P2_1/n, k = (1/2, 0, 1/2)"
    )
    # 出発値は丸めた値(FullProf の結果そのものからは始めない)
    structure = Structure(
        Lattice.from_parameters([9.20, 4.55, 6.59, 90.0, 96.4, 90.0]),
        sg,
        [
            AtomSite("Cu", "Cu2+", [0.0, 0.0, 0.0], u_iso=0.003, moment=[0.0, 0.5, 0.0]),
            AtomSite("F", "F1-", [0.15, 0.30, 0.02], u_iso=0.005),
        ],
        name="CuF2",
    )
    assert abs(2 * a - 9.20) < 0.05 and abs(b - 4.55) < 0.05 and abs(2 * c - 6.59) < 0.05
    assert abs(beta - 96.4) < 0.2
    project = Project("CuF2 1 K")
    project.add_phase(structure, name="CuF2")
    # D1A の分解能(例題の d1a_llb.irf の U、V、W)、円筒試料の吸収 μR = 0.4(例題の PCR の値)
    instrument = CWInstrument(Radiation.neutron(ref["wavelength"]), u=0.106, v=-0.327, w=0.336)
    project.add_histogram(
        read_powder_data(str(data_path)),
        instrument,
        SampleGeometry(GeometryKind.DEBYE_SCHERRER, mu_r=0.4),
        n_background=9,
        x_min=15.0,
    )
    project.build_parameters()
    return project


def refine_with_kaisetsu(
    ref: dict[str, Any], data_path: Path, *, anisotropic_strain: bool = False
) -> dict[str, Any]:
    """標準の手順で精密化する。

    anisotropic_strain が真なら、続けて Stephens の異方的な歪み広がりも動かす(FullProf の例題は
    異方的な歪みの 9 項を使っている)。
    """
    from kaisetsu.refine.recipe import standard_recipe

    project = kaisetsu_project(ref, data_path)
    standard_recipe("*", "h*").run(project)
    if anisotropic_strain:
        project.enable_stephens(0, "CuF2")
        project.vary("h0:CuF2:S_*")
        project.refine(max_cycles=40)
    rf = project.rfactors()["total"]
    p = project.params
    size, size_esd = project.moment_magnitudes("CuF2")["Cu"]
    return {
        "project": project,
        "moment_b": p["CuF2:Cu:my"].value,
        "moment_b_esd": p["CuF2:Cu:my"].esd,
        "moment_size": size,
        "moment_size_esd": size_esd,
        "nuclear_cell": [
            p["CuF2:cell:a"].value / 2,
            p["CuF2:cell:b"].value,
            p["CuF2:cell:c"].value / 2,
            90.0,
            p["CuF2:cell:beta"].value,
            90.0,
        ],
        "f_position": [p["CuF2:F:x"].value * 2, p["CuF2:F:y"].value, p["CuF2:F:z"].value * 2],
        "f_position_esd": [
            (p["CuF2:F:x"].esd or 0.0) * 2,
            p["CuF2:F:y"].esd or 0.0,
            (p["CuF2:F:z"].esd or 0.0) * 2,
        ],
        "rwp": rf.rwp,
        "chi2": rf.chi2,
    }


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    ref = run_fullprof()
    REF.write_text(json.dumps(ref, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"書き出し: {REF}(FullProf {ref['fullprof_version']})")
    files = example_files()
    assert files is not None
    plain = refine_with_kaisetsu(ref, files[1])
    strain = refine_with_kaisetsu(ref, files[1], anisotropic_strain=True)

    def row(label: str, fp: str, k1: str, k2: str) -> None:
        print(f"  {label:22s}{fp:22s}{k1:22s}{k2}")

    def pm(value: float, esd: float | None, digits: int) -> str:
        return f"{value:.{digits}f} ± {esd or 0.0:.{digits}f}"

    row("", "FullProf", "kaisetsu(標準の手順)", "kaisetsu(+ 異方的な歪み)")
    row(
        "Cu のモーメント [μB]",
        pm(ref["moment_b"], ref["moment_b_esd"], 3),
        pm(plain["moment_b"], plain["moment_b_esd"], 3),
        pm(strain["moment_b"], strain["moment_b_esd"], 3),
    )
    for k, axis in enumerate(("a [Å]", "b [Å]", "c [Å]", "", "β [°]")):
        if axis:
            row(axis, *(f"{r['nuclear_cell'][k]:.5f}" for r in (ref, plain, strain)))
    for k, axis in enumerate("xyz"):
        row(
            f"F の {axis}",
            *(pm(r["f_position"][k], r["f_position_esd"][k], 5) for r in (ref, plain, strain)),
        )
    row("Rwp [%]", f"{ref['rwp']:.2f}", f"{100 * plain['rwp']:.2f}", f"{100 * strain['rwp']:.2f}")
    row("χ²", f"{ref['chi2']:.2f}", f"{plain['chi2']:.2f}", f"{strain['chi2']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
