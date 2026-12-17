"""実測の磁気回折データでの FullProf との比較: Ho2BaNiO5(1.4 K、D1B、FullProf の例題 hobk3)。

    uv run python validation/fullprof/ho2banio5_refinement.py

希土類(Ho3+)と 3d(Ni2+)の 2 種類の磁性イオンがある例。FullProf Suite に同梱の例題
(Examples/hobk3.pcr、hobk.dat)を一時フォルダに写して fp2k で精密化し、結果を
validation/reference/ho2banio5_fullprof.json に書く。続けて同じデータを kaisetsu で精密化して
並べる。
データは古い ILL の D1B 形式なので、tools/d1b_to_xye.py の読み込みで 2θ・強度・標準偏差に直す。
例題のデータは FullProf Suite のものなので、このリポジトリには入れない(KAISETSU_FULLPROF_DIR、
既定は C:\\FullProf_Suite から読む)。

Ho2BaNiO5 は伝播ベクトル k = (1/2, 0, 1/2) の反強磁性で、モーメントは ac 面内。FullProf の例題は
核の単位胞(I 格子、β を動かす単斜の書き方。操作は 1、b 軸の 2 回軸、反転、b に垂直な鏡映)と k で
書き、4 つの操作で結ばれる原子のモーメントの成分は同じ(MSYM u,v,w)としている。kaisetsu は磁気の
単位胞 2a × b × 2c と磁気空間群の操作で書く。

- 核の格子の並進 T で、モーメントに cos(2π k·T) が掛かる: a と c で −1、a + c で +1、
  体心 (1/2, 1/2, 1/2) で −1。磁気の単位胞では、これらが時間反転つきの並進(反並進)になる。
- モーメント (mx, 0, mz) が像でも同じ成分になるには、2 回軸(軸性ベクトルを (−mx, my, −mz) にする)と
  鏡映(同じく (−mx, my, −mz))は時間反転を伴い、反転は伴わない(磁気点群 2′/m′)。

FullProf が書き出す P1 の magCIF は、この例では半分の Ho が存在しない位置にモーメント 0 で並ぶので
使わない(CuF2 の例では正しかった)。
"""

from __future__ import annotations

import importlib.util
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
REF = ROOT / "validation" / "reference" / "ho2banio5_fullprof.json"
FILES = ("hobk3.pcr", "hobk.dat")

#: 例題の操作(恒等、b 軸の 2 回軸、反転、b に垂直な鏡映)と時間反転。磁気の単位胞の座標
#: (X = x/2、Z = z/2)でも同じ書き方になる
POINT_OPERATIONS = (("x,y,z", 1), ("-x,y,-z", -1), ("-x,-y,-z", 1), ("x,-y,z", -1))
#: 核の格子の並進(磁気の単位胞の座標)と時間反転 cos(2π k·T): a、c、a + c、体心とその組み合わせ
TRANSLATIONS = (
    ((0.0, 0.0, 0.0), 1),
    ((0.5, 0.0, 0.0), -1),
    ((0.0, 0.0, 0.5), -1),
    ((0.5, 0.0, 0.5), 1),
    ((0.25, 0.5, 0.25), -1),
    ((0.75, 0.5, 0.25), 1),
    ((0.25, 0.5, 0.75), 1),
    ((0.75, 0.5, 0.75), -1),
)


def fullprof_dir() -> Path:
    return Path(os.environ.get("KAISETSU_FULLPROF_DIR", r"C:\FullProf_Suite"))


def example_files() -> list[Path] | None:
    """例題のファイル(無ければ None)。"""
    paths = [fullprof_dir() / "Examples" / name for name in FILES]
    return paths if all(p.exists() for p in paths) else None


def read_d1b(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """tools/d1b_to_xye.py の読み込みで、D1B 形式を 2θ・強度・標準偏差にする。"""
    spec = importlib.util.spec_from_file_location("d1b_to_xye", ROOT / "tools" / "d1b_to_xye.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    x, y, s = module.read_d1b(path)
    return np.asarray(x), np.asarray(y), np.asarray(s)


def _esd(text: str) -> tuple[float, float]:
    """'0.20243(  39)' → (0.20243, 0.00039)。"""
    m = re.fullmatch(r"\s*(-?\d+\.(\d+))\(\s*(\d+)\)\s*", text)
    if not m:
        raise ValueError(text)
    return float(m.group(1)), int(m.group(3)) * 10.0 ** (-len(m.group(2)))


def run_fullprof() -> dict[str, Any]:
    files = example_files()
    home = fullprof_dir()
    exe = home / "fp2k.exe" if (home / "fp2k.exe").exists() else home / "fp2k"
    if files is None or not exe.exists():
        raise SystemExit(f"FullProf と例題 hobk3 が見つかりません: {home}")
    with tempfile.TemporaryDirectory(prefix="kaisetsu_hobk_") as work:
        shutil.copy(files[0], work)
        # fp2k はデータを PCR と同じ名前(hobk3.dat)で探す
        shutil.copy(files[1], Path(work) / "hobk3.dat")
        proc = subprocess.run(
            [str(exe), "hobk3.pcr"],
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
        summary = (Path(work) / "hobk3.sum").read_text(encoding="latin-1")
        output = (Path(work) / "hobk3.out").read_text(encoding="latin-1")
    version = re.search(r"\*\* PROGRAM FullProf\.2k \(([^)]*)\)", summary)
    num = r"(-?\d+\.\d+\(\s*\d+\))"
    split = summary.index("MAGNETIC MOMENT PARAMETERS")
    atoms = {
        m.group(1): [_esd(m.group(k)) for k in (2, 3, 4)]
        for m in re.finditer(
            rf"^\s*(BA|HO|NI|O1p|O1|O2)\s+{num}\s+{num}\s+{num}", summary[:split], flags=re.M
        )
    }
    magnetic_part = summary[split:]
    moments = {
        m.group(1): [_esd(m.group(k)) for k in (2, 3, 4, 5)]
        for m in re.finditer(
            rf"^\s*(HO|NI)\s+{num}\s+{num}\s+{num}\s+{num}", magnetic_part, flags=re.M
        )
    }
    cell = re.search(r"=> Cell parameters\s*:\s*\n((?:\s+-?\d+\.\d+\s+\d+\.\d+\s*\n){6})", summary)
    rfac = re.findall(
        r"not corrected for background\)[^\n]*\n\s*=> Rp:\s*([\d.]+)\s+Rwp:\s*([\d.]+)"
        r"\s+Rexp:\s*([\d.]+)\s+Chi2:\s*([\d.]+)",
        summary,
    )
    bov = re.search(r"=> Overall tem. factor\s*:\s*(-?\d+\.\d+)", summary)
    # 反射の表(.out): No. Code H K L IVK Mult Hw ETA 2θ Icalc Iobs Sigma H1 H2 H3 d CORR。
    # (H1, H2, H3) は核の単位胞での指数(磁気反射は k だけずれた半整数)、IVK は 0 が核、1 が磁気
    reflections: list[dict[str, Any]] = []
    in_table = False
    for line in output.splitlines():
        if "No.  Code" in line and "IVK" in line and "Icalc" in line:
            in_table = True
            continue
        if not in_table:
            continue
        parts = line.split()
        if len(parts) == 18 and parts[0].isdigit():
            reflections.append(
                {
                    "index": [float(parts[13]), float(parts[14]), float(parts[15])],
                    "magnetic": int(parts[5]) == 1,
                    "multiplicity": int(parts[6]),
                    "two_theta": float(parts[9]),
                    "i_calc": float(parts[10]),
                }
            )
        elif line.strip():
            in_table = False
    if not (version and cell and rfac and bov and len(atoms) == 6 and len(moments) == 2):
        raise SystemExit("FullProf の結果(.sum)を読めません")
    if len(reflections) < 50:
        raise SystemExit("FullProf の反射の表(.out)を読めません")
    cell_rows = [[float(v) for v in row.split()] for row in cell.group(1).strip().splitlines()]
    rp, rwp, rexp, chi2 = (float(v) for v in rfac[-1])
    return {
        "source": "FullProf Suite の例題 hobk3(Ho2BaNiO5、1.4 K、D1B)を fp2k で精密化した結果",
        "fullprof_version": version.group(1).strip(),
        "wavelength": 2.524,
        "nuclear_cell": [row[0] for row in cell_rows],
        "nuclear_cell_esd": [row[1] for row in cell_rows],
        "overall_b": float(bov.group(1)),
        "atoms": {k: [v[0] for v in vals] for k, vals in atoms.items()},
        "atoms_esd": {k: [v[1] for v in vals] for k, vals in atoms.items()},
        # (a 軸の向き、b 軸の向き、c 軸の向き、大きさ)[μB]
        "moments": {k: [v[0] for v in vals] for k, vals in moments.items()},
        "moments_esd": {k: [v[1] for v in vals] for k, vals in moments.items()},
        "rp": rp,
        "rwp": rwp,
        "rexp": rexp,
        "chi2": chi2,
        # 精密化の終わりの計算強度(積分強度。尺度因子・多重度・ローレンツ因子を含む)
        "reflections": reflections,
    }


def magnetic_operations() -> list[str]:
    """磁気の単位胞の操作 32 個(4 つの点操作 × 核の格子の並進 8 個。時間反転は両方の積)。"""
    from kaisetsu.crystal.spacegroup import SymOp

    ops: list[str] = []
    for triplet, theta in POINT_OPERATIONS:
        base = SymOp.from_triplet(triplet)
        for shift, sign in TRANSLATIONS:
            op = SymOp(base.rot, (base.trans + np.array(shift)) % 1.0)
            ops.append(f"{op.triplet},{theta * sign:+d}")
    return ops


def fullprof_model(ref: dict[str, Any]) -> Any:
    """FullProf の精密化の結果の値を、磁気の単位胞 2a × b × 2c で書いた構造(反射の強度の比較用)。"""
    from kaisetsu.api import AtomSite, Lattice, SpaceGroup, Structure

    a, b, c, alpha, beta, gamma = ref["nuclear_cell"]
    u = ref["overall_b"] / (8 * np.pi**2)
    at, mo = ref["atoms"], ref["moments"]

    def site(label: str, name: str, species: str, **kw: Any) -> Any:
        x, y, z = at[name]
        return AtomSite(label, species, [x / 2, y, z / 2], u_iso=u, **kw)

    ho = site("Ho", "HO", "Ho3+", moment=mo["HO"][:3])
    ho.lande_g = 1.25
    return Structure(
        Lattice.from_parameters([2 * a, b, 2 * c, alpha, beta, gamma]),
        SpaceGroup.from_magnetic_symops(magnetic_operations()),
        [
            site("Ba", "BA", "Ba2+"),
            ho,
            site("Ni", "NI", "Ni2+", moment=mo["NI"][:3]),
            site("O1", "O1", "O2-"),
            site("O2", "O2", "O2-"),
        ],
    )


def kaisetsu_project(ref: dict[str, Any], data_path: Path) -> Any:
    """磁気の単位胞 2a × b × 2c で書いた Ho2BaNiO5 と、例題のデータのプロジェクト(精密化の前)。"""
    from kaisetsu.api import (
        AtomSite,
        CWInstrument,
        Lattice,
        PowderData,
        Project,
        Radiation,
        SampleGeometry,
        SpaceGroup,
        Structure,
    )
    from kaisetsu.pattern.instrument import GeometryKind

    sg = SpaceGroup.from_magnetic_symops(magnetic_operations(), name="I2/m, k = (1/2, 0, 1/2)")
    # FullProf の例題は原子ごとの B を 0 にして全体の温度因子(0.49 Å²)だけを動かしている。
    # 分解能の低いデータ(sinθ/λ < 0.28 Å⁻¹)なので、こちらも U_iso は全原子で共通の値に固定する
    u = 0.49 / (8 * np.pi**2)
    # 出発値は丸めた値(FullProf の結果そのものからは始めない)。モーメントの向きの組み合わせ
    # (Ho と Ni の符号の関係)は磁気構造のモデルの一部
    structure = Structure(
        Lattice.from_parameters([7.51, 5.73, 22.55, 90.0, 90.0, 90.0]),
        sg,
        [
            AtomSite("Ba", "Ba2+", [0.25, 0.5, 0.0], u_iso=u),
            AtomSite("Ho", "Ho3+", [0.25, 0.0, 0.10], u_iso=u, moment=[0.3, 0.0, 8.0]),
            AtomSite("Ni", "Ni2+", [0.0, 0.0, 0.0], u_iso=u, moment=[0.5, 0.0, -1.0]),
            # 例題の PCR の O1 と O1p は、同じ位置(2 回軸で結ばれる)を半分ずつの重みで 2 回書いた
            # もの。ここでは 1 つのサイトにする
            AtomSite("O1", "O2-", [0.0, 0.24, 0.075], u_iso=u),
            AtomSite("O2", "O2-", [0.25, 0.0, 0.0], u_iso=u),
        ],
        name="Ho2BaNiO5",
    )
    structure.site("Ho").lande_g = 1.25  # Ho3+ の基底状態 ⁵I₈
    x, y, sigma = read_d1b(data_path)
    project = Project("Ho2BaNiO5 1.4 K")
    project.add_phase(structure, name="HBN")
    # D1B は分解能が低い(半値幅 0.5〜1°)。幅の出発値は例題の U、V、W を丸めた値
    instrument = CWInstrument(Radiation.neutron(ref["wavelength"]), u=1.6, v=-1.1, w=0.36)
    project.add_histogram(
        PowderData(x, y, 1.0 / sigma**2, name="hobk"),  # 3 番目は重み 1/σ²
        instrument,
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=6,
    )
    project.build_parameters()
    return project


def refine_with_kaisetsu(ref: dict[str, Any], data_path: Path) -> dict[str, Any]:
    from kaisetsu.refine.recipe import standard_recipe

    project = kaisetsu_project(ref, data_path)
    standard_recipe("*", "h*", adp=False, asymmetry=True).run(project)
    p = project.params
    rf = project.rfactors()["total"]
    sizes = project.moment_magnitudes("HBN")
    return {
        "project": project,
        "moments": {
            site: [p[f"HBN:{site}:mx"].value, 0.0, p[f"HBN:{site}:mz"].value, sizes[site][0]]
            for site in ("Ho", "Ni")
        },
        "moments_esd": {
            site: [p[f"HBN:{site}:mx"].esd, 0.0, p[f"HBN:{site}:mz"].esd, sizes[site][1]]
            for site in ("Ho", "Ni")
        },
        "nuclear_cell": [
            p["HBN:cell:a"].value / 2,
            p["HBN:cell:b"].value,
            p["HBN:cell:c"].value / 2,
            90.0,
            p["HBN:cell:beta"].value,
            90.0,
        ],
        "ho_z": (p["HBN:Ho:z"].value * 2, (p["HBN:Ho:z"].esd or 0.0) * 2),
        "o1_y": (p["HBN:O1:y"].value, p["HBN:O1:y"].esd or 0.0),
        "o1_z": (p["HBN:O1:z"].value * 2, (p["HBN:O1:z"].esd or 0.0) * 2),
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
    mine = refine_with_kaisetsu(ref, files[1])

    def row(label: str, fp: str, k: str) -> None:
        print(f"  {label:26s}{fp:22s}{k}")

    def pm(value: float, esd: float | None, digits: int) -> str:
        return f"{value:.{digits}f} ± {esd or 0.0:.{digits}f}"

    row("", "FullProf", "kaisetsu")
    for site, fp_name in (("Ho", "HO"), ("Ni", "NI")):
        for k, axis in ((0, "a の向き"), (2, "c の向き"), (3, "大きさ")):
            row(
                f"{site} のモーメント {axis} [μB]",
                pm(ref["moments"][fp_name][k], ref["moments_esd"][fp_name][k], 3),
                pm(mine["moments"][site][k], mine["moments_esd"][site][k], 3),
            )
    row("Ho の z", pm(ref["atoms"]["HO"][2], ref["atoms_esd"]["HO"][2], 5), pm(*mine["ho_z"], 5))
    row("O1 の y", pm(ref["atoms"]["O1"][1], ref["atoms_esd"]["O1"][1], 5), pm(*mine["o1_y"], 5))
    row("O1 の z", pm(ref["atoms"]["O1"][2], ref["atoms_esd"]["O1"][2], 5), pm(*mine["o1_z"], 5))
    for k, axis in enumerate(("a [Å]", "b [Å]", "c [Å]", "", "β [°]")):
        if axis:
            row(axis, f"{ref['nuclear_cell'][k]:.5f}", f"{mine['nuclear_cell'][k]:.5f}")
    row("Rwp [%]", f"{ref['rwp']:.2f}", f"{100 * mine['rwp']:.2f}")
    row("χ²", f"{ref['chi2']:.1f}", f"{mine['chi2']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
