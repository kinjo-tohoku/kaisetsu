"""実測の非整合の磁気回折データでの FullProf との比較: DyMn6Ge6(11 K、DMC、FullProf の例題 dy)。

    uv run python validation/fullprof/dymn6ge6_refinement.py

円錐らせん(c 軸の向きの強磁性の成分 + ab 面内のらせん、伝播ベクトル (0, 0, 0.165))。Dy と Mn の
両方が秩序し、主反射にも衛星反射にも磁気散乱が乗る。FullProf Suite は kaisetsu の依存にしない
(場所は KAISETSU_FULLPROF_DIR、既定は C:\\FullProf_Suite)。例題のデータ(dy.dat)は FullProf Suite の
ものなのでリポジトリには置かない。出力: validation/reference/dymn6ge6_fullprof.json(FullProf の
精密化の結果と、反射ごとの計算強度)。

FullProf は円錐の模型(Jbt = 5、Hastings & Corliss の式)で書く:

    m_lj = M_j [cosΦ_j ĉ + sinΦ_j (û cos 2π(k·(R_l + r_j) + φ_j) + v̂ sin 2π(k·(R_l + r_j) + φ_j))]

M は大きさ、Φ は円錐の半頂角、φ は位相(原子の位置での波の位相からの差。反射ごとの強度の比較で
確かめた。Fourier 係数の模型 Jbt = 1 の位相は単位胞の原点から測るので、そちらとは約束が違う)。

kaisetsu では超空間群 P62′2′(00γ)(6 回軸に x4 の 1/6 周期の並進、c に垂直な 2 回軸に時間反転)で、
平均のモーメント M0 = M cosΦ(c 軸の向き)と、らせんの振幅 A = M sinΦ で書く。面内の単位ベクトルを
ê1 = a の向き、ê2 = ê1 に垂直(結晶軸の向きの成分で (1, 2, 0)/√3)として、p = A cos 2πφ、
s = A sin 2πφ とすると、cos の係数は p ê1 + s ê2、sin の係数は −s ê1 + p ê2。Dy(原点)はサイト対称で
円のらせんに決まる(振幅 1 つ)。Mn((1/2, 0, z))は面内の 4 成分が対称性で許されるので、FullProf と
同じ円のらせんにするために 2 成分を拘束する。
"""

from __future__ import annotations

import json
import math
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
REF = ROOT / "validation" / "reference" / "dymn6ge6_fullprof.json"
FILES = ("dy.pcr", "dy.dat")
WAVELENGTH = 1.7037
MU_R = 1.28
#: 超空間群の生成元: 6 回軸(x4 の 1/6 周期の並進)と、a 軸に沿った 2 回軸(時間反転つき)
GENERATORS = ("x1-x2,x1,x3,x4+1/6,+1", "x1-x2,-x2,-x3,-x4+1/2,-1")
#: 面内の単位ベクトル(結晶軸の向きの成分)
E1 = np.array([1.0, 0.0, 0.0])
E2 = np.array([1.0, 2.0, 0.0]) / math.sqrt(3.0)


def fullprof_dir() -> Path:
    return Path(os.environ.get("KAISETSU_FULLPROF_DIR", r"C:\FullProf_Suite"))


def example_files() -> list[Path] | None:
    """例題のファイル(無ければ None)。"""
    paths = [fullprof_dir() / "Examples" / name for name in FILES]
    return paths if all(p.exists() for p in paths) else None


def read_dmc(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DMC の形式(FullProf の Ins = 8): 見出し 2 行、「始点 刻み 終点」、強度、標準偏差の順。"""
    lines = path.read_text(encoding="latin-1").splitlines()
    start, step, end = (float(v) for v in lines[2].split()[:3])
    n = round((end - start) / step) + 1
    values = np.array(" ".join(lines[3:]).split(), dtype=np.float64)
    if len(values) != 2 * n:
        raise ValueError(f"{path.name}: 点の数が合いません({len(values)} 個、{n} 点 × 2 のはず)")
    return start + step * np.arange(n), values[:n], values[n:]


def _pair(lines: list[str], start: int) -> tuple[list[float], list[float]]:
    """値の行と、その次の標準不確かさの行。"""
    number = r"-?\d+\.\d+"
    return (
        [float(v) for v in re.findall(number, lines[start])],
        [float(v) for v in re.findall(number, lines[start + 1])],
    )


def run_fullprof() -> dict[str, Any]:
    files = example_files()
    home = fullprof_dir()
    exe = home / "fp2k.exe" if (home / "fp2k.exe").exists() else home / "fp2k"
    if files is None or not exe.exists():
        raise SystemExit(f"FullProf Suite の例題 dy がありません: {home}(KAISETSU_FULLPROF_DIR)")
    with tempfile.TemporaryDirectory(prefix="kaisetsu_fp_") as work:
        for f in files:
            shutil.copy(f, work)
        proc = subprocess.run(
            [str(exe), "dy.pcr"],
            cwd=work,
            capture_output=True,
            text=True,
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=600,
            check=False,
        )
        if proc.returncode != 0 or not (Path(work) / "dy.sum").exists():
            print(proc.stdout[-2000:])
            raise SystemExit("FullProf の実行に失敗しました")
        summary = (Path(work) / "dy.sum").read_text(encoding="latin-1").splitlines()
        out = (Path(work) / "dy.out").read_text(encoding="latin-1").splitlines()

    def find(text: str, first: int = 0) -> int:
        return next(i for i in range(first, len(summary)) if text in summary[i])

    version = ""
    for line in out:
        m = re.search(r"PROGRAM FullProf\.2k \(([^)]*)\)", line)
        if m:
            version = m.group(1).strip()
            break
    cone = find("Magnetic Parameters of the Conical Structure")
    dy_i = next(i for i in range(cone, len(summary)) if summary[i].split()[:1] == ["Dy"])
    mn_i = next(i for i in range(cone, len(summary)) if summary[i].split()[:1] == ["Mn1"])
    dy, dy_esd = _pair(summary, dy_i)
    mn, mn_esd = _pair(summary, mn_i)
    cell_i = find("=> Cell parameters")
    cell = [[float(v) for v in summary[cell_i + 1 + k].split()] for k in (0, 2)]  # a, c
    k_i = find("=> Propagation vectors [K]")
    kz, kz_esd = float(summary[k_i + 2].split()[3]), float(summary[k_i + 3].split()[2])
    b_overall = [float(v) for v in summary[find("=> Overall tem. factor")].split(":")[1].split()]

    def z_of(name: str) -> list[float]:
        line = next(ln for ln in summary if ln.split()[:1] == [name])
        m = re.findall(r"(-?\d+\.(\d+))\(\s*(\d+)\)", line)[2]
        return [float(m[0]), int(m[2]) * 10.0 ** (-len(m[1]))]

    r_line = summary[find("L.S. refinement")]
    rwp, chi2 = (float(v) for v in re.findall(r"Rwp:\s*([\d.]+).*Chi2:\s*([\d.]+)", r_line)[0])
    magnetic_r = float(summary[find("Magnetic R-factor")].split(":")[1])
    # 磁気の相の反射の表(最後のサイクル)。IVK = 0 が主反射、1 が +k、2 が −k の衛星
    rows: list[dict[str, Any]] = []
    header: list[str] | None = None
    for line in out:
        if "No.  Code" in line and "IVK" in line:
            header = line.split()
            continue
        parts = line.split()
        if header is None or len(parts) != len(header) or not parts[0].isdigit():
            continue
        row = dict(zip(header, parts, strict=True))
        if int(row["No."]) == 1:
            rows = []  # サイクルごとに表が出る。最後のものを残す
        rows.append(
            {
                "hkl": [int(row["H"]), int(row["K"]), int(row["L"])],
                "m": {0: 0, 1: 1, 2: -1}[int(row["IVK"])],
                "multiplicity": int(row["Mult"]),
                "two_theta": float(row["2theta/TOF"]),
                "i_calc": float(row["Icalc"]),
                "corr": float(row["CORR"]),
            }
        )
    strongest = max(r["i_calc"] for r in rows)
    return {
        "source": "FullProf.2k(fp2k)で例題 dy(DyMn6Ge6、11 K、DMC)を精密化した結果(.sum、.out)",
        "fullprof_version": version,
        "wavelength": WAVELENGTH,
        "mu_r": MU_R,
        "cell": {"a": cell[0], "c": cell[1]},
        "k_z": [kz, kz_esd],
        "b_overall": b_overall,
        "dy": {"moment": [dy[0], dy_esd[0]], "cone_angle": [dy[1], dy_esd[1]]},
        "mn": {
            "moment": [mn[0], mn_esd[0]],
            "cone_angle": [mn[1], mn_esd[1]],
            "phase": [mn[2], mn_esd[2]],
            "z": z_of("Mn"),
        },
        "ge3_z": z_of("Ge3"),
        "rwp": rwp,
        "chi2": chi2,
        "magnetic_r": magnetic_r,
        "n_magnetic_reflections": len(rows),
        # 計算強度が最大の 2% を超える磁気反射(主反射と衛星)
        "reflections": [r for r in rows if r["i_calc"] > 0.02 * strongest],
    }


def cone_components(moment: float, cone_deg: float, phase: float = 0.0) -> dict[str, Any]:
    """円錐の模型の (M, Φ, φ) を、平均のモーメントとらせんの Fourier 係数にする。

    係数は結晶軸の向きの成分 [μB]。
    """
    amplitude = moment * math.sin(math.radians(cone_deg))
    p = amplitude * math.cos(2 * math.pi * phase)
    s = amplitude * math.sin(2 * math.pi * phase)
    return {
        "moment": [0.0, 0.0, moment * math.cos(math.radians(cone_deg))],
        "moment_cos": [p * E1 + s * E2],
        "moment_sin": [-s * E1 + p * E2],
    }


def _structure(
    cell: tuple[float, float],
    kz: float,
    z_mn: float,
    z_ge3: float,
    b_overall: float,
    dy: dict[str, Any],
    mn: dict[str, Any],
) -> Any:
    from kaisetsu.api import AtomSite, Lattice, Structure, superspace_group

    sg, mod = superspace_group(GENERATORS, [0.0, 0.0, kz], name="P62'2'(00g)")
    u = b_overall / (8 * math.pi**2)
    return Structure(
        Lattice.from_parameters([cell[0], cell[0], cell[1], 90.0, 90.0, 120.0]),
        sg,
        [
            # Dy3+ の基底状態 ⁶H₁₅/₂ のランデの g 因子は 4/3
            AtomSite("Dy", "Dy3+", [0.0, 0.0, 0.0], u_iso=u, lande_g=4.0 / 3.0, **dy),
            AtomSite("Mn", "Mn2+", [0.5, 0.0, z_mn], u_iso=u, **mn),
            AtomSite("Ge1", "Ge", [1 / 3, 2 / 3, 0.5], u_iso=u),
            AtomSite("Ge2", "Ge", [1 / 3, 2 / 3, 0.0], u_iso=u),
            AtomSite("Ge3", "Ge", [0.0, 0.0, z_ge3], u_iso=u),
        ],
        name="DyMn6Ge6",
        modulation=mod,
    )


def fullprof_model(ref: dict[str, Any]) -> Any:
    """FullProf の精密化の結果の値で作った kaisetsu の構造(反射ごとの強度の比較用)。"""
    return _structure(
        (ref["cell"]["a"][0], ref["cell"]["c"][0]),
        ref["k_z"][0],
        ref["mn"]["z"][0],
        ref["ge3_z"][0],
        ref["b_overall"][0],
        cone_components(ref["dy"]["moment"][0], ref["dy"]["cone_angle"][0]),
        cone_components(ref["mn"]["moment"][0], ref["mn"]["cone_angle"][0], ref["mn"]["phase"][0]),
    )


def kaisetsu_project(ref: dict[str, Any], data_path: Path) -> Any:
    """例題のデータと、丸めた出発値の円錐らせんの模型のプロジェクト(精密化の前)。"""
    from kaisetsu.api import CWInstrument, PowderData, Project, Radiation, SampleGeometry
    from kaisetsu.pattern.instrument import GeometryKind

    # 出発値は丸めた値(FullProf の結果そのものからは始めない)。全体の温度因子は例題と同じく
    # 原子で共通にして固定する(分解能の低いデータ)
    structure = _structure(
        (5.206, 8.150),
        0.165,
        0.25,
        0.345,
        0.9,
        cone_components(7.6, -58.0),
        cone_components(2.0, 240.0, 0.51),
    )
    x, y, sigma = read_dmc(data_path)
    keep = x <= 82.6  # 例題の除外領域(82.6° より上)
    project = Project("DyMn6Ge6 11 K")
    project.add_phase(structure, name="D")
    project.add_histogram(
        PowderData(x[keep], y[keep], 1.0 / sigma[keep] ** 2, name="dy"),  # 3 番目は重み 1/σ²
        CWInstrument(Radiation.neutron(ref["wavelength"]), u=1.8, v=-1.5, w=0.45),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER, mu_r=ref["mu_r"]),
        n_background=10,
    )
    project.build_parameters()
    # Mn のらせんを円にする(FullProf の円錐の模型と同じ自由度): sin の係数を cos の係数に従わせる
    r3 = math.sqrt(3.0)
    project.tie("D:Mn:mxs1", ["D:Mn:mxc1", "D:Mn:myc1"], [1 / r3, -2 / r3])
    project.tie("D:Mn:mys1", ["D:Mn:mxc1", "D:Mn:myc1"], [2 / r3, -1 / r3])
    return project


def refine_with_kaisetsu(
    ref: dict[str, Any], data_path: Path, *, asymmetry: bool = True
) -> dict[str, Any]:
    from kaisetsu.refine.recipe import standard_recipe

    project = kaisetsu_project(ref, data_path)
    standard_recipe("*", "h*", adp=False, asymmetry=asymmetry).run(project)
    p = project.params
    rf = project.rfactors()["total"]

    def pair(name: str) -> tuple[float, float]:
        return float(p[name].value), float(p[name].esd or 0.0)

    # Mn のらせん: cos の係数 (X, Y, 0) = p ê1 + s ê2 → s = √3 Y / 2、p = X − Y / 2
    x_c, y_c = pair("D:Mn:mxc1"), pair("D:Mn:myc1")
    s = math.sqrt(3.0) * y_c[0] / 2
    amp_p = x_c[0] - y_c[0] / 2
    mn_helix = math.hypot(amp_p, s)
    dy_m0, dy_helix, mn_m0 = pair("D:Dy:mz"), pair("D:Dy:mxc1"), pair("D:Mn:mz")
    return {
        "project": project,
        "dy": {"m0": dy_m0, "helix": dy_helix, "moment": math.hypot(dy_m0[0], dy_helix[0])},
        "mn": {
            "m0": mn_m0,
            "helix": mn_helix,
            "moment": math.hypot(mn_m0[0], mn_helix),
            # Dy のらせんに対する位相(1 周期を 1 として。0.5 ずらすと振幅の符号が変わるだけ)
            "phase": math.atan2(s, amp_p) / (2 * math.pi),
            "phase_esd": math.sqrt(3.0) / 2 * y_c[1] / (2 * math.pi * mn_helix),
        },
        "k_z": pair("D:mod:qz"),
        "cell": {"a": pair("D:cell:a"), "c": pair("D:cell:c")},
        "mn_z": pair("D:Mn:z"),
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
    fp_dy = cone_components(ref["dy"]["moment"][0], ref["dy"]["cone_angle"][0])
    fp_mn_amp = ref["mn"]["moment"][0] * math.sin(math.radians(ref["mn"]["cone_angle"][0]))
    fp_mn_m0 = ref["mn"]["moment"][0] * math.cos(math.radians(ref["mn"]["cone_angle"][0]))
    for asymmetry in (True, False):
        mine = refine_with_kaisetsu(ref, files[1], asymmetry=asymmetry)
        print(f"\n非対称の補正 {'あり' if asymmetry else 'なし'}:")

        def row(label: str, fp: str, k: str) -> None:
            print(f"  {label:34s}{fp:22s}{k}")

        row("", "FullProf", "kaisetsu")
        row(
            "Dy の大きさ [μB]",
            f"{ref['dy']['moment'][0]:.3f} ± {ref['dy']['moment'][1]:.3f}",
            f"{mine['dy']['moment']:.3f}",
        )
        row(
            "Dy の c 成分(平均)[μB]",
            f"{fp_dy['moment'][2]:.3f}",
            f"{mine['dy']['m0'][0]:.3f} ± {mine['dy']['m0'][1]:.3f}",
        )
        row(
            "Dy のらせんの振幅 [μB]",
            f"{ref['dy']['moment'][0] * math.sin(math.radians(ref['dy']['cone_angle'][0])):.3f}",
            f"{mine['dy']['helix'][0]:.3f} ± {mine['dy']['helix'][1]:.3f}",
        )
        row(
            "Mn の大きさ [μB]",
            f"{ref['mn']['moment'][0]:.3f} ± {ref['mn']['moment'][1]:.3f}",
            f"{mine['mn']['moment']:.3f}",
        )
        row(
            "Mn の c 成分(平均)[μB]",
            f"{fp_mn_m0:.3f}",
            f"{mine['mn']['m0'][0]:.3f} ± {mine['mn']['m0'][1]:.3f}",
        )
        row("Mn のらせんの振幅 [μB]", f"{abs(fp_mn_amp):.3f}", f"{mine['mn']['helix']:.3f}")
        row(
            "Mn の位相(0.5 を法として)",
            f"{ref['mn']['phase'][0] % 0.5:.4f} ± {ref['mn']['phase'][1]:.4f}",
            f"{mine['mn']['phase'] % 0.5:.4f} ± {mine['mn']['phase_esd']:.4f}",
        )
        row(
            "k_z",
            f"{ref['k_z'][0]:.5f} ± {ref['k_z'][1]:.5f}",
            f"{mine['k_z'][0]:.5f} ± {mine['k_z'][1]:.5f}",
        )
        for axis in ("a", "c"):
            row(
                f"{axis} [Å]",
                f"{ref['cell'][axis][0]:.5f} ± {ref['cell'][axis][1]:.5f}",
                f"{mine['cell'][axis][0]:.5f} ± {mine['cell'][axis][1]:.5f}",
            )
        row("Rwp [%]", f"{ref['rwp']:.2f}", f"{100 * mine['rwp']:.2f}")
        row("χ²", f"{ref['chi2']:.1f}", f"{mine['chi2']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
