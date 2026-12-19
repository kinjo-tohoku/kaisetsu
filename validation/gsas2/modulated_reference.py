"""GSAS-II の変調構造(位置の変調、(3+1) 次元)の構造因子の参照値を作る。

使い方(kaisetsu の環境から):
    uv run python validation/gsas2/modulated_reference.py

内部で gsas2main の Python を subprocess で呼ぶ。手で書いた合成の msCIF(下の CASES)を GSAS-II に
読ませ、模擬の粉末パターンを 0 サイクルで計算して、主反射と衛星反射の一覧(h k l m、多重度、d)と
Fc² を validation/reference/modulated_gsas2.json に書く。テストは
tests/validation/test_gsas2_modulated.py。

GSAS-II は超空間群の操作を記号(`_space_group_ssg_name`)から自分の表で作り、CIF に書いた操作は
使わない。kaisetsu は CIF の操作を使う。ここの操作の並びは、同じ記号の公開の msCIF(JANA が書いた
もの)にある並びと同じにしてある。GSAS-II の CIF の読み込みは、変調の項と係数が 1 つの loop_ に
あることを前提にしている。

中性子のケースは、GSAS-II の表の散乱長も書き出す(Te は GSAS-II が 5.68 fm、kaisetsu が 5.80 fm で、
そのまま比べると変調と関係のない 2% の差が出る)。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "validation" / "reference" / "modulated_gsas2.json"
INST = {
    "xray": ROOT / "data" / "public" / "pbso4" / "INST_XRY.PRM",
    "neutron": ROOT / "data" / "public" / "pbso4" / "inst_d1a.prm",
}
#: 衛星反射の次数の上限
MAX_ORDER = 2

#: ケース: 超空間群の記号と操作、格子、変調ベクトル、原子(ラベル、元素、座標、U)、変調の係数
#: (ラベル → 高調波ごとの [cos x, y, z, sin x, y, z])。U が 6 個なら異方性(U11 U22 U33 U12 U13 U23)
CASES: list[dict[str, object]] = [
    {
        # 鏡映面(y = 1/4)の上の原子と一般位置の原子。鏡映面の上では y の変調は 0
        "name": "monoclinic_mirror",
        "ssg": "P21/m(a0g)00",
        "operations": [
            "x1,x2,x3,x4",
            "-x1,1/2+x2,-x3,-x4",
            "-x1,-x2,-x3,-x4",
            "x1,1/2-x2,x3,x4",
        ],
        "radiation": "xray",
        "two_theta": [5.0, 70.0],
        "cell": [5.1, 4.2, 8.3, 90.0, 97.0, 90.0],
        "q": [0.137, 0.0, 0.283],
        "atoms": [
            ["Si1", "Si", [0.2476, 0.25, 0.7615], [0.0098, 0.0121, 0.0165, 0.0, 0.0015, 0.0]],
            ["O1", "O", [0.12, 0.06, 0.31], 0.011],
            ["Na1", "Na", [0.41, 0.58, 0.12], 0.015],
        ],
        "waves": {
            "Si1": [
                [0.012, 0.0, -0.004, -0.009, 0.0, 0.006],
                [0.003, 0.0, 0.001, -0.002, 0.0, 0.002],
            ],
            "O1": [
                [0.008, 0.013, -0.006, -0.011, 0.004, 0.009],
                [-0.002, 0.001, 0.003, 0.002, -0.003, 0.001],
            ],
            "Na1": [[-0.007, 0.005, 0.01, 0.006, -0.012, 0.003]],
        },
    },
    {
        # 映進面と 2 回らせん軸。変調ベクトルの成分が 1 を超える取り方、高調波 3 本
        "name": "monoclinic_glide",
        "ssg": "P21/c(a0g)00",
        "operations": [
            "x1,x2,x3,x4",
            "-x1,1/2+x2,1/2-x3,-x4",
            "-x1,-x2,-x3,-x4",
            "x1,1/2-x2,1/2+x3,x4",
        ],
        "radiation": "xray",
        "two_theta": [4.0, 50.0],
        "cell": [7.3, 9.4, 6.1, 90.0, 104.0, 90.0],
        "q": [0.211, 0.0, -1.137],
        "atoms": [
            ["C1", "C", [0.061, 0.334, 0.342], [0.021, 0.018, 0.025, 0.002, 0.006, -0.003]],
            ["O1", "O", [0.37, 0.12, 0.08], 0.02],
            ["N1", "N", [0.72, 0.41, 0.63], 0.017],
        ],
        "waves": {
            "C1": [
                [-0.0135, 0.0119, 0.0055, 0.0211, 0.0109, -0.0036],
                [-0.0021, -0.0006, -0.0006, 0.0012, 0.0009, -0.0008],
                [-0.0017, 0.0, 0.0004, -0.0001, -0.0005, 0.0013],
            ],
            "O1": [[0.009, -0.014, 0.006, 0.004, 0.008, -0.011]],
            "N1": [
                [0.006, 0.003, -0.012, -0.008, 0.01, 0.002],
                [0.002, -0.001, 0.001, 0.0, 0.002, -0.003],
            ],
        },
    },
    {
        # 体心の直方晶。x4 の半周期の並進を伴う操作(記号の s)。中性子、重い元素
        "name": "orthorhombic_shift",
        "ssg": "Imma(00g)s00",
        "operations": [
            "x1,x2,x3,x4",
            "-x1,x2,x3,1/2+x4",
            "x1,1/2-x2,x3,x4",
            "-x1,1/2-x2,x3,1/2+x4",
            "-x1,-x2,-x3,-x4",
            "x1,-x2,-x3,1/2-x4",
            "-x1,1/2+x2,-x3,-x4",
            "x1,1/2+x2,-x3,1/2-x4",
            "1/2+x1,1/2+x2,1/2+x3,x4",
            "1/2-x1,1/2+x2,1/2+x3,1/2+x4",
            "1/2+x1,-x2,1/2+x3,x4",
            "1/2-x1,-x2,1/2+x3,1/2+x4",
            "1/2-x1,1/2-x2,1/2-x3,-x4",
            "1/2+x1,1/2-x2,1/2-x3,1/2-x4",
            "1/2-x1,x2,1/2-x3,-x4",
            "1/2+x1,x2,1/2-x3,1/2-x4",
        ],
        "radiation": "neutron",
        "two_theta": [8.0, 100.0],
        "cell": [5.6, 14.8, 5.4, 90.0, 90.0, 90.0],
        "q": [0.0, 0.0, 0.588],
        "atoms": [
            ["Nb1", "Nb", [0.13, 0.11, 0.27], 0.006],
            ["Te1", "Te", [0.31, 0.36, 0.08], [0.008, 0.011, 0.007, 0.001, -0.002, 0.003]],
        ],
        "waves": {
            "Nb1": [
                [0.011, -0.006, 0.009, 0.004, 0.012, -0.008],
                [0.002, 0.003, -0.001, -0.003, 0.001, 0.002],
            ],
            "Te1": [[-0.008, 0.007, 0.012, 0.01, -0.004, 0.005]],
        },
    },
]


def cif_text(case: dict[str, object]) -> str:
    """ケースを msCIF の文字列にする(項と係数は 1 つの loop_、ID なし)。"""
    a, b, c, al, be, ga = case["cell"]  # type: ignore[misc]
    qx, qy, qz = case["q"]  # type: ignore[misc]
    n_harmonics = max(len(w) for w in case["waves"].values())  # type: ignore[attr-defined]
    lines = [
        f"data_{case['name']}",
        f"_space_group_ssg_name '{case['ssg']}'",
        f"_cell_length_a {a}",
        f"_cell_length_b {b}",
        f"_cell_length_c {c}",
        f"_cell_angle_alpha {al}",
        f"_cell_angle_beta {be}",
        f"_cell_angle_gamma {ga}",
        "_cell_modulation_dimension 1",
        "loop_",
        "_cell_wave_vector_seq_id",
        "_cell_wave_vector_x",
        "_cell_wave_vector_y",
        "_cell_wave_vector_z",
        f"1 {qx} {qy} {qz}",
        "loop_",
        "_space_group_symop_ssg_id",
        "_space_group_symop_ssg_operation_algebraic",
        *[f"{i} {op}" for i, op in enumerate(case["operations"], 1)],  # type: ignore[call-overload]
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
    aniso = []
    for label, element, (x, y, z), u in case["atoms"]:  # type: ignore[attr-defined]
        if isinstance(u, list):
            u_eq = (u[0] + u[1] + u[2]) / 3.0  # 表示用(計算には異方性の値を使う)
            lines.append(f"{label} {element} {x} {y} {z} 1 Uani {u_eq:.5f}")
            aniso.append(f"{label} " + " ".join(str(v) for v in u))
        else:
            lines.append(f"{label} {element} {x} {y} {z} 1 Uiso {u}")
    if aniso:
        lines += ["loop_", "_atom_site_aniso_label"]
        lines += [f"_atom_site_aniso_U_{ij}" for ij in ("11", "22", "33", "12", "13", "23")]
        lines += aniso
    lines += [
        "loop_",
        "_atom_site_Fourier_wave_vector_seq_id",
        "_atom_site_Fourier_wave_vector_x",
        "_atom_site_Fourier_wave_vector_y",
        "_atom_site_Fourier_wave_vector_z",
        *[f"{n} {n * qx} {n * qy} {n * qz}" for n in range(1, n_harmonics + 1)],
        "loop_",
        "_atom_site_displace_Fourier_atom_site_label",
        "_atom_site_displace_Fourier_axis",
        "_atom_site_displace_Fourier_wave_vector_seq_id",
        "_atom_site_displace_Fourier_param_cos",
        "_atom_site_displace_Fourier_param_sin",
    ]
    for label, waves in case["waves"].items():  # type: ignore[attr-defined]
        for n, row in enumerate(waves, start=1):
            for k, axis in enumerate("xyz"):
                lines.append(f"{label} {axis} {n} {row[k]} {row[k + 3]}")
    return "\n".join(lines) + "\n"


def _inner() -> None:
    """gsas2main の Python で実行される部分。"""
    import tempfile

    g2dir = os.environ.get("KAISETSU_GSAS2_DIR", str(Path.home() / "gsas2main" / "GSAS-II"))
    sys.path.insert(0, g2dir)
    os.environ["GSASII_QUIET"] = "1"
    import numpy as np
    from GSASII import GSASIIscriptable as G2sc  # type: ignore[import-not-found]
    from GSASII import atmdata  # type: ignore[import-not-found]

    cases = json.loads(sys.argv[sys.argv.index("--inner") + 1])
    inst = json.loads(sys.argv[sys.argv.index("--inner") + 2])
    out = []
    for case in cases:
        print(f"case {case['name']} ({case['ssg']})", file=sys.stderr, flush=True)
        work = tempfile.mkdtemp(prefix="kaisetsu_mod_")
        path = os.path.join(work, f"{case['name']}.cif")
        Path(path).write_text(case["cif"], encoding="utf-8")
        gpx = G2sc.G2Project(newgpx=os.path.join(work, "mod.gpx"))
        tmin, tmax = case["two_theta"]
        hist = gpx.add_simulated_powder_histogram(
            "sim", inst[case["radiation"]], tmin, tmax, Tstep=0.02
        )
        phase = gpx.add_phase(path, phasename=case["name"], histograms=[hist], fmthint="CIF")
        general = phase.data["General"]
        assert general.get("Super"), "変調構造として読まれていません"
        general["SuperVec"][2] = case["max_order"]
        hist.set_refinements({"Sample Parameters": ["Scale"]})
        gpx.set_Controls("cycles", 0)
        gpx.refine()
        refl = next(iter(hist.reflections().values()))
        rl = np.asarray(refl["RefList"], dtype=float)
        params = hist.data["Instrument Parameters"][0]
        wavelength = params["Lam1"][1] if "Lam1" in params else params["Lam"][1]
        # GSAS-II の表の中性子の散乱長 [fm](元は 10⁻¹² cm)。kaisetsu の表と違う元素がある
        lengths = {
            element: 10.0 * float(atmdata.AtmBlens[element + "_"]["SL"][0])
            for _label, element, _xyz, _u in case["atoms"]
        }
        out.append(
            {
                **case,
                "wavelength": float(wavelength),
                "scattering_length_fm": lengths if case["radiation"] == "neutron" else {},
                "gsas2_ssg": str(general["SGData"]["SpGrp"]) + str(general["SuperSg"]),
                "hkl": rl[:, :3].astype(int).tolist(),
                "satellite": rl[:, 3].astype(int).tolist(),
                "multiplicity": rl[:, 4].astype(int).tolist(),
                "d": rl[:, 5].tolist(),
                "f2": rl[:, 10].tolist(),
            }
        )
    try:
        from GSASII import GSASIIpath  # type: ignore[import-not-found]

        version = str(GSASIIpath.GetVersionNumber())
    except Exception as exc:  # 版の取り方は GSAS-II の版で変わる
        version = repr(exc)
    print("VERSION:" + version)
    print("JSON:" + json.dumps(out))


def main() -> int:
    if "--inner" in sys.argv:
        _inner()
        return 0
    sys.path.insert(0, str(Path(__file__).parent))
    from run_gsas2 import gsas2_python

    py = gsas2_python()
    env = dict(os.environ)
    # conda 環境の DLL を見つけられるように(無いと numpy の行列計算で落ちる)
    env["PATH"] = os.pathsep.join(
        [
            str(py.parent),
            str(py.parent / "Library" / "bin"),
            str(py.parent / "Scripts"),
            env.get("PATH", ""),
        ]
    )
    cases = [{**case, "cif": cif_text(case), "max_order": MAX_ORDER} for case in CASES]
    inst = {key: str(path) for key, path in INST.items()}
    proc = subprocess.run(
        [str(py), "-I", str(Path(__file__)), "--inner", json.dumps(cases), json.dumps(inst)],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise SystemExit("GSAS-II の実行に失敗しました")
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("JSON:"))
    done = json.loads(line[len("JSON:") :])
    version = next(
        (ln[len("VERSION:") :] for ln in proc.stdout.splitlines() if ln.startswith("VERSION:")), ""
    )
    REF.write_text(
        json.dumps(
            {
                "source": "GSAS-II の (3+1) 次元の構造因子(模擬の粉末パターン、0 サイクル)",
                "gsas2_version": version,
                "unit": "Fc²(X 線は電子の数の 2 乗、中性子は (10^-12 cm)^2)",
                "note": "衛星反射の次数は 2 まで。多重度と d は GSAS-II の反射の一覧のもの",
                "cases": done,
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"書き出し: {REF}({len(done)} ケース)")
    for c in done:
        n_sat = sum(1 for m in c["satellite"] if m != 0)
        print(f"  {c['name']}: 反射 {len(c['hkl'])} 本(衛星 {n_sat} 本)、{c['gsas2_ssg']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
