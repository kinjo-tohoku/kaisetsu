"""GSAS-II の磁気構造因子(GSASIIstrMath.MagStructureFactor2)の参照値を作る。

使い方(kaisetsu の環境から):
    uv run python validation/gsas2/magnetic_reference.py

内部で gsas2main の Python を subprocess で呼ぶ。磁気空間群の操作(時間反転つき)は spglib の
データベースから BNS 番号で取り、magCIF にして GSAS-II に読ませ、定波長中性子の模擬パターンを
0 サイクルで計算して、反射ごとの磁気の F² と磁気形状因子の値を
validation/reference/magnetic_structure_factors.json に書く。
テストは tests/validation/test_gsas2_magnetic.py。

GSAS-II の磁気相は磁性原子だけを持ち、F² は磁気散乱だけ(核は別の相)。単位は (10⁻¹² cm)²。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "validation" / "reference" / "magnetic_structure_factors.json"
INST = ROOT / "data" / "public" / "pbso4" / "inst_d1a.prm"

#: ケース: BNS 番号、GSAS-II に渡す親の空間群の名前、格子、磁性原子
#: (ラベル、イオン、座標、U_iso、モーメントの結晶軸成分 [μB])。
#: orthogonal が真のケース(軸が直交)は kaisetsu と一致する。偽のケース(単斜・六方の一般位置)は、
#: GSAS-II 5.7.4 の式が散乱ベクトルの向きに B h(正しくは Bᵀ h)、モーメントの向きに逆格子の計量を
#: 正規化した行列を使っていて、対称性で等価な反射の F² が等しくならないので、突き合わせには使わない
#: (記録として残す。docs/validation/magnetic_structure.md)
CASES: list[dict[str, object]] = [
    {
        # MnF2(ルチル型)の反強磁性: Mn (0,0,0) と (1/2,1/2,1/2) が c 軸に沿って逆向き
        "name": "MnF2",
        "bns": "136.499",
        "parent": "P 42/m n m",
        "orthogonal": True,
        "cell": [4.8734, 4.8734, 3.3103, 90.0, 90.0, 90.0],
        "atoms": [["Mn1", "Mn2+", [0.0, 0.0, 0.0], 0.005, [0.0, 0.0, 5.0]]],
    },
    {
        # 直方晶 Pn'ma'(LaMnO3 の A 型反強磁性と同じ群)の一般位置、モーメントは 3 成分とも
        "name": "orthorhombic_general",
        "bns": "62.448",
        "parent": "P n m a",
        "orthogonal": True,
        "cell": [5.7, 7.7, 5.5, 90.0, 90.0, 90.0],
        "atoms": [["Mn1", "Mn3+", [0.12, 0.23, 0.34], 0.006, [1.5, -2.0, 3.0]]],
    },
    {
        # 正方晶の一般位置(4 回軸が a と b の成分を入れ替える)
        "name": "tetragonal_general",
        "bns": "123.345",
        "parent": "P 4/m m m",
        "orthogonal": True,
        "cell": [4.1, 4.1, 6.3, 90.0, 90.0, 90.0],
        "atoms": [["Fe1", "Fe3+", [0.13, 0.27, 0.19], 0.005, [1.2, -0.7, 2.1]]],
    },
    {
        # 立方晶 P4'32' の一般位置(3 回軸が 3 成分を巡回させる。像は 24 個)。反転のある立方晶
        # (操作 48 個)は、CIF の操作をそのまま使う経路で GSAS-II の反射の生成が落ちるので使わない
        "name": "cubic_general",
        "bns": "207.42",
        "parent": "P 4 3 2",
        "orthogonal": True,
        "cell": [6.0, 6.0, 6.0, 90.0, 90.0, 90.0],
        "atoms": [["Ni1", "Ni2+", [0.11, 0.23, 0.37], 0.004, [0.9, 1.7, -1.3]]],
    },
    {
        "name": "monoclinic_general",
        "bns": "14.79",
        "parent": "P 21/c",
        "orthogonal": False,
        "cell": [5.1, 6.2, 7.3, 90.0, 105.0, 90.0],
        "atoms": [["Fe1", "Fe3+", [0.12, 0.23, 0.34], 0.006, [1.5, -2.0, 3.0]]],
    },
    {
        # 六方晶の P1 に原子 1 個、モーメントは a 軸の向き。手で答えが出せる:
        # (100) の散乱ベクトルは a* の向き(a から 30°)なので、磁気の因子は sin² 30° = 1/4、
        # (010) は b* の向き(a に垂直)なので 1
        "name": "hexagonal_ferromagnet_a",
        "bns": "1.1",
        "parent": "P 1",
        "orthogonal": False,
        "cell": [5.3, 5.3, 8.1, 90.0, 90.0, 120.0],
        "atoms": [["Co1", "Co2+", [0.0, 0.0, 0.0], 0.0, [1.0, 0.0, 0.0]]],
    },
    {
        "name": "hexagonal_general",
        "bns": "194.270",
        "parent": "P 63/m m c",
        "orthogonal": False,
        "cell": [5.3, 5.3, 8.1, 90.0, 90.0, 120.0],
        "atoms": [["Co1", "Co2+", [0.11, 0.37, 0.08], 0.004, [1.0, 2.0, 1.5]]],
    },
]


def _inner() -> None:
    """gsas2main の Python で実行される部分。"""
    import tempfile
    from fractions import Fraction

    g2dir = os.environ.get("KAISETSU_GSAS2_DIR", str(Path.home() / "gsas2main" / "GSAS-II"))
    sys.path.insert(0, g2dir)
    os.environ["GSASII_QUIET"] = "1"
    import numpy as np
    import spglib  # type: ignore[import-not-found]
    from GSASII import GSASIIscriptable as G2sc  # type: ignore[import-not-found]

    def triplet(rot: object, trans: object) -> str:
        parts = []
        for i in range(3):
            terms = ""
            for j, ax in enumerate("xyz"):
                v = int(rot[i][j])  # type: ignore[index]
                if v == 1:
                    terms += ("+" if terms else "") + ax
                elif v == -1:
                    terms += "-" + ax
            t = Fraction(float(trans[i])).limit_denominator(12) % 1  # type: ignore[index]
            if t != 0:
                terms += f"+{t.numerator}/{t.denominator}"
            parts.append(terms)
        return ",".join(parts)

    uni_of = {spglib.get_magnetic_spacegroup_type(n).bns_number: n for n in range(1, 1652)}
    cases = json.loads(sys.argv[sys.argv.index("--inner") + 1])
    inst = sys.argv[sys.argv.index("--inner") + 2]
    out = []
    for case in cases:
        print(f"case {case['name']} (BNS {case['bns']})", file=sys.stderr, flush=True)
        kind = spglib.get_magnetic_spacegroup_type(uni_of[case["bns"]]).type
        assert kind in (1, 3), (case["bns"], kind)  # 灰色群(2)と反並進のある群(4)は使わない
        sym = spglib.get_magnetic_symmetry_from_database(uni_of[case["bns"]])
        ops = [
            f"{triplet(r, t)},{'-1' if tr else '+1'}"
            for r, t, tr in zip(
                sym["rotations"], sym["translations"], sym["time_reversals"], strict=True
            )
        ]
        a, b, c, al, be, ga = case["cell"]
        cif = [
            f"data_{case['name']}",
            f"_space_group_magn.number_BNS {case['bns']}",
            f'_space_group_magn.name_BNS "{case["bns"]}"',
            '_space_group_magn.point_group_name "-"',
            f"_parent_space_group.name_H-M_alt '{case['parent']}'",
            f"_cell_length_a {a}",
            f"_cell_length_b {b}",
            f"_cell_length_c {c}",
            f"_cell_angle_alpha {al}",
            f"_cell_angle_beta {be}",
            f"_cell_angle_gamma {ga}",
            "loop_",
            "_space_group_symop_magn_operation.id",
            "_space_group_symop_magn_operation.xyz",
            *[f"{i} {op}" for i, op in enumerate(ops, 1)],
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
            "_atom_site_U_iso_or_equiv",
            *[f"{lab} {ion} {x} {y} {z} 1 {u}" for lab, ion, (x, y, z), u, _m in case["atoms"]],
            "loop_",
            "_atom_site_moment.label",
            "_atom_site_moment.crystalaxis_x",
            "_atom_site_moment.crystalaxis_y",
            "_atom_site_moment.crystalaxis_z",
            *[f"{lab} {m[0]} {m[1]} {m[2]}" for lab, _ion, _xyz, _u, m in case["atoms"]],
        ]
        work = tempfile.mkdtemp(prefix="kaisetsu_mag_")
        path = os.path.join(work, f"{case['name']}.mcif")
        Path(path).write_text("\n".join(cif) + "\n", encoding="utf-8")
        gpx = G2sc.G2Project(newgpx=os.path.join(work, "mag.gpx"))
        hist = gpx.add_simulated_powder_histogram("sim", inst, 10.0, 120.0, Tstep=0.05)
        phase = gpx.add_phase(
            path, phasename=case["name"], histograms=[hist], mag=True, fmthint="CIF"
        )
        general = phase.data["General"]
        assert general["Type"] == "magnetic", general["Type"]
        # CIF の操作をそのまま使うとき(SGFixed)は全部の操作が SGOps に入っている。SGInv が真の
        # ままだと、操作の表を作るところで反転の分を二重に数えて落ちる(計算には使われない)
        general["SGData"]["SGInv"] = False
        hist.set_refinements({"Sample Parameters": ["Scale"]})
        gpx.set_Controls("cycles", 0)
        gpx.refine()
        refl = next(iter(hist.reflections().values()))
        rl = np.asarray(refl["RefList"], dtype=float)
        ff = refl.get("FF", {})
        out.append(
            {
                **case,
                "operations": ops,
                "magcif": cif,
                "hkl": rl[:, :3].astype(int).tolist(),
                "multiplicity": rl[:, 3].astype(int).tolist(),
                "d": rl[:, 4].tolist(),
                "f2_magnetic": rl[:, 9].tolist(),
                "form_factor_ions": list(ff.get("El", [])),
                "form_factor": np.asarray(ff.get("MF")).T.tolist(),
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
    proc = subprocess.run(
        [str(py), "-I", str(Path(__file__)), "--inner", json.dumps(CASES), str(INST)],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        print(proc.stdout[-3000:])
        print(proc.stderr[-3000:])
        raise SystemExit("GSAS-II の実行に失敗しました")
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("JSON:"))
    cases = json.loads(line[len("JSON:") :])
    version = next(
        (ln[len("VERSION:") :] for ln in proc.stdout.splitlines() if ln.startswith("VERSION:")), ""
    )
    REF.write_text(
        json.dumps(
            {
                "source": "GSAS-II GSASIIstrMath.MagStructureFactor2",
                "gsas2_version": version,
                "unit": "磁気の F²、(10^-12 cm)^2",
                "note": "磁気空間群の操作は spglib のデータベースから BNS 番号で取った",
                "cases": cases,
            },
            indent=1,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"書き出し: {REF}({len(cases)} ケース)")
    for c in cases:
        nonzero = sum(1 for v in c["f2_magnetic"] if v > 1e-9)
        print(f"  {c['name']}: 反射 {len(c['hkl'])} 本(磁気強度あり {nonzero} 本)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
