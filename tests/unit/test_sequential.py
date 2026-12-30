"""逐次精密化: 格子定数が少しずつ変わる合成データ列を順に精密化し、表に出す。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PhaseContribution,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    SpaceGroup,
    Structure,
    calculate_pattern,
)
from kaisetsu.io.readers import read_powder_data
from kaisetsu.refine.sequential import read_like, refine_sequence


def test_refine_sequence_tracks_lattice(tmp_path: Path) -> None:
    inst = CWInstrument(Radiation.xray(1.5406), w=0.004, s_l=0.01, h_l=0.01, polarization=0.7)
    x = np.arange(20.0, 80.0, 0.03)
    bkg = ChebyshevBackground([60.0, -5.0], 20.0, 80.0)
    rng = np.random.default_rng(1)
    a_values = [4.000, 4.004, 4.008, 4.012]
    paths = []
    for i, a in enumerate(a_values):
        st = Structure(Lattice.cubic(a), SpaceGroup.from_symbol("P m -3 m"),
                       [AtomSite("Ni", "Ni", [0, 0, 0], u_iso=0.006)])  # fmt: skip
        y = calculate_pattern(
            x, [PhaseContribution(st, scale=40.0)], inst, SampleGeometry(), bkg
        ).y_calc
        y = rng.poisson(y).astype(float)
        p = tmp_path / f"T{i}.xy"
        np.savetxt(p, np.column_stack([x, y]))
        paths.append(p)
    proj = Project("seq")
    proj.add_phase(
        Structure(Lattice.cubic(4.0), SpaceGroup.from_symbol("P m -3 m"),
                  [AtomSite("Ni", "Ni", [0, 0, 0], u_iso=0.006)]),
        name="Ni",
    )  # fmt: skip
    first = PowderData(*np.loadtxt(paths[0]).T)
    proj.add_histogram(first, inst, SampleGeometry(), n_background=2)
    proj.phase_contribution(0, "Ni").scale = 40.0
    proj.build_parameters()
    proj.vary("h0:bkg:*", "h0:Ni:scale", "Ni:cell:a", "h0:inst:zero")
    msgs: list[str] = []
    res = refine_sequence(proj, paths, params=["Ni:cell:a", "h0:inst:zero"], progress=msgs.append)
    assert len(res.rows) == 4 and all(r.ok for r in res.rows)
    a_fit = res.column("Ni:cell:a")
    assert np.allclose(a_fit, a_values, atol=5e-4)
    assert len(msgs) == 4 and "Rwp" in msgs[0]
    out = res.to_csv(tmp_path / "seq.csv")
    text = out.read_text(encoding="utf-8-sig").splitlines()
    assert text[0].startswith("name,ok,Rwp,chi2,Ni:cell:a")
    assert len(text) == 5
    assert "T0" in res.summary()
    # 読めないファイルは失敗として記録され、処理は続く
    bad = tmp_path / "broken.xy"
    bad.write_text("garbage\n", encoding="utf-8")
    res2 = refine_sequence(proj, [bad, paths[1]], params=["Ni:cell:a"])
    assert not res2.rows[0].ok and res2.rows[1].ok


def test_refine_sequence_decides_the_weights_for_each_data_set(tmp_path: Path) -> None:
    """重みを計算値から作るかどうかは、データごとに決め直す。

    最初のデータ(カウントが少ない)で標準の手順が入れた切り替えを、カウントの十分なデータにも
    そのまま使っていた。そのデータでは、モデルに無いピークに引きずられにくい観測からの重みに戻す。
    """
    inst = CWInstrument(Radiation.xray(1.5406), w=0.004, s_l=0.01, h_l=0.01, polarization=0.7)
    x = np.arange(20.0, 80.0, 0.03)
    st = Structure(Lattice.cubic(4.0), SpaceGroup.from_symbol("P m -3 m"),
                   [AtomSite("Ni", "Ni", [0, 0, 0], u_iso=0.006)])  # fmt: skip
    flat = ChebyshevBackground([0.0], 20.0, 80.0)
    peaks = calculate_pattern(
        x, [PhaseContribution(st, scale=1.0)], inst, SampleGeometry(), flat
    ).y_calc
    peaks = peaks / peaks.max()
    rng = np.random.default_rng(2)
    paths = []
    for i, (height, level) in enumerate([(80.0, 0.5), (20000.0, 200.0), (80.0, 0.5)]):
        y = rng.poisson(height * peaks + level).astype(float)
        p = tmp_path / f"S{i}.xy"
        np.savetxt(p, np.column_stack([x, y]), fmt="%.4f %d")
        paths.append(p)
    proj = Project("seq")
    proj.add_phase(st, name="Ni")
    first = PowderData(*np.loadtxt(paths[0]).T)
    proj.add_histogram(first, inst, SampleGeometry(), n_background=2)
    proj.build_parameters()
    proj.vary("h0:bkg:*", "h0:Ni:scale")
    h = proj.histograms[0]
    h.model_weights = True  # 最初のデータで標準の手順が入れた状態
    flags: list[bool] = []
    res = refine_sequence(
        proj, paths, params=["h0:Ni:scale"], progress=lambda _m: flags.append(h.model_weights)
    )
    assert all(r.ok for r in res.rows)
    assert flags == [True, False, True]
    # 入っていなかったプロジェクトでは、カウントの少ないデータでも入れない
    h.model_weights = False
    flags.clear()
    refine_sequence(
        proj, paths[:1], params=["h0:Ni:scale"], progress=lambda _m: flags.append(h.model_weights)
    )
    assert flags == [False]


def _banks(path: Path, *numbers: int) -> Path:
    """番号 n のバンクの強度が 100 n の GSAS 形式のファイル。"""
    text = "title\n"
    for n in numbers:
        text += f"BANK {n} 4 1 CONST 2400 5 0 0\n" + f" 1{100 * n:6d}" * 4 + "\n"
    path.write_text(text, encoding="latin-1")
    return path


def test_the_same_bank_is_read_from_the_following_files(tmp_path: Path) -> None:
    """続きのファイルからは、並び順でなく番号が同じバンクを読む。無ければ断る。"""
    first = _banks(tmp_path / "a.gsa", 2, 3)
    reference = dict(read_powder_data(first, bank=2).metadata)  # バンク 3
    more = _banks(tmp_path / "b.gsa", 1, 2, 3)
    assert read_like(more, reference).y[0] == 300.0  # 以前は、上から 2 番目のバンク 2
    with pytest.raises(ValueError, match=r"バンク 3 .*バンク 1, 2"):
        read_like(_banks(tmp_path / "c.gsa", 1, 2), reference)
    # 番号の分からない古いプロジェクトでは、これまでどおり並び順
    old = {k: v for k, v in reference.items() if k not in ("bank_number", "path")}
    assert read_like(more, old).y[0] == 200.0
    # 1 バンクだけのファイルが続くとき、番号は測定の通し番号などのことがある
    single = dict(read_powder_data(_banks(tmp_path / "d.gsa", 5)).metadata)
    assert read_like(_banks(tmp_path / "e.gsa", 6), single).y[0] == 600.0
