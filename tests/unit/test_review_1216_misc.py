"""コードレビュー(2026-12-16)の MEM・PDF・コマンドラインの回帰テスト。

MI-1(CCP4 の軸の順。指摘は外れで、今の書き方が正しいことの確認)、MI-2(PDF の nan / inf)、
MI-4(MEM の R_F と σ = ∞)、MI-5(I(Q) 変換の実際の Q_min)、MI-6 / MI-8(--phase、--cif)、
MI-11(line_profile の距離。指摘は外れ)。
"""

from __future__ import annotations

from pathlib import Path

import gemmi
import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PDFData,
    PowderData,
    Project,
    Radiation,
    SpaceGroup,
    Structure,
)
from kaisetsu.cli import main
from kaisetsu.io.project import save_project
from kaisetsu.mem import MEMInput, line_profile, run_mem, write_ccp4
from kaisetsu.mem.core import MEMResult
from kaisetsu.pdf.data import read_pdf_data
from kaisetsu.pdf.transform import TransformSettings, transform


# ---------------------------------------------------------------- MI-1: CCP4 の軸の順
def test_gemmi_grid_array_is_indexed_u_v_w() -> None:
    """MI-1: gemmi の格子を NumPy で見た配列は [u, v, w](Fortran 順)で、転置は要らない。"""
    grid = gemmi.FloatGrid(4, 6, 8)
    arr = np.array(grid, copy=False)
    assert arr.shape == (4, 6, 8)
    grid.set_value(1, 2, 3, 7.0)
    assert arr[1, 2, 3] == 7.0 and np.count_nonzero(arr) == 1


def test_ccp4_keeps_axes_on_non_cubic_grid(tmp_path: Path) -> None:
    """MI-1: 3 軸の点数が違う格子でも書け、読み戻すと a, b, c の位置に山が来る。"""
    density = np.zeros((4, 6, 8))
    density[1, 2, 3] = 5.0
    lattice = Lattice(4.0, 6.5, 9.0, 90.0, 100.0, 90.0)
    p = write_ccp4(density, lattice, SpaceGroup.from_symbol("P 1 21/c 1"), tmp_path / "d.ccp4")
    m = gemmi.read_ccp4_map(str(p))
    m.setup(float("nan"))
    g = m.grid
    assert (g.nu, g.nv, g.nw) == (4, 6, 8)
    assert (g.unit_cell.a, g.unit_cell.b, g.unit_cell.c) == pytest.approx((4.0, 6.5, 9.0))
    assert g.get_value(1, 2, 3) == pytest.approx(5.0) and g.get_value(3, 2, 1) == 0.0
    # 分率座標 (1/4, 2/6, 3/8) = a に 1/4、b に 1/3、c に 3/8
    assert g.interpolate_value(gemmi.Fractional(0.25, 2 / 6, 3 / 8)) == pytest.approx(5.0)
    assert np.array_equal(np.array(g, copy=False), density.astype(np.float32))


# ---------------------------------------------------------------- MI-2: PDF の nan / inf
def test_pdf_data_rejects_non_finite_values(tmp_path: Path) -> None:
    """MI-2: G(r) や r に nan / inf があると Rw が nan になる。読み込みで断る。"""
    r = np.arange(1, 21) * 0.1
    g = np.sin(r)
    for bad in (float("nan"), float("inf")):
        gb = g.copy()
        gb[5] = bad
        with pytest.raises(ValueError, match="数値でない"):
            PDFData(r, gb)
        rb = r.copy()
        rb[-1] = bad
        with pytest.raises(ValueError):
            PDFData(rb, g)
    p = tmp_path / "bad.gr"
    rows = [f"{x:.2f} {y:.5f}" for x, y in zip(r, g, strict=True)]
    rows[7] = f"{r[7]:.2f} nan"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="数値でない"):
        read_pdf_data(p)
    # dG の nan はその点の重みが 0 になるだけ(今までどおり読める)
    dg = np.full_like(r, 0.1)
    dg[3] = float("nan")
    ok = PDFData(r, g, dg)
    assert ok.weight[3] == 0.0 and ok.weight[4] == pytest.approx(100.0)


# ---------------------------------------------------------------- MI-4: MEM の R_F
def _result(f_obs: np.ndarray, f_calc: np.ndarray, sigma: np.ndarray | None) -> MEMResult:
    return MEMResult(
        density=np.zeros((4, 4, 4)),
        lattice=Lattice.cubic(4.0),
        spacegroup=SpaceGroup.from_symbol("P1"),
        chi2=1.0,
        entropy=0.0,
        lam=1.0,
        n_iter=1,
        hkl=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64),
        f_obs=f_obs.astype(np.complex128),
        f_calc=f_calc.astype(np.complex128),
        sigma=sigma,
    )


def test_mem_r_factor_skips_unobserved_reflections() -> None:
    """MI-4: σ = ∞(測定範囲の外で観測していない)反射は R_F に数えない。"""
    f_obs = np.array([10.0, 20.0, 50.0])
    f_calc = np.array([9.0, 22.0, 5.0])
    sigma = np.array([0.1, 0.2, np.inf])
    assert _result(f_obs, f_calc, sigma).r_factor() == pytest.approx(3.0 / 30.0)
    # σ を持たない結果(以前の作り方)は全部の反射
    assert _result(f_obs, f_calc, None).r_factor() == pytest.approx(48.0 / 80.0)


def test_run_mem_r_factor_ignores_infinite_sigma() -> None:
    """MI-4: run_mem の結果も同じ(σ = ∞ の反射の F_obs をでたらめにしても R_F は変わらない)。"""
    st = Structure(
        Lattice.cubic(4.0),
        SpaceGroup.from_symbol("P m -3 m"),
        [AtomSite("A", "Na", [0, 0, 0], u_iso=0.02)],
    )
    from kaisetsu.reflections.hkl import generate_reflections
    from kaisetsu.reflections.structure_factor import structure_factors

    refl = generate_reflections(st.lattice, st.spacegroup, 1.2)
    no_anom = dict.fromkeys(st.species_list(), 0j)
    f = structure_factors(st, refl.hkl, Radiation.xray(0.5), anomalous=no_anom)
    sigma = np.full(len(f), 0.05 * float(np.abs(f).max()))
    sigma[-1] = np.inf

    def run(last: complex) -> float:
        f_obs = f.copy()
        f_obs[-1] = last
        inp = MEMInput(st.lattice, st.spacegroup, refl.hkl, f_obs, sigma, 11.0, (12, 12, 12))
        return run_mem(inp, max_outer=6, max_inner=200).r_factor()

    assert run(f[-1]) == pytest.approx(run(40.0 * f[-1]), rel=1e-6)


# ---------------------------------------------------------------- MI-5: 実際の Q_min
def test_transform_records_the_q_min_actually_used() -> None:
    """MI-5: データが設定の Q_min より上から始まるなら、メタデータの qmin はデータの開始 Q。"""
    q = np.arange(1.0, 16.0, 0.02)
    intensity = 100.0 + 20.0 * np.sin(2.5 * q) * np.exp(-0.02 * q * q)
    settings = TransformSettings(composition="Ni", qmin=0.5, qmax=15.0, rmax=10.0, rstep=0.05)
    res = transform(q, intensity, settings)
    meta = res.to_pdf_data("ni").metadata
    assert meta["qmin"] == pytest.approx(1.0)
    assert any("1〜" in line for line in res.log)  # 経過の「フーリエ変換: Q = 1〜…」も実際の範囲
    # データが Q_min より下まであれば設定のまま
    q2 = np.arange(0.2, 16.0, 0.02)
    i2 = 100.0 + 20.0 * np.sin(2.5 * q2) * np.exp(-0.02 * q2 * q2)
    assert transform(q2, i2, settings).to_pdf_data("ni").metadata["qmin"] == pytest.approx(0.5)


# ---------------------------------------------------------------- MI-6 / MI-8: --phase、--cif
def _ni_project(tmp_path: Path, *, with_phase: bool = True) -> Path:
    p = Project()
    x = np.linspace(20.0, 80.0, 1501)
    if with_phase:
        st = Structure(
            Lattice.cubic(3.524),
            SpaceGroup.from_symbol("Fm-3m"),
            [AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)],
            name="Ni",
        )
        p.add_phase(st, name="Ni")
    h = p.add_histogram(
        PowderData(x, np.full_like(x, 10.0), weight=np.ones_like(x)),
        CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.004),
        background=ChebyshevBackground([10.0], 20.0, 80.0),
    )
    if with_phase:
        h.data.y[:] = p.calculate().y_calc
    path = tmp_path / ("ni.kaisetsu.json" if with_phase else "empty.kaisetsu.json")
    save_project(p, path)
    return path


def test_cli_unknown_phase_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """MI-6: --phase に無い相の名前を書いたら、黙って背景だけ精密化せずに断る。"""
    pf = _ni_project(tmp_path)
    out = tmp_path / "out.kaisetsu.json"
    assert main(["refine", str(pf), "--phase", "Nickel", "--out", str(out), "-q"]) == 2
    text = capsys.readouterr().out
    assert "Nickel" in text and "Ni" in text and not out.exists()
    assert main(["calc", str(pf), "--phase", "Nickel", "-q"]) == 2
    capsys.readouterr()
    # ある相の名前と、パターン(Ni*)は今までどおり
    cif = tmp_path / "ni.cif"
    assert main(["calc", str(pf), "--phase", "Ni", "--cif", str(cif), "-q"]) == 0
    assert cif.exists()
    cif2 = tmp_path / "ni2.cif"
    assert main(["calc", str(pf), "--phase", "N*", "--cif", str(cif2), "-q"]) == 0
    assert "CIF(Ni)" in capsys.readouterr().out and cif2.exists()


def test_cli_cif_without_phases_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """MI-8: 相の無いプロジェクトで --cif を付けても StopIteration で落ちない。"""
    pf = _ni_project(tmp_path, with_phase=False)
    cif = tmp_path / "none.cif"
    assert main(["calc", str(pf), "--cif", str(cif), "-q"]) == 2
    assert "相がありません" in capsys.readouterr().out and not cif.exists()
    assert main(["calc", str(pf), "-q"]) == 0  # --cif が無ければ計算だけはできる


# ---------------------------------------------------------------- MI-11: line_profile の距離
def test_line_profile_distance_follows_the_sampled_segment() -> None:
    """MI-11: 線分は分率座標でまっすぐ結ぶ(周期境界で近道しない)ので、距離の軸と位置は合っている。

    (0.9, 0, 0) → (0.1, 0, 0) は x = 0.5 を通る長さ 0.8a の線分で、山(x = 0.5)は 0.4a に出る。
    """
    n = 20
    density = np.zeros((n, 4, 4))
    density[n // 2, 0, 0] = 1.0  # x = 0.5
    lattice = Lattice(10.0, 6.0, 7.0)
    dist, vals = line_profile(density, lattice, [0.9, 0, 0], [0.1, 0, 0], 81)
    assert dist[-1] == pytest.approx(8.0)
    assert dist[int(np.argmax(vals))] == pytest.approx(4.0)
    # 境界をまたぐ線分は終点を 1 を超える座標で書く。長さ 0.2a で、x = 0(= 1)を通る
    density2 = np.zeros((n, 4, 4))
    density2[0, 0, 0] = 1.0
    dist2, vals2 = line_profile(density2, lattice, [0.9, 0, 0], [1.1, 0, 0], 41)
    assert dist2[-1] == pytest.approx(2.0)
    assert dist2[int(np.argmax(vals2))] == pytest.approx(1.0)
