"""pdCIF の書き出し(`kaisetsu.io.pdcif_export`)。

別の環境で図と Rwp を再現できること(点ごとの表から Rwp を計算し直す)、構造と標準不確かさ、
フィットの範囲と除外領域(重み 0)、精密化の条件と拘束の本文、2 相の重量分率、読み戻し。
"""

from __future__ import annotations

from pathlib import Path

import gemmi
import numpy as np
import pytest

from kaisetsu.api import Project, Structure, read_powder_data
from kaisetsu.io.pdcif_export import write_pdcif
from tests.unit.test_phase_fraction_esd import A0, _fluorite, _noisy_fit, _project
from tests.unit.test_search import _refined, _synthetic


def _column(block: gemmi.cif.Block, tag: str) -> np.ndarray:
    return np.array([gemmi.cif.as_number(v) for v in block.find_loop(tag)], dtype=np.float64)


def _blocks(path: Path) -> dict[str, gemmi.cif.Block]:
    doc = gemmi.cif.read_file(str(path))
    return {b.name: b for b in doc}


@pytest.fixture(scope="module")
def refined() -> Project:
    proj = _refined(_synthetic())
    proj.vary("L:La:uiso", "L:B:uiso")
    proj.histograms[0].excluded = [(40.0, 41.0)]
    proj.histograms[0].x_min = 22.0
    proj.refine(max_cycles=20)
    return proj


def test_rwp_can_be_recomputed_from_the_file(refined: Project, tmp_path: Path) -> None:
    out = write_pdcif(refined, tmp_path / "result.cif")
    text = out.read_text(encoding="utf-8")
    assert text.isascii()
    blocks = _blocks(out)
    assert list(blocks) == ["fit_overall", "fit_phase_L", "fit_pattern_0"]
    pat = blocks["fit_pattern_0"]
    x = _column(pat, "_pd_meas_2theta_scan")
    yo = _column(pat, "_pd_meas_intensity_total")
    w = _column(pat, "_pd_proc_ls_weight")
    yb = _column(pat, "_pd_proc_intensity_bkg_calc")
    yc = _column(pat, "_pd_calc_intensity_total")
    h = refined.histograms[0]
    assert len(x) == len(h.data.x) == int(pat.find_value("_pd_meas_number_of_points"))
    rf = refined.rfactors()[h.name]
    rwp = float(np.sqrt(np.sum(w * (yo - yc) ** 2) / np.sum(w * yo**2)))
    assert rwp == pytest.approx(rf.rwp, rel=1e-6)
    assert float(pat.find_value("_pd_proc_ls_prof_wR_factor")) == pytest.approx(rf.rwp, abs=1e-5)
    rp = float(np.sum(np.abs(yo - yc)[w > 0]) / np.sum(yo[w > 0]))
    assert rp == pytest.approx(rf.rp, rel=1e-6)
    # フィットに使わなかった点(範囲の外、除外領域)は重み 0
    assert np.all(w[x < 22.0] == 0.0) and np.all(w[(x > 40.0) & (x < 41.0)] == 0.0)
    assert (
        int(pat.find_value("_pd_proc_number_of_points")) == int(np.count_nonzero(w)) == rf.n_points
    )
    assert "40.0000 to 41.0000 deg" in pat.find_value("_pd_proc_info_excluded_regions")
    assert float(pat.find_value("_pd_proc_2theta_range_min")) == pytest.approx(22.0)
    assert np.all(yb > 0) and np.all(yc >= yb - 1e-6)
    # 波長(Kα1 と Kα2 の比)と関数の名前
    assert [float(v) for v in pat.find_loop("_diffrn_radiation_wavelength_wt")] == [1.0, 0.5]
    assert "Chebyshev" in pat.find_value("_pd_proc_ls_background_function")
    assert "Thompson" in pat.find_value("_pd_proc_ls_profile_function")
    assert gemmi.cif.as_string(pat.find_value("_pd_proc_ls_pref_orient_corr")) == "none"
    # 反射の表
    assert len(pat.find_loop("_refln_index_h")) == len(refined.reflection_report(0, "L").hkl)
    assert set(pat.find_loop("_refln_observed_status")) <= {"o", "<"}


def test_structure_block_has_standard_uncertainties(refined: Project, tmp_path: Path) -> None:
    out = write_pdcif(refined, tmp_path / "result.cif")
    phase = _blocks(out)["fit_phase_L"]
    a = refined.params["L:cell:a"]
    text = phase.find_value("_cell_length_a")
    assert "(" in text and gemmi.cif.as_number(text) == pytest.approx(a.value, abs=2 * a.esd)
    # 対称性で a に等しい b, c にも同じ不確かさが付く
    assert phase.find_value("_cell_length_b") == text
    assert "(" in phase.find_value("_cell_volume")
    assert gemmi.cif.as_string(phase.find_value("_space_group_name_H-M_alt")) == "P m -3 m"
    assert len(phase.find_loop("_space_group_symop_operation_xyz")) == 48
    u = list(phase.find_loop("_atom_site_U_iso_or_equiv"))
    assert all("(" in v for v in u)
    assert list(phase.find_loop("_atom_site_site_symmetry_multiplicity")) == ["1", "6"]
    # 読み戻した構造は精密化した値(標準不確かさの桁まで)
    st = Structure.from_cif(str(out))
    assert st.lattice.a == pytest.approx(a.value, abs=2 * a.esd)
    la = refined.params["L:La:uiso"]
    assert st.sites[0].u_iso == pytest.approx(la.value, abs=2 * la.esd)
    # パターンも自前のリーダーで読める(重み 0 の点は落ちる)
    data = read_powder_data(out)
    assert len(data.x) == refined.rfactors()["total"].n_points


def test_overall_block_lists_conditions_parameters_and_constraints(
    refined: Project, tmp_path: Path
) -> None:
    out = write_pdcif(refined, tmp_path / "result.cif")
    overall = _blocks(out)["fit_overall"]
    rf = refined.rfactors()["total"]
    assert int(overall.find_value("_refine_ls_number_parameters")) == rf.n_params
    assert float(overall.find_value("_refine_ls_goodness_of_fit_all")) == pytest.approx(
        rf.gof, abs=1e-4
    )
    n_ties = sum(1 for p in refined.params if p.tie is not None)
    assert int(overall.find_value("_refine_ls_number_constraints")) == n_ties >= 2
    details = gemmi.cif.as_string(overall.find_value("_refine_special_details"))
    assert "Refined parameters (name, value(su), unit):" in details
    assert "L:cell:a" in details and "h0:L:scale" in details and "  A^2" in details
    assert "L:cell:b = 1 * L:cell:a" in details
    assert "converged" in details and "serial correlation" in details
    assert "kaisetsu" in gemmi.cif.as_string(overall.find_value("_audit_creation_method"))
    # ほかのブロックへの参照が、それぞれのブロックの名札と合う
    blocks = _blocks(out)
    phase_id = gemmi.cif.as_string(blocks["fit_phase_L"].find_value("_pd_block_id"))
    assert [gemmi.cif.as_string(v) for v in overall.find_loop("_pd_phase_block_id")] == [phase_id]
    pattern_id = gemmi.cif.as_string(blocks["fit_pattern_0"].find_value("_pd_block_id"))
    assert [gemmi.cif.as_string(v) for v in overall.find_loop("_pd_block_diffractogram_id")] == [
        pattern_id
    ]


def test_weighting_scheme_follows_the_weights_in_use(refined: Project, tmp_path: Path) -> None:
    """重みを計算値から作るプロジェクトでは、重みの説明も calc にする。

    説明は 'w = 1/sigma(Y_obs)^2' のままで、同じファイルの _pd_proc_ls_weight(計算値からの重み)と
    合わなかった。
    """
    overall = _blocks(write_pdcif(refined, tmp_path / "observed.cif"))["fit_overall"]
    assert overall.find_value("_refine_ls_weighting_scheme") == "sigma"
    assert "sigma(Y_obs)" in gemmi.cif.as_string(overall.find_value("_refine_ls_weighting_details"))
    h = refined.histograms[0]
    h.model_weights = True
    try:
        blocks = _blocks(write_pdcif(refined, tmp_path / "model.cif"))
        overall = blocks["fit_overall"]
        assert overall.find_value("_refine_ls_weighting_scheme") == "calc"
        details = gemmi.cif.as_string(overall.find_value("_refine_ls_weighting_details"))
        assert "1/Y_calc" in details and "sigma(Y_obs)" not in details
        # 書かれた重みは説明のとおり(計算値より 6σ を超えて高い点のほかは 1/y_calc)
        pattern = blocks["fit_pattern_0"]
        w = _column(pattern, "_pd_proc_ls_weight")
        calc = _column(pattern, "_pd_calc_intensity_total")
        obs = _column(pattern, "_pd_meas_intensity_total")
        usual = (w > 0) & (obs <= calc + 6.0 * np.sqrt(np.maximum(calc, 1.0)))
        assert np.count_nonzero(usual) > 100
        assert np.allclose(w[usual], 1.0 / calc[usual], rtol=1e-3)
    finally:
        h.model_weights = False


def test_two_phases_write_mass_fractions_with_uncertainty(tmp_path: Path) -> None:
    x = np.arange(20.0, 90.0, 0.02)
    proj = _project({"A": _fluorite(A0), "B": _fluorite(A0 * 1.01, "Sr")}, x)
    _noisy_fit(proj, x, {"A": 1.0, "B": 0.6}, "h0:A:scale", "h0:B:scale")
    out = write_pdcif(proj, tmp_path / "two.cif")
    pat = next(b for name, b in _blocks(out).items() if name.endswith("_pattern_0"))
    mass = list(pat.find_loop("_pd_phase_mass_%"))
    fractions = proj.phase_fractions(0)
    assert len(mass) == 2 and all("(" in m for m in mass)
    assert gemmi.cif.as_number(mass[0]) == pytest.approx(100 * fractions["A"][0], abs=0.01)
    assert sum(gemmi.cif.as_number(m) for m in mass) == pytest.approx(100.0, abs=0.02)
    assert len(set(pat.find_loop("_pd_refln_phase_id"))) == 2


def test_non_ascii_names_and_orientation(tmp_path: Path) -> None:
    proj = _refined(_synthetic(po_r=0.75))
    proj.name = "試料 1"
    pc = proj.histograms[0].contributions["L"]
    pc.march_dollase_axis = (1, 0, 0)
    proj.params["h0:L:md_r"].value = 0.9
    proj.vary("h0:L:md_r")
    proj.refine(max_cycles=20)
    out = write_pdcif(proj, tmp_path / "po.cif")
    assert out.read_text(encoding="utf-8").isascii()
    blocks = _blocks(out)
    assert all(name.isascii() for name in blocks)
    pat = next(b for name, b in blocks.items() if name.endswith("_pattern_0"))
    text = gemmi.cif.as_string(pat.find_value("_pd_proc_ls_pref_orient_corr"))
    assert text.startswith("L: March-Dollase, axis (1 0 0), r = 0.7") and "(" in text


@pytest.mark.parametrize(
    "names",
    [("石英", "長石"), ("α相", "β相"), ("Al2O3 粉", "Al2O3_粉"), ("CeO2", "ceo2"), ("石英", "1")],
    ids=["japanese only", "same after cleaning", "space and underscore", "case only", "number"],
)
def test_phase_names_that_look_alike_get_their_own_blocks(
    names: tuple[str, str], tmp_path: Path
) -> None:
    """ブロック名に使える文字だけにすると同じになる相の名前でも、相ごとに別のブロックになる。

    以前は、日本語だけの名前の相がどれも data_..._phase_x になり、同じ名前のブロックが 2 つある
    開けない pdCIF ができた(CIF のブロック名は大文字と小文字を区別しない)。
    """
    x = np.arange(20.0, 60.0, 0.05)
    proj = _project({names[0]: _fluorite(A0), names[1]: _fluorite(A0 * 1.01, "Sr")}, x)
    out = write_pdcif(proj, tmp_path / "names.cif")
    assert out.read_text(encoding="utf-8").isascii()
    phases = {n: b for n, b in _blocks(out).items() if "_phase_" in n}  # 同じ名前があると読めない
    assert len(phases) == 2 and len({n.lower() for n in phases}) == 2
    ids = [gemmi.cif.as_string(b.find_value("_pd_block_id")) for b in phases.values()]
    assert len(set(ids)) == 2
    lengths = [gemmi.cif.as_number(b.find_value("_cell_length_a")) for b in phases.values()]
    assert lengths == pytest.approx([A0, A0 * 1.01])  # 相の順番どおり
    pattern = next(b for n, b in _blocks(out).items() if n.endswith("_pattern_0"))
    assert {gemmi.cif.as_string(v) for v in pattern.find_loop("_pd_phase_block_id")} == set(ids)
    assert len(set(pattern.find_loop("_pd_refln_phase_id"))) == 2


def test_needs_a_histogram_and_a_phase() -> None:
    with pytest.raises(ValueError, match="pdCIF"):
        write_pdcif(Project("empty"), "unused.cif")


def test_cli_pdcif(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from kaisetsu.cli import main
    from kaisetsu.io.project import save_project

    path = tmp_path / "p.kaisetsu.json"
    save_project(_refined(_synthetic()), path)
    out = tmp_path / "p.cif"
    assert main(["calc", str(path), "--pdcif", str(out), "-q"]) == 0
    assert "pdCIF:" in capsys.readouterr().out
    assert any(name.endswith("_pattern_0") for name in _blocks(out))
