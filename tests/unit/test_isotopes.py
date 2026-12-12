"""中性子の同位体の選択(Echidna の LaB6 = ¹¹B で見つけた。実データでの確認 2026-12-12)。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    CWInstrument,
    PowderData,
    Project,
    Radiation,
    SampleGeometry,
    Structure,
)
from kaisetsu.io.project import clone_project, load_project, save_project
from kaisetsu.pattern.instrument import GeometryKind
from kaisetsu.scattering.neutron import NeutronScatteringLengths, isotope_element, isotopes_of


def _lab6(data_dir: Path, neutron: bool = True) -> Project:
    p = Project()
    x = np.linspace(20.0, 120.0, 2001)
    rad = Radiation.neutron(1.54) if neutron else Radiation.xray(1.5406)
    p.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(rad, u=0.1, v=-0.2, w=0.2),
        SampleGeometry(GeometryKind.DEBYE_SCHERRER),
        n_background=2,
    )
    p.add_phase(Structure.from_cif(str(data_dir / "lab6" / "LaB6_COD1000055.cif")), name="LaB6")
    return p


def test_isotope_table() -> None:
    t = NeutronScatteringLengths()
    assert t.scattering_length("11B") == complex(6.65, 0.0)
    assert t.scattering_length("10B") == complex(-0.1, -1.066)
    assert t.scattering_length("B") == complex(5.3, -0.213)  # 天然は従来どおり
    assert t.absorption_cross_section("7Li") == pytest.approx(0.0454)
    assert isotopes_of("B") == ["10B", "11B"] and isotopes_of("Ni") == ["58Ni", "60Ni", "62Ni"]
    assert isotopes_of("La") == []
    assert isotope_element("11B") == "B" and isotope_element("D") == "H"


def test_isotope_choice_changes_neutron_intensities_only(data_dir: Path) -> None:
    """¹¹B を選ぶと中性子の計算が ¹¹B の散乱長(6.65 fm)と同じになる。X 線は変わらない。"""
    p = _lab6(data_dir)
    natural = p.calculate().y_calc.copy()
    p.histograms[0].isotopes = {"B": "11B"}
    chosen = p.calculate().y_calc.copy()
    assert not np.allclose(chosen, natural)
    q = _lab6(data_dir)
    q.histograms[0].scattering_override = {"B": complex(6.65, 0.0)}
    assert np.allclose(q.calculate().y_calc, chosen)
    x = _lab6(data_dir, neutron=False)
    before = x.calculate().y_calc.copy()
    x.histograms[0].isotopes = {"B": "11B"}
    assert np.allclose(x.calculate().y_calc, before)


def test_isotopes_are_saved_and_cloned(data_dir: Path, tmp_path: Path) -> None:
    p = _lab6(data_dir)
    p.histograms[0].isotopes = {"B": "11B"}
    path = tmp_path / "lab6.kaisetsu.json"
    save_project(p, path)
    for q in (load_project(path), clone_project(p)):
        assert q.histograms[0].isotopes == {"B": "11B"}
    import json

    d = json.loads(path.read_text(encoding="utf-8"))
    d["histograms"][0]["isotopes"] = {"B": "99B", "La": "11B", "Li": "7Li"}  # 表に無い・元素違い
    path.write_text(json.dumps(d), encoding="utf-8")
    assert load_project(path).histograms[0].isotopes == {"Li": "7Li"}


def test_natural_strong_absorber_in_neutron_data_is_reported(data_dir: Path) -> None:
    """中性子のデータで天然の B のまま計算していたら、同位体を選ぶよう案内する(X 線では
    出さない)。"""

    def notes(p: Project) -> list[str]:
        return [n for n in p.diagnostics() if "天然の組成の散乱長" in n]

    p = _lab6(data_dir)
    found = notes(p)
    assert len(found) == 1 and "B を" in found[0] and "10B・11B" in found[0]
    p.histograms[0].isotopes = {"B": "11B"}
    assert notes(p) == []
    assert notes(_lab6(data_dir, neutron=False)) == []


# ---------------------------------------------------------------- Gemini のレビュー(2 回目)


def test_mem_f000_uses_isotopes(data_dir: Path) -> None:
    """MEM の F(000) も同位体の散乱長で数える(以前は天然の B のままで ¹¹B より 17% 小さい)。"""
    from kaisetsu.mem.mpf import total_scattering_f000

    p = _lab6(data_dir)
    pos, neg = total_scattering_f000(p, "LaB6", 0)
    assert pos == pytest.approx(8.24 + 6 * 5.30, abs=0.01) and neg == 0.0
    p.histograms[0].isotopes = {"B": "11B"}
    pos, _ = total_scattering_f000(p, "LaB6", 0)
    assert pos == pytest.approx(8.24 + 6 * 6.65, abs=0.01)


def test_neutron_override_falls_back_to_element_and_keeps_isotope_labels() -> None:
    """イオン("B3+")にも元素の選択が効く。"11B" のような同位体のラベルの種でも落ちない。"""
    from kaisetsu.reflections.structure_factor import species_scattering_factors

    rad = Radiation.neutron(1.5)
    s = np.zeros(2)
    out = species_scattering_factors(("B3+", "11B", "La"), s, rad, override={"B": 6.65, "La": 8.0})
    assert out[0, 0] == pytest.approx(6.65)  # 元素で引く
    assert out[0, 1] == pytest.approx(6.65)  # 同位体のラベルはそのまま表で
    assert out[0, 2] == pytest.approx(8.0)


def test_isotope_notes_skip_le_bail_overrides_and_unlisted_elements(data_dir: Path) -> None:
    """Le Bail の相・上書き済みの元素・表に同位体の無い元素(Sm など)では案内しない。"""

    def notes(p: Project) -> list[str]:
        return [n for n in p.diagnostics() if "天然の組成の散乱長" in n]

    p = _lab6(data_dir)
    p.histograms[0].scattering_override = {"B": complex(6.65, 0.0)}
    assert notes(p) == []
    q = _lab6(data_dir)
    q.start_le_bail("LaB6")
    assert notes(q) == []


def test_deuterium_label_survives_saving(data_dir: Path, tmp_path: Path) -> None:
    """API で {"H": "D"} と書いても保存で消えない(2H として残る)。"""
    p = _lab6(data_dir)
    p.histograms[0].isotopes = {"H": "D"}
    path = tmp_path / "d.kaisetsu.json"
    save_project(p, path)
    assert load_project(path).histograms[0].isotopes == {"H": "2H"}


def test_analytic_jacobian_uses_isotopes(data_dir: Path) -> None:
    """解析ヤコビアンも同位体の散乱長で計算する(数値微分と一致)。"""
    from kaisetsu.refine.jacobian import project_jacobian
    from kaisetsu.refine.lsq import numerical_jacobian

    p = _lab6(data_dir)
    h = p.histograms[0]
    h.data.y[:] = p.calculate().y_calc + 5.0
    h.isotopes = {"B": "11B"}
    p.vary("h0:bkg:*", "h0:LaB6:scale", "LaB6:*:uiso")
    ps = p.params
    base = p.residuals()
    j_an = project_jacobian(p, base)
    x0 = ps.vector()
    lo, hi = ps.bounds()

    def fun(x: np.ndarray) -> np.ndarray:
        ps.set_vector(x)
        return p.residuals()

    j_num = numerical_jacobian(fun, x0, ps.steps(), lo, hi, fun(x0))
    ps.set_vector(x0)
    for col in range(j_an.shape[1]):
        a, n = j_an[:, col], j_num[:, col]
        assert float(np.max(np.abs(a - n))) <= 2e-2 * max(float(np.max(np.abs(n))), 1e-12)
