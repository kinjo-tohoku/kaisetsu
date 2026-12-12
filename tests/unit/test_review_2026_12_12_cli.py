"""コードレビュー(2026-12-12)の保存・CLI の回帰テスト(C-18、C-20、RA-6、RA-10、RA-11)。

記録: docs/validation/review_2026-12-12.md。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import (
    AtomSite,
    ChebyshevBackground,
    CWInstrument,
    Lattice,
    PDFData,
    PDFPhase,
    PowderData,
    Project,
    Radiation,
    SpaceGroup,
    Structure,
    calculate_pdf,
)
from kaisetsu.cli import main
from kaisetsu.io import project as io_project
from kaisetsu.io.project import clone_project, load_project, save_project
from kaisetsu.refine.recipe import _phases_of_step, standard_recipe


def _ni(a: float = 3.524) -> Structure:
    return Structure(
        Lattice.cubic(a),
        SpaceGroup.from_symbol("Fm-3m"),
        [AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)],
        name="Ni",
    )


def _powder() -> Project:
    p = Project()
    p.add_phase(_ni(), name="Ni")
    x = np.linspace(20.0, 80.0, 3001)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.004),
        background=ChebyshevBackground([10.0], 20.0, 80.0),
    )
    h.data.y[:] = p.calculate().y_calc
    return p


def test_anomalous_settings_are_saved_and_cloned(tmp_path: Path) -> None:
    """RA-11: HistogramEntry.anomalous / scattering_override を保存し、複製でも落とさない。"""
    p = _powder()
    h = p.histograms[0]
    h.anomalous = {"Ni": complex(-3.0, 0.5)}
    h.scattering_override = {"Ni": complex(27.5, 0.0)}
    save_project(p, tmp_path / "a.kaisetsu.json")
    for q in (load_project(tmp_path / "a.kaisetsu.json"), clone_project(p)):
        assert q.histograms[0].anomalous == {"Ni": complex(-3.0, 0.5)}
        assert q.histograms[0].scattering_override == {"Ni": complex(27.5, 0.0)}


def test_external_arrays_switch_generations_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C-20: JSON の置き換えに失敗しても、古い JSON は古い配列を参照したまま(黙って混ざらない)。"""
    path = tmp_path / "big.kaisetsu.json"
    p = _powder()
    save_project(p, path, external_arrays=True)
    first = json.loads(path.read_text(encoding="utf-8"))["arrays_file"]
    y0 = p.histograms[0].data.y.copy()
    p.histograms[0].data.y[:] = y0 + 100.0
    real = io_project._write_atomic

    def failing(target: Path, write):  # type: ignore[no-untyped-def]
        if target.name.endswith(".json"):
            raise PermissionError("locked")
        real(target, write)

    monkeypatch.setattr(io_project, "_write_atomic", failing)
    with pytest.raises(PermissionError):
        save_project(p, path, external_arrays=True)
    monkeypatch.undo()
    assert np.allclose(load_project(path).histograms[0].data.y, y0)  # 古い組のまま
    save_project(p, path, external_arrays=True)
    second = json.loads(path.read_text(encoding="utf-8"))["arrays_file"]
    assert second != first and not (tmp_path / first).exists()  # 前の世代は消す
    assert np.allclose(load_project(path).histograms[0].data.y, y0 + 100.0)


def test_non_project_json_is_rejected_clearly(tmp_path: Path) -> None:
    """RA-10: JSON の配列などを開いたら、わかる言葉で断る(以前は AttributeError)。"""
    bad = tmp_path / "list.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="プロジェクトファイルではありません"):
        load_project(bad)
    assert main(["calc", str(bad), "-q"]) == 1


def test_hist_out_of_range_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """RA-10: --hist が範囲外なら書き出しの前に知らせる(以前は IndexError)。"""
    path = tmp_path / "p.kaisetsu.json"
    save_project(_powder(), path)
    assert main(["calc", str(path), "-q", "--hist", "3", "--csv", str(tmp_path / "a.csv")]) == 2
    assert "--hist 3 はありません" in capsys.readouterr().out


def test_pdf_only_project_uses_pdf_recipe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """RA-6: PDF だけのプロジェクトには PDF の手順。G(r) の R 因子と CSV を出す。"""
    r = np.arange(0.01, 12.0, 0.01)
    truth = calculate_pdf(r, [PDFPhase(_ni(3.53), delta2=2.0)], "xray", qmax=25.0, scale=0.8)
    p = Project()
    p.add_phase(_ni(), name="Ni")
    p.add_pdf(PDFData(r, truth.g_calc, np.full_like(r, 0.05)), "xray", qmax=25.0, r_max=11.0)
    path = tmp_path / "pdf.kaisetsu.json"
    save_project(p, path)
    csv = tmp_path / "g.csv"
    assert main(["refine", str(path), "-q", "--csv", str(csv)]) == 0
    out = capsys.readouterr().out
    assert "g0" in out and csv.exists()
    refined = load_project(tmp_path / "pdf_refined.kaisetsu.json")
    assert refined.params["Ni:cell:a"].value == pytest.approx(3.53, abs=2e-3)


def test_phase_option_limits_cell_scan_and_light_atom_tying() -> None:
    """C-18: --phase Ni の標準手順は、他の相の格子定数の走査と U の共通化をしない。"""
    p = _powder()
    p.add_phase(
        Structure(
            Lattice.cubic(4.2),
            SpaceGroup.from_symbol("Fm-3m"),
            [AtomSite("Pb1", "Pb", [0, 0, 0]), AtomSite("O1", "O", [0.5, 0.5, 0.5])],
            name="PbO",
        ),
        name="PbO",
    )
    rec = standard_recipe("Ni", "h0")
    scan = next(s for s in rec.steps if s.kind == "cell_scan")
    adp = next(s for s in rec.steps if s.name == "変位パラメータ")
    assert _phases_of_step(p, scan) == ["Ni"] and _phases_of_step(p, adp) == ["Ni"]
    assert _phases_of_step(
        p, next(s for s in standard_recipe().steps if s.kind == "cell_scan")
    ) == [
        "Ni",
        "PbO",
    ]


def test_low_qmax_pdf_gets_a_note() -> None:
    """PM-4: Q_max が低い(< 10 Å⁻¹)PDF は終端効果で偏るので、診断で知らせる。"""
    r = np.arange(0.01, 12.0, 0.01)
    p = Project()
    p.add_phase(_ni(), name="Ni")
    p.add_pdf(PDFData(r, np.sin(r), np.full_like(r, 0.05)), "xray", qmax=7.9, r_max=11.0)
    assert any("Q_max が 7.9" in n for n in p.diagnostics())
    p.pdf_datasets[0].qmax = 20.0
    assert not any("Q_max" in n for n in p.diagnostics())


def test_narrow_bounds_from_old_files_survive_rebuild(tmp_path: Path) -> None:
    """RA-7: limit を保存しない古いファイルの「既定より狭い上下限」は、作り直しても残す。"""
    p = _powder()
    p.params["h0:inst:x"].min = 0.015
    path = tmp_path / "old.kaisetsu.json"
    save_project(p, path)
    d = json.loads(path.read_text(encoding="utf-8"))
    for pd in d["params"].values():  # 古い版の形にする
        pd.pop("min_limit", None)
        pd.pop("max_limit", None)
    path.write_text(json.dumps(d), encoding="utf-8")
    q = load_project(path)
    q.build_parameters()
    assert q.params["h0:inst:x"].min == 0.015
