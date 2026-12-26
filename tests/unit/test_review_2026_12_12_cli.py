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
from kaisetsu.refine.recipe import Recipe, _phases_of_step, pdf_recipe, standard_recipe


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


@pytest.mark.parametrize("name", ["thesis.docx", "p.kaisetsu.json", "other.0123456789ab.npz"])
def test_saving_does_not_delete_files_named_in_the_project(tmp_path: Path, name: str) -> None:
    """上書き保存で消すのは、このプロジェクトの世代の .npz(<名前>.<16 進 12 桁>.npz)だけ。

    以前は JSON の "arrays_file" に書かれた名前のファイルを確かめずに消した(受け取った壊れた
    プロジェクトで、同じフォルダの別のファイルや、保存したばかりのプロジェクト自身が消えた)。
    """
    path = tmp_path / "p.kaisetsu.json"
    proj = _powder()
    save_project(proj, path)
    d = json.loads(path.read_text(encoding="utf-8"))
    d["arrays_file"] = name
    path.write_text(json.dumps(d), encoding="utf-8")
    victim = tmp_path / name
    if not victim.exists():
        victim.write_bytes(b"keep me")
    save_project(proj, path)
    assert victim.exists() and path.exists()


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
    # 反射リストは書けないと知らせるが、CIF は書く(以前は注意のあと CIF も黙って飛ばした)
    cif, refl = tmp_path / "out.cif", tmp_path / "r.csv"
    assert main(["calc", str(path), "-q", "--reflections", str(refl), "--cif", str(cif)]) == 0
    assert "粉末パターンが無いので" in capsys.readouterr().out
    assert cif.exists() and not refl.exists()


def test_pdf_only_project_follows_the_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """PDF だけのプロジェクトでも、動かさない指定と反復の回数が効く。使わない指定は知らせる。

    以前は相の名前しか渡していなかったので、--no-adp などを付けても、何も言わずに動かしていた。
    """
    r = np.arange(0.01, 12.0, 0.02)
    truth = calculate_pdf(r, [PDFPhase(_ni(3.53), delta2=2.0)], "xray", qmax=25.0, scale=0.8)
    p = Project()
    p.add_phase(_ni(), name="Ni")
    p.add_pdf(PDFData(r, truth.g_calc, np.full_like(r, 0.05)), "xray", qmax=25.0, r_max=11.0)
    path = tmp_path / "pdf.kaisetsu.json"
    save_project(p, path)
    u0 = p.params["Ni:Ni1:uiso"].value
    assert main(["refine", str(path), "-q", "--no-adp", "--no-coordinates"]) == 0
    assert "使わない指定" not in capsys.readouterr().out
    out = load_project(tmp_path / "pdf_refined.kaisetsu.json")
    assert out.params["Ni:cell:a"].value == pytest.approx(3.53, abs=2e-3)
    assert not out.params["Ni:Ni1:uiso"].vary and out.params["Ni:Ni1:uiso"].value == u0
    # 粉末だけで使う指定は、無視したことを知らせる
    assert main(["refine", str(path), "-q", "--cycles", "1", "--position", "zero"]) == 0
    assert "PDF の手順では使わない指定です(無視します): --position" in capsys.readouterr().out
    short = load_project(tmp_path / "pdf_refined.kaisetsu.json")
    assert short.params["Ni:Ni1:uiso"].vary


def test_pdf_options_reach_the_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = np.arange(0.01, 12.0, 0.02)
    p = Project()
    p.add_phase(_ni(), name="Ni")
    p.add_pdf(PDFData(r, np.sin(r), np.full_like(r, 0.05)), "xray", qmax=25.0, r_max=11.0)
    path = tmp_path / "pdf.kaisetsu.json"
    save_project(p, path)
    seen: list[list[int]] = []
    monkeypatch.setattr(
        Recipe, "run", lambda self, project, **kw: seen.append([s.max_cycles for s in self.steps])
    )
    assert main(["refine", str(path), "-q"]) == 0
    assert main(["refine", str(path), "-q", "--cycles", "4"]) == 0
    assert seen[0] == [s.max_cycles for s in pdf_recipe().steps]  # 指定が無ければ段階ごとの値
    assert seen[1] == [4] * (len(seen[1]) - 1) + [8]  # 最後の段階だけ 2 倍(粉末の手順と同じ)


def test_lattice_takes_the_bank_with_the_number_of_the_data(tmp_path: Path) -> None:
    """`lattice --inst` は、複数バンクの .instprm から、データと同じ番号のバンクを使う。"""
    from kaisetsu.cli import _instrument_from_args, build_parser

    data = tmp_path / "d.gsa"
    data.write_text("t\nBANK 3 4 1 CONST 2400 5 0 0\n 1   100 1   200 1   300 1   400\n")
    inst = tmp_path / "i.instprm"
    bank = "#Bank {n}: GSAS-II instrument parameter file\nType:PNT\nBank:{n}\ndifC:{n}000.0\n"
    inst.write_text(bank.format(n=2) + bank.format(n=3), encoding="utf-8")
    args = build_parser().parse_args(["lattice", str(data), "--cif", "x.cif", "--inst", str(inst)])
    assert _instrument_from_args(args)[0].difc == 3000.0  # type: ignore[attr-defined]


def test_lattice_instrument_file_geometry() -> None:
    """`lattice --inst`: 装置ファイルに試料の形は無い。中性子と放射光は円筒、実験室 X 線は平板。

    RA-10 で「X 線で λ < 1.2 Å だけ円筒」にしたとき、定波長の中性子(D1A の .prm)が平板になった。
    """
    from kaisetsu.cli import _instrument_from_args, build_parser
    from kaisetsu.pattern.instrument import GeometryKind

    data = Path(__file__).resolve().parents[2] / "data" / "public"
    parser = build_parser()

    def kind(inst_file: Path) -> GeometryKind:
        args = parser.parse_args(["lattice", "d.xy", "--cif", "a.cif", "--inst", str(inst_file)])
        return _instrument_from_args(args)[1].kind  # type: ignore[attr-defined]

    assert kind(data / "pbso4" / "inst_d1a.prm") is GeometryKind.DEBYE_SCHERRER  # 中性子
    assert kind(data / "nac" / "11bm_gsas.prm") is GeometryKind.DEBYE_SCHERRER  # 放射光
    assert kind(data / "pbso4" / "INST_XRY.PRM") is GeometryKind.BRAGG_BRENTANO  # 実験室 X 線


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
