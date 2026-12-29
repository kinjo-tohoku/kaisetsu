"""コマンドライン(kaisetsu.cli)。

GUI なしで、プロジェクトの精密化・計算・格子定数・逐次精密化が動く。
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import re
import sys
from pathlib import Path
from typing import Any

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
    SampleGeometry,
    SpaceGroup,
    Structure,
    calculate_pdf,
)
from kaisetsu.cli import (
    _pop_language,
    _run_with_json,
    _sanitize_json,
    build_parser,
    main,
)
from kaisetsu.io import read_powder_data
from kaisetsu.io.project import load_project, save_project
from kaisetsu.pattern.presets import PRESETS, instrument_from_preset, resolve_preset_name
from kaisetsu.refine import search
from kaisetsu.refine.rfactors import RFactors
from kaisetsu.refine.search.reliability import (
    DEFAULT_MAX_CYCLES,
    ModelRun,
    Spread,
    StabilityResult,
    StartRun,
)

ROOT = Path(__file__).resolve().parents[2]
PBSO4_XRA = ROOT / "data/public/pbso4/PBSO4.XRA"
PBSO4_CIF = ROOT / "data/public/pbso4/PbSO4-Wyckoff.cif"


@pytest.fixture(autouse=True)
def _no_language_from_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """KAISETSU_LANG を設定した端末から走らせても、--lang の無い実行は日本語になるようにする。"""
    monkeypatch.delenv("KAISETSU_LANG", raising=False)


def _project_file(tmp_path: Path) -> Path:
    proj = Project("PbSO4")
    proj.add_phase(Structure.from_cif(str(PBSO4_CIF)), name="PbSO4")
    proj.add_histogram(
        read_powder_data(PBSO4_XRA),
        CWInstrument(
            Radiation.xray(1.5405, 1.5443, 0.5), u=0.002, v=-0.002, w=0.004, x=0.02, y=0.02
        ),
        SampleGeometry(),
        n_background=6,
        x_max=60.0,
    )
    proj.build_parameters()
    proj.vary("h0:bkg:*", "h0:PbSO4:scale")
    return save_project(proj, tmp_path / "pbso4.kaisetsu.json")


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert "kaisetsu 0." in capsys.readouterr().out
    parser = build_parser()
    assert {"refine", "calc", "lattice", "sequence", "presets", "selftest"} <= set(
        parser._subparsers._group_actions[0].choices  # type: ignore[union-attr]
    )


def test_presets_and_selftest(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["presets"]) == 0
    out = capsys.readouterr().out
    assert "1. " in out and "(cu, cu-mono)" in out
    assert resolve_preset_name("2") == list(PRESETS)[1]
    assert resolve_preset_name("CO") == "実験室 X 線 Co Kα (Bragg-Brentano)"
    with pytest.raises(KeyError):
        resolve_preset_name("nope")
    inst, smp = instrument_from_preset("neutron")
    assert inst.radiation.is_neutron and smp.kind.value == "debye-scherrer"
    assert main(["selftest"]) == 0
    assert "FAP pattern" in capsys.readouterr().out


def test_calc_and_refine_current(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pf = _project_file(tmp_path)
    csv = tmp_path / "calc.csv"
    assert main(["calc", str(pf), "--csv", str(csv), "-q"]) == 0
    out = capsys.readouterr().out
    assert "h0 (" in out and "Rwp" in out and csv.exists()
    header = csv.read_text(encoding="utf-8-sig").splitlines()[0]
    assert header == "two_theta,y_obs,y_calc,y_bkg,diff,PbSO4"
    # いまのチェック(背景とスケール)だけで精密化して保存
    out_file = tmp_path / "out.kaisetsu.json"
    refl = tmp_path / "refl.csv"
    cif = tmp_path / "out.cif"
    peaks = tmp_path / "peaks.csv"
    code = main(
        [
            "refine", str(pf), "--recipe", "current", "--cycles", "5", "--out", str(out_file),
            "--reflections", str(refl), "--cif", str(cif), "--unexplained", str(peaks), "-q",
        ]
    )  # fmt: skip
    assert code == 0 and out_file.exists() and refl.exists() and cif.exists() and peaks.exists()
    text = capsys.readouterr().out
    assert f"保存: {out_file}" in text and "説明できないピークの一覧" in text
    assert refl.read_text(encoding="utf-8-sig").startswith("phase,h,k,l,mult,d,two_theta")
    assert peaks.read_text(encoding="utf-8-sig").startswith("hist,kind,position,unit,d,height")
    saved = load_project(out_file)
    assert saved.params["h0:PbSO4:scale"].value > 0
    # 既定の保存先は <名前>_refined.kaisetsu.json(入力は上書きしない)
    before = pf.read_text(encoding="utf-8")
    assert main(["refine", str(pf), "--recipe", "current", "--cycles", "2", "-q"]) == 0
    assert (tmp_path / "pbso4_refined.kaisetsu.json").exists()
    assert pf.read_text(encoding="utf-8") == before


def test_refine_standard_recipe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pf = _project_file(tmp_path)
    code = main(
        ["refine", str(pf), "--cycles", "3", "--no-coordinates", "--no-adp", "--no-kalpha2-trial",
         "--no-humps", "--out", str(tmp_path / "std.kaisetsu.json")]
    )  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "[格子定数の初期値を振る]" not in out  # 走査は精密化の段階ではないので経過に出ない
    assert "[スケールと背景]" in out and "[最終(全パラメータ)]" in out
    assert "相 PbSO4:" in out and "nma" in out.replace(" ", "")
    rwp = float(out.split("Rwp = ")[-1].split("%")[0])
    assert rwp < 25.0


def test_refine_kalpha2_answer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--kalpha2 no は Kα2 なしのモデルにして精密化し、「Kα2 なしを試す」の段階を入れない。"""
    pf = _project_file(tmp_path)
    out_file = tmp_path / "ka.kaisetsu.json"
    code = main(
        ["refine", str(pf), "--cycles", "3", "--no-coordinates", "--no-adp", "--no-humps",
         "--no-cell-scan", "--kalpha2", "no", "-v", "--out", str(out_file)]
    )  # fmt: skip
    assert code == 0
    text = capsys.readouterr().out
    assert "Kα2 なしのモデルにしました(h0)" in text and "段階 'Kα2 なしを試す'" not in text
    saved = load_project(out_file)
    assert saved.histograms[0].instrument.radiation.ratio2 == 0.0  # type: ignore[union-attr]
    with pytest.raises(SystemExit):
        main(["refine", str(pf), "--kalpha2", "maybe"])


def test_refine_progress_uses_the_display_language(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """経過の段階名も表示の言語で出す(英語・中国語でも「[スケールと背景]」と日本語のままだった)。"""
    pf = _project_file(tmp_path)
    code = main(
        ["--lang", "en", "refine", str(pf), "--cycles", "3", "--no-coordinates", "--no-adp",
         "--no-cell-scan", "--no-kalpha2-trial", "--no-humps",
         "--out", str(tmp_path / "en.kaisetsu.json")]
    )  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "[Scale and background]" in out and "[Final (all parameters)]" in out
    assert "[スケールと背景]" not in out and "[最終(全パラメータ)]" not in out


def test_refine_unconverged_is_reported_even_when_quiet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """評価回数の上限で止まった精密化は --quiet でも「注意:」で知らせる(レビュー 2026-10-17)。"""
    proj = load_project(_project_file(tmp_path))
    proj.vary("PbSO4:cell:*", "h0:inst:w", "h0:inst:u", "h0:inst:v", "h0:inst:x", "h0:inst:y")
    pf = save_project(proj, tmp_path / "many.kaisetsu.json")
    assert main(["refine", str(pf), "--recipe", "current", "--cycles", "1", "-q"]) == 0
    out = capsys.readouterr().out
    assert "注意: 評価回数の上限で止まり、収束していません" in out
    assert "注意: 注意:" not in out
    saved = load_project(tmp_path / "many_refined.kaisetsu.json")
    assert saved.params["h0:inst:w"].value > 0


def test_refine_position_option(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--position の選択肢と旧 --displacement(= displacement)。"""
    parser = build_parser()
    assert parser.parse_args(["refine", "p.json"]).position == "auto"
    assert parser.parse_args(["refine", "p.json", "--position", "both"]).position == "both"
    assert parser.parse_args(["refine", "p.json", "--displacement"]).displacement
    with pytest.raises(SystemExit):
        parser.parse_args(["refine", "p.json", "--position", "distance"])
    assert parser.parse_args(["lattice", "d.xy", "--cif", "c.cif", "--position", "auto"]).position
    # 放射光の波長の上書き(既定は無し = 装置の波長のまま)
    assert parser.parse_args(["lattice", "d.xy", "--cif", "c.cif"]).wavelength is None
    lat = parser.parse_args(["lattice", "d.xy", "--cif", "c.cif", "--wavelength", "0.41378"])
    assert lat.wavelength == pytest.approx(0.41378)
    pf = _project_file(tmp_path)
    code = main(
        ["refine", str(pf), "--cycles", "3", "--no-coordinates", "--no-adp", "--no-kalpha2-trial",
         "--no-humps", "--no-cell-scan", "--position", "displacement",
         "--out", str(tmp_path / "disp.kaisetsu.json")]
    )  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "[格子定数とピーク位置]" in out and "[ピーク位置の補正を選ぶ]" not in out
    saved = load_project(tmp_path / "disp.kaisetsu.json")
    assert saved.params["h0:sample:displacement"].vary and not saved.params["h0:inst:zero"].vary


def test_refine_current_without_vary_fails(tmp_path: Path) -> None:
    proj = load_project(_project_file(tmp_path))
    proj.fix_all()
    pf = save_project(proj, tmp_path / "fixed.kaisetsu.json")
    assert main(["refine", str(pf), "--recipe", "current", "-q"]) == 1


def test_missing_project_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["calc", str(tmp_path / "nope.kaisetsu.json")]) == 1
    assert "エラー" in capsys.readouterr().err


def test_lattice(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv = tmp_path / "lattice.csv"
    code = main(
        ["lattice", str(PBSO4_XRA), "--cif", str(PBSO4_CIF), "--preset", "cu", "--x-max", "50",
         "--csv", str(csv), "-q"]
    )  # fmt: skip
    assert code == 0 and csv.exists()
    out = capsys.readouterr().out
    assert "a = 8.4" in out
    # 装置の指定が無ければエラー
    with pytest.raises(SystemExit):
        main(["lattice", str(PBSO4_XRA), "--cif", str(PBSO4_CIF)])


def test_sequence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pf = _project_file(tmp_path)
    proj = load_project(pf)
    proj.vary("PbSO4:cell:*", "h0:inst:zero")
    save_project(proj, pf)
    # 同じデータを 2 回(1 回目と同じ結果になる)
    d = read_powder_data(PBSO4_XRA)
    p1 = tmp_path / "t1.xy"
    np.savetxt(p1, np.column_stack([d.x, d.y]), fmt="%.4f %.1f")
    csv = tmp_path / "seq.csv"
    code = main(
        ["sequence", str(pf), str(p1), str(p1), "--cycles", "5", "--params", "PbSO4:cell:a",
         "--csv", str(csv), "-q"]
    )  # fmt: skip
    assert code == 0 and csv.exists()
    lines = csv.read_text(encoding="utf-8-sig").splitlines()
    assert lines[0].startswith("name,ok,Rwp,chi2,PbSO4:cell:a") and len(lines) == 3
    a1, a2 = (float(ln.split(",")[4]) for ln in lines[1:])
    assert abs(a1 - a2) < 1e-4 and abs(a1 - 8.48) < 0.02
    assert "t1" in capsys.readouterr().out


# ---------------------------------------------------------------- --json
TOP_KEYS = [
    "schema_version", "command", "rwp", "chi2", "converged", "parameters", "warnings", "outputs",
    "check",
]  # fmt: skip
OUTPUT_KEYS = ["project", "csv", "reflections", "unexplained", "cif", "pdcif", "record"]
CHECK_KEYS = [
    "n_free", "scale", "need_same", "correlation_factor", "model_flag", "seconds", "has_better",
    "starts", "start_spread", "models", "model_spread",
]  # fmt: skip
START_KEYS = ["index", "status", "rwp", "increase", "message"]
MODEL_KEYS = [
    "title", "kind", "delta_free", "status", "rwp", "increase", "message", "comparable", "moved",
]  # fmt: skip
SPREAD_KEYS = ["name", "value", "esd", "low", "high", "shift", "ratio", "where"]


def _assert_check_keys(detail: dict[str, Any]) -> None:
    """check の詳しい結果のキーが、どの階層でも決まったものと過不足なく一致する。"""
    assert list(detail) == CHECK_KEYS
    assert all(list(s) == START_KEYS for s in detail["starts"])
    assert all(list(m) == MODEL_KEYS for m in detail["models"])
    moved = [m["moved"] for m in detail["models"] if m["moved"] is not None]
    for spread in (*detail["start_spread"], *detail["model_spread"], *moved):
        assert list(spread) == SPREAD_KEYS


def _json_cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict[str, Any], str]:
    """--json で動かし、標準出力の全体を 1 つの JSON として読む(終了コード、JSON、標準エラー)。"""

    def not_standard(token: str) -> object:
        raise AssertionError(f"標準の JSON に無い値: {token}")

    capsys.readouterr()
    code = main([*argv, "--json"])
    out, err = capsys.readouterr()
    data = json.loads(out, parse_constant=not_standard)
    assert isinstance(data, dict)
    assert list(data) == TOP_KEYS and list(data["outputs"]) == OUTPUT_KEYS
    assert data["schema_version"] == 1
    if data["command"] == "check":
        _assert_check_keys(data["check"])
    return code, data, err


def _key_tree(value: object) -> object:
    """入れ子のキーだけを残す(値は捨てる)。"""
    if isinstance(value, dict):
        return {k: _key_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_key_tree(v) for v in value]
    return None


def _assert_same_parameters(data: dict[str, Any], project: Project) -> None:
    """JSON のパラメータが、保存したプロジェクトの全部の値・esd と一致する。

    esd が null なのは、固定したものと、データに感度の無いもの(0 で保存されている)だけ。
    """
    fit = project.last_fit
    insensitive = fit.insensitive if fit is not None else []
    assert list(data["parameters"]) == project.params.names()
    for p in project.params:
        entry = data["parameters"][p.name]
        assert set(entry) == {"value", "esd", "vary"}
        assert entry["value"] == p.value and entry["vary"] is p.is_free
        refined = (p.is_free or p.tie is not None) and p.name not in insensitive
        assert entry["esd"] == (p.esd if refined else None), p.name


def _pdf_project_file(tmp_path: Path) -> Path:
    def nickel(a: float) -> Structure:
        return Structure(
            Lattice.cubic(a),
            SpaceGroup.from_symbol("Fm-3m"),
            [AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)],
            name="Ni",
        )

    r = np.arange(0.01, 12.0, 0.02)
    truth = calculate_pdf(r, [PDFPhase(nickel(3.53), delta2=2.0)], "xray", qmax=25.0, scale=0.8)
    proj = Project()
    proj.add_phase(nickel(3.524), name="Ni")
    proj.add_pdf(PDFData(r, truth.g_calc, np.full_like(r, 0.05)), "xray", qmax=25.0, r_max=11.0)
    return save_project(proj, tmp_path / "pdf.kaisetsu.json")


def _two_phase_file(tmp_path: Path) -> Path:
    """2 相の合成データ(重量分率の名前が表示の言語で変わる)。"""

    def build(data: PowderData) -> Project:
        proj = Project("mix")
        for name, element, a in (("Ni", "Ni", 3.524), ("Al", "Al", 4.050)):
            site = AtomSite(f"{element}1", element, [0, 0, 0], u_iso=0.005)
            proj.add_phase(
                Structure(Lattice.cubic(a), SpaceGroup.from_symbol("Fm-3m"), [site], name=name),
                name=name,
            )
        inst = CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.02)
        proj.add_histogram(data, inst, SampleGeometry(), n_background=2)
        proj.build_parameters()
        return proj

    x = np.arange(30.0, 90.0, 0.04)
    y = build(PowderData(x, np.ones_like(x))).calculate(0).y_bragg
    counts = np.random.default_rng(3).poisson(4000.0 * y / y.max() + 100.0).astype(np.float64)
    proj = build(PowderData(x, counts))
    proj.vary("h0:bkg:*", "h0:Ni:scale", "h0:Al:scale", "Ni:cell:a", "Al:cell:a")
    proj.refine(max_cycles=20)
    return save_project(proj, tmp_path / "mix.kaisetsu.json")


def _exact_file(tmp_path: Path) -> Path:
    """観測が計算とぴったり同じデータ(残差 0)。スケールには感度があり、毛細管のずれには無い。"""
    proj = Project("exact")
    site = AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)
    structure = Structure(Lattice.cubic(3.524), SpaceGroup.from_symbol("Fm-3m"), [site], name="Ni")
    proj.add_phase(structure, name="Ni")
    x = np.linspace(20.0, 80.0, 3001)
    h = proj.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.004),
        background=ChebyshevBackground([10.0], 20.0, 80.0),
    )
    h.data.y[:] = proj.calculate().y_calc
    proj.build_parameters()
    proj.vary("h0:Ni:scale", "h0:sample:disp_x")
    return save_project(proj, tmp_path / "exact.kaisetsu.json")


def _assert_lines(text: str, patterns: list[str]) -> None:
    """text の行が、patterns(正規表現)とこの順に 1 行ずつ全部合う(過不足もない)。"""
    lines = text.splitlines()
    assert len(lines) == len(patterns), text
    for line, pattern in zip(lines, patterns, strict=True):
        assert re.fullmatch(pattern, line), f"{pattern!r} に合わない行: {line!r}"


def _fake_result(**kw: Any) -> StabilityResult:
    base: dict[str, Any] = {"rwp": 0.05, "n_free": 3, "need_same": 0.002, "scale": 3.0}
    return StabilityResult(**{**base, **kw})


def test_refine_json_current_matches_the_plain_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--json ありとなしで、終了コード・保存した結果・画面に出す文が同じ(文の出る先だけ違う)。"""
    pf = _project_file(tmp_path)
    paths = {
        "project": tmp_path / "out.kaisetsu.json", "csv": tmp_path / "計算.csv",
        "reflections": tmp_path / "refl.csv", "unexplained": tmp_path / "peaks.csv",
        "cif": tmp_path / "out.cif", "pdcif": tmp_path / "out_pd.cif",
    }  # fmt: skip
    argv = ["refine", str(pf), "--recipe", "current", "--cycles", "5"]
    for key, path in paths.items():
        argv += ["--out" if key == "project" else f"--{key}", str(path)]
    assert main(argv) == 0
    full = capsys.readouterr()
    plain_code = main([*argv, "-q"])
    plain = capsys.readouterr()
    assert plain_code == 0 and plain.err == "" and full.err == ""
    # --json なしの表示は、行の並びと書式まで決まったもの(--json の側と比べるだけだと、両方から
    # 同じ行が消えたときに気付けない)
    num = r"\d+\.\d+"
    at = {key: re.escape(str(path)) for key, path in paths.items()}
    _assert_lines(
        plain.out,
        [
            rf"h0 \(PBSO4\): Rp = {num}%  Rwp = {num}%  Rexp = {num}%  χ² = {num}"
            rf"  \(背景差引: Rp' = {num}%  Rwp' = {num}%\)",
            rf"  PbSO4: R_B = {num}%  R_F = {num}%",
            r"相 PbSO4: P n m a, Lattice\(a=8\.48000, b=5\.39800, c=6\.95800, .*\)",
            f"保存: {at['project']}",
            f"計算パターン: {at['csv']}",
            f"反射リスト: {at['reflections']}",
            rf"説明できないピークの一覧\(\d+ 本\): {at['unexplained']}",
            rf"CIF\(PbSO4\): {at['cif']}",
            f"pdCIF: {at['pdcif']}",
        ],
    )
    before = load_project(paths["project"])
    # -q なしでは、これに経過・「どこまで決まったか」・注意が加わる
    full_lines = full.out.splitlines()
    assert set(plain.out.splitlines()) < set(full_lines)
    assert full_lines[0] == "現在チェックの入っている 7 変数で精密化します"
    assert "どこまで決まったか:" in full_lines and before.diagnostics()
    assert {f"注意: {note}" for note in before.diagnostics()} < set(full_lines)
    for path in paths.values():
        path.unlink()

    code, data, err = _json_cli(capsys, *argv, "-q")
    assert code == plain_code and err == plain.out
    assert data["command"] == "refine" and data["check"] is None
    assert data["converged"] is True and data["warnings"] == before.diagnostics()
    assert data["outputs"] == {**{k: str(v) for k, v in paths.items()}, "record": None}
    assert all(path.exists() for path in paths.values())
    # Rwp は比率。値と esd は保存したプロジェクトと同じで、--json なしの結果とも同じ
    total = before.rfactors()["total"]
    assert data["rwp"] == pytest.approx(total.rwp, rel=1e-12) and 0.0 < data["rwp"] < 1.0
    assert data["chi2"] == pytest.approx(total.chi2, rel=1e-12)
    assert f"  Rwp = {100 * data['rwp']:.3f}%  " in plain.out
    assert f"  χ² = {data['chi2']:.3f}  " in plain.out
    _assert_same_parameters(data, load_project(paths["project"]))
    _assert_same_parameters(data, before)
    scale, alpha = (data["parameters"][n] for n in ("h0:PbSO4:scale", "PbSO4:cell:alpha"))
    assert scale["vary"] is True and scale["esd"] > 0.0
    assert alpha == {"value": 90.0, "esd": None, "vary": False}


def test_refine_json_standard_recipe_and_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pf = _project_file(tmp_path)
    argv = [
        "refine", str(pf), "--cycles", "3", "--no-coordinates", "--no-adp", "--no-kalpha2-trial",
        "--no-humps", "--no-cell-scan",
    ]  # fmt: skip
    code, data, err = _json_cli(capsys, *argv, "-v")
    out_file = tmp_path / "pbso4_refined.kaisetsu.json"
    assert code == 0 and "[スケールと背景]" in err and "段階 " in err
    assert data["outputs"] == {**dict.fromkeys(OUTPUT_KEYS), "project": str(out_file)}
    assert isinstance(data["converged"], bool) and data["rwp"] < 0.25
    _assert_same_parameters(data, load_project(out_file))
    # -q では経過を出さない。結果は同じ
    code, quiet, err = _json_cli(capsys, *argv, "-q")
    assert code == 0 and "[スケールと背景]" not in err and "段階 " not in err
    assert quiet == data


def test_refine_json_reports_that_it_did_not_converge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    proj = load_project(_project_file(tmp_path))
    proj.vary("PbSO4:cell:*", "h0:inst:w", "h0:inst:u", "h0:inst:v", "h0:inst:x", "h0:inst:y")
    pf = save_project(proj, tmp_path / "many.kaisetsu.json")
    code, data, _err = _json_cli(
        capsys, "refine", str(pf), "--recipe", "current", "--cycles", "1", "-q"
    )
    assert code == 0 and data["converged"] is False
    assert "評価回数の上限で止まり、収束していません" in data["warnings"][0]


def test_refine_json_of_a_pdf_only_project(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """書き出さなかったものは null。無視した指定と、飛ばした書き出しは warnings に入る。"""
    pf = _pdf_project_file(tmp_path)
    csv, refl, pdcif = (tmp_path / n for n in ("g.csv", "r.csv", "p.cif"))
    code, data, err = _json_cli(
        capsys, "refine", str(pf), "-q", "--position", "zero", "--csv", str(csv),
        "--reflections", str(refl), "--pdcif", str(pdcif),
    )  # fmt: skip
    assert code == 0 and csv.exists() and not refl.exists() and not pdcif.exists()
    outputs = data["outputs"]
    assert outputs["csv"] == str(csv)
    assert outputs["reflections"] is None and outputs["pdcif"] is None
    for text in (
        "PDF の手順では使わない指定です(無視します): --position",
        "粉末パターンが無いので、反射リストと説明できないピークは書き出しません",
        "粉末パターンが無いので、pdCIF は書き出しません",
    ):
        assert text in data["warnings"] and text in err
    assert data["parameters"]["Ni:cell:a"]["value"] == pytest.approx(3.53, abs=2e-3)


@pytest.mark.parametrize(
    ("case", "expected", "message"),
    [
        ("no_free", 1, "精密化にチェックの入ったパラメータがありません"),
        ("bad_hist", 2, "--hist 3 はありません"),
        ("bad_phase", 2, "--phase Nothing に合う相がありません"),
        ("missing", 1, "エラー: "),
        ("cannot_write", 1, "エラー: "),
        ("check_no_free", 2, "精密化する変数がありません"),
        ("check_missing", 1, "エラー: "),
    ],
)
def test_json_errors_leave_stdout_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str, expected: int, message: str
) -> None:
    """失敗したときの終了コードは --json なしと同じで、標準出力には何も出さない。"""
    pf = str(_project_file(tmp_path))
    fixed = load_project(pf)
    fixed.fix_all()
    no_free = str(save_project(fixed, tmp_path / "fixed.kaisetsu.json"))
    nope = str(tmp_path / "nope.kaisetsu.json")
    argv = {
        "no_free": ["refine", no_free, "--recipe", "current"],
        "bad_hist": ["refine", pf, "--hist", "3", "--csv", str(tmp_path / "a.csv")],
        "bad_phase": ["refine", pf, "--phase", "Nothing"],
        "missing": ["refine", nope],
        # 精密化のあと、書き出しで失敗する(フォルダの場所にファイルは書けない)
        "cannot_write": ["refine", pf, "--recipe", "current", "--cycles", "1",
                         "--csv", str(tmp_path)],
        "check_no_free": ["check", no_free, "--jobs", "1"],
        "check_missing": ["check", nope],
    }[case]  # fmt: skip
    assert main([*argv, "--json"]) == expected
    with_json = capsys.readouterr()
    assert with_json.out == "" and message in with_json.err
    assert main(argv) == expected
    plain = capsys.readouterr()
    assert message in plain.out + plain.err


def test_json_interrupted_run_leaves_stdout_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupt(*_args: object, **_kw: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(Project, "refine", interrupt)
    stdout = sys.stdout
    argv = ["refine", str(_project_file(tmp_path)), "--recipe", "current", "--json"]
    assert main(argv) == 130 and sys.stdout is stdout
    captured = capsys.readouterr()
    assert captured.out == "" and "中断しました" in captured.err


def test_json_tells_a_computed_zero_esd_from_an_undetermined_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """残差 0 で求まった esd は 0.0、感度が無くて求まらない esd は null(保存ではどちらも 0)。"""
    pf = str(_exact_file(tmp_path))
    argv = ["refine", pf, "--recipe", "current", "--cycles", "3", "-q"]
    code, refined, _err = _json_cli(capsys, *argv)
    saved = load_project(tmp_path / "exact_refined.kaisetsu.json")
    assert code == 0 and saved.last_fit is not None
    assert saved.last_fit.insensitive == ["h0:sample:disp_x"]
    assert saved.params["h0:Ni:scale"].esd == saved.params["h0:sample:disp_x"].esd == 0.0
    _assert_same_parameters(refined, saved)
    code, checked, _err = _json_cli(
        capsys, "check", pf, "--starts", "0", "--no-models", "--jobs", "1", "-q"
    )
    assert code == 0
    for data in (refined, checked):
        assert data["rwp"] == 0.0 and data["chi2"] == 0.0
        scale, shift = (data["parameters"][n] for n in ("h0:Ni:scale", "h0:sample:disp_x"))
        assert scale["vary"] is True and scale["esd"] == 0.0
        assert shift["vary"] is True and shift["esd"] is None
        assert data["parameters"]["Ni:Ni1:uiso"]["esd"] is None  # 固定


def test_check_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pf = _two_phase_file(tmp_path)
    before = pf.read_text(encoding="utf-8")
    rec = tmp_path / "check.txt"
    argv = ["check", str(pf), "--starts", "2", "--no-models", "--jobs", "1"]
    code, data, err = _json_cli(capsys, *argv, "--record", str(rec))
    assert code == 0 and data["command"] == "check" and data["converged"] is None
    assert "基準: Rwp" in err and "点検の記録" in err and rec.exists()
    assert data["outputs"] == {**dict.fromkeys(OUTPUT_KEYS), "record": str(rec)}
    assert 0.0 < data["rwp"] < 1.0 and 0.5 < data["chi2"] < 2.0
    assert data["warnings"] == []
    proj = load_project(pf)
    assert list(data["parameters"]) == proj.params.names()  # 重量分率は入れない
    cell = data["parameters"]["Ni:cell:a"]
    assert cell["vary"] is True and cell["esd"] > 0.0
    assert cell["value"] == pytest.approx(3.524, abs=2e-3)
    assert data["parameters"]["Ni:Ni1:uiso"]["esd"] is None
    detail = data["check"]
    assert detail["n_free"] == len(proj.params.free()) and detail["has_better"] is False
    assert [s["status"] for s in detail["starts"]] == ["same", "same"]
    assert [s["index"] for s in detail["starts"]] == [1, 2] and detail["models"] == []
    assert {s["name"] for s in detail["start_spread"]} == set(proj.params.free_names())
    assert pf.read_text(encoding="utf-8") == before
    # -q では経過を出さない。--record が無ければ outputs は全部 null
    code, quiet, err = _json_cli(capsys, *argv, "-q")
    assert code == 0 and "基準: Rwp" not in err and "結果の確かさの点検" in err
    assert quiet["outputs"] == dict.fromkeys(OUTPUT_KEYS)
    for d in (data, quiet):
        d["check"].pop("seconds")
    assert {**quiet, "outputs": None} == {**data, "outputs": None}
    # --json なしの表示は標準出力のまま
    assert main([*argv, "--record", str(rec)]) == 0
    full = capsys.readouterr()
    assert main([*argv, "--record", str(rec), "-q"]) == 0
    plain = capsys.readouterr()
    assert plain.err == "" and full.err == ""
    num = r"\d+\.\d+"
    progress = [
        rf"基準: Rwp {num}%、変数 6\(残差の増減 {num}% 以内を同じとみなします\)",
        rf"初期値を変えた解き直し 1: Rwp {num}%",
        rf"初期値を変えた解き直し 2: Rwp {num}%",
    ]
    result = [
        rf"結果の確かさの点検\(Rwp {num}%、変数 6、\d+ 秒\)",
        r"初期値を変えた解き直し\(2 回。自由な変数を全部、esd の 3 倍の幅の乱数で"
        r"ずらしてから精密化\)",
        "  2 回とも同じ残差に戻りました",
        rf"  戻った値は、どの変数も esd の {num} 倍以内でそろっています",
        f"点検の記録: {re.escape(str(rec))}",
    ]
    _assert_lines(plain.out, result)
    _assert_lines(full.out, progress + result)


def test_check_json_reports_the_baseline_refinement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """rwp・chi2・parameters は、ファイルに残っていた値ではなく、点検の基準の精密化のもの。"""
    pf = _project_file(tmp_path)  # 精密化していない
    before = pf.read_text(encoding="utf-8")
    base = load_project(pf)
    start = base.rfactors()["total"]
    scale = base.params["h0:PbSO4:scale"]
    assert scale.value == 1.0 and scale.esd is None and base.last_fit is None
    code, data, _err = _json_cli(
        capsys, "check", str(pf), "--starts", "1", "--no-models", "--jobs", "1", "-q"
    )
    base.refine(max_cycles=DEFAULT_MAX_CYCLES)
    total = base.rfactors()["total"]
    assert code == 0 and total.chi2 < 0.1 * start.chi2
    assert data["rwp"] == pytest.approx(total.rwp, rel=1e-9)
    assert data["chi2"] == pytest.approx(total.chi2, rel=1e-9)
    _assert_same_parameters(data, base)
    assert data["parameters"]["h0:PbSO4:scale"]["esd"] > 0.0
    assert pf.read_text(encoding="utf-8") == before


def test_json_warnings_include_the_notes_on_old_projects(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """古い版で保存したプロジェクトの注意(読み込みのときに出る)も warnings に入る。"""
    proj = load_project(_project_file(tmp_path))
    proj.enable_texture(0, "PbSO4", order=2)
    proj.params["h0:PbSO4:sh2_1"].value = 0.1
    proj.params.apply_all()
    pf = save_project(proj, tmp_path / "texture.kaisetsu.json")
    refine = ["refine", str(pf), "--recipe", "current", "--cycles", "1", "-q"]
    check = ["check", str(pf), "--starts", "0", "--no-models", "--jobs", "1", "-q"]
    note = (
        "このプロジェクトは kaisetsu 0.1.17 で保存されています。球面調和関数の集合組織(PBSO4:PbSO4)"
    )
    for argv in (refine, check):  # 今の版で保存したものには無い
        _code, data, _err = _json_cli(capsys, *argv)
        assert not any("で保存されています" in w for w in data["warnings"])
    saved = json.loads(pf.read_text(encoding="utf-8"))
    pf.write_text(json.dumps({**saved, "version": "0.1.17"}), encoding="utf-8")
    for argv in (refine, check):
        code, data, _err = _json_cli(capsys, *argv)
        assert code == 0 and data["warnings"][0].startswith(note)
        assert sum("で保存されています" in w for w in data["warnings"]) == 1
        # --json なしの標準出力は変えない(この注意はログとして標準エラーに出る)
        assert main(argv) == 0
        assert "で保存されています" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["refine", "PROJECT", "--lang", "--json"],
        ["check", "PROJECT", "--lang", "--json"],
        ["--lang", "--json", "refine", "PROJECT"],
        ["--lang", "--json", "check", "PROJECT"],
        ["refine", "PROJECT", "--json", "--lang"],
        ["check", "PROJECT", "--json", "--lang", "-q"],
    ],
    ids=" ".join,
)
def test_lang_without_a_language_does_not_swallow_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    """値を書き忘れた --lang が --json を飲み込んで、普通の表示で終わっていた。"""
    pf = _project_file(tmp_path)
    with pytest.raises(SystemExit) as e:
        main([str(pf) if a == "PROJECT" else a for a in argv])
    captured = capsys.readouterr()
    assert e.value.code == 2 and captured.out == "" and "--lang" in captured.err
    assert [p.name for p in tmp_path.iterdir()] == [pf.name]  # 精密化していない


@pytest.mark.parametrize(
    ("option", "saved"),
    [
        (["--lang=en_US"], "Saved: "),
        (["--lang", "EN"], "Saved: "),
        (["--lang", "中文"], "已保存："),
        (["--lang=zh-CN"], "已保存："),
    ],
    ids=["en_US", "EN", "chinese", "zh-CN"],
)
def test_other_spellings_of_the_language_are_accepted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], option: list[str], saved: str
) -> None:
    """ja / en / zh 以外の書き方も、--json の有無によらず今までどおり通る。"""
    argv = ["refine", str(_project_file(tmp_path)), "--recipe", "current", "--cycles", "1", "-q"]
    for args in ([*option, *argv], [*argv, *option]):
        assert main(args) == 0
        plain = capsys.readouterr()
        assert saved in plain.out and plain.err == ""
        code, _data, err = _json_cli(capsys, *args)
        assert code == 0 and err == plain.out


def test_pop_language() -> None:
    def pop(*argv: str) -> tuple[str | None, list[str]]:
        rest = list(argv)
        return _pop_language(rest), rest

    assert pop("--lang", "en", "calc", "p") == ("en", ["calc", "p"])
    assert pop("calc", "p", "--lang=zh", "-q") == ("zh", ["calc", "p", "-q"])
    assert pop("calc", "p", "--lang", "en", "--lang", "ja") == ("ja", ["calc", "p"])
    assert pop("calc", "p", "--lang=en_US") == ("en_US", ["calc", "p"])
    assert pop("calc", "p", "--lang", "-q") == (None, ["calc", "p", "--lang", "-q"])
    assert pop("calc", "p", "--lang") == (None, ["calc", "p", "--lang"])
    # -- より後ろはオプションではない
    assert pop("--lang", "en", "calc", "--", "--lang", "zh") == (
        "en",
        ["calc", "--", "--lang", "zh"],
    )


def test_check_json_warns_about_starts_and_models(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """warnings は、まとめに出す注意と同じ文。失敗した回の Rwp(NaN)などは null になる。"""
    nan, inf = float("nan"), float("inf")
    moved = Spread("P:A:uiso", 0.010, 0.001, -0.02, 0.010, "粗さ を使わない")
    res = _fake_result(
        starts=[
            StartRun(1, 0.05, 0.0001, "same"),
            StartRun(2, 0.07, 0.9, "worse"),
            StartRun(3, 0.045, -0.2, "better"),
            StartRun(4, nan, nan, "failed", "発散"),
        ],
        start_spread=[
            Spread("h0:P:md_r", 1.0, 0.1, 0.7, 1.3),
            Spread("P:A:x", 0.2, None, -inf, inf),
        ],
        models=[
            ModelRun("粗さ を使わない", "drop", -1, 0.08, 1.5, "worse", "", {}, moved),
            ModelRun("配向 (001)", "add", 1, 0.049, -0.03, "better"),
            ModelRun("偏光", "add", 0, nan, nan, "failed", "発散"),
        ],
        model_spread=[Spread("P:A:uiso", 0.010, 0.001, 0.010, 0.013, "配向 (001)")],
        correlation_factor=inf,
        better=Project(),
        chi2=nan,
        base_parameters={
            "P:A:uiso": (0.010, 0.001, True),
            "P:A:x": (nan, inf, True),
            "h0:P:scale": (1.0, 0.0, True),
            "h0:sample:disp_x": (0.0, None, True),
        },
    )
    monkeypatch.setattr(search, "stability_check", lambda *_a, **_k: res)
    pf = str(_project_file(tmp_path))
    code, data, err = _json_cli(capsys, "check", pf, "-q")
    assert code == 0 and data["chi2"] is None and data["rwp"] == 0.05
    assert data["parameters"] == {
        "P:A:uiso": {"value": 0.010, "esd": 0.001, "vary": True},
        "P:A:x": {"value": None, "esd": None, "vary": True},
        "h0:P:scale": {"value": 1.0, "esd": 0.0, "vary": True},  # 求まった 0 は 0 のまま
        "h0:sample:disp_x": {"value": 0.0, "esd": None, "vary": True},  # 感度の無い変数
    }
    detail = data["check"]
    assert detail["starts"][3] == {
        "index": 4, "status": "failed", "rwp": None, "increase": None, "message": "発散",
    }  # fmt: skip
    assert detail["start_spread"][1]["low"] is None and detail["start_spread"][1]["ratio"] is None
    assert detail["correlation_factor"] is None and detail["model_flag"] is None
    assert [m["comparable"] for m in detail["models"]] == [False, True, False]
    assert detail["models"][0]["moved"]["name"] == "P:A:uiso"
    assert detail["models"][1]["moved"] is None
    assert (detail["n_free"], detail["scale"], detail["need_same"]) == (3, 3.0, 0.002)
    assert [m["delta_free"] for m in detail["models"]] == [-1, 1, 0]
    assert detail["has_better"] is True
    # correlation_factor が無限大なので、esd の何倍かで知らせるものは出ない
    assert len(data["warnings"]) == 5 and all(w.split(":")[0] in err for w in data["warnings"])

    code, data, err = _json_cli(capsys, "check", pf, "-q", "--lang", "en")
    assert code == 0 and any("better solution" in w for w in data["warnings"])

    res.correlation_factor = 1.0
    code, data, err = _json_cli(capsys, "check", pf, "-q")
    texts = data["warnings"]
    assert len(texts) == 7
    for text, part in zip(
        texts,
        (
            "近くに別の最小があります(Rwp 7.000%",
            "今の解より良い解が見つかりました(Rwp 5.000% → 4.500%)",
            "精密化に失敗 1 回",
            "値が esd より大きくばらつく変数が 1 個あります(データで決まっていません): h0:P:md_r:",
            "「配向 (001)」を足すと有意に良くなります",
            "「粗さ を使わない」は残差が有意に悪くなります",
            "補正の選び方に依存しています): P:A:uiso:",
        ),
        strict=True,
    ):
        assert part in text and "\n" not in text


def test_check_json_without_problems_and_without_base_parameters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    res = _fake_result(starts=[StartRun(1, 0.05, 0.0, "same")])
    monkeypatch.setattr(search, "stability_check", lambda *_a, **_k: res)
    pf = _project_file(tmp_path)
    _code, data, _err = _json_cli(capsys, "check", str(pf))
    assert data["warnings"] == [] and data["chi2"] is None
    _assert_same_parameters(data, load_project(pf))  # 値が無ければ読み込んだプロジェクトのもの


def test_json_keys_do_not_depend_on_the_language(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pf = str(_two_phase_file(tmp_path))
    refine = ["refine", pf, "--recipe", "current", "--cycles", "5", "-q"]
    check = ["check", pf, "--starts", "1", "--jobs", "1", "-q"]
    trees: dict[str, list[object]] = {"refine": [], "check": []}
    names: list[set[str]] = []
    for lang in ("ja", "en", "zh"):
        for argv in (refine, check):
            code, data, _err = _json_cli(capsys, "--lang", lang, *argv)
            assert code == 0
            trees[argv[0]].append(_key_tree(data))
        assert data["check"]["models"] and data["check"]["model_spread"]
        names.append({s["name"] for s in data["check"]["model_spread"]})
    for ja, en, zh in trees.values():
        assert ja == en == zh
    # 重量分率の名前は言語で変わる(だからキーにせず、name の値に入れる)
    assert "重量分率 h0:Ni" in names[0] and names[0] != names[1] != names[2]


def test_json_turns_values_that_are_not_finite_into_null(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    nan, inf = float("nan"), float("inf")
    value = {
        "a": [nan, inf, -inf, np.float64("nan"), np.float32("inf"), 1.5],
        "b": (np.float32(0.5), np.int64(3), np.bool_(True), False, 7, None, "NaN"),
        "c": {"d": {"e": -inf}},
    }
    clean = _sanitize_json(value)
    assert clean == {
        "a": [None, None, None, None, None, 1.5],
        "b": [0.5, 3, True, False, 7, None, "NaN"],
        "c": {"d": {"e": None}},
    }
    assert [type(v) for v in clean["b"][:5]] == [float, int, bool, bool, int]
    json.dumps(clean, allow_nan=False)
    with pytest.raises(TypeError):
        _sanitize_json({"a": object()})

    real = Project.rfactors

    def not_finite(self: Project, **kw: Any) -> dict[str, RFactors]:
        out = real(self, **kw)
        return {**out, "total": dataclasses.replace(out["total"], rwp=nan, chi2=inf)}

    monkeypatch.setattr(Project, "rfactors", not_finite)
    pf = str(_project_file(tmp_path))
    code, data, _err = _json_cli(capsys, "refine", pf, "--recipe", "current", "--cycles", "1", "-q")
    assert code == 0 and data["rwp"] is None and data["chi2"] is None


def test_json_is_written_in_utf8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows でパイプにつなぐと標準出力は cp932 などになるが、JSON は UTF-8 で出す。

    標準出力の文字コードは元に戻し、そのあとの普通の出力は cp932 のままにする。
    """
    res = _fake_result(base_parameters={"硫酸鉛 é:cell:a": (8.48, None, False)})
    monkeypatch.setattr(search, "stability_check", lambda *_a, **_k: res)
    raw = io.BytesIO()
    pf = str(_project_file(tmp_path))
    with monkeypatch.context() as m:
        m.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp932"))
        assert main(["check", pf, "-q", "--json"]) == 0
        assert (sys.stdout.encoding, sys.stdout.errors) == ("cp932", "replace")
        written = raw.getvalue()
        print("続きの出力", flush=True)
        assert main(["check", pf, "-q"]) == 0
        sys.stdout.flush()
        after = raw.getvalue()[len(written) :].decode("cp932")
    assert list(json.loads(written.decode("utf-8"))["parameters"]) == ["硫酸鉛 é:cell:a"]
    assert after.splitlines() == ["続きの出力", *res.summary().splitlines()]


def test_json_restores_the_encoding_when_writing_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken(io.BytesIO):
        def write(self, _data: object) -> int:
            raise OSError("書けません")

    stream = io.TextIOWrapper(Broken(), encoding="cp932", errors="strict", write_through=True)
    with monkeypatch.context() as m:
        m.setattr(sys, "stdout", stream)
        with pytest.raises(OSError, match="書けません"):
            _run_with_json(argparse.Namespace(json=True), lambda _args: (0, {"a": 1}))
    assert (stream.encoding, stream.errors) == ("cp932", "strict")


def test_json_keeps_paths_that_are_not_valid_utf8(monkeypatch: pytest.MonkeyPatch) -> None:
    """UTF-8 で書けないファイル名(単独サロゲート)も、読み戻すと元の文字列になる。"""
    paths = {
        "plain": "a\udcff.csv",
        "backslash": "C:\\dir\\\udcff\udc80.csv",
        "text": "\\udcff.csv",  # 文字としての \udcff(サロゲートではない)
        "結果": "計算结果 é 😀.csv",
    }
    raw = io.BytesIO()
    args = argparse.Namespace(json=True)
    with monkeypatch.context() as m:
        m.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp932"))
        assert _run_with_json(args, lambda _args: (0, paths)) == 0
        written = raw.getvalue()
    text = written.decode("utf-8")
    assert json.loads(text) == paths
    assert "a\\udcff.csv" in text and "a?.csv" not in text
    assert '"結果": "計算结果 é 😀.csv"' in text  # ふつうの文字はそのまま
    # 文字コードを変えられない出力先でも同じ
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        assert _run_with_json(args, lambda _args: (0, paths)) == 0
    assert json.loads(buffer.getvalue()) == paths


def test_refine_json_output_path_that_is_not_valid_utf8(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """JSON のパスから、実際に書き出したファイルを開ける。"""
    csv = tmp_path / "a\udcff.csv"
    try:
        csv.touch()
    except (OSError, UnicodeError):
        pytest.skip("この名前のファイルを作れないファイルシステム(macOS など)")
    csv.unlink()
    pf = str(_project_file(tmp_path))
    code, data, _err = _json_cli(
        capsys, "refine", pf, "--recipe", "current", "--cycles", "1", "-q", "--csv", str(csv)
    )
    assert code == 0 and data["outputs"]["csv"] == str(csv)
    header = Path(data["outputs"]["csv"]).read_text(encoding="utf-8-sig").splitlines()[0]
    assert header.startswith("two_theta,")
