"""外部レビュー(2026-12-16)の回帰テスト: 精密化の中心と、状態の保存・復元。

ID は指摘の番号(RA = 精密化の核、P = 同じ範囲の別の指摘、RB = 手順と逐次精密化、
GA / GB = GUI、IO = 入出力、MI = その他)。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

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
    read_powder_data,
)
from kaisetsu.io.project import (
    clone_project,
    load_project,
    project_from_dict,
    project_to_dict,
    save_project,
)
from kaisetsu.refine import sequential
from kaisetsu.refine.lsq import FitResult
from kaisetsu.refine.project import HistogramEntry
from kaisetsu.refine.recipe import _tie_uiso_group
from kaisetsu.refine.undo import UndoState


def _pbso4(data_dir: Path, lo: float = 20.0, hi: float = 60.0) -> Project:
    """PbSO4(実験室 X 線、Cu Kα)。Pb が散乱を支配し、O の U_iso は標準手順が共通化する。"""
    proj = Project("pbso4")
    proj.add_phase(Structure.from_cif(str(data_dir / "pbso4" / "PbSO4-Wyckoff.cif")), name="PbSO4")
    proj.add_histogram(
        read_powder_data(data_dir / "pbso4" / "PBSO4.XRA").cropped(lo, hi),
        CWInstrument(Radiation.xray(1.5405, 1.5443, 0.5), u=0.002, v=-0.002, w=0.004),
        SampleGeometry(),
        n_background=3,
    )
    return proj


def _ni(a: float = 3.524) -> Structure:
    return Structure(
        Lattice.cubic(a),
        SpaceGroup.from_symbol("Fm-3m"),
        [AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)],
        name="Ni",
    )


def _nickel(
    end: float = 60.0, w: float = 0.004, start: float = 20.0
) -> tuple[Project, HistogramEntry]:
    """Ni(Cu Kα1、定数背景 10)の計算パターンをそのまま観測にしたプロジェクト。"""
    p = Project()
    p.add_phase(_ni(), name="Ni")
    x = np.linspace(start, end, round((end - start) * 100) + 1)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=w),
        background=ChebyshevBackground([10.0], start, end),
    )
    h.data.y[:] = p.calculate().y_calc
    return p, h


def _o_uiso(proj: Project) -> list[str]:
    return [
        p.name for p in proj.params if p.name.startswith("PbSO4:O") and p.name.endswith(":uiso")
    ]


# ----------------------------------------------------------------------
# RA-2: Ctrl+Z は標準手順の張った拘束・上下限・「精密化」のチェックも戻す
# ----------------------------------------------------------------------
def test_undo_state_restores_ties_limits_and_vary(data_dir: Path) -> None:
    proj = _pbso4(data_dir)
    names = _o_uiso(proj)
    for n, v in zip(names, (0.004, 0.012, 0.020), strict=True):
        proj.params[n].value = v
    proj.params.apply_all()
    proj.vary("h0:bkg:*", names[1])
    before = UndoState.capture(proj)
    values0 = proj.snapshot()
    vary0 = {p.name: p.vary for p in proj.params}
    y0 = proj.calculate(0).y_calc.copy()

    # 標準手順がすること: 軽原子の U_iso を共通にして 0 以上に限り、動かす量を選び直す
    tied = _tie_uiso_group(proj, "PbSO4", [n.split(":")[1] for n in names])
    assert tied is not None
    master, dependents = tied
    proj.fix_all()
    proj.vary("h0:inst:w", master)
    after = UndoState.capture(proj)
    values1 = proj.snapshot()
    vary1 = {p.name: p.vary for p in proj.params}
    assert values1 != values0

    before.restore(proj)
    assert all(proj.params[n].tie is None for n in names)
    assert proj.snapshot() == values0  # 従属にされていたサイトも個別の値に戻る
    assert proj.params[master].min == -0.05 and proj.params[master].min_limit is None
    assert {p.name: p.vary for p in proj.params} == vary0
    assert np.allclose(proj.calculate(0).y_calc, y0)
    # 作り直しても拘束と「0 以上」は戻ってこない
    proj.build_parameters()
    assert all(proj.params[n].tie is None for n in names)
    assert proj.params[master].min == -0.05

    # もう一度(やり直し)で、戻す前の状態に
    after.restore(proj)
    assert all(proj.params[n].tie is not None for n in dependents)
    assert proj.params[master].tie is None
    assert proj.params[master].min == 0.0 and proj.params[master].min_limit == 0.0
    assert proj.snapshot() == values1
    assert {p.name: p.vary for p in proj.params} == vary1


# ----------------------------------------------------------------------
# RA-3: Ctrl+Z は Le Bail の抽出強度の表も戻す
# ----------------------------------------------------------------------
def test_undo_state_restores_extracted_intensities(data_dir: Path) -> None:
    proj = _pbso4(data_dir, 20.0, 40.0)
    proj.start_le_bail("PbSO4")
    before = UndoState.capture(proj)
    table0 = dict(proj.phases["PbSO4"].f2_tables[0])
    rwp0 = proj.rfactors()["total"].rwp

    proj.vary("h0:bkg:*", "h0:inst:w")
    proj.refine(max_cycles=3)
    after = UndoState.capture(proj)
    table1 = dict(proj.phases["PbSO4"].f2_tables[0])
    rwp1 = proj.rfactors()["total"].rwp
    assert table1 != table0 and rwp1 < rwp0

    before.restore(proj)
    assert proj.phases["PbSO4"].f2_tables[0] == table0
    assert proj.rfactors()["total"].rwp == rwp0
    assert not proj.params.free()
    after.restore(proj)
    assert proj.phases["PbSO4"].f2_tables[0] == table1
    assert proj.rfactors()["total"].rwp == rwp1


# ----------------------------------------------------------------------
# GA-8 / IO-1: 直近の精密化の記録(未収束・相関・感度なし)は保存して開き直しても残る
# ----------------------------------------------------------------------
def _unconverged_nickel() -> Project:
    """評価回数の上限で止まり、ゼロ点と試料変位が区別できず、disp_x に感度が無い精密化の後。"""
    p, _h = _nickel()
    p.params["Ni:cell:a"].value = 3.5246
    p.params["h0:inst:w"].value = 0.006
    p.params.apply_all()
    p.vary(
        "h0:bkg:0", "h0:Ni:scale", "Ni:cell:a", "h0:inst:w",
        "h0:inst:zero", "h0:sample:displacement", "h0:sample:disp_x",
    )  # fmt: skip
    p.refine(max_cycles=1)
    return p


def test_last_fit_survives_save_and_reload(tmp_path: Path) -> None:
    p = _unconverged_nickel()
    fit = p.last_fit
    assert fit is not None and fit.hit_evaluation_limit
    assert fit.insensitive == ["h0:sample:disp_x"]
    p.last_fit = fit = replace(fit, degenerate=[["Ni:cell:a", "h0:inst:zero"]])
    notes = p.diagnostics()
    assert any("収束していません" in n for n in notes)
    assert any("相関" in n and "h0:sample:displacement" in n for n in notes)
    assert any("感度がありません" in n for n in notes)
    assert any("組み合わせでしか決まりません" in n for n in notes)

    path = save_project(p, tmp_path / "ni.kaisetsu.json")
    q = load_project(path)
    back = q.last_fit
    assert back is not None
    assert (back.success, back.status, back.message) == (fit.success, fit.status, fit.message)
    assert back.names == fit.names
    assert back.insensitive == fit.insensitive and back.degenerate == fit.degenerate
    assert (back.n_data, back.n_params, back.n_evaluations) == (
        fit.n_data, fit.n_params, fit.n_evaluations,
    )  # fmt: skip
    assert np.allclose(back.correlation, fit.correlation, atol=1e-12)
    assert np.allclose(back.esd, fit.esd, rtol=1e-12, atol=0.0)
    assert np.allclose(back.covariance, fit.covariance, rtol=1e-9, atol=0.0)
    q.rfactors()  # 残差の点検は計算パターンがあるときだけ動く(保存前と条件をそろえる)
    assert q.diagnostics() == notes
    # 複製(保存形式を経由する)でも同じ
    c = clone_project(p)
    c.rfactors()
    assert c.diagnostics() == notes


# ----------------------------------------------------------------------
# RA-6 / IO-7: Le Bail / Pawley 中に保存しても、構造に戻すとスケールのチェックが戻る
# ----------------------------------------------------------------------
def test_scale_check_returns_after_extraction_is_saved_and_reopened(
    data_dir: Path, tmp_path: Path
) -> None:
    for k, start in enumerate(("start_le_bail", "start_pawley")):
        proj = _pbso4(data_dir, 20.0, 40.0)
        proj.vary("h0:PbSO4:scale")
        getattr(proj, start)("PbSO4")
        assert proj.params["h0:PbSO4:scale"].locked
        reopened = load_project(save_project(proj, tmp_path / f"lb{k}.kaisetsu.json"))
        for q in (reopened, clone_project(proj), clone_project(reopened)):
            assert q.params["h0:PbSO4:scale"].locked and not q.params["h0:PbSO4:scale"].vary
            q.stop_extraction("PbSO4")
            scale = q.params["h0:PbSO4:scale"]
            assert not scale.locked and scale.vary
    # チェックの無かったスケールは、戻しても無いまま
    proj = _pbso4(data_dir, 20.0, 40.0)
    proj.start_le_bail("PbSO4")
    q = clone_project(proj)
    q.stop_extraction("PbSO4")
    assert not q.params["h0:PbSO4:scale"].vary


# ----------------------------------------------------------------------
# RA-8 / P-3: 感度が無くて外した変数は自由度に数えない
# ----------------------------------------------------------------------
def test_insensitive_variables_are_not_counted_as_degrees_of_freedom() -> None:
    def noisy() -> Project:
        p, h = _nickel(start=43.0, end=46.0)  # 301 点、111 反射だけ
        rng = np.random.default_rng(1)
        h.data.y[:] = h.data.y + rng.normal(0.0, 1.0, len(h.data.y))
        return p

    real = ("h0:bkg:0", "h0:Ni:scale", "Ni:cell:a")
    # Bragg-Brentano では x, y のずれは計算に効かない(チェックしても最小二乗から外される)
    dead = ("h0:sample:disp_x", "h0:sample:disp_y")
    a = noisy()
    a.vary(*real)
    fit_a = a.refine(max_cycles=10)
    b = noisy()
    b.vary(*real, *dead)
    fit_b = b.refine(max_cycles=10)
    assert sorted(fit_b.insensitive) == sorted(dead)
    assert fit_b.n_params == 5  # チェックした数はそのまま
    # 動かした変数は同じなので、χ² も esd も同じ(以前は自由度が 2 少なく、χ² が大きく出た)
    assert np.isclose(fit_b.chi2, fit_a.chi2, rtol=1e-9)
    for name in real:
        assert np.isclose(b.params[name].esd, a.params[name].esd, rtol=1e-6)
    ra, rb = a.rfactors()["total"], b.rfactors()["total"]
    assert rb.n_params == ra.n_params == 3
    assert np.isclose(rb.chi2, ra.chi2, rtol=1e-9) and np.isclose(rb.rexp, ra.rexp, rtol=1e-9)
    assert np.isclose(rb.chi2, fit_b.chi2, rtol=1e-9)
    # 開き直しても同じ自由度(直近の精密化の記録が残るので)
    assert np.isclose(clone_project(b).rfactors()["total"].chi2, rb.chi2, rtol=1e-9)


# ----------------------------------------------------------------------
# RB-1 / RB-2: 逐次精密化の振り直しを採らなかったら、1 回目の状態に(値を動かさずに)戻る
# ----------------------------------------------------------------------
def _sequence(
    tmp_path: Path, a_values: tuple[float, ...] = (4.000, 4.004)
) -> tuple[Project, list[Path]]:
    """格子定数を少しずつ変えた合成データの列と、1 つ目のデータを入れたプロジェクト。"""

    def cell(a: float) -> Structure:
        return Structure(
            Lattice.cubic(a),
            SpaceGroup.from_symbol("P m -3 m"),
            [AtomSite("Ni", "Ni", [0, 0, 0], u_iso=0.006)],
        )

    inst = CWInstrument(Radiation.xray(1.5406), w=0.004, s_l=0.01, h_l=0.01, polarization=0.7)
    x = np.arange(20.0, 80.0, 0.05)
    bkg = ChebyshevBackground([60.0, -5.0], 20.0, 80.0)
    rng = np.random.default_rng(1)
    paths = []
    for i, a in enumerate(a_values):
        y = calculate_pattern(
            x, [PhaseContribution(cell(a), scale=40.0)], inst, SampleGeometry(), bkg
        ).y_calc
        path = tmp_path / f"T{i}.xy"
        np.savetxt(path, np.column_stack([x, rng.poisson(y).astype(float)]))
        paths.append(path)
    proj = Project("seq")
    proj.add_phase(cell(4.0), name="Ni")
    proj.add_histogram(PowderData(*np.loadtxt(paths[0]).T), inst, SampleGeometry(), n_background=2)
    proj.phase_contribution(0, "Ni").scale = 40.0
    proj.build_parameters()
    proj.vary("h0:bkg:*", "h0:Ni:scale", "Ni:cell:a")
    return proj, paths


def test_sequence_keeps_the_first_attempt_exactly_when_the_retry_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj, paths = _sequence(tmp_path)
    calls = {"n": 0}
    first: dict[str, Any] = {}
    real_refine = proj.refine
    real_rf = proj.rfactors

    def refine(*args: Any, **kwargs: Any) -> FitResult:
        calls["n"] += 1
        if calls["n"] == 2:
            # 2 つ目のデータの 1 回目: 評価回数の上限で止まる(値は途中)
            fit = real_refine(*args, **{**kwargs, "max_cycles": 1})
            assert fit.hit_evaluation_limit
            first["fit"] = fit
            first["values"] = proj.snapshot()
            first["rwp"] = real_rf()[proj.histograms[0].name].rwp
            return fit
        if calls["n"] == 3:
            # 振り直し: 標準手順がするようにモデルの形を変えてから失敗する
            proj.add_hump(0, 50.0, 5.0, 30.0)
            proj.fix_all()
            raise RuntimeError("retry blew up")
        return real_refine(*args, **kwargs)

    def rfactors() -> dict[str, Any]:
        d = real_rf()
        if calls["n"] == 2:  # 1 回目を「大きく悪化」に見せて振り直させる
            d = {k: replace(v, rwp=v.rwp * 10 + 0.5) for k, v in d.items()}
        return d

    monkeypatch.setattr(proj, "refine", refine)
    monkeypatch.setattr(proj, "rfactors", rfactors)
    monkeypatch.setattr(sequential, "scan_all_cells", lambda project: [])
    res = sequential.refine_sequence(proj, paths, params=["Ni:cell:a"], cell_scan=True)
    row = res.rows[1]
    assert row.ok and "1 回目の結果を採用" in row.message and "未収束" in row.message
    assert calls["n"] == 3  # esd を付け直すための精密化はしない
    # 行の値・Rwp・esd は 1 回目のもの(以前はもう 1 サイクル回して値が動いた)
    assert row.values["Ni:cell:a"] == first["values"]["Ni:cell:a"]
    assert row.rwp == first["rwp"]
    k = first["fit"].names.index("Ni:cell:a")
    assert row.esds["Ni:cell:a"] == float(first["fit"].esd[k])
    # 振り直しが変えたモデルの形は残らない
    assert proj.histograms[0].humps == []
    assert proj.snapshot() == first["values"]
    assert sorted(proj.params.free_names()) == sorted(first["fit"].names)
    assert proj.last_fit is first["fit"]


def test_sequence_restores_the_model_shape_when_both_attempts_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj, paths = _sequence(tmp_path, (4.000, 4.004, 4.008))
    calls = {"n": 0}
    real_refine = proj.refine

    def refine(*args: Any, **kwargs: Any) -> FitResult:
        calls["n"] += 1
        if calls["n"] in (2, 3):  # 2 つ目のデータは 1 回目も振り直しも失敗
            proj.add_hump(0, 50.0, 5.0, 30.0)
            proj.params["Ni:cell:a"].value = 9.9
            raise RuntimeError("diverged")
        return real_refine(*args, **kwargs)

    monkeypatch.setattr(proj, "refine", refine)
    monkeypatch.setattr(sequential, "scan_all_cells", lambda project: [])
    res = sequential.refine_sequence(proj, paths, params=["Ni:cell:a"], cell_scan=True)
    assert [r.ok for r in res.rows] == [True, False, True]
    # 失敗した試行が足したハンプは、次のデータに残らない
    assert proj.histograms[0].humps == []
    assert not any(":hump" in n for n in proj.params.names())
    assert res.rows[2].values["Ni:cell:a"] == pytest.approx(4.008, abs=5e-4)


# ----------------------------------------------------------------------
# RB-8 / RB-10 / MI-7: 逐次精密化の入口の検査(点数が少なすぎるデータ、--hist の範囲外)
# ----------------------------------------------------------------------
def test_sequence_rejects_a_file_with_too_few_points(tmp_path: Path) -> None:
    proj, paths = _sequence(tmp_path)
    short = tmp_path / "short.xy"
    np.savetxt(short, np.loadtxt(paths[1])[::80])  # 15 点(形式を読み違えたときの点数)
    before = proj.snapshot()
    res = sequential.refine_sequence(proj, [short, paths[1]], params=["Ni:cell:a"])
    assert [r.ok for r in res.rows] == [False, True]
    assert "15 点しかありません" in res.rows[0].message
    assert before["Ni:cell:a"] == 4.0 and len(proj.histograms[0].data) == 1200


def test_sequence_rejects_a_histogram_index_out_of_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from kaisetsu.cli import _run

    proj, paths = _sequence(tmp_path)
    for bad in (1, 99, -1):  # -1 は「最後のヒストグラム」を黙って選んでいた
        with pytest.raises(ValueError, match="ヒストグラム"):
            sequential.refine_sequence(proj, paths, hist=bad)
    project_file = save_project(proj, tmp_path / "seq.kaisetsu.json")
    for bad in ("3", "-1"):
        assert _run(["sequence", str(project_file), str(paths[1]), "--hist", bad]) == 2
        out = capsys.readouterr()
        assert f"--hist {bad} はありません" in out.out and "Traceback" not in out.err
    # ヒストグラムの無いプロジェクトでも、トレースバックではなくエラーの文で終わる
    empty = save_project(Project("empty"), tmp_path / "empty.kaisetsu.json")
    assert _run(["sequence", str(empty), str(paths[1]), "--recipe", "standard"]) == 1
    assert "ヒストグラム 0 はありません" in capsys.readouterr().err


def test_projects_without_a_fit_record_still_open(tmp_path: Path) -> None:
    p = _unconverged_nickel()
    d = project_to_dict(p)
    assert d["schema_version"] == 2  # 項目を足しただけ。前の版でもこのファイルは開ける
    # 前の版で保存したファイル(項目が無い)
    old = {k: v for k, v in d.items() if k != "last_fit"}
    assert project_from_dict(old).last_fit is None
    # 精密化していないプロジェクト
    fresh, _h = _nickel()
    assert project_from_dict(project_to_dict(fresh)).last_fit is None
    # 記録が壊れている・今のパラメータと合わない(手で書き換えた)ときは、記録だけ捨てて開く
    for broken in (
        "x",
        {"names": ["no:such:param"], "esd": [0.0], "correlation": [[1.0]]},
        {**d["last_fit"], "correlation": [[1.0]]},
        {**d["last_fit"], "esd": None},
    ):
        q = project_from_dict({**d, "last_fit": broken})
        assert q.last_fit is None
        assert q.snapshot() == p.snapshot()
