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


# ----------------------------------------------------------------------
# RA-4: 拘束・固定を変えた後に、前の精密化の注意と esd を出さない
# ----------------------------------------------------------------------
def test_tie_drops_the_previous_fit_record_and_esd() -> None:
    p = _unconverged_nickel()
    assert p.params["h0:inst:zero"].esd is not None
    assert any("相関" in n and "h0:inst:zero" in n for n in p.diagnostics())
    p.tie("h0:inst:zero", "h0:sample:displacement")
    assert p.last_fit is None and p.params["h0:inst:zero"].esd is None
    notes = p.diagnostics()
    assert not any("相関" in n and "h0:inst:zero" in n for n in notes)
    assert not any("収束していません" in n for n in notes)


def test_position_correlation_note_needs_both_parameters_still_free() -> None:
    p = _unconverged_nickel()
    p.fix("h0:inst:zero")  # 注意に従って片方を固定した
    notes = p.diagnostics()
    assert not any("どちらかを固定してください" in n for n in notes)
    assert any("収束していません" in n for n in notes)  # 値は途中のままなので、こちらは残る


# ----------------------------------------------------------------------
# RA-5: 拘束の連鎖は主の側から順に評価する。自分自身への拘束は断る
# ----------------------------------------------------------------------
def test_chained_ties_are_evaluated_in_dependency_order() -> None:
    from kaisetsu.refine.parameters import Parameter, ParameterSet

    # b ← a が先にあり、後から a ← c を足す(b は a より前に並んでいる)
    ps = ParameterSet([Parameter("b", 0.0), Parameter("a", 1.0), Parameter("c", 5.0)])
    ps.tie("b", "a")
    ps.tie("a", "c", 2.0)
    ps["c"].vary = True
    ps.set_vector([3.0])
    assert ps["a"].value == 6.0 and ps["b"].value == 6.0  # 以前は b が 1 つ前の a(10)のまま
    with pytest.raises(ValueError, match="自分自身"):
        ps.tie("c", "c", 2.0, 1.0)
    with pytest.raises(ValueError, match="自分自身"):
        ps.tie("c", ["a", "c"], [1.0, 1.0])


def test_project_tie_updates_the_dependents_of_the_tied_parameter() -> None:
    # 立方晶の a を別の量に拘束すると、a に従属する b, c もその場で決め直してモデルに書く
    p, _h = _nickel()
    p.tie("Ni:cell:a", "h0:inst:w", 0.0, 3.6)  # a = 3.6(係数 0 の拘束で値だけ決める)
    assert [p.params[f"Ni:cell:{k}"].value for k in "abc"] == [3.6, 3.6, 3.6]
    p.calculate()
    assert np.allclose(p.phases["Ni"].structure.lattice.parameters[:3], 3.6)


# ----------------------------------------------------------------------
# RA-7: 使える観測点が 1 つも無い反射は「観測できた」に数えない
# ----------------------------------------------------------------------
def test_reflection_without_usable_points_is_not_observed() -> None:
    from kaisetsu.mem.mpf import observed_structure_factors

    p, h = _nickel()  # 111(44.5°)と 200(51.8°)
    assert h.data.weight is not None
    assert list(p.reflection_report().observed) == [True, True]
    # 200 のまわりの点がすべて重み 0(計数 0 の点は Poisson の重みが 0 になる)
    h.data.weight[np.abs(h.data.x - 51.85) < 1.5] = 0.0
    p.invalidate_results()
    rep = p.reflection_report()
    assert list(rep.observed) == [True, False]
    assert rep.r_bragg < 1e-9  # 111 だけで集計(完全に合ったデータ)
    # MEM には「観測していない」(σ = ∞)として渡る。以前は |F_obs| = |F_calc| ± 1% の拘束になった
    obs = observed_structure_factors(p, 0, "Ni")
    sigma = {tuple(int(v) for v in hk): float(s) for hk, s in zip(obs.hkl, obs.sigma, strict=True)}
    assert np.isinf(sigma[(2, 0, 0)]) and np.isfinite(sigma[(1, 1, 1)])


# ----------------------------------------------------------------------
# RA-9: 異方性変位パラメータのサイト対称は、座標と同じ許容差(距離)で決める
# ----------------------------------------------------------------------
def test_adp_site_symmetry_uses_the_same_tolerance_as_the_position() -> None:
    # a = 50 Å の P2。2 回軸から 0.012 Å(像との距離 0.024 Å > 0.01 Å)なので一般位置。
    # 分率座標の差は 0.00048 < 5e-4 で、以前は ADP だけが 2 回軸上として U12 = U23 = 0 に固定された
    st = Structure(
        Lattice.monoclinic(50.0, 6.0, 7.0, 100.0),
        SpaceGroup.from_symbol("P 1 2 1"),
        [
            AtomSite(
                "C1", "C", [0.00024, 0.12, 0.0], u_aniso=[0.02, 0.03, 0.04, 0.004, 0.005, 0.006]
            )
        ],
        name="big",
    )
    p = Project()
    p.add_phase(st, name="big")
    assert not any(p.params[f"big:C1:{k}"].locked for k in "xyz")
    assert p.params["big:C1:x"].value == 0.00024
    for name in ("u12", "u23"):
        q = p.params[f"big:C1:{name}"]
        assert not q.locked and q.tie is None and q.value != 0.0


# ----------------------------------------------------------------------
# RA-10: Le Bail / Pawley の相には R_F を出さない
# ----------------------------------------------------------------------
def test_extracted_phases_report_no_structure_r_factor(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    proj = _pbso4(data_dir, 20.0, 40.0)
    rep = proj.reflection_report(0, "PbSO4")
    assert np.isfinite(rep.r_f) and "R_F = —" not in proj.summary()
    assert rep.rfactor_text() == f"R_B = {100 * rep.r_bragg:.2f}%  R_F = {100 * rep.r_f:.2f}%"
    proj.vary("h0:bkg:*")
    proj.refine(max_cycles=2)
    for start in ("start_le_bail", "start_pawley"):
        getattr(proj, start)("PbSO4")
        assert proj.last_fit is None  # 強度の出どころを変えたので、前の精密化の記録は使えない
        rep = proj.reflection_report(0, "PbSO4")
        assert np.isnan(rep.r_f) and np.isfinite(rep.r_bragg)
        assert rep.rfactor_text() == f"R_B = {100 * rep.r_bragg:.2f}%  R_F = —"
        line = next(ln for ln in proj.summary().splitlines() if ln.startswith("  PbSO4:"))
        assert "R_F = —" in line and "nan" not in line
    # コマンドラインの表示も同じ
    from kaisetsu.cli import _report

    _report(proj, quiet=True)
    out = capsys.readouterr().out
    assert "  PbSO4: R_B = " in out and "R_F = —" in out and "nan" not in out
    proj.stop_extraction("PbSO4")
    assert np.isfinite(proj.reflection_report(0, "PbSO4").r_f)


# ----------------------------------------------------------------------
# RA-12: 同じ背景オブジェクトを 2 つのヒストグラムに渡しても共有しない
# ----------------------------------------------------------------------
def test_histograms_do_not_share_a_background_object() -> None:
    p = Project()
    p.add_phase(_ni(), name="Ni")
    x = np.linspace(20.0, 60.0, 401)
    bg = ChebyshevBackground([10.0, 1.0], 20.0, 60.0)
    inst = CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.004)
    for _ in range(2):
        p.add_histogram(PowderData(x, np.ones_like(x), weight=np.ones_like(x)), inst, background=bg)
    h0, h1 = p.histograms
    assert h0.background is not h1.background
    p.params["h0:bkg:0"].value = 50.0
    p.params["h0:bkg:0"].apply()
    assert h0.background.coefficients[0] == 50.0
    assert h1.background.coefficients[0] == 10.0 and bg.coefficients[0] == 10.0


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
