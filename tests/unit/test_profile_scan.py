"""値を固定して残りを精密化し直す走査(`kaisetsu.refine.profile_scan`)。

- 残差が独立で谷が放物線の量(合成データのスケール因子)では、1σ 相当の範囲が「値 ± esd」に一致する。
- 固定してあった値が合っていなければ、残差が最小になる値を見つけて知らせる。
- 範囲の内挿、端まで増えないときの扱い、上下限、拘束された量、中止。
- プロジェクトは書き換えない。別プロセスで走らせても同じ結果。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from kaisetsu.refine.profile_scan import (
    ProfilePoint,
    ProfileScanResult,
    ScanCancelled,
    default_span,
    profile_scan,
)
from tests.unit.test_search import _project, _refined, _synthetic


def _point(value: float, ssq: float) -> ProfilePoint:
    return ProfilePoint(value, ssq, 0.1, 1000.0, 9)


def _result(points: list[ProfilePoint], **kw: object) -> ProfileScanResult:
    base: dict[str, object] = {
        "name": "p",
        "unit": "",
        "start_value": 0.0,
        "esd": 0.5,
        "points": points,
        "need_sigma": 0.01,
        "need_wide": 0.04,
    }
    base.update(kw)
    return ProfileScanResult(**base)  # type: ignore[arg-type]


def test_interval_is_interpolated_where_the_increase_crosses_the_threshold() -> None:
    # δ(v) = 0.01 v²(v = ±1 で 1σ 相当、±2 で有意水準 1% の境目)
    res = _result([_point(float(v), 100.0 * (1.0 + 0.01 * v * v)) for v in range(-3, 4)])
    assert res.best.value == 0.0
    lo, hi = res.interval_sigma
    assert lo == pytest.approx(-1.0) and hi == pytest.approx(1.0)
    lo, hi = res.interval_wide
    assert lo == pytest.approx(-2.0) and hi == pytest.approx(2.0)
    # 1σ 相当の範囲の半分の幅 1.0 は esd 0.5 の 2 倍: esd が狭く出ていると注意する
    assert res.esd_ratio() == pytest.approx(2.0)
    notes = res.notes()
    assert any("esd の 2.0 倍" in n for n in notes), notes
    text = res.summary()
    assert "1σ 相当の範囲(残差の増加 1.00% 以内): -1.0 〜 1.0" in text
    assert "有意でない範囲(有意水準 1%、増加 4.00% 以内): -2.0 〜 2.0" in text


def test_open_side_is_reported_and_failed_points_are_skipped() -> None:
    nan = float("nan")
    points = [
        _point(-2.0, 110.0),
        _point(-1.0, 102.0),
        _point(0.0, 100.0),
        ProfilePoint(0.5, nan, nan, nan, 0, "発散"),
        _point(1.0, 100.5),
        _point(2.0, 101.0),
    ]
    res = _result(points, esd=None)
    lo, hi = res.interval_wide
    assert lo is not None and hi is None
    assert res.esd_ratio() is None
    notes = res.notes()
    assert any("大きい側は走査した範囲では残差が有意に増えません" in n for n in notes), notes
    assert any("1 点は精密化に失敗" in n for n in notes), notes
    assert "2.0 より上(走査した範囲では増えない)" in res.summary()
    # 上限に張り付いているなら、そこまでしか言えないと伝える
    capped = _result(points, esd=None, limits=(-math.inf, 2.0))
    assert any("上限より下としか言えません" in n for n in capped.notes())
    # どちらの側も増えない: 決まらない
    flat = _result([_point(float(v), 100.0 + 0.1 * abs(v)) for v in range(-2, 3)])
    assert flat.interval_wide == (None, None)
    assert any("このデータではこの量は決まりません" in n for n in flat.notes())


def test_increase_and_interval_when_the_smallest_residual_is_exactly_zero(tmp_path: Path) -> None:
    """雑音の無い計算データ: 0 でない点の増加は無限大で、範囲は最小の点に閉じる。

    以前はどの点の増加も 0 とし、Rwp が 40% の点があっても「この量は決まりません」と出していた。
    """

    def points(*others: ProfilePoint) -> list[ProfilePoint]:
        exact = ProfilePoint(0.0, 0.0, 0.0, 1000.0, 9)
        return sorted([_point(-1.0, 5.0), exact, _point(1.0, 3.0), *others], key=lambda p: p.value)

    res = _result(points(), esd=None)
    assert [res.increase(p) for p in res.points] == [math.inf, 0.0, math.inf]
    assert res.interval_sigma == res.interval_wide == (0.0, 0.0)
    assert res.esd_ratio() is None and res.notes() == []
    assert "nan" not in res.summary() and "inf" not in res.summary()
    path = tmp_path / "scan.csv"
    res.to_csv(path)
    rows = [row.split(",") for row in path.read_text(encoding="utf-8-sig").splitlines()[1:]]
    assert [row[2] for row in rows] == ["inf", "0", "inf"]
    # 丸めの誤差だけが残った点は、最小の点と同じ完全一致として扱う
    near = ProfilePoint(0.5, 1e-20, 1e-14, 1000.0, 9)
    res = _result(points(near), esd=0.5)
    assert res.increase(near) == 0.0 and res.interval_wide == (0.0, 0.5)
    # 全部の点が完全一致なら、今までどおり決まらない
    flat = _result([ProfilePoint(float(v), 0.0, 0.0, 1000.0, 9) for v in range(3)])
    assert flat.interval_wide == (None, None)


def test_minimum_away_from_the_start_is_reported() -> None:
    res = _result([_point(float(v), 100.0 + 5.0 * (v - 2) ** 2) for v in range(-1, 5)])
    assert res.best.value == 2.0
    assert any("走査の前の値(0.0)と違います" in n for n in res.notes()), res.notes()


def test_default_span() -> None:
    assert default_span(1.0, 0.01) == pytest.approx(0.08)
    assert default_span(4.0, None) == pytest.approx(0.2)
    assert default_span(4.0, 0.0) == pytest.approx(0.2)
    assert default_span(0.0, None) == pytest.approx(0.01)


def test_scale_factor_range_matches_the_esd() -> None:
    """正しいモデルと独立な誤差(ポアソン)なら、1σ 相当の範囲は値 ± esd に一致する。"""
    proj = _refined(_synthetic())
    before = proj.snapshot()
    lines: list[str] = []
    seen: list[ProfilePoint] = []
    res = profile_scan(
        proj, "h0:L:scale", span=4.0 * float(proj.params["h0:L:scale"].esd or 0.0),
        n_points=9, extend=False, progress=lines.append, on_point=seen.append,
    )  # fmt: skip
    assert proj.snapshot() == before  # 走査はプロジェクトを書き換えない
    assert len(res.points) == 9 and all(p.ok for p in res.points)
    assert len(seen) == 9
    assert res.best.value == pytest.approx(res.start_value)
    assert res.esd is not None and res.esd > 0.0
    ratio = res.esd_ratio()
    assert ratio is not None and 0.8 < ratio < 1.3, res.summary()
    lo, hi = res.interval_sigma
    assert lo is not None and hi is not None
    assert 0.5 * (lo + hi) == pytest.approx(res.start_value, abs=0.3 * res.esd)
    assert any("を基準にします" in line for line in lines)
    assert "h0:L:scale を固定して残りを精密化し直した結果(9 点" in res.summary()


def test_fixed_parameter_that_does_not_fit_is_found() -> None:
    """配向のあるデータで r を 1 に固定してある: 残差が最小になる r を見つけて知らせる。"""
    proj = _refined(_synthetic(po_r=0.75))
    assert not proj.params["h0:L:md_r"].vary
    res = profile_scan(proj, "h0:L:md_r", values=[0.6, 0.7, 0.75, 0.8, 0.9, 1.1])
    assert res.esd is None
    assert res.best.value == pytest.approx(0.75, abs=0.051)
    assert any("走査の前の値(1.00" in n and "と違います" in n for n in res.notes()), res.summary()
    lo, hi = res.interval_wide
    assert lo is not None and hi is not None and 0.6 < lo < hi < 0.9
    assert not proj.params["h0:L:md_r"].vary and proj.params["h0:L:md_r"].value == 1.0


def test_values_outside_the_limits_are_clipped() -> None:
    proj = _refined(_synthetic())
    p = proj.params["h0:L:scale"]
    p.max = p.value * 1.001
    res = profile_scan(proj, "h0:L:scale", span=0.01 * p.value, n_points=5, extend=False)
    assert max(pt.value for pt in res.points) == pytest.approx(p.max)
    assert res.limits[1] == pytest.approx(p.max)


def test_errors_and_cancel() -> None:
    proj = _refined(_synthetic())
    with pytest.raises(ValueError, match="ありません"):
        profile_scan(proj, "h0:L:nothing")
    locked = next(p for p in proj.params if p.locked)
    with pytest.raises(ValueError, match="固定して走査できません"):
        profile_scan(proj, locked.name)
    tied = next((p for p in proj.params if p.tie is not None), None)
    if tied is not None:
        with pytest.raises(ValueError, match="拘束されている"):
            profile_scan(proj, tied.name)
    with pytest.raises(ScanCancelled):
        profile_scan(proj, "h0:L:scale", cancel=lambda: True)
    unrefined = _project(_synthetic())
    with pytest.raises(ValueError, match="先に精密化"):
        profile_scan(unrefined, "h0:L:md_r")


def test_csv(tmp_path: Path) -> None:
    res = _result([_point(float(v), 100.0 * (1.0 + 0.01 * v * v)) for v in range(-1, 2)])
    path = tmp_path / "scan.csv"
    res.to_csv(path)
    rows = path.read_text(encoding="utf-8-sig").splitlines()
    assert rows[0] == "value,ssq,increase,rwp_percent,n_free,message"
    assert len(rows) == 4 and rows[2].startswith("0,100,0,")


@pytest.mark.slow
def test_scan_in_other_processes_gives_the_same_points() -> None:
    proj = _refined(_synthetic(po_r=0.75))
    values = [0.6, 0.7, 0.75, 0.8, 0.9]
    one = profile_scan(proj, "h0:L:md_r", values=values, jobs=1)
    lines: list[str] = []
    two = profile_scan(proj, "h0:L:md_r", values=values, jobs=2, progress=lines.append)
    assert not any("順に" in line for line in lines), lines
    assert [(p.value, p.ssq, p.rwp) for p in two.points] == [
        (p.value, p.ssq, p.rwp) for p in one.points
    ]


@pytest.mark.slow
def test_range_is_extended_until_the_increase_is_significant() -> None:
    """既定の幅が狭すぎても、端まで増えなければ外へ広げて範囲を閉じる。"""
    proj = _refined(_synthetic())
    esd = float(proj.params["h0:L:scale"].esd or 0.0)
    lines: list[str] = []
    res = profile_scan(proj, "h0:L:scale", span=0.5 * esd, n_points=5, progress=lines.append)
    assert any("範囲を広げます" in line for line in lines), lines
    lo, hi = res.interval_wide
    assert lo is not None and hi is not None
    assert len(res.points) > 5


def test_correlation_factor_is_reported_with_the_wider_range() -> None:
    points = [_point(float(v), 100.0 * (1.0 + 0.01 * v * v)) for v in range(-3, 4)]
    res = _result(points, correlation_factor=2.3)
    notes = res.notes()
    assert any("esd の 2.0 倍" in n and "2.3 倍ほど" in n for n in notes), notes
    assert not any("谷が放物線より平ら" in n for n in notes)
    # 相関で説明できる倍率を大きく超えていれば、谷が平らなことも伝える
    flat = _result(points, esd=0.25, correlation_factor=2.0)
    notes = flat.notes()
    assert any("esd の 4.0 倍" in n for n in notes) and any(
        "谷が放物線より平ら" in n for n in notes
    )


def test_cli_scan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from kaisetsu.cli import main
    from kaisetsu.io.project import save_project

    path = tmp_path / "p.kaisetsu.json"
    save_project(_refined(_synthetic()), path)
    out = tmp_path / "scan.csv"
    args = ["scan", str(path), "h0:L:scale", "--jobs", "1", "--points", "5"]
    assert main([*args, "--csv", str(out)]) == 0
    text = capsys.readouterr().out
    assert "h0:L:scale を固定して残りを精密化し直した結果" in text and "を基準にします" in text
    assert out.read_text(encoding="utf-8-sig").count("\n") >= 6
    assert main(["scan", str(path), "h0:L:nothing", "-q"]) == 2
    assert "ありません" in capsys.readouterr().out
