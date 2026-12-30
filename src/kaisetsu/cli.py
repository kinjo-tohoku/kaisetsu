"""コマンドライン(``kaisetsu`` / ``python -m kaisetsu`` / 配布物の ``kaisetsu-cli.exe``)。

GUI で作ったプロジェクトファイル(*.kaisetsu.json)を端末から精密化したり、多数のデータを
順に処理したりする。GUI(Qt)には依存しない。

    kaisetsu refine   PROJECT [--out OUT] [--csv ...] [--reflections ...] [--unexplained ...]
                      [--cif ...] [--pdcif ...] [--json]
    kaisetsu search   PROJECT [--budget 秒] [--jobs 数] [--initial standard|current] [--record ...]
                      [--json]                        じっくり自動探索
    kaisetsu scan     PROJECT NAME [--span 幅] [--points 数] [--jobs 数] [--csv ...] [--json]
                                                      値を固定して残りを精密化し直す(決まり具合)
    kaisetsu check    PROJECT [--starts 回数] [--no-models] [--jobs 数] [--record ...] [--json]
                                                      初期値・補正モデルを変えて解き直す(結果の確かさ)
    kaisetsu calc     PROJECT [--csv ...] [--json]   精密化せずに計算と R 因子だけ
    kaisetsu lattice  DATA... --cif CIF [--inst TEMPLATE | --preset NAME] [--csv ...] [--json]
    kaisetsu sequence PROJECT DATA... [--csv ...] [--json]
                                                      連続データ(温度・時間系列)の逐次精密化
    kaisetsu presets                                  装置プリセットの一覧
    kaisetsu selftest                                 動作確認
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import redirect_stdout
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kaisetsu import __version__
from kaisetsu.i18n import tr

if TYPE_CHECKING:
    from kaisetsu.refine.lattice import LatticeBatch
    from kaisetsu.refine.profile_scan import ProfileScanResult
    from kaisetsu.refine.project import Project
    from kaisetsu.refine.recipe import Recipe
    from kaisetsu.refine.search import SearchResult
    from kaisetsu.refine.search.reliability import Spread, StabilityResult
    from kaisetsu.refine.sequential import SequenceResult

PROJECT_SUFFIX = ".kaisetsu.json"
#: --json で出す JSON の形の版。キーの意味を変えるか、キーを消すときに上げる
CLI_JSON_SCHEMA_VERSION = 1
#: --json の "outputs" のキー(書き出さなかったものは null)
_JSON_OUTPUTS = ("project", "csv", "reflections", "unexplained", "cif", "pdcif", "record")
#: --json で、共通のキーの後ろに置くコマンドごとの詳しい結果のキー(calc には無い)。refine の
#: "check" は中身が無くいつも null だが、最初の版からあるキーなので残す
_JSON_DETAIL_KEYS = {
    "refine": "check",
    "check": "check",
    "search": "search",
    "scan": "scan",
    "lattice": "lattice",
    "sequence": "sequence",
}


def _out_path(project_path: Path, out: str | None) -> Path:
    """--out が無ければ <名前>_refined.kaisetsu.json(入力は上書きしない)。"""
    if out:
        return Path(out)
    name = project_path.name
    stem = name[: -len(PROJECT_SUFFIX)] if name.endswith(PROJECT_SUFFIX) else project_path.stem
    return project_path.with_name(f"{stem}_refined{PROJECT_SUFFIX}")


def _say(quiet: bool, msg: str) -> None:
    if not quiet:
        print(msg, flush=True)


def _report(project: object, quiet: bool) -> None:
    """R 因子と診断を出す。未収束(評価回数の上限で停止)の注意は --quiet でも出す。"""
    from kaisetsu.refine.lsq import convergence_note
    from kaisetsu.refine.project import Project

    assert isinstance(project, Project)
    rf = project.rfactors()
    for i, h in enumerate(project.histograms):
        print(f"h{i} ({h.name}): {rf[h.name]}")
    for i, g in enumerate(project.pdf_datasets):
        print(f"g{i} ({g.name}): {rf[f'g{i}']}")
    if len(project.histograms) > 1 and "total" in rf:
        print(tr("全体: {rf}", rf=rf["total"]))
    for i, h in enumerate(project.histograms):
        for name in h.contributions:
            rep = project.reflection_report(i, name)
            print(f"  {name}: {rep.rfactor_text()}")
    for name, ph in project.phases.items():
        ph.sync()
        print(
            tr(
                "相 {name}: {spacegroup}, {lattice}",
                name=name,
                spacegroup=ph.structure.spacegroup.symbol,
                lattice=ph.structure.lattice,
            )
        )
    # 未収束の注意は --quiet でも出す。diagnostics() は接頭辞「注意: 」の無い形
    # (prefix=False)で入れるので、同じ形と比べる(訳した文から日本語の接頭辞は外せない)
    unconverged = convergence_note(project.last_fit, prefix=False)
    if not quiet:
        reach = project.reach_report()
        if reach:
            print(tr("どこまで決まったか:"))
            for line in reach:
                print("  " + line)
    for note in project.diagnostics():
        if not quiet or note == unconverged:
            print(tr("注意: {note}", note=note))


def _save_outputs(project: object, args: argparse.Namespace) -> tuple[dict[str, str], list[str]]:
    """指定されたファイルを書き出す。書き出したもの(指定の名前 → パス)と、飛ばした注意を返す。"""
    from kaisetsu.crystal.cif import write_structure
    from kaisetsu.io.export import (
        write_pattern_csv,
        write_reflections_csv,
        write_unexplained_peaks_csv,
    )
    from kaisetsu.refine.project import Project

    assert isinstance(project, Project)
    written: dict[str, str] = {}
    notes: list[str] = []
    if args.csv:
        if project.histograms:
            p = write_pattern_csv(project, args.hist, args.csv)
            print(tr("計算パターン: {path}", path=p))
        else:
            # PDF だけのプロジェクト(以前は IndexError。レビュー 2026-12-12 RA-6)
            from kaisetsu.io.export import write_pdf_csv

            p = write_pdf_csv(project, args.hist, args.csv)
            print(tr("計算 G(r): {path}", path=p))
        written["csv"] = str(p)
    has_pattern = bool(project.histograms)
    if (args.reflections or args.unexplained) and not has_pattern:
        # この 2 つだけを飛ばす(以前はここで戻り、後ろの --cif も黙って書き出さなかった)
        notes.append(tr("粉末パターンが無いので、反射リストと説明できないピークは書き出しません"))
        print(tr("注意: {note}", note=notes[-1]))
    if args.reflections and has_pattern:
        p = write_reflections_csv(project, args.hist, args.reflections)
        print(tr("反射リスト: {path}", path=p))
        written["reflections"] = str(p)
    if args.unexplained and has_pattern:
        p = write_unexplained_peaks_csv(project, args.unexplained, args.hist)
        n = max(len(p.read_text(encoding="utf-8").splitlines()) - 1, 0)
        print(tr("説明できないピークの一覧({n} 本): {path}", n=n, path=p))
        written["unexplained"] = str(p)
    if args.cif:
        names = _matching_phases(project, args.phase)
        if not names:
            raise ValueError(_no_phase_for_cif())
        name = names[0]
        ph = project.phases[name]
        ph.sync()
        write_structure(ph.structure, args.cif)
        print(tr("CIF({name}): {path}", name=name, path=args.cif))
        written["cif"] = str(Path(args.cif))
    if getattr(args, "pdcif", None):
        if has_pattern:
            from kaisetsu.io.pdcif_export import write_pdcif

            p = write_pdcif(project, args.pdcif)
            print(tr("pdCIF: {path}", path=p))
            written["pdcif"] = str(p)
        else:
            notes.append(tr("粉末パターンが無いので、pdCIF は書き出しません"))
            print(tr("注意: {note}", note=notes[-1]))
    return written, notes


# ---------------------------------------------------------------- --json
def _sanitize_json(value: Any) -> Any:
    """JSON にできる組み込みの型にそろえる。NaN と無限大は JSON に無いので None にする。"""
    import numpy as np

    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool | np.bool_):  # bool は int の一種なので先に見る
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        v = float(value)  # 拡張倍精度の大きな値は、倍精度に直すと無限大になる。直してから見る
        return v if math.isfinite(v) else None
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sanitize_json(v) for v in value]
    raise TypeError(f"JSON にできない型です: {type(value).__name__}")


def _run_with_json(
    args: argparse.Namespace,
    run: Callable[[argparse.Namespace], tuple[int, dict[str, Any] | None]],
) -> int:
    """run を動かして終了コードを返す。--json なら、標準出力には結果の JSON だけを出す。

    run の中で標準出力に出す文(経過、結果の表示、保存の通知、引数の誤り)は、そのまま標準エラーに
    回す。結果の無い終わり方(引数の誤りなど)では、標準出力には何も出さない。

    JSON は ASCII だけで書く(日本語などは `\\uXXXX`)。日本語の Windows では、PowerShell や Python の
    subprocess(text=True)が受け取った出力を cp932 として読むので、UTF-8 で書くと文が化けたり、
    JSON として読めなくなったりする。ASCII だけなら、どの文字コードで読んでも同じになる。
    """
    if not args.json:
        return run(args)[0]
    with redirect_stdout(sys.stderr):
        code, payload = run(args)
    if payload is None:
        return code
    text = json.dumps(_sanitize_json(payload), ensure_ascii=True, allow_nan=False, indent=2)
    print(text, flush=True)  # 書けなかったときに、ここで例外にする
    return code


def _json_payload(
    command: str,
    *,
    rwp: float | None = None,
    chi2: float | None = None,
    converged: bool | None = None,
    parameters: dict[str, Any] | None = None,
    warnings: list[str],
    outputs: dict[str, str],
    detail: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """どのコマンドにも共通の JSON の形。キーは表示の言語によらない。

    該当しない項目は None のまま渡す。detail はコマンドごとの詳しい結果(`_JSON_DETAIL_KEYS`)。
    """
    payload: dict[str, Any] = {
        "schema_version": CLI_JSON_SCHEMA_VERSION,
        "command": command,
        "rwp": rwp,
        "chi2": chi2,
        "converged": converged,
        "parameters": parameters,
        "warnings": warnings,
        "outputs": {k: outputs.get(k) for k in _JSON_OUTPUTS},
    }
    key = _JSON_DETAIL_KEYS.get(command)
    if key is not None:
        payload[key] = detail
    return payload


def _json_parameter(value: float, esd: float | None, vary: bool) -> dict[str, Any]:
    return {"value": value, "esd": esd, "vary": vary}


def _json_parameters(project: Project) -> dict[str, Any]:
    """全パラメータの値と esd。拘束で従属するものは vary が偽でも、伝播した esd を持つ。

    データに感度の無い変数の esd は、求まっていないのに 0 で入っている。それに拘束で従う量には、
    ほかの変数の分だけの小さい esd が入ることがある。どちらも None にする
    (`Project.insensitive_names`)。残差が 0 のデータで求まった 0 はそのまま出す。
    """
    insensitive = set(project.insensitive_names())
    free = {p.name: k for k, p in enumerate(project.params.free())}
    out: dict[str, Any] = {}
    for p in project.params:
        # 拘束で従うものは、主が動いているときだけ(主を固定に変えたあとの esd は、前の状態の値)
        refined = p.is_free or bool(project._linear_dependence(p.name, free))
        esd = p.esd if refined and p.name not in insensitive else None
        out[p.name] = _json_parameter(p.value, esd, p.is_free)
    return out


def _json_spread(s: Spread) -> dict[str, Any]:
    return {
        "name": s.name,
        "value": s.value,
        "esd": s.esd,
        "low": s.low,
        "high": s.high,
        "shift": s.shift,
        "ratio": s.ratio,
        "where": s.where,
    }


def _json_check(res: StabilityResult) -> dict[str, Any]:
    """点検の詳しい結果。重量分率の名前は表示の言語で変わるので、キーにせず name の値に入れる。"""
    return {
        "n_free": res.n_free,
        "scale": res.scale,
        "need_same": res.need_same,
        "correlation_factor": res.correlation_factor,
        "model_flag": res.model_flag,
        "seconds": res.seconds,
        "has_better": res.better is not None,
        "starts": [
            {
                "index": s.index,
                "status": s.status,
                "rwp": s.rwp,
                "increase": s.increase,
                "message": s.message,
            }
            for s in res.starts
        ],
        "start_spread": [_json_spread(s) for s in res.start_spread],
        "models": [
            {
                "title": m.title,
                "kind": m.kind,
                "delta_free": m.delta_free,
                "status": m.status,
                "rwp": m.rwp,
                "increase": m.increase,
                "message": m.message,
                "comparable": m.comparable,
                "moved": _json_spread(m.moved) if m.moved is not None else None,
            }
            for m in res.models
        ],
        "model_spread": [_json_spread(s) for s in res.model_spread],
    }


def _json_search(res: SearchResult) -> dict[str, Any]:
    """自動探索の詳しい結果(試した手の全部と、残った問題)。"""
    return {
        "stopped": res.stopped,
        "seconds": res.seconds,
        "rwp_initial": res.initial.rwp,
        "rwp_final": res.final.rwp,
        "n_free_initial": res.initial.n_free,
        "n_free_final": res.final.n_free,
        "n_trials": len(res.steps),
        "n_adopted": len(res.adopted),
        "notes": list(res.notes),
        "steps": [
            {
                "round": s.round,
                "kind": s.move.kind,
                "title": s.move.title,
                "rwp_before": s.rwp_before,
                "rwp_after": s.rwp_after,
                "n_free_before": s.n_free_before,
                "n_free_after": s.n_free_after,
                "delta_free": s.n_free_after - s.n_free_before,
                "accepted": s.accepted,
                "adopted": s.adopted,
                "reason": s.reason,
                "seconds": s.seconds,
                "notes": list(s.notes),
            }
            for s in res.steps
        ],
        "remaining_issues": [
            {"kind": i.kind, "target": i.target, "hard": i.hard, "message": i.message}
            for i in res.final.issues
        ],
    }


def _json_scan(res: ProfileScanResult) -> dict[str, Any]:
    """走査の詳しい結果。精密化できた点が 1 つも無ければ、最小の点から決まる項目は None。"""
    best = res.best if res.good else None
    nothing = [None, None]
    return {
        "name": res.name,
        "unit": res.unit,
        "start_value": res.start_value,
        "esd": res.esd,
        "best_value": best.value if best is not None else None,
        "best_rwp": best.rwp if best is not None else None,
        "need_sigma": res.need_sigma,
        "need_wide": res.need_wide,
        "interval_sigma": list(res.interval_sigma) if best is not None else nothing,
        "interval_wide": list(res.interval_wide) if best is not None else nothing,
        "esd_ratio": res.esd_ratio() if best is not None else None,
        "correlation_factor": res.correlation_factor,
        "limits": list(res.limits),
        "seconds": res.seconds,
        "points": [
            {
                "value": p.value,
                "ok": p.ok,
                "rwp": p.rwp,
                "ssq": p.ssq,
                "increase": res.increase(p) if p.ok else None,
                "n_eff": p.n_eff,
                "n_free": p.n_free,
                "message": p.message,
            }
            for p in res.points
        ],
    }


def _json_lattice(batch: LatticeBatch) -> dict[str, Any]:
    """データごとの格子定数。失敗したデータも ok が偽の行として入る。

    データに感度が無くて求まらなかった esd は、`_json_parameters` と同じく None にする。
    """
    from kaisetsu.refine.lattice import CELL_NAMES, CellResult, LatticeResult

    def cell(c: CellResult, insensitive: set[str]) -> dict[str, Any]:
        unknown = {nm for nm in CELL_NAMES if f"{c.phase}:cell:{nm}" in insensitive}
        return {
            "phase": c.phase,
            "values": {nm: c.values.get(nm) for nm in CELL_NAMES},
            "esds": {nm: None if nm in unknown else c.esds.get(nm) for nm in CELL_NAMES},
            "volume": c.volume,
            "volume_esd": None if unknown else c.volume_esd,
            "n_reflections": c.n_reflections,
        }

    def result(r: LatticeResult) -> dict[str, Any]:
        insensitive = set(r.insensitive)
        return {
            "name": r.name,
            "path": r.path,
            "ok": r.ok,
            "message": r.message,
            "rwp": r.rwp,
            "chi2": r.chi2,
            "n_points": r.n_points,
            "elapsed": r.elapsed,
            "warnings": list(r.warnings),
            "cells": [cell(c, insensitive) for c in r.cells],
            "position": {
                n: {"value": v, "esd": None if n in insensitive else e}
                for n, (v, e) in r.position.items()
            },
        }

    return {
        "ok": all(r.ok for r in batch.results),
        "results": [result(r) for r in batch.results],
    }


def _json_sequence(res: SequenceResult) -> dict[str, Any]:
    """データごとの逐次精密化の結果。失敗した行のパラメータは、値も esd も None。

    データに感度が無くて求まらなかった esd は、`_json_parameters` と同じく None にする。
    """
    from kaisetsu.refine.sequential import SequenceRow

    def row(r: SequenceRow) -> dict[str, Any]:
        insensitive = set(r.insensitive)
        return {
            "name": r.name,
            "path": r.path,
            "ok": r.ok,
            "rwp": r.rwp,
            "chi2": r.chi2,
            "elapsed": r.elapsed,
            "message": r.message,
            "parameters": {
                n: {"value": r.values.get(n), "esd": None if n in insensitive else r.esds.get(n)}
                for n in res.param_names
            },
        }

    return {
        "ok": all(r.ok for r in res.rows),
        "param_names": list(res.param_names),
        "rows": [row(r) for r in res.rows],
    }


# ---------------------------------------------------------------- サブコマンド
def _check_hist(project: object, args: argparse.Namespace) -> str | None:
    """--hist が範囲外ならその説明(表示の言語)。以前は書き出しで IndexError(レビュー RA-10)。"""
    from kaisetsu.refine.project import Project

    assert isinstance(project, Project)
    n = len(project.histograms) or len(project.pdf_datasets)
    wants = any(getattr(args, k, None) for k in ("csv", "reflections", "unexplained"))
    if wants and not 0 <= args.hist < n:
        if project.histograms:
            return tr(
                "--hist {hist} はありません(ヒストグラムは 0〜{last} の {n} 個)",
                hist=args.hist,
                last=n - 1,
                n=n,
            )
        return tr(
            "--hist {hist} はありません(PDF データは 0〜{last} の {n} 個)",
            hist=args.hist,
            last=n - 1,
            n=n,
        )
    return None


def _matching_phases(project: object, phase: str | None) -> list[str]:
    """--phase(名前か、Pb* のようなパターン)に合う相の名前。指定が無ければ全部。"""
    from kaisetsu.refine.project import Project

    assert isinstance(project, Project)
    return [n for n in project.phases if not phase or fnmatchcase(n, phase)]


def _no_phase_for_cif() -> str:
    return tr("--cif で書き出す相がありません(プロジェクトに相がありません)")


def _check_phase(project: object, args: argparse.Namespace) -> str | None:
    """--phase に合う相が無い、--cif で書き出す相が無いときの説明(表示の言語)。

    以前は、打ち間違えた --phase をどの段階にも一致しないパターンとして黙って読み飛ばし、背景と
    装置だけを精密化した結果を保存していた。相の無いプロジェクトの --cif は StopIteration で
    落ちていた(レビュー 2026-12-16 MI-6、MI-8)。
    """
    from kaisetsu.refine.project import Project

    assert isinstance(project, Project)
    phase = getattr(args, "phase", None)
    if phase and not _matching_phases(project, phase):
        return tr(
            "--phase {phase} に合う相がありません(相: {names})",
            phase=phase,
            names=", ".join(project.phases) or tr("なし"),
        )
    if getattr(args, "cif", None) and not project.phases:
        return _no_phase_for_cif()
    return None


def _check_args(project: object, args: argparse.Namespace) -> str | None:
    """精密化・計算を始める前に確かめる引数(--hist、--phase、--cif)。"""
    return _check_hist(project, args) or _check_phase(project, args)


#: `refine` の --cycles の既定(各段階の最大反復回数)。PDF の手順は、指定が無ければ段階ごとの値のまま
DEFAULT_CYCLES = 15
#: `refine` の指定のうち、粉末の標準の手順だけで使うもの(名前 → 指定していないときの値)
_POWDER_ONLY: dict[str, object] = {
    "position": "auto",
    "displacement": False,
    "preferred_orientation": False,
    "roughness": False,
    "no_cell_scan": False,
    "no_kalpha2_trial": False,
    "kalpha2": None,
    "no_humps": False,
}


def _set_cycles(recipe: Recipe, cycles: int) -> None:
    """手順の各段階の最大反復回数を cycles に、最後の段階だけその 2 倍にする。"""
    # 段階の名前が表示の言語に訳されていても見分けられるように、訳した名前とも比べる
    final = {"最終(全パラメータ)", tr("最終(全パラメータ)")}
    for s in recipe.steps:
        s.max_cycles = cycles * 2 if s.name in final else cycles


def cmd_refine(args: argparse.Namespace) -> int:
    return _run_with_json(args, _refine)


def _refine(args: argparse.Namespace) -> tuple[int, dict[str, Any] | None]:
    from kaisetsu.io.project import load_project_with_notes, save_project
    from kaisetsu.refine.recipe import pdf_recipe, standard_recipe

    path = Path(args.project)
    project, load_notes = load_project_with_notes(path)
    err = _check_args(project, args)
    if err:
        print(err)
        return 2, None
    notes: list[str] = []
    t0 = time.perf_counter()
    cycles = DEFAULT_CYCLES if args.cycles is None else args.cycles
    if args.recipe == "current":
        if not project.params.free():
            print(
                tr(
                    "精密化にチェックの入ったパラメータがありません"
                    "(--recipe standard を使ってください)"
                )
            )
            return 1, None
        _say(
            args.quiet,
            tr(
                "現在チェックの入っている {n} 変数で精密化します",
                n=len(project.params.free()),
            ),
        )
        project.refine(max_cycles=cycles)
    elif not project.histograms and project.pdf_datasets:
        # PDF だけのプロジェクトには PDF の手順(以前は粉末の手順を走らせ、スケールも動かずに
        # 終わっていた。レビュー 2026-12-12 RA-6)
        ignored = [
            "--" + name.replace("_", "-")
            for name, unset in _POWDER_ONLY.items()
            if getattr(args, name) != unset
        ]
        if ignored:
            notes.append(
                tr(
                    "PDF の手順では使わない指定です(無視します): {options}",
                    options=", ".join(ignored),
                )
            )
            print(notes[-1])
        pdf = pdf_recipe(
            args.phase or "*",
            coordinates=not args.no_coordinates,
            adp=not args.no_adp,
            occupancy=args.occupancy,
        )
        if args.cycles is not None:
            _set_cycles(pdf, args.cycles)
        n0 = len(project.log)
        pdf.run(project)
        if args.verbose:
            for line in project.log[n0:]:
                print("  " + line)
    else:
        recipe = standard_recipe(
            args.phase or "*",
            "h*",
            coordinates=not args.no_coordinates,
            adp=not args.no_adp,
            occupancy=args.occupancy,
            position="displacement" if args.displacement else args.position,
            preferred_orientation=args.preferred_orientation,
            roughness=args.roughness,
            try_no_kalpha2=not args.no_kalpha2_trial,
            kalpha2=args.kalpha2,
            humps=not args.no_humps,
            cell_scan=not args.no_cell_scan,
        )
        # 「どこまで決まったか」は結果のところで出す(ログにも入れると -v で 2 回出る)
        recipe.report_reach = False
        _set_cycles(recipe, cycles)

        def _progress(step: object, res: object) -> None:
            rf = project.rfactors()["total"]
            _say(
                args.quiet,
                tr(
                    "[{step}] 変数 {n}  Rwp = {rwp:.3f}%  χ² = {chi2:.3f}",
                    # Step.name は ID(日本語)。表示のときに今の言語にする
                    step=tr(getattr(step, "name", "")),
                    n=len(project.params.free()),
                    rwp=100 * rf.rwp,
                    chi2=rf.chi2,
                ),
            )

        n0 = len(project.log)
        recipe.run(project, progress=_progress)
        if args.verbose:
            for line in project.log[n0:]:
                print("  " + line)
    _say(args.quiet, f"({time.perf_counter() - t0:.1f} s)")
    _report(project, args.quiet)
    out = _out_path(path, args.out)
    save_project(project, out)
    print(tr("保存: {path}", path=out))
    written, skipped = _save_outputs(project, args)
    if not args.json:
        return 0, None
    total = project.rfactors().get("total")
    return 0, _json_payload(
        "refine",
        rwp=total.rwp if total is not None else None,
        chi2=total.chi2 if total is not None else None,
        converged=project.last_fit.success if project.last_fit is not None else None,
        parameters=_json_parameters(project),
        warnings=[*load_notes, *project.diagnostics(), *notes, *skipped],
        outputs={"project": str(out), **written},
    )


def cmd_search(args: argparse.Namespace) -> int:
    return _run_with_json(args, _search)


def _search(args: argparse.Namespace) -> tuple[int, dict[str, Any] | None]:
    from kaisetsu.io.project import load_project_with_notes, save_project
    from kaisetsu.refine.search import auto_search, default_jobs

    path = Path(args.project)
    project, load_notes = load_project_with_notes(path)
    err = _check_args(project, args)
    if err:
        print(err)
        return 2, None
    if not project.histograms:
        print(tr("じっくり自動探索は粉末回折のヒストグラムがあるプロジェクトで使えます"))
        return 2, None
    if args.initial == "current" and not project.params.free():
        print(
            tr(
                "精密化にチェックの入ったパラメータがありません"
                "(--initial standard を使ってください)"
            )
        )
        return 1, None
    res = auto_search(
        project,
        initial=args.initial,
        recipe_options={"coordinates": not args.no_coordinates, "adp": not args.no_adp},
        time_budget=args.budget,
        max_rounds=args.rounds,
        jobs=args.jobs if args.jobs > 0 else default_jobs(),
        progress=None if args.quiet else (lambda s: print(s, flush=True)),
    )
    print(res.summary())
    if args.record:
        Path(args.record).write_text(res.record(), encoding="utf-8")
        print(tr("探索の記録: {path}", path=args.record))
    _report(project, args.quiet)
    out = _out_path(path, args.out)
    save_project(project, out)
    print(tr("保存: {path}", path=out))
    written, skipped = _save_outputs(project, args)
    if not args.json:
        return 0, None
    total = project.rfactors().get("total")
    record = {"record": str(Path(args.record))} if args.record else {}
    return 0, _json_payload(
        "search",
        rwp=total.rwp if total is not None else None,
        chi2=total.chi2 if total is not None else None,
        converged=project.last_fit.success if project.last_fit is not None else None,
        parameters=_json_parameters(project),
        warnings=[*load_notes, *project.diagnostics(), *res.notes, *skipped],
        outputs={"project": str(out), **record, **written},
        detail=_json_search(res),
    )


def cmd_scan(args: argparse.Namespace) -> int:
    return _run_with_json(args, _scan)


def _scan(args: argparse.Namespace) -> tuple[int, dict[str, Any] | None]:
    from kaisetsu.io.project import load_project_with_notes
    from kaisetsu.refine.profile_scan import profile_scan
    from kaisetsu.refine.search import default_jobs

    project, load_notes = load_project_with_notes(Path(args.project))
    try:
        res = profile_scan(
            project,
            args.name,
            span=args.span,
            n_points=args.points,
            jobs=args.jobs if args.jobs > 0 else default_jobs(),
            progress=None if args.quiet else (lambda s: print(s, flush=True)),
        )
    except ValueError as exc:
        print(exc)
        return 2, None
    print(res.summary())
    if args.csv:
        res.to_csv(args.csv)
        print(tr("保存: {path}", path=args.csv))
    if not args.json:
        return 0, None
    return 0, _json_payload(
        "scan",
        rwp=res.best.rwp if res.good else None,  # 残差が最小の点。点が無ければ best は例外になる
        parameters=_json_parameters(project),
        warnings=[*load_notes, *(res.notes() if res.good else [])],
        outputs={"csv": str(Path(args.csv))} if args.csv else {},
        detail=_json_scan(res),
    )


def cmd_check(args: argparse.Namespace) -> int:
    return _run_with_json(args, _check)


def _check(args: argparse.Namespace) -> tuple[int, dict[str, Any] | None]:
    from kaisetsu.io.project import load_project_with_notes
    from kaisetsu.refine.search import default_jobs, stability_check

    project, load_notes = load_project_with_notes(Path(args.project))
    try:
        res = stability_check(
            project,
            starts=args.starts,
            scale=args.scale,
            seed=args.seed,
            models=not args.no_models,
            jobs=args.jobs if args.jobs > 0 else default_jobs(),
            progress=None if args.quiet else (lambda s: print(s, flush=True)),
        )
    except ValueError as exc:
        print(exc)
        return 2, None
    print(res.summary())
    if args.record:
        Path(args.record).write_text(res.record(), encoding="utf-8")
        print(tr("点検の記録: {path}", path=args.record))
    if not args.json:
        return 0, None
    return 0, _json_payload(
        "check",
        rwp=res.rwp,
        chi2=res.chi2,
        converged=None,  # 何回も解き直す点検なので、1 つの収束の可否は無い
        parameters=(
            {name: _json_parameter(*v) for name, v in res.base_parameters.items()}
            or _json_parameters(project)
        ),
        warnings=[*load_notes, *res.warnings()],
        outputs={"record": str(Path(args.record))} if args.record else {},
        detail=_json_check(res),
    )


def cmd_calc(args: argparse.Namespace) -> int:
    return _run_with_json(args, _calc)


def _calc(args: argparse.Namespace) -> tuple[int, dict[str, Any] | None]:
    from kaisetsu.io.project import load_project_with_notes

    project, load_notes = load_project_with_notes(Path(args.project))
    err = _check_args(project, args)
    if err:
        print(err)
        return 2, None
    project.calculate_all()
    for i in range(len(project.pdf_datasets)):
        project.calculate_pdf(i)
    _report(project, args.quiet)
    written, skipped = _save_outputs(project, args)
    if not args.json:
        return 0, None
    total = project.rfactors().get("total")
    return 0, _json_payload(
        "calc",
        rwp=total.rwp if total is not None else None,
        chi2=total.chi2 if total is not None else None,
        parameters=_json_parameters(project),
        warnings=[*load_notes, *project.diagnostics(), *skipped],
        outputs=written,
    )


def _data_bank(args: argparse.Namespace) -> int | None:
    """最初の測定データのバンクの番号(BANK の無い形式なら None)。複数バンクの装置ファイルから、
    同じ番号のバンクを選ぶのに使う。"""
    from kaisetsu.io.readers.gsas import gsas_bank_numbers

    files = getattr(args, "data", None) or []
    numbers = gsas_bank_numbers(files[0]) if files else []
    return numbers[0] if numbers else None


def _instrument_from_args(args: argparse.Namespace) -> tuple[object, object]:
    from kaisetsu.io.project import load_instrument_template
    from kaisetsu.pattern.instrument import CWInstrument, GeometryKind, SampleGeometry
    from kaisetsu.pattern.presets import instrument_from_preset

    if args.inst:
        p = Path(args.inst)
        if p.suffix.lower() == ".json":
            return load_instrument_template(p)
        if p.suffix.lower() == ".instprm":
            from kaisetsu.pattern.instrument import read_instprm_lines

            if "T" in read_instprm_lines(p).get("Type", ""):
                # TOF の .instprm(以前は「CW ではない」で断っていた。レビュー 2026-12-12 RA-10)
                from kaisetsu.pattern.tof import TOFInstrument

                inst_tof = TOFInstrument.from_instrument_file(p, _data_bank(args))
                return inst_tof, SampleGeometry()
        inst = CWInstrument.from_instrument_file(p, _data_bank(args))
        # .instprm / .prm には試料の形が無い。放射光(λ < 1.2 Å)と中性子はキャピラリ(円筒)、
        # 実験室 X 線は平板とみなす(以前は常にキャピラリ。レビュー 2026-12-12 RA-10。中性子を
        # 平板にすると、位置の補正が試料の前後のずれではなく高さずれの形で合わせられる)
        synchrotron = inst.radiation.is_xray and inst.radiation.wavelength < 1.2
        capillary = synchrotron or inst.radiation.is_neutron
        kind = GeometryKind.DEBYE_SCHERRER if capillary else GeometryKind.BRAGG_BRENTANO
        return inst, SampleGeometry(kind=kind)
    if args.preset:
        return instrument_from_preset(args.preset)
    raise SystemExit(
        tr("装置を --inst(テンプレート json / .instprm / .prm)か --preset で指定してください")
    )


def cmd_lattice(args: argparse.Namespace) -> int:
    return _run_with_json(args, _lattice)


def _lattice(args: argparse.Namespace) -> tuple[int, dict[str, Any] | None]:
    from kaisetsu.refine.lattice import refine_lattice_batch

    inst, sample = _instrument_from_args(args)
    batch = refine_lattice_batch(
        args.data,
        list(args.cif),
        inst,  # type: ignore[arg-type]
        sample,  # type: ignore[arg-type]
        progress=None if args.quiet else print,
        position=args.position,
        widths=args.widths,
        n_background=args.background,
        x_min=args.x_min,
        x_max=args.x_max,
        wavelength=args.wavelength,
    )
    print(batch.summary())
    outputs: dict[str, str] = {}
    if args.csv:
        outputs["csv"] = str(batch.to_csv(args.csv))
        print(f"CSV: {outputs['csv']}")
    code = 0 if all(r.ok for r in batch.results) else 1
    if not args.json:
        return code, None
    # 失敗したデータがあって終了コードが 1 でも、表と CSV と同じく JSON も出す
    return code, _json_payload("lattice", warnings=[], outputs=outputs, detail=_json_lattice(batch))


def cmd_sequence(args: argparse.Namespace) -> int:
    return _run_with_json(args, _sequence)


def _sequence(args: argparse.Namespace) -> tuple[int, dict[str, Any] | None]:
    from kaisetsu.io.project import load_project_with_notes
    from kaisetsu.refine.recipe import standard_recipe
    from kaisetsu.refine.sequential import refine_sequence

    project, load_notes = load_project_with_notes(Path(args.project))
    n_hist = len(project.histograms)
    if n_hist and not 0 <= args.hist < n_hist:
        # 範囲外の --hist はトレースバックになり、負の番号は末尾のヒストグラムを黙って選んでいた
        # (レビュー 2026-12-16 MI-7。ヒストグラムの無いプロジェクトは refine_sequence が断る)
        print(
            tr(
                "--hist {hist} はありません(ヒストグラムは 0〜{last} の {n} 個)",
                hist=args.hist,
                last=n_hist - 1,
                n=n_hist,
            )
        )
        return 2, None
    recipe = None
    if args.recipe == "standard":
        recipe = standard_recipe(
            "*",
            "h*",
            coordinates=not args.no_coordinates,
            adp=not args.no_adp,
            try_no_kalpha2=False,
            humps=False,
            cell_scan=not args.no_cell_scan,
        )
        for s in recipe.steps:
            s.max_cycles = args.cycles
    elif not project.params.free():
        print(
            tr("精密化にチェックの入ったパラメータがありません(--recipe standard を使ってください)")
        )
        return 1, None
    res = refine_sequence(
        project,
        args.data,
        hist=args.hist,
        recipe=recipe,
        params=args.params,
        max_cycles=args.cycles,
        reset_background=not args.keep_background,
        cell_scan=not args.no_cell_scan,
        progress=None if args.quiet else print,
    )
    print(res.summary())
    outputs: dict[str, str] = {}
    if args.csv:
        outputs["csv"] = str(res.to_csv(args.csv))
        print(f"CSV: {outputs['csv']}")
    code = 0 if all(r.ok for r in res.rows) else 1
    if not args.json:
        return code, None
    # lattice と同じく、失敗したデータがあっても JSON を出す
    return code, _json_payload(
        "sequence", warnings=[*load_notes], outputs=outputs, detail=_json_sequence(res)
    )


def cmd_presets(_args: argparse.Namespace) -> int:
    from kaisetsu.pattern.presets import PRESET_ALIASES, PRESETS

    for i, name in enumerate(PRESETS, 1):
        short = [k for k, v in PRESET_ALIASES.items() if v == name]
        # 名前は表示の言語で出す(--preset には訳した名前も番号も短い名前も使える)
        print(f"{i}. {tr(name)}" + (f"  ({', '.join(short)})" if short else ""))
    return 0


def cmd_selftest(_args: argparse.Namespace) -> int:
    from kaisetsu.selftest import quick_check

    print(quick_check(children=True))
    return 0


# ---------------------------------------------------------------- 引数
def _add_output_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--csv", help=tr("計算パターン(観測・計算・背景・差・相ごと)を CSV に書く"))
    p.add_argument("--reflections", help=tr("反射リストを CSV に書く"))
    p.add_argument(
        "--unexplained",
        help=tr(
            "相の反射で説明できないピークの一覧(位置、d 値、高さ、相対強度)を CSV に書く"
            "(他のソフトで第二相を探す用)"
        ),
    )
    p.add_argument("--cif", help=tr("精密化した構造を CIF に書く(--phase で相を選ぶ)"))
    p.add_argument(
        "--pdcif",
        help=tr(
            "結果を pdCIF に書く(構造と標準不確かさ、観測・計算のパターン、重み、精密化の条件。"
            "投稿や図の再現用)"
        ),
    )
    p.add_argument("--hist", type=int, default=0, help=tr("CSV に書くヒストグラム番号(既定 0)"))
    p.add_argument("--phase", help=tr("対象の相の名前(既定: 全部 / CIF は最初の相)"))
    p.add_argument("-q", "--quiet", action="store_true", help=tr("経過を出さない"))


def _add_jobs_option(p: argparse.ArgumentParser, text: str) -> None:
    """--jobs を足す。--json もあるコマンドでは --j と略せなくなるので、--j も同じ意味で受ける。"""
    p.add_argument("--jobs", type=int, default=0, help=text)
    p.add_argument("--j", dest="jobs", type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)


def _add_json_option(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--json",
        action="store_true",
        help=tr("結果を JSON で標準出力に出す(経過とメッセージは標準エラーに出す)"),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kaisetsu",
        description=tr(
            "kaisetsu のコマンドライン。GUI で保存したプロジェクト(*.kaisetsu.json)を端末から扱う。"
        ),
    )
    parser.add_argument("--version", action="version", version=f"kaisetsu {__version__}")
    parser.add_argument(
        "--lang",
        choices=["ja", "en", "zh"],
        help=tr(
            "表示の言語(日本語 ja / English en / 中文 zh。既定は環境変数 KAISETSU_LANG、"
            "無ければ ja)。ログ・診断・要約もこの言語になる(CSV の列名は言語によらず同じ)"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "refine", help=tr("プロジェクトを標準手順(または現在のチェック)で精密化して保存する")
    )
    p.add_argument("project", help=tr("プロジェクトファイル(*.kaisetsu.json)"))
    p.add_argument(
        "--out", help=tr("保存先(既定: <名前>_refined.kaisetsu.json。入力は上書きしない)")
    )
    p.add_argument(
        "--recipe",
        choices=["standard", "current"],
        default="standard",
        help=tr("standard: 標準手順(既定)、current: いまチェックの入っているパラメータだけ"),
    )
    p.add_argument("--cycles", type=int, default=None, help=tr("各段階の最大反復回数(既定 15)"))
    p.add_argument("--no-coordinates", action="store_true", help=tr("原子座標を動かさない"))
    p.add_argument("--no-adp", action="store_true", help=tr("変位パラメータ U を動かさない"))
    p.add_argument(
        "--occupancy", action="store_true", help=tr("占有率も動かす(混合・部分占有サイト)")
    )
    p.add_argument(
        "--position",
        choices=["auto", "zero", "displacement", "both"],
        default="auto",
        help=tr(
            "ピーク位置の補正: auto(既定。ゼロ点のみ / 試料変位のみ / 両方を試して χ² で選ぶ)、"
            "zero(ゼロ点だけ)、displacement(試料変位だけ。平板: 高さずれ、キャピラリ: x, y ずれ)、"
            "both(両方)"
        ),
    )
    p.add_argument(
        "--displacement",
        action="store_true",
        help=tr("--position displacement と同じ(旧オプション)"),
    )
    p.add_argument(
        "--preferred-orientation", action="store_true", help=tr("選択配向(March-Dollase)も動かす")
    )
    p.add_argument("--roughness", action="store_true", help=tr("表面粗さも動かす(Bragg-Brentano)"))
    p.add_argument("--no-cell-scan", action="store_true", help=tr("格子定数の初期値を振らない"))
    p.add_argument("--no-kalpha2-trial", action="store_true", help=tr("Kα2 なしを試さない"))
    p.add_argument(
        "--kalpha2",
        choices=("auto", "yes", "no"),
        default=None,
        help=tr(
            "実験室 X 線に Kα2 があるか(auto: Kα2 なしも試して良い方を採る、yes: ある、"
            "no: ない。yes / no ではそのとおりのモデルにして試さない)"
        ),
    )
    p.add_argument(
        "--no-humps", action="store_true", help=tr("残差のこぶを背景のハンプにして試さない")
    )
    p.add_argument("-v", "--verbose", action="store_true", help=tr("精密化のログを全部出す"))
    _add_output_options(p)
    _add_json_option(p)
    p.set_defaults(func=cmd_refine)

    p = sub.add_parser(
        "search",
        help=tr(
            "じっくり自動探索: 状態を評価して手(選択配向・非対称など)を試し、"
            "有意に良くなった手だけを採る"
        ),
    )
    p.add_argument("project", help=tr("プロジェクトファイル(*.kaisetsu.json)"))
    p.add_argument(
        "--out", help=tr("保存先(既定: <名前>_refined.kaisetsu.json。入力は上書きしない)")
    )
    p.add_argument(
        "--initial",
        choices=["standard", "current"],
        default="standard",
        help=tr(
            "初期精密化: standard(標準手順、既定)、current(今のチェックのまま。精密化済みの"
            "プロジェクトから探索を続けるとき)"
        ),
    )
    p.add_argument("--budget", type=float, default=600.0, help=tr("時間の上限 [秒](既定 600)"))
    p.add_argument("--rounds", type=int, default=20, help=tr("手を採る回数の上限(既定 20)"))
    p.add_argument(
        "--record",
        help=tr("探索の記録(条件、試した手の全部と採否の理由)を書き出すテキストファイル"),
    )
    _add_jobs_option(
        p,
        tr(
            "候補を同時に試すプロセスの数(既定は計算機に合わせて決める。1 なら順に試す。結果は同じ)"
        ),
    )
    p.add_argument(
        "--no-coordinates", action="store_true", help=tr("(standard)原子座標を動かさない")
    )
    p.add_argument("--no-adp", action="store_true", help=tr("(standard)変位パラメータを動かさない"))
    _add_output_options(p)
    _add_json_option(p)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser(
        "scan",
        help=tr(
            "パラメータ 1 つをいくつかの値に固定して残りを精密化し直し、残差がほとんど変わらない"
            "範囲を出す"
        ),
    )
    p.add_argument("project", help=tr("プロジェクトファイル(*.kaisetsu.json)"))
    p.add_argument("name", help=tr("パラメータの名前(例: Si:Si:uiso、h0:Si:scale)"))
    p.add_argument(
        "--span", type=float, help=tr("振る幅(今の値 ± 幅)。省略すると esd の 8 倍から自動で決める")
    )
    p.add_argument("--points", type=int, default=11, help=tr("点の数(既定 11)"))
    _add_jobs_option(
        p, tr("同時に精密化するプロセスの数(既定は計算機に合わせて決める。1 なら順に)")
    )
    p.add_argument("--csv", help=tr("値ごとの残差の表を書き出す CSV"))
    p.add_argument("-q", "--quiet", action="store_true", help=tr("経過を出さない"))
    _add_json_option(p)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser(
        "check",
        help=tr(
            "結果の確かさを調べる: 初期値を変えた解き直しと、補正モデルを変えた解き直しで、"
            "値がどれだけ動くかを出す"
        ),
    )
    p.add_argument("project", help=tr("プロジェクトファイル(*.kaisetsu.json)"))
    p.add_argument(
        "--starts", type=int, default=8, help=tr("初期値を変えて解き直す回数(既定 8、0 ならしない)")
    )
    p.add_argument(
        "--scale", type=float, default=3.0, help=tr("初期値をずらす幅(esd の何倍か。既定 3)")
    )
    p.add_argument("--seed", type=int, default=0, help=tr("乱数の種(同じ種なら同じ結果。既定 0)"))
    p.add_argument(
        "--no-models", action="store_true", help=tr("補正モデルを変えた解き直しをしない")
    )
    _add_jobs_option(
        p, tr("同時に精密化するプロセスの数(既定は計算機に合わせて決める。1 なら順に)")
    )
    p.add_argument(
        "--record", help=tr("点検の記録(解き直しの全部と値の動き)を書き出すテキストファイル")
    )
    p.add_argument("-q", "--quiet", action="store_true", help=tr("経過を出さない"))
    _add_json_option(p)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("calc", help=tr("精密化せずにパターンを計算して R 因子と診断を出す"))
    p.add_argument("project", help=tr("プロジェクトファイル(*.kaisetsu.json)"))
    _add_output_options(p)
    _add_json_option(p)
    p.set_defaults(func=cmd_calc)

    p = sub.add_parser(
        "lattice", help=tr("Le Bail で自動解析(格子定数とプロファイルだけ。複数データ可)")
    )
    p.add_argument("data", nargs="+", help=tr("回折データ(複数可)"))
    p.add_argument("--cif", action="append", required=True, help=tr("相の CIF(複数回指定可)"))
    p.add_argument(
        "--inst", help=tr("装置テンプレート(.json)か GSAS-II の .instprm / GSAS の .prm")
    )
    p.add_argument("--preset", help=tr("装置プリセット(番号か短い名前。`kaisetsu presets` で一覧)"))
    p.add_argument(
        "--wavelength",
        type=float,
        metavar="Å",
        help=tr(
            "装置の波長をこの値 [Å] に置き換える(放射光で --preset synchrotron の 0.5 Å や"
            "テンプレートと波長が違うとき。単一波長になり Kα2 は外れる)"
        ),
    )
    p.add_argument(
        "--position",
        choices=["none", "zero", "distance", "both", "auto"],
        default="zero",
        help=tr(
            "位置の補正: zero(ゼロ点、既定)、distance(試料位置)、both(両方)、"
            "auto(zero / distance / both を試して χ² で選ぶ)、none"
        ),
    )
    p.add_argument(
        "--widths",
        choices=["none", "sample", "instrument"],
        default="sample",
        help=tr("ピーク幅: sample(試料の広がりだけ、既定)、instrument(装置の幅も)、none"),
    )
    p.add_argument("--x-min", type=float, help=tr("フィット範囲の下限"))
    p.add_argument("--x-max", type=float, help=tr("フィット範囲の上限"))
    p.add_argument("--background", type=int, default=6, help=tr("背景(Chebyshev)の項数(既定 6)"))
    p.add_argument("--csv", help=tr("結果の表を CSV に書く"))
    p.add_argument("-q", "--quiet", action="store_true", help=tr("経過を出さない"))
    _add_json_option(p)
    p.set_defaults(func=cmd_lattice)

    p = sub.add_parser("sequence", help=tr("連続データ(温度・時間系列)を順に精密化して表にする"))
    p.add_argument("project", help=tr("1 つ目のデータで精密化済みのプロジェクト(*.kaisetsu.json)"))
    p.add_argument("data", nargs="+", help=tr("順に差し替える回折データ"))
    p.add_argument("--hist", type=int, default=0, help=tr("差し替えるヒストグラム番号(既定 0)"))
    p.add_argument(
        "--recipe",
        choices=["current", "standard"],
        default="current",
        help=tr("current: いまチェックの入っているパラメータだけ(既定)、standard: 標準手順"),
    )
    p.add_argument("--cycles", type=int, default=20, help=tr("最大反復回数(既定 20)"))
    p.add_argument("--params", nargs="+", help=tr("表に出すパラメータ名(既定: 精密化したもの全部)"))
    p.add_argument(
        "--keep-background", action="store_true", help=tr("データごとに背景を推定し直さない")
    )
    p.add_argument("--no-cell-scan", action="store_true", help=tr("失敗時に格子定数を振り直さない"))
    p.add_argument(
        "--no-coordinates", action="store_true", help=tr("(standard)原子座標を動かさない")
    )
    p.add_argument("--no-adp", action="store_true", help=tr("(standard)変位パラメータを動かさない"))
    p.add_argument("--csv", help=tr("結果の表を CSV に書く"))
    p.add_argument("-q", "--quiet", action="store_true", help=tr("経過を出さない"))
    _add_json_option(p)
    p.set_defaults(func=cmd_sequence)

    p = sub.add_parser("presets", help=tr("装置プリセットの一覧"))
    p.set_defaults(func=cmd_presets)

    p = sub.add_parser("selftest", help=tr("動作確認(サンプルデータで 1 回計算する)"))
    p.set_defaults(func=cmd_selftest)
    return parser


def _pop_language(argv: list[str]) -> str | None:
    """--lang ja|en|zh(または --lang=en)を引数から抜き出す。

    説明文を作る前に言語を決めるため先に読む。サブコマンドの前でも後ろでも書けるよう、
    argparse に渡す前に取り除く(トップの --lang は --help に出すためだけのもの)。

    値の無い --lang(後ろに何も無いか、- で始まるオプションが続く)と、-- より後ろは、そのまま残す。
    前者は argparse が引数の誤りとして断る(--lang --json で --json を値として飲み込まないように)。
    値は en_US や 中文 のような書き方もそのまま返す(`normalize_language` がそろえる)。
    """
    lang: str | None = None
    out: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            out.extend(argv[i:])
            break
        if a == "--lang" and i + 1 < len(argv) and not argv[i + 1].startswith("-"):
            lang = argv[i + 1]
            i += 2
            continue
        if a.startswith("--lang="):
            lang = a.split("=", 1)[1]
            i += 1
            continue
        out.append(a)
        i += 1
    argv[:] = out
    return lang


def main(argv: Sequence[str] | None = None) -> int:
    from kaisetsu.i18n import current_language, language_from_env, set_language

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    args_list = list(argv) if argv is not None else sys.argv[1:]
    before = current_language()
    # 表示の言語: --lang → 環境変数 KAISETSU_LANG → 日本語(ログ・診断・書き出しの文もこの言語)。
    # 終わったら戻す(テストやスクリプトから main を呼んだときに言語が残らないように)
    set_language(_pop_language(args_list) or language_from_env() or "ja")
    try:
        return _run(args_list)
    finally:
        set_language(before)


def _expand_wildcards(names: Sequence[str]) -> list[str]:
    """データの引数の「map_*.xy」を、当てはまるファイルの並びにする。

    PowerShell とコマンドプロンプトは、* を展開しないでプログラムに渡す。並びは名前の順で、名前の
    中の数は数として比べる(T50.xy、T100.xy の順。逐次精密化は、この順に前の結果から始める)。
    当てはまるファイルが無ければそのまま残す(読み込みの側が「見つかりません」と知らせる)。
    """

    def order(path: str) -> list[tuple[bool, int, str]]:
        parts = re.split(r"(\d+)", path.lower())
        return [(t.isdigit(), int(t) if t.isdigit() else 0, t) for t in parts]

    out: list[str] = []
    for name in names:
        wild = any(c in name for c in "*?[") and not os.path.exists(name)
        out.extend((sorted(glob.glob(name), key=order) if wild else []) or [name])
    return out


def _run(args_list: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(args_list)
    if getattr(args, "data", None):
        args.data = _expand_wildcards(args.data)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print(tr("中断しました"), file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(tr("エラー: {error}", error=exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
