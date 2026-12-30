"""逐次精密化: 同じモデルで多数のデータ(温度・時間系列)を順に精密化し、結果を表にする。

前のデータの精密化結果を次の初期値にする(温度変化で格子定数が連続的に動く場合に収束が速い)。
失敗したデータは記録して次に進む。

精密化が失敗したか Rwp が前のデータより大きく悪化したときは、格子定数の初期値を ±1% 振って
谷を見つけ直してからもう一度精密化する(`kaisetsu.refine.cell_scan`)。相転移や大きな熱膨張で
前の値から外れたときに、以後のデータが全部失敗するのを防ぐ(相見, 電気化学 94, 264 (2026) の
CaMnTi2O6 の例: 300 K の格子定数を全温度に使うと 800 K 以上で解析不能)。
振り直しで例外が出ても 1 回目の結果が残っていればそれを採り(備考に記録)、2 回とも失敗したか
Rwp が悪いままなら、発散した値ではなく前のデータの値を次の初期値にする。

使い方:
    proj = ...(1 つ目のデータで精密化済みのプロジェクト)
    table = refine_sequence(proj, ["T100.xy", "T200.xy", ...], recipe=None,
                            params=["Si:cell:a", "h0:inst:zero"])
    table.to_csv("sequence.csv")
"""

from __future__ import annotations

import csv
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kaisetsu.i18n import tr
from kaisetsu.io.readers import read_powder_data, too_few_points_message
from kaisetsu.io.readers.bruker import is_bruker_raw
from kaisetsu.io.readers.gsas import gsas_bank_numbers, gsas_bank_of, is_gsas_file
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.refine.cell_scan import CellScanResult, scan_all_cells
from kaisetsu.refine.lsq import FitResult, convergence_note
from kaisetsu.refine.project import LOW_COUNT_SHARE, Project, check_data_matches_instrument
from kaisetsu.refine.recipe import Recipe
from kaisetsu.refine.undo import UndoState


@dataclass
class SequenceRow:
    name: str
    path: str
    ok: bool
    rwp: float
    chi2: float
    values: dict[str, float]
    esds: dict[str, float | None]
    elapsed: float
    message: str = ""
    #: データに感度が無くて esd が求まらなかった量(`esds` には 0 で入る)
    insensitive: tuple[str, ...] = ()


@dataclass
class SequenceResult:
    rows: list[SequenceRow] = field(default_factory=list)
    param_names: list[str] = field(default_factory=list)

    def column(self, name: str) -> np.ndarray:
        return np.array([r.values.get(name, np.nan) for r in self.rows])

    def to_csv(self, path: str | Path) -> Path:
        """表を CSV に書く。最後の列 note は備考(未収束、振り直し、失敗の理由)。"""
        p = Path(path)
        # BOM 付き(Excel の日本語版で文字化けしない。レビュー 2026-12-12 RA-9)
        with p.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            header = ["name", "ok", "Rwp", "chi2"]
            for n in self.param_names:
                header += [n, f"esd({n})"]
            header.append("note")
            w.writerow(header)
            for r in self.rows:
                row: list[object] = [r.name, int(r.ok), f"{r.rwp:.5f}", f"{r.chi2:.4f}"]
                for n in self.param_names:
                    v = r.values.get(n)
                    e = r.esds.get(n)
                    row += ["" if v is None else f"{v:.8g}", "" if e is None else f"{e:.3g}"]
                row.append(r.message)
                w.writerow(row)
        return p

    def summary(self) -> str:
        lines = [
            f"{'name':24s} {'Rwp%':>7s} {'χ²':>7s}  "
            + "  ".join(f"{n:>16s}" for n in self.param_names)
            + "  "
            + tr("備考")
        ]
        for r in self.rows:
            vals = "  ".join(f"{r.values.get(n, float('nan')):16.6g}" for n in self.param_names)
            flag = "" if r.ok else "  " + tr("(失敗)")
            note = f"  {r.message}" if r.message else ""
            lines.append(f"{r.name[:24]:24s} {100 * r.rwp:7.3f} {r.chi2:7.3f}  {vals}{flag}{note}")
        return "\n".join(lines)


def _same_bank(path: Path, reference: dict[str, object], position: int) -> int:
    """最初のデータと同じバンクが、path の上から何番目か(position は最初のデータで何番目か)。

    バンクの番号で探す。並び順で選ぶと、バンク 2 と 3 だけのデータから始めて、次のファイルに
    バンク 1〜3 があるとき、別のバンクを黙って読む。番号の分からない古いプロジェクトでは並び順。
    バンクが 1 つだけのファイルを続けて読むときは、番号が違っても読む(測定の通し番号などが
    書いてあることがある)。
    """
    number = gsas_bank_of(reference)
    numbers = gsas_bank_numbers(path)
    if number is None or (position == 1 and len(numbers) == 1):
        return position
    if number not in numbers:
        raise ValueError(
            tr(
                "{name}: バンク {bank} のデータがありません(このファイルにあるのはバンク {banks})",
                name=path.name,
                bank=number,
                banks=", ".join(str(n) for n in numbers),
            )
        )
    return numbers.index(number) + 1


def read_like(path: Path, reference: dict[str, object]) -> PowderData:
    """最初のデータ(そのメタデータ reference)と同じ BANK・同じ走査を path から読む。

    複数 BANK の GSAS ファイルで BANK 2 を選んで精密化したプロジェクトの逐次精密化が、後の
    ファイルを既定の BANK 1 で読み、装置パラメータは BANK 2 のまま合わせていた(レビュー
    2026-12-12 C-03)。Bruker の複数レンジ(scan)も同じ。同じ BANK が無いファイルはエラーに
    する(黙って別の BANK を読まない)。
    """
    bank = reference.get("bank")
    if isinstance(bank, int) and not isinstance(bank, bool) and is_gsas_file(path):
        return read_powder_data(path, bank=_same_bank(path, reference, bank))
    scan = reference.get("scan")
    if isinstance(scan, int) and not isinstance(scan, bool):
        try:
            with path.open("rb") as f:
                head = f.read(64)
        except OSError:
            head = b""
        if is_bruker_raw(head):
            return read_powder_data(path, scan=scan)
    return read_powder_data(path)


def refine_sequence(
    project: Project,
    paths: Iterable[str | Path],
    *,
    hist: int = 0,
    recipe: Recipe | None = None,
    params: Sequence[str] | None = None,
    max_cycles: int = 20,
    reset_background: bool = True,
    cell_scan: bool = True,
    progress: Callable[[str], None] | None = None,
) -> SequenceResult:
    """ヒストグラム hist のデータを順に差し替えて精密化する。

    Args:
        project: モデルと装置が入ったプロジェクト。hist のデータを順に差し替える
        paths: データファイル
        recipe: 各データで走らせる手順(None なら現在 vary の立っているパラメータで refine)
        params: 表に出すパラメータ名(None なら精密化したもの全部)
        reset_background: 真ならデータごとに背景を観測から推定し直す
        cell_scan: 真なら、失敗したか Rwp が前のデータの 1.5 倍 + 2 ポイントより悪いときに
            格子定数の初期値を ±1% 振って谷を見つけ直し、もう一度精密化する
    """
    if not 0 <= hist < len(project.histograms):
        # 範囲外は IndexError(コマンドラインではトレースバック)、負の番号は末尾のヒストグラムを
        # 黙って選んでいた(レビュー 2026-12-16 RB-10)
        raise ValueError(
            tr(
                "ヒストグラム {hist} はありません(このプロジェクトのヒストグラムは {n} 個)",
                hist=hist,
                n=len(project.histograms),
            )
        )
    result = SequenceResult()
    h = project.histograms[hist]
    vary_names = project.params.free_names()
    prev_rwp: float | None = None
    reference = dict(h.data.metadata)  # 最初のデータの BANK・走査(後のファイルも同じものを読む)
    # 戻すのは値だけでなくモデルの形ごと(`UndoState`)。標準手順は Kα2 を外す・ハンプを足す・
    # 軽原子の U を拘束する・動かす量を選び直すので、値だけ戻すと、採らなかった振り直しの形が
    # 行の値と次のデータに残った(レビュー 2026-12-16 RB-1)
    #: 大きく悪化したデータの後で、次のデータを読む前に戻す状態(None なら戻さない)
    pending_restore: UndoState | None = None
    # フィット範囲は最初の設定を保ち、データが届かない分だけ狭める(前のデータで狭めた範囲を
    # 次のデータに引きずらない。GLM レビュー 2026-10-17 #7)
    x_min0, x_max0 = h.x_min, h.x_max
    # 重みを計算値から作るかどうかは、データごとに決め直す(最初のデータで標準の手順が入れた
    # ものを、カウントの十分なデータにもそのまま使うと、モデルに無いピークに引きずられやすい
    # 重みのまま解くことになる。カウントが 10 倍のデータが 1 本混ざった系列で、その 1 本の
    # Rwp が 8% → 19% になった)。最初のデータで入っていなかったときは、入れない
    model_weights0 = h.model_weights

    real_fit: FitResult | None = None  # 行に採った精密化の結果(備考の「未収束」はこれで決める)

    def _refine_once() -> float:
        nonlocal real_fit
        if recipe is not None:
            recipe.run(project)
        else:
            if vary_names:
                project.fix_all()
                project.vary(*[n for n in vary_names if n in project.params])
            project.refine(max_cycles=max_cycles)
        real_fit = project.last_fit
        return project.rfactors()[h.name].rwp

    for path in paths:
        p = Path(path)
        t0 = time.perf_counter()
        notes: list[str] = []  # 備考(失敗した行では、失敗の理由の後ろに付ける)
        try:
            if pending_restore is not None:
                pending_restore.restore(project)
                pending_restore = None
            data = read_like(p, reference)
            # 形式を読み違えた数点〜十数点の「データ」でも、変数がそれより少なければ精密化は
            # 通ってしまう。GUI の読み込みと同じ検査で、その行を失敗にする(レビュー 2026-12-16 RB-8)
            few = too_few_points_message(data, p.name)
            if few:
                raise ValueError(few)
            check_data_matches_instrument(data, h.instrument)
            h.data = data
            h.x_min = max(x_min0, float(data.x[0]))
            h.x_max = min(x_max0, float(data.x[-1]))
            h.result = None
            h.frozen_weight = None
            if model_weights0:
                share = h.low_count_share()
                h.model_weights = share is not None and share >= LOW_COUNT_SHARE
            if reset_background:
                project.reset_background(hist, None, True)
            project.build_parameters()
            start = UndoState.capture(project)  # 前のデータの結果(失敗したらここに戻す)
            try:
                rwp = _refine_once()
                failure: Exception | None = None
            except Exception as exc:
                rwp, failure = float("inf"), exc

            def is_bad(value: float, ref: float | None = prev_rwp) -> bool:
                """前のデータの Rwp(ref)より 1.5 倍 + 2 ポイント悪ければ「悪化」。"""
                return ref is not None and value > 1.5 * ref + 0.02

            bad = failure is not None or is_bad(rwp)
            if cell_scan and bad:
                # 前の値から外れた(相転移・大きな熱膨張)。谷を見つけ直してやり直す。
                # 振り直しで例外が出ても、1 回目が成功していればその結果を採る
                end = UndoState.capture(project)
                esd_first = {q.name: q.esd for q in project.params}
                fit_first = real_fit
                rwp2 = float("inf")
                retry_error: Exception | None = None
                scans: list[CellScanResult] = []
                try:
                    start.restore(project)
                    scans = list(scan_all_cells(project))
                    rwp2 = _refine_once()
                except Exception as exc:
                    retry_error = exc
                if rwp2 < rwp:
                    rwp, failure = rwp2, None
                    notes.append(
                        tr(
                            "格子定数の初期値を振り直して再精密化: {scans}",
                            scans="; ".join(f"{r.phase}: {r.message}" for r in scans if r.names),
                        )
                    )
                elif failure is None:
                    # 1 回目の終わりの状態に、値を動かさずに戻す。以前は esd を付け直すために
                    # 1 サイクルだけ精密化していたので、1 回目が評価回数の上限で止まっていると
                    # 行の値と Rwp が 1 回目のものから動き、備考(1 回目の未収束)と対応しなかった
                    # (レビュー 2026-12-16 RB-2)
                    end.restore(project)
                    for q in project.params:
                        q.esd = esd_first.get(q.name)
                    project.last_fit = real_fit = fit_first
                    if retry_error is not None:
                        notes.append(
                            tr(
                                "振り直しの精密化でエラー({error})。1 回目の結果を採用",
                                error=retry_error,
                            )
                        )
                    else:
                        notes.append(tr("振り直しても改善せず。1 回目の結果を採用"))
                elif retry_error is not None and retry_error is not failure:
                    notes.append(tr("振り直しの精密化でもエラー({error})", error=retry_error))
            if failure is not None:
                # 2 回とも失敗。発散した値を次のデータの初期値にせず、前のデータの値に戻す
                start.restore(project)
                raise failure
            unconverged = convergence_note(real_fit, short=True)
            if unconverged:
                # 評価回数の上限で止まった行は備考で分かるようにする(レビュー 2026-10-17 #5)
                notes.append(unconverged)
            rf = project.rfactors()[h.name]
            names = list(params) if params is not None else project.params.free_names()
            if not result.param_names:
                result.param_names = names
            still_bad = is_bad(rf.rwp)
            if still_bad:
                notes.append(
                    tr(
                        "Rwp が前のデータ({rwp:.2f}%)より大きく悪化。"
                        "次のデータは前のデータの値から始めます",
                        rwp=100 * (prev_rwp or 0.0),
                    )
                )
            row = SequenceRow(
                name=p.stem,
                path=str(p),
                ok=True,
                rwp=rf.rwp,
                chi2=rf.chi2,
                values={n: project.params[n].value for n in names if n in project.params},
                esds={n: project.params[n].esd for n in names if n in project.params},
                elapsed=time.perf_counter() - t0,
                message="; ".join(notes),
                insensitive=project.insensitive_names(),
            )
            if still_bad:
                # 悪い値(相転移で合わないモデルなど)を次のデータの初期値にしない。ただしここでは
                # 戻さず、次のデータを読む前に戻す。ここで戻すと、これが最後のデータだったときに
                # 表の値(精密化した値)と「結果をメインに反映」で渡すプロジェクト(戻した値)が
                # 食い違った(レビュー 2026-12-12 C-22)
                pending_restore = start
            else:
                prev_rwp = rf.rwp
        except Exception as exc:
            message = "; ".join([str(exc) or type(exc).__name__, *notes])
            row = SequenceRow(p.stem, str(p), False, float("nan"), float("nan"), {}, {},
                              time.perf_counter() - t0, message)  # fmt: skip
        result.rows.append(row)
        if progress is not None:
            progress(
                f"{row.name}: "
                + (
                    f"Rwp = {100 * row.rwp:.3f}%  χ² = {row.chi2:.3f}"
                    + (f"  ({row.message})" if row.message else "")
                    if row.ok
                    else tr("失敗: {message}", message=row.message)
                )
            )
    return result
