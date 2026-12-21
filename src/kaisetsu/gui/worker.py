"""精密化をバックグラウンドスレッドで実行するワーカー。"""

from __future__ import annotations

import traceback
from collections.abc import Callable
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal

from kaisetsu.gui.i18n import tr
from kaisetsu.refine.lsq import convergence_note
from kaisetsu.refine.project import Project
from kaisetsu.refine.recipe import Recipe


class RefinementCancelled(Exception):
    pass


class RefineWorker(QObject):
    """Project.refine / Recipe.run を別スレッドで走らせる。

    Signals:
        progress(str): ログに出す 1 行
        iteration(int, float, object): 反復番号、χ²、曲線
            {"hist": [(x, y_calc, y_bkg), ...], "pdf": [(r, g_calc), ...]}
        step_started(str): レシピの段階が始まった(χ² 推移の区切り用)
        finished(bool, str): 成否とメッセージ
    """

    progress = Signal(str)
    iteration = Signal(int, float, object)
    step_started = Signal(str)
    finished = Signal(bool, str)

    def __init__(
        self,
        project: Project,
        recipe: Recipe | None = None,
        max_cycles: int = 20,
        *,
        companion: Callable[[Callable[[str], None]], str] | None = None,
    ) -> None:
        super().__init__()
        self.project = project
        self.recipe = recipe
        self.max_cycles = max_cycles
        #: レシピの後に走らせる付随処理(ウィザードの Le Bail 並走)。ログに出す文を返す
        self.companion = companion
        self._cancel = False
        self._step_name = ""
        #: レシピの説明の行(`Recipe.messages`)のうち、もう画面に流した数
        self._shown = 0

    def cancel(self) -> None:
        self._cancel = True

    def _curves(self) -> dict[str, list[tuple[np.ndarray, ...]]]:
        hist: list[tuple[np.ndarray, ...]] = []
        for h in self.project.histograms:
            r = h.result
            if r is None:
                continue
            hist.append((r.x, r.y_calc.copy(), r.y_background.copy()))
        pdf: list[tuple[np.ndarray, ...]] = []
        for g in self.project.pdf_datasets:
            pr = g.result
            if pr is None:
                continue
            pdf.append((pr.r, pr.g_calc.copy()))
        return {"hist": hist, "pdf": pdf}

    def _on_iteration(self, iteration: int, chi2: float) -> None:
        # 段階名は手順の識別子なので、表示するところで訳す(step_started にはそのまま送る)
        prefix = f"[{tr(self._step_name)}] " if self._step_name else ""
        self.progress.emit(
            "  " + prefix + tr("反復 {iteration}: χ² = {chi2:.4f}", iteration=iteration, chi2=chi2)
        )
        self.iteration.emit(iteration, chi2, self._curves())
        if self._cancel:
            raise RefinementCancelled()

    def _flush_messages(self) -> None:
        """レシピが出した説明の行(試行の採否と理由、点検が戻したもの、最後の報告)をログ欄に流す。

        以前は「開始」と「完了: Rwp …」しか流さず、Kα2 を外した・こぶを採らなかった・構造の
        パラメータを戻した、といった判断の理由が画面のログ欄に出なかった(プロジェクトのログには
        入っていて、結果の要約と保存したファイルでしか読めなかった)。段階の R 因子の行は
        「完了」の行に同じ値が出るので流さない。
        """
        if self.recipe is None:
            return
        new = self.recipe.messages[self._shown :]
        self._shown += len(new)
        for line in new:
            if "Rwp = " in line or "Rw = " in line:
                continue
            self.progress.emit("  " + line)

    def _on_step_started(self, step: Any) -> None:
        self._flush_messages()
        self._step_name = step.name
        self.progress.emit(tr("[{step}] 開始", step=tr(step.name)))
        self.step_started.emit(step.name)
        if self._cancel:
            raise RefinementCancelled()

    def _on_step_done(self, step: Any, fit: Any) -> None:
        self._flush_messages()
        rf = self.project.rfactors()["total"]
        label = "Rw" if self.project.pdf_datasets and not self.project.histograms else "Rwp"
        self.progress.emit(
            tr(
                "[{step}] 完了: 変数 {n}  {label} = {rwp:.3f}%  χ² = {chi2:.3f}",
                step=tr(step.name),
                n=fit.n_params,
                label=label,
                rwp=100 * rf.rwp,
                chi2=rf.chi2,
            )
        )
        if self._cancel:
            raise RefinementCancelled()

    def run(self) -> None:
        try:
            if self.recipe is not None:
                # レシピ全体を 1 回で走らせる。段階ごとに別の Recipe を作って走らせると、位置補正の
                # 試行が戻す「開始時の値」と Le Bail の初期化が段階ごとになり、同じ標準手順でも
                # CLI と結果が変わっていた(レビュー 2026-10-18 M3)。段階名は step_started で出す
                self.recipe.run(
                    self.project,
                    reset=True,
                    progress=self._on_step_done,
                    iteration_progress=self._on_iteration,
                    step_started=self._on_step_started,
                )
                self._flush_messages()
                self._step_name = ""
            else:
                self.project.refine(max_cycles=self.max_cycles, progress=self._on_iteration)
            rf = self.project.rfactors()["total"]
            label = "Rw" if self.project.pdf_datasets and not self.project.histograms else "Rwp"
            message = tr(
                "完了: {label} = {rwp:.3f}%  χ² = {chi2:.3f}",
                label=label,
                rwp=100 * rf.rwp,
                chi2=rf.chi2,
            )
            note = convergence_note(self.project.last_fit)
            if note:
                # 最後の段階が評価回数の上限で止まったときは「完了」に添えて知らせる
                message += "\n" + note
            if self.companion is not None:
                message += "\n" + self._run_companion()
            self.finished.emit(True, message)
        except RefinementCancelled:
            self.finished.emit(False, tr("中止しました(途中までの値が入っています)"))
        except Exception as exc:
            self.finished.emit(
                False, tr("エラー: {error}", error=exc) + "\n" + traceback.format_exc(limit=3)
            )

    def _run_companion(self) -> str:
        """付随処理(Le Bail 並走など)。参考情報なので失敗しても本体の結果は残す。"""
        assert self.companion is not None
        # 段階名(識別子)は日本語のまま送り、表示するところで訳す
        self._step_name = "Le Bail 並走"
        self.progress.emit(
            tr(
                "[Le Bail 並走] 開始(構造を使わずプロファイルと背景だけで合わせ、Rwp の下限を出します)"
            )
        )
        self.step_started.emit(self._step_name)

        def _prog(msg: str) -> None:
            if self._cancel:
                raise RefinementCancelled()
            self.progress.emit(f"  [{tr('Le Bail 並走')}] {msg}")

        try:
            text = self.companion(_prog)
        except RefinementCancelled:
            raise
        except Exception as exc:
            text = tr("Le Bail 並走でエラー: {error}", error=exc)
        self._step_name = ""
        self.progress.emit(text)
        return text


class RefineThread(QThread):
    """ワーカーを載せるスレッド。"""

    def __init__(self, worker: RefineWorker, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.worker = worker
        worker.moveToThread(self)
        self.started.connect(worker.run)
        worker.finished.connect(self.quit)
