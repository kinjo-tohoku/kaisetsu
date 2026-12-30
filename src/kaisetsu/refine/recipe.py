"""精密化レシピ: どのパラメータをどの順番で動かすかを宣言的に書く。

初心者向けの標準手順(Young, *The Rietveld Method*, Ch. 1.6 / McCusker et al.,
J. Appl. Cryst. 32, 36-50 (1999) の推奨順序に準拠):

    0. ピーク幅の初期値の桁をデータに合わせ、格子定数の初期値を ±1% 振って、計算ピークが観測
       ピークに重なる谷から始める(`kaisetsu.refine.cell_scan`。初期値が谷の外だと最小二乗は
       格子定数を動かせない)。Kα2 の有無を指定してあれば、その前にモデルを決める
    1. スケール因子とバックグラウンド
    2. 格子定数とゼロ点(ピーク位置の補正を選んであれば、その補正)
    3. ピーク幅 W → U, V とローレンツ成分 X, Y
       (TOF では sig1 と立ち上がり α・減衰 β → sig0, sig2, X, Y)
    4. モデルを試して選ぶ: Kα2 なし → ピーク位置の補正(「ゼロ点のみ / 試料変位のみ / 両方」を
       χ² で選ぶ。平板の主な系統誤差は試料高さずれ(Δ2θ ∝ cos θ)で、ゼロ点(定数)だけでは
       格子定数がそのずれを吸う: 高さ 0.15 mm のずれで a が −210 ppm、χ² 1.27 では気付けない)
       → 残差のこぶ。カウントの少ないデータでは、こぶの前に重みを計算値から作る形に切り替える
    5. 非対称(放射光だけ)、(選べば)選択配向、(磁気構造の相だけ)磁気モーメント
    6. 原子座標、(変調構造の相だけ)位置の変調と変調ベクトル
    7. 変位パラメータ、(選べば)表面粗さ、占有率
    8. 決まらなかった構造のパラメータを戻し、残差のこぶ(4 で採らなかったとき)と、放射光以外の
       非対称を試す
    9. 最終(全パラメータ)

各段階では前の段階で動かしたパラメータも動かし続ける(累積)。

Le Bail 相があるときは、最初に強度の更新を収束まで回してから始め、各段階の精密化でも
「更新を収束まで → 最小二乗」を 3 回ずつ回す(`Project.refine(le_bail_cycles=3)`)。段階ごとに
1 回しか更新しないと、幅が合わないうちに抽出強度が崩れて Rietveld より悪い Le Bail になる
(opXRD の実験室データ 2 本で Rwp 23.6% → 11.1%、23.6% → 11.9%)。
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Literal

import gemmi
import numpy as np
import numpy.typing as npt

from kaisetsu.errors import PatternSizeError
from kaisetsu.i18n import tr
from kaisetsu.pattern.instrument import CWInstrument, GeometryKind
from kaisetsu.refine.cell_scan import scan_all_cells
from kaisetsu.refine.lsq import displacement_cell_correlations, position_correlations
from kaisetsu.refine.residual import find_residual_features

if TYPE_CHECKING:
    from kaisetsu.refine.lsq import FitResult
    from kaisetsu.refine.parameters import Parameter
    from kaisetsu.refine.project import HistogramEntry, Project
    from kaisetsu.refine.search.assess import Assessment
    from kaisetsu.scattering.radiation import Radiation

FloatArray = npt.NDArray[np.float64]

#: ピーク位置の補正の選び方: "auto"(ゼロ点のみ / 試料変位のみ / 両方を試して χ² で選ぶ)、
#: "zero"(ゼロ点だけ)、"displacement"(試料変位だけ。平板は高さずれ、キャピラリは x, y ずれ、
#: TOF はゼロ点)、"both"(ゼロ点と試料変位)
PositionChoice = Literal["auto", "zero", "displacement", "both"]
#: ピーク位置の補正のパラメータ名の末尾(ヒストグラム接頭辞に続く部分)
POSITION_TAILS = ("inst:zero", "sample:displacement", "sample:disp_x", "sample:disp_y")


@dataclass
class Step:
    """レシピの 1 段階。

    name は段階の ID(CLI やテストが日本語の名前で比べる)なので訳さずに持ち、表示するときに
    `tr(step.name)` で今の言語にする(標準手順の段階名は訳の辞書にある)。
    """

    name: str
    patterns: tuple[str, ...]
    max_cycles: int = 15
    fix: tuple[str, ...] = ()  # この段階で固定に戻すパラメータ
    description: str = ""
    # patterns に一致したパラメータをさらに絞る条件(None なら全部)
    filter: Callable[[Project, Parameter], bool] | None = None
    #: 段階の前に走らせる準備(拘束を張るなど)。ログに出す文を返す
    prepare: Callable[[Project, Step], list[str]] | None = None
    #: 段階の後に走らせる点検。(ログに出す文, もう一度精密化するか)を返す
    after: Callable[[Project, Step], tuple[list[str], bool]] | None = None
    #: "refine"(普通の段階)、"kalpha2_trial"(Kα2 なしで合うか試して良い方を採る)、
    #: "hump_trial"(残差の広いこぶを背景のハンプにして合うか試す)、
    #: "position_trial"(ピーク位置の補正をゼロ点のみ / 試料変位のみ / 両方で試して採る)、
    #: "cell_scan"(格子定数の初期値を振って谷を見つける。精密化はしない)、
    #: "hump_retry"(構造を合わせたあとの hump_trial。先の試行でハンプを採っていれば飛ばす)、
    #: "asymmetry_trial"(非対称 SH/L を動かして合うか試し、良ければ採る)、
    #: "structure_check"(決まらなかった原子座標・変位パラメータを出発の値に戻して固定する)、
    #: "width_start"(ピーク幅の初期値の桁をデータに合わせる。精密化はしない)、
    #: "count_weights"(カウントの少ないデータの重みを、計算値から作る形に切り替える)、
    #: "kalpha2_on" / "kalpha2_off"(Kα2 がある / ないという利用者の答えのとおりにモデルを決める)
    kind: str = "refine"
    #: 真なら、対象のパラメータが無いプロジェクトでは段階そのものが無いものとして扱う
    #: (磁気モーメントのように、ほとんどのプロジェクトには無い量の段階。`Recipe.steps_for`)
    optional: bool = False


@dataclass
class _PositionTrial:
    """ピーク位置の補正の候補 1 つの試行結果(`Recipe._position_trial`)。"""

    label: str
    names: list[str]
    fit: FitResult
    chi2: float
    rwp: float
    ssq: float  #: Σ w (y_o − y_c)²(自由度で割る前。候補の比較に使う)
    dof: int
    values: dict[str, float]
    tables: dict[str, dict[int, dict[tuple[int, int, int], float]]]


@dataclass
class _ModelState:
    """試行の前のモデルの状態。試行を採らなかったとき・途中で止められたときに `restore` で戻す。

    パラメータの値と抽出強度だけでなく、試行が変えるモデルの形(Kα2 の強度比、ハンプの数)と
    vary の旗も持つ。GUI の中止は反復のコールバックから例外を投げるので、試行の途中で止められると
    Kα2 を外したままの装置や、試しに足しただけのハンプがモデルに残っていた(「精密化前に戻す」
    でも戻らない。レビュー 2026-12-12 RA-4 / GM-2)。
    """

    values: dict[str, float]
    tables: dict[str, dict[int, dict[tuple[int, int, int], float]]]
    vary: dict[str, bool]
    radiations: list[Radiation | None]
    n_humps: list[int]

    @classmethod
    def capture(cls, project: Project) -> _ModelState:
        return cls(
            values=project.snapshot(),
            tables=_copy_f2_tables(project),
            vary={p.name: p.vary for p in project.params},
            radiations=[
                h.instrument.radiation if isinstance(h.instrument, CWInstrument) else None
                for h in project.histograms
            ],
            n_humps=[len(h.humps) for h in project.histograms],
        )

    def restore(self, project: Project) -> None:
        rebuild = False
        for h, rad, n in zip(project.histograms, self.radiations, self.n_humps, strict=True):
            if rad is not None and isinstance(h.instrument, CWInstrument):
                h.instrument.radiation = rad
            if len(h.humps) > n:
                del h.humps[n:]
                rebuild = True
        if rebuild:
            project.build_parameters()
        for p in project.params:
            if p.name in self.vary:
                p.vary = self.vary[p.name]
        _restore_trial_state(project, self.values, self.tables)


@dataclass
class _Undetermined:
    """構造の点検が見つけた、出発の値に戻すパラメータ。"""

    #: 名前 → 戻す値
    revert: dict[str, float] = field(default_factory=dict)
    #: 名前 → 標準不確かさ(座標は Å、変位パラメータは Å²、格子定数は長さに対する割合)
    esds: dict[str, float] = field(default_factory=dict)
    #: ログに出す文(相と種類ごと)
    lines: list[str] = field(default_factory=list)
    #: 名前 → 出発の値(固定はせず、そこから動かし直すパラメータ)。ある相の格子定数が流れた
    #: ときの、ほかの相の格子定数とピーク位置の補正
    restart: dict[str, float] = field(default_factory=dict)
    #: 名前 → 出発の値。戻すパラメータに合わせて共通にしてある変位パラメータ。あとから足した
    #: 共通化を解いてから、それぞれの出発の値に戻して固定する
    untie: dict[str, float] = field(default_factory=dict)


@dataclass
class Recipe:
    name: str
    steps: list[Step] = field(default_factory=list)
    #: 真なら、段階の後でガウス幅 Γ_G²(TOF では σ²)が負(境界)になっていたら
    #: U → V → W の順(TOF では sig0, sig2 → sig1)に固定してやり直す(途中の段階は 3 回、最後の
    #: 精密化の段階はローレンツ幅も見て 6 回まで)
    guard_widths: bool = True
    #: 真なら、最後に「このデータでどこまで決まったか」(`Project.reach_report`)をログに出す
    report_reach: bool = False
    #: 真なら、変位パラメータが 0 のサイトに既定の値を入れてから始める(`_fill_missing_adp`)
    fill_missing_adp: bool = False
    #: `fill_missing_adp` の対象の相(パラメータ名と同じ書き方のパターン。手順の対象の相)
    fill_missing_adp_phase: str = "*"
    #: この `run` でログ(`Project.log`)に足した行(試行の採否、点検が戻したもの、段階の R 因子、
    #: 最後の報告)。画面はここから説明の行を拾ってログ欄に流す
    messages: list[str] = field(default_factory=list, init=False, repr=False)
    #: `run` の開始時のピーク位置の補正(ゼロ点・試料変位)の値。位置の試行で動かさない候補は
    #: この値(校正済みのゼロ点など)に戻す
    _position_start: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    #: この `run` の中で幅の番人(`_guard_widths`)が固定したパラメータ。Kα2 なしを採用したら解いて
    #: やり直す(Kα2 ありの誤ったモデルで「負になった」と判断して固定したものかもしれない)
    _guard_fixed: list[str] = field(default_factory=list, init=False, repr=False)
    #: 幅の番人が、固定すると合い方が悪くなるので固定をやめた(`WIDTH_GUARD_MAX_WORSENING`)。
    #: 途中の段階ではもう試さず、最後の精密化の段階でもう一度だけ試す
    _guard_declined: bool = field(default=False, init=False, repr=False)
    #: 最後の精密化の段階でも固定をやめた(終わりの保険で同じことを繰り返さない)
    _guard_declined_final: bool = field(default=False, init=False, repr=False)
    #: 幅の番人が直近に固定をやめたときの、固定した解(幅の式が負にならない解)の Rwp。固定しても
    #: 負の範囲が消えなかったときは None。Kα2 なしの試行が、幅の扱いをそろえて比べるのに使う
    _guard_fixed_rwp: float | None = field(default=None, init=False, repr=False)
    #: `run` の開始時の全パラメータの値(Kα2 なしの試行が幅を合わせ直す出発点)
    _run_start: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    #: 格子定数の走査(`_cell_scan`)が終わった時点の格子定数。ある相の格子定数が流れたとき、
    #: ほかの相はここから動かし直す(走査が無ければ空で、`_run_start` を使う)
    _scan_start: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    #: この `run` の中で、こぶの試行がハンプを採ったか(採っていれば構造のあとの再試行は飛ばす)
    _hump_adopted: bool = field(default=False, init=False, repr=False)

    def add(self, name: str, patterns: Iterable[str], max_cycles: int = 15, **kw: object) -> Recipe:
        self.steps.append(Step(name, tuple(patterns), max_cycles, **kw))  # type: ignore[arg-type]
        return self

    def _log(self, project: Project, step: Step, text: str) -> None:
        """段階の 1 行をログに足す(「レシピ '…' 段階 '…': 本文」)。

        レシピ名と段階名は ID なので、ここで表示の言語にする(辞書に無い利用者定義の名前はそのまま)。
        """
        line = tr(
            "レシピ '{recipe}' 段階 '{step}': {text}",
            recipe=tr(self.name),
            step=tr(step.name),
            text=text,
        )
        project.log.append(line)
        self.messages.append(line)

    def steps_for(self, project: Project) -> list[Step]:
        """このプロジェクトで通る段階(対象のパラメータが無い optional な段階を除いたもの)。"""

        def has_target(step: Step) -> bool:
            # 磁気モーメントの段階は、0 の成分しか無くても通す(動かさない理由をログに出すため)
            check = (
                _is_moment_candidate if step.filter is _is_moment_seen_by_neutrons else step.filter
            )
            return any(
                check is None or check(project, p)
                for pat in step.patterns
                for p in project.params.select(pat)
            )

        return [s for s in self.steps if not s.optional or has_target(s)]

    def run(
        self,
        project: Project,
        *,
        reset: bool = True,
        progress: Callable[[Step, FitResult], None] | None = None,
        iteration_progress: Callable[[int, float], None] | None = None,
        step_started: Callable[[Step], None] | None = None,
    ) -> list[FitResult]:
        """レシピを順に実行する。reset=True なら最初に全パラメータを固定に戻す。

        step_started は各段階の最初に呼ぶ(GUI が段階名を途中経過に出すため)。GUI も含めて
        レシピは必ずこの 1 回の呼び出しで最後まで走らせる。段階ごとに別の Recipe を作ると、
        位置補正の試行が戻す「開始時の値」(`_position_start`)と Le Bail の初期化が段階ごとに
        なって、同じ標準手順でも CLI と GUI で結果が変わる(レビュー 2026-10-18 M3)。
        """
        from kaisetsu.refine.project import LE_BAIL_UPDATE_MAX

        if reset:
            project.fix_all()
        self._position_start = {
            p.name: p.value
            for p in project.params
            if any(p.name.endswith(f":{tail}") for tail in POSITION_TAILS)
        }
        self._guard_fixed = []
        self._guard_declined = False
        self._guard_declined_final = False
        self._guard_fixed_rwp = None
        self.messages = []
        self._hump_adopted = False
        self._scan_start = {}
        if any(s.kind == "count_weights" for s in self.steps):
            # 重みを計算値から作るのは、モデルがおおよそ合ってから(`_count_weights`)。前の実行で
            # 入れてあっても、始めの段階は観測のカウントからの重みで合わせる
            for h in project.histograms:
                h.model_weights = False
                h.frozen_weight = None
        if self.fill_missing_adp:
            self._fill_missing_adp(project)
        self._run_start = project.snapshot()
        lb_cycles = 3 if _has_le_bail(project) else 0
        lb_initialized = False
        results: list[FitResult] = []
        steps = self.steps_for(project)
        refine_steps = [i for i, s in enumerate(steps) if s.kind == "refine"]
        last_refine = refine_steps[-1] if refine_steps else -1
        last_refined: tuple[Step, FitResult] | None = None
        for index, step in enumerate(steps):
            if step_started is not None:
                step_started(step)
            if step.kind in ("kalpha2_on", "kalpha2_off"):
                # 放射線のモデルは、幅の初期値・格子定数の走査・Le Bail の抽出より前に決める
                self._kalpha2_set(project, step)
                continue
            if step.kind == "width_start":
                # 格子定数の走査と Le Bail の抽出の前に、幅の桁をデータに合わせる
                self._width_start(project, step)
                continue
            if step.kind == "cell_scan":
                # 格子定数が谷の外のまま Le Bail の強度を抽出すると意味の無い表になるので、
                # 走査は抽出の初期化より前に走らせる
                self._cell_scan(project, step)
                self._scan_start = {q.name: q.value for q in project.params if ":cell:" in q.name}
                continue
            if lb_cycles and not lb_initialized:
                project.le_bail_update(max_iter=LE_BAIL_UPDATE_MAX, weighted=False)
                lb_initialized = True
            if step.kind == "hump_retry" and self._hump_adopted:
                self._log(project, step, tr("先の段階でハンプを採ったので飛ばします"))
                continue
            if step.kind in (
                "kalpha2_trial",
                "hump_trial",
                "hump_retry",
                "position_trial",
                "asymmetry_trial",
                "structure_check",
                "count_weights",
            ):
                trial_fn = {
                    "count_weights": self._count_weights,
                    "kalpha2_trial": self._kalpha2_trial,
                    "hump_trial": self._hump_trial,
                    "hump_retry": self._hump_trial,
                    "position_trial": self._position_trial,
                    "asymmetry_trial": self._asymmetry_trial,
                    "structure_check": self._structure_check,
                }[step.kind]
                trial = trial_fn(project, step, iteration_progress)
                if trial is not None:
                    results.append(trial)
                    if progress is not None:
                        progress(step, trial)
                continue
            if step.prepare is not None:
                for line in step.prepare(project, step):
                    self._log(project, step, line)
            available: list[str] = []
            for pat in step.patterns:
                for p in project.params.select(pat):
                    if step.filter is None or step.filter(project, p):
                        available.append(p.name)
            if step.fix:
                for pat in step.fix:
                    if project.params.select(pat):
                        project.fix(pat)
            if step.patterns and not available:
                # 対象が無い段階(平板でない試料の表面粗さ、実験室データの放射光向け非対称など)
                self._log(project, step, tr("対象のパラメータが無いので飛ばします"))
                continue
            if available:
                project.vary(*available)
            if not project.params.free():
                continue
            snapshot = {q.name: q.value for q in project.params}
            try:
                res = project.refine(
                    max_cycles=step.max_cycles,
                    progress=iteration_progress,
                    le_bail_cycles=lb_cycles,
                )
            except PatternSizeError as exc:
                # 格子定数や幅が発散した。発散した値のまま残さず、段階前の値に戻して知らせる
                for q in project.params:
                    if q.name in snapshot:
                        q.value = snapshot[q.name]
                project.params.evaluate_ties()
                project.params.apply_all()
                msg = tr(
                    "レシピ '{recipe}' 段階 '{step}' でパラメータが発散したので、"
                    "段階前の値に戻して止めました。{error}",
                    recipe=tr(self.name),
                    step=tr(step.name),
                    error=exc,
                )
                project.log.append(msg)
                raise PatternSizeError(msg) from exc
            if self.guard_widths:
                res = self._guard_widths(
                    project, step, snapshot, res, iteration_progress, final=index == last_refine
                )
            if step.after is not None:
                lines, again = step.after(project, step)
                for line in lines:
                    self._log(project, step, line)
                if again and project.params.free():
                    res = project.refine(
                        max_cycles=step.max_cycles,
                        progress=iteration_progress,
                        le_bail_cycles=lb_cycles,
                    )
            self._log(project, step, str(project.rfactors()["total"]))
            results.append(res)
            last_refined = (step, res)
            if progress is not None:
                progress(step, res)
        if self.guard_widths and last_refined is not None:
            # 最後の精密化の段階でローレンツ幅を見られなかったとき(最後の段階が飛ばされた、後ろに
            # 試行がある、after でもう一度精密化した、などのユーザー定義の手順)の保険。今の値から
            # 番人を 1 回だけ回す(Gemini のレビュー 2026-12-13)
            from kaisetsu.refine.width_check import width_violations

            if not self._guard_declined_final and any(
                v.kind == "lorentz" for v in width_violations(project)
            ):
                step, res = last_refined
                now = {q.name: q.value for q in project.params}
                new_res = self._guard_widths(
                    project, step, now, res, iteration_progress, final=True
                )
                if new_res is not res:  # 精密化し直したときだけ(重複して足さない)
                    project.log.append(
                        tr(
                            "レシピ '{recipe}' 段階 '{step}'(ローレンツ幅の点検): {text}",
                            recipe=tr(self.name),
                            step=tr(step.name),
                            text=str(project.rfactors()["total"]),
                        )
                    )
                    results.append(new_res)
                    if progress is not None:
                        progress(step, new_res)
        if self.report_reach:
            # どこまでを結果として読んでよいかを、最後にまとめて言う
            reach = project.reach_report()
            if reach:
                lines = [tr("どこまで決まったか: {text}", text=reach[0])]
                lines += ["  " + line for line in reach[1:]]
                project.log.extend(lines)
                self.messages.extend(lines)
        return results

    def _fill_missing_adp(self, project: Project) -> None:
        """変位パラメータが 0 のサイト(CIF に書かれていない)に、既定の値を入れてから始める。

        0 のままだと高角の計算強度が強すぎ、変位パラメータを動かさない解析では相の割合が偏る
        (変位パラメータの無い方解石の CIF: 0 のままで 31.5 wt%、0.01 Å² を入れると 33.5 wt%、
        量った値は 33.3 wt%)。GSAS-II は読み込むときに 0.01 Å² を入れる。
        """
        filled: dict[str, list[str]] = {}
        for q in project.params:
            parts = q.name.split(":")
            if len(parts) != 3 or parts[2] != "uiso" or q.locked or q.tie is not None:
                continue
            phase = project.phases.get(parts[0])
            if not fnmatch.fnmatchcase(parts[0], self.fill_missing_adp_phase):
                continue  # 手順の対象に選んでいない相は書き換えない
            if phase is not None and not phase.le_bail and q.value == 0.0:
                q.value = STRUCTURE_CHECK_U_DEFAULT
                filled.setdefault(parts[0], []).append(parts[1])
        if not filled:
            return
        project.params.evaluate_ties()
        project.params.apply_all()
        project.invalidate_results()
        for pname, sites in filled.items():
            line = tr(
                "相 {phase}: CIF に変位パラメータが無いサイト({sites})は、U_iso = {value:g} Å² "
                "から始めます",
                phase=pname,
                sites=tr("、").join(sites[:6]) + ("…" if len(sites) > 6 else ""),
                value=STRUCTURE_CHECK_U_DEFAULT,
            )
            project.log.append(line)
            self.messages.append(line)

    def _guard_widths(
        self,
        project: Project,
        step: Step,
        snapshot: dict[str, float],
        res: FitResult,
        iteration_progress: Callable[[int, float], None] | None,
        *,
        final: bool = True,
    ) -> FitResult:
        """ピーク幅(ガウス Γ_G²、ローレンツ Γ_L、TOF の σ²)が負になったら、段階の前の値に戻して
        固定しやり直す。

        負の範囲はガウス成分を 0 として計算される(GSAS-II と同じ)ので精密化は通るが、
        U < 0 に流れていく解は装置の特性として意味を失う。U を初期値に固定しても Rwp は
        ほとんど変わらない(PbSO4 9.88 → 9.86%、LaB6 は同じ)ので、初心者向けに固定する。
        U を固定しても V, W の組み合わせで負が残れば V を段階前の値に、それでも残れば W を
        最小値(FWHM 0.01° と、データの刻みの 2 倍の FWHM の細い方。段階前の W がそれより細ければ
        その値)に固定する(途中の段階は 3 回、最後は 6 回まで)。ガウス成分の無いデータで V, W が
        負のまま「収束」すると、全範囲でガウス幅が 0 に切られて V, W の微分が 0 になり、
        共分散が特異になる(Z-Rietveld サンプルの CaF2 実験室データで V = −1.8, W = −0.43)。

        TOF では σ² = sig0 + sig1 d² + sig2 d⁴ が負になったら、動いている sig0, sig2 を固定する。
        sig1 だけが動いている段階(「ピーク幅 W」)で負になるのは、立ち上がり α や減衰 β が
        合っていなくて幅の辻褄を σ² < 0 で合わせようとしたときなので、sig1 を段階前の値に
        固定して次の段階(α, β も動く)に進む(iMATERIA の CeO2 で α の既定値のまま sig1 を
        動かすと σ² = −4000 μs² まで流れた)。

        ローレンツ幅 Γ_L = X tanθ + Y/cosθ + Z も同じ。負の範囲は 0 に切られるので、X と Y が
        逆符号で打ち消し合う解(付属のガーネット、D1A 中性子: X = +0.16、Y = −0.11 で 24〜85° が
        負)は「高角だけローレンツ成分がある」という意味の無い形になり、標準手順の最後に注意が
        残っていた。いちばん負になっている角度で負の寄与が大きい項(低角なら Y、高角なら X)から
        段階前の値に固定する。ただしローレンツ幅は最後の精密化の段階(final)でだけ見る。途中の
        段階の負は構造パラメータを動かすと自然に消えることがあり、そこで固定すると戻れない
        (PbSO4 の D1A 中性子: 幅の段階の終わりに X > 0、Y < 0 で低角が負 → Y を 0 に固定して
        最終 Rwp 3.88%。固定しなければ最後は X < 0、Y > 0 の負にならない形に落ち着き 3.47%。
        実データでの確認 2026-12-12)。最後まで負が残るガーネットは最終段階で固定する。

        固定してやり直した結果が、固定する前の解(幅の式が一部で負の解)より
        `WIDTH_GUARD_MAX_WORSENING` を超えて悪くなるなら、固定をやめて前の解に戻す。固定する値は
        段階の前の値なので、X と Y が逆符号で釣り合っていた解の片方だけを残すと、幅がまるで
        合わなくなることがある(COD 2242861: Y を 0、X を段階前の 2.4 に固定して Rwp 4.80 → 9.35%、
        格子定数が 0.4% 動いた。COD の 94 件のうち 10 件で最後の段階の Rwp が上がっていた)。
        負の範囲は 0 として計算されているので、前の解はプロファイルの記述としては使える。
        幅のパラメータを装置や試料の性質として読めないことは、残差の注意が知らせる。
        一度やめたら途中の段階ではもう試さず、最後の精密化の段階でもう一度だけ試す。
        """
        from kaisetsu.refine.undo import UndoState
        from kaisetsu.refine.width_check import G2_REF, width_violations

        if self._guard_declined and not final:
            return res

        def is_free(name: str) -> bool:
            return name in project.params and project.params[name].is_free

        entry: UndoState | None = None
        rwp_entry = 0.0
        res_entry = res
        guard_fixed_entry = list(self._guard_fixed)

        def outcome(res_now: FitResult) -> FitResult:
            """固定した結果を採るか、固定する前の解に戻すかを決める。"""
            if entry is None:
                return res_now
            rwp_now = float(project.rfactors()["total"].rwp)
            remains = any(v.kind != "lorentz" or final for v in width_violations(project))
            if not remains and rwp_now <= rwp_entry * (1.0 + WIDTH_GUARD_MAX_WORSENING):
                return res_now
            entry.restore(project)
            project.params.evaluate_ties()
            project.params.apply_all()
            self._guard_fixed = guard_fixed_entry
            self._guard_declined = True
            self._guard_fixed_rwp = None if remains else rwp_now
            if final:
                self._guard_declined_final = True
            if remains:
                why = tr("ピーク幅を固定しても負の範囲が消えないので、固定せずに進めます。")
            else:
                why = tr(
                    "ピーク幅を固定すると合い方が悪くなるので(Rwp {before:.2f}% → {after:.2f}%)、"
                    "固定せずに進めます。",
                    before=100 * rwp_entry,
                    after=100 * rwp_now,
                )
            self._log(
                project,
                step,
                why
                + tr(
                    "ピーク幅の式は一部の角度で負になっていて、そこは 0 として計算しています。"
                    "幅のパラメータの値は、装置や試料の性質として読まないでください"
                ),
            )
            return res_entry

        # 下限(W の最小値、負だったローレンツ項の 0)はやり直しのたびに当て直す。以前はその回に
        # 固定したものにしか当てず、次のやり直しで段階前の値に戻すと、先に 0 で固定した X が
        # 負(下限の −1)に戻って違反が消えなかった(Raney Ni の実データ。実データでの確認
        # 2026-12-12)
        floors: dict[str, float] = {}
        # 最後の段階ではガウス(U → V → W)とローレンツ(X, Y, Z)が重なりうるので回数を増やす
        # (違反が無ければすぐ戻るので、普段の手間は変わらない)
        for _attempt in range(6 if final else 3):
            fixed: list[str] = []
            for v in width_violations(project):
                if v.kind == "gauss":
                    order = [f"h{v.hist}:inst:{k}" for k in ("u", "v", "w")]
                    cands = [n for n in order if is_free(n)][:1]
                    if cands and cands[0].endswith(":w"):
                        # U, V を固定しても負ならガウス成分が要らないデータ。W は段階前の値
                        # (ガウスだけで幅を合わせた大きめの値)でなく、分解能より細い最小値にする
                        floor = min(G2_REF, _gauss_floor(project, v.hist))
                        w0 = snapshot.get(cands[0], 0.0)
                        floors[cands[0]] = w0 if 0.0 < w0 < floor else floor
                        # U, V が固定のまま残っていると、W を最小値にしても負の範囲が消えないことが
                        # ある(U tan²θ + V tanθ の最小は −V²/4U。Cu Kα のプリセットの U = 0.004、
                        # V = −0.003 で −0.00056 deg²、W の最小値 0.0001 より大きい)。ガウス成分が
                        # 要らないデータなので、そのときは U, V も 0 にして、全域で最小の幅にする
                        floors.update(_gaussless_uv(project, v.hist, floors[cands[0]], is_free))
                elif v.kind == "tof_sigma2":
                    cands = [f"h{v.hist}:inst:sig0", f"h{v.hist}:inst:sig2"]
                    if not any(is_free(n) for n in cands):
                        cands = [f"h{v.hist}:inst:sig1"]
                elif v.kind == "lorentz":
                    if not final:
                        continue  # 途中の段階の負は、後の段階で消えることがある
                    cands = _lorentz_culprits(project, v.hist, v.at, is_free)[:1]
                    for n in cands:
                        # 段階前の値が負なら 0 に(負のまま固定しても違反は消えない)
                        if snapshot.get(n, 0.0) < 0.0:
                            floors[n] = 0.0
                else:
                    continue
                fixed.extend(n for n in cands if is_free(n) and n not in fixed)
            if not fixed:
                return outcome(res)
            if entry is None:
                # 固定する前の解(幅の式が一部で負)。固定した結果が大きく悪ければここに戻す
                entry = UndoState.capture(project)
                rwp_entry = float(project.rfactors()["total"].rwp)
            for q in project.params:
                if q.name in snapshot:
                    q.value = snapshot[q.name]
            for name, val in floors.items():
                project.params[name].value = val
            project.params.evaluate_ties()
            project.params.apply_all()
            for name in fixed:
                project.fix(name)
                if name not in self._guard_fixed:
                    self._guard_fixed.append(name)
            what = ", ".join(f"{n} = {project.params[n].value:g}" for n in fixed)
            text = tr(
                "ピーク幅(ガウス Γ_G²、ローレンツ Γ_L、TOF の σ²)がデータの一部で負になったので"
                " {params} を固定してやり直します",
                params=what,
            )
            zeroed = [n for n in floors if n not in fixed and n.endswith((":inst:u", ":inst:v"))]
            if zeroed and any(n.endswith(":inst:w") for n in fixed):
                text = tr(
                    "{text}。ガウス成分が要らないデータなので、固定してある {names} も 0 にします",
                    text=text,
                    names=", ".join(zeroed),
                )
            self._log(project, step, text)
            if not project.params.free():
                # 幅だけを動かす段階で最後の 1 つを固定した(ユーザー定義の手順など)。精密化する
                # ものが無いので、固定した値のまま終える(以前は ValueError で落ちた)。値を戻した
                # ので、直前の精密化の結果(esd、診断)は捨てる
                project.invalidate_results()
                project.last_fit = None
                for q in project.params:
                    q.esd = None
                return outcome(res)
            res = project.refine(
                max_cycles=step.max_cycles,
                progress=iteration_progress,
                le_bail_cycles=3 if _has_le_bail(project) else 0,
            )
        return outcome(res)

    def _width_start(self, project: Project, step: Step) -> None:
        """ピーク幅の初期値の桁をデータに合わせる(定波長のヒストグラムだけ)。

        いちばん目立つ山の見かけの半値全幅(`_apparent_fwhm`)を、観測と今のモデルの計算で
        それぞれ測り、比 r が 2 倍を超えて違えば、ガウス幅のパラメータ(U, V, W)を r² 倍、
        ローレンツ幅(X, Y, Z)を r 倍する
        (角度依存の形は保つ)。放射光のプリセット(FWHM 0.03° 程度を想定)で APS 11-BM の高分解能
        データ(0.006°)を読むと、幅が 5〜10 倍太いまま始まり、格子定数も幅も合わずに止まった
        (Rwp 75%。装置ファイル .prm を使えば 20%。レビュー 2026-12-12 RA-5)。比が 2 倍以内なら
        何もしない。
        """
        for i, h in enumerate(project.histograms):
            inst = h.instrument
            if not isinstance(inst, CWInstrument):
                continue
            m = h.mask()
            x = h.data.x[m]
            if len(x) < 20:
                continue
            ratio = 1.0
            yo = _smooth3(h.data.y[m])
            fo = _apparent_fwhm(x, yo)
            for _round in range(2):  # 見かけの幅は Kα2 などで線形でないので 2 回まで
                try:
                    yc = project.calculate(i).y_calc[m]
                except (PatternSizeError, ValueError):
                    break
                fc = _apparent_fwhm(x, yc)
                if fo is None or fc is None:
                    break
                r = fo / fc
                if 0.5 <= r <= 2.0:
                    break
                for k, power in (("u", 2), ("v", 2), ("w", 2), ("x", 1), ("y", 1), ("z", 1)):
                    name = f"h{i}:inst:{k}"
                    if name in project.params and project.params[name].tie is None:
                        q = project.params[name]
                        q.value = min(max(q.value * r**power, q.min), q.max)
                project.params.apply_all()
                project.invalidate_results()
                ratio *= r
            if ratio != 1.0:
                # Kα2 の試行は幅を「この実行の開始時の値」に戻してから合わせ直すので、縮尺した値を
                # 開始時の値にする(縮尺前の太い幅に戻すと W だけの段で合わず、早めの打ち切りで
                # Kα2 なしを誤って捨てうる。Gemini のレビュー 2026-12-13)
                for k in ("u", "v", "w", "x", "y", "z"):
                    name = f"h{i}:inst:{k}"
                    if name in project.params:
                        self._run_start[name] = project.params[name].value
                self._log(
                    project,
                    step,
                    tr(
                        "h{hist} のピーク幅の初期値が観測と {ratio:.2g} 倍違うので、"
                        "幅のパラメータを縮尺しました(U, V, W は {ratio2:.2g} 倍、"
                        "X, Y, Z は {ratio:.2g} 倍)",
                        hist=i,
                        ratio=ratio,
                        ratio2=ratio**2,
                    ),
                )

    def _cell_scan(self, project: Project, step: Step) -> None:
        """格子定数の初期値を振って谷を見つける(`kaisetsu.refine.cell_scan`)。

        合成 LaB6(放射光級の幅)で初期値が +0.6% ずれると「格子定数とピーク位置」は谷を
        見つけられず、±3% では発散した。走査は 1 点 = パターン計算 1 回で、数秒で済む。
        """
        try:
            # 選んだ相だけ(CLI の --phase。以前は全部の相の格子を振った。レビュー 2026-12-12 C-18)
            results = scan_all_cells(project, phases=_phases_of_step(project, step))
        except (PatternSizeError, ValueError, np.linalg.LinAlgError) as exc:
            self._log(project, step, tr("走査でエラー({error})。初期値のまま進めます", error=exc))
            return
        for r in results:
            if r.names:
                self._log(
                    project, step, tr("相 {phase}: {message}", phase=r.phase, message=r.message)
                )

    def _kalpha2_trial(
        self,
        project: Project,
        step: Step,
        iteration_progress: Callable[[int, float], None] | None,
    ) -> FitResult | None:
        """Kα2 を外した方が合うか試し、良い方を採る。

        データのラベルが Kα1 だけでも単色化されていないことがあり、その逆もある(opXRD の
        実験室データ 13 本中、Kα2 なしが効いたのは 2 本、Kα2 なしにすると悪化が 1 本)。
        今の自由パラメータのまま Kα2 の強度比を 0 にして精密化し、Rwp が KALPHA2_GAIN
        (0.3 ポイント)以上下がれば採用、そうでなければ値も比も元に戻す。
        Kα2 の無い装置(放射光、中性子、単色化済み)なら何もしない。

        Kα2 なしの側では、この実行で幅の番人(`_guard_widths`)が固定した幅を動かし直す。
        単色のデータを Kα1 + Kα2 のモデルで合わせると、二重線を 1 本の山に重ねようとして幅が
        負に流れ、番人が U, V, Y を固定する。Kα2 を外したあともその固定が残ると、正しいモデルに
        なったのに幅が合わない(Kα1 だけの合成 CeO2: 最終 χ² 65、最初から Kα1 のモデルなら 4.8。
        レビュー 2026-12-12 RA-2)。採らなかったときは固定も元に戻す。同じ理由で、この試行は
        位置の補正の選択と残差のこぶの試行より前に置く(誤った放射線のモデルのまま選ぶと、
        Bragg ピークの上にハンプを 3 個採用することがあった)。

        Kα2 なしの側の Rwp は、ピーク幅の式が負にならない解のもので比べる。Kα2 なしの解で
        ガウス幅の式が一部の角度で負のまま残ったとき(番人が、固定すると合い方が悪くなるとして
        固定をやめたとき)は、番人が固定して作った解の Rwp を使う。負の範囲は幅 0 として計算
        されるので、その解は二重線の無いモデルでも山の形を余分に変えられ、その分だけ Rwp が
        低く出る(COD 2311093: Kα2 あり 3.65%、Kα2 なしは幅を固定した解で 3.68%、固定をやめた解で
        3.31%。以前は 3.31% と比べて Kα2 を外していた。docs/validation/auto_vs_manual.md の 6 節)。
        固定しても負の範囲が消えないときは、Kα2 を外さない。Kα2 ありの側で番人が固定をやめていても、
        Kα2 なしの側ではもう一度番人に見させる。
        """
        from kaisetsu.refine.width_check import width_violations

        target_idx = [
            i
            for i, h in enumerate(project.histograms)
            if isinstance(h.instrument, CWInstrument)
            and h.instrument.radiation.is_xray
            and h.instrument.radiation.wavelength2 is not None
            and h.instrument.radiation.ratio2 > 0.0
        ]
        targets = [project.histograms[i] for i in target_idx]
        if not targets or not project.params.free():
            self._log(project, step, tr("Kα2 の無い装置なので飛ばします"))
            return None
        state = _ModelState.capture(project)
        guard_fixed = list(self._guard_fixed)
        guard_declined = self._guard_declined
        rwp0 = project.rfactors()["total"].rwp
        res: FitResult | None = None
        rwp1 = float("inf")
        #: Kα2 なしの、幅の式が負にならない解の Rwp(採るかどうかはこれで決める)
        rwp_valid = float("inf")
        failure: Exception | None = None
        released: list[str] = []
        try:
            for h in targets:
                assert isinstance(h.instrument, CWInstrument)
                h.instrument.radiation = replace(h.instrument.radiation, ratio2=0.0)
            # 放射線のモデルが変わるので、番人の「固定をやめた」は持ち越さずに見直させる
            self._guard_declined = False
            self._guard_fixed_rwp = None
            released = [
                n
                for n in guard_fixed
                if n in project.params
                and project.params[n].tie is None
                and not project.params[n].locked
                and not project.params[n].vary
            ]
            if released:
                project.vary(*released)
                self._guard_fixed = [n for n in guard_fixed if n not in released]
            # 幅は Kα2 ありのモデルで合わせた値(二重線を 1 本で覆う太い幅や、番人が固定した 0・下限)
            # から始めず、この実行の開始時の値から標準手順と同じ順(W → U, V, X, Y)で合わせ直す。
            # 全部を一度に動かすと途中で幅が負になって番人がまた 0・下限に固定し、Kα1 だけの
            # 合成 Ni で Rwp 23%(最初から Kα1 のモデルなら 6.8%)に留まった
            widths = [
                f"h{i}:inst:{k}"
                for i in target_idx
                for k in ("u", "v", "w", "x", "y", "z")
                if f"h{i}:inst:{k}" in project.params
            ]
            project.restore(
                {
                    n: self._run_start[n]
                    for n in widths
                    if n in self._run_start and project.params[n].is_free
                }
            )
            later = [n for n in widths if not n.endswith(":w") and project.params[n].is_free]
            w_free = any(n.endswith(":w") and project.params[n].is_free for n in widths)
            lb = 3 if _has_le_bail(project) else 0
            # W → 残りの 2 段階と早めの打ち切りは、W が動くときだけ。Le Bail 一括の既定(試料の
            # 広がりだけ: X, Y)で W が固定なら、W の段では幅が 1 つも動かず、打ち切りで Kα1 の
            # データの Kα2 なしを誤って捨てうる(Gemini のレビュー 2026-12-13)
            stages = ("w", "all") if (w_free and later) else ("all",)
            try:
                for stage in stages:
                    if stage == "w":
                        project.fix(*later)
                    elif len(stages) == 2:
                        rwp_w = project.rfactors()["total"].rwp
                        if rwp_w > max(KALPHA2_EARLY_STOP * rwp0, rwp0 + KALPHA2_EARLY_MARGIN):
                            break  # W だけで大きく悪い = Kα2 のあるデータ。この先は戻らない
                        project.vary(*later)
                    snapshot = project.snapshot()
                    res = project.refine(
                        max_cycles=step.max_cycles, progress=iteration_progress, le_bail_cycles=lb
                    )
                    if self.guard_widths:
                        if stage == "all":
                            # W だけの段階で固定をやめていても、全部の幅を動かした解は見直させる
                            self._guard_declined = False
                            self._guard_fixed_rwp = None
                        res = self._guard_widths(
                            project, step, snapshot, res, iteration_progress, final=False
                        )
                rwp1 = project.rfactors()["total"].rwp
                rwp_valid = rwp1
                if self.guard_widths and any(
                    v.kind != "lorentz" for v in width_violations(project)
                ):
                    fixed_rwp = self._guard_fixed_rwp if self._guard_declined else None
                    rwp_valid = float("inf") if fixed_rwp is None else fixed_rwp
            except (PatternSizeError, ValueError, np.linalg.LinAlgError) as exc:
                res, failure = None, exc
        except BaseException:
            # 中止など。Kα2 を外したままにしない
            state.restore(project)
            self._guard_fixed = guard_fixed
            self._guard_declined = guard_declined
            raise
        if res is not None and rwp0 - rwp_valid >= KALPHA2_GAIN:
            again = [n for n in released if project.params[n].is_free]
            text = tr(
                "Kα2 なしの方が合います(Rwp {before:.2f}% → {after:.2f}%)。"
                "単色化されたデータとみなして Kα2 を外しました",
                before=100 * rwp0,
                after=100 * rwp1,
            )
            if again:
                text = tr(
                    "{text}。Kα2 ありのモデルで負になって固定していた幅({names})は"
                    "動かし直しています",
                    text=text,
                    names=", ".join(again),
                )
            self._log(project, step, text)
            return res
        state.restore(project)
        self._guard_fixed = guard_fixed
        # 採らなかった試行の中で番人が固定をやめていても、元のモデルには持ち越さない(持ち越すと、
        # このあとの途中の段階で幅の点検が飛ばされる)
        self._guard_declined = guard_declined
        if failure is not None:
            # 比べる Rwp が無いので、エラーになったことだけを伝える
            text = tr("Kα2 なしの試行でエラー({error})。Kα2 ありのまま進めます", error=failure)
        elif rwp_valid == rwp1:
            text = tr(
                "Kα2 なしでは良くなりません(Rwp {before:.2f}% → {after:.2f}%)。"
                "Kα2 ありのまま進めます",
                before=100 * rwp0,
                after=100 * rwp1,
            )
        elif math.isfinite(rwp_valid):
            text = tr(
                "Kα2 なしでは、ピーク幅の式が負にならない解で比べると良くなりません"
                "(Rwp {before:.2f}% → {valid:.2f}%。幅の式が一部の角度で負の解では {after:.2f}%)。"
                "Kα2 ありのまま進めます",
                before=100 * rwp0,
                valid=100 * rwp_valid,
                after=100 * rwp1,
            )
        else:
            text = tr(
                "Kα2 なしの解は、ピーク幅の式が一部の角度で負になり、幅を固定しても消えません"
                "(Rwp {before:.2f}% → {after:.2f}%)。幅の式が負の解では比べられないので、"
                "Kα2 ありのまま進めます",
                before=100 * rwp0,
                after=100 * rwp1,
            )
        self._log(project, step, text)
        return None

    def _count_weights(
        self,
        project: Project,
        step: Step,
        iteration_progress: Callable[[int, float], None] | None,
    ) -> FitResult | None:
        """カウントの少ない計数データで、ここから先の重みを計算値から作る。

        観測のカウントから作る重み(1/y_obs)は、たまたま少なく数えた点ほど重いので、合わせた
        曲線が平均より約 1 カウント低くなる。数カウントの背景の上の弱い反射(高角)ほど強度が
        減り、変位パラメータが大きい側に偏る。標準不確かさは小さいままなので、構造の点検でも
        見つからない(Rowles の最大 100 カウント・刻み 0.01° のデータ: U_iso が基準の 2〜4 倍。
        重みを計算値から作ると標準不確かさの 2 倍以内に戻る。docs/validation/rowles_qpa.md 8 節)。

        重みを計算値から作って精密化のたびに作り直す形は、収束した所で Poisson 分布の最尤推定と
        同じになる(`HistogramEntry.weights_from_model`)。ただし計算値が観測から大きく外れている
        うち(ピークの位置や幅が合う前)は、計算に無いピークの点が重くなって背景やスケールが
        引きずられるので、格子定数・幅・ピーク位置の補正が合ってから切り替える。十分なカウントの
        あるデータでは差が出ないうえ、モデルに無い相のピークに引きずられにくい観測からの重みの
        ほうが安全なので、切り替えない(`HistogramEntry.low_count_share`)。
        """
        from kaisetsu.refine.project import LOW_COUNT_LEVEL, LOW_COUNT_SHARE

        targets = {
            q.name.split(":")[0]
            for pat in step.patterns
            for q in project.params.select(pat)
            if _is_low_count_scale(project, q)
        }
        chosen: list[tuple[str, float]] = []
        for i, h in enumerate(project.histograms):
            share = h.low_count_share()
            if f"h{i}" in targets and share is not None and share >= LOW_COUNT_SHARE:
                chosen.append((h.name, share))
                h.model_weights = True
        if not chosen:
            return None
        project.freeze_model_weights()
        for name, share in chosen:
            self._log(
                project,
                step,
                tr(
                    "{name}: {level:g} カウントより少ない点が {percent:.0f}% あります。ここからは、"
                    "点ごとの重みを観測のカウントでなく計算値から作ります(観測のカウントから作る"
                    "重みのままだと、弱いピークの強度を小さく見積もり、変位パラメータが大きい側に"
                    "偏ります)。R 因子もこの重みで計算するので、ここで値が変わります",
                    name=name,
                    level=LOW_COUNT_LEVEL,
                    percent=100 * share,
                ),
            )
        if not project.params.free():
            return None
        res = project.refine(
            max_cycles=step.max_cycles,
            progress=iteration_progress,
            le_bail_cycles=3 if _has_le_bail(project) else 0,
        )
        self._log(project, step, str(project.rfactors()["total"]))
        return res

    def _kalpha2_set(self, project: Project, step: Step) -> None:
        """利用者の答え(Kα2 がある / ない)のとおりに放射線のモデルを決める。試行はしない。

        「ない」は Kα2 の強度比を 0 に、「ある」は 0 になっていた強度比(前の実行で Kα2 なしを
        採ったあとなど)を既定の値に戻す。Kα2 の波長を持たない装置(放射光、中性子、Kα1 だけの
        設定)では何も変えない。答えを知っている利用者の指定を、Rwp の小さな差で覆さないための
        段階(「わからない」のときだけ `_kalpha2_trial` で試す)。
        """
        on = step.kind == "kalpha2_on"
        changed: list[str] = []
        missing: list[str] = []
        for i, h in enumerate(project.histograms):
            if h.is_tof or not isinstance(h.instrument, CWInstrument):
                continue
            rad = h.instrument.radiation
            if not rad.is_xray:
                continue
            if rad.wavelength2 is None:
                if on:
                    missing.append(f"h{i}")
                continue
            new = kalpha2_radiation(rad, "yes" if on else "no")
            if new is not rad:
                h.instrument.radiation = new
                changed.append(f"h{i}")
        if changed:
            project.invalidate_results()
        hists = ", ".join(changed)
        if on and changed:
            text = tr(
                "Kα2 ありのモデルにしました({hists}。強度比 {ratio:g})",
                hists=hists,
                ratio=KALPHA2_DEFAULT_RATIO,
            )
        elif on and missing:
            text = tr(
                "装置の設定に Kα2 の波長がありません({hists})。Kα2 ありにするには、"
                "装置の設定で「Kα2 あり」を選んでください",
                hists=", ".join(missing),
            )
        elif on:
            text = tr("Kα2 ありのモデルのまま進めます(Kα2 なしは試しません)")
        elif changed:
            text = tr("Kα2 なしのモデルにしました({hists})", hists=hists)
        else:
            text = tr("Kα2 の無いモデルです(何も変えません)")
        self._log(project, step, text)

    def _asymmetry_trial(
        self,
        project: Project,
        step: Step,
        iteration_progress: Callable[[int, float], None] | None,
    ) -> FitResult | None:
        """定波長(放射光以外)のデータで、非対称 SH/L を動かして合うか試し、良ければ採る。

        実験室 X 線と定波長中性子では、SH/L は装置の設定の値(プリセットで 0.04 / 0.02)のまま
        固定している。実際の値がそれより大きいと、低角のピークの低角側の裾が合わず、その分が
        ピーク位置のずれとして試料変位に吸われて格子定数がずれる(中性子 3T2 の LaMnO3 と
        Na2Ca3Al2F14: SH/L 0.02 のままで格子定数が +0.03〜0.04%、動かすと 0.075〜0.081 になって
        0.01% 以下。docs/validation/analogue_start.md)。人の精密化は普通に非対称を動かしている。

        今の自由パラメータに SH/L を足して精密化し、じっくり自動探索と同じ基準
        (`kaisetsu.refine.search.criteria.thresholds`: 有効データ数での F 検定と、変数 1 つあたり
        残差 3% の実用上の下限)を超えて良くなり、あり得ない値・決まらない変数
        (`Assessment.hard_keys`: 下限 0 への張り付き、負の U、負のガウス幅など)が新しく出なければ
        採る。そうでなければ値も vary の旗も元に戻す。構造が合っていないと判定が当てにならない
        ので、座標と変位パラメータの段階のあとに置く。

        新しく出たあり得ない値は、SH/L のせいとは限らない。残差は基準を超えて減るのにあり得ない値が
        出たときは、試行の前の状態から、SH/L を固定したまま最後の精密化の段階と同じこと(同じ変数の
        精密化と、幅の番人)をした結果(対照)でも同じ値が出るかを確かめ、対照でも出るものは判定から
        外す。採らなくても最後に同じ値になるのなら、採らない理由にならない(COD 2242532: 試行は
        Rwp 4.35 → 2.47% で陽イオンの U_iso が負になるとして採らず、最後の段階で同じサイトが負に
        なって 4.38% で終わっていた。docs/validation/auto_vs_manual.md の 6 節)。

        基準を超えて良くなるのに、SH/L だけが決まらない(0 と区別できない)・下限の 0 に張り付いた
        ときは、ピークに非対称が無いということなので、装置の設定の値に戻さず、SH/L = 0 に固定して
        解き直す。それでも基準を超えて良ければ採る(`_zero_asymmetry`)。

        ヒストグラムが 2 つ以上あるときは、1 つずつ別々に試す。まとめて動かしてまとめて判定すると、
        非対称の効かない高角だけのヒストグラムで SH/L が決まらないだけで、効いているヒストグラムの
        分まで捨てていた(15〜50°、50〜100°、100〜140° の 3 本に分けて測ったモナズ石型の固溶体:
        9 試料のうち 7 試料で不採用。低角の 1 本だけなら Rwp 6.43 → 6.17%)。
        """
        names = [
            q.name
            for pat in step.patterns
            for q in project.params.select(pat)
            if _is_asymmetry_trial_target(project, q)
        ]
        if not names or not project.params.free():
            self._log(project, step, tr("対象のパラメータが無いので飛ばします"))
            return None
        last: FitResult | None = None
        for name in names:
            res = self._asymmetry_trial_one(project, step, [name], iteration_progress)
            if res is not None:
                last = res
        return last

    def _asymmetry_trial_one(
        self,
        project: Project,
        step: Step,
        names: list[str],
        iteration_progress: Callable[[int, float], None] | None,
    ) -> FitResult | None:
        """`_asymmetry_trial` の 1 回分: names の SH/L を動かして、採るか戻すかを決める。"""
        from kaisetsu.refine.search.assess import assess
        from kaisetsu.refine.search.criteria import reduction, thresholds
        from kaisetsu.refine.undo import UndoState

        state = _ModelState.capture(project)
        guard_fixed = list(self._guard_fixed)
        guard_declined = self._guard_declined
        guard_declined_final = self._guard_declined_final
        # 前後の残差を同じ重みで比べる(重みを計算値から作るヒストグラムでは、試行の精密化が
        # 始めに作る重みと同じものを、試行の前の集計にも使う)
        project.freeze_model_weights()
        before = assess(project)
        start = {n: project.params[n].value for n in names}
        res: FitResult | None = None
        after = None
        try:
            project.vary(*names)
            snapshot = project.snapshot()
            try:
                res = project.refine(
                    max_cycles=step.max_cycles,
                    progress=iteration_progress,
                    le_bail_cycles=3 if _has_le_bail(project) else 0,
                )
                if self.guard_widths:
                    res = self._guard_widths(
                        project, step, snapshot, res, iteration_progress, final=False
                    )
                after = assess(project)
            except (PatternSizeError, ValueError, np.linalg.LinAlgError) as exc:
                res = None
                self._log(project, step, tr("非対称の試行でエラー({error})", error=exc))
        except BaseException:
            # 中止など。試しに動かした SH/L を残さない
            state.restore(project)
            self._guard_fixed = guard_fixed
            self._guard_declined = guard_declined
            raise
        if res is None or after is None:
            state.restore(project)
            self._guard_fixed = guard_fixed
            self._guard_declined = guard_declined
            return None
        new = {
            k
            for k in after.hard_keys - before.hard_keys
            if not (k[0] == "undetermined" and k[1] in before.free)
        }
        gain = (before.ssq - after.ssq) / after.ssq if after.ssq > 0.0 else float("-inf")
        _stat, need = thresholds(before, after, len(names))
        values = ", ".join(
            f"{n.split(':')[0]}: {start[n]:.3g} → {project.params[n].value:.3g}" for n in names
        )
        enough = math.isfinite(gain) and gain >= need
        # SH/L が小さいほうへ動いて、0 と区別できない(決まらない、または下限の 0 に張り付いた)か
        near_zero: set[tuple[str, str]] = set()
        if all(project.params[n].value < start[n] for n in names):
            near_zero = {(kind, n) for n in names for kind in ("undetermined", "at_bound")}
        shared: set[tuple[str, str]] = set()
        if enough and new - near_zero:
            # あり得ない値が、SH/L を動かさなくても出るものかを対照で確かめる。対照のあいだのログと
            # 番人の記録は残さない(採るなら試行の結果に、採らないなら試行の前に戻す)
            trial = UndoState.capture(project)
            trial_guard = (
                list(self._guard_fixed),
                self._guard_declined,
                self._guard_declined_final,
            )
            n_log, n_messages = len(project.log), len(self.messages)
            control: list[Assessment] = []
            try:
                state.restore(project)
                self._guard_fixed = list(guard_fixed)
                self._guard_declined = guard_declined
                self._guard_declined_final = guard_declined_final
                try:
                    snapshot = project.snapshot()
                    res_control = project.refine(
                        max_cycles=step.max_cycles,
                        progress=iteration_progress,
                        le_bail_cycles=3 if _has_le_bail(project) else 0,
                    )
                    control.append(assess(project))
                    if self.guard_widths:
                        guarded = self._guard_widths(
                            project, step, snapshot, res_control, iteration_progress, final=True
                        )
                        if guarded is not res_control:
                            # 番人が幅を固定してやり直した(または固定をやめた)あとの状態でも見る
                            control.append(assess(project))
                except (PatternSizeError, ValueError, np.linalg.LinAlgError):
                    control = []
            except BaseException:
                state.restore(project)
                self._guard_fixed = guard_fixed
                self._guard_declined = guard_declined
                self._guard_declined_final = guard_declined_final
                raise
            finally:
                del project.log[n_log:]
                del self.messages[n_messages:]
            for seen in control:
                shared |= new & seen.hard_keys
            new = new - shared
            if not new - near_zero:
                trial.restore(project)
                self._guard_fixed, self._guard_declined, self._guard_declined_final = trial_guard
        zero = False
        if new and enough and not new - near_zero:
            # ピークに非対称が無い。合わない装置の設定の値には戻さず、0 に固定して解き直す
            try:
                found = self._zero_asymmetry(
                    project, step, names, before, need, shared, iteration_progress
                )
            except BaseException:
                state.restore(project)
                self._guard_fixed = guard_fixed
                self._guard_declined = guard_declined
                self._guard_declined_final = guard_declined_final
                raise
            if found is not None:
                res, after = found
                gain = (before.ssq - after.ssq) / after.ssq
                zero, new = True, set()
        if not new and enough:
            if zero:
                text = tr(
                    "非対称 SH/L を 0(非対称なし)にしました({values}。Rwp {before:.2f}% → "
                    "{after:.2f}%、残差 {gain:.1f}% 減)。動かすと 0 と区別できない値になり、"
                    "装置の設定の値より合います。格子定数にも効く補正です",
                    values=", ".join(f"{n.split(':')[0]}: {start[n]:.3g} → 0" for n in names),
                    before=100 * before.rwp,
                    after=100 * after.rwp,
                    gain=100 * reduction(gain),
                )
            else:
                text = tr(
                    "非対称 SH/L を動かしました({values}。Rwp {before:.2f}% → {after:.2f}%、"
                    "残差 {gain:.1f}% 減)。低角のピークの裾が、装置の設定の値では合って"
                    "いませんでした。格子定数にも効く補正です",
                    values=values,
                    before=100 * before.rwp,
                    after=100 * after.rwp,
                    gain=100 * reduction(gain),
                )
            if shared:
                text = tr(
                    "{text}。あり得ない値({problems})が出ますが、非対称を動かさずに同じ変数を"
                    "動かしても出るので、非対称のせいではありません",
                    text=text,
                    problems="; ".join(i.message for i in after.issues if i.key in shared),
                )
            self._log(project, step, text)
            return res
        if new:
            problems = "; ".join(i.message for i in after.issues if i.key in new)
            text = tr(
                "非対称 SH/L を動かすと、あり得ない値・決まらない変数が出るので採りません"
                "({values}。Rwp {before:.2f}% → {after:.2f}%。{problems})。"
                "装置の設定の値のまま進めます",
                values=values,
                before=100 * before.rwp,
                after=100 * after.rwp,
                problems=problems,
            )
        else:
            text = tr(
                "非対称 SH/L を動かしても良くなりません(Rwp {before:.2f}% → {after:.2f}%。"
                "残差の減少 {gain:+.2f}%、基準 {need:.2f}%)。装置の設定の値のまま進めます",
                before=100 * before.rwp,
                after=100 * after.rwp,
                gain=100 * reduction(gain),
                need=100 * reduction(need),
            )
        state.restore(project)
        self._guard_fixed = guard_fixed
        self._guard_declined = guard_declined
        self._guard_declined_final = guard_declined_final
        self._log(project, step, text)
        return None

    def _zero_asymmetry(
        self,
        project: Project,
        step: Step,
        names: list[str],
        before: Assessment,
        need: float,
        shared: set[tuple[str, str]],
        iteration_progress: Callable[[int, float], None] | None,
    ) -> tuple[FitResult, Assessment] | None:
        """names の SH/L を 0 に固定して解き直し、before より基準を超えて良ければ、その結果を返す。

        SH/L を動かした試行のすぐあとに呼ぶ(ほかの変数は、その試行の値から始める)。shared は、
        SH/L を動かさなくても出るので理由にしない、あり得ない値。採れなければ None(プロジェクトは
        呼んだ側が元に戻す)。
        """
        from kaisetsu.refine.search.assess import assess

        for n in names:
            project.params[n].value = 0.0
            project.params[n].vary = False
        project.params.evaluate_ties()
        project.params.apply_all()
        project.invalidate_results()
        held = project.hold_model_weights
        project.hold_model_weights = True  # before と同じ重みで比べる
        try:
            snapshot = project.snapshot()
            res = project.refine(
                max_cycles=step.max_cycles,
                progress=iteration_progress,
                le_bail_cycles=3 if _has_le_bail(project) else 0,
            )
            if self.guard_widths:
                res = self._guard_widths(
                    project, step, snapshot, res, iteration_progress, final=False
                )
            after = assess(project)
        except (PatternSizeError, ValueError, np.linalg.LinAlgError):
            return None
        finally:
            project.hold_model_weights = held
        new = {
            k
            for k in after.hard_keys - before.hard_keys - shared
            if not (k[0] == "undetermined" and k[1] in before.free)
        }
        if new or not after.ssq > 0.0 or (before.ssq - after.ssq) / after.ssq < need:
            return None
        return res, after

    def _structure_check(
        self,
        project: Project,
        step: Step,
        iteration_progress: Callable[[int, float], None] | None,
    ) -> FitResult | None:
        """このデータで決まらなかった構造のパラメータを、出発の値に戻して固定する。

        統計の足りないデータや相の多いデータでは、原子座標と変位パラメータを動かしても合い方は
        ほとんど変わらず、値だけがあり得ない所に流れる(卓上型の装置で測ったゾルゲルの NiTiO3、
        3〜5 相: 動かすと Rwp は 0.03〜0.07 ポイント下がるだけで、U_iso が 15 個負になり、
        重量分率が人の解析から平均 2.7 ポイント離れる。docs/validation/analogue_start.md 7 節)。
        人はこういうデータでは構造を固定する。

        見るもの(`_undetermined_structure_parameters`)。

        - 量の少ない相の格子定数: 標準不確かさが長さの STRUCTURE_CHECK_CELL_ESD を超えるか、
          出発の値から STRUCTURE_CHECK_CELL_DRIFT 以上動いた相。
        - 原子座標: 標準不確かさが STRUCTURE_CHECK_POSITION_ESD(0.05 Å)を超える成分のある
          サイト。
        - 変位パラメータ: 標準不確かさが STRUCTURE_CHECK_U_ESD(0.005 Å²)を超えたサイト
          (普通の値は 0.003〜0.02 Å² なので、それと同じ大きさの標準不確かさは「分からない」と
          同じ)と、値が STRUCTURE_CHECK_U_MAX(0.15 Å²)を超えたサイト。

        大きすぎる変位パラメータは、標準不確かさが小さくても戻す。そのサイトの散乱を消して、
        モデルに無い効果(選択配向、足りない相、占有率の違い)を吸っている値で、動かしたままに
        すると Rwp は下がるが、ほかの結果が壊れる(選択配向のある石膏を含む混合物: 石膏の
        U11 = 0.25 ± 0.02 Å² などを残すと Rwp は 21.4 → 14.4% に下がるが、相の割合が
        23 ± 17 wt% のように決まらなくなる。戻せば ± 0.4〜0.6 wt%)。戻すと Rwp は上がる。
        それは合わなさを吸っていた値を外したからで、ログでそう説明する。「戻して Rwp が
        悪くなるなら戻さない」という歯止めは、同じデータで逆効果だったので入れていない
        (docs/validation/open_data_checks.md)。

        値が負かどうかは見ない。標準不確かさが小さいのに少し負の変位パラメータは、吸収・
        表面粗さのような、角度に対してなめらかな強度の誤差を吸っている。この場合は動かした
        ままの方がほかのパラメータを偏らせない(5 K の Rb2ReCl6: Re の U_iso =
        −0.0018 ± 0.0004 Å² を戻すと Rwp 11.05 → 11.46%)。そちらは結果の注意と報告
        (`Project.diagnostics`、`Project.reach_report`)が「あり得ない値」として知らせる。

        戻す先はこの実行の開始時の値(CIF の値)。変位パラメータが 0 以下で始まっていたとき
        (CIF に書かれていない)は STRUCTURE_CHECK_U_DEFAULT を入れる。戻したものは固定して、
        残りを精密化し直す。何も戻さなければ何も変えない。
        """
        res: FitResult | None = None
        reverted = False
        project.undetermined = {}
        free = project.params.free()
        if free and all(q.esd is None for q in free):
            # 直前の試行が採られずに値を戻すと、標準不確かさも消える(座標と変位パラメータを
            # 動かさない手順では、点検の前に精密化の段階が無い)。標準不確かさが無いままでは
            # 何も戻せないので、先に今の変数で精密化する
            res = project.refine(
                max_cycles=step.max_cycles,
                progress=iteration_progress,
                le_bail_cycles=3 if _has_le_bail(project) else 0,
            )
        before = project.rfactors()["total"].rwp
        for _attempt in range(STRUCTURE_CHECK_PASSES):
            # 決まらないものを固定して精密化し直すと、残したものの標準不確かさが変わる
            # (NiTiO3 の Ni: 0.0098 → 0.0129 Å²)。戻すものが無くなるまで見直す
            found = self._undetermined_structure_parameters(project)
            if not found.revert:
                break
            reverted = True
            project.undetermined.update(found.esds)
            project.restore(found.revert)
            project.fix(*found.revert)
            if found.untie:
                # あとから足した共通化だけを解く(対称性で決まる拘束は残る)。混合サイトの
                # 2 つ目以降の種はモデルの拘束で先頭の種に従うので、解くものが無いことがある
                loosened = project.drop_added_constraints(found.untie)
                if loosened:
                    project.restore({name: found.untie[name] for name in loosened})
                    project.fix(*loosened)
            if found.restart:
                project.restore(found.restart)
            if project.params.free():
                snapshot = project.snapshot()
                try:
                    res = project.refine(
                        max_cycles=step.max_cycles,
                        progress=iteration_progress,
                        le_bail_cycles=3 if _has_le_bail(project) else 0,
                    )
                except (PatternSizeError, ValueError, np.linalg.LinAlgError) as exc:
                    # 戻したあとの精密化で格子定数や幅が発散した。発散した値を残さず、戻して
                    # 固定した状態のまま次の段階へ進む
                    project.restore(snapshot)
                    for line in found.lines:
                        self._log(project, step, line)
                    self._log(
                        project,
                        step,
                        tr(
                            "戻したあとの精密化でパラメータが発散したので、戻して固定した値の"
                            "まま進めます。{error}",
                            error=exc,
                        ),
                    )
                    break
                if self.guard_widths:
                    res = self._guard_widths(
                        project, step, snapshot, res, iteration_progress, final=False
                    )
            for line in found.lines:
                self._log(project, step, line)
            if res is None:
                break
        if not reverted:
            tails = ("x", "y", "z", "uiso", "u11", "u22", "u33", "u12", "u13", "u23")
            moved = any(
                q.is_free
                and q.name.count(":") == 2
                and q.name.split(":")[0] in project.phases
                and q.name.rsplit(":", 1)[1] in tails
                for q in project.params
            )
            self._log(
                project,
                step,
                tr("動かした原子座標と変位パラメータは、このデータで決まっています")
                if moved
                else tr("原子座標と変位パラメータは動かしていないので、戻すものはありません"),
            )
            return None
        after = project.rfactors()["total"].rwp
        if after > before * (1.0 + STRUCTURE_CHECK_RWP_NOTE):
            self._log(
                project,
                step,
                tr(
                    "戻して固定すると、合い方は悪くなりました(Rwp {before:.2f}% → {after:.2f}%)。"
                    "戻した値が、モデルに無い効果(選択配向、足りない相、占有率の違いなど)を"
                    "吸っていたためです。その値を動かして Rwp を下げても、結果としては"
                    "読めません。残差の注意を見て、モデルに足りないものを探してください",
                    before=100 * before,
                    after=100 * after,
                ),
            )
        self._log(project, step, str(project.rfactors()["total"]))
        return res

    def _undetermined_cells(self, project: Project) -> _Undetermined:
        """格子定数のうち、このデータで決まっていないもの(戻すパラメータと、ログに出す文)。

        見るのは 3 通り。

        - 量の少ない相(重量分率が STRUCTURE_CHECK_MINOR_FRACTION 未満)で、格子定数の標準
          不確かさが長さの STRUCTURE_CHECK_CELL_ESD を超えるか、出発の値から
          STRUCTURE_CHECK_CELL_DRIFT 以上動いたもの。
        - 重量分率が標準不確かさの STRUCTURE_CHECK_FRACTION_SIGMA 倍に満たない相で、同じ条件の
          もの。微量の相の格子定数が流れて隣の相のピークを拾うと、その相の割合は 5 wt% を超えて
          「量の少ない相」でなくなるが、標準不確かさも大きいままになる(コランダム 1.15 wt% の
          混合物、最大 100 カウント・刻み 0.32°: 格子定数が a +13.7%、c −18.0% 動いて
          23.8 ± 21.1 wt%。docs/validation/rowles_qpa.md)。
        - 相の量にかかわらず、出発の値から STRUCTURE_CHECK_CELL_RUNAWAY 以上動いたもの。
          実際の試料の格子定数は、出発の構造からここまで離れない(格子定数の走査も ±3% まで)。
          別の相のピークに合ってしまった印で、標準不確かさが小さくても戻す(同じ試料、刻み
          0.25°: a −6.1% で 44.8 ± 9.8 wt%)。
        """
        found = _Undetermined()
        fraction: dict[str, float] = {}
        spread: dict[str, float] = {}
        sure: dict[str, bool] = {}
        for i in range(len(project.histograms)):
            shares = project.phase_fractions(i)
            if len(shares) > 1:
                for pname, (w, e) in shares.items():
                    if w >= fraction.get(pname, 0.0):
                        fraction[pname] = w
                        spread[pname] = e or 0.0
                    # 標準不確かさが無い(まだ精密化していない)ときは、決まっているものとして扱う
                    enough = e is None or w >= STRUCTURE_CHECK_FRACTION_SIGMA * e
                    sure[pname] = sure.get(pname, False) or enough
        # いちばん多い相は「有るとは言い切れない」の対象にしない。1 つの相の格子定数が流れて隣の相の
        # ピークに重なると、スケールどうしが強く相関して、主な相の割合の標準不確かさまで大きくなる
        # (蛍石 95 wt% の混合物で 90.5 ± 75.6 wt%)。主な相の格子定数は決まっている
        largest = max(fraction, key=lambda k: fraction[k], default=None)
        cells: dict[str, tuple[float, float]] = {}
        for pname in project.phases:
            free_cell = [
                q
                for q in (
                    project.params[k]
                    for k in (f"{pname}:cell:{a}" for a in "abc")
                    if k in project.params
                )
                if q.is_free and q.value
            ]
            if not free_cell:
                continue
            wide = max((q.esd or 0.0) / abs(q.value) for q in free_cell)
            moved = max(
                (
                    abs(q.value / self._run_start[q.name] - 1.0)
                    for q in free_cell
                    if self._run_start.get(q.name)
                ),
                default=0.0,
            )
            cells[pname] = (wide, moved)
        # 流れた相があるうちは、ほかの相の割合の標準不確かさは当てにならない。流れた相を戻して
        # 精密化し直してから(`_structure_check` の次の回で)見る
        any_runaway = any(moved > STRUCTURE_CHECK_CELL_RUNAWAY for _w, moved in cells.values())
        if any_runaway:
            # 流れた相は隣の相のピークを肩代わりしていたので、ほかの相の格子定数とピーク位置の
            # 補正も、それに合わせてずれている。流れた相だけを戻すと、ほかがずれた所から
            # 合わせ直せないことがある(蛍石 95 wt% の混合物で Rwp 36 → 55%)。ほかの相の
            # 格子定数(走査が選んだ初期値)とピーク位置の補正も出発の値に戻し、こちらは
            # 固定せずに動かし直す
            for pname, (_wide, moved) in cells.items():
                if moved > STRUCTURE_CHECK_CELL_RUNAWAY:
                    continue
                for q in project.params:
                    if q.is_free and q.name.startswith(f"{pname}:cell:"):
                        start = self._scan_start.get(q.name, self._run_start.get(q.name, q.value))
                        found.restart[q.name] = start
            for q in project.params:
                if q.is_free and q.name in self._position_start:
                    found.restart[q.name] = self._position_start[q.name]
        for pname, (wide, moved) in cells.items():
            minor = fraction.get(pname, 1.0) < STRUCTURE_CHECK_MINOR_FRACTION
            unsure = not sure.get(pname, True) and pname != largest and not any_runaway
            loose = wide > STRUCTURE_CHECK_CELL_ESD or moved > STRUCTURE_CHECK_CELL_DRIFT
            runaway = moved > STRUCTURE_CHECK_CELL_RUNAWAY
            if not (runaway or ((minor or unsure) and loose)):
                continue
            for q in project.params:
                if q.is_free and q.name.startswith(f"{pname}:cell:"):
                    found.revert[q.name] = self._run_start.get(q.name, q.value)
                    found.esds[q.name] = (q.esd or 0.0) / abs(q.value) if q.value else 0.0
            if runaway and not (minor and loose):
                found.lines.append(
                    tr(
                        "相 {phase} の格子定数が出発の値から {moved:.2g}% 動きました。実際の試料の"
                        "格子定数は、出発の構造からここまで離れません。別の相のピークに合って"
                        "しまったとみなして、出発の値に戻して固定しました",
                        phase=pname,
                        moved=100 * moved,
                    )
                )
            elif minor:
                found.lines.append(
                    tr(
                        "相 {phase}(約 {percent:.1f} wt%)の格子定数は、このデータでは"
                        "決まりません(標準不確かさが長さの {esd:.2g}%、出発の値からの動きが "
                        "{moved:.2g}%)。出発の値に戻して固定しました",
                        phase=pname,
                        percent=100 * fraction[pname],
                        esd=100 * wide,
                        moved=100 * moved,
                    )
                )
            else:
                found.lines.append(
                    tr(
                        "相 {phase} の割合({percent:.1f} ± {spread:.1f} wt%)は、標準不確かさの "
                        "{sigma:g} 倍に満たず、有るとは言い切れない大きさです。こういう相の"
                        "格子定数は決まりません(標準不確かさが長さの {esd:.2g}%、出発の値からの"
                        "動きが {moved:.2g}%)。出発の値に戻して固定しました",
                        phase=pname,
                        percent=100 * fraction[pname],
                        spread=100 * spread[pname],
                        sigma=STRUCTURE_CHECK_FRACTION_SIGMA,
                        esd=100 * wide,
                        moved=100 * moved,
                    )
                )
        # 戻して固定するものは、動かし直す側から外す。両方に入っていると、戻したあとで走査の
        # 選んだ値に上書きされ、「出発の値に戻して固定しました」と言いながら別の値で固定される
        # (流れた相と、量の少ない相が同じ回に見つかったとき)
        for name in found.revert:
            found.restart.pop(name, None)
        return found

    def _undetermined_structure_parameters(self, project: Project) -> _Undetermined:
        """`_structure_check` の 1 回分: 戻すパラメータと、ログに出す文。"""
        adp_tails = ("uiso", "u11", "u22", "u33", "u12", "u13", "u23")
        diagonal = ("uiso", "u11", "u22", "u33")
        sep = tr("、")
        found = self._undetermined_cells(project)
        # 行列が特異な方向に入っている変数と、データに感度の無い変数。最小二乗は特異な方向を
        # 捨てて解くので、標準不確かさは小さく(感度が無ければ 0 に)出るが、値はデータから
        # 決まっていない(範囲内の反射が 1 本だけのルチル: O の x = 0.3706 ± 0.0006、本当の値は
        # 0.305)。標準不確かさの基準では拾えないので、別に見る
        unresolved: set[str] = set()
        if project.last_fit is not None:
            unresolved.update(project.last_fit.insensitive)
            for group in project.last_fit.degenerate:
                unresolved.update(group)

        def u_start(q: Parameter) -> float:
            start = self._run_start.get(q.name, q.value)
            if q.name.rsplit(":", 1)[1] in diagonal and start <= 0.0:
                return STRUCTURE_CHECK_U_DEFAULT
            return start

        for pname, phase in project.phases.items():
            lat = phase.structure.lattice
            length = {"x": lat.a, "y": lat.b, "z": lat.c}
            by_site: dict[str, list[Parameter]] = {}
            for q in project.params:
                parts = q.name.split(":")
                if q.is_free and len(parts) == 3 and parts[0] == pname:
                    by_site.setdefault(parts[1], []).append(q)
            bad_u: list[str] = []
            big_u: list[str] = []
            bad_c: list[str] = []
            mixed_u: list[str] = []
            mixed_c: list[str] = []
            for site, params in by_site.items():
                site_adps = [q for q in params if q.name.rsplit(":", 1)[1] in adp_tails]
                main = [q for q in site_adps if q.name.rsplit(":", 1)[1] in diagonal]
                loose = max(main, key=lambda q: q.esd or 0.0, default=None)
                large = max(main, key=lambda q: q.value, default=None)
                is_loose = loose is not None and (loose.esd or 0.0) > STRUCTURE_CHECK_U_ESD
                is_large = large is not None and large.value > STRUCTURE_CHECK_U_MAX
                is_mixed = any(q.name in unresolved for q in site_adps)
                if is_loose or is_large or is_mixed:
                    for q in site_adps:
                        found.revert[q.name] = u_start(q)
                        found.esds[q.name] = q.esd or 0.0
                        # このサイトに合わせて共通にしてある変位パラメータ(軽い原子)は、共通を
                        # 解いて、それぞれの出発の値に戻す。共通のままだと、主のサイトの値にそろう。
                        # 解くのは手順が付けた拘束だけ(利用者が付けた拘束は、主に従ったまま残す)
                        for dep in project.params:
                            if (
                                dep.tie is not None
                                and q.name in dep.tie.masters
                                and dep.name.endswith(":uiso")
                            ):
                                if dep.tie.auto:
                                    found.untie[dep.name] = u_start(dep)
                                found.esds[dep.name] = q.esd or 0.0
                    if is_loose or is_large:
                        shown = loose if is_loose else large
                        assert shown is not None
                        tail = shown.name.rsplit(":", 1)[1]
                        text = f"{site} {tail} = {shown.value:.4f} ± {shown.esd or 0.0:.4f}"
                        (bad_u if is_loose else big_u).append(text)
                    else:
                        mixed_u.append(site)
                coords = [q for q in params if q.name.rsplit(":", 1)[1] in length]
                wide_c = [
                    (esd_c, q.name.rsplit(":", 1)[1])
                    for q in coords
                    if (esd_c := (q.esd or 0.0) * length[q.name.rsplit(":", 1)[1]])
                    > STRUCTURE_CHECK_POSITION_ESD
                ]
                if wide_c or any(q.name in unresolved for q in coords):
                    for q in coords:
                        axis_len = length[q.name.rsplit(":", 1)[1]]
                        found.revert[q.name] = self._run_start.get(q.name, q.value)
                        found.esds[q.name] = (q.esd or 0.0) * axis_len
                    if wide_c:
                        esd_c, axis = max(wide_c)
                        bad_c.append(f"{site} {axis} ± {esd_c:.2f} Å")
                    else:
                        mixed_c.append(site)
            for title, sites in ((tr("原子座標"), mixed_c), (tr("変位パラメータ"), mixed_u)):
                if sites:
                    found.lines.append(
                        tr(
                            "相 {phase} の{title}のうち、ほかの値との組み合わせでしか決まらない"
                            "もの({sites})を出発の値に戻して固定しました(行列が特異で、標準"
                            "不確かさは小さく出ますが、値はこのデータから決まっていません)",
                            phase=pname,
                            title=title,
                            sites=sep.join(sites[:6]),
                        )
                    )
            if bad_u:
                found.lines.append(
                    tr(
                        "相 {phase} の変位パラメータのうち、このデータで決まらないもの"
                        "({examples})を出発の値に戻して固定しました",
                        phase=pname,
                        examples=sep.join(bad_u[:4]),
                    )
                )
            if big_u:
                found.lines.append(
                    tr(
                        "相 {phase} の変位パラメータのうち、大きすぎる値になったもの"
                        "({examples})を出発の値に戻して固定しました。そのサイトの散乱を消して、"
                        "モデルに無い効果を吸っている値です",
                        phase=pname,
                        examples=sep.join(big_u[:4]),
                    )
                )
            if bad_c:
                found.lines.append(
                    tr(
                        "相 {phase} の原子座標のうち、このデータで決まらないもの"
                        "(標準不確かさ: {examples})を出発の値に戻して固定しました",
                        phase=pname,
                        examples=sep.join(bad_c[:4]),
                    )
                )
        return found

    def _hump_trial(
        self,
        project: Project,
        step: Step,
        iteration_progress: Callable[[int, float], None] | None,
    ) -> FitResult | None:
        """残差に残った広いこぶ(ガラスキャピラリ・非晶質成分)を背景のハンプにして合うか試す。

        各ヒストグラムの残差を `find_residual_features` で点検し、幅が代表のピーク幅の 4 倍を
        超える山(高さが正味の最大強度の HUMP_MIN_FRACTION 以上、1 ヒストグラムに 3 つまで)を
        ガウスのハンプとして背景に足し、背景・スケールと一緒に精密化する。Rwp が HUMP_GAIN
        (0.5 ポイント)以上下がれば採用して以後の段階でもハンプを動かし、そうでなければ外して
        値を戻す。Chebyshev の項数を増やしても広いこぶは吸えるが、ピークの裾まで吸い始める
        (PbSO4 に幅 12° のこぶを合成した試験: 12 項 Rwp 28% → ハンプ 8%、20 項 11%)。

        足したハンプの幅には下限(代表のピーク幅の HUMP_MIN_WIDTH_FACTOR 倍)を付ける。下限まで
        縮んだハンプは、非晶質のこぶではなく Bragg ピークの合わなさ(プロファイル、強度)を
        吸おうとしているので外して、残りの候補でやり直す(残りが無くなるか、縮むものが無くなる
        まで)。下限が無いと、ピークの上に幅 0.1° のハンプが乗って
        Rwp だけ良くなり、次の段階でスケールや U_iso を壊す(Kα1 だけの合成 Ni を Kα1 + Kα2 の
        モデルで合わせた例: 中心 44.49°、幅 0.12°、高さ 19000 の「ハンプ」と U_iso = −0.006。
        レビュー 2026-12-12 GM)。
        """
        state = _ModelState.capture(project)
        rwp0 = project.rfactors()["total"].rwp
        sep = tr("、")  # 列挙の区切り(英語では ", ")
        #: 候補: (ヒストグラム, 中心, 幅, 高さ, 幅の下限, ログ用の説明)
        cands: list[tuple[int, float, float, float, float, str]] = []
        for i in range(len(project.histograms)):
            feats = find_residual_features(project, i, hump_min_fraction=HUMP_MIN_FRACTION)
            for hm in feats.humps[:HUMP_MAX_PER_HISTOGRAM]:
                note = tr(
                    "h{hist}: {center:.1f}{unit} を中心に幅 {fwhm:.1f}{unit}"
                    "(高さは最大ピークの {height:.0f}%)",
                    hist=i,
                    center=hm.center,
                    unit=feats.unit,
                    fwhm=hm.fwhm,
                    height=100 * hm.height / feats.net_max,
                )
                lower = HUMP_MIN_WIDTH_FACTOR * feats.fwhm
                cands.append((i, hm.center, hm.fwhm, hm.height, lower, note))
        if not cands:
            self._log(project, step, tr("残差に広いこぶは無いので飛ばします"))
            return None
        res: FitResult | None = None
        rwp1 = float("inf")
        failure: Exception | None = None
        narrow: list[str] = []
        try:
            # やり直すたびに候補が 1 つ以上減るので、候補の数より多くは回らない
            while cands:
                fwhm_names: list[tuple[str, float]] = []
                for i, center, fwhm, height, lower, _note in cands:
                    project.add_hump(i, center, max(fwhm, lower), height)
                    name = f"h{i}:hump{len(project.histograms[i].humps) - 1}:fwhm"
                    fwhm_names.append((name, lower))
                for name, lower in fwhm_names:
                    # add_hump のたびにパラメータを作り直すので、下限は全部足してから付ける
                    project.params[name].limit(lower=lower)
                names = [
                    q.name for q in project.params.select("h*:hump*:*", "h*:bkg:*", "h*:*:scale")
                ]
                project.vary(*names)
                try:
                    res = project.refine(
                        max_cycles=step.max_cycles,
                        progress=iteration_progress,
                        le_bail_cycles=3 if _has_le_bail(project) else 0,
                    )
                    rwp1 = project.rfactors()["total"].rwp
                except (PatternSizeError, ValueError, np.linalg.LinAlgError) as exc:
                    res, failure = None, exc
                    break
                stuck = [
                    k
                    for k, (name, _lower) in enumerate(fwhm_names)
                    # 実際の下限(limit と既定の 0.1 の大きい方)まで縮んだか
                    if project.params[name].value <= 1.02 * project.params[name].min
                ]
                if not stuck:
                    break
                # 幅が下限まで縮んだ候補を外して、残りでやり直す
                narrow.extend(cands[k][5] for k in stuck)
                cands = [c for k, c in enumerate(cands) if k not in stuck]
                state.restore(project)
                res = None
        except BaseException:
            # 中止など。試しに足したハンプを残さない
            state.restore(project)
            raise
        if narrow:
            self._log(
                project,
                step,
                tr(
                    "残差のこぶ({humps})はハンプにすると幅がピーク幅の {factor:g} 倍まで縮みます。"
                    "非晶質のこぶではなく Bragg ピークの合わなさ(プロファイル、強度、第二相)"
                    "とみて、ハンプにはしません",
                    humps=sep.join(narrow),
                    factor=HUMP_MIN_WIDTH_FACTOR,
                ),
            )
        if res is not None and rwp0 - rwp1 >= HUMP_GAIN:
            self._log(
                project,
                step,
                tr(
                    "残差の広いこぶを背景のガウスのハンプにしました({humps}。"
                    "Rwp {before:.2f}% → {after:.2f}%)。非晶質成分(ガラスキャピラリなど)の"
                    "可能性があります。第二相の広いピークなら、その相の CIF を足してください。"
                    "パラメータは h*:hump*:center|fwhm|height です",
                    humps=sep.join(c[5] for c in cands),
                    before=100 * rwp0,
                    after=100 * rwp1,
                ),
            )
            self._hump_adopted = True
            return res
        state.restore(project)
        if failure is not None:
            self._log(
                project,
                step,
                tr(
                    "こぶをハンプにする試行でエラー({error})。ハンプ無しのまま進めます",
                    error=failure,
                ),
            )
        elif cands:
            self._log(
                project,
                step,
                tr(
                    "残差のこぶ({humps})を背景のハンプにしても良くなりません"
                    "(Rwp {before:.2f}% → {after:.2f}%)。ハンプ無しのまま進めます",
                    humps=sep.join(c[5] for c in cands),
                    before=100 * rwp0,
                    after=100 * rwp1,
                ),
            )
        return None

    def _position_trial(
        self,
        project: Project,
        step: Step,
        iteration_progress: Callable[[int, float], None] | None,
    ) -> FitResult | None:
        """ピーク位置の補正を「ゼロ点のみ / 試料変位のみ / 両方」で試し、χ² で選んで採る。

        平板(Bragg-Brentano)の主な系統誤差は試料高さのずれ(Δ2θ ∝ cos θ)で、ゼロ点(定数)
        だけを動かすと格子定数がそのずれを吸う(CeO2 の合成データで高さ 0.15 mm のずれ → a が
        −213 ppm、esd の 575 倍。χ² は 1.27 で気付けない)。逆にゼロ点のずれを変位で吸わせても
        同じ程度ずれる(ゼロ点 0.05° → −140 ppm)ので、どちらか一方を決め打ちせず、今の自由
        パラメータ(格子定数・幅・背景・スケール)のまま同じ値から 3 通り精密化して選ぶ:

        - 変数の数が同じ候補(平板のゼロ点と高さずれ)は χ² の小さい方
        - 変数が多い候補(両方、キャピラリの x, y ずれ)は、χ² の相対改善が F 検定の閾値
          POSITION_F_CRIT × (増えた変数の数) / 自由度 以上のときだけ採る(Hamilton の R 因子比
          検定と同じ。差が小さければ単純な方)

        ピーク幅が合う前(格子定数の段階)は幅のずれが χ² を支配して候補の差が埋もれるので、
        Kα2 の試行と同じく幅の段階の後に置く。候補で動かさない補正はレシピ開始時の値
        (校正済みのゼロ点など)に戻す。「両方」が勝っても、ゼロ点と変位の相関が |ρ| ≥ 0.95 なら
        区別できていない(採ると格子定数が流れる)ので採らず、単独の補正の良い方にする。候補は
        ヒストグラムの種類で絞る(`_shift_matches_geometry`: 平板は高さずれ、Debye-Scherrer は
        x, y ずれ、TOF はゼロ点)。試す候補が 1 つしか無ければ(TOF だけ、など)何もしない。

        出典: W. C. Hamilton, Acta Cryst. 18, 502-510 (1965)(R 因子比の有意性検定)
        """
        cell: list[str] = []
        pos: list[Parameter] = []
        for pat in step.patterns:
            for p in project.params.select(pat):
                if ":cell:" in pat:
                    if p.name not in cell:
                        cell.append(p.name)
                elif p not in pos:
                    pos.append(p)
        all_pos = [p.name for p in pos]
        zero = [p.name for p in pos if p.name.endswith(":inst:zero")]
        disp = [p.name for p in pos if _shift_matches_geometry(project, p)]
        both = zero + [n for n in disp if n not in zero]
        candidates: list[tuple[str, list[str]]] = []
        seen: list[frozenset[str]] = []
        # ラベルはログに出すだけなので、表示の言語で持つ
        for label, names in (
            (tr("ゼロ点のみ"), zero),
            (tr("試料変位のみ"), disp),
            (tr("両方"), both),
        ):
            key = frozenset(names)
            if names and key not in seen:
                seen.append(key)
                candidates.append((label, names))
        if len(candidates) <= 1:
            # 試す候補が無い(TOF だけ、位置のパラメータが無い)。前の段階で動かした補正のまま進む
            self._log(project, step, tr("試す候補が無い(ゼロ点だけ)ので飛ばします"))
            return None
        state = _ModelState.capture(project)
        if cell:
            project.vary(*cell)
        start = project.snapshot()
        tables0 = _copy_f2_tables(project)
        initial = {n: self._position_start.get(n, start[n]) for n in all_pos}
        try:
            tried, last_exc = self._try_positions(
                project, step, candidates, all_pos, start, tables0, initial, iteration_progress
            )
        except BaseException:
            # 中止など。候補の途中の値と vary を残さず、試行の前に戻す
            state.restore(project)
            raise
        if not tried:
            state.restore(project)
            assert last_exc is not None
            raise last_exc
        best = tried[0]
        for c in tried[1:]:
            extra = len(c.names) - len(best.names)
            if extra <= 0:
                if c.chi2 < best.chi2:
                    best = c
                continue
            # Hamilton の比検定は自由度で割る前の Σw(y_o − y_c)² で比べる(換算 χ² で比べると
            # 変数の少ない側の自由度が大きい分だけ閾値が厳しくなる。GLM レビュー 2026-10-17 #1)
            gain = (best.ssq - c.ssq) / max(c.ssq, 1e-300)
            if gain >= POSITION_F_CRIT * extra / c.dof:
                best = c
        # 「両方」が比検定で勝っても、同じヒストグラムのゼロ点と試料変位の相関が強すぎれば
        # (|ρ| ≥ 0.95)2 つは区別できていない。そのまま採ると、プロファイルの僅かな合わなさを
        # 相関の方向(ゼロ点・変位・格子定数の組み合わせ)で吸って格子定数が流れる。Rwp は少し
        # 良くなるので気付けない(付属の PbSO4 実験室データ、10〜160°: a が −610 ppm、ゼロ点
        # −0.30°、変位 −0.43 mm、ρ = +1.000。10〜60° では −0.24%。レビュー 2026-12-12 RA-1)。
        # 以前は採った上で注意を出すだけだった。相関の問題が無い候補のうち良い方に落とす
        degenerate = position_correlations(best.fit)
        if degenerate:
            singles = [
                t
                for t in tried
                if t is not best
                and not position_correlations(t.fit)
                and not displacement_cell_correlations(t.fit)
            ]
            if singles:
                fallback = min(singles, key=lambda t: t.chi2)
                z, d, rho = degenerate[0]
                self._log(
                    project,
                    step,
                    tr(
                        "{best} は χ² が最小(χ² = {chi2:.4f})ですが、"
                        "{zero} と {displacement} の相関が {rho:+.3f} で、このデータでは 2 つを"
                        "区別できません。両方を動かすと格子定数がその相関の方向に流れるので、"
                        "{fallback}(χ² = {fallback_chi2:.4f})を採ります",
                        best=best.label,
                        chi2=best.chi2,
                        zero=z,
                        displacement=d,
                        rho=rho,
                        fallback=fallback.label,
                        fallback_chi2=fallback.chi2,
                    ),
                )
                best = fallback
        # 試料変位が格子定数と区別できない候補も採らない(キャピラリで 2θ の範囲が低角に寄った
        # データ。`displacement_cell_correlations`)。χ² は少し良くなるが、変位が数 mm、
        # 格子定数が 1% 以上流れる
        stuck = displacement_cell_correlations(best.fit)
        if stuck:
            clean = [
                t
                for t in tried
                if t is not best
                and not position_correlations(t.fit)
                and not displacement_cell_correlations(t.fit)
            ]
            if clean:
                # 残った候補では、変数の少ない方を先に採る(差が小さければ単純な方、の原則)
                fallback = min(clean, key=lambda t: (len(t.names), t.chi2))
                disp_name, cell_name, rho = stuck[0]
                self._log(
                    project,
                    step,
                    tr(
                        "{best} は χ² が最小(χ² = {chi2:.4f})ですが、{displacement} と {cell} の"
                        "相関が {rho:+.3f} で、このデータでは試料変位と格子定数を区別できません。"
                        "採ると格子定数が流れるので、{fallback}(χ² = {fallback_chi2:.4f})を"
                        "採ります",
                        best=best.label,
                        chi2=best.chi2,
                        displacement=disp_name,
                        cell=cell_name,
                        rho=rho,
                        fallback=fallback.label,
                        fallback_chi2=fallback.chi2,
                    ),
                )
                best = fallback
        _restore_trial_state(project, best.values, best.tables)
        for n in all_pos:
            project.fix(n)
        project.vary(*best.names)
        project.params.set_esd(best.fit.esd, best.fit.covariance)
        project.last_fit = best.fit
        shown = tr("、").join(
            tr(
                "{label} χ² = {chi2:.4f}(Rwp {rwp:.2f}%{flag})",
                label=t.label,
                chi2=t.chi2,
                rwp=100 * t.rwp,
                flag=tr("、未収束") if not t.fit.success else "",
            )
            for t in tried
        )
        self._log(
            project,
            step,
            tr(
                "ピーク位置の補正は {label}({names})を採用。"
                "候補: {candidates}。差が小さいときは変数の少ない方を採ります",
                label=best.label,
                names=", ".join(best.names),
                candidates=shown,
            ),
        )
        for z, d, rho in position_correlations(best.fit):
            self._log(
                project,
                step,
                tr(
                    "{zero} と {displacement} の相関が {rho:+.3f} と強く、2θ 範囲が狭いか"
                    "反射が少ないので両方は区別できていません。格子定数の絶対値が要るなら、"
                    "どちらかを標準試料で校正した値に固定してください",
                    zero=z,
                    displacement=d,
                    rho=rho,
                ),
            )
        return best.fit

    def _try_positions(
        self,
        project: Project,
        step: Step,
        candidates: list[tuple[str, list[str]]],
        all_pos: list[str],
        start: dict[str, float],
        tables0: dict[str, dict[int, dict[tuple[int, int, int], float]]],
        initial: dict[str, float],
        iteration_progress: Callable[[int, float], None] | None,
    ) -> tuple[list[_PositionTrial], Exception | None]:
        """位置の補正の候補を、同じ値から 1 つずつ精密化する(`_position_trial` の本体)。"""
        lb_cycles = 3 if _has_le_bail(project) else 0
        tried: list[_PositionTrial] = []
        last_exc: Exception | None = None
        for label, names in candidates:
            _restore_trial_state(project, start, tables0)
            # 動かさない補正は開始時の値(校正済みのゼロ点、0 の変位)に戻し、動かす補正は今の
            # ピーク位置を最もよく再現する値から始める(前の段階でゼロ点が吸ったずれを変位に
            # 引き継ぐ。0 から始めると幅の合った鋭いピークでは別の谷に落ちることがある)
            project.restore({n: initial[n] for n in all_pos if n not in names})
            project.restore(_equivalent_position_start(project, names, initial, start))
            for n in all_pos:
                project.fix(n)
            project.vary(*names)
            try:
                res = project.refine(
                    max_cycles=step.max_cycles,
                    progress=iteration_progress,
                    le_bail_cycles=lb_cycles,
                )
                for _again in range(POSITION_TRIAL_CONTINUE):
                    # 候補の比較は収束した χ² で行う。上限で止まったら続きから回す(回数は有限)
                    if not res.hit_evaluation_limit:
                        break
                    res = project.refine(
                        max_cycles=step.max_cycles,
                        progress=iteration_progress,
                        le_bail_cycles=lb_cycles,
                    )
            except (PatternSizeError, ValueError, np.linalg.LinAlgError) as exc:
                self._log(
                    project, step, tr("{label}の試行でエラー({error})", label=label, error=exc)
                )
                last_exc = exc
                continue
            rf = project.rfactors()["total"]
            dof = max(rf.n_points - rf.n_params, 1)
            tried.append(
                _PositionTrial(
                    label=label,
                    names=list(names),
                    fit=res,
                    chi2=rf.chi2,
                    rwp=rf.rwp,
                    ssq=rf.chi2 * dof,
                    dof=dof,
                    values=project.snapshot(),
                    tables=_copy_f2_tables(project),
                )
            )
        return tried, last_exc


def _gauss_floor(project: Project, hist: int) -> float:
    """W を下限に固定するときの値の候補: データの刻みの 2 倍の FWHM の二乗。

    固定の (0.01°)² は放射光の高分解能データ(FWHM 0.006°、刻み 0.001°)では分解能より太く、
    ピークに幅を合わせられなかった(レビュー 2026-12-12 RA-5)。呼び出し側で (0.01°)² と
    小さい方を取る。
    """
    x = project.histograms[hist].data.x
    step = float(np.median(np.diff(x))) if len(x) > 1 else 0.01
    return (2.0 * max(step, 1e-6)) ** 2


def _gaussless_uv(
    project: Project, hist: int, w: float, is_free: Callable[[str], bool]
) -> dict[str, float]:
    """W を値 w に固定したとき、固定されている U, V のままではガウス幅が負になるなら、U, V を 0 に
    する(名前 → 0.0 を返す。負にならなければ空)。

    動いている U, V、対称性や拘束で決まる U, V には触らない(動いているものは番人が先に固定する)。
    """
    h = project.histograms[hist]
    names = [f"h{hist}:inst:{k}" for k in ("u", "v")]
    fixed = [
        n
        for n in names
        if n in project.params
        and not is_free(n)
        and not project.params[n].locked
        and project.params[n].tie is None
    ]
    m = h.mask()
    if not fixed or len(fixed) < len([n for n in names if n in project.params]) or not m.any():
        return {}
    u, v = (project.params[n].value for n in names)
    t = np.tan(np.radians(0.5 * h.data.x[m]))
    if float(np.min(u * t * t + v * t)) + w >= 0.0:
        return {}
    return dict.fromkeys(fixed, 0.0)


def _smooth3(y: FloatArray) -> FloatArray:
    """3 点の移動平均(雑音で半値の位置を早く見つけてしまわないように)。"""
    if len(y) < 3:
        return np.asarray(y, dtype=np.float64)
    return np.asarray(np.convolve(np.pad(y, 1, mode="edge"), np.ones(3) / 3.0, mode="valid"))


#: 見かけの幅を測るとき、山の高さを頂点から左右この範囲 [2θ deg] の中の最小から測る。
#: 回折ピークより広く、非晶質のこぶ(数度)より狭い
WIDTH_START_WINDOW_DEG = 1.0


def _apparent_fwhm(x: FloatArray, y: FloatArray) -> float | None:
    """いちばん目立つ山の見かけの半値全幅。測れなければ None。

    山の高さは、頂点から左右 WIDTH_START_WINDOW_DEG の範囲の最小(左右の高い方)から測る(まわりからの
    突出)。パターン全体の底から測ると、非晶質のこぶ(ガラスの試料板など)が最強ピークの半分より
    高いデータで、こぶの幅(数度)を測ってしまう(標準手順が U, V, W を数百倍にして合わないまま
    終わった)。こぶはこの範囲では数 % しか突出しないので、こぶの上や外の鋭い山が選ばれる。
    """
    ya = np.asarray(y, dtype=np.float64)
    n = len(ya)
    if n < 8:
        return None
    step = float(np.median(np.abs(np.diff(x))))
    w = min(max(round(WIDTH_START_WINDOW_DEG / max(step, 1e-9)), 3), n - 1)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(ya, w, mode="edge"), w + 1)
    left = windows[:n].min(axis=1)  # min(y[i − w … i])
    right = windows[w : w + n].min(axis=1)  # min(y[i … i + w])
    prominence = ya - np.maximum(left, right)
    k = int(np.argmax(prominence))
    top = float(prominence[k])
    if top <= 0.0:
        return None
    level = ya[k] - 0.5 * top
    i = k
    while i > 0 and ya[i] > level:
        i -= 1
    j = k
    while j < n - 1 and ya[j] > level:
        j += 1
    if ya[i] > level or ya[j] > level:
        return None  # データの端まで半値に下がらない
    xl = x[i] + (level - ya[i]) * (x[i + 1] - x[i]) / max(ya[i + 1] - ya[i], 1e-300)
    xr = x[j - 1] + (level - ya[j - 1]) * (x[j] - x[j - 1]) / min(ya[j] - ya[j - 1], -1e-300)
    width = float(xr - xl)
    return width if width > 0 else None


def _lorentz_culprits(
    project: Project, hist: int, at: float, is_free: Callable[[str], bool]
) -> list[str]:
    """ローレンツ幅 Γ_L が負のとき、固定する候補(動いている X, Y, Z)を負の寄与が大きい順に返す。

    at はいちばん負になっている 2θ [deg]。そこでの各項 X tanθ、Y/cosθ、Z を比べる。
    """
    inst = project.histograms[hist].instrument
    if not isinstance(inst, CWInstrument):
        return []
    th = np.radians(0.5 * at)
    terms = {
        "x": inst.x * float(np.tan(th)),
        "y": inst.y / max(float(np.cos(th)), 1e-9),
        "z": inst.z,
    }
    names = [f"h{hist}:inst:{k}" for k in sorted(terms, key=lambda k: terms[k])]
    return [n for n in names if is_free(n)]


def _copy_f2_tables(
    project: Project,
) -> dict[str, dict[int, dict[tuple[int, int, int], float]]]:
    """Le Bail / Pawley の抽出強度の表を相ごとに複製する(試行の前に戻すため)。"""
    return {
        name: {i: dict(t) for i, t in ph.f2_tables.items()} for name, ph in project.phases.items()
    }


def _equivalent_position_start(
    project: Project,
    names: list[str],
    initial: dict[str, float],
    start: dict[str, float],
) -> dict[str, float]:
    """位置の補正の候補 names の初期値: 動かさない補正を初期値に戻したとき、今のピーク位置
    (start の値での Δ2θ = ゼロ点 + 試料変位のシフト)をフィット範囲で最もよく再現する値。

    Δ2θ はゼロ点(定数)、平板の高さずれ(cos θ)、キャピラリの x, y ずれ(cos 2θ, sin 2θ)に
    線形なので、候補の各パラメータを 1 にしたシフトを基底にして最小二乗で解く。前の段階で
    ゼロ点が吸ったずれを変位に引き継ぐため(0 から始めると、幅の合った鋭いピークでは最小二乗が
    別の谷に落ちることがある)。TOF のヒストグラムは対象外(ゼロ点しか無い)。
    """
    out: dict[str, float] = {}
    for i, h in enumerate(project.histograms):
        if h.is_tof or not isinstance(h.instrument, CWInstrument):
            continue
        pre = f"h{i}:"
        cand = [n for n in names if n.startswith(pre)]
        here = [f"{pre}{t}" for t in POSITION_TAILS if f"{pre}{t}" in project.params]
        if not cand or not here:
            continue
        x = h.data.x[h.mask()]
        if x.size == 0:
            continue

        def total(
            values: dict[str, float], x: FloatArray = x, h: HistogramEntry = h, pre: str = pre
        ) -> FloatArray:
            smp = replace(
                h.sample,
                displacement_mm=values.get(f"{pre}sample:displacement", 0.0),
                displace_x_mm=values.get(f"{pre}sample:disp_x", 0.0),
                displace_y_mm=values.get(f"{pre}sample:disp_y", 0.0),
            )
            return np.asarray(
                values.get(f"{pre}inst:zero", 0.0) + smp.position_shift(x), dtype=np.float64
            )

        now = {n: start.get(n, project.params[n].value) for n in here}
        base_vals = {n: (0.0 if n in cand else initial.get(n, now[n])) for n in here}
        offset = total(base_vals)
        target = total(now) - offset
        columns = []
        for n in cand:
            v = dict(base_vals)
            v[n] = 1.0
            columns.append(total(v) - offset)
        design = np.column_stack(columns)
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)
        for n, val in zip(cand, coef, strict=True):
            if np.isfinite(val):
                out[n] = float(val)
    return out


def _restore_trial_state(
    project: Project,
    values: dict[str, float],
    tables: dict[str, dict[int, dict[tuple[int, int, int], float]]],
) -> None:
    """試行の前(または採用した候補)の値と抽出強度に戻し、計算結果を捨てる。"""
    project.restore(values)
    for name, tbl in tables.items():
        if name in project.phases:
            project.phases[name].f2_tables = {i: dict(t) for i, t in tbl.items()}
    for h in project.histograms:
        h.result = None


#: 軽原子とみなす原子番号の上限(H〜Ne)。X 線では重原子が共存すると U_iso が個別に決まらない
LIGHT_ATOM_Z_MAX = 10
#: ピーク位置の補正で変数の多い候補(両方、キャピラリの x, y ずれ)を採る F 検定の臨界値。
#: Σw(y_o − y_c)² の相対改善が POSITION_F_CRIT × 増えた変数の数 / 自由度 以上なら採る
#: (F(1, ∞) の 0.1% 点は 10.8。自由度 5000 なら相対 0.2%)
POSITION_F_CRIT = 10.0
#: 位置の補正の候補が評価回数の上限で止まったとき、続きから回し直す回数の上限
#: (収束していない χ² で比べると、単純な候補が不利になって「両方」を採りすぎる)
POSITION_TRIAL_CONTINUE = 2
#: 軽原子の散乱能(占有率 × 多重度 × Z、中性子では |b|)の割合がこれ未満なら U_iso を共通にする
LIGHT_ATOM_FRACTION = 0.3
#: Kα2 なしを採用する Rwp の改善の下限(0.3 ポイント)
KALPHA2_GAIN = 0.003
#: 「Kα2 がある」と指定されたのに強度比が 0 だったときに戻す値(装置のプリセットと同じ)
KALPHA2_DEFAULT_RATIO = 0.5
#: Kα2 なしの試行を W だけ動かした時点で打ち切る、元の Rwp に対する比。Kα2 のあるデータで
#: Kα2 を外すと二重線の肩が残り、残りの幅(U, V, X, Y)を動かしても戻らない(実データの FAP で
#: W だけで 9.25% → 27%。最後まで回すと試行だけで 18 秒かかっていた)
KALPHA2_EARLY_STOP = 1.5
#: 同じ打ち切りの、元の Rwp からの差の下限(5 ポイント)。元の Rwp が小さいときに比だけで
#: 打ち切らない
KALPHA2_EARLY_MARGIN = 0.05
#: 残差のこぶを背景のハンプとして採用する Rwp の改善の下限(0.5 ポイント)
HUMP_GAIN = 0.005
#: ハンプの候補にする、こぶの高さの正味の最大強度に対する下限。背景の多項式がこぶを半分吸った残りは
#: 最強ピークの 1〜3% でも Rwp に大きく効く(COD 2240592 の Ba(ClO4)2: 11.5% → 7.0%)
HUMP_MIN_FRACTION = 0.01
#: 1 ヒストグラムあたり試すこぶの数の上限
HUMP_MAX_PER_HISTOGRAM = 3
#: 標準手順が足すハンプの幅の下限(代表のピーク幅の何倍か)。非晶質のこぶは Bragg ピークより
#: 桁で広い(実験室 X 線のガラスで 5〜10°、ピーク幅 0.1° の 50 倍以上)。下限まで縮むハンプは
#: ピークの合わなさを吸っている
HUMP_MIN_WIDTH_FACTOR = 10.0
#: 構造の点検: 変位パラメータの標準不確かさがこれ [Å²] を超えたら、決まらないとみなす。
#: 合っている実データ 21 本(FullProf の例題、Rb2ReCl6、モナズ石型の固溶体)の最大は 0.0037
#: (7 wt% の内部標準の Si)、ほかは 0.0004〜0.0028。統計の足りない多相の NiTiO3 は 0.006〜0.11
#: (docs/validation/analogue_start.md 7 節)
STRUCTURE_CHECK_U_ESD = 0.005
#: 構造の点検を繰り返す回数の上限(種類ごと)
STRUCTURE_CHECK_PASSES = 3
#: 構造の点検: これを超える変位パラメータは、標準不確かさが小さくても戻す [Å²]
#: (B = 8π²U で約 12 Å²。室温の無機物は 0.003〜0.03、水和物や有機物の端の原子でも 0.1 程度。
#: 選択配向を入れていない石膏で 0.25、足りない相のある Raney Ni で 0.79)
STRUCTURE_CHECK_U_MAX = 0.15
#: 構造の点検: 戻して固定したあとの Rwp が、戻す前のこの割合より悪くなったら、理由を説明する
STRUCTURE_CHECK_RWP_NOTE = 0.05
#: 構造の点検: 重量分率がこれより小さい相は、格子定数が決まっているかも見る。無い相や微量の相の
#: 格子定数は、動かすと別の相の残差に合う所へ流れ、その相が「有る」ことになってしまう
#: (石英・方解石・石膏の混合物に、入っていない紅亜鉛鉱を足した対照: c が −1.5% 動いて
#: 0.16 ± 0.04 wt%。docs/validation/open_data_checks.md)
STRUCTURE_CHECK_MINOR_FRACTION = 0.05
#: 構造の点検: 量の少ない相の格子定数を「決まらない」とみなす、長さに対する標準不確かさ。
#: 定量の実データで、無い相は 0.06〜0.2%、0.3 wt% の相は 0.09%、4 wt% の相は 0.009%、主な相は
#: 0.003〜0.005%。放射光で測った 1.2 wt% の CaF2 は 0.001%(戻さない)
STRUCTURE_CHECK_CELL_ESD = 3.0e-4
#: 同じく、出発の値からの動きがこれを超えたら決まらないとみなす(量の少ない相だけ)
STRUCTURE_CHECK_CELL_DRIFT = 5.0e-3
#: 構造の点検: 重量分率が標準不確かさのこの倍に満たない相は、量の少ない相と同じく、格子定数が
#: 決まっているかを見る。格子定数が流れて隣の相のピークを拾った微量の相は、割合が 5 wt% を超えて
#: も標準不確かさが大きい(Rowles の強度・刻み系列 208 本: 流れた 6 本のうち 5 本が 0.9〜1.7σ)
STRUCTURE_CHECK_FRACTION_SIGMA = 3.0
#: 構造の点検: 相の量にかかわらず、格子定数が出発の値からこれ以上動いたら、流れたとみなして戻す
#: (結果の注意の `kaisetsu.refine.project.CELL_DRIFT_WARN` と同じ 5%。格子定数の走査は ±3% まで)
STRUCTURE_CHECK_CELL_RUNAWAY = 0.05
#: 構造の点検: 原子座標の標準不確かさがこれ [Å] を超えたら、このデータでは決まらないとみなす
STRUCTURE_CHECK_POSITION_ESD = 0.05
#: 構造の点検で変位パラメータを戻すとき、出発の値が 0 以下(CIF に書かれていない)なら入れる値 [Å²]
STRUCTURE_CHECK_U_DEFAULT = 0.006
#: 幅の番人(`Recipe._guard_widths`)が幅を固定してやり直した結果を採る条件。固定する前の解より
#: Rwp がこの割合を超えて悪くなるなら、固定をやめて前の解に戻す。固定の根拠は「固定しても Rwp は
#: ほとんど変わらない」(PbSO4 9.88 → 9.86%)なので、それが成り立たないときは固定しない
WIDTH_GUARD_MAX_WORSENING = 0.05
#: 放射光とみなす波長の上限 [Å](軸発散 SH/L も動かす)
SYNCHROTRON_WAVELENGTH_MAX = 1.2


#: 実験室 X 線の Kα2 の扱い: "auto"(試して決める)、"yes"(ある)、"no"(ない)、
#: "keep"(装置の設定のまま。試さない)
KAlpha2Choice = Literal["auto", "yes", "no", "keep"]


def kalpha2_radiation(rad: Radiation, choice: str) -> Radiation:
    """Kα2 がある("yes")/ ない("no")という答えのとおりにした放射線を返す。

    変える所が無ければ同じものを返す(Kα2 の波長を持たない放射線、もうそのとおりのもの、
    "auto" など)。「ある」で強度比が 0 のときは KALPHA2_DEFAULT_RATIO に戻す。
    """
    if not rad.is_xray or rad.wavelength2 is None:
        return rad
    if choice == "no" and rad.ratio2 > 0.0:
        return replace(rad, ratio2=0.0)
    if choice == "yes" and rad.ratio2 <= 0.0:
        return replace(rad, ratio2=KALPHA2_DEFAULT_RATIO)
    return rad


def _has_le_bail(project: Project) -> bool:
    return any(ph.le_bail and ph.f2_update for ph in project.phases.values())


def _is_synchrotron(project: Project, p: Parameter) -> bool:
    """ヒストグラムパラメータが放射光(CW X 線、λ < 1.2 Å)のものか。"""
    h = _hist_of(project, p)
    if h is None or h.is_tof or not isinstance(h.instrument, CWInstrument):
        return False
    rad = h.instrument.radiation
    return rad.is_xray and rad.wavelength < SYNCHROTRON_WAVELENGTH_MAX


def _is_low_count_scale(project: Project, p: Parameter) -> bool:
    """カウントの少ない計数データのヒストグラムのスケール因子か(`Recipe._count_weights` の対象)。"""
    from kaisetsu.refine.project import LOW_COUNT_SHARE

    h = _hist_of(project, p)
    if h is None or not p.name.endswith(":scale"):
        return False
    share = h.low_count_share()
    return share is not None and share >= LOW_COUNT_SHARE


def _is_asymmetry_trial_target(project: Project, p: Parameter) -> bool:
    """非対称の試行の対象: 定波長で放射光でないヒストグラムの、いま固定されている SH/L。

    放射光は早い段階で動かす(`_is_synchrotron`)。もう動いているもの、対称性や拘束で動かせない
    ものは対象にしない。
    """
    h = _hist_of(project, p)
    if h is None or h.is_tof or not isinstance(h.instrument, CWInstrument):
        return False
    if not p.name.endswith(":inst:sh_l") or p.vary or p.locked or p.tie is not None:
        return False
    return not _is_synchrotron(project, p)


def light_atom_uiso_groups(project: Project) -> list[tuple[str, list[str], float]]:
    """相ごとの軽原子サイト(等方性 U のもの)と、軽原子が散乱能に占める割合。

    散乱能はサイトごとに 占有率 × 多重度 × Z(X 線)。すべてのヒストグラムが中性子なら
    |b| を使う(中性子では軽原子も強く散乱するので、普通は共通化の条件に入らない)。

    Returns:
        [(相の名前, [軽原子サイトのラベル], 軽原子の割合)]。Le Bail / Pawley の相は除く
    """
    from kaisetsu.crystal.atoms import normalize_species, split_species
    from kaisetsu.scattering import NeutronScatteringLengths, XrayScatteringFactors

    neutron = bool(project.histograms) and all(
        h.is_tof or (isinstance(h.instrument, CWInstrument) and h.instrument.radiation.is_neutron)
        for h in project.histograms
    )
    ntab = NeutronScatteringLengths() if neutron else None
    # 同位体の選択(¹¹B、²H など)と散乱長の上書きも散乱能に入れる(最初のヒストグラムの選択。
    # Gemini のレビュー 2026-12-13)
    overrides = (project.histograms[0].scattering_overrides() or {}) if neutron else {}
    out: list[tuple[str, list[str], float]] = []
    for ph in project.phases.values():
        if ph.le_bail or ph.pawley:
            continue
        st = ph.structure
        total = 0.0
        light_power = 0.0
        light: list[str] = []
        for site, m in zip(st.sites, st.multiplicities(), strict=True):
            try:
                z = XrayScatteringFactors.atomic_number(site.species)
            except ValueError:
                continue
            power = float(z)
            if ntab is not None:
                try:
                    el = split_species(normalize_species(site.species))[0]
                    b = overrides.get(site.species, overrides.get(el))
                    power = abs(b if b is not None else ntab.scattering_length(site.species))
                except (KeyError, ValueError):
                    pass
            w = float(site.occupancy) * float(m) * power
            total += w
            if z <= LIGHT_ATOM_Z_MAX:
                light_power += w
                if site.u_aniso is None:
                    light.append(site.label)
        if total > 0 and light:
            out.append((ph.name, light, light_power / total))
    return out


def _tie_uiso_group(
    project: Project, phase: str, labels: list[str]
) -> tuple[str, list[str]] | None:
    """サイト群の U_iso を 1 つの共通パラメータに拘束する。(主パラメータ, 従属) を返す。

    すでに拘束・固定されているサイトは触らない。主は既に他(混合サイトの鏡像)の主になっている
    ものがあればそれ。共通の初期値は群の平均(負や 0 からは始めない)。
    """
    names = [f"{phase}:{lab}:uiso" for lab in labels]
    names = [n for n in names if n in project.params and not project.params[n].locked]
    masters_of_others = {m for q in project.params if q.tie is not None for m in q.tie.masters}
    candidates = [n for n in names if project.params[n].tie is None]
    if len(candidates) < 2:
        return None
    master = next((n for n in candidates if n in masters_of_others), candidates[0])
    dependents = [n for n in candidates if n != master and n not in masters_of_others]
    if not dependents:
        return None
    values = [project.params[n].value for n in [master, *dependents]]
    positive = [v for v in values if v > 0.0]
    mean = float(np.mean(positive)) if positive else 0.01
    project.params[master].value = max(mean, 0.005)
    # 共通の U_iso が負なのは意味が無い(個別の負は「決まらない」印だが、共通なら 0 で止める)。
    # limit で指定するので、範囲の変更や背景の設定でモデルを作り直しても「0 以上」は残る
    project.params[master].limit(lower=0.0)
    for n in dependents:
        project.tie(n, master, auto=True)
    project.params.evaluate_ties()
    project.params.apply_all()
    return master, dependents


def _phases_of_step(project: Project, step: Step) -> list[str]:
    """段階のパターン("相:…")に当てはまる相の名前。パターンが無ければ全部の相。

    格子定数の走査と軽原子 U の共通化は、パターンで選んだ相だけに行う(CLI の --phase Ni で
    他の相の格子と U まで変えていた。レビュー 2026-12-12 C-18)。
    """
    globs = {pat.split(":", 1)[0] for pat in step.patterns if ":" in pat}
    if not globs:
        return list(project.phases)
    return [n for n in project.phases if any(fnmatch.fnmatchcase(n, g) for g in globs)]


def _tie_light_atom_uiso(project: Project, step: Step) -> list[str]:
    """重原子が散乱を支配する相では、軽原子の U_iso を 1 つの共通パラメータにする。

    Te や Bi と共存する O, C, Li の U_iso は実験室 X 線では個別に決まらず、下限に張り付くか
    負になる(opXRD の 13 本中 5 本)。人がやるように、軽原子の U_iso を共通にして動かす
    (固定よりも、共通の 1 つなら決まることが多い)。すでに拘束されているサイトは触らない。
    割合が閾値を超えていて個別に動かした場合は、段階の後の `_retie_negative_light_uiso` が
    負や下限のサイトを見て共通化する。
    """
    msgs: list[str] = []
    chosen = _phases_of_step(project, step)
    for phase, labels, frac in light_atom_uiso_groups(project):
        if frac >= LIGHT_ATOM_FRACTION or phase not in chosen:
            continue
        tied = _tie_uiso_group(project, phase, labels)
        if tied is None:
            continue
        master, dependents = tied
        shown = ", ".join(n.split(":")[1] for n in [master, *dependents])
        msgs.append(
            tr(
                "相 {phase}: 重原子が散乱能の {heavy:.0f}% を占め軽原子の U_iso は個別に"
                "決まらないので、{sites} の U_iso を共通にします(主パラメータ {master})",
                phase=phase,
                heavy=100 * (1 - frac),
                sites=shown,
                master=master,
            )
        )
    return msgs


def _retie_negative_light_uiso(project: Project, step: Step) -> tuple[list[str], bool]:
    """段階の後: 個別に動かした軽原子の U_iso が負か下限に張り付いていれば、共通化してやり直す。

    割合の閾値(LIGHT_ATOM_FRACTION)は目安でしかなく、COD 2311093(Na2HfSi2O7、軽原子 31.5%)では
    閾値をわずかに超えて個別に動かした O 7 サイトのうち 4 つが負になった(著者は O の U を 1 つに
    拘束)。データが決めてくれない証拠は負や下限なので、それを見て共通化する。
    """
    msgs: list[str] = []
    again = False
    chosen = _phases_of_step(project, step)
    for phase, labels, _frac in light_atom_uiso_groups(project):
        if phase not in chosen:
            continue
        names = [f"{phase}:{lab}:uiso" for lab in labels]
        free = [n for n in names if n in project.params and project.params[n].vary
                and project.params[n].tie is None and not project.params[n].locked]  # fmt: skip
        if len(free) < 2:
            continue
        bad = [
            n
            for n in free
            if project.params[n].value < 0.0
            or project.params[n].value <= project.params[n].min + 1e-9
        ]
        if not bad:
            continue
        tied = _tie_uiso_group(project, phase, labels)
        if tied is None:
            continue
        master, dependents = tied
        shown = ", ".join(n.split(":")[1] for n in bad)
        msgs.append(
            tr(
                "相 {phase}: 個別に動かした軽原子の U_iso のうち {sites} が負か下限に張り付いた"
                "ので、{n} サイトの U_iso を共通にしてやり直します(主パラメータ {master})",
                phase=phase,
                sites=shown,
                n=len(dependents) + 1,
                master=master,
            )
        )
        again = True
    return msgs, again


def _is_phase_param(project: Project, p: Parameter) -> bool:
    """相のパラメータ(名前の先頭が相の名前)だけに絞る。

    phase='*' のとき `*:*:z` が装置の `h0:inst:z`(X, Y, Z)にも一致してしまい、
    「原子座標」の段階で装置のローレンツ幅まで動いていた。Le Bail / Pawley の相は
    構造パラメータが強度に効かない(特異になる)ので対象外。
    """
    head = p.name.split(":", 1)[0]
    ph = project.phases.get(head)
    return ph is not None and not (ph.le_bail or ph.pawley)


def origin_anchors(project: Project) -> dict[str, tuple[str, str, int]]:
    """極性の空間群の相で、原点を決めるために固定しておく座標。

    戻り値は パラメータ名 → (相の名前, サイトのラベル, 軸の番号)。原点が対称性で決まらない軸
    (`SpaceGroup.polar_axes`)ごとに、その軸の座標を動かせるサイトのうち、いちばん重い原子
    (同じなら先に書かれたサイト)の座標を選ぶ。全部の原子を同じだけずらしても計算パターンは
    変わらないので、どれも固定しないと最小二乗の行列が特異になり、座標が一緒に流れて esd も
    意味を失う。Le Bail / Pawley の相は構造を使わないので対象外。
    """
    out: dict[str, tuple[str, str, int]] = {}
    for name, ph in project.phases.items():
        if ph.le_bail or ph.pawley:
            continue
        st = ph.structure
        for axis in st.spacegroup.polar_axes:
            best: tuple[int, str, str] | None = None
            for site in st.sites:
                pname = f"{name}:{site.label}:{'xyz'[axis]}"
                if pname not in project.params:
                    continue
                p = project.params[pname]
                if p.locked or p.tie is not None:
                    continue
                z = int(gemmi.Element(site.element).atomic_number)
                if best is None or z > best[0]:
                    best = (z, pname, site.label)
            if best is not None:
                out[best[1]] = (name, best[2], axis)
    return out


def _is_coordinate_to_refine(project: Project, p: Parameter) -> bool:
    """「原子座標」の段階で動かす座標(相の座標のうち、原点を決めるために固定するもの以外)。"""
    return _is_phase_param(project, p) and p.name not in origin_anchors(project)


def _explain_origin_anchors(project: Project, step: Step) -> list[str]:
    """原点を決めるために固定した座標をログに出す(この段階の対象の相だけ)。"""
    targets = {p.name for pat in step.patterns for p in project.params.select(pat)}
    return [
        tr(
            "相 {phase} は {axis} 軸の向きの原点が対称性で決まらない(極性の空間群)ので、"
            "{site} の {tag} を固定して原点にします",
            phase=phase,
            axis="abc"[axis],
            site=site,
            tag="xyz"[axis],
        )
        for name, (phase, site, axis) in origin_anchors(project).items()
        if name in targets
    ]


def _is_free_phase_param(project: Project, p: Parameter) -> bool:
    """相のパラメータで、対称性で固定・拘束されていないもの。"""
    return _is_phase_param(project, p) and not p.locked and p.tie is None


def _is_wave_to_refine(project: Project, p: Parameter) -> bool:
    """位置の変調の Fourier 係数のうち動かすもの(固定・拘束されておらず、モデルで 0 でないもの)。

    衛星反射の強度は振幅の 2 次式なので、0 の成分は動かし始めても強度が変わらない
    (磁気モーメントの 0 の成分と同じ)。
    """
    return _is_free_phase_param(project, p) and p.value != 0.0


def _is_moment_candidate(project: Project, p: Parameter) -> bool:
    """磁気モーメントの成分のうち、動かせて、その相が中性子のヒストグラムに入っているもの。

    磁気散乱は中性子の強度にしか入らないので、X 線のデータだけではモーメントが決まらない
    (動かすと特異になる)。対称性で 0 に決まる成分と、ほかの成分に従う成分も対象外。
    """
    if not _is_phase_param(project, p) or p.locked or p.tie is not None:
        return False
    head = p.name.split(":", 1)[0]
    return any(h.is_neutron and head in h.contributions for h in project.histograms)


def _is_moment_seen_by_neutrons(project: Project, p: Parameter) -> bool:
    """「磁気モーメント」の段階で動かす成分: 動かせる成分のうち、モデルで 0 でないもの。

    磁気強度はモーメントの 2 次式なので、0 の成分は、値を変え始めても強度がほとんど変わらない
    (ほかの成分との積の項は、等価な反射の和で消えることが多い)。感度の無い変数として esd が
    意味を失うので、読み込んだモデルで 0 の成分は、対称性で許されていても動かさない。
    """
    return _is_moment_candidate(project, p) and p.value != 0.0


def _explain_zero_moments(project: Project, step: Step) -> list[str]:
    """モデルで 0 のために動かさないモーメントの成分をログに出す。"""
    skipped = [
        p.name
        for pat in step.patterns
        for p in project.params.select(pat)
        if _is_moment_candidate(project, p) and p.value == 0.0
    ]
    if not skipped:
        return []
    return [
        tr(
            "{names} はモデルで 0 なので動かしません(対称性では許されますが、0 からは強度が"
            "変わり始めないので決まりません。モーメントの傾きを調べるときは、小さい値を入れてから"
            "手で動かしてください)",
            names=", ".join(skipped),
        )
    ]


def _occupancy_is_refinable(project: Project, p: Parameter) -> bool:
    """占有率を動かす価値があるサイトか。

    占有率 1 で混合でもないサイトの占有率はスケール因子と完全に相関し、精密化すると
    発散や巨大な esd の原因になる。部分占有(値 < 1)か、混合サイトの主パラメータ
    (他のサイトの占有率がこれに従属している)だけを動かす。
    """
    if not _is_phase_param(project, p):
        return False
    if p.value < 1.0 - 1e-6:
        return True
    return any(q.tie is not None and p.name in q.tie.masters for q in project.params)


def _pdf_scale_to_refine(project: Project, p: Parameter) -> bool:
    """PDF のスケール: 相が 1 つならデータセットのスケール、2 つ以上なら相ごとのスケールを動かす。

    相が 1 つのとき両方を動かすと、2 つは積でしか効かないので決まらない。相が 2 つ以上の
    ときは、データセットのスケールを固定して相ごとのスケールを動かす(PDFgui と同じ)。
    """
    parts = p.name.split(":")
    head = parts[0]
    if len(parts) != 3 or parts[2] != "scale" or not (head.startswith("g") and head[1:].isdigit()):
        return False
    i = int(head[1:])
    if i >= len(project.pdf_datasets):
        return False
    several = len(project.pdf_datasets[i].phases) > 1
    return several if parts[1] != "pdf" else not several


def _explain_particle_size(project: Project, step: Step, *, qdamp_refined: bool) -> list[str]:
    """粒子径を動かす段階の前に、Q_damp との関係をログに出す。"""
    lines: list[str] = []
    for i, g in enumerate(project.pdf_datasets):
        if qdamp_refined:
            lines.append(
                tr(
                    "g{index}: Q_damp も粒子径も遠距離の減衰なので、1 つのデータでは区別しにくい"
                    "量です(両方を動かすと、粒子径が決まらないことがあります)。Q_damp は、"
                    "標準試料で決めた値に固定するのが普通です",
                    index=i,
                )
            )
        elif g.qdamp <= 0.0:
            lines.append(
                tr(
                    "g{index}: Q_damp が 0 のままです。装置による減衰が粒子径に入るので、直径は"
                    "実際より小さく出ます。標準試料(Ni など)で決めた Q_damp を入れてください",
                    index=i,
                )
            )
        else:
            lines.append(
                tr(
                    "g{index}: Q_damp は {value:g} Å⁻¹ に固定したまま、粒子径を動かします"
                    "(どちらも遠距離の減衰で、同時には決まりにくいため)",
                    index=i,
                    value=g.qdamp,
                )
            )
    return lines


def _is_phase_or_pdf_param(project: Project, p: Parameter) -> bool:
    """相のパラメータか PDF データセット(g*)のパラメータ(粉末ヒストグラムの h* は除く)。"""
    head = p.name.split(":", 1)[0]
    return head in project.phases or (head.startswith("g") and head[1:].isdigit())


def _is_bragg_brentano(project: Project, p: Parameter) -> bool:
    """ヒストグラムパラメータ 'h{i}:...' の試料が Bragg-Brentano か。"""
    head = p.name.split(":", 1)[0]
    if not (head.startswith("h") and head[1:].isdigit()):
        return False
    i = int(head[1:])
    if i >= len(project.histograms):
        return False
    return project.histograms[i].sample.kind is GeometryKind.BRAGG_BRENTANO


def _hist_of(project: Project, p: Parameter) -> HistogramEntry | None:
    head = p.name.split(":", 1)[0]
    if head.startswith("h") and head[1:].isdigit() and int(head[1:]) < len(project.histograms):
        return project.histograms[int(head[1:])]
    return None


def _shift_matches_geometry(project: Project, p: Parameter) -> bool:
    """ピーク位置のパラメータをヒストグラムの種類に合うものだけに絞る(それ以外は通す)。

    Bragg-Brentano は高さずれ、Debye-Scherrer は x, y ずれ、TOF は zero(試料変位は
    TOF では意味が無く、動かすと esd が発散する)。
    """
    tail = p.name.rsplit(":", 1)[-1]
    if tail not in ("displacement", "disp_x", "disp_y", "zero"):
        return True
    h = _hist_of(project, p)
    if h is None:
        return True
    if h.is_tof:
        return tail == "zero"
    if tail == "zero":
        return False
    bb = h.sample.kind is GeometryKind.BRAGG_BRENTANO
    return bb if tail == "displacement" else not bb


def _zero_or_matching_shift(project: Project, p: Parameter) -> bool:
    """ゼロ点は常に通し、試料変位はヒストグラムの種類に合うものだけ通す(位置の補正「両方」)。"""
    if p.name.endswith(":inst:zero"):
        return True
    return _shift_matches_geometry(project, p)


def standard_recipe(
    phase: str = "*",
    hist: str = "h*",
    *,
    coordinates: bool = True,
    adp: bool = True,
    occupancy: bool = False,
    position: PositionChoice = "auto",
    sample_displacement: bool | None = None,
    asymmetry: bool | None = None,
    preferred_orientation: bool = False,
    roughness: bool = False,
    try_no_kalpha2: bool = True,
    light_atom_uiso: bool = True,
    humps: bool = True,
    cell_scan: bool = True,
    kalpha2: KAlpha2Choice | None = None,
    structure_check: bool = True,
) -> Recipe:
    """標準の段階的精密化レシピ。

    Args:
        phase: 相の名前(glob 可)
        hist: ヒストグラムの接頭辞(例 'h0', 'h*')
        coordinates, adp, occupancy: 構造パラメータを動かすか
        position: 格子定数と一緒に動かすピーク位置の補正。"auto"(既定)は「ゼロ点のみ /
            試料変位のみ / 両方」を同じ初期値から試して χ² で選ぶ(`Recipe._position_trial`)。
            "zero" はゼロ点だけ、"displacement" は試料変位だけ(Bragg-Brentano では高さずれ、
            Debye-Scherrer では x, y ずれ、TOF ではゼロ点)、"both" は両方
        sample_displacement: 旧引数。True なら position="displacement" と同じ
        asymmetry: 軸発散 SH/L(FCJ 非対称)を動かす。None(既定)なら、放射光(λ < 1.2 Å)の
            ヒストグラムはピーク幅のあとで動かし(FWHM 0.02° 級のピークでは形が合わないと
            最強ピークの残差が Rwp を決める)、それ以外の定波長のヒストグラム(実験室 X 線、
            中性子)は構造を合わせたあとで動かしてみて、有意に良くなれば採る
            (`Recipe._asymmetry_trial`)。False なら装置の設定の値のまま動かさない
        preferred_orientation: March-Dollase r を動かす
        roughness: 表面粗さ(Suortti の a。b は 1 に固定)を動かす。Bragg-Brentano の
            ヒストグラムだけに適用。
            吸収の強い試料で変位パラメータが負になるときに有効
        try_no_kalpha2: ピーク幅のあとで Kα2 を外した方が合うか試し、Rwp が 0.3 ポイント以上
            下がれば採用する(ラベルが Kα1 でも単色化されていないデータがあり、逆もある)。
            kalpha2 を与えたときは無視する
        kalpha2: 実験室 X 線のデータに Kα2 があるか。"auto"(わからない)は try_no_kalpha2=True と
            同じで、Kα2 なしを試して良い方を採る。"yes"(ある)と "no"(ない)は最初にその
            とおりのモデルにして、試行はしない(`Recipe._kalpha2_set`)。None(既定)は
            try_no_kalpha2 に従う
        structure_check: 座標と変位パラメータを動かしたあとで、このデータで決まらなかったもの
            (標準不確かさが大きすぎるサイト、量の少ない相の格子定数)を出発の値に戻して固定する
            (`Recipe._structure_check`)
        light_atom_uiso: 重原子が散乱能の 70% 以上を占める相では、軽原子(Z ≤ 10)の U_iso を
            共通の 1 つにする(個別には決まらず下限に張り付くため)。閾値未満で個別に動かした
            場合も、負か下限に張り付いたサイトがあれば共通化してやり直す
        humps: ピーク幅のあとで残差の広いこぶ(ガラスキャピラリ・非晶質成分)を背景のガウスの
            ハンプにして試し、Rwp が 0.5 ポイント以上下がれば採用する。人が足したハンプ
            (h*:hump*:*)は「スケールと背景」で背景と一緒に動く。そこで採らなかったときは、
            座標と変位パラメータを合わせたあとでもう一度試す(類縁化合物の構造から始めると、
            構造が合うまでは Rwp が高く、こぶの寄与が相対的に小さい。Rb2ReCl6 の実験室 X 線:
            最初の試行は Rwp 19.1% の時点で改善 0.4 ポイント、構造のあとは 14.4 → 12.9%)
        cell_scan: 最初に格子定数の初期値を ±1% の範囲で振り(刻みは高角端のピーク幅)、
            計算ピークが観測ピークに重なる谷の初期値から始める(±1% に谷が無ければ ±3%)。
            初期値が谷の外だと最小二乗は格子定数を動かせない(放射光級の鋭いピークでは 0.6% の
            ずれで止まる)

    レシピ名("標準")と段階名は ID(CLI とテストが日本語の名前で比べる)なので訳さない。
    表示するときに `tr(step.name)` で訳す(訳は kaisetsu.locales の core_refine)。
    """
    if sample_displacement:
        position = "displacement"
    if position not in ("auto", "zero", "displacement", "both"):
        raise ValueError(
            tr(
                "position は auto / zero / displacement / both のどれかです: {position!r}",
                position=position,
            )
        )
    if kalpha2 is None:
        kalpha2 = "auto" if try_no_kalpha2 else "keep"
    if kalpha2 not in ("auto", "yes", "no", "keep"):
        raise ValueError(tr("kalpha2 は auto / yes / no のどれかです: {value!r}", value=kalpha2))
    r = Recipe("標準")
    r.report_reach = True
    r.fill_missing_adp = True
    r.fill_missing_adp_phase = phase
    if kalpha2 == "yes":
        r.add("Kα2 ありにする", [], 1, kind="kalpha2_on")
    elif kalpha2 == "no":
        r.add("Kα2 なしにする", [], 1, kind="kalpha2_off")
    r.add("ピーク幅の初期値をデータに合わせる", [f"{hist}:inst:*"], 1, kind="width_start")
    if cell_scan:
        r.add("格子定数の初期値を振る", [f"{phase}:cell:*"], 1, kind="cell_scan")
    r.add("スケールと背景", [f"{hist}:bkg:*", f"{hist}:hump*:*", f"{hist}:{phase}:scale"], 10)
    pos_patterns = [f"{hist}:{tail}" for tail in POSITION_TAILS]
    if position in ("zero", "auto"):
        # "auto" はここでは仮にゼロ点を動かし、幅が合ったあとの「ピーク位置の補正を選ぶ」で
        # ゼロ点のみ / 試料変位のみ / 両方を試して選び直す
        r.add("格子定数とピーク位置", [f"{phase}:cell:*", f"{hist}:inst:zero"], 10)
    else:
        # Bragg-Brentano では高さずれ、Debye-Scherrer では x, y ずれ、TOF ではゼロ点
        # (filter で振り分ける)。"both" はそれに加えてゼロ点も動かす
        r.add(
            "格子定数とピーク位置",
            [f"{phase}:cell:*", *pos_patterns],
            10,
            filter=_zero_or_matching_shift if position == "both" else _shift_matches_geometry,
        )
    # TOF では sig1(σ² の d² の係数)が W に相当する。立ち上がり α と減衰 β も一緒に動かす:
    # α は装置ごとに桁で違い(POWGEN 0.13、iMATERIA は 5 以上)、α, β が合わないまま sig1 だけ
    # 動かすと幅の辻褄を σ² < 0 で合わせようとして流れる(iMATERIA の CeO2 で σ² = −4000 μs²)。
    # 立ち上がりが分解能より速い装置では α が上限側で決まらなくなる(esd が大きい)が害はない
    r.add(
        "ピーク幅 W",
        [
            f"{hist}:inst:w",
            f"{hist}:inst:sig1",
            f"{hist}:inst:alpha",
            f"{hist}:inst:beta0",
            f"{hist}:inst:beta1",
        ],
        10,
    )
    r.add(
        "ピーク幅 U, V, X, Y",
        [
            f"{hist}:inst:u",
            f"{hist}:inst:v",
            f"{hist}:inst:x",
            f"{hist}:inst:y",
            # TOF: σ² の定数項と d⁴ の係数(x, y は TOF のローレンツ幅にも一致する)
            f"{hist}:inst:sig0",
            f"{hist}:inst:sig2",
        ],
        15,
    )
    if kalpha2 == "auto":
        # 放射線のモデルを先に決める。誤ったモデル(単色のデータに Kα2)のまま位置の補正や
        # 残差のこぶを選ぶと、その判断が後で見直されない(レビュー 2026-12-12 RA-2)
        r.add("Kα2 なしを試す", [], 10, kind="kalpha2_trial")
    if position == "auto":
        # 幅が合ったところで、ゼロ点のみ / 試料変位のみ / 両方を試して χ² で選ぶ(候補は
        # _position_trial がヒストグラムの種類で絞る)
        r.add(
            "ピーク位置の補正を選ぶ", [f"{phase}:cell:*", *pos_patterns], 10, kind="position_trial"
        )
    # カウントの少ない計数データがあるときだけ: ピークの位置と幅が合ったここから先は、重みを
    # 計算値から作る(対象が無ければ段階ごと無い)
    r.add(
        "重みを計算値から作る",
        [f"{hist}:{phase}:scale"],
        10,
        kind="count_weights",
        filter=_is_low_count_scale,
        optional=True,
    )
    if humps:
        r.add("残差のこぶを背景に試す", [], 10, kind="hump_trial")
    if asymmetry:
        r.add("非対称", [f"{hist}:inst:sh_l"], 10)
    elif asymmetry is None:
        r.add("非対称(放射光)", [f"{hist}:inst:sh_l"], 10, filter=_is_synchrotron)
    if preferred_orientation:
        r.add("選択配向", [f"{hist}:{phase}:md_r"], 10)
    # 磁気モーメント(磁気構造の相があるときだけ対象がある)。磁気反射の強度はスケール因子と
    # ピークの形が決まってからでないと合わせられないので、原子座標の前に置く
    r.add(
        "磁気モーメント",
        # 平均のモーメントと、変調構造のモーメントの Fourier 係数(mxc1 など)
        [f"{phase}:*:mx", f"{phase}:*:my", f"{phase}:*:mz", f"{phase}:*:m[xyz][cs][0-9]*"],
        15,
        filter=_is_moment_seen_by_neutrons,
        prepare=_explain_zero_moments,
        optional=True,
    )
    if coordinates:
        r.add(
            "原子座標",
            [f"{phase}:*:x", f"{phase}:*:y", f"{phase}:*:z"],
            15,
            filter=_is_coordinate_to_refine,
            prepare=_explain_origin_anchors,
        )
    # 変調構造の相があるときだけ: 位置の変調の Fourier 係数、そのあとで変調ベクトル
    # (衛星反射の強度が合ってからでないと、衛星の位置で q を決められない)
    r.add(
        "位置の変調",
        [f"{phase}:*:[xyz][cs][0-9]*"],
        15,
        filter=_is_wave_to_refine,
        optional=True,
    )
    r.add("変調ベクトル", [f"{phase}:mod:q[xyz]"], 15, filter=_is_free_phase_param, optional=True)
    if adp:
        r.add(
            "変位パラメータ",
            [
                f"{phase}:*:uiso",
                f"{phase}:*:u11",
                f"{phase}:*:u22",
                f"{phase}:*:u33",
                f"{phase}:*:u12",
                f"{phase}:*:u13",
                f"{phase}:*:u23",
            ],
            20,
            filter=_is_phase_param,
            prepare=_tie_light_atom_uiso if light_atom_uiso else None,
            after=_retie_negative_light_uiso if light_atom_uiso else None,
        )
    if roughness:
        r.add(
            "表面粗さ",
            [f"{hist}:sample:rough_a"],
            15,
            filter=_is_bragg_brentano,
        )
    if occupancy:
        r.add(
            "占有率(混合・部分占有サイト)",
            [f"{phase}:*:occ"],
            15,
            filter=_occupancy_is_refinable,
        )
    if structure_check:
        # 決まらなかった構造のパラメータ(と、量の少ない相の格子定数)を戻してから、こぶと非対称の
        # 試行、最終の精密化に進む
        r.add("構造のパラメータを点検する", [], 15, kind="structure_check")
    if humps and (coordinates or adp):
        # 構造が合ったところで、先の試行で採らなかったこぶをもう一度試す
        r.add("残差のこぶを背景に試す(構造を合わせたあと)", [], 10, kind="hump_retry")
    if asymmetry is None:
        # 放射光以外の定波長のデータ。対象が無ければ(放射光だけ、TOF だけ)段階ごと無い
        r.add(
            "非対称を試す",
            [f"{hist}:inst:sh_l"],
            20,
            kind="asymmetry_trial",
            filter=_is_asymmetry_trial_target,
            optional=True,
        )
    r.add("最終(全パラメータ)", [], 30)
    return r


def pdf_recipe(
    phase: str = "*",
    dataset: str = "g*",
    *,
    coordinates: bool = True,
    adp: bool = True,
    delta2: bool = True,
    delta1: bool = False,
    qdamp: bool | None = None,
    qbroad: bool = False,
    spdiameter: bool = False,
    occupancy: bool = False,
) -> Recipe:
    """PDF(実空間)フィットの標準手順(PDFgui のチュートリアルの順序に準拠)。

    1. スケール因子(相が 1 つならデータセットのスケール、2 つ以上なら相ごとのスケール)
    2. 格子定数
    3. 粒子径(動かすとき。ピーク幅より先: 遠距離の減衰を先に合わせないと、ピーク幅の段階で
       δ2 が流れる)
    4. 変位パラメータと相関運動補正 δ2(ピーク幅)
    5. 装置分解能 Q_damp(遠距離の減衰)
    6. 原子座標
    7. 最終(全パラメータ)

    Args:
        phase: 相の名前(glob 可)
        dataset: PDF データセットの接頭辞(例 'g0', 'g*')
        delta1, delta2: 相関運動補正を動かすか(通常は室温以下なら δ2 だけ)
        qdamp: Q_damp を動かすか(標準試料で決めた値があれば固定する)。None(既定)なら、
            粒子径を動かさないときだけ動かす。Q_damp も粒子径も遠距離の減衰で、1 つのデータ
            では区別しにくい(Pt ナノ粒子で両方を動かすと、Q_damp が減衰を先に吸って直径が
            上限まで行った。Q_damp を標準試料の値に固定すると 37.5 Å、PDFgui の解答は
            37.4 Å。docs/validation/phase5_pdf.md)。両方を真にしたときは粒子径を先に動かす
        qbroad: Q_broad を動かすか
        spdiameter: 球状ナノ粒子の直径を動かすか
    """
    if qdamp is None:
        qdamp = not spdiameter
    r = Recipe("PDF 標準")
    # 相が 2 つ以上のときは、相ごとのスケール(相の割合)を動かす。以前はデータセットの
    # スケールしか動かさず、2 相のデータで相の割合が 1:1 のまま終わっていた(Si + Ni: Rw 40%。
    # 相ごとに動かすと 9.3% で、PDFgui の解答と同じ)。相ごとのスケールは、対象の相を 1 つに
    # 絞ったときも全部の相で動かす。対象の相だけを動かすと、データセットのスケールは固定なので
    # ほかの相の量を合わせる手段が無くなる(Ni 0.7 + Pt 0.3 の合成データで対象を Ni にすると
    # Rw 70%。全部の相で動かせば 1.8%)
    r.add(
        "スケール",
        [f"{dataset}:pdf:scale", f"{dataset}:*:scale"],
        10,
        filter=_pdf_scale_to_refine,
    )
    r.add("格子定数", [f"{phase}:cell:*"], 10)
    if spdiameter:
        r.add(
            "粒子径",
            [f"{dataset}:{phase}:spdiameter"],
            10,
            prepare=partial(_explain_particle_size, qdamp_refined=qdamp),
        )
    width = [
        f"{phase}:*:uiso", f"{phase}:*:u11", f"{phase}:*:u22", f"{phase}:*:u33",
        f"{phase}:*:u12", f"{phase}:*:u13", f"{phase}:*:u23",
    ]  # fmt: skip
    if not adp:
        width = []
    if delta2:
        width.append(f"{dataset}:{phase}:delta2")
    if delta1:
        width.append(f"{dataset}:{phase}:delta1")
    if width:
        r.add("ピーク幅(変位パラメータ、δ)", width, 15, filter=_is_phase_or_pdf_param)
    inst = []
    if qdamp:
        inst.append(f"{dataset}:pdf:qdamp")
    if qbroad:
        inst.append(f"{dataset}:pdf:qbroad")
    if inst:
        r.add("装置分解能", inst, 10)
    if coordinates:
        r.add(
            "原子座標",
            [f"{phase}:*:x", f"{phase}:*:y", f"{phase}:*:z"],
            15,
            filter=_is_coordinate_to_refine,
            prepare=_explain_origin_anchors,
        )
    if occupancy:
        r.add("占有率", [f"{phase}:*:occ"], 10, filter=_occupancy_is_refinable)
    r.add("最終(全パラメータ)", [], 30)
    return r
