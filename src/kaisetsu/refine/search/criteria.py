"""自動探索の採否: Hamilton の R 因子比検定(有効データ数で)と物理的な妥当性(ROADMAP Phase 8)。

- 変数を足す手: Σw(y_o − y_c)² の相対改善が F 検定の閾値 F(b, ν; α) × b / ν 以上なら有意
  (Hamilton の R 因子比検定と同じ。b は増えた変数の数、ν は自由度)。粉末の残差は隣どうしが
  強く相関しているので、ν にはデータ点の数ではなく有効データ数(`Assessment.n_eff`)を使う。
  点の数のまま(ν ≈ 1 万)だと閾値は 0.1% 程度になり、どんな変数でも採ってしまう。さらに、
  足した変数 1 つあたり 3% の実用上の下限(PRACTICAL_GAIN)を設ける。
- 変数の数が同じ手(向きの取り替えなど): Σw(y_o − y_c)² が 0.1% 以上下がれば採る。
- 変数を減らす手(決まらない変数の固定など): 悪化が有意でなく、問題が 1 つ以上解けたときだけ採る。
- 前に採った手をやめる手(drop。r が 1 に戻った選択配向など): 悪化が「その変数を今足すなら要る
  改善」(上の検定と実用上の下限)に届かなければ採る。問題が解けなくてもよい(後から採った別の補正で
  要らなくなった変数を外す。変数を足す手の採否と同じ物差しで、足したり外したりが行き来しない)。
- どの手でも、物理的にあり得ない値・決まらない変数(`Issue.hard`)が新しく出たら採らない。
  ただし前から動かしていた変数の「決まらない」は除く(境目を行き来するだけのことが多い)。

出典: W. C. Hamilton, Acta Cryst. 18, 502-510 (1965)(R 因子比の有意性検定)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from kaisetsu.i18n import tr

if TYPE_CHECKING:
    from kaisetsu.refine.search.assess import Assessment

#: 有意水準(標準手順の位置補正の比検定 POSITION_F_CRIT = 10 は ν が大きいとき α ≈ 0.002 に相当)
ALPHA = 0.01
#: 変数の数が同じ手で「良くなった」とみなす Σw(y_o − y_c)² の相対改善
SAME_SIZE_GAIN = 1e-3
#: 自由度の下限(有効データ数がとても小さいときに検定が壊れないように)
MIN_DOF = 10.0
#: 変数を足す手の実用上の下限: 足した変数 1 つあたりの Σw(y_o − y_c)² の相対改善(Rwp で約 1.5%)。
#: 有効データ数で検定しても、粉末の Rietveld では系統誤差(形・強度の小さな合わなさ)を
#: 吸うだけの変数が「有意」になる(PbSO4 の実験室 X 線: 配向の軸 (010) でも (001) でも残差が
#: 3% 減、DyAl2: 背景の 4 項で Rwp 0.03 ポイント)。標準手順の試行の下限(Kα2 なし 0.3 ポイント、
#: ハンプ 3 変数で 0.5 ポイント)と同じ程度にする
PRACTICAL_GAIN = 0.03
#: Rwp(比率)がこれ以下なら、計算から作った雑音の無いデータとの完全一致とみなす。残っているのは
#: 最小二乗の打ち切りと丸めの誤差で(出発の値をずらして解き直すと 10⁻⁸ くらいで止まる)、完全一致
#: どうしの大小に意味は無い。測ったデータの Rwp はこれよりずっと大きい
EXACT_RWP = 1e-6


def reduction(gain: float) -> float:
    """相対改善 (前 − 後) / 後 を、前の残差に対する減りの割合 (前 − 後) / 前 に直す(表示用)。

    検定は (前 − 後) / 後 で比べるが(F 統計量の形)、そのまま「残差 x% 減」と出すと、大きく
    良くなったときに 100% を超える(Rwp 7.80 → 4.29% で 231%。前に対する減りは 70%)。単調な
    換算なので、改善と基準の両方をこれで直しても大小は変わらない。後の残差が 0 なら相対改善は
    無限大で、減りの割合は 1(100% 減)。
    """
    if math.isinf(gain) and gain > 0.0:
        return 1.0
    return gain / (1.0 + gain) if gain > -1.0 else gain


def f_critical(b: int, dof: float, alpha: float = ALPHA) -> float:
    """F 分布の上側 α 点 F(b, dof; α)。"""
    from scipy.stats import f

    return float(f.ppf(1.0 - alpha, max(int(b), 1), max(float(dof), 1.0)))


@dataclass(frozen=True)
class Verdict:
    """試行 1 つの判定。"""

    accepted: bool
    reason: str
    #: 解けた hard な問題の数
    resolved: int
    #: Σw(y_o − y_c)² の相対改善(正なら良くなった)
    gain: float
    #: 新しく出た hard な問題の説明
    new_problems: tuple[str, ...] = ()


def thresholds(
    before: Assessment, after: Assessment, b: int, alpha: float = ALPHA
) -> tuple[float, float]:
    """変数を b 個足す手に要る Σw(y_o − y_c)² の相対改善(検定だけの値, 実用上の下限も入れた値)。"""
    dof = max(min(before.n_eff, after.n_eff) - max(before.n_free, after.n_free), MIN_DOF)
    need_stat = f_critical(b, dof, alpha) * b / dof
    return need_stat, max(need_stat, PRACTICAL_GAIN * b)


def is_exact(ssq: float, rwp: float) -> bool:
    """計算から作った雑音の無いデータとの完全一致か(`EXACT_RWP`)。"""
    return ssq <= 0.0 or (math.isfinite(rwp) and rwp <= EXACT_RWP)


def relative_increase(base_ssq: float, base_rwp: float, ssq: float, rwp: float) -> float:
    """基準(base)に対する残差二乗和の増加の割合 (ssq − base_ssq) / base_ssq。

    どちらも完全一致なら 0。基準の残差だけがちょうど 0 なら、割れないので無限大。
    """
    if is_exact(base_ssq, base_rwp) and is_exact(ssq, rwp):
        return 0.0
    return (ssq - base_ssq) / base_ssq if base_ssq > 0.0 else math.inf


def judge(
    before: Assessment, after: Assessment, *, alpha: float = ALPHA, drop: bool = False
) -> Verdict:
    """試行の前 (before) と後 (after) を比べて採否を決める。

    drop: 前に採った手をやめる手(変数を減らす)。悪化が、その変数を今足すなら要る改善に届かなければ
        採る(問題が解けなくてもよい)。
    """
    # 残差がちょうど 0 なのは完全一致(計算から作った雑音の無いデータ)で、計算の失敗ではない
    if (
        not math.isfinite(after.ssq)
        or after.ssq < 0.0
        or not math.isfinite(before.ssq)
        or before.ssq < 0.0
    ):
        return Verdict(False, tr("計算が壊れた(残差が数でない)"), 0, float("nan"))
    b = after.n_free - before.n_free
    # 前から動かしていた変数が「決まらない」の境目を行き来するのは止める理由にしない(Sb2Te3: 際どい
    # V が配向の試行のたびに引っかかり、Rwp 10.51 → 9.72% の手を全部捨てていた)。残った問題として
    # 次の評価で「固定」の手が扱う。新しく動かした変数が決まらないのは止める
    new = {
        k
        for k in after.hard_keys - before.hard_keys
        if not (k[0] == "undetermined" and k[1] in before.free)
    }
    resolved = len(before.hard_keys - after.hard_keys)
    gain = relative_increase(after.ssq, after.rwp, before.ssq, before.rwp)
    if new:
        msgs = tuple(i.message for i in after.issues if i.key in new)
        reason = tr("あり得ない値・決まらない変数が出た({problems})", problems="; ".join(msgs[:2]))
        return Verdict(False, reason, resolved, gain, msgs)
    dof = max(min(before.n_eff, after.n_eff) - max(before.n_free, after.n_free), MIN_DOF)
    if b > 0:
        need_stat, need = thresholds(before, after, b, alpha)
        if gain >= need:
            reason = tr(
                "有意に改善(残差 {gain:.2f}% 減、必要 {need:.2f}%)",
                gain=100 * reduction(gain),
                need=100 * reduction(need),
            )
            return Verdict(True, reason, resolved, gain)
        if need_stat >= PRACTICAL_GAIN * b:
            reason = tr(
                "改善が足りない(残差の減少 {gain:+.2f}%、有意の基準 {need:.2f}%)",
                gain=100 * reduction(gain),
                need=100 * reduction(need),
            )
        else:
            reason = tr(
                "改善が足りない(残差の減少 {gain:+.2f}%、実用上の下限の基準 {need:.2f}%)",
                gain=100 * reduction(gain),
                need=100 * reduction(need),
            )
        return Verdict(False, reason, resolved, gain)
    if b == 0:
        if gain >= SAME_SIZE_GAIN or (resolved > 0 and gain > -SAME_SIZE_GAIN):
            reason = tr("良くなった(残差 {gain:.2f}% 減)", gain=100 * reduction(gain))
            return Verdict(True, reason, resolved, gain)
        reason = tr("良くならない(残差の減少 {gain:+.2f}%)", gain=100 * reduction(gain))
        return Verdict(False, reason, resolved, gain)
    # loss = (after − before) / before。gain から求める形を変えない(引き算から求め直すと丸めの差で、
    # 基準ちょうどの悪化の採否が変わる)
    if before.ssq > 0.0 and after.ssq > 0.0 and gain != 0.0:
        loss = -gain * after.ssq / before.ssq
    else:
        loss = relative_increase(before.ssq, before.rwp, after.ssq, after.rwp)
    if drop:
        _stat, keep = thresholds(after, before, -b, alpha)
        if loss < keep:
            reason = tr(
                "やめても有意に悪くならない(残差の増加 {loss:+.2f}%、足すなら要る改善 {need:.2f}%)",
                loss=100 * loss,
                need=100 * keep,
            )
            return Verdict(True, reason, resolved, gain)
        reason = tr(
            "やめると悪くなる(残差の増加 {loss:+.2f}%、足すなら要る改善 {need:.2f}%)",
            loss=100 * loss,
            need=100 * keep,
        )
        return Verdict(False, reason, resolved, gain)
    need = f_critical(-b, dof, alpha) * (-b) / dof
    if resolved > 0 and loss < need:
        reason = tr(
            "変数を減らしても有意に悪くならず、問題が {n} つ解けた(残差の増加 {loss:+.2f}%)",
            n=resolved,
            loss=100 * loss,
        )
        return Verdict(True, reason, resolved, gain)
    if resolved == 0:
        return Verdict(False, tr("変数を減らしても解ける問題が無い"), resolved, gain)
    reason = tr("減らすと有意に悪くなる(残差の増加 {loss:+.2f}%)", loss=100 * loss)
    return Verdict(False, reason, resolved, gain)
