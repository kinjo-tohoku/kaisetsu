"""精密化パラメータの集合。

各パラメータは名前(例 'PbSO4:cell:a', 'h0:inst:zero', 'h0:PbSO4:scale')、値、
精密化フラグ、上下限、数値微分の刻み、結果の esd を持ち、`setter` でモデルの
オブジェクトに値を書き込む。

拘束(tie)は「従属パラメータ = Σ c_j × 主パラメータ_j + d」の形の線形関係で、
対称性による座標・U_ij の結び付き(y = x、U22 = U11 など)や、
ユーザー定義の等値拘束(占有率の和など)に使う。従属パラメータは精密化変数にならない。
"""

from __future__ import annotations

import fnmatch
import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from kaisetsu.i18n import tr

FloatArray = npt.NDArray[np.float64]


@dataclass
class Tie:
    """線形拘束: value = Σ coeffs[j] × masters[j] + offset。

    auto は、標準の手順が自分で付けた拘束の印(軽い原子の U_iso の共通化)。手順の点検は、主の値が
    決まらなかったときにこの印のある拘束だけを解く。利用者が付けた拘束は解かない。
    """

    masters: tuple[str, ...]
    coeffs: tuple[float, ...]
    offset: float = 0.0
    auto: bool = False

    def __post_init__(self) -> None:
        if len(self.masters) != len(self.coeffs):
            raise ValueError(tr("拘束の主パラメータと係数の数が一致しません"))


@dataclass
class Parameter:
    """1 つの精密化パラメータ。

    Attributes:
        name: 一意な名前
        value: 現在値
        vary: 精密化するか
        min, max: 上下限
        step: 数値微分の刻み(絶対値)
        esd: 直近の精密化で得た標準偏差(未精密化なら None)
        setter: 値をモデルに書き込む関数(None なら値を保持するだけ)
        tie: 線形拘束(あれば vary は無視される)
        locked: 真なら対称性等の理由で動かせない(vary を立てても無視)
        unit: 表示用の単位
        description: 表示用の説明(日本語)
        advanced: 真なら「詳細」扱い(GUI の表では既定で隠す)
        neutral_value: 詳細パラメータがこの値のときは効いていない(隠してよい)。
            None なら値によらず隠す
        initial: 初期値(データ・CIF を読み込んだとき、または設定し直したときの値)。
            「初期値に戻す」で使う。None なら未設定
        min_limit, max_limit: レシピや利用者が `limit` で後から狭めた上下限(None なら無し)。
            既定の上下限(min, max)は `Project.build_parameters` で作り直すたびに決め直すが、
            こちらは作り直しても引き継ぐ
    """

    name: str
    value: float
    vary: bool = False
    min: float = -math.inf
    max: float = math.inf
    step: float = 1.0e-4
    esd: float | None = None
    setter: Callable[[float], None] | None = field(default=None, repr=False)
    tie: Tie | None = None
    locked: bool = False
    unit: str = ""
    description: str = ""
    advanced: bool = False
    neutral_value: float | None = None
    initial: float | None = None
    min_limit: float | None = None
    max_limit: float | None = None

    @property
    def is_free(self) -> bool:
        """精密化変数として扱われるか。"""
        return self.vary and self.tie is None and not self.locked

    def limit(self, *, lower: float | None = None, upper: float | None = None) -> None:
        """上下限を狭める(広げはしない)。モデルを作り直しても引き継がれる。

        `p.min = ...` と直接書いた値は、範囲の変更や背景の設定で `build_parameters` が走ると
        既定に戻る(標準手順が共通化した軽原子 U の「0 以上」が −0.05 に戻っていた。レビュー
        2026-12-12 C-25)。レシピや利用者が意図して狭める上下限はこちらで指定する。
        """
        if lower is not None:
            self.min_limit = lower if self.min_limit is None else max(self.min_limit, lower)
            self.min = max(self.min, self.min_limit)
        if upper is not None:
            self.max_limit = upper if self.max_limit is None else min(self.max_limit, upper)
            self.max = min(self.max, self.max_limit)

    def apply(self) -> None:
        if self.setter is not None:
            self.setter(self.value)

    def __repr__(self) -> str:
        flag = "*" if self.is_free else ("=" if self.tie is not None else " ")
        return f"{flag}{self.name} = {value_text(self.value, self.esd)}"


def value_text(value: float, esd: float | None) -> str:
    """「値 ± esd」。esd があれば、値を esd の有効数字 2 桁目の位まで出す(9.372296 ± 0.000034)。

    以前は値を有効数字 6 桁に丸めていたので、結果の要約の格子定数が esd より粗い桁で出た
    (9.3723 ± 3.43e-05。a が 10 Å を超えると丸めの誤差が esd を超える)。esd が無い値と、
    小数で書くと長くなる値(1e-4 より小さい、esd が 1e-9 より小さい)は今までどおり。
    """
    if esd is None:
        return f"{value:.6g}"
    usable = math.isfinite(value) and math.isfinite(esd) and esd > 0.0
    if not usable or (value != 0.0 and abs(value) < 1e-4):
        return f"{value:.6g} ± {esd:.3g}"
    decimals = max(-math.floor(math.log10(esd)) + 1, 0)
    if decimals > 9:
        return f"{value:.6g} ± {esd:.3g}"
    return f"{value:.{decimals}f} ± {esd:.{decimals}f}"


class ParameterSet:
    """順序付きのパラメータ集合。"""

    def __init__(self, params: Iterable[Parameter] = ()) -> None:
        self._params: dict[str, Parameter] = {}
        for p in params:
            self.add(p)

    # ------------------------------------------------------------------
    # 追加・参照
    # ------------------------------------------------------------------
    def add(self, param: Parameter) -> Parameter:
        if param.name in self._params:
            raise ValueError(tr("パラメータ名が重複しています: {name}", name=param.name))
        self._params[param.name] = param
        return param

    def __getitem__(self, name: str) -> Parameter:
        try:
            return self._params[name]
        except KeyError:
            raise KeyError(tr("パラメータ {name!r} はありません", name=name)) from None

    def __contains__(self, name: object) -> bool:
        return name in self._params

    def __iter__(self) -> Iterator[Parameter]:
        return iter(self._params.values())

    def __len__(self) -> int:
        return len(self._params)

    def names(self) -> list[str]:
        return list(self._params)

    def select(self, *patterns: str) -> list[Parameter]:
        """glob パターン(例 'h0:bkg:*', '*:cell:*')に一致するパラメータを返す。"""
        out: list[Parameter] = []
        for p in self._params.values():
            if any(fnmatch.fnmatchcase(p.name, pat) for pat in patterns):
                out.append(p)
        return out

    def remove(self, name: str) -> None:
        del self._params[name]

    # ------------------------------------------------------------------
    # 精密化フラグ
    # ------------------------------------------------------------------
    def vary(self, *patterns: str, value: bool = True) -> list[str]:
        """パターンに一致するパラメータの vary を設定し、対象の名前を返す。"""
        hit = self.select(*patterns)
        if not hit:
            raise KeyError(
                tr("パターン {patterns} に一致するパラメータがありません", patterns=patterns)
            )
        names = []
        for p in hit:
            if p.tie is None and not p.locked:
                p.vary = value
                names.append(p.name)
        return names

    def fix(self, *patterns: str) -> list[str]:
        return self.vary(*patterns, value=False)

    def fix_all(self) -> None:
        for p in self._params.values():
            p.vary = False

    def free(self) -> list[Parameter]:
        """精密化変数(vary かつ拘束・ロック無し)を順序通りに返す。"""
        return [p for p in self._params.values() if p.is_free]

    def free_names(self) -> list[str]:
        return [p.name for p in self.free()]

    # ------------------------------------------------------------------
    # 拘束
    # ------------------------------------------------------------------
    def tie(
        self,
        name: str,
        masters: str | Iterable[str],
        coeffs: float | Iterable[float] = 1.0,
        offset: float = 0.0,
        *,
        auto: bool = False,
    ) -> None:
        """name を主パラメータに線形拘束する(auto は `Tie.auto`)。

        主パラメータに従属パラメータは選べない。name がすでに別の拘束の主になっていてもよい
        (立方晶の a を別の相の a や占有率に連動させると b, c ← a ← … の連鎖になる。評価は
        `evaluate_ties` が主の側から順に行う)。自分自身への拘束は、評価のたびに値が変わって
        発散するので断る(レビュー 2026-12-16 RA-5)。
        """
        m = (masters,) if isinstance(masters, str) else tuple(masters)
        c = (
            (float(coeffs),) * len(m)
            if isinstance(coeffs, int | float)
            else tuple(float(v) for v in coeffs)
        )
        if name in m:
            raise ValueError(tr("パラメータ {name!r} を自分自身には拘束できません", name=name))
        for mm in m:
            if mm not in self._params:
                raise KeyError(tr("主パラメータ {name!r} はありません", name=mm))
            if self._params[mm].tie is not None:
                raise ValueError(
                    tr("拘束の連鎖はできません: {name!r} はすでに従属パラメータです", name=mm)
                )
        p = self[name]
        p.tie = Tie(m, c, offset, bool(auto))
        p.vary = False
        self._evaluate_tie(p)

    def untie(self, name: str) -> None:
        self[name].tie = None

    def _evaluate_tie(self, p: Parameter) -> None:
        assert p.tie is not None
        v = p.tie.offset
        for m, c in zip(p.tie.masters, p.tie.coeffs, strict=True):
            v += c * self._params[m].value
        p.value = v

    def evaluate_ties(self) -> None:
        """従属パラメータの値を主パラメータから決め直す。

        従属パラメータが別の拘束の主でもある連鎖(b ← a ← c)では、並び順に 1 回評価するだけだと、
        a より前に並んだ b が 1 つ前の a の値で決まって食い違う。値が変わらなくなるまで繰り返す
        (連鎖の深さは拘束の数を超えない。連鎖が無ければ 2 回目は確認だけ。レビュー 2026-12-16
        RA-5)。
        """
        tied = [p for p in self._params.values() if p.tie is not None]
        for _ in range(len(tied)):
            changed = False
            for p in tied:
                before = p.value
                self._evaluate_tie(p)
                changed = changed or p.value != before
            if not changed:
                break

    # ------------------------------------------------------------------
    # ベクトル入出力
    # ------------------------------------------------------------------
    def vector(self) -> FloatArray:
        """精密化変数の値ベクトル。"""
        return np.array([p.value for p in self.free()], dtype=np.float64)

    def bounds(self) -> tuple[FloatArray, FloatArray]:
        fr = self.free()
        return (
            np.array([p.min for p in fr], dtype=np.float64),
            np.array([p.max for p in fr], dtype=np.float64),
        )

    def steps(self) -> FloatArray:
        return np.array([p.step for p in self.free()], dtype=np.float64)

    def set_vector(self, values: npt.ArrayLike, apply: bool = True) -> None:
        """精密化変数に値を入れ、拘束を評価し、モデルに書き込む。"""
        fr = self.free()
        vals = np.asarray(values, dtype=np.float64).ravel()
        if len(vals) != len(fr):
            raise ValueError(f"ベクトル長 {len(vals)} が精密化変数の数 {len(fr)} と一致しません")
        for p, v in zip(fr, vals, strict=True):
            p.value = float(v)
        self.evaluate_ties()
        if apply:
            self.apply_all()

    def apply_all(self) -> None:
        for p in self._params.values():
            p.apply()

    def set_esd(self, esd: npt.ArrayLike, cov: npt.ArrayLike | None = None) -> None:
        """精密化変数の esd を入れ、拘束されたパラメータへ伝播する。

        cov(精密化変数の共分散行列、`free()` の順)を与えると、従属パラメータの分散は
        c^T C c で求める。主パラメータが 2 個以上の拘束(3 種以上の混合サイトの占有率など)で
        主どうしの共分散を無視すると esd を過大・過小に見積もる(レビュー 2026-10-18 M6)。
        与えなければ、または形が合わなければ対角だけの Σ (c_i σ_i)²。
        """
        fr = self.free()
        e = np.asarray(esd, dtype=np.float64).ravel()
        c_mat = None if cov is None else np.asarray(cov, dtype=np.float64)
        if c_mat is not None and c_mat.shape != (len(fr), len(fr)):
            c_mat = None
        index = {p.name: k for k, p in enumerate(fr)}
        for p in self._params.values():
            p.esd = None
        for p, v in zip(fr, e, strict=True):
            p.esd = float(v)
        for p in self._params.values():
            if p.tie is None:
                continue
            terms: list[tuple[str, float, float]] = []
            for m, c in zip(p.tie.masters, p.tie.coeffs, strict=True):
                me = self._params[m].esd
                if me is not None:
                    terms.append((m, float(c), me))
            if c_mat is not None and terms and all(m in index for m, _, _ in terms):
                idx = [index[m] for m, _, _ in terms]
                cvec = np.array([c for _, c, _ in terms])
                var = float(cvec @ c_mat[np.ix_(idx, idx)] @ cvec)
            else:
                var = sum((c * me) ** 2 for _, c, me in terms)
            p.esd = math.sqrt(var) if var > 0 else None

    # ------------------------------------------------------------------
    def summary(self, only_varied: bool = False) -> str:
        lines = []
        for p in self._params.values():
            if only_varied and not (p.is_free or (p.tie is not None and p.esd)):
                continue
            lines.append(repr(p) + (f"  [{p.unit}]" if p.unit else ""))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"ParameterSet({len(self)} params, {len(self.free())} free)"
