"""表示する文字列の翻訳(日本語 → 英語・中国語(簡体字))。Qt に依存しない。

日本語の文字列をそのままキーにする簡易方式:

    tr("保存")                                   # → "Save" / "保存"
    tr("相 {name} を追加しました", name=name)     # 値を差し込む(キーは差し込む前の雛形)
    tr("Rwp {rwp:.2f}%", rwp=100 * r)            # 書式指定も使える

- 値を差し込むときは f 文字列ではなく、名前付きの差し込み({name})を書いた雛形をキーにする
  (f 文字列だと差し込んだ後の文字列がキーになり、辞書で引けない)。差し込みが無いときは
  format しないので、文中の { } はそのまま出る。差し込みがあるときに { } を文字として出すなら
  {{ }} と書く。
- 辞書に無い文字列は日本語のまま返す(未翻訳でも動く)。訳は `kaisetsu.locales.en` /
  `kaisetsu.locales.zh` の TRANSLATIONS。訳語は docs/i18n-glossary.md にそろえる。
- 言語は `set_language`。GUI は設定 "language" と起動時の --lang、CLI は --lang と環境変数
  KAISETSU_LANG で決める。精密化のログや診断の文もこの言語で作られる(作った時点の言語で残る)。
"""

from __future__ import annotations

import os
from typing import Any

#: 対応する言語(表示順)
LANGUAGES: tuple[str, ...] = ("ja", "en", "zh")
#: 言語の名前(その言語での表記。言語の切り替えメニューに出す)
LANGUAGE_NAMES: dict[str, str] = {"ja": "日本語", "en": "English", "zh": "中文(简体)"}
#: 言語を決める環境変数(CLI、GUI の既定)
LANG_ENV = "KAISETSU_LANG"

_LANG = "ja"
_CATALOGS: dict[str, dict[str, str]] = {}


def normalize_language(lang: str | None) -> str:
    """ "en" / "English" / "en_US" → "en"、"zh" / "zh_CN" / "cn" → "zh"、それ以外は "ja"。"""
    s = str(lang or "").strip().lower().replace("-", "_")
    if s.startswith("en"):
        return "en"
    if s.startswith("zh") or s in ("cn", "chs", "chinese", "中文"):
        return "zh"
    return "ja"


def set_language(lang: str | None) -> str:
    """表示の言語を切り替え、正規化した言語コードを返す。"""
    global _LANG
    _LANG = normalize_language(lang)
    return _LANG


def current_language() -> str:
    return _LANG


def language_from_env() -> str | None:
    """環境変数 KAISETSU_LANG の言語(無ければ None)。"""
    v = os.environ.get(LANG_ENV)
    return normalize_language(v) if v else None


def catalog(lang: str) -> dict[str, str]:
    """言語の辞書(日本語 → その言語)。日本語なら空。"""
    lang = normalize_language(lang)
    if lang == "ja":
        return {}
    if lang not in _CATALOGS:
        if lang == "en":
            from kaisetsu.locales.en import TRANSLATIONS
        else:
            from kaisetsu.locales.zh import TRANSLATIONS
        _CATALOGS[lang] = TRANSLATIONS
    return _CATALOGS[lang]


def tr(text: str, /, **values: Any) -> str:
    """日本語の文字列を今の言語にする。values があれば雛形に差し込む。"""
    s = text if _LANG == "ja" else catalog(_LANG).get(text, text)
    return s.format(**values) if values else s


__all__ = [
    "LANGUAGES",
    "LANGUAGE_NAMES",
    "LANG_ENV",
    "catalog",
    "current_language",
    "language_from_env",
    "normalize_language",
    "set_language",
    "tr",
]
