"""GUI の文字列の翻訳。本体は Qt に依存しない `kaisetsu.i18n`(ここは以前からの import 先の別名)。

日本語の文字列をキーにして `tr("保存")`、値を差し込むなら `tr("相 {name}", name=name)`。
言語は日本語・英語・中国語(簡体字)。訳は `kaisetsu.locales.en` / `kaisetsu.locales.zh`。
"""

from __future__ import annotations

from kaisetsu.i18n import (
    LANGUAGE_NAMES,
    LANGUAGES,
    current_language,
    normalize_language,
    set_language,
    tr,
)

__all__ = [
    "LANGUAGES",
    "LANGUAGE_NAMES",
    "current_language",
    "normalize_language",
    "set_language",
    "tr",
]
