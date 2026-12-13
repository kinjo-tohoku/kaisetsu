"""英語の訳。モジュールを足したら下の一覧にも足す。"""

from kaisetsu.locales.en import base

TRANSLATIONS: dict[str, str] = {}
for _m in (base,):
    TRANSLATIONS.update(_m.T)
