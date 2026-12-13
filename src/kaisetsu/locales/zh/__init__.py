"""中国語(簡体字)の訳。モジュールを足したら下の一覧にも足す(同じキーは後のモジュールが勝つので、訳をそろえる)。"""

from kaisetsu.locales.zh import (
    base,
    core_other,
    core_refine,
    gui_dialogs1,
    gui_dialogs2,
    gui_main,
)

TRANSLATIONS: dict[str, str] = {}
for _m in (base, core_refine, core_other, gui_main, gui_dialogs1, gui_dialogs2):
    TRANSLATIONS.update(_m.T)
