"""ダイアログ共通の小道具: ファイルダイアログのフィルタ、画面に収まらないダイアログのスクロール化。

ノート PC(拡大率 125〜150% で使える高さが 700〜860 px)では、装置や相の設定ダイアログが
画面からはみ出して OK が押せなくなる。`fit_dialog_to_screen` を各ダイアログの最後で呼ぶと、
中身を QScrollArea に移し、OK/キャンセルのボタンだけを常に見える位置に残す。
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QScrollArea, QVBoxLayout, QWidget

from kaisetsu.gui.i18n import tr
from kaisetsu.io.readers import SUPPORTED_EXTENSIONS


def data_file_filter() -> str:
    """回折データのファイルダイアログのフィルタ。

    リーダーが対応する拡張子の一覧(`SUPPORTED_EXTENSIONS`)から作り、メインウィンドウ・
    ウィザード・逐次精密化・Le Bail 一括処理で共用する。ダイアログごとに手で書いていたときは
    ウィザードに .ras / .rasx / .xrdml / .csv が無く、Rigaku や PANalytical のファイルを持った
    初心者が自分のファイルを見つけられなかった(レビュー 2026-10-17 GUI #8)。
    pdCIF(粉末データ入りの .cif)も読めるので足す。
    説明の部分は表示の言語にする(拡張子のパターンは訳さずに差し込む)。
    """
    exts = [".histogramIgor" if e == ".histogramigor" else e for e in SUPPORTED_EXTENSIONS]
    patterns = " ".join(f"*{e}" for e in [*exts, ".cif"])
    return tr("回折データ ({patterns});;すべて (*)", patterns=patterns)


# import した時点の言語で作る。GUI の起動(app.main)は言語を決めてからこのモジュールを読み込む
DATA_FILTER = data_file_filter()


def available_height(widget: QWidget) -> int:
    """ウィジェットが表示される画面の、タスクバーを除いた高さ [論理 px]。"""
    return int(widget.screen().availableGeometry().height())


def fit_dialog_to_screen(
    dialog: QDialog,
    buttons: QWidget | None = None,
    margin: int = 90,
    *,
    needed_height: int | None = None,
    width: int | None = None,
) -> bool:
    """中身が画面より高いダイアログをスクロール領域に入れ、ボタンは常に見えるようにする。

    ダイアログに既に付いているレイアウトをそのまま QScrollArea の中身に移し、
    `buttons`(QDialogButtonBox など)だけを外に出す。収まるときは何もしない。

    Args:
        needed_height: 中身に要る高さ。省略すると sizeHint の高さ。表やログのように伸び縮みする
            部品が入ったダイアログは sizeHint が実際に要る高さよりずっと大きいので、
            minimumSizeHint の高さを渡す
        width: スクロール化したときの中身の幅。省略すると sizeHint の幅

    Returns:
        スクロール化したら True
    """
    hint = dialog.sizeHint()
    limit = available_height(dialog) - margin
    if (hint.height() if needed_height is None else needed_height) <= limit:
        return False
    old = dialog.layout()
    if old is None:
        return False
    if buttons is not None:
        old.removeWidget(buttons)
    content = QWidget()
    content.setLayout(old)  # 既存レイアウトを奪う(Qt が親を付け替える)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(content)
    outer = QVBoxLayout(dialog)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(0)
    outer.addWidget(scroll, 1)
    if buttons is not None:
        row = QHBoxLayout()
        row.setContentsMargins(11, 6, 11, 11)
        row.addWidget(buttons)
        outer.addLayout(row)
    inner = hint.width() if width is None else width
    total = inner + scroll.verticalScrollBar().sizeHint().width() + 8
    dialog.resize(min(total, dialog.screen().availableGeometry().width() - 40), max(limit, 320))
    return True
