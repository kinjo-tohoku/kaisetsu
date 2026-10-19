"""Windows の exe に埋め込むバージョン情報(VERSIONINFO リソース)を作る。

kaisetsu.spec が PyInstaller の EXE(version=...) に渡す。未署名でバージョン情報も無い exe は、
ウイルス対策ソフトの機械学習判定(Trend Micro の TROJ.Win32.TRX.XXPE… など)に「怪しい」と
見られやすい(2026-10-19 に v0.1.16 の kaisetsu.exe がウイルスバスターで隔離された)。
会社名・製品名・版・著作権を入れておく。文字列は英語(US)の表として入れる(どのロケールの
エクスプローラでも「詳細」タブに出る)。
"""

from __future__ import annotations

import re
from typing import Any

COMPANY = "Katsuki Kinjo"
PRODUCT = "kaisetsu"
COPYRIGHT = "Copyright (c) 2026 Katsuki Kinjo. MIT License."


def version_tuple(text: str) -> tuple[int, int, int, int]:
    """ "0.1.17" → (0, 1, 17, 0)。

    先頭の「数字をドットでつないだ部分」を 4 つまで使い、足りない分は 0 で埋める
    ("0.2.0rc1" → (0, 2, 0, 0)。rc1 のような接尾辞は無視する)。
    VERSIONINFO の数値版は 16 ビット × 4 なので、それ以上は切り捨てる。
    """
    m = re.match(r"\d+(?:\.\d+)*", text.strip())
    nums = [int(p) for p in m.group(0).split(".")[:4]] if m else []
    nums += [0] * (4 - len(nums))
    return (nums[0], nums[1], nums[2], nums[3])


def version_info(version: str, filename: str, description: str) -> Any:
    """PyInstaller の VSVersionInfo を作る(英語 (US)、Unicode)。

    PyInstaller が無い環境では呼ばない(spec の中からだけ使う)。
    """
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo,
        StringFileInfo,
        StringStruct,
        StringTable,
        VarFileInfo,
        VarStruct,
        VSVersionInfo,
    )

    vt = version_tuple(version)
    strings = [
        StringStruct("CompanyName", COMPANY),
        StringStruct("FileDescription", description),
        StringStruct("FileVersion", version),
        StringStruct("InternalName", filename.rsplit(".", 1)[0]),
        StringStruct("LegalCopyright", COPYRIGHT),
        StringStruct("OriginalFilename", filename),
        StringStruct("ProductName", PRODUCT),
        StringStruct("ProductVersion", version),
    ]
    return VSVersionInfo(
        ffi=FixedFileInfo(
            filevers=vt,
            prodvers=vt,
            mask=0x3F,
            flags=0x0,
            OS=0x40004,  # VOS_NT_WINDOWS32
            fileType=0x1,  # VFT_APP
            subtype=0x0,
            date=(0, 0),
        ),
        kids=[
            StringFileInfo([StringTable("040904B0", strings)]),  # 0409 = en-US、04B0 = Unicode
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ],
    )
