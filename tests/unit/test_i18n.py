"""表示文字列の翻訳(`kaisetsu.i18n`、日本語 → 英語・中国語)。

ソースの中の `tr("…")` がすべて英語と中国語の辞書にあること、差し込み({name})の名前が訳でも
同じであること、`tr()` に f 文字列を渡していないこと(差し込んだ後の文字列では辞書を引けない)を
確かめる。訳を足し忘れるとここで落ちる。
"""

from __future__ import annotations

import ast
import string
from collections.abc import Iterator
from pathlib import Path

import pytest

from kaisetsu import i18n
from kaisetsu.i18n import catalog, normalize_language, set_language, tr

SRC = Path(__file__).resolve().parents[2] / "src" / "kaisetsu"


@pytest.fixture(autouse=True)
def _restore_language() -> Iterator[None]:
    before = i18n.current_language()
    yield
    set_language(before)


def _tr_calls() -> Iterator[tuple[Path, int, ast.expr]]:
    """ソースの tr(...) の呼び出し(ファイル、行、第 1 引数)。"""
    for path in sorted(SRC.rglob("*.py")):
        if "locales" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            f = node.func
            name = (
                f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            )
            if name == "tr":
                yield path, node.lineno, node.args[0]


def _fields(text: str) -> set[str]:
    try:
        return {f for _lit, f, _spec, _conv in string.Formatter().parse(text) if f}
    except ValueError:  # 差し込みの無い文の { }(format しないのでそのまま出る)
        return set()


def test_tr_and_languages() -> None:
    assert normalize_language("en_US") == "en" and normalize_language("zh-CN") == "zh"
    assert normalize_language("中文") == "zh" and normalize_language(None) == "ja"
    set_language("ja")
    assert tr("精密化(&R)") == "精密化(&R)"
    assert tr("相 {name} です", name="X") == "相 X です"
    set_language("en")
    assert tr("精密化(&R)") == "&Refine"
    assert tr("まだ訳の無い文") == "まだ訳の無い文"  # 辞書に無ければ日本語のまま
    set_language("zh")
    assert tr("精密化(&R)") == "精修(&R)"
    assert (
        tr("中括弧 {x} はそのまま") == "中括弧 {x} はそのまま"
    )  # 差し込みが無ければ format しない


def test_no_f_strings_inside_tr() -> None:
    bad = [
        f"{p.relative_to(SRC)}:{line}" for p, line, a in _tr_calls() if isinstance(a, ast.JoinedStr)
    ]
    assert not bad, "tr() には f 文字列ではなく {name} の雛形を渡す: " + ", ".join(bad)


def test_template_fields_match_keyword_arguments() -> None:
    """tr("…{x}…", x=…) の雛形の差し込み名と、渡しているキーワード引数の名前が一致する。

    f 文字列を雛形に書き換えたときの渡し忘れ・打ち間違いは、その文が表示されるまで KeyError に
    ならないので、ソースで静的に確かめる(**kw で渡しているものは除く)。
    """
    bad: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        if "locales" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and node.args):
                continue
            f = node.func
            name = (
                f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            )
            a = node.args[0]
            if name != "tr" or not (isinstance(a, ast.Constant) and isinstance(a.value, str)):
                continue
            if any(k.arg is None for k in node.keywords):
                continue
            kws = {k.arg for k in node.keywords if k.arg is not None}
            fields = _fields(a.value) if kws else set()
            if fields != kws:
                bad.append(
                    f"{path.relative_to(SRC)}:{node.lineno} {sorted(fields)} != {sorted(kws)}"
                )
    assert not bad, "雛形の差し込みと引数が合わない: " + " | ".join(bad[:10])


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_every_tr_string_is_translated(lang: str) -> None:
    cat = catalog(lang)
    missing = sorted(
        {
            a.value
            for _p, _line, a in _tr_calls()
            if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value not in cat
        }
    )
    assert not missing, f"{lang} の訳が無い文字列 {len(missing)} 個: " + " | ".join(missing[:20])


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_placeholders_match(lang: str) -> None:
    bad = [k for k, v in catalog(lang).items() if _fields(k) != _fields(v)]
    assert not bad, f"{lang} の訳で差し込みの名前が違う: " + " | ".join(bad[:10])


def test_user_guide_per_language() -> None:
    from kaisetsu.userdocs import guide_url, user_guide_dir

    ja = user_guide_dir()
    assert ja is not None and ja.name == "user-guide"
    en = user_guide_dir("en")
    assert en is not None and en.name == "en" and (en / "install.md").is_file()
    assert "/user-guide/en/" in guide_url("en") and "/user-guide/zh/" in guide_url("zh")
    assert guide_url("ja").endswith("/user-guide/getting-started.md")


def test_cli_lang_option_and_restore(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    from kaisetsu.cli import main

    set_language("ja")
    missing = str(tmp_path / "無い.kaisetsu.json")
    assert main(["calc", missing, "--lang", "en"]) == 1  # サブコマンドの後ろでもよい
    assert capsys.readouterr().err.startswith("Error:")
    assert i18n.current_language() == "ja"  # 終わったら戻す
    assert main(["--lang", "zh", "calc", missing]) == 1
    assert capsys.readouterr().err.startswith("错误：")
    assert main(["calc", missing]) == 1
    assert capsys.readouterr().err.startswith("エラー:")


def test_catalogs_have_the_same_keys() -> None:
    en, zh = set(catalog("en")), set(catalog("zh"))
    assert not en ^ zh, "英語と中国語の辞書のキーが違う: " + " | ".join(sorted(en ^ zh)[:10])


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_peak_list_headers_are_translated(lang: str) -> None:
    """説明できないピークの一覧の列名と種類(表から tr に渡すので、上の点検では見つからない)。"""
    from kaisetsu.refine.residual import UNEXPLAINED_LABELS_JA

    japanese = [s for s in UNEXPLAINED_LABELS_JA if not s.isascii() and s != "d (Å)"]
    for text in (*japanese, "未同定", "強度の不一致"):
        assert text in catalog(lang), text
