"""表示文字列の訳(`kaisetsu.i18n.tr` が引く辞書)。

言語ごとのパッケージ(`en`、`zh`)に、元のソースの場所ごとのモジュールを置き、各モジュールの
辞書 `T`(日本語 → その言語)を `TRANSLATIONS` にまとめる。訳語は docs/i18n-glossary.md。
PyInstaller が見つけられるよう、まとめるモジュールは各パッケージの __init__ で名前を書いて import する。
"""
