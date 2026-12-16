<div align="center">

# kaisetsu

**粉末回折の精密化を、解説つきで。**

いま何をしているか、結果をどう読むかを説明しながら進む、Rietveld / PDF / MEM 解析ソフトです。

日本語 | [English](README.en.md) | [中文](README.zh.md)

[![最新版](https://img.shields.io/github/v/release/kinjo-tohoku/kaisetsu?label=release)](https://github.com/kinjo-tohoku/kaisetsu/releases/latest)
[![CI](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml/badge.svg)](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**[Windows 版をダウンロード](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)** — 無料・管理者権限は不要・MIT ライセンス

![付属のサンプルを「データ → はじめての精密化」で自動解析している画面](docs/images/demo_ja.gif)

付属サンプルのフッ素アパタイト Ca5(PO4)3F（実験室 Cu Kα）。ズレていた計算の線が Rwp 71.7% から 8.4% に落ち着くまで、実際は 1 分ちょっとです（動画は早送り）。<br>
図は観測（点）・計算（線）・差（下の線）、画面の下にログと χ² の推移が出ます。

</div>

## 動画のログを読んでみる

研究室でリートベルト解析を始めるとき、入力ファイルの書式や装置の PC の空き待ちも厄介ですが、いちばん困るのは「数字は出たのに、これでいいのか聞く人がいない」ことです。

上の動画で、kaisetsu が実際に出したログです。

```text
[スケールと背景] 完了: 変数 13  Rwp = 23.172%  χ² = 17.100
[格子定数とピーク位置] 完了: 変数 16  Rwp = 10.775%  χ² = 3.700
[ピーク幅 U, V, X, Y] 完了: 変数 21  Rwp = 9.251%  χ² = 2.729
[原子座標] 完了: 変数 33  Rwp = 8.740%  χ² = 2.441
[変位パラメータ] 完了: 変数 40  Rwp = 8.435%  χ² = 2.277
完了: Rwp = 8.435%  χ² = 2.277
Le Bail(構造なし)の Rwp = 7.39%。Rietveld の 8.44% との差は小さく、残る残差はピーク形状や背景の限界です
注意: h0: 33.06° の反射は観測が計算より強いです(残差は最大ピークの 6%)。占有率・選択配向・第二相の重なりを疑ってください
```

どの段階で Rwp がどれだけ下がったかが順に並び、終わったあとに 2 つの点検が自動で走ります。

- **Le Bail との比較**: 結晶構造を使わずに合わせた下限（7.39%）と自動で比べ、残ったズレが構造モデルのせいか、ピーク形状や背景の限界かを切り分けます。
- **合わないピークの診断**: 計算と食い違う反射があれば、角度と残差の大きさにあわせて、次に疑うべき候補を示します。

## 自分の PC で試してみる

Windows のインストーラを入れれば、自分の PC でそのまま始められます。手元にまだデータがなくても、動画のフッ素アパタイトを含む練習用のサンプルデータが最初から入っています。

1. [Windows 版インストーラ](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)を実行して起動します（管理者権限は不要）。
2. メニューの **データ → はじめての精密化** を開き、**測定データ・CIF・装置** の 3 つを選びます。
3. あとは自動です。スケールと背景 → 格子定数 → ピーク幅 → 原子座標 → 変位パラメータの順に精密化が進みます。

くわしい使い方は[はじめに](docs/user-guide/getting-started.md)を参照してください（アプリの中でも `F1` で読めます）。インストール時に警告が出たときの対処や、macOS / Linux で使う手順は[インストール](docs/user-guide/install.md)にまとめています。

## できること

最初の 1 本が終わったあとも、普段の解析をそのまま続けられます。

- **測定ファイルの読み込み**: Rigaku（`.ras` / `.rasx` / `.asc`）、Bruker（`.raw`）、PANalytical（`.xrdml`）、GSAS、RIETAN、FullProf、テキスト（`.xy` / `.csv` など）をそのまま読み込めます。
- **Rietveld 解析**: 2 相以上の混合物と重量分率、選択配向、表面粗さ、異方的なピークの広がりを扱えます。
- **構造が分からないとき**: Le Bail / Pawley 法で、格子定数とピーク形状だけを先に決められます。
- **残差の点検**: 説明できないピークと広いこぶの候補を、d 値つきで一覧にできます。
- **その先の解析**: PDF（二体分布関数）、MEM の電子密度（VESTA で表示可能）、TOF 中性子、温度変化などの連続データに対応しています。
- **自動化と多言語**: コマンドラインと Python から同じ計算を呼べます。表示は日本語・英語・中国語（簡体字）から選べます。

## 計算結果の検証

同じ公開データを GSAS-II（5.7.4）と同じ手順で精密化し、結果が一致するかを確かめています。PbSO4 のデータでの比較は次のとおりです。

| データ | kaisetsu（Rwp） | GSAS-II（Rwp） |
|---|---|---|
| X 線 | 9.86% | 10.03% |
| 中性子 | 4.34% | 4.35% |

格子定数と原子座標は、X 線・中性子のどちらも誤差の 3 倍以内で一致しました。PDF は `diffpy.pdffit2` と比較しています。検証の記録は [docs/validation](docs/validation) に公開しており、変更のたびに 900 件以上の自動テストが走ります。

## まだできないこと

- **相の同定**: 「何が入っているか」を探す機能はありません。CIF は自分で用意します（無料の [COD](https://www.crystallography.net/cod/) で探せます）。
- **Windows 以外のインストーラ**: macOS や Linux では Python から導入します（[インストール](docs/user-guide/install.md)）。
- **Bruker の `.brml`**: 直接は読めません。`.raw` か `.xy` に書き出してから読み込んでください。
- **磁気構造**: まだ対応していません。
- **バージョン 0.1 台**: まだ発展途上です。おかしな結果が出たときは、[Issues](https://github.com/kinjo-tohoku/kaisetsu/issues) で教えてください。

## コマンドライン・Python・関連ドキュメント

- コマンドラインや Python からの利用、ソースからの実行: [開発者向けの説明](docs/developer.md)
- 今後の計画と設計: [ROADMAP](docs/ROADMAP.md)

## ライセンス

無料・MIT ライセンス（[LICENSE](LICENSE)）なので、会社でも使えます。同梱ライブラリのライセンスは配布物の `THIRD_PARTY_LICENSES.txt`、サンプルデータの出典は [data/public/README.md](data/public/README.md) にあります。
