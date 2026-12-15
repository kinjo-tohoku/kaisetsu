<div align="center">

# kaisetsu

**データと CIF を選んだら、あとは見ているだけ。**

何をしているかを解説しながら進む、粉末回折のリートベルト解析ソフトです。

[![最新版](https://img.shields.io/github/v/release/kinjo-tohoku/kaisetsu?label=release)](https://github.com/kinjo-tohoku/kaisetsu/releases/latest)
[![CI](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml/badge.svg)](https://github.com/kinjo-tohoku/kaisetsu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

### [Windows 版をダウンロード](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)

無料・管理者権限は要りません

日本語 | [English](README.en.md) | [中文](README.zh.md)

![付属のサンプルを「はじめての精密化」で自動解析しているところ](docs/images/demo_ja.gif)

付属のサンプル(蛍石燐灰石、実験室の Cu Kα)を解析しているところです。動画は早送りで、実際は 1 分ちょっとかかります。<br>
Rwp が下がっていくのを眺めるのは、けっこう楽しいです。

</div>

## こんな人のために作りました

- 入力ファイルの書き方を調べているうちに、1 日が終わった
- 解析ソフトは装置の PC にしか入っていなくて、空くのを待っている
- 教えてくれるはずだった先輩は、もう卒業した
- 「Rwp が下がらないんですけど」と聞ける人が近くにいない
- 動いたのはいいけれど、いま何をやっているのか分からない

1 つでも当てはまったら、たぶん合います。

## はじめかたは 3 手順

1. **入れる**。[インストーラ](https://github.com/kinjo-tohoku/kaisetsu/releases/latest/download/kaisetsu-windows-setup.exe)を実行します。
2. **選ぶ**。「データ → はじめての精密化」で、測定データ・CIF・装置の 3 つを選びます。
3. **見る**。スケールと背景 → 格子定数 → ピーク幅 → 原子座標 → 変位パラメータの順に、自動で進みます。

自分のデータがまだ無くても大丈夫です。練習用のサンプルが一緒に入っています(上の動画はその 1 つ)。

- くわしい使い方: [はじめに](docs/user-guide/getting-started.md)(アプリの中でも F1 で読めます)
- インストールで警告が出たとき、Mac / Linux で使うとき: [インストール](docs/user-guide/install.md)

## 名前のとおり、解説します

kaisetsu は黙って数字だけを出しません。いま何を動かしているか、結果をどう読めばいいかをログに書きます。上の動画の解析では、こう出ます。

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

最後の 2 行が見どころです。合わせ終わったあとに「構造を使わずに合わせたら、どこまで下がるか」を自動で比べて、残ったズレが構造のせいか、ピークの形のせいかを言います。合っていないピークがあれば、次にどこを疑えばいいかも言います。

## できること

- **測定ファイルをそのまま読む**: Rigaku(.ras / .rasx / .asc)、Bruker(.raw)、PANalytical(.xrdml)、GSAS、RIETAN、FullProf、テキスト(.xy / .csv など)
- **Rietveld 解析**: 2 相以上の混合物と重量分率、選択配向、表面粗さ、異方的なピークの広がり
- **構造が分からないとき**: Le Bail / Pawley で、格子定数とピークの形だけを決める
- **残ったズレの点検**: 説明できないピークと広いこぶの候補を、d 値つきで一覧にする
- **その先**: PDF(二体分布関数)、MEM の電子密度(VESTA で表示)、TOF 中性子、温度変化などの連続データ
- **まとめて処理**: コマンドラインと Python から同じ計算を呼べる
- **日本語・英語・中国語**の表示
- **無料**。MIT ライセンスなので、会社でも使えます

## まだできないこと

先に言っておきます。

- 「何が入っているか」を探す相の同定はしません。CIF は自分で用意します(無料の [COD](https://www.crystallography.net/cod/) で探せます)
- Windows 以外にはインストーラがありません(Python から入れられます。[インストール](docs/user-guide/install.md))
- Bruker の .brml は読めません(.raw か .xy に書き出してください)
- 磁気構造には対応していません
- 版はまだ 0.1 台です。おかしな結果が出たら [Issues](https://github.com/kinjo-tohoku/kaisetsu/issues) で教えてください

## 数字は合っているの?

同じデータを、定番の GSAS-II(5.7.4)と同じ手順で精密化して比べています。PbSO4 の公開データでは次のとおりです。

| | kaisetsu の Rwp | GSAS-II の Rwp |
|---|---|---|
| X 線 | 9.86% | 10.03% |
| 中性子 | 4.34% | 4.35% |

格子定数と原子座標は、どちらも誤差の 3 倍以内で一致しました。PDF は diffpy.pdffit2 と比べています。記録は [docs/validation](docs/validation) にあり、900 件以上の自動テストが変更のたびに走ります。

## もっと使う

- コマンドライン、Python から使う、ソースから動かす: [開発者向けの説明](docs/developer.md)
- これからの計画と設計: [ROADMAP](docs/ROADMAP.md)

## ライセンス

MIT([LICENSE](LICENSE))。同梱ライブラリのライセンスは配布物の `THIRD_PARTY_LICENSES.txt`、サンプルデータの出典は [data/public/README.md](data/public/README.md) にあります。
