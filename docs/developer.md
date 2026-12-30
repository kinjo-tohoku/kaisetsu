# 開発者向けの説明

コマンドラインと Python からの使い方、ソースからの動かし方をまとめる。画面からの使い方は
[はじめに](user-guide/getting-started.md)、計画と設計は [ROADMAP](ROADMAP.md)。

## 現在の状態

- Phase 0(基盤)、Phase 1(結晶学コア: 格子・空間群・CIF・散乱因子・反射生成・構造因子)、
  Phase 2(パターン計算: TCH pseudo-Voigt、FCJ 非対称、Kα 二重線、LP・選択配向・吸収・試料変位、
  Chebyshev 背景、GSAS/Bruker/Rigaku/PANalytical リーダー)、Phase 3(精密化エンジン: パラメータと対称拘束、
  最小二乗、R 因子、Le Bail、Pawley、レシピ、プロジェクトファイル、スクリプト API)、
  Phase 4(日本語 GUI)、Phase 5(PDF: I(Q)→G(r) 変換と PDFfit2 相当の実空間フィット)、
  Phase 6(MEM 電子密度・核密度、MPF、VESTA 出力)が完了。TOF 中性子(GSAS 型プロファイル、POWGEN データで検証)も使える。
- 外部ソフトとの突き合わせ: GSAS-II 5.7.4(Rietveld)
  [Phase 1](validation/phase1_structure_factors.md)、[Phase 2](validation/phase2_pattern.md)、
  [Phase 3](validation/phase3_refinement.md)、diffpy.pdffit2 1.6.0(PDF)
  [Phase 5](validation/phase5_pdf.md)、MEM の合成・実データ検証 [Phase 6](validation/phase6_mem.md)、
  GSAS-II と FullProf.2k 8.50(磁気構造)[磁気構造](validation/magnetic_structure.md)
- 実行例: `uv run python examples/refine_sample_data.py fap|lab6|garnet|nac|ni_pdf`、
  `uv run python examples/mem_pbso4.py --mpf 2`

## ソースから動かす

```powershell
uv sync                       # 依存のインストール(GUI の PySide6 / pyqtgraph / matplotlib も入る)
uv run kaisetsu-gui           # GUI(または uv run python -m kaisetsu.gui)
uv run kaisetsu-gui --lang en # 英語の表示(zh で中国語。表示 → 言語 でも選べる)
uv run pytest                 # テスト(GSAS-II 参照値があれば突き合わせも実行)
uv run python tools/pytest_shards.py   # 同じテストを 4 組に分けて同時に走らせる(CI と同じ)
                              # (--timeout 分 を付けると、終わらない組を打ち切って出力を出す)
uv run ruff check . ; uv run ruff format --check . ; uv run mypy
uv run python validation/gsas2/run_gsas2.py   # GSAS-II で参照値を再生成(gsas2main が必要)
uv run python validation/fullprof/magnetic_reference.py   # FullProf で磁気 F² の参照値を再生成
                              # (FullProf Suite が必要。場所は KAISETSU_FULLPROF_DIR)
uv run python tools/d1b_to_xye.py in.dat out.xye   # ILL の D1B / D20 の古い形式を 3 列のテキストに直す
./packaging/build_windows.ps1 # PyInstaller + Inno Setup でインストーラと zip を作る(dist/)
```

Windows のコンソールで日本語が化ける場合は `$env:PYTHONUTF8 = "1"` を設定する。
GUI の依存(PySide6 / pyqtgraph / matplotlib)だけを足すときは `uv sync --extra gui`。

## コマンドライン

GUI で保存したプロジェクトを端末から精密化できる(インストーラ版は `kaisetsu-cli.exe`、
Python で入れた場合は `kaisetsu` / `python -m kaisetsu`)。

```
kaisetsu refine sample.kaisetsu.json --csv pattern.csv --cif refined.cif
kaisetsu search sample.kaisetsu.json
kaisetsu lattice map_*.xy --cif CeO2.cif --preset synchrotron --csv cells.csv
kaisetsu sequence start.kaisetsu.json T*.xy --csv seq.csv
kaisetsu --help
```

`--lang en` / `--lang zh`(または環境変数 `KAISETSU_LANG`)で、ログ・注意・要約が英語・中国語になる
(書き出す CSV の列名は言語によらず同じ)。

### 結果を JSON で受け取る(`--json`)

`refine`、`check`、`calc`、`search`、`scan`、`lattice`、`sequence` の 7 つは、`--json` を付けると結果を
1 つの JSON オブジェクトとして標準出力に出す。他のプログラムから呼ぶときに使う。

```
kaisetsu refine sample.kaisetsu.json --json > result.json
kaisetsu check sample.kaisetsu.json --json -q > check.json
kaisetsu lattice map_*.xy --cif CeO2.cif --preset synchrotron --json -q > cells.json
```

- 標準出力は JSON だけ。経過、`-v` のログ、結果の表示、保存の通知、エラーは標準エラーに出す。
  `-q` は、`--json` が無いときと同じく経過を出さない。
- JSON は ASCII だけで書く。日本語などは `\u8a08` の形になり、JSON として読むと元の文字に戻る。端末や
  呼び出す側のプログラムの文字コードによらず、そのまま読める。
- Windows PowerShell 5.1 の `>` は、ファイルを UTF-16 で書く。ほかのプログラムで開くファイルにするときは、
  `kaisetsu refine sample.kaisetsu.json --json | Set-Content -Encoding ascii result.json` とする
  (コマンドプロンプトと PowerShell 7 の `>` は、そのままでよい)。
- 計算結果、保存するファイル、終了コードは `--json` の有無で変わらない。
  - 0: 正常に終わった(収束しなかったときも 0。`converged` で見分ける)
  - 1: 実行時のエラー(ファイルが無い、書き出せないなど)。`refine --recipe current`、
    `search --initial current`、`sequence` で動かすパラメータが無いときと、`lattice` で装置の指定が
    無いときも 1。`lattice` と `sequence` で、最後まで処理したが失敗したデータがあるときも 1
  - 2: 引数や前提の誤り。`check` と `scan` で、動かすパラメータが無いときも 2
  - 130: 中断した
- 0 以外で終わったときは、標準出力は空。ただし `lattice` と `sequence` は、失敗したデータがあって
  終了コードが 1 のときも JSON を出す(全部失敗しても出す)。失敗した行は `ok` が `false`、`rwp` と
  `chi2` が `null` で、`message` に理由が入る。
- キーの名前は `--lang` によらず同じ。`warnings` や `message` などの文は表示の言語になる。
- 該当しない項目と、`NaN`・無限大になった値は `null`。

どのコマンドにも共通のキー:

| キー | 中身 |
|---|---|
| `schema_version` | JSON の形の版(いまは 1) |
| `command` | コマンドの名前(`"refine"` など) |
| `rwp` | Rwp。% ではなく比率(8.5% なら 0.085)。複数のデータがあれば全体の値。`scan` では残差が最小の点の値。`lattice` と `sequence` では `null`(データごとの値は下) |
| `chi2` | χ²(`rwp` と同じく全体の値)。`scan`、`lattice`、`sequence` では `null` |
| `converged` | 最後の最小二乗が収束したか。`refine` と `search` のほかは `null` |
| `parameters` | パラメータ名 → `{"value", "esd", "vary"}`(全パラメータ)。`vary` は精密化変数か。`lattice` と `sequence` では `null` |
| `warnings` | 注意の文の配列(無ければ空)。`-q` でも省かない。古い版で保存したプロジェクトの注意も入る。`lattice` では空で、注意はデータごとに入る |
| `outputs` | 書き出したファイルのパス。`project` `csv` `reflections` `unexplained` `cif` `pdcif` `record` |

このほかに、`calc` を除くコマンドは、詳しい結果をコマンドと同じ名前のキー 1 つに入れる(`refine` には
詳しい結果が無く、`check` というキーがいつも `null` で入る)。

`esd` は、固定したパラメータと、データに感度が無くて求まらなかったものが `null`(残差が 0 の計算
データなどで、求まった `esd` が 0 になったときは `0.0`)。ほかのパラメータに拘束で従うもの(立方晶の
b、c など)は、`vary` が `false` でも `esd` を持つ。ただし、従う相手が全部固定のとき、1 つでも
求まらなかったものがあるとき、残差が 0 のときは `null`。

`check` では、`rwp`・`chi2`・`parameters` は、解き直しと比べる基準の精密化の値になる。`check` の中身:

- `n_free`(変数の数)、`scale`(初期値をずらした幅)、`need_same`(同じ残差とみなす増減の割合)、
  `correlation_factor`、`model_flag`(esd の何倍を超えたら知らせるか)、`seconds`、`has_better`
  (今より良い解が見つかったか)
- `starts`: 初期値を変えた解き直し 1 回ずつ(`index`、`status`、`rwp`、`increase`、`message`)。
  `status` は `"same"`(同じ残差に戻った)、`"better"`(今より良い)、`"worse"`(悪い所で止まった)、
  `"failed"`(エラー。理由は `message`)
- `models`: 補正モデルを変えた解き直し 1 つずつ(`title`、`kind`、`delta_free`、`status`、`rwp`、
  `increase`、`message`、`comparable`、`moved`)。`kind` は `"add"`(補正を足す)か `"drop"`(やめる)。
  `status` は `"same"`(残差に有意な差なし)、`"better"`(有意に良い)、`"worse"`(有意に悪い)、
  `"implausible"`(あり得ない値が出た。中身は `message`)、`"failed"`(エラー)。
  `comparable` は、値の動きを比べる材料に入れたか
- `start_spread`、`model_spread`: 解き直しのあいだでの値の動き(`name`、`value`、`esd`、`low`、`high`、
  `shift`、`ratio`、`where`)。2 相以上のときの重量分率もここに入り、その `name` は表示の言語になる

`starts` と `models` の `increase` は、基準に対する残差の増加の割合。計算から作った雑音の無いデータでは、
どちらの Rwp も 10⁻⁶(0.0001%)以下なら `0.0`。基準の残差がちょうど 0 で、悪くなったら `null`(割合に
できない)。

`search` の中身:

- `stopped`(止まった理由)、`seconds`、`rwp_initial` と `rwp_final`(初期精密化のあとと最後)、
  `n_free_initial` と `n_free_final`(変数の数)、`n_trials`(試した手の数)、`n_adopted`(採った手の数)、
  `notes`(結果を読むときの注意。`warnings` にも入る)
- `steps`: 試した手 1 つずつ(`round`、`kind`、`title`、`rwp_before`、`rwp_after`、`n_free_before`、
  `n_free_after`、`delta_free`、`accepted`(基準を通ったか)、`adopted`(実際に採ったか)、`reason`、
  `seconds`、`notes`)
- `remaining_issues`: 残った問題(`kind`、`target`、`hard`、`message`)。`hard` が `true` のものは、
  物理的にあり得ない値や決まらない変数など、そのままにできない問題

`scan` の中身。`parameters` は走査の前のプロジェクトの値:

- `name`、`unit`、`start_value`(走査の前の値)、`esd`、`best_value` と `best_rwp`(残差が最小の点)、
  `esd_ratio`(1σ 相当の範囲の半分の幅が `esd` の何倍か)、`correlation_factor`、`limits`(上下限。
  無い側は `null`)、`seconds`
- `need_sigma`、`need_wide`: 1σ 相当の範囲と、有意でない範囲(有意水準 1%)の境目になる、残差の増加の割合
- `interval_sigma`、`interval_wide`: その範囲の `[下端, 上端]`。走査した範囲で決まらない側は `null`
- `points`: 固定した値 1 つずつ(`value`、`ok`、`rwp`、`ssq`、`increase`、`n_eff`、`n_free`、`message`)。
  `increase` は最小の点に対する残差の増加の割合。最小の残差がちょうど 0 のとき、それより悪い点では
  `null`(割合にできない)

`lattice` の中身は、`ok`(全部のデータが成功したか)と、`results`(データ 1 つずつ):

- `name`、`path`、`ok`、`message`、`rwp`、`chi2`、`n_points`、`elapsed`(秒)、`warnings`
- `cells`: 相 1 つずつ(`phase`、`values` と `esds`(どちらも `a` `b` `c` `alpha` `beta` `gamma`)、
  `volume`、`volume_esd`、`n_reflections`)
- `position`: 動かした位置の補正。パラメータ名 → `{"value", "esd"}`

`sequence` の中身は、`ok`(全部のデータが成功したか)、`param_names`(表に出すパラメータの名前)と、
`rows`(データ 1 つずつ。`name`、`path`、`ok`、`rwp`、`chi2`、`elapsed`、`message`、`parameters`)。
`rows` の `parameters` は、`param_names` の名前 → `{"value", "esd"}`。

`lattice` と `sequence` でも、データに感度が無くて求まらなかった `esd` は `null`(反射が範囲に無い相の
格子定数など。それに拘束で従う b、c と `volume_esd` も)。表と CSV には 0 と出る。

## スクリプト例(Rietveld 精密化)

```python
from kaisetsu.api import (
    CWInstrument,
    Project,
    Radiation,
    SampleGeometry,
    Structure,
    read_powder_data,
)
from kaisetsu.refine.recipe import standard_recipe

st = Structure.from_cif("data/public/pbso4/PbSO4-Wyckoff.cif")
data = read_powder_data("data/public/pbso4/PBSO4.XRA")  # GSAS 形式 / xy / xye
inst = CWInstrument(
    Radiation.xray(1.5405, 1.5443, 0.5), w=0.003, s_l=0.01, h_l=0.01, polarization=0.7
)

proj = Project("PbSO4")
proj.add_phase(st, name="PbSO4")
proj.add_histogram(data, inst, SampleGeometry(), n_background=6)
standard_recipe("PbSO4", "h0").run(proj)  # スケール/背景 → 格子 → 幅 → 座標 → U_iso
print(proj.summary())  # Rwp, χ², R_Bragg, パラメータと esd

# 個別に動かす場合
proj.vary("PbSO4:O3:*", "h0:inst:sh_l")
proj.refine()
```

パラメータ名は `相:cell:a`、`相:サイト:x|y|z|occ|uiso`、`h0:inst:zero|u|v|w|x|y|sh_l`、
`h0:bkg:0..`、`h0:相:scale|md_r|size|strain` の形で、glob(`*`)で選べる。
特殊位置の座標拘束(例 y = x、y = 1/4 固定)と晶系による格子定数拘束は自動で付く。

## スクリプト例(PDF フィットと MEM)

```python
from kaisetsu.api import Project, Structure, mem_from_project, pdf_recipe, read_pdf_data
from kaisetsu.mem import write_ccp4

# PDF: Ni の G(r) を PDFfit2 と同じ定式化でフィット
proj = Project("Ni PDF")
proj.add_phase(Structure.from_cif("data/public/pdf/Ni.cif"), name="Ni")
proj.add_pdf(read_pdf_data("data/public/pdf/Ni-xray.gr"), "xray", qdamp=0.06, r_min=1.5, r_max=20)
pdf_recipe("Ni", "g0").run(proj)  # スケール → 格子 → U と δ2 → Q_damp → 座標 → 最終
print(proj.summary())  # Rw ≈ 7.1%、a = 3.5316 Å

# MEM: Rietveld 済みのプロジェクト(上の PbSO4)から電子密度
mem = mem_from_project(proj_rietveld, hist=0, phase="PbSO4", grid=(64, 40, 54))
print(mem.chi2, mem.maxima(5))  # C ≈ 1、極大は Pb の位置
write_ccp4(mem.density, mem.lattice, mem.spacegroup, "pbso4_mem.ccp4")  # VESTA で開く
```

## GUI でできること

「データ → はじめての精密化(ウィザード)」で、回折データ・CIF・装置プリセットを選ぶだけで
標準の手順(スケールと背景 → 格子定数 → ピーク幅 → 原子座標 → 変位パラメータ)を実行できる。
パラメータ表では精密化する量をチェックで選び、F9 で精密化、F5 で再計算、Esc で中止。
PDF データの読み込みと標準手順、I(Q) → G(r) の変換、MEM(断面表示、VESTA への書き出し、MPF)、
相の設定(Le Bail / Pawley、選択配向軸、球面調和関数の集合組織、異方性 U、Stephens 異方的歪み、
一軸異方的サイズ)、構造の 3D 表示、χ² の推移、図の PNG/SVG 保存も GUI から使える。

## README の動画を作り直す

README の先頭の動画(`docs/images/demo_*.gif`)は、`tools/make_demo.py` がウィザードを付属の
サンプルで実際に走らせ、画面を 1 コマずつ撮って作る(窓は画面に出ない)。図・ログ・χ² の推移は
アプリが描いたもので、下の帯(いまの段階と Rwp)だけをスクリプトが足す。画面の見た目を変えたら
撮り直す。

```powershell
uv run python tools/make_demo.py --lang ja        # docs/images/demo_ja.gif
uv run python tools/make_demo.py --lang en
uv run python tools/make_demo.py --lang zh
uv run python tools/make_demo.py --lang ja --mp4  # ffmpeg があれば dist/demo/demo_ja.mp4 も
```

## ライセンス

MIT([LICENSE](../LICENSE))。依存ライブラリはすべて商用利用可能なライセンス(BSD / MIT / MPL / LGPL / PSF)の
ものに限定している。散乱因子テーブルは cctbx(BSD-3)から出典を明記して取り込んだ(`tools/gen_scattering_tables.py`。配布物のライセンス一覧には `packaging/licenses/cctbx-LICENSE.txt` が入る)。
磁気形状因子の係数は periodictable(パブリックドメイン)から取り込んだ(`tools/gen_magnetic_form_factors.py`)。
