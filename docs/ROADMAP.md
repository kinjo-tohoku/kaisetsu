# kaisetsu 開発ロードマップ

粉末回折解析プログラム kaisetsu(Rietveld / PDF / MEM)の計画と設計の判断をまとめる。
版ごとの変更は [Releases](https://github.com/kinjo-tohoku/kaisetsu/releases)、検証の記録は
`docs/validation/` にある。

## 進捗

| フェーズ | 状態 | 内容と記録 |
|---|---|---|
| Phase 0 基盤 | 完了 | uv / ruff / mypy / pytest、GSAS-II で参照値を作るスクリプト、PbSO4 の公開データ |
| Phase 1 結晶学コア | 完了 | 反射リストが GSAS-II と完全に一致、\|F\|² が一致。`docs/validation/phase1_structure_factors.md` |
| Phase 2 パターン計算 | 完了 | 5 ケースで GSAS-II の計算パターンと相対差 1e-4 以下。`docs/validation/phase2_pattern.md` |
| Phase 3 精密化エンジン | 完了 | PbSO4 の X 線・中性子・同時精密化で GSAS-II と Rwp の差 0.2% 以内、構造パラメータは 3σ 以内。Le Bail 法、Pawley 法、標準の手順。`docs/validation/phase3_refinement.md` |
| Phase 4 GUI | 完了 | ウィザード、パターン図、パラメータ表、残差の点検、逐次精密化、PDF と MEM の画面、構造の 3D 表示。表示は日本語・英語・中国語。説明書は `docs/user-guide/` |
| Phase 5 PDF | 完了 | 実空間フィットは diffpy.pdffit2 1.6.0 と、Ni の X 線・中性子で全パラメータ 0.2σ 以内。I(Q) → G(r) の変換。`docs/validation/phase5_pdf.md` |
| Phase 6 MEM | 完了 | MEM、MPF、負の散乱長の 2 チャンネル、VESTA 用の書き出し。Dysnomia の例題と同じ条件で比較。`docs/validation/phase6_mem.md` |
| Phase 7 以降 | 一部完了 | TOF 中性子、磁気構造、変調構造、異方的な歪みと結晶子サイズ、集合組織、ソフト拘束、pdCIF の書き出しなど(5 節)。未着手: 2D 検出器画像の積分、コード署名 |
| Phase 8 じっくり自動探索 | 完了 | 探索の本体、並列実行と GUI、結果の確かさの点検。`docs/validation/auto_search.md`、`docs/validation/reliability_check.md` |

---

## 1. 目的

初心者でも使える日本語対応の粉末回折解析プログラムを作る。
GSAS-II / FullProf は強力だが、初心者には操作が難しく日本語にも対応していない。
最終目標は Rietveld 解析だけでなく、**PDF(二体分布関数)解析**と **MEM(最大エントロピー法)電子/核密度解析**まで一貫して扱えること。

### 差別化の方針

- 日本語の GUI と、各パラメータの意味・推奨手順をその場で説明する解説付き精密化。
- Rietveld・PDF・MEM が同じ結晶構造モデルと同じ精密化エンジンを共有する(Rietveld + PDF の同時精密化もできる)。
- Python スクリプトからも同じ機能が使える(自動化・バッチ処理・教育用)。
- 計算式はすべて文献を明記し、ほかのプログラムとの突き合わせを記録として残す。

---

## 2. 設計の方針

| 項目 | 方針 |
|---|---|
| 対象データ | 実験室 X 線(Cu Kα など、Kα1 / Kα2 の二重線)、放射光 X 線、定波長中性子、TOF 中性子 |
| 技術スタック | Python + NumPy / SciPy(+ numba で高速化)、GUI は PySide6 + pyqtgraph |
| 計算エンジン | Rietveld の計算の中核(構造因子・プロファイル・最小二乗)は自前で実装する。CIF・空間群・散乱因子などは商用利用できるライブラリを使う |
| ライセンス | 自作コードは MIT。依存ライブラリは商用利用できるもの(BSD / MIT / MPL / LGPL / PSF)に限り、GPL は使わない。依存のライセンス一覧は `packaging/collect_licenses.py` が実際に同梱したものから作り、配布物に入れる |
| 品質 | 検証の記録、テスト、再現性、説明書をそろえる(7 節) |
| 進め方 | エンジンを先に作り、スクリプトで実データを精密化してほかのプログラムと突き合わせてから GUI に進む |
| 検証 | 公開データと合成データを使う。Rietveld は GSAS-II 5.7.4(`GSASIIscriptable`)で同じデータ・同じモデルを精密化して突き合わせる(6 節) |
| 配布 | GitHub Releases。タグ `v*` を push すると GitHub Actions が Windows のインストーラ(Inno Setup)と zip を作る。Release は下書きで作り、配布物がそろってから公開する。macOS / Linux は `uv tool install`。アプリの中から新しい版を確認でき、ダウンロードしたものは Release の SHA-256 と照合する |
| 名前 | パッケージ名 `kaisetsu` |
| OS | Windows を中心に開発・テストする。OS 固有の機能は使わず、macOS / Linux でも動くように書く |

---

## 3. 全体アーキテクチャ

```
+-----------------------------------------------------+
|  GUI (PySide6 + pyqtgraph)              Phase 4-    |  日本語UI、解説付き精密化
+-----------------------------------------------------+
|  Scripting API  (Project / Phase / Histogram)       |  Phase 3   スクリプト・バッチ・テスト
+----------------+----------------+-------------------+
|  Rietveld      |  PDF           |  MEM / MPF        |  Phase 2-3 / 5 / 6
|  パターン計算  |  G(r) 計算     |  密度再構成       |
+----------------+----------------+-------------------+
|  Refinement Engine (パラメータ・拘束・最小二乗・R因子・esd)   Phase 3
+-----------------------------------------------------+
|  Crystallography Core (格子・空間群・原子・構造因子・散乱因子)  Phase 1
+-----------------------------------------------------+
|  I/O (回折データ各形式・CIF・プロジェクトファイル)            Phase 1-
+-----------------------------------------------------+
```

原則:

- **コアは GUI に依存しない。** `gui/` 以外から Qt を import しない。すべての機能はスクリプトから呼べる。
- **1つのパラメータモデルを全手法で共有する。** Rietveld / PDF / MEM が同じ `Structure` と `ParameterSet` を使う。
- **数値計算は NumPy ベクトル化を基本とし、ホットループ(ピーク積算、PDF の原子対和、MEM の反復)のみ numba 化。**
- **速くする変更は、まず結果がビットまで同じものから入れる。** 同じ計算のやり直しをやめる、使わない配列を作らない、足しても値が変わらない項を計算しない、の順に探し、前の計算と同じ値になることをテストで比べる。丸めの範囲でも結果が変わる変更(微分の取り方、積分の点の数)は、検証の出し直しとまとめて入れる。
- **物理式は docstring に出典(文献・式番号)を書く。**

### ディレクトリ構成

```
kaisetsu/
+- pyproject.toml / uv.lock / README.md / LICENSE
+- src/kaisetsu/
|   +- crystal/      格子、空間群、原子、構造、CIF、対称性の検出、変調
|   +- scattering/   X 線の f0・f'・f''、中性子の散乱長、磁気形状因子、数値表
|   +- reflections/  hkl の生成・消滅則・多重度、構造因子(磁気、変調を含む)
|   +- profile/      擬 Voigt、TCH、軸発散の非対称、背景、異方的な歪み、集合組織、TOF
|   +- pattern/      装置、ヒストグラム、計算パターンの組み立て、装置のプリセット
|   +- refine/       パラメータ、拘束、最小二乗、R 因子、標準の手順、自動探索
|   +- io/           回折データの読み込み、CIF・CSV・pdCIF の書き出し、プロジェクトファイル
|   +- pdf/          I(Q) → G(r) の変換、G(r) の計算、フィット
|   +- mem/          MEM、MPF、密度の書き出し
|   +- api/          スクリプト用の窓口
|   +- locales/      英語・中国語の訳
|   +- gui/          画面(PySide6)
+- tests/            unit/, integration/, gui/, validation/
+- validation/       GSAS-II・FullProf・pdffit2 で参照値を作るスクリプトと、その参照値
+- data/public/      公開テストデータ(出典とライセンスを README に明記)
+- docs/             ROADMAP.md, introduction.md, developer.md, validation/(突き合わせの記録), user-guide/
+- packaging/        Windows の配布物を作るスクリプト
+- tools/            開発用のスクリプト
+- examples/         スクリプトの例
```

---

## 4. 技術スタックと依存ライブラリ

| 用途 | ライブラリ | ライセンス | 備考 |
|---|---|---|---|
| 数値計算 | numpy, scipy | BSD-3 | 最小二乗は scipy.optimize.least_squares |
| 高速化 | numba | BSD-2 | ホットループだけ。fastmath は使わない |
| 対称性の検出(P1 → 空間群と非対称単位) | spglib | BSD-3 | `crystal/symmetry.py`。opXRD や DFT 出力の全原子セルから空間群を求める |
| CIF・空間群・異常分散 | gemmi | MPL-2.0 | `read_small_structure`, `SpaceGroup.operations()`, `cromer_liberman(z, energy)` |
| 原子散乱因子 f0 | 自前テーブル | - | Waasmaier-Kirfel (1995) / Cromer-Mann 係数を BSD 系ソース(cctbx 等)から出典明記で取り込む。gemmi 0.7.5 の Python API には IT92 テーブルが露出していないため |
| 磁気形状因子 | 自前テーブル | - | Brown の ⟨j0⟩・⟨j2⟩ の係数(International Tables C 4.4.5)を、periodictable(パブリックドメイン)の表から出典明記で取り込む(`tools/gen_magnetic_form_factors.py`)。GSAS-II の表はライセンスの都合で使わない |
| 中性子散乱長 | 自前テーブル | - | Sears (1992) 表を取り込む(periodictable(BSD/PD)からの転載も可) |
| GUI | PySide6 | LGPL-3 | 動的リンクなので商用利用可 |
| 高速プロット | pyqtgraph | MIT | 数万点のパターン描画・ズーム |
| 静止画出力 | matplotlib | PSF系(BSD互換) | 論文用図 |
| データ保存 | JSON + NumPy .npz | - | プロジェクトファイル(標準ライブラリと NumPy だけ) |
| 検証(依存ではない) | GSAS-II 5.7.4 | 独自OSS | 別環境で実行し参照値を得るだけ。配布物には含めない |
| 検証(依存ではない) | FullProf.2k 8.50 | 無償配布(ソースは非公開) | 磁気構造・変調構造の比較。参照値を得るだけ |
| 検証(依存ではない) | diffpy.pdffit2 | BSD 系 | PDF の比較 |
| 2D画像積分(将来) | pyFAI | MIT | Phase 7 以降 |

使わないもの: GPL ライブラリ全般、RIETAN-FP / Dysnomia(クローズド。比較対象としてのみ参照)。

Python: `requires-python >= 3.12`。開発は 3.14。パッケージ管理は uv、ロックファイルで再現性を保証。

---

## 5. フェーズ別ロードマップ

各フェーズに「成果物」と「受け入れ基準」を置く。基準を満たすまで次へ進まない。

### Phase 0: 基盤整備

- uv プロジェクト初期化(src レイアウト)、pyproject、ruff(lint/format)、mypy、pytest + coverage。
- git 初期化、.gitignore、開発規約、LICENSE。
- `data/public/` に GSAS-II 同梱の PbSO4 ラウンドロビンデータ(`PBSO4.XRA`, `PBSO4.CWN`, `INST_XRY.PRM`, `inst_d1a.prm`, `PbSO4-Wyckoff.cif`)と `diamond.cif` を出典付きでコピー。
- `validation/gsas2/` に GSAS-II で参照値を書き出す仕組み(GSAS-II の Python を subprocess で呼ぶ)。

受け入れ基準: `uv run pytest` が通る。GSAS-II 側スクリプトが PbSO4 プロジェクトを作って反射リストを JSON で出せる。

### Phase 1: 結晶学コア

- 格子: 格子定数 → 計量テンソル・逆格子・d(hkl)・体積。晶系による格子定数拘束。
- 空間群: gemmi の対称操作を利用。一般位置展開、多重度、**特殊位置の座標拘束の自動導出**(サイト対称から自由な座標成分を決める)、異方性 U_ij の対称拘束。
- 原子: 元素/イオン種、分率座標、占有率、Uiso / Uaniso。
- 反射生成: d_min 以上の全 hkl → ラウエ群で独立反射に縮約、消滅則判定、多重度。
- 散乱因子: X線 f0(sinθ/λ)、f'/f''(波長依存、gemmi)、中性子 b。
- 構造因子 F(hkl)(温度因子込み、ベクトル化)。
- CIF 読み込み(gemmi)と簡易書き出し。

受け入れ基準:
- 独立反射の hkl・d・多重度が GSAS-II の反射リストと完全一致(PbSO4, diamond, 立方/六方/三斜の各1例)。
- |F_calc|^2 が GSAS-II と相対誤差 1e-4 以内で一致(X線・中性子の両方)。
- 特殊位置拘束のテスト(例: Fd-3m の 8a, 16d、P6_3/mmc の 2c)が通る。

### Phase 2: 粉末パターン計算(フォワードモデル)

- ピーク位置: Bragg 式 + ゼロ点 + 試料変位 + 透過補正。Kα1/Kα2 二重線(強度比はパラメータ)。
- プロファイル: pseudo-Voigt → Thompson-Cox-Hastings 型(U,V,W,P / X,Y)→ Finger-Cox-Jephcoat 軸発散非対称(SH/L = S/L + H/L を 1 つの量として扱う)。
- 強度補正: Lorentz-偏光(実験室: モノクロ偏光係数、放射光: 偏光度、中性子: Lorentz のみ)、March-Dollase 選択配向、円筒試料の吸収(中性子)、表面粗さ(Bragg-Brentano)。
- バックグラウンド: Chebyshev 多項式、固定点補間、非晶質ハンプ。
- 多相混合、スケール因子。ピークごとに ±N·FWHM の窓で積算(numba)。

受け入れ基準:
- 同じモデル・同じ装置パラメータで GSAS-II にシミュレーションさせたパターンと点ごとに比較し、ピーク窓内で相対差 1e-3 以内(非対称関数の実装差は別途記録)。
- 理論検証: 積分強度が m·|F|^2·LP に比例、FWHM が Caglioti 式に一致、など単体テスト。

### Phase 3: 精密化エンジンとスクリプト API

- パラメータモデル: 名前・値・精密化フラグ・上下限・esd。相ごと/ヒストグラムごとのグループ。等値拘束・線形拘束。対称拘束は自動適用。占有率和の拘束。
- 目的関数: 重み付き残差(w = 1/σ^2)。ヤコビアンは数値微分から始め、線形パラメータ(スケール・バックグラウンド)は解析的に。
- ソルバー: Levenberg-Marquardt(scipy)。減衰・発散検出・収束判定。
- 出力: Rp, Rwp, Rexp, χ^2, 相ごとの R_Bragg, R_F、esd、相関行列、相関が高い組の警告。
- Le Bail / Pawley 法(格子・プロファイルの先行決定と、MEM 用の強度抽出に必要)。
- 「レシピ」: 精密化手順を宣言的に書く仕組み(スケール+BG → 格子+ゼロ点 → プロファイル → 座標 → 温度因子 …)。初心者向け自動手順の基盤になる。
- プロジェクトファイル(JSON + 数値配列は npz、スキーマにバージョン)。
- 回折データ読み込み: .xy/.xye/.dat、GSAS .gsa/.fxye、PANalytical .xrdml、Rigaku .ras、Bruker .raw ほか。

受け入れ基準(GSAS-II 突き合わせ、`docs/validation/` に記録):
- PbSO4 実験室X線、PbSO4 D1A中性子、両者の同時精密化の3ケースで、
  Rwp の差が 0.5%(絶対値)以内、格子定数・原子座標・Uiso が互いの 3σ 以内。
- 合成データのラウンドトリップ: 既知パラメータで生成+ノイズ → 初期値をずらして精密化 → 真値を 3σ 以内で回収。
- 放射光データ1例(GSAS-II チュートリアル公開データから選定)でも同様に一致。

### Phase 4: GUI v1(日本語)

- 画面: プロジェクトツリー(相・ヒストグラム)、パターン図(観測/計算/差/BG/ティック、ズーム、カーソル位置の d 値表示)、パラメータ表(チェックで精密化ON/OFF)、R因子の推移、ログ。
- 初心者モード: 「データを読む → 相を追加(CIF) → 装置を選ぶ(プリセット: CuKα Bragg-Brentano / 放射光 / 中性子) → 推奨手順で精密化」のウィザード。各パラメータに日本語の説明ツールチップ。発散・負値・高相関の警告を平易な日本語で表示。
- 精密化はワーカースレッドで実行し、途中停止できる。
- 出力: CIF(pdCIF)、図(PNG/SVG)、CSV、VESTA 用ファイル。
- 配布: PyInstaller の one-folder で Windows 配布。`uv run` でも起動可。
- 文字列は `tr()` で囲み、ほかの言語に訳せる構造にする。

受け入れ基準: 初心者が標準試料(Si/LaB6 相当の公開データ)を 10 操作以内で精密化し、Rwp と格子定数を得られる。

### Phase 5: PDF 解析

**5a. 全散乱データ処理**(I(Q) → S(Q) → F(Q) → G(r))
- 補正: 容器・空セル差し引き、コンプトン散乱(X線)、吸収、偏光、Faber-Ziman 規格化、PDFgetX3 型の多項式アドホック補正、Q_max 打ち切り、Lorch 窓(任意)、正弦フーリエ変換。
- 検証: 同じ I(Q) に対して GSAS-II の PDF 機能(GSASIIpwd)または PDFgetX3 の出力と G(r) を比較。

**5b. 実空間フィット**(PDFfit2 / PDFgui と同じ定式化)
- G_calc(r): 原子対和(スーパーセル近傍探索、numba)、ADP 由来のガウス幅、相関運動補正 δ1/δ2、Q_damp・Q_broad、球状粒子形状因子、スケール。
- Rietveld と同じ `Structure` / `ParameterSet` / 精密化エンジンを使う。
- 検証: diffpy.pdffit2 の公開 Ni データで、G_calc と精密化後パラメータを比較。

受け入れ基準: Ni(fcc)の格子定数・Uiso・Q_damp が pdffit2 の結果と 3σ 以内。G(r) の計算値の残差が数値精度レベル。

### Phase 6: MEM 解析と MPF

- 入力: Rietveld から得た F_obs(hkl)(重なり反射はモデルで分配)と σ、または Pawley/Le Bail 抽出強度 + モデル位相。グリッド(例 128^3)、空間群で対称化、F000。
- アルゴリズム: Sakata-Sato / Collins の 0次単一ピクセル近似(ZSPA)を実装して正しさを確認 → L-BFGS 型(Dysnomia 相当)で高速化。F 拘束(χ^2 = 1)、重なり反射の G 拘束、不確かさ重み。中性子の負の散乱長に対応する二チャンネル MEM。
- 出力: VESTA で読める 3D グリッド(.ccp4 / .xplor / .pgrid 相当)、GUI での 2D 断面図。
- MPF(MEM-based pattern fitting): Rietveld → MEM → MEM 密度から F を再計算 → 重なり反射を再分配 → 再 MEM、を収束まで繰り返すレシピ。
- 検証: 既知構造から計算した F にノイズを加えた合成データで密度ピーク位置・積分電荷を回収。Dysnomia(無償配布)の例題で密度分布を比較。

受け入れ基準: 合成データで原子位置に密度極大が再現され、残差 χ^2 が 1 に収束する。実データ(PbSO4 等)で化学的に妥当な密度図が得られ、MPF で Rwp が Rietveld 単独より改善する。

### Phase 7 以降(将来)

- TOF 中性子: 実装済み(`pattern/tof.py`、`profile/tof_profile.py`。GSAS type 3 相当の閉形式、GSAS-II の POWGEN データで積分強度 1% 一致。記録: `docs/validation/phase7_tof.md`)。波長依存の円筒吸収(μR ∝ λ)と Sabine 消衰(CW でも使える、GSAS-II の `GetPwdrExt` と一致)も実装済み。複数バンクの一括読み込み(GUI の「すべてのバンク」)も可能。Z-Rietveld の Type0m プロファイルも読める。
- 磁気構造(中性子): 第 1 段階を実装。磁気空間群で書かれた整合な磁気構造を magCIF から
  読み(時間反転つきの対称操作 `SpaceGroup.from_magnetic_symops`、モーメントは結晶軸の向きの成分)、
  磁気構造因子の散乱ベクトルに垂直な成分 `reflections/magnetic.py` を中性子の強度に足す(CW と TOF)。
  モーメントの成分 `相:サイト:mx|my|mz` は対称性で自動的に固定・拘束し、標準の手順に「磁気モーメント」の
  段階を入れた。磁気形状因子は ⟨j0⟩ + (2/g − 1)⟨j2⟩(`scattering/magnetic.py`。価数の無い元素記号には
  よくある磁性イオンを選び、希土類の g はフント則の値。GUI は「データ → 磁気形状因子の設定」)。
  軸が直交する 4 ケースで GSAS-II の磁気 F² と丸めの範囲で一致。斜交軸は GSAS-II 5.7.4 の値が手計算と
  合わないので、手計算のテストと FullProf.2k 8.50 との比較で確かめた(単斜・六方を含む 10 ケースで
  相対 10⁻⁶、表の 97 イオンの係数も同じ。`validation/fullprof/`)。実測データは FullProf の例題の
  CuF2(1 K、磁気の単位胞 2a × b × 2c)で、モーメントが FullProf 0.757(10) μB に対して 0.758(13) μB、
  Ho2BaNiO5(1.4 K、希土類 + 3d)で Ho が 9.005(58) に対して 9.019(42) μB(データは D1B 形式で、
  `tools/d1b_to_xye.py` で直す)。
  記録: `docs/validation/magnetic_structure.md`。
  磁気形状因子の係数の表(Brown、97 イオン)は `scattering/tables/brown_magnetic.py`
  (`tools/gen_magnetic_form_factors.py` で periodictable から生成。GSAS-II が使った値と 1.4 × 10⁻³ 以内)。
  未実装: 5d(Ir、Os)の係数、整合な構造の伝播ベクトルでの記述、磁気構造の候補の生成、
  粉末では決まらないモーメントの向きの自動の扱い。
- 変調構造(非整合構造): 第 1 段階を実装。変調ベクトル 1 本の変調構造を (3+1) 次元の
  超空間の書き方で扱う(`crystal/modulation.py`、`reflections/modulated.py`)。位置の変調(電荷密度波に
  伴う格子の歪み)とモーメントの変調(スピン密度波、らせん、サイクロイド)を Fourier 係数で持ち、
  主反射と衛星反射 (H, m) の構造因子を内部座標の数値積分で計算する(X 線・中性子、CW と TOF)。
  超空間の対称操作(`superspace_group`。x4 の並進、時間反転、時間反転と x4 の半周期の並進の組、
  q に有理数の成分がある設定)から、像の係数・等価な反射・消滅則・サイト対称の拘束を作る。
  パラメータは `相:mod:qx|qy|qz`、`相:サイト:xc1…zs1`(位置)、`相:サイト:mxc1…mzs1`(モーメント)。
  標準の手順に「位置の変調」「変調ベクトル」の段階(変調構造の相があるときだけ)。CIF は msCIF と
  変調のある magCIF の項目を読み書きし、pdCIF と反射リストに衛星の次数を出す。GUI は相の一覧の
  変調ベクトル、「変調」の絞り込み、図の反射のラベル、「データ → 衛星反射の次数」。
  スーパーセルの計算と 10⁻¹³ まで一致、FullProf.2k 8.50 の非整合の磁気構造(スピン密度波・らせん・
  サイクロイド、斜交軸を含む 6 ケース)と相対 10⁻⁶ で一致、合成データで振幅と q が真値に戻る。
  実測データは FullProf の例題の DyMn6Ge6(11 K、円錐らせん)で、Dy が FullProf 8.49(10) μB に
  対して 8.53 μB、Mn が 2.09(5) に対して 2.12 μB。
  記録: `docs/validation/modulated_structure.md`。
  未実装: 変調ベクトル 2 本以上、占有率・変位パラメータの変調、のこぎり波・矩形波、超空間群の候補の
  生成(今は CIF に書かれた対称操作か、スクリプトで書いた生成元を使う)、変調構造の相での
  Le Bail / Pawley・MEM・PDF、位置の変調の実測データと、ほかのプログラムが書いた CIF での確認。
- 微細構造: 歪みの異方性(Stephens 型)は実装済み(`profile/stephens.py`、ラウエ群の拘束は射影で自動)。
  結晶子サイズの一軸異方性も実装済み(`PhaseContribution.size_axis` / `size_axial_um`、
  1/p(φ) = sqrt(sin²φ/p_i² + cos²φ/p_a²)、CW と TOF の両方)。楕円体モデル、Williamson-Hall は未実装。
- 定量相分析: 重量分率と標準不確かさ、Brindley の微小吸収の補正。秤量値の分かる公開データでの確認は
  `docs/validation/rowles_qpa.md`。非晶質量は未実装。
- 球面調和関数による集合組織: 実装済み(`profile/texture.py`。試料は円筒対称を仮定し、結晶座標系の
  ラウエ群不変な実球面調和関数(l ≤ 10)を回転平均の射影から数値的に作る。係数は `h{i}:相:sh{l}_{j}`、
  集合組織指数 J = 1 + ΣC² を要約に表示)。試料方位を陽に持つ一般の場合(GSAS-II の SH)は未実装。
- 逐次精密化(温度・時間系列): 実装済み。
- 距離・結合角のソフト拘束: 実装済み(`refine/restraints.py`、GUI の「距離・結合角をゆるく
  拘束する」)。目標値 ± 標準偏差を残差の末尾の行として足し、回折データと拘束の残差を別々に報告する。
  記録: `docs/validation/restraints.md`。二面角・平面性・組成の拘束は無い。
- pdCIF の書き出し: 実装済み(`io/pdcif_export.py`、GUI の「結果を pdCIF に書き出す」、CLI の
  `--pdcif`)。構造(標準不確かさ付き)、点ごとの観測・重み・背景・計算、除外領域、重量分率、反射、
  精密化の条件と拘束を 1 つの CIF に入れる。点ごとの表から Rwp を計算し直せる。記録:
  `docs/validation/pdcif_export.md`。
- 値を固定して残りを精密化し直す走査(プロファイル尤度): 実装済み(`refine/profile_scan.py`、
  GUI の「値を固定して決まり具合を調べる」、CLI の `kaisetsu scan`)。残差の増加が有意でない範囲を、
  有効データ数を使った F 検定で出し、esd と並べて示す。合成データでは範囲が値 ± esd に一致し、実データの
  LaB6 では esd の 2.3 倍(残差の相関から見込まれる倍率)。記録: `docs/validation/profile_scan.md`。
- Le Bail 法で格子定数とプロファイルだけを出す入口: 実装済み(`refine/lattice.py`、GUI の「Le Bail で
  自動解析」、装置テンプレート、一括処理と CSV)。
- コマンドライン `kaisetsu`(refine / calc / lattice / sequence / search / scan / check / presets / selftest):
  実装済み。配布物には GUI の kaisetsu.exe とコンソールの kaisetsu-cli.exe が入る。
- 2D 検出器画像の積分(pyFAI): 未着手。
- 表示の言語: 日本語・英語・中国語(簡体字)。画面・メッセージ・精密化のログと注意・要約・CLI を
  `kaisetsu.i18n.tr`(日本語がキー、訳は `src/kaisetsu/locales/{en,zh}`、訳語は `docs/i18n-glossary.md`)で訳し、
  利用者ガイドも `docs/user-guide/{en,zh}`。表示 → 言語 / Language / 语言 と `--lang`(CLI も)、環境変数
  `KAISETSU_LANG`。中国語の表示では簡体字のフォント(Microsoft YaHei UI など)を使う。インストーラは日本語・
  英語(Inno Setup に簡体字中国語の公式の訳が無い)。データの CSV の列名は言語によらず同じ。
- インストーラ: 実装済み(Inno Setup、`--smoke-test` で起動を確かめてから作る)。コード署名は未着手。

### Phase 8: じっくり自動探索

標準手順(決まった順に段階を進める、速い)とは別に、状態を評価して次の手を選び、候補を実際に試して
良くなったものだけを採る探索型の精密化を足す。流れ図:

    CIF + 実測データ → 初期精密化 → 残差・相関・物理的妥当性の評価 → 次の手を選ぶ
      → 複数の手を並べて試す → 改善したか → はい: 最良の状態を保存して評価へ戻る
                                        → いいえ: 戻して別の手 → … → 最終結果と信頼性の評価

方針:

- **次の手の選び方はルール表 + 実際に試して比べる**(LLM には選ばせない)。オフラインで動き、同じデータ
  なら同じ結果になり、採った理由を初心者に説明できる。
- **標準手順は残し、新しいモードとして追加**(GUI の「精密化 → じっくり自動探索」、CLI の
  `kaisetsu search`、API の `kaisetsu.refine.search.auto_search`)。COD の pdCIF での自動の解析と著者の
  解析の比較(`docs/validation/auto_vs_manual.md`)で標準手順より良いと分かったら、ウィザードの既定に
  するかを決める。

設計:

1. 初期精密化 = 標準手順(または今のチェックのまま精密化)。
2. 評価は「問題の一覧」(種類・対象・物理的にあり得ないか)と Σw(y_o − y_c)²・自由な変数の数・残差の
   Durbin–Watson 統計量 d。
3. 手の一覧(ルール表): 選択配向(March-Dollase、結晶系ごとの軸の候補を板 r < 1 と針 r > 1 の両側から。
   同じ軸でも両側が別の谷になる)、非対称、負の U のときの表面粗さ・吸収・偏光、表面粗さ a を採ったあとの
   b、残差のこぶのハンプ、背景の項数、決まらない・感度のない・特異な変数の固定、r が 1 に戻った配向を
   やめる手、点検が固定した原子座標と変位パラメータを補正のあとで動かし直す手、など。
4. 試行は候補ごとにプロジェクトを複製(`clone_project`)して全部の自由な変数で精密化する。`jobs` が
   2 以上なら、1 回の評価で出た候補を別々のプロセスで同時に試す(`search/parallel.py`。複製は保存形式の
   辞書のまま渡し、結果も辞書で受け取る。プロセスは spawn で起こし、子プロセスの numba は 1 スレッド)。
   採る手は候補表の順で選ぶので、順に試したときと同じ結果になる。子プロセスが落ちたら残りは順に試す。
5. 採否: 変数を足す手は Hamilton の R 因子比検定(F 検定、α = 0.01)。粉末の残差は隣どうしが強く相関して
   いるので、データ点の数ではなく有効データ数 n (1 − ρ)/(1 + ρ)(ρ = 1 − d/2)で検定する(そのままだと
   どんな変数でも有意になる)。変数を減らす手は、悪化が有意でなく問題が 1 つ以上解けるときだけ。
   前に採った手をやめる手は、悪化が「その変数を今足すなら要る改善」に届かなければ採る。
   物理的にあり得ない値(負の U、占有率の範囲外、幅の番人の違反、上下限への張り付きなど)が新しく出た
   試行は採らない。
6. どの手も通らなければ、単独では有意に届かなかった良い手の組み合わせを 1 回試し(別の戦略)、それも
   だめなら止める。時間の上限と中止は、試行の途中(最小二乗の反復ごと、別プロセスの試行を待つ間)でも
   効き、そこまでで最良の状態を結果にする。初期精密化は時間の上限では打ち切らない(中止は効き、
   `SearchCancelled` になる)。
7. 最終結果に、試した手・採った手・捨てた理由の記録と、残った問題・強い相関を付ける。試行ごとに、新しく
   動かした変数の値、改善の多い反射、強い相関を添える。配向を採ったとき、残差の差が 1 変数の有意の基準に
   届かない別の向き(軸、または板と針)があれば「配向の向きを特定できない」と注意する
   (`docs/validation/auto_search.md` 4 節)。採った補正の変数に強い相関が残っていれば、
   残差は減ったが原因までは言い切れない、と注意する。段階 3 は、初期値を乱数でずらして解き直して
   同じ答えに戻るか(値のばらつきと esd)と、補正を 1 つやめた・足したモデルで構造の値がどれだけ
   動くかを、別々に集計する。

段階: 1 = エンジン本体(順に試す)・API・CLI・手の一覧の最初の版と検証(済み)、
2 = 並列化・時間の予算・GUI(済み。GUI は複製の上で探索し、試した手の表を見てから
「結果をメインに反映」で取り込む。Ctrl+Z で探索の前に戻せる。記録: `docs/validation/auto_search.md` 5 節)、
3 = 揺すって解き直す信頼性の評価(済み。`search/reliability.py` の `stability_check`、
GUI の「結果の確かさを調べる」、CLI の `kaisetsu check`。初期値を変えた解き直しと、補正モデルを変えた
解き直しを別々に集計する。記録: `docs/validation/reliability_check.md`)。多相の手(相ごとのスケールなど)・Stephens・一軸サイズ・球面調和関数は
後から手の一覧に足す。

### 標準の手順についての判断

標準の手順(ウィザードの「推奨手順で精密化」)に入れたものと、入れなかったもの。

- ウィザードの背景は Chebyshev 12 項。Kα2 があるかは「わからない / ある / ない」の 3 択で、わからない
  ときは Kα2 なしも試して良いほうを採る。重い原子が散乱能の 70% 以上を占める相では、軽い原子の U_iso を
  共通にする。負になった軽い原子の U_iso は共通にしてやり直す。根拠: `docs/validation/opxrd_cases.md`、
  `docs/validation/auto_vs_manual.md`。
- 平板の試料では、ピーク位置の補正をゼロ点のみ・試料変位のみ・両方の 3 通りで試して選ぶ。差が小さい
  ときは変数の少ないほうを採る。
- 最初に格子定数の初期値を振る(±1%。断面に谷が無ければ ±3%)。逐次精密化では、失敗したときと Rwp が
  前の 1.5 倍 + 2 ポイントより悪いときに振り直す。同じ相のほかのサイトの 4 倍を超える U_iso は診断に出す。
  相見「リートベルト解析の自動化による解析バイアスの除去と高速化」(電気化学 94, 264 (2026))の方法を
  取り入れた。記録: `docs/validation/cell_scan.md`。
- 残差の広いこぶは、ガウスのハンプにして Rwp が 0.5 ポイント良くなれば背景に足す(ガラスのキャピラリ、
  非晶質)。こぶの候補の高さの下限は最強ピークの 1%。記録: `docs/validation/baclo4_cod2240592.md`。
- 非対称 SH/L は、構造を合わせたあとで動かしてみて、有意に良ければ採る。
- 未同定のピークは候補を示すだけで、自動では除外しない(「残差の点検」)。第二相の自動同定もしない。
  説明できないピークの一覧を d 値つきで書き出せる(コピー、CSV、コマンドラインの `--unexplained`)。
- Stephens の異方的な歪みと選択配向は、変数が多くなりすぎるおそれがあるので標準の手順では試さない
  (選択配向はじっくり自動探索が試す)。
- 精密化のあとで、相ごとに格子定数・原子座標・変位パラメータがどこまで決まったかを報告する。決まらない
  原子座標・変位パラメータ・量の少ない相の格子定数は、出発の値に戻して固定する。考え方は
  `docs/introduction.md`、記録は `docs/validation/analogue_start.md` と `docs/validation/open_data_checks.md`。
- Le Bail 法の強度の更新では、中心がフィット範囲の外にある反射を更新しない。精密化の中の更新は
  最小二乗と同じ重みで平均する。記録: `docs/validation/lebail_outside_range.md`。
- 対象は、初めての人が自分で測ったデータ。公開データに特有の事例(TOF の pdCIF、有機の拘束つきの
  精密化など)には標準の手順を合わせない。

---

## 6. 検証戦略

1. **単体テスト**: 純粋関数(d 値、多重度、f0、プロファイル関数の積分=1 など)。
2. **性質テスト**: 対称操作で F が不変、Friedel 対、格子定数を変えたときの d の単調性。
3. **回帰テスト**: 固定入力に対する数値を固定し、意図しない変化を検出。
4. **ラウンドトリップ**: 合成パターンから真値を回収。
5. **外部突き合わせ**: GSAS-II(Rietveld)、FullProf(磁気構造)、pdffit2(PDF)、Dysnomia(MEM)。比較スクリプトとその結果(バージョン・日付・差分表)を `docs/validation/` に残す。
6. **公開実データ**: GSAS-II 同梱 PbSO4(実験室X線・D1A中性子)、GSAS-II チュートリアル公開データ(放射光・中性子)、diffpy の Ni PDF データ。出典とライセンスを `data/public/README.md` に明記する。
7. **初心者の使い方の再現**: opXRD(Zenodo、CC BY 4.0)の構造ラベル付きパターンに GUI の既定で一発の標準解析を当て、人が順に確かめる手順(異物除外・ハンプ・Kα2・背景・配向・Stephens)と Le Bail を並べて、「一発で何がダメか」を記録する(`docs/validation/opxrd_cases.md`)。標準手順やウィザードの既定を変えたら再実行する。
8. **コードレビュー**: コード全体を見直したときは、再現した指摘と直した内容を `docs/validation/review_*.md` に残す。

---

## 7. 品質基準

- 物理式には必ず出典を書く(Young『The Rietveld Method』、Pecharsky & Zavalij、GSAS-II マニュアル、FullProf マニュアル、Finger-Cox-Jephcoat 1994、Thompson-Cox-Hastings 1987、Dollase 1986、Sakata & Sato 1990、Takata 2008、Juhás 2013、Proffen & Billinge 1999、Farrow 2007 など)。
- 型ヒント必須、ruff + mypy をクリーン、コアのテストカバレッジ 80% 以上。
- 再現性: uv.lock で依存固定、乱数シード固定、numba は fastmath を既定で無効。
- 数値: 倍精度、微分は有限差分との突き合わせテスト、桁落ちしやすい式(TCH の η・Γ)は安定形で実装。
- 利用者向けのメッセージ(エラー・警告・ログ)は日本語を元にし、英語・中国語に訳す。
- プロジェクトファイルにスキーマバージョンを持ち、旧バージョンを読めるようにする。
- 変更は必ず git 管理。検証記録は結果と一緒にコミット。

---

## 8. これから

- 実験室の回折装置のファイル(Rigaku、Bruker、PANalytical)を実物で確かめる(Bruker RAW4.00 は合成した
  ファイルでの試験だけ)。
- 初めて使う人に試してもらい、つまずいた所を直す(入門ガイドの改訂)。
- 標準の手順: 内部標準の指定、相ごとのピーク幅、Le Bail の手順での非対称の試行。公開データでの確認で
  残った点は `docs/validation/open_data_checks.md` と `docs/validation/rowles_qpa.md` の末尾にある。
- 磁気構造: 5d(Ir、Os)の磁気形状因子、伝播ベクトルでの記述、候補の生成。
- 変調構造: 変調ベクトル 2 本以上、占有率・変位パラメータの変調。
- 結晶子サイズの楕円体モデル、Williamson-Hall、非晶質量。
- 2D 検出器画像の積分(pyFAI)。
- コード署名。署名の無い配布物は、ウイルス対策ソフトが警告することがある(v0.1.17 から、実行ファイルに
  バージョン情報を付け、PyInstaller の起動部分を CI でソースからビルドしている)。
