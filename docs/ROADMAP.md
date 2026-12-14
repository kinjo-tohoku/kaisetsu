# Rietveld解析プログラム 開発ロードマップ

作成日: 2026-10-11
最終更新: 2026-10-11

## 進捗

| フェーズ | 状態 | 備考 |
|---|---|---|
| Phase 0 基盤 | 完了 (2026-10-11) | uv / ruff / mypy / pytest、GSAS-II 参照値スクリプト、PbSO4 公開データ |
| Phase 1 結晶学コア | 完了 (2026-10-11) | 反射リスト完全一致、\|F\|^2 一致。記録: `docs/validation/phase1_structure_factors.md`。2026-10-17: 外部レビューで、特殊位置の拘束の定数項(y = x/2 + 1/2 の 1/2)が落ちて精密化の最初に座標が飛ぶ不具合(Ia-3d 48g、I4/mcm 8h など。COD 1,100 件中 13 件)と、非中心対称 + 異常分散で Friedel 対を平均していなかった件(ZnS 111 で 1.3%。GSAS-II 5.7.4 の粉末も同じ近似)を修正(`docs/validation/review_2026-10-17.md`)。v0.1.14: 特殊位置の判定を格子計量での距離(0.01 Å)にし、3 桁に丸めた (0.333, 0.667, z) を乗せ直す。対称操作の無い CIF の原点選択は多重度か最短原子間距離で選ぶ。CW の試料広がりのガウス成分に 8 ln2 が余分だった件(LGmix < 1 のみ)を修正し GSAS-II の LGmix 0.5 の参照値を追加(`docs/validation/review_opus_2026-10-17.md`) |
| Phase 2 パターン計算 | 完了 (2026-10-11) | 5 ケースで GSAS-II の ycalc と相対差 1e-4 以下。記録: `docs/validation/phase2_pattern.md` |
| Phase 3 精密化エンジン | 完了 (2026-10-11) | PbSO4 X線・中性子・同時で GSAS-II と Rwp 差 0.2% 以内、構造パラメータ 3σ 以内。記録: `docs/validation/phase3_refinement.md`。ピーク計算は numba 並列の一括カーネル + 特異点除去した FCJ 積分(1 パターン 10〜20 ms)。共分散は列を正規化した J^T J の固有値分解による擬似逆行列(特異でも \|ρ\| ≤ 1。感度の無い変数と、組み合わせでしか決まらない変数の組を報告。`np.linalg.inv` が特異な行列で桁違いの値を返し、CaF2 で \|ρ\| = 8.9 の相関が表示されていた、2026-10-14)。残課題: ヤコビアンの並列化・解析微分、Pawley 法。2026-10-17: 従属パラメータを持つ背景・スケールは解析列に拘束の連鎖が入らないので数値微分に落とす。評価回数の上限で止まった精密化は GUI の「完了」と逐次精密化の行に「未収束」を添える。CIF の占有率 0 を保つ(外部レビュー #3〜#5)。v0.1.14: 平板の標準手順はゼロ点のみ / 試料変位のみ / 両方を試して χ² で選ぶ(ゼロ点だけでは高さ 0.15 mm のずれを格子定数が −213 ppm 吸っていた)、結晶子サイズ 0 からの精密化、同名ヒストグラム、未収束の注意を診断・CLI・CSV に、ヤコビアンの数値列の後始末、体積 esd の共分散。残課題: GSAS-II 比較に 2 相・Le Bail・選択配向・混合サイト・異方性 U・平板の変位・非中心対称を足す。2026-10-17 夜: GLM / DeepSeek のレビュー(`docs/validation/review_glm_deepseek_2026-10-17.md`)。裏取りで GSAS 旧 .prm の Kα2 比と偏光の欄の取り違え(実験室 X 線で Kα2 が 1.4 倍)を発見して修正、位置の補正の比検定を自由度で割る前の Σw(y_o − y_c)² に、数値微分の刻みの境界処理、格子定数走査の重複、逐次精密化のフィット範囲ほか。2026-10-18: 外部レビュー 32 件のうち 28 件を修正(`docs/validation/review_2026-10-18.md`)。GSAS 形式の 0〜180° データの TOF 誤判定、格子定数の編集が `build_parameters()` で消える、混合サイトの従属占有率の範囲、実在しない格子を試行点として扱う(`InvalidLatticeError`)、格子走査の例外時の戻し、レシピを GUI でも 1 回の `run` で、モデル変更時の result の無効化、Le Bail の KeyError、拘束 esd の共分散、Pawley の共分散、相名の予約語、未使用の h5py を依存から外す |
| Phase 4 GUI | v2 (2026-10-11) | PySide6: プロジェクトツリー・パターン図・パラメータ表・ログ、装置プリセット、精密化スレッド(中止可)、標準レシピ、ウィザード、保存・CSV/CIF 出力。v2 で追加: PDF 表示と読み込み/変換/標準手順、MEM ダイアログ(断面、VESTA 出力、MPF)、相の設定(Le Bail/Pawley、選択配向軸、異方性 U、Brindley)、構造 3D 表示(QPainter)、χ² 推移、図の PNG/SVG 保存、背景の種類(Chebyshev/固定点)とハンプ、Kβ。PyInstaller の spec と build スクリプト(`packaging/`)。`docs/user-guide/getting-started.md`。逐次精密化のダイアログ、英語 UI(`--lang en`、主要メニューのみ辞書翻訳)、.npz 分離保存。v0.1.14: 未保存の確認と変更フラグ、保存失敗のダイアログとアトミック書き込み、excepthook とファイルログ、実行中のガード、逐次精密化はプロジェクトのコピーで走らせ「結果をメインに反映」、ウィザード 2 回目の確認、Ctrl+Z の記録の破棄、読み込みの誤判定(RIETAN、BOM、UTF-16、小数点カンマ)、CSV の utf-8-sig、CIF の注意表示。残課題: 身内での試用、説明文の英語化、`tr()` の囲み漏れ。2026-10-18 の外部レビュー: 残差の点検・レシピ完了後の表に新しい ParameterSet を渡す、残差の点検の変更を未保存の印に、TOF 装置ダイアログの丸め、Kα2 比 0 の復活、I(Q)→G(r) のプレビューの破棄、逐次精密化の反映失敗の表示、TOF のハンプの範囲、PDF の r 範囲、Le Bail 一括処理の中止、更新ダイアログを閉じた後の完了(`docs/validation/review_2026-10-18.md`) |
| Phase 5 PDF | 完了 (2026-10-11) | 5b 実空間フィット(PDFfit2 の定式化: δ1/δ2、Q_damp/Q_broad、球状粒子、Q_max 終端効果、異方性 U)は diffpy.pdffit2 1.6.0 と Ni の X 線・中性子で全パラメータ 0.2σ 以内、Rw 一致。5a I(Q)→G(r) は PDFgetX3 型のアドホック多項式補正(容器差引・偏光・吸収・Lorch 窓)。Rietveld と同じ `Project` / `ParameterSet` に `g{i}:` のデータセットとして入り、粉末との同時精密化も可。記録: `docs/validation/phase5_pdf.md`。v0.1.14: Q_max をデータの上限で切り、Lorch 窓をモデルにも掛け(`PDFEntry.lorch`)、U = 0 のサイトの面積を erf 積分で保つ。残課題: Compton 散乱の明示的な補正(表が必要)、GSAS-II の PDF 出力との比較 |
| Phase 6 MEM | 完了 (2026-10-11) | `kaisetsu.mem`: FFT で F を計算する MEM(L-BFGS、変数 v = 2√m、λ は割線法で C = 1 に合わせる)、Sakata-Sato の ZSPA(検算用)、負の散乱長の 2 チャンネル(正負エントロピーで 1 変数に還元)、対称操作で反射を展開、CCP4/XPLOR/VESTA grd 書き出し、断面・線分。Rietveld 分配の F_obs と σ から MEM を作る `mem_from_project`、MPF(`run_mpf`: MEM の |F| を固定した表でパターンフィッティング→再分配→再 MEM)。Pawley 法(`start_pawley`: 残差評価ごとに強度を非負線形最小二乗で解く、完全重なりは現在比で分配、σ と相関)。検証: NaCl・ルチルの合成 F で原子位置の極大と電子数を回収、PbSO4 実データで Pb に最大密度。記録: `docs/validation/phase6_mem.md`。重なり反射の G 拘束(`overlap_groups`、GUI の選択肢)も実装。2026-10-17: λ の探索で、目標の近くでは C が落ち着くまで内側の L-BFGS を続ける(反復上限で打ち切った C は λ について単調でなく、macOS の CI で C = 1.08 のまま探索上限に達した。内側の予算を 400 に減らしても再現)。v0.1.14: 打ち切った C を lo / hi に使わず収束した解だけで区間を決める(予算 150〜2000 の 27 ケースすべてで C = 1 ± 0.05)。X 線の F_obs から f′, f″ を除き F000 = Σf0 と整合(PbSO4 で Pb の電子数 −4% が解消)。残課題: Dysnomia との数値比較 |
| Phase 7(将来項目) | 一部完了 (2026-10-12) | TOF 中性子(GSAS 型プロファイル、numba 一括計算、波長依存吸収、POWGEN NAC の精密化で GSAS-II と Rwp 8.40 vs 8.47%・全パラメータ 3σ 以内、`docs/validation/phase7_tof.md`)、Sabine 消衰補正(GSAS-II と一致)、Stephens 異方的歪み、一軸異方的な結晶子サイズ(GSAS-II の uniaxial と同じ)、球面調和関数の集合組織(円筒対称、ラウエ群不変な調和関数を射影で自動生成)、逐次精密化、英語 UI(主要メニュー)を実装。Windows インストーラ(Inno Setup、`--smoke-test` による起動確認付き)と GitHub Actions の CI / Release も整備(2026-10-12)。Z-Rietveld の Type0m プロファイル(iMATERIA BS・SE の計算曲線から逆算、時定数の単位 = 擬 Voigt の FWHM、2026-10-13)、opXRD リーダーと spglib による対称性検出、公開データ 13 本での「一発の標準解析」と「真面目な解析」の比較(`docs/validation/opxrd_cases.md`、2026-10-13。Le Bail 分配の背景混入を修正。格子定数・ピーク幅が発散したときに hkl 候補とピーク窓の点数の上限で止める `PatternSizeError`、格子定数の範囲は初期値の 0.5〜2 倍)。Le Bail で格子定数だけを速く出す入口(`refine.lattice`、GUI の「Le Bail で格子定数だけ」、装置テンプレート *.kaisetsu-inst.json、一括処理 + CSV、Fit2D .chi。放射光マイクロ XRD 向け、合成データで a を 1e-4 Å、距離ずれ 0.1 mm を回収、2026-10-14)。アプリ内の更新確認(`kaisetsu.update`: GitHub Releases の最新版を 1 日 1 回確認、レート制限時はリダイレクト先のタグだけ読む。GUI はヘルプ → 更新を確認、インストーラ版はダウンロードして終了 → インストーラ起動、zip 版・Python 版は案内のみ、2026-10-15)。標準手順の改善(ウィザードの背景 12 項、Kα2 なしの自動試行、重原子が支配する相の軽原子 U_iso 共通化、放射光で SH/L、対象の無い段階の省略、残差の点検 `refine.residual` + `gui.residual_dialog`(未同定ピーク・こぶの候補、自動除外はしない)、ウィザードの Le Bail 並走、2026-10-15)。残差の広いこぶを背景のガウスのハンプにして試す段階と pdCIF リーダー(COD 2240592 の Ba(ClO4)2 で Rwp 11.5 → 7.0%、公表 6.0%。`docs/validation/baclo4_cod2240592.md`、2026-10-15)。ヘルプ → 利用者ガイド(同梱の説明書を窓で表示)。未着手: 磁気構造、2D 画像積分(pyFAI)、コード署名 |

---

## 1. 目的

初心者でも使える日本語対応の粉末回折解析プログラムを作る。
GSAS-II / FullProf は強力だが、初心者には操作が難しく日本語にも対応していない。
最終目標は Rietveld 解析だけでなく、**PDF(二体分布関数)解析**と **MEM(最大エントロピー法)電子/核密度解析**まで一貫して扱えること。

### 差別化の方針

- 日本語のGUIと、各パラメータの意味・推奨手順をその場で説明する「ガイド付き精密化」。
- Rietveld・PDF・MEM が同じ結晶構造モデルと同じ精密化エンジンを共有する(将来は Rietveld + PDF の同時精密化も可能な設計)。
- Python スクリプトからも同じ機能が使える(自動化・バッチ処理・教育用)。
- 計算式はすべて文献を明記し、GSAS-II との突き合わせ検証を記録として残す。

---

## 2. 決定事項(2026-10-11 ヒアリング結果)

| 項目 | 決定 |
|---|---|
| 対象データ | 実験室X線(CuKα 等、Kα1/Kα2二重線)、放射光X線、定波長中性子。**TOF中性子は将来対応** |
| 技術スタック | Python + NumPy/SciPy(+numba で高速化)、GUI は PySide6 + pyqtgraph |
| 計算エンジン | Rietveld 計算コア(構造因子・プロファイル・最小二乗)は自前実装。CIF・空間群・散乱因子などは商用利用可能なライブラリを利用 |
| ライセンス方針 | 依存ライブラリは商用利用可能なもの(BSD/MIT/MPL/LGPL)に限定。GPL は使わない |
| 品質水準 | 企業の研究所でも使えるレベル(検証記録・テスト・再現性・ドキュメント) |
| 最初の目標 | エンジン先行。スクリプトで実データを精密化できる状態を先に作り、GSAS-II と結果を突き合わせてから GUI に進む |
| 検証データ | 手元に実データなし。公開データ(GSAS-II 同梱の PbSO4 ラウンドロビンデータ等)と合成データで進める |
| 比較ソフト | GSAS-II 5.7.4 をローカルに導入済み(`~/gsas2main`、Python 3.13)。`GSASIIscriptable` で同じデータ・同じモデルを精密化し、結果を突き合わせる |
| 配布 | GitHub(kinjo-tohoku/kaisetsu)で公開。タグ `v*` を push すると GitHub Actions が Windows のインストーラ(Inno Setup)と zip を Release に載せ、`releases/latest/download/kaisetsu-windows-setup.exe` の固定 URL で配る。macOS/Linux は `uv tool install`。v0.1.14: 同梱ライセンス一覧は実際に同梱したものから作り、Qt の LGPL-3.0 / GPL-3.0、OpenSSL、Qt third-party の本文を `packaging/licenses/` から必ず入れる(開発用パッケージが混ざればビルドが失敗)。更新は Release の asset digest と SHA-256 を照合。Release は draft で作って asset をそろえてから公開。保存の初期フォルダは「ドキュメント\kaisetsu」。コード署名は利用者が増えてから |
| 名前・ライセンス | パッケージ名 `kaisetsu`(PyPI でも空いている)。自作コードは MIT(2026-10-12 決定)。依存ライブラリのライセンス一覧は `packaging/collect_licenses.py` で配布物に同梱 |
| OS | Windows 中心で開発・テスト。OS固有機能は使わず Mac/Linux でも動くよう書く |

### まだ決めていないこと(必要になった時点で確認)

- 研究室の回折装置のファイル形式(Rigaku .ras/.rasx、Bruker .raw/.brml、PANalytical .xrdml のどれを優先するか)
- docstring の言語(提案: 識別子は英語、docstring・コメントは日本語可、GUI文字列は日本語+翻訳機構)

---

## 3. 全体アーキテクチャ

```
+-----------------------------------------------------+
|  GUI (PySide6 + pyqtgraph)              Phase 4-    |  日本語UI、ガイド付き精密化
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
- **物理式は docstring に出典(文献・式番号)を書く。**

### ディレクトリ構成(案)

```
RietveldProgram/
+- pyproject.toml / uv.lock / README.md / LICENSE
+- src/kaisetsu/
|   +- crystal/      lattice.py, spacegroup.py, atoms.py, structure.py, cif.py
|   +- scattering/   xray.py (f0, f', f''), neutron.py (b), tables/
|   +- reflections/  hkl.py (生成・消滅則・多重度), structure_factor.py
|   +- profile/      pseudo_voigt.py, tchz.py, fcj.py (軸発散非対称), background.py
|   +- pattern/      instrument.py, histogram.py, calculator.py (y_calc の組み立て)
|   +- refine/       parameters.py, constraints.py, lsq.py, rfactors.py, recipe.py
|   +- io/           readers/ (xy, xye, gsa/fxye, xrdml, ras, brml ...), writers/ (CIF, CSV), project.py
|   +- pdf/          reduction.py (I(Q)→S(Q)→G(r)), calculator.py, fit.py
|   +- mem/          mem.py, mpf.py, grid_io.py (VESTA用出力)
|   +- api/          project.py (スクリプト用の窓口)
|   +- gui/          app.py, widgets/, models/, i18n/
+- tests/            unit/, integration/, validation/
+- validation/gsas2/ GSAS-II 側で参照値を作るスクリプト(gsas2main の Python で実行)
+- data/public/      公開テストデータ(出典・ライセンスを README に明記)
+- docs/             ROADMAP.md, theory/ (式と出典), validation/ (突き合わせ記録), user-guide/
+- examples/         スクリプト例
```

---

## 4. 技術スタックと依存ライブラリ

| 用途 | ライブラリ | ライセンス | 備考 |
|---|---|---|---|
| 数値計算 | numpy, scipy | BSD-3 | 最小二乗は scipy.optimize.least_squares から始め、必要なら自前 LM に置換 |
| 高速化 | numba | BSD-2 | Python 3.14 で 0.68 が解決済み |
| 対称性の検出(P1 → 空間群と非対称単位) | spglib | BSD-3 | `crystal/symmetry.py`。opXRD や DFT 出力の全原子セルから空間群を求める |
| CIF・空間群・異常分散 | gemmi | MPL-2.0 | `read_small_structure`, `SpaceGroup.operations()`, `cromer_liberman(z, energy)` を実機確認済み |
| 対称性(補助) | spglib | BSD-3 | 対称性検出・標準化が必要になった場合 |
| 原子散乱因子 f0 | 自前テーブル | - | Waasmaier-Kirfel (1995) / Cromer-Mann 係数を BSD 系ソース(cctbx 等)から出典明記で取り込む。gemmi 0.7.5 の Python API には IT92 テーブルが露出していないため |
| 中性子散乱長 | 自前テーブル | - | Sears (1992) 表を取り込む(periodictable(BSD/PD)からの転載も可) |
| GUI | PySide6 | LGPL-3 | 動的リンクなので商用利用可。必要なら商用ライセンスもある |
| 高速プロット | pyqtgraph | MIT | 数万点のパターン描画・ズーム |
| 静止画出力 | matplotlib | PSF系(BSD互換) | 論文用図 |
| データ保存 | JSON + NumPy .npz | - | プロジェクトファイル(標準ライブラリと NumPy だけ。h5py は使わないまま依存に残っていたので v0.1.16 で外した) |
| 検証(依存ではない) | GSAS-II 5.7.4 | 独自OSS | 別環境で実行し参照値を得るだけ。配布物には含めない |
| PDF検証(任意) | diffpy.pdffit2 | BSD系(要確認) | Phase 5 の比較用 |
| 2D画像積分(将来) | pyFAI | MIT | Phase 7 以降 |

使わないもの: GPL ライブラリ全般、RIETAN-FP / Dysnomia(クローズド。比較対象としてのみ参照)。

Python: `requires-python >= 3.12`。ローカル開発は 3.14(全依存が解決済み)。パッケージ管理は uv、ロックファイルで再現性を保証。

---

## 5. フェーズ別ロードマップ

各フェーズに「成果物」と「受け入れ基準」を置く。基準を満たすまで次へ進まない。

### Phase 0: 基盤整備

- uv プロジェクト初期化(src レイアウト)、pyproject、ruff(lint/format)、mypy、pytest + coverage。
- git 初期化、.gitignore、開発規約、LICENSE(仮)。
- `data/public/` に GSAS-II 同梱の PbSO4 ラウンドロビンデータ(`PBSO4.XRA`, `PBSO4.CWN`, `INST_XRY.PRM`, `inst_d1a.prm`, `PbSO4-Wyckoff.cif`)と `diamond.cif` を出典付きでコピー。
- `validation/gsas2/` に GSAS-II で参照値を書き出す仕組み(gsas2main の Python を subprocess で呼ぶ)。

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
- バックグラウンド: Chebyshev 多項式、固定点補間、(将来)非晶質ハンプ。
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
- 回折データ読み込み: .xy/.xye/.dat、GSAS .gsa/.fxye、PANalytical .xrdml、Rigaku .ras(研究室の形式は確認後に優先)。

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
- 文字列は `tr()` で囲み、英語化できる構造にしておく(翻訳は後)。

受け入れ基準: 初心者が標準試料(Si/LaB6 相当の公開データ)を 10 操作以内で精密化し、Rwp と格子定数を得られる。身内 2〜3 名の試用でつまずいた点を記録・修正。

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
- 検証: 既知構造から計算した F にノイズを加えた合成データで密度ピーク位置・積分電荷を回収。Dysnomia(無償配布)の例題があれば密度分布を比較。

受け入れ基準: 合成データで原子位置に密度極大が再現され、残差 χ^2 が 1 に収束する。実データ(PbSO4 等)で化学的に妥当な密度図が得られ、MPF で Rwp が Rietveld 単独より改善する。

### Phase 7 以降(将来)

- TOF 中性子: 実装済み(`pattern/tof.py`、`profile/tof_profile.py`。GSAS type 3 相当の閉形式、GSAS-II の POWGEN データで積分強度 1% 一致。記録: `docs/validation/phase7_tof.md`)。波長依存の円筒吸収(μR ∝ λ)と Sabine 消衰(CW でも使える、GSAS-II の `GetPwdrExt` と一致)も実装済み。複数バンクの一括読み込み(GUI の「すべてのバンク」)も可能。
- 磁気構造(中性子)。
- 微細構造: 歪みの異方性(Stephens 型)は実装済み(`profile/stephens.py`、ラウエ群の拘束は射影で自動)。
  結晶子サイズの一軸異方性も実装済み(`PhaseContribution.size_axis` / `size_axial_um`、
  1/p(φ) = sqrt(sin²φ/p_i² + cos²φ/p_a²)、CW と TOF の両方)。楕円体モデル、Williamson-Hall は未実装。
- 定量相分析、非晶質量。
- 球面調和関数による集合組織: 実装済み(`profile/texture.py`。試料は円筒対称を仮定し、結晶座標系の
  ラウエ群不変な実球面調和関数(l ≤ 10)を回転平均の射影から数値的に作る。係数は `h{i}:相:sh{l}_{j}`、
  集合組織指数 J = 1 + ΣC² を要約に表示)。試料方位を陽に持つ一般の場合(GSAS-II の SH)は未実装。
- 逐次精密化(温度・時間系列)。
- 2D 検出器画像の積分(pyFAI)。
- 表示の言語: 日本語・英語・中国語(簡体字)(2026-12-13)。画面・メッセージ・精密化のログと注意・要約・CLI を
  `kaisetsu.i18n.tr`(日本語がキー、訳は `src/kaisetsu/locales/{en,zh}`、訳語は `docs/i18n-glossary.md`)で訳し、
  利用者ガイドも `docs/user-guide/{en,zh}`。表示 → 言語 / Language / 语言 と `--lang`(CLI も)、環境変数
  `KAISETSU_LANG`。中国語の表示では簡体字のフォント(Microsoft YaHei UI など)を使う。インストーラは日本語・
  英語(Inno Setup に簡体字中国語の公式の訳が無い)。データの CSV の列名は言語によらず同じ。
- インストーラ、コード署名。

### Phase 8: じっくり自動探索(2026-12-13 決定)

標準手順(決まった順に段階を進める、速い)とは別に、状態を評価して次の手を選び、候補を実際に試して
良くなったものだけを採る探索型の精密化を足す。流れ図:

    CIF + 実測データ → 初期精密化 → 残差・相関・物理的妥当性の評価 → 次の手を選ぶ
      → 複数の手を並べて試す → 改善したか → はい: 最良の状態を保存して評価へ戻る
                                        → いいえ: 戻して別の手 → … → 最終結果と信頼性の評価

決めたこと(2026-12-13):

- **次の手の選び方はルール表 + 実際に試して比べる**(LLM には選ばせない)。オフライン・無料・同じデータ
  なら同じ結果、採った理由を初心者に説明できる。LLM は後から「相談役」として足せる形にしておく。
- **標準手順は残し、新しいモードとして追加**(GUI の別メニュー、CLI の `kaisetsu search`、API の
  `kaisetsu.refine.search.auto_search`)。COD の pdCIF での「自動 vs 著者」(`docs/validation/auto_vs_manual.md`、
  無機 23 件で著者が良い 15 件、差の中央値 +1.2 ポイント)で標準手順より良いと分かったら、ウィザードの既定に
  するかを決める。

設計:

1. 初期精密化 = 標準手順(または今のチェックのまま精密化)。
2. 評価は「問題の一覧」(種類・対象・物理的にあり得ないか)と Σw(y_o − y_c)²・自由な変数の数・残差の
   Durbin–Watson 統計量 d。
3. 手の一覧(ルール表): 選択配向(March-Dollase、結晶系ごとの軸の候補)、非対称、負の U のときの表面粗さ・
   吸収・偏光、残差のこぶのハンプ、背景の項数、決まらない・感度のない・特異な変数の固定、など。
4. 試行は候補ごとにプロジェクトを複製(`clone_project`)して全部の自由な変数で精密化する。段階 2 で
   プロセス並列にする(複製は保存形式の辞書なので別プロセスに渡せる)。
5. 採否: 変数を足す手は Hamilton の R 因子比検定(F 検定、α = 0.01)。粉末の残差は隣どうしが強く相関して
   いるので、データ点の数ではなく有効データ数 n (1 − ρ)/(1 + ρ)(ρ = 1 − d/2)で検定する(そのままだと
   どんな変数でも有意になる)。変数を減らす手は、悪化が有意でなく問題が 1 つ以上解けるときだけ。
   物理的にあり得ない値(負の U、占有率の範囲外、幅の番人の違反、上下限への張り付きなど)が新しく出た
   試行は採らない。
6. どの手も通らなければ、単独では有意に届かなかった良い手の組み合わせを 1 回試し(別の戦略)、それも
   だめなら止める。時間の上限と中止も効く。
7. 最終結果に、試した手・採った手・捨てた理由の記録と、残った問題・強い相関を付ける。段階 3 で初期値を
   揺すって解き直し、同じ答えに戻るか(ばらつきと esd)で信頼度を出す。

段階: 1 = エンジン本体(順に試す)・API・CLI・手の一覧の最初の版と検証、2 = 並列化・時間の予算・GUI、
3 = 揺すって解き直す信頼性の評価。多相の手(相ごとのスケールなど)・Stephens・一軸サイズ・球面調和関数は
後から手の一覧に足す。

---

## 6. 検証戦略

1. **単体テスト**: 純粋関数(d 値、多重度、f0、プロファイル関数の積分=1 など)。
2. **性質テスト**: 対称操作で F が不変、Friedel 対、格子定数を変えたときの d の単調性。
3. **回帰テスト**: 固定入力に対する数値を固定し、意図しない変化を検出。
4. **ラウンドトリップ**: 合成パターンから真値を回収。
5. **外部突き合わせ**: GSAS-II(Rietveld)、pdffit2(PDF)、Dysnomia(MEM)。比較スクリプトとその結果(バージョン・日付・差分表)を `docs/validation/` に残す。
6. **公開実データ**: GSAS-II 同梱 PbSO4(実験室X線・D1A中性子)、GSAS-II チュートリアル公開データ(放射光・中性子)、diffpy の Ni PDF データ。出典とライセンスを `data/public/README.md` に明記する。
7. **初心者の使い方の再現**: opXRD(Zenodo、CC BY 4.0)の構造ラベル付きパターンに GUI の既定で一発の標準解析を当て、人が順に確かめる手順(異物除外・ハンプ・Kα2・背景・配向・Stephens)と Le Bail を並べて、「一発で何がダメか」を記録する(`docs/validation/opxrd_cases.md`)。標準手順やウィザードの既定を変えたら再実行する。

---

## 7. 品質基準(企業の研究所で使えるレベル)

- 物理式には必ず出典を書く(Young『The Rietveld Method』、Pecharsky & Zavalij、GSAS-II マニュアル、FullProf マニュアル、Finger-Cox-Jephcoat 1994、Thompson-Cox-Hastings 1987、Dollase 1986、Sakata & Sato 1990、Takata 2008、Juhás 2013、Proffen & Billinge 1999、Farrow 2007 など)。
- 型ヒント必須、ruff + mypy をクリーン、コアのテストカバレッジ 80% 以上。
- 再現性: uv.lock で依存固定、乱数シード固定、numba は fastmath を既定で無効。
- 数値: 倍精度、微分は有限差分との突き合わせテスト、桁落ちしやすい式(TCH の η・Γ)は安定形で実装。
- ユーザー向けメッセージ(エラー・警告・ログ)は日本語。内部ログは構造化(logging)。
- プロジェクトファイルにスキーマバージョンを持ち、旧バージョンを読めるようにする。
- 変更は必ず git 管理。検証記録は結果と一緒にコミット。

---

## 8. 次の一歩

Phase 0〜6 は完了(進捗表参照)。この先の優先順位:

1. 身内 2〜3 名での試用と、つまずいた点の修正(入門ガイドの改訂)。研究室の回折装置のファイルを 1 つ受け取って
   リーダーを確認する(Bruker RAW4.00 は合成テストのみ)。
2. TOF 中性子は実装済み(吸収・消衰・複数バンク・GSAS-II との精密化比較も)。残りは磁気構造など。
3. Dysnomia との MEM の数値比較(例題データが要る)。磁気構造。結晶子サイズの楕円体モデル。
4. 説明文・ダイアログ本文の英語化(主要メニューは `--lang en` で済んでいる)。GitHub に push 済み。Release は
   `v0.1.0`(2026-10-12)、`v0.1.1`(2026-10-13: Type0m、opXRD、Le Bail 分配の修正、発散ガード)、
   `v0.1.2`(2026-10-13: Type0m τ=Γ、Chebyshev 背景の定義域)、`v0.1.3`(2026-10-15: Le Bail 格子定数、
   初期値に戻す、偽の相関の修正)、`v0.1.5`(2026-10-15: 標準手順の改善、下記 5)、`v0.1.6`(2026-10-15:
   利用者ガイド F1、残差のこぶ → 背景ハンプの自動試行、pdCIF リーダー、Ba(ClO4)2 サンプル)、
   `v0.1.7`(2026-10-15: パラメータ欄を狭くできるように、窓の配置の記憶)、`v0.1.8`(2026-10-15:
   格子定数の初期値の走査、U_iso 異常の診断、コマンドライン kaisetsu-cli)、`v0.1.9`(2026-10-15:
   軽原子 U が負なら共通化してやり直す後処理、X 線で D を H として扱う)、`v0.1.10`(2026-10-16:
   Le Bail の分配更新の修正。範囲外の反射の暴走、最小二乗と同じ重みの分配、「精密化」で収束まで回す)、
   `v0.1.11`(2026-10-16: 説明できないピークの一覧を d 値付きで書き出す。残差の点検のコピー / CSV、
   コマンドラインの `--unexplained`)、`v0.1.12`(2026-10-16: ウィザードの Rietveld / Le Bail 切り替え、
   Le Bail のメニュー名、図のカーソルで反射の hkl・d・相対強度)、`v0.1.13`(2026-10-17: 外部コードレビューの
   5 件を修正。特殊位置の定数項、Friedel 対の平均、跨ぎ拘束のヤコビアン、CIF の占有率 0、未収束の表示。
   `docs/validation/review_2026-10-17.md`)、`v0.1.14`(2026-10-17: Opus 5.5 によるコード全体のレビュー。
   平板の標準手順でゼロ点 / 試料変位 / 両方を試して選ぶ、3 桁に丸めた特殊位置の乗せ直し、未保存の確認と
   実行中のガード、逐次精密化の分離、RIETAN 誤判定、CW の試料広がりの 8 ln2、PDF の Q_max と Lorch 窓、
   MEM の異常分散と λ 探索、Qt の LGPL 本文の同梱、更新の SHA-256 照合ほか 30 件。
   `docs/validation/review_opus_2026-10-17.md`)、`v0.1.15`(2026-10-18: GLM / DeepSeek のレビュー 22 件のうち
   18 件を採用。裏取りで見つかった GSAS 旧 .prm の Kα2 比と偏光の取り違え(実験室 X 線で Kα2 が 1.4 倍)、
   位置の補正の比検定、数値微分の刻みの境界、格子定数走査の重複、逐次精密化のフィット範囲ほか。
   `docs/validation/review_glm_deepseek_2026-10-17.md`)、`v0.1.16`(2026-10-18: 外部コードレビュー 32 件のうち
   28 件を採用。GSAS 形式の 0〜180° 走査の TOF 誤判定、表で直した格子定数の消失、装置ダイアログを開くだけで
   Kα2 比が戻る、残差の点検のハンプが表に出ない、混合サイトの従属占有率の範囲、GUI の標準手順を CLI と同じ
   1 回の実行に、モデル変更時の結果の無効化、拘束 esd の共分散、h5py を依存から外す。
   `docs/validation/review_2026-10-18.md`)、`v0.1.17`(2026-10-19: v0.1.16 の kaisetsu.exe がウイルスバスターの
   機械学習判定 TROJ.Win32.TRX.XXPE50F13035 で隔離されたので、exe とインストーラにバージョン情報を付け、CI で
   PyInstaller の起動部分(bootloader)を sdist から MSVC で自前ビルドするようにした。`packaging/exe_version.py`、
   `build_windows.ps1` が配布版のハッシュと違うことを確かめる)、`v0.1.18`(2026-12-13: Codex(gpt-6.3-astra)と Claude 8 班の全体レビュー約 95 件をすべて対応(標準手順の位置補正の縮退と Kα2 の試行の順序、R_Bragg の対象、ファイルのヒントの Kα2、FullProf の10I8、VESTA .grd の軸順、CIF のブロック・文字コード・異方性 B、強度だけの形式、放射光の細いピークの幅、集合組織の基底、Ru4+ / Bi5+ の散乱因子、Pawley の範囲外の反射、MEM の Pawley 経路、表の編集欄、Ctrl+Z ほか。`docs/validation/review_2026-12-12.md`)、公開データ 9 種類と Zenodo の実データ 178 本での確認(Rigaku .asc の誤読、小数点がカンマのテキスト、幅の番人の下限、走査で動かない相の使い回し、格子定数が大きく動いたときの注意。`docs/validation/realdata_2026-12-12.md`)、中性子の同位体の選択(¹¹B の LaB6 で R_Bragg 5.1 → 1.2%)、Gemini 4 Neon のレビュー 2 回分、格子定数の走査を広げる判定(`docs/validation/cell_scan.md` 6 節)、MEM の λ 探索が目標の C に届かないときは C が平らになったところで止めて C が最小の解を返す(以前は上限まで λ を上げ、計算機によっては平らな密度を返した。GitHub Actions の Windows で発覚))、`v0.1.19`(2026-12-13: 表示の言語を日本語・英語・中国語(簡体字)に。画面・メッセージ・精密化のログと注意・要約・CLI・利用者ガイドを訳し、表示 → 言語 / Language / 语言 と `--lang`、中国語の表示では簡体字のフォントを使う。データの CSV の列名は言語によらず同じ。じっくり自動探索の段階 1(Phase 8。状態を評価して手を試し、有意に良くなった手だけを採る。CLI の `kaisetsu search`))。アプリ内の
   更新確認は v0.1.4 から。説明書(`docs/user-guide`)は配布物に同梱し、ヘルプ → 「利用者ガイド」(F1)で
   アプリの中から読める(2026-10-15)。コード署名は利用者が増えてから、としていたが、2026-10-19 のウイルスバスター
   の誤検知で初心者が最初の警告で離脱する問題が現実になった。v0.1.17 の対策(バージョン情報、bootloader の
   自前ビルド)で収まらなければ署名に進む(個人の OSS なら Certum の Open Source 証明書か SignPath Foundation)。
5. (2026-10-15 に実装)opXRD 13 本の比較(`docs/validation/opxrd_cases.md`)から出た標準手順の改善:
   ウィザードの背景 12 項、Kα2 なしの自動試行(0.3 ポイント改善で採用)、重原子が散乱能の 70% 以上を占める相の
   軽原子 U_iso 共通化、放射光で SH/L、未同定ピークとこぶの候補提示(「残差の点検」、自動除外はしない)、
   ウィザードの Le Bail 並走。Stephens と選択配向の自動試行は過剰パラメータの懸念があるので手動のまま。
   2026-10-16: ウィザードに「解析の種類」(Rietveld / Le Bail。Le Bail では相を Le Bail 法にして構造の段階と
   Le Bail 並走を外す)、メニュー名を「Le Bail で自動解析(格子定数とプロファイルだけ)」と
   「相の設定(Rietveld / Le Bail / Pawley、…)」に(「格子定数だけ(放射光マイクロ XRD 向け)」では
   普通のデータの Le Bail に使えると分からず、「どうやったら Le Bail できるんだ」となった)。
   同日: 図のカーソルに近い反射の hkl・d・相対強度を左上のラベルに出す(`PatternPlot.reflections_near`、
   4 ピクセルか FWHM の 0.6 倍以内、近い順に 4 本。選択配向の確認用、ユーザー要望)。
   同日追加: 「残差のこぶを背景に試す」段階(ピーク幅のあとで残差の広いこぶをガウスのハンプにして
   Rwp 0.5 ポイント改善で採用。ガラスキャピラリ・非晶質向け。PbSO4 に幅 12° のこぶを合成した試験で
   Chebyshev 12 項 Rwp 28% → ハンプ 8%、20 項でも 11%)。人が足したハンプ(h*:hump*:*)も
   「スケールと背景」で動く(以前は標準手順で動かなかった。Ba(ClO4)2 のガラスのこぶが合わない報告から)。
   こぶの候補の高さの下限は最強ピークの 1%(5% では COD 2240592 の Ba(ClO4)2 で多項式が吸い残した
   2% のこぶを拾えなかった。`docs/validation/baclo4_cod2240592.md`)。同じ CIF に粉末データが入っている
   pdCIF(COD、Acta E)を `io/readers/pdcif.py` で読む。
   パラメータ欄はノート PC で狭くできなかった(ドックの最小幅 400 px と横並びのボタン 9 + 3 個で
   600 px 以上)ので、ボタンの行を折り返す `gui/flow_layout.py` にして最小幅を外し(約 220 px)、
   窓の大きさとドックの配置を QSettings に記憶する(2026-10-15、v0.1.6 の後)。テストが利用者の
   レジストリを汚さないように `KAISETSU_SETTINGS_FILE` で設定の置き場所を ini に切り替えられる。
   相見「リートベルト解析の自動化による解析バイアスの除去と高速化」(電気化学 94, 264 (2026)、
   AutoRietveld)から取り込んだもの(2026-10-15、v0.1.8): (a) 標準手順と Le Bail 格子定数の最初に
   「格子定数の初期値を振る」段階(`refine/cell_scan.py`: ±1% を高角端のピーク幅の 0.4 倍の刻みで
   走査し、スケールだけ解析的に合わせた Rwp が最小の初期値から始める。±1% の断面に谷が無ければ
   ±3%(2026-12-13 に「Rwp > 25% なら」から変更)。独立な軸が複数なら各軸を 3 周まで)。合成 LaB6(放射光級の幅)で +0.6% のずれから
   「格子定数とピーク位置」が谷を見つけられず、±3% で発散していたのが、全部 1.5〜4 秒で真値に戻る
   (`docs/validation/cell_scan.md`)。(b) 逐次精密化で失敗か Rwp が前の 1.5 倍 + 2 ポイントより
   悪ければ格子定数を振り直して再精密化(相転移・大きな熱膨張)。(c) 同じ相の他のサイトの 4 倍を
   超える U_iso を「空間群・元素・占有率の疑い」として診断に出す。(d) 利用者ガイドに内標準法と
   精密化順序(ゼロ点を先に動かすと格子定数のずれを吸う)の注意。AutoRietveld 本体は RIETAN-FP が
   要るので依存にはしない。
   コマンドライン `kaisetsu`(`src/kaisetsu/cli.py`: refine / calc / lattice / sequence / presets /
   selftest。インストールした版でもコマンドラインから使えるように。2026-10-15、v0.1.8)。
   配布物は同じフォルダに GUI の kaisetsu.exe とコンソールの kaisetsu-cli.exe
   (PyInstaller の Analysis を共有して起動スクリプトだけ差し替え)、インストーラに「PATH に追加」の
   タスク(HKCU の Environment\Path、アンインストールで外す)。装置プリセットは
   `pattern/presets.py`、CSV 出力は `io/export.py` に出して GUI と共用。
   COD の pdCIF(粉末データ・精密化済み構造・著者の計算パターンが 1 つの CIF に入ったもの)101 件で
   自動解析(標準手順の一発)と著者の手動解析を同じデータ・重み・式で比較(2026-10-15、
   `docs/validation/auto_vs_manual.md`)。無機 23 件で自動が良い 7、同等 1、著者が良い 15(中央値
   +1.2 ポイント)。条件が分かっている前提で残る差は、第二相が構造に無い(一覧を出して他のソフトで
   探す → 2026-10-16 に実装: 残差の点検の各ピークに d 値 `ResidualPeak.d`(ゼロ点・試料位置の補正を
   外す `residual.observed_d_spacing`)、「ピーク一覧をコピー」(タブ区切り)と「CSV に書き出す」
   `io.export.write_unexplained_peaks_csv`、コマンドラインの `--unexplained`。COD 2019203 の一覧は
   未同定の d = 2.972 / 2.574 / 1.820 / 1.551 / 1.485 Å が LiCl(a = 5.14 Å)の 111 / 200 / 220 / 311 /
   222 と一致。第二相の自動同定はしない)、軽原子の U が個別に決まらない(閾値に加えて「負か下限なら共通化してやり直す」
   後処理 `_retie_negative_light_uiso` と `Step.after` を追加)、反射ごとの幅の違いと選択配向
   (手動のまま)。変調構造・TOF の pdCIF・有機の拘束付き精密化は対象外。目的は初心者が自分で測った
   データなので、公開データ特有の事例には合わせない。
   Le Bail の分配更新の不具合を修正(2026-10-16、Le Bail で強度が合わない件から)。
   データ範囲の外(x_max + マージン 2°)にある反射は裾だけがデータに掛かり、分配で得る "観測" 強度が
   裾の点の観測/計算比になって暴走していた(PbSO4 CuKα で 2θ = 161° の反射が 1e3 倍に膨らみ、更新の
   たびに Rwp 51 → 2700%、`le_bail_recipe` の最終 Rwp が 3e14 %。他の反射は下限 1e-4 × 最大値に
   引きずられて全部が狂う)。中心がフィット範囲(x_min, x_max、除外領域)の外の反射は更新せず範囲内の
   中央値にし、分配にはフィット範囲の点だけを使う(`rfactors.reflections_inside`、`partition_*`
   の mask / inside。反射レポートと MEM の F_obs も同じ)。あわせて `Project.refine` は Le Bail の
   更新を最小二乗の前に収束まで回し(`le_bail_update(max_iter=10)`、Σ|ΔF²|/ΣF² < 1e-3)、
   `le_bail_cycles=0`(GUI の「精密化」ボタン)なら Rwp の改善が 1e-4 未満になるまで最大 5 回
   繰り返し、終了時の計算パターンを更新後の強度で計算し直す。`start_le_bail` は初期値を作った
   あと分配で観測に合わせる(スケール固定のまま構造の強度だと桁が違う)。さらに、Rietveld の
   分配(中心部の面積合わせ)だけでは裾の合わない放射光データで「強度が下がる → 最小二乗が背景を
   上げる → 強度がさらに下がる」の循環で悪化する(COD 1508532: Rietveld 4.45% に対し 12.6%)ので、
   精密化の中の更新は点ごとの比を最小二乗と同じ重み w c² で平均する(孤立した反射では重み付き
   最小二乗のスケールと同じ。`partition_intensities(weights=...)`)。幅が外れた初期値では面積
   合わせの方が正しいので、表を作った直後と各 `refine` の最初の周期は面積合わせのまま。PbSO4 全範囲で
   「精密化」1 回の Rwp 89% → 8.4%、標準手順 3e14 % → 8.2%、1508532 は 3.9%
   (`docs/validation/lebail_outside_range.md`)。`auto_vs_manual.md` の Le Bail 下限はこの不具合の
   影響を受けていたので出し直した。
