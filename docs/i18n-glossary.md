# 翻訳の用語集(日本語 / English / 中文)

kaisetsu の表示文字列(`kaisetsu.i18n.tr`)と利用者ガイドの訳語はこの表にそろえる。
訳は `src/kaisetsu/locales/en/*.py` と `src/kaisetsu/locales/zh/*.py`(日本語の文字列がキー)。

## 書き方の約束

- **English**: メニュー・ボタンは文頭だけ大文字(sentence case、例 "Load diffraction data…")。
  省略記号は "…"(1 文字)。文は平易に、主語は省いてよい。
- **中文(简体)**: 中国本土の簡体字。文中の句読点は全角(，。：；？！ と （ ）)。パラメータ名・
  数値・単位・コード・ファイル名・英字の固有名(Rietveld、Le Bail、Pawley、March-Dollase、GSAS-II、
  VESTA、CIF)は半角のまま。メニューのアクセラレータは "文件(&F)" のように半角の (&F)。
- 差し込み `{name}` / `{x:.3f}` は名前も書式もそのまま残す(語順は訳語に合わせて動かしてよい)。
- パラメータ名(`h0:inst:zero` など)、`*.kaisetsu.json`、コマンド名は訳さない。

## 用語

| 日本語 | English | 中文 |
|---|---|---|
| 精密化 / 精密化する | refinement / refine | 精修 |
| 標準の手順 | standard recipe | 标准流程 |
| ウィザード / はじめての精密化 | wizard / first refinement | 向导 / 首次精修 |
| じっくり自動探索 | thorough automatic search | 深度自动搜索 |
| 段階 | stage | 阶段 |
| 試行 / 試す | trial / try | 尝试 |
| 回折データ | diffraction data | 衍射数据 |
| ヒストグラム | histogram | 数据集 |
| 相 | phase | 物相 |
| 格子定数 | lattice parameters | 晶胞参数 |
| 空間群 | space group | 空间群 |
| 原子座標 | atomic coordinates | 原子坐标 |
| サイト | site | 位点 |
| 変位パラメータ(U_iso) | displacement parameters | 原子位移参数 |
| 占有率 | occupancy | 占位率 |
| スケール因子 | scale factor | 标度因子 |
| 背景 | background | 背景 |
| 非晶質のこぶ / (残差の)こぶ | amorphous bump / bump | 非晶弥散峰 / 弥散峰 |
| ハンプ(背景の部品) | hump | 驼峰 |
| ピーク幅 / ピーク形 | peak width / peak shape | 峰宽 / 峰形 |
| 非対称 | asymmetry | 不对称性 |
| ゼロ点 | zero point | 零点 |
| 試料変位 / 試料高さのずれ | sample displacement / sample height error | 样品位移 / 样品高度偏差 |
| ピーク位置の補正 | peak-position correction | 峰位校正 |
| 選択配向 | preferred orientation | 择优取向 |
| 表面粗さ | surface roughness | 表面粗糙度 |
| 吸収 | absorption | 吸收 |
| 微小吸収 | microabsorption | 微吸收 |
| 消衰 | extinction | 消光 |
| 偏光 | polarization | 偏振 |
| 結晶子サイズ | crystallite size | 微晶尺寸(「晶粒」は結晶粒 grain の意味にだけ使う) |
| 歪み(微小歪み) | (micro)strain | 微应变 |
| 集合組織 / 球面調和関数 | texture / spherical harmonics | 织构 / 球谐函数 |
| 除外領域 | excluded region | 排除区域 |
| データ範囲(フィット範囲) | fit range | 拟合范围 |
| 残差 / 残差の点検 | residual / residual inspection | 残差 / 残差检查 |
| 説明できないピーク(未同定) | unexplained (unindexed) peak | 未归属峰(未指标化峰) |
| 強度の不一致 | intensity mismatch | 强度不符 |
| 反射 | reflection | 反射(布拉格反射) |
| 多重度 | multiplicity | 多重度 |
| 構造因子 | structure factor | 结构因子 |
| 磁気構造 | magnetic structure | 磁结构 |
| 磁気モーメント | magnetic moment | 磁矩 |
| 磁気空間群 / 磁気対称操作 | magnetic space group / magnetic symmetry operation | 磁空间群 / 磁对称操作 |
| 時間反転 | time reversal | 时间反演 |
| 磁気形状因子 | magnetic form factor | 磁形状因子 |
| ランデの g 因子 | Landé g factor | 朗德 g 因子 |
| 変調構造 / 非整合 / 整合 | modulated structure / incommensurate / commensurate | 调制结构 / 非公度 / 公度 |
| 変調ベクトル | modulation vector | 调制矢量 |
| 基本構造 | basic structure | 基本结构 |
| 衛星反射 / 主反射 / 次数 | satellite reflection / main reflection / order | 卫星反射 / 主反射 / 级数 |
| 高調波 | harmonic | 谐波 |
| 超空間群 | superspace group | 超空间群 |
| スピン密度波 / 電荷密度波 | spin density wave / charge density wave | 自旋密度波 / 电荷密度波 |
| らせん / サイクロイド | helix / cycloid | 螺旋 / 摆线 |
| 装置 / 試料 | instrument / sample | 仪器 / 样品 |
| 放射線 / 波長 | radiation / wavelength | 辐射 / 波长 |
| 実験室 X 線 / 放射光 / 中性子 | laboratory X-ray / synchrotron / neutron | 实验室 X 射线 / 同步辐射 / 中子 |
| 飛行時間(TOF) | time of flight (TOF) | 飞行时间(TOF) |
| モノクロメータ / フィルタ | monochromator / filter | 单色器 / 滤片 |
| 平板(Bragg-Brentano)/ 毛細管(Debye-Scherrer) | flat plate / capillary | 平板 / 毛细管 |
| 同位体 / 散乱長 | isotope / scattering length | 同位素 / 散射长度 |
| 電子密度 / 核密度 | electron density / nuclear density | 电子密度 / 核密度 |
| 最大エントロピー法(MEM) | maximum entropy method (MEM) | 最大熵法(MEM) |
| 二体分布関数(PDF) | pair distribution function (PDF) | 原子对分布函数(PDF) |
| 連続データ / 逐次精密化 | data series / sequential refinement | 系列数据 / 序列精修 |
| 拘束 | constraint | 约束 |
| 固定 / 動かす | fix / refine (vary) | 固定 / 精修(放开) |
| 初期値 | initial value | 初始值 |
| 収束 / 未収束 | converged / not converged | 收敛 / 未收敛 |
| 評価回数の上限 | evaluation limit | 评估次数上限 |
| 相関 | correlation | 相关性 |
| 感度が無い | no sensitivity | 不敏感(「数据对 {name} 不敏感」「数据对该参数不敏感」の形で) |
| 決まらない | not determined | 无法确定 |
| 重量分率 | weight fraction | 质量分数 |
| 注意 | note | 注意 |
| 結果の要約 | summary | 结果摘要 |
| プロジェクト | project | 项目 |
| 読み込む / 書き出す / 保存 | load / export / save | 读取 / 导出 / 保存 |
| 設定 | settings | 设置 |
| 中止 / 元に戻す | stop / undo | 停止 / 撤销 |
| 更新を確認 | check for updates | 检查更新 |
| 利用者ガイド | user guide | 用户指南 |
