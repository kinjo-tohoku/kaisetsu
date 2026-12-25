"""kaisetsu: 初心者向け・日本語対応の粉末回折解析プログラム(Rietveld / PDF / MEM)。"""

import os

# 並列計算(numba が使う OpenMP)のスレッドは、既定では仕事の合間を空回りして待つ。パターン計算の
# 合間には 1 コアで動く計算が挟まるので、空回りがコアと電力の取り合いになる。眠って待たせると、
# 全コアで 1 本を解く時間が 2 割ほど短くなる(docs/validation/speed_identity.md)。計算の結果は
# 変わらない。OpenMP が動き出す前に決める必要があるので、ここで設定する。利用者が自分で指定して
# いれば、そのまま。
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

__version__ = "0.1.28"
