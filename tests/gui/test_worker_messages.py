"""精密化ワーカーが、標準手順の説明の行(判断の理由と最後の報告)をログ欄に流すこと。

以前は「開始」と「完了: Rwp …」しか流さず、ピーク位置の補正にどれを採ったか、構造の
パラメータを戻したか、このデータでどこまで決まったか、が画面のログ欄に出なかった
(プロジェクトのログには入っていて、結果の要約と保存したファイルでしか読めなかった)。
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from kaisetsu.gui.worker import RefineWorker
from kaisetsu.refine.recipe import standard_recipe
from tests.unit.test_recipe_end_trials import SH_L_SETTING, _project, _synthetic


def test_worker_forwards_the_recipe_explanations() -> None:
    proj = _project(_synthetic(SH_L_SETTING), sh_l=SH_L_SETTING)
    recipe = standard_recipe("*", "h0", humps=False, cell_scan=False, asymmetry=False)
    worker = RefineWorker(proj, recipe, max_cycles=10)
    lines: list[str] = []
    done: list[tuple[bool, str]] = []
    worker.progress.connect(lines.append)
    worker.finished.connect(lambda ok, msg: done.append((ok, msg)))
    worker.run()
    assert done and done[0][0], done
    text = "\n".join(lines)
    assert "ピーク位置の補正は" in text  # 試行の採否と理由
    assert "このデータで決まっています" in text  # 点検の結果
    assert "どこまで決まったか" in text  # 最後の報告
    assert "動かした構造のパラメータまで決まりました" in text
    # 段階の R 因子の行は「完了」の行と同じ値なので流さない
    assert not any(line.lstrip().startswith("レシピ") and "Rwp = " in line for line in lines)
    # 同じ行を 2 回流さない
    explained = [line for line in lines if "ピーク位置の補正は" in line]
    assert len(explained) == 1
