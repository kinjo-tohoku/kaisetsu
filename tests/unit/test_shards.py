"""テストを組に分けて同時に走らせる仕組み(`pytest --shard I/N`、tools/pytest_shards.py)。"""

from __future__ import annotations

import json

from tests.conftest import DURATIONS, shard_assignment


def test_every_test_goes_to_exactly_one_shard() -> None:
    ids = [f"tests/unit/test_x.py::test_{k}" for k in range(103)]
    for count in (1, 2, 3, 4, 7):
        shard = shard_assignment(ids, {}, count)
        assert len(shard) == len(ids) and set(shard) == set(range(count))
        # 重さが同じなら、数はほぼ同じになる
        sizes = [shard.count(j) for j in range(count)]
        assert max(sizes) - min(sizes) <= 1
    # 同じ入力なら同じ配り方(どのプロセスも同じ答えを出す)
    assert shard_assignment(ids, {}, 4) == shard_assignment(ids, {}, 4)


def test_heavy_tests_are_spread_over_the_shards() -> None:
    ids = [f"t::heavy{k}" for k in range(4)] + [f"t::light{k}" for k in range(40)]
    weights = {"t::heavy0": 300.0, "t::heavy1": 150.0, "t::heavy2": 100.0, "t::heavy3": 90.0}
    shard = shard_assignment(ids, weights, 4)
    assert sorted(shard[:4]) == [0, 1, 2, 3]  # 重い 4 つは別々の組
    load = [0.0] * 4
    for node, j in zip(ids, shard, strict=True):
        load[j] += weights.get(node, 0.3)
    # いちばん重いテスト(300)より重い組は無く、軽いテストは軽い組に集まる
    assert max(load) == 300.0
    assert shard[4:].count(shard[0]) == 0


def test_recorded_durations_are_readable() -> None:
    """所要時間の記録は nodeid → 秒。記録に無いテストは既定の重さで配るので、古くても動く。"""
    data = json.loads(DURATIONS.read_text(encoding="utf-8"))
    assert len(data) > 50 and all(isinstance(v, float) and v >= 1.0 for v in data.values())
    assert all(k.startswith("tests/") and "::" in k for k in data)
