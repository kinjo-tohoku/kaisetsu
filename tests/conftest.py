"""pytest 共通設定。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "public"
REFERENCE_DIR = ROOT / "validation" / "reference"


#: テストごとの所要時間の記録 [秒](1 秒以上のものだけ)。`--shard` が組の重さをそろえるのに使う。
#: 作り直しは `uv run python tools/pytest_shards.py --record`。記録に無いテストは既定の重さで配る
DURATIONS = ROOT / "tests" / "durations.json"
_DEFAULT_WEIGHT = 0.3
_recorded: dict[str, float] = {}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--shard",
        default=None,
        metavar="I/N",
        help="テストを N 組に分けたうちの I 番目だけを走らせる(1 から数える)。"
        "tools/pytest_shards.py が N 個のプロセスを同時に走らせるのに使う",
    )
    parser.addoption(
        "--record-durations",
        default=None,
        metavar="FILE",
        help="テストごとの所要時間(準備・本体・後始末の合計)を JSON に書く",
    )


def shard_assignment(node_ids: list[str], weights: dict[str, float], count: int) -> list[int]:
    """テストを count 組に配る(戻り値は各テストの組の番号、0 から)。

    重いテストから順に、その時点でいちばん軽い組へ入れる。重さは記録した所要時間、記録に無ければ
    既定値。どのプロセスも同じ順にテストを集めるので、同じ配り方になる。
    """
    weight = [float(weights.get(n, _DEFAULT_WEIGHT)) for n in node_ids]
    order = sorted(range(len(node_ids)), key=lambda k: (-weight[k], k))
    load = [0.0] * count
    shard = [0] * len(node_ids)
    for k in order:
        j = min(range(count), key=lambda i: (load[i], i))
        shard[k] = j
        load[j] += weight[k]
    return shard


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """--shard I/N: 集めたテストを N 組に配り、I 番目の組だけを残す。

    N 個の組を合わせると全部のテストがちょうど 1 回ずつ走る。`-m` や `-k` で絞ったあとの
    テストを配る(trylast。絞る前に配ると、外れる重いテストの分だけ組が偏る)。
    """
    spec = config.getoption("--shard")
    if not spec:
        return
    try:
        index, count = (int(v) for v in str(spec).split("/"))
    except ValueError:
        raise pytest.UsageError(f"--shard は I/N の形で指定します: {spec!r}") from None
    if not 1 <= index <= count:
        raise pytest.UsageError(f"--shard の I は 1 から N までです: {spec!r}")
    weights: dict[str, float] = {}
    if DURATIONS.exists():
        weights = json.loads(DURATIONS.read_text(encoding="utf-8"))
    shard = shard_assignment([item.nodeid for item in items], weights, count)
    keep = [item for item, j in zip(items, shard, strict=True) if j == index - 1]
    drop = [item for item, j in zip(items, shard, strict=True) if j != index - 1]
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    _recorded[report.nodeid] = _recorded.get(report.nodeid, 0.0) + float(report.duration)


def pytest_sessionfinish(session: pytest.Session) -> None:
    path = session.config.getoption("--record-durations")
    if path:
        Path(path).write_text(json.dumps(_recorded, ensure_ascii=False), encoding="utf-8")


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture(scope="session")
def pbso4_cif() -> Path:
    return DATA_DIR / "pbso4" / "PbSO4-Wyckoff.cif"


@pytest.fixture(scope="session")
def diamond_cif() -> Path:
    return DATA_DIR / "cif" / "diamond.cif"


def load_reference(name: str) -> dict:
    """GSAS-II 参照値 JSON を読む。無ければテストをスキップする。"""
    path = REFERENCE_DIR / f"{name}.json"
    if not path.exists():
        pytest.skip(
            f"参照値 {path.name} がありません。"
            "`uv run python validation/gsas2/run_gsas2.py` で生成してください"
        )
    with path.open(encoding="utf-8") as f:
        return json.load(f)
