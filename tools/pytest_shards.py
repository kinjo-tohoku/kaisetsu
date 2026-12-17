"""pytest を N 個のプロセスに分けて同時に走らせる(CI と手元の待ち時間を縮める)。

使い方:
    uv run python tools/pytest_shards.py                      # 全部のテストを 4 組で
    uv run python tools/pytest_shards.py -n 3 -- -m "not slow" -q
    uv run python tools/pytest_shards.py -- tests/unit -q     # `--` のあとは pytest にそのまま渡す

各プロセスは `pytest --shard I/N ...`(tests/conftest.py)で、集めたテストを N 組へ配ったうちの
1 組を走らせる。N 個を合わせると全部のテストがちょうど 1 回ずつ走る。出力は組ごとにまとめて出す
(失敗した組は全文、通った組は最後の数行)。終了コードは、どれかの組が失敗したら 1。

組の重さは、テストごとの所要時間の記録(tests/durations.json)でそろえる。重いテストを足したり
消したりしたら、全部のテストを走らせて記録を作り直す:
    uv run python tools/pytest_shards.py --record

新しい依存は足していない(pytest-xdist を使わない)。GUI のテストはプロセスごとに別のアプリと
別の設定ファイルになるので、同時に走らせても干渉しない。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: pytest の終了コード 5 = テストが 1 つも選ばれなかった(小さな範囲を多い組に分けたとき)
NO_TESTS = 5
#: 数値計算ライブラリのスレッド数を決める環境変数。組ごとに 1 にする(組の数だけプロセスが
#: 走るので、各プロセスが全部のコアを使おうとすると取り合いになってかえって遅い)
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "-n",
        "--shards",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="同時に走らせる組の数(既定は CPU の数、最大 4)",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="テストごとの所要時間を tests/durations.json に書き直す(全部のテストを走らせるとき)",
    )
    parser.add_argument("pytest_args", nargs="*", help="`--` のあとに pytest の引数")
    args = parser.parse_args(argv)
    count = max(1, args.shards)
    env = dict(os.environ)
    if count > 1:
        for name in THREAD_VARIABLES:
            env.setdefault(name, "1")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="kaisetsu_shards_") as tmp:
        runs = []
        for index in range(1, count + 1):
            log = Path(tmp) / f"shard{index}.log"
            cmd = [
                sys.executable,
                "-m",
                "pytest",
                "-p",
                "no:cacheprovider",  # 同時に .pytest_cache を書かない
                f"--shard={index}/{count}",
                *(
                    [f"--record-durations={Path(tmp) / f'durations{index}.json'}"]
                    if args.record
                    else []
                ),
                *args.pytest_args,
            ]
            handle = log.open("w", encoding="utf-8", errors="replace")
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            runs.append((index, proc, handle, log))
        codes: dict[int, int] = {}
        for index, proc, handle, log in runs:
            codes[index] = proc.wait()
            handle.close()
            text = log.read_text(encoding="utf-8", errors="replace").rstrip()
            failed = codes[index] not in (0, NO_TESTS)
            print(f"===== 組 {index}/{count}: 終了コード {codes[index]} =====", flush=True)
            lines = text.splitlines()
            print("\n".join(lines if failed else lines[-6:]), flush=True)
        if args.record and all(c == 0 for c in codes.values()):
            merged: dict[str, float] = {}
            for index in codes:
                merged.update(json.loads((Path(tmp) / f"durations{index}.json").read_text("utf-8")))
            # 1 秒以上のテストだけを残す(軽いテストは既定の重さで足りる)
            kept = {k: round(v, 1) for k, v in sorted(merged.items()) if v >= 1.0}
            out = ROOT / "tests" / "durations.json"
            out.write_text(
                json.dumps(kept, indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            print(f"所要時間の記録: {out}({len(kept)} 件、全 {len(merged)} 件のうち 1 秒以上)")
    elapsed = time.monotonic() - start
    bad = [i for i, c in codes.items() if c not in (0, NO_TESTS)]
    if all(c == NO_TESTS for c in codes.values()):
        print("テストが 1 つも選ばれませんでした")
        return NO_TESTS
    verdict = f"失敗した組: {bad}" if bad else "全部の組が通りました"
    print(f"===== {count} 組、{elapsed:.0f} 秒。{verdict} =====")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
