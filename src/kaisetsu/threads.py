"""numba の核を、何本かのスレッドで分担して動かす。

numba の並列機能(parallel=True)は、並列のループの中で呼ぶ核を全部コンパイルし直すので、大きな核では
初回だけの待ち時間が何秒も延びる。GIL を放す核(nogil=True)をふつうのスレッドから呼べば、実行の
速さは同じで、その待ち時間が無い。

スレッドの数は numba の設定(`numba.get_num_threads`)に合わせる。いくつものプロセスで並列に解くとき
(`kaisetsu.refine.search.parallel`)は 1 本になり、呼んだスレッドの中でそのまま計算する。
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numba as nb

_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None


def _workers() -> ThreadPoolExecutor:
    """使い回すスレッドの集まり(最初に要るときに作る)。"""
    global _pool
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(max(os.cpu_count() or 1, 1), thread_name_prefix="kaisetsu")
        return _pool


def _forget_workers() -> None:
    """複製(fork)された子プロセスで、親のスレッドの集まりを忘れる。

    スレッドは複製されないので、残しておくと、子プロセスが居ないスレッドの仕事を待ち続ける。
    """
    global _pool, _lock
    _pool = None
    _lock = threading.Lock()


if sys.platform != "win32":
    os.register_at_fork(after_in_child=_forget_workers)


def point_shares(n_points: int) -> int:
    """パターンの点を分担するときの、範囲の数。細かすぎると、範囲ごとの準備の時間のほうが長くなる。"""
    return max(min(n_points // 256, 64), 1)


def run_shares(task: Callable[[int, int], object], n: int) -> None:
    """0 〜 n − 1 番の仕事を分担し、受け持つ範囲ごとに task(始め, 終わり) を呼ぶ。終わるまで待つ。

    1 つの範囲は、呼んだスレッドが自分で計算する。task は GIL を放す核を呼ぶこと。
    """
    n_thread = min(nb.get_num_threads(), n)
    if n_thread <= 1:
        if n > 0:
            task(0, n)
        return
    marks = [k * n // n_thread for k in range(n_thread + 1)]
    pool = _workers()
    waiting = [pool.submit(task, a, b) for a, b in pairwise(marks[1:])]
    try:
        task(marks[0], marks[1])
    finally:
        # 途中で例外になっても、ほかのスレッドが配列に書き込んでいるあいだは戻らない
        for job in waiting:
            job.exception()
    for job in waiting:
        job.result()


__all__ = ["point_shares", "run_shares"]
