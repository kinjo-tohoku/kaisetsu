"""仕事の分担(`kaisetsu.threads.run_shares`)。"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time

import numba
import pytest

from kaisetsu import threads
from kaisetsu.threads import point_shares, run_shares


@pytest.mark.parametrize("n", [0, 1, 2, 7, 100])
def test_every_job_is_done_once(n: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(threads.nb, "get_num_threads", lambda: 4)
    done: list[int] = []
    names: set[str] = set()

    def task(begin: int, end: int) -> None:
        assert begin < end
        names.add(threading.current_thread().name)
        done.extend(range(begin, end))  # list の追加は GIL の下で行われる

    run_shares(task, n)
    assert sorted(done) == list(range(n))
    if n:
        assert threading.current_thread().name in names  # 呼んだスレッドも 1 つ受け持つ


def test_one_thread_runs_in_the_caller() -> None:
    before = numba.get_num_threads()
    calls: list[tuple[int, int, str]] = []
    try:
        numba.set_num_threads(1)
        run_shares(lambda a, b: calls.append((a, b, threading.current_thread().name)), 50)
    finally:
        numba.set_num_threads(before)
    assert calls == [(0, 50, threading.current_thread().name)]


@pytest.mark.parametrize("failing", ["呼んだスレッド", "ほかのスレッド"])
def test_error_is_raised_after_everyone_has_finished(
    failing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """どの分担で例外になっても、ほかの分担が終わってから呼んだ側に伝わること。"""
    # テストを何組も並べて流すときは 1 スレッドなので、ここだけ 4 本とみなす
    monkeypatch.setattr(threads.nb, "get_num_threads", lambda: 4)
    finished: list[int] = []

    def task(begin: int, end: int) -> None:
        if (begin == 0) == (failing == "呼んだスレッド"):
            raise ValueError("失敗")
        time.sleep(0.05)
        finished.append(begin)

    n = 4
    with pytest.raises(ValueError, match="失敗"):
        run_shares(task, n)
    assert len(finished) == (n - 1 if failing == "呼んだスレッド" else 1)
    run_shares(lambda a, b: finished.append(a), 3)  # そのあとも使える


def test_point_shares() -> None:
    assert point_shares(0) == 1 and point_shares(300) == 1
    assert point_shares(5000) == 19 and point_shares(10**6) == 64


@pytest.mark.skipif(sys.platform != "linux", reason="プロセスの複製(fork)は Linux だけで試す")
def test_shares_work_in_a_forked_child(monkeypatch: pytest.MonkeyPatch) -> None:
    """計算したあとに複製(fork)した子プロセスでも、分担の計算が終わる。

    スレッドは複製されないので、親のスレッドの集まりをそのまま使うと、子プロセスが居ないスレッドを
    待って止まる。
    """
    if sys.platform == "win32":  # 型の検査のため(Windows には fork が無い)
        return
    monkeypatch.setattr(threads.nb, "get_num_threads", lambda: 4)

    def total() -> int:
        out = [0] * 8

        def task(begin: int, end: int) -> None:
            time.sleep(0.05)  # どのスレッドも動き出すように、少しかかる仕事にする
            out[begin:end] = range(begin, end)

        run_shares(task, len(out))
        return sum(out)

    assert total() == 28
    time.sleep(0.2)
    child = os.fork()
    if child == 0:
        os._exit(0 if total() == 28 else 1)
    for _ in range(400):
        done, status = os.waitpid(child, os.WNOHANG)
        if done:
            assert os.waitstatus_to_exitcode(status) == 0
            return
        time.sleep(0.05)
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
    pytest.fail("子プロセスの計算が終わらない")
