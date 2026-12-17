"""循環参照のごみ回収をメインスレッドだけで行う仕組み(`kaisetsu.gui.gc_guard`)。"""

from __future__ import annotations

import gc
import threading

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QThread

from kaisetsu.gui.gc_guard import (
    MainThreadCollector,
    ensure_main_thread_gc,
    restore_automatic_gc,
)


class _Node:
    """循環参照になるだけのオブジェクト。"""

    def __init__(self) -> None:
        self.me = self


class _Allocator(QThread):
    """作業スレッドで循環参照のごみをたくさん作る(自動の回収が有効なら、このスレッドで回収が走る)。"""

    def run(self) -> None:
        for _ in range(200):
            _ = [_Node() for _ in range(500)]


def _collections_by_thread(qtbot, thread: QThread) -> set[int]:  # type: ignore[no-untyped-def]
    """thread を走らせている間に、ごみ回収が始まったスレッドの番号の集合。"""
    seen: set[int] = set()

    def callback(phase: str, _info: dict[str, int]) -> None:
        if phase == "start":
            seen.add(threading.get_ident())

    gc.callbacks.append(callback)
    try:
        thread.start()
        qtbot.waitUntil(lambda: not thread.isRunning(), timeout=60_000)
        thread.wait()
    finally:
        gc.callbacks.remove(callback)
    return seen


def test_worker_threads_do_not_collect_while_the_guard_is_on(qtbot, qapp) -> None:  # type: ignore[no-untyped-def]
    main = threading.get_ident()
    # テストの間はもう有効(conftest)。作業スレッドがいくら割り当てても、回収はメインスレッドだけ
    assert ensure_main_thread_gc() is not None and not gc.isenabled()
    seen = _collections_by_thread(qtbot, _Allocator())
    assert seen <= {main}, "作業スレッドでごみ回収が走った"
    # 仕組みを外すと、同じことをしたときに作業スレッドで回収が走る(このテストが危険を見分けられる確認)
    restore_automatic_gc()
    assert gc.isenabled()
    seen = _collections_by_thread(qtbot, _Allocator())
    assert seen - {main}, "自動の回収が作業スレッドで走らなかった(テストの前提が崩れている)"
    ensure_main_thread_gc()


def test_collector_collects_in_the_main_thread_when_the_count_is_over_the_threshold(
    qapp,  # type: ignore[no-untyped-def]
) -> None:
    restore_automatic_gc()
    assert gc.isenabled()
    collector = MainThreadCollector()
    try:
        assert not gc.isenabled()
        gc.collect()
        assert collector.collect_if_needed() == 0  # 割り当てが閾値以下なら何もしない
        junk = [_Node() for _ in range(gc.get_threshold()[0] + 500)]
        del junk
        assert collector.collect_if_needed() > 0
    finally:
        collector.stop()
        collector.deleteLater()
    assert gc.isenabled()  # 止めたら自動の回収に戻る
    ensure_main_thread_gc()


def test_main_window_turns_the_guard_on(qtbot) -> None:  # type: ignore[no-untyped-def]
    from kaisetsu.gui.main_window import MainWindow

    restore_automatic_gc()
    assert gc.isenabled()
    win = MainWindow()
    qtbot.addWidget(win)
    assert not gc.isenabled()
