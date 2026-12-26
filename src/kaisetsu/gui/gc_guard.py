"""循環参照のごみ回収を、メインスレッド(画面のスレッド)だけで行う。

Python の循環参照の回収は、オブジェクトの割り当てが閾値を超えたときに、たまたまそのとき動いていた
スレッドで走る。精密化や探索の作業スレッドで走ると、捨てられた画面部品(メインスレッドで作った Qt の
オブジェクト。pyqtgraph の図とその部品など)がそのスレッドから壊される。Qt は別のスレッドからの破棄に
対応していないので、プロセスがアクセス違反で落ちるか、応答しなくなる。

    実験(2026-12-17): 循環参照にして捨てた pyqtgraph.PlotWidget 60 個を、作業スレッドの中の
    gc.collect() で回収すると、アクセス違反(終了コード 139)か無応答になる。メインスレッドの
    gc.collect() なら何も起きない。全テストを 1 つのプロセスで流したときに、ごくまれに落ちる・
    止まるのはこれだった。

そこで自動の回収を止め、メインスレッドのタイマーから同じ基準(割り当ての数が閾値を超えたら)で回収する。
作業スレッドがどれだけ割り当てても、回収はメインスレッドでしか起きない。画面を使わない経路(スクリプト、
コマンドライン、子プロセス)には影響しない。
"""

from __future__ import annotations

import gc

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QApplication

#: 回収が要るかを確かめる間隔 [ms]
INTERVAL_MS = 500
#: 若い世代の回収をこの回数するごとに、全体を 1 回回収する
FULL_EVERY = 10


class MainThreadCollector(QObject):
    """自動のごみ回収を止め、メインスレッドのタイマーで回収する。"""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._was_enabled = gc.isenabled()
        self._young_runs = 0
        gc.disable()
        self._timer = QTimer(self)
        self._timer.setInterval(INTERVAL_MS)
        self._timer.timeout.connect(self.collect_if_needed)
        self._timer.start()

    def collect_if_needed(self) -> int:
        """割り当ての数が閾値を超えていたら回収する。見つけた、どこからも使われていないものの数を返す
        (`gc.collect` の返り値。回収しなかったときは 0)。"""
        threshold = gc.get_threshold()[0]
        if threshold <= 0 or gc.get_count()[0] <= threshold:
            return 0
        self._young_runs += 1
        if self._young_runs >= FULL_EVERY:
            self._young_runs = 0
            return gc.collect()
        return gc.collect(0)

    def stop(self) -> None:
        """タイマーを止め、自動の回収を元に戻す(最後にメインスレッドで 1 回回収する)。"""
        self._timer.stop()
        gc.collect()
        if self._was_enabled:
            gc.enable()


_collector: MainThreadCollector | None = None


def ensure_main_thread_gc() -> MainThreadCollector | None:
    """ごみ回収をメインスレッドだけにする(もうそうなっていれば何もしない)。

    QApplication ができてから、メインスレッドで呼ぶ。QApplication が無ければ何もしない。
    """
    global _collector
    app = QApplication.instance()
    if app is None:
        return None
    if _collector is None:
        _collector = MainThreadCollector(app)
    return _collector


def restore_automatic_gc() -> None:
    """`ensure_main_thread_gc` を取り消す(アプリの終了時、テストの後始末)。"""
    global _collector
    if _collector is not None:
        _collector.stop()
        _collector.deleteLater()
        _collector = None


__all__ = ["MainThreadCollector", "ensure_main_thread_gc", "restore_automatic_gc"]
