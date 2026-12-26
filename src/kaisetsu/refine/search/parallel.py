"""候補の試行を別のプロセスで走らせるための入れ物(ROADMAP Phase 8 段階 2)。

1 回の評価で出た候補の試行は互いに独立で、プロジェクトの複製は保存形式の辞書なので、そのまま別の
プロセスに渡せる。プロセスは spawn で起こす(Windows と同じ動きにそろえる。fork だと、呼び出し側の
Qt や numba のスレッドを持ったまま複製される)。

子プロセスでは numba のスレッドを 1 本にする。プロセスの数だけ並ぶので、その中でさらにスレッドを
立てると取り合いになる。試行 1 回の時間はスレッド 1 本でもほぼ変わらない(LaB6 の探索の 31 試行の
合計は 16 スレッドで 23 秒、1 スレッドで 18 秒)。
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any

from kaisetsu.i18n import current_language, set_language, tr

#: 並列数の既定の上限(プロセス 1 つが 200 MB ほど使うので、コアが多くても増やしすぎない。
#: PbSO4 の試行のあとのワーキングセットが 176 MB)
MAX_DEFAULT_JOBS = 8


def default_jobs() -> int:
    """並列数の既定: 論理 CPU の半分(物理コアの数の目安)、1 以上 MAX_DEFAULT_JOBS 以下。"""
    n = os.cpu_count() or 1
    return max(1, min(MAX_DEFAULT_JOBS, n // 2))


def _init_worker(lang: str) -> None:
    """子プロセスの準備: 表示の言語(採否の理由の文を作る)と numba のスレッド数。"""
    set_language(lang)
    try:
        import numba

        numba.set_num_threads(1)
    except Exception:  # スレッド数は速さだけの話なので、変えられなくても続ける
        pass


def worker_ready() -> int:
    """子プロセスで重いモジュールを読み込み、そのプロセスの番号を返す。

    初期精密化の間に子プロセスを起こしておくためと、配布物の起動確認(`selftest`)のため。
    """
    import kaisetsu.io.project
    import kaisetsu.refine.search.engine  # noqa: F401

    return os.getpid()


class TrialPool:
    """試行を走らせるプロセスの集まり。

    `submit` は `concurrent.futures.Future` を返す。`close` は走り終わるのを待って片付け、`abort` は
    走っている試行を待たずに止める(中止、時間切れ)。
    """

    def __init__(self, jobs: int) -> None:
        if multiprocessing.parent_process() is not None:
            # spawn の子プロセスは起動のときに元のスクリプトを読み直す。保護の無いスクリプトだと
            # そこでまた探索が始まるので、子プロセスの中では起こさない(呼び出し側で順に試す方へ
            # 切り替えると、子プロセスの数だけ探索が走ってしまう)
            raise RuntimeError(
                tr(
                    "別のプロセスの中からは、候補を同時に試す探索を始められません(スクリプトでは "
                    'if __name__ == "__main__": の中から呼ぶか、jobs=1 にしてください)'
                )
            )
        self.jobs = max(1, int(jobs))
        self._pool: ProcessPoolExecutor | None = ProcessPoolExecutor(
            max_workers=self.jobs,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
            initargs=(current_language(),),
        )

    def warm_up(self) -> None:
        """子プロセスを先に起こす(結果は待たない)。

        途中で起こせなくなったら、起きた分を片付けてから例外を通す(呼び出し側は入れ物を捨てて順に
        進めるので、そのままだと先に起きた子プロセスが残る)。
        """
        if self._pool is None:
            return
        try:
            for _ in range(self.jobs):
                self._pool.submit(worker_ready)
        except BaseException:
            self.abort()
            raise

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future[Any]:
        if self._pool is None:
            raise RuntimeError("TrialPool is closed")
        return self._pool.submit(fn, *args)

    def close(self) -> None:
        """残りの仕事が終わるのを待って片付ける。"""
        pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def abort(self) -> None:
        """走っている試行を待たずに止める。

        Python 3.14 以降は子プロセスを終了させる。それより前は、まだ始まっていない仕事を取り消し、
        走っている試行は終わりしだい子プロセスが自分で終わる(結果は捨てる)。
        """
        pool, self._pool = self._pool, None
        if pool is None:
            return
        terminate = getattr(pool, "terminate_workers", None)
        if terminate is not None:
            try:
                terminate()
                return
            except Exception:  # 片付けの失敗で探索の結果を失わない
                pass
        pool.shutdown(wait=False, cancel_futures=True)


__all__ = ["MAX_DEFAULT_JOBS", "TrialPool", "default_jobs", "worker_ready"]
