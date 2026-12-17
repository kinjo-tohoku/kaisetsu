"""配布物の起動確認(``kaisetsu-gui --smoke-test``)で使う簡単な自己診断。

サンプルデータ(環境変数 ``KAISETSU_SAMPLE_DIR``、無ければリポジトリの data/public)の
フッ素アパタイトを読み、パターンを 1 回計算して R 因子が有限であることを確かめる。
gemmi・numba・scipy が配布物に正しく入っているかをまとめて確認できる。GUI には依存しない。
配布物の確認では、じっくり自動探索が使う子プロセスを起こせるかも確かめる(`child_process_check`)。
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

from kaisetsu.i18n import tr


def sample_dir() -> Path | None:
    """サンプルデータのフォルダ(fap/FAP.XRA があるところ)。無ければ None。"""
    candidates: list[Path] = []
    env = os.environ.get("KAISETSU_SAMPLE_DIR")
    if env:
        candidates.append(Path(env))
    candidates.append(Path(__file__).resolve().parents[2] / "data" / "public")
    for c in candidates:
        if (c / "fap" / "FAP.XRA").is_file():
            return c
    return None


def child_process_check(timeout: float = 180.0) -> str:
    """子プロセスを 1 つ起こして応答を確かめる。失敗すれば例外を投げる。

    じっくり自動探索は候補を別のプロセスで試す。配布物(PyInstaller)では子プロセスは自分自身の
    exe を起動し直すので、起動スクリプトの `multiprocessing.freeze_support()` が抜けると、子が
    アプリ本体として立ち上がってしまう。ここで 1 回通しておく。
    """
    from kaisetsu.refine.search.parallel import TrialPool, worker_ready

    t0 = time.perf_counter()
    pool = TrialPool(1)
    try:
        pid = pool.submit(worker_ready).result(timeout=timeout)
    finally:
        pool.abort()
    if not isinstance(pid, int) or pid == os.getpid():
        raise RuntimeError(tr("子プロセスを起こせませんでした"))
    return f"child process: ok ({time.perf_counter() - t0:.1f} s)"


def quick_check(*, children: bool = False) -> str:
    """数値計算の経路をひととおり通し、結果を文字列で返す。失敗すれば例外を投げる。

    children が真なら、子プロセスを起こせるかも確かめる(配布物の起動確認と `kaisetsu selftest`)。
    """
    import numpy as np

    from kaisetsu.api import (
        CWInstrument,
        Project,
        Radiation,
        SampleGeometry,
        Structure,
        read_powder_data,
    )
    from kaisetsu.pattern.instrument import GeometryKind

    lines = [f"numpy {np.__version__}"]
    if children:
        lines.append(child_process_check())
    t0 = time.perf_counter()
    d = sample_dir()
    if d is None:
        lines.append("sample data: not found (pattern check skipped)")
        return "\n".join(lines) + "\n"
    proj = Project("selftest")
    proj.add_phase(Structure.from_cif(str(d / "fap" / "fluorapatite_COD9001232.cif")), name="FAP")
    inst = CWInstrument(
        Radiation.xray(1.5405929, 1.5444274, 0.5),
        u=0.004, v=-0.003, w=0.004, x=0.02, y=0.02, s_l=0.02, h_l=0.02, polarization=0.7,
    )  # fmt: skip
    proj.add_histogram(
        read_powder_data(d / "fap" / "FAP.XRA"),
        inst,
        SampleGeometry(GeometryKind.BRAGG_BRENTANO),
        n_background=6,
    )
    rf = proj.rfactors()["total"]
    if not math.isfinite(rf.rwp):
        raise RuntimeError(tr("Rwp が有限でない"))
    lines.append(f"sample data: {d}")
    lines.append(f"FAP pattern: Rwp {100 * rf.rwp:.1f}% ({time.perf_counter() - t0:.1f} s)")
    return "\n".join(lines) + "\n"


__all__ = ["child_process_check", "quick_check", "sample_dir"]
