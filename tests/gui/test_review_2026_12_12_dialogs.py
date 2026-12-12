"""コードレビュー(2026-12-12)の更新・Le Bail 一括ダイアログと更新の処理の回帰テスト(GD-2、GD-3、IO-12)。

記録: docs/validation/review_2026-12-12.md。
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings

from kaisetsu import update
from kaisetsu.gui import update_dialog as ud
from kaisetsu.gui.update_dialog import UpdateDialog
from kaisetsu.update import DownloadIntegrityError, ReleaseInfo, download_file, is_newer

NEW = ReleaseInfo(version="99.0.0", tag="v99.0.0", url="https://example.invalid/r")


def test_version_suffix_numbers_compare_as_numbers() -> None:
    """IO-12: "0.2.0rc10" は "0.2.0rc9" より新しい(以前は文字列で比べて逆)。"""
    assert is_newer("0.2.0rc10", "0.2.0rc9")
    assert not is_newer("0.2.0rc9", "0.2.0rc10")
    assert is_newer("0.2.0", "0.2.0rc10") and is_newer("0.1.10", "0.1.9")


class _Resp:
    def __init__(self, payload: bytes) -> None:
        self._buf = payload
        self.headers: dict[str, str] = {}

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self, n: int = -1) -> bytes:
        out, self._buf = (self._buf, b"") if n < 0 else (self._buf[:n], self._buf[n:])
        return out


@pytest.mark.parametrize(
    ("payload", "match"), [(b"", "空"), (b"<!DOCTYPE html><html>error</html>", "実行ファイル")]
)
def test_download_without_digest_rejects_empty_and_html(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes, match: str
) -> None:
    """IO-12: digest も大きさも無いとき、0 バイトや HTML を受け付けない。.part も残さない。"""
    monkeypatch.setattr(update, "_open", lambda url, timeout, **kw: _Resp(payload))
    dest = tmp_path / "setup.exe"
    with pytest.raises(DownloadIntegrityError, match=match):
        download_file("https://example.invalid/x", dest)
    assert not dest.exists() and not (tmp_path / "setup.exe.part").exists()
    monkeypatch.setattr(update, "_open", lambda url, timeout, **kw: _Resp(b"MZ" + b"\0" * 100))
    assert download_file("https://example.invalid/x", dest).read_bytes()[:2] == b"MZ"


def test_esc_during_download_cancels_and_never_launches(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    """GD-3: ダウンロード中に Esc(reject)で閉じたら中止し、インストーラを起動しない。"""
    release = threading.Event()
    cancelled: list[bool] = []

    def slow_download(info: ReleaseInfo, dest: Path, *, cancel=None, **kw):  # type: ignore[no-untyped-def]
        while not release.wait(0.01):
            if cancel is not None and cancel():
                cancelled.append(True)
                raise update.DownloadCancelled()
        dest.write_bytes(b"MZ")
        return dest

    monkeypatch.setattr(ud, "download_dir", lambda: tmp_path)
    monkeypatch.setattr(ud, "download_installer", slow_download)
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    launched: list[Path] = []
    dlg = UpdateDialog(
        NEW, "installer", settings, confirm_quit=lambda: True, launch=launched.append
    )
    qtbot.addWidget(dlg)
    dlg.show()
    dlg.start_download()
    qtbot.waitUntil(lambda: dlg._thread is not None and dlg._thread.isRunning(), timeout=3000)
    dlg.reject()  # Esc
    release.set()
    qtbot.wait(200)
    assert cancelled == [True] and launched == []
    assert dlg._thread is not None and not dlg._thread.isRunning()


def test_lattice_dialog_close_cancels_the_batch(qtbot, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    """GD-2: Le Bail 一括の「閉じる」/ Esc で中止し、× でも 60 秒固まらない。"""
    import time
    import types

    from PySide6.QtCore import QThread

    from kaisetsu.api import Project
    from kaisetsu.gui import lattice_dialog as ld

    started = threading.Event()

    def fake_batch(paths, cifs, inst, smp, *, progress=None, cancel=None, **kw):  # type: ignore[no-untyped-def]
        started.set()
        while cancel is None or not cancel():
            QThread.msleep(5)
        return types.SimpleNamespace(results=[])

    monkeypatch.setattr(ld, "refine_lattice_batch", fake_batch)
    dlg = ld.LatticeDialog(Project())
    qtbot.addWidget(dlg)
    worker = ld._LatticeWorker([], [], None, None, {})  # type: ignore[arg-type]
    dlg._worker = worker
    dlg._thread = QThread(dlg)
    worker.moveToThread(dlg._thread)
    dlg._thread.started.connect(worker.run)
    worker.finished.connect(dlg._thread.quit, ld.Qt.ConnectionType.DirectConnection)
    dlg._thread.start()
    assert started.wait(3.0)
    t0 = time.perf_counter()
    dlg.reject()  # 「閉じる」/ Esc: 以前は中止せずに隠れるだけ
    assert time.perf_counter() - t0 < 5.0
    assert not dlg._thread.isRunning()


def test_mem_dialog_runs_mpf_on_a_copy(qtbot, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    """GD-4: MEM ダイアログの MPF はメインのプロジェクトを書き換えない(複製の上で回す)。"""
    import types

    import numpy as np

    from kaisetsu.api import (
        AtomSite,
        ChebyshevBackground,
        CWInstrument,
        Lattice,
        PowderData,
        Project,
        Radiation,
        SpaceGroup,
        Structure,
    )
    from kaisetsu.gui import mem_dialog as md

    p = Project()
    p.add_phase(
        Structure(
            Lattice.cubic(3.524),
            SpaceGroup.from_symbol("Fm-3m"),
            [AtomSite("Ni1", "Ni", [0, 0, 0], u_iso=0.005)],
        ),
        name="Ni",
    )
    x = np.linspace(20.0, 60.0, 4001)
    h = p.add_histogram(
        PowderData(x, np.ones_like(x), weight=np.ones_like(x)),
        CWInstrument(Radiation.characteristic("Cu", kalpha2=False), w=0.004),
        background=ChebyshevBackground([10.0], 20.0, 60.0),
    )
    h.data.y[:] = p.calculate().y_calc
    seen: list[object] = []

    def fake_mpf(project, hist, phase, **kw):  # type: ignore[no-untyped-def]
        seen.append(project)
        project.phases[phase].le_bail = True  # 本物の MPF と同じく相を固定表に切り替える
        return types.SimpleNamespace(final=None, rwp_history=[0.1])

    monkeypatch.setattr(md, "run_mpf", fake_mpf)
    dlg = md.MEMDialog(p)
    qtbot.addWidget(dlg)
    dlg.mpf.setValue(1)
    dlg.run()
    qtbot.waitUntil(lambda: not dlg.is_running(), timeout=10000)
    assert len(seen) == 1 and seen[0] is not p
    assert not p.phases["Ni"].le_bail
