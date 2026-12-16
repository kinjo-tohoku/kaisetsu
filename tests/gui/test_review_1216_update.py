"""外部レビュー(2026-12-16)のうち、更新(新しい版の確認とインストーラのダウンロード)の指摘の
回帰テスト(オフスクリーン。応答は偽物で、ネットワークには行かない)。

ID は指摘の番号(GA = GUI、MI = その他)。
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox

from kaisetsu.gui import update_dialog as ud
from kaisetsu.gui.main_window import MainWindow
from kaisetsu.gui.update_dialog import UpdateDialog
from kaisetsu.update import ReleaseInfo

NEW = ReleaseInfo(
    version="99.0.0",
    tag="v99.0.0",
    url="https://example.invalid/releases/tag/v99.0.0",
    installer_url="https://example.invalid/kaisetsu-windows-setup.exe",
)


# ---------------------------------------------------------------- GA-5
def test_update_installer_is_not_launched_while_refining(
    tiny_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    win = tiny_window
    win.mark_dirty()
    monkeypatch.setattr(MainWindow, "_ask", lambda self, box: pytest.fail("実行中に保存を聞いた"))
    win._set_running(True)
    assert win._confirm_quit_for_update() is False
    assert not win._quit_confirmed
    assert "実行中" in win.log_view.toPlainText()
    # 更新のダイアログから: インストーラは起動せず、保存先だけ知らせる
    shown: list[str] = []
    monkeypatch.setattr(ud.QMessageBox, "information", lambda *a, **k: shown.append(str(a[2])))
    launched: list[Path] = []
    settings = QSettings(str(tmp_path / "u.ini"), QSettings.Format.IniFormat)
    dlg = UpdateDialog(
        NEW,
        "installer",
        settings,
        win,
        confirm_quit=win._confirm_quit_for_update,
        launch=launched.append,
    )
    dlg.installer_path = tmp_path / "setup.exe"
    dlg.run_installer()
    assert launched == [] and shown and "保存しました" in shown[0]
    win._set_running(False)
    monkeypatch.setattr(MainWindow, "_ask", lambda self, box: QMessageBox.StandardButton.Discard)
    assert win._confirm_quit_for_update() is True


# ---------------------------------------------------------------- MI-3
class _StalledResponse:
    """応答の途中で止まったサーバー(read が release されるまで戻らない)。"""

    def __init__(self, release: threading.Event) -> None:
        self.headers = {"Content-Length": "1000000"}
        self._release = release
        self._sent = False

    def __enter__(self) -> _StalledResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read(self, _n: int) -> bytes:
        if not self._sent:
            self._sent = True
            return b"MZ" + bytes(100)
        self._release.wait(20.0)
        return b""


@pytest.fixture
def stalled_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[threading.Event]:
    """ダウンロードの応答が途中で止まる。返したイベントを set すると読み取りが戻る。"""
    import kaisetsu.update as core

    release = threading.Event()
    monkeypatch.setattr(core, "_open", lambda url, timeout, **kw: _StalledResponse(release))
    monkeypatch.setattr(ud, "download_dir", lambda: tmp_path)
    monkeypatch.setattr(ud, "install_kind", lambda: "installer")
    monkeypatch.setattr(ud, "STOP_WAIT_MSEC", 200)  # 閉じるときに待つ時間を短く
    # 失敗の知らせ(モーダル)でテストが止まらないように
    monkeypatch.setattr(ud.QMessageBox, "warning", lambda *a, **k: None)
    yield release
    release.set()
    ud.wait_for_detached(5000)


def test_stalled_download_thread_is_detached_on_close(
    qtbot, tmp_path: Path, stalled_server: threading.Event
) -> None:  # type: ignore[no-untyped-def]
    """読み取りが止まっていて中止が効かないダウンロードは、閉じるときに切り離して終わりを待つ。

    走ったままのスレッドをダイアログの子に残すと、メインウィンドウを閉じたときに一緒に壊れる。
    """
    settings = QSettings(str(tmp_path / "u.ini"), QSettings.Format.IniFormat)
    launched: list[Path] = []
    dlg = UpdateDialog(
        NEW, "installer", settings, confirm_quit=lambda: True, launch=launched.append
    )
    qtbot.addWidget(dlg)
    dlg.show()
    dlg.start_download()
    part = tmp_path / "kaisetsu-99.0.0-windows-setup.exe.part"
    qtbot.waitUntil(part.exists, timeout=5000)
    thread = dlg._thread
    assert thread is not None and thread.isRunning()
    dlg.close()
    assert thread.isRunning()  # 読み取りの途中なので、まだ終わっていない
    assert dlg._thread is None and dlg._worker is None
    assert thread.parent() is None and any(t is thread for t, _w in ud._DETACHED)
    stalled_server.set()
    ud.wait_for_detached(5000)
    qtbot.wait(50)
    assert not thread.isRunning() and ud._DETACHED == []
    assert launched == [] and not part.exists()  # 中止として終わり、途中のファイルも残らない
    assert not (tmp_path / "kaisetsu-99.0.0-windows-setup.exe").exists()


def test_download_is_stopped_when_main_window_closes(
    qtbot, tmp_path: Path, stalled_server: threading.Event
) -> None:  # type: ignore[no-untyped-def]
    """ダウンロード中にメインウィンドウを閉じたら、ダイアログを閉じたときと同じように止める。

    メインウィンドウを閉じただけでは、子の更新ダイアログに closeEvent は届かない。
    """
    win = MainWindow()
    qtbot.addWidget(win)
    win.updater.settings = QSettings(str(tmp_path / "u.ini"), QSettings.Format.IniFormat)
    dlg = win.updater.show_dialog(NEW)
    dlg.start_download()
    part = tmp_path / "kaisetsu-99.0.0-windows-setup.exe.part"
    qtbot.waitUntil(part.exists, timeout=5000)
    thread = dlg._thread
    assert thread is not None
    win.show()
    assert win.close()
    assert dlg._thread is None and thread.parent() is None
    assert any(t is thread for t, _w in ud._DETACHED)
    stalled_server.set()
    ud.wait_for_detached(5000)
    assert not thread.isRunning() and not part.exists()


@pytest.mark.slow
def test_exit_with_stalled_download_is_clean(tmp_path: Path) -> None:
    """止まったダウンロードを閉じて、そのまま終了しても異常終了しない。

    読み取りは 7 秒戻らない(閉じるときの待ち時間 5 秒より長い)。以前は走っているスレッドが
    ダイアログと一緒に壊れ、プロセスが異常終了した(Windows では 0xC0000409)。
    """
    script = textwrap.dedent(
        """
        import gc, sys, threading
        from pathlib import Path
        from PySide6.QtCore import QSettings, QTimer
        import kaisetsu.update as core
        from kaisetsu.gui import update_dialog as ud
        from kaisetsu.gui.app import create_app
        from kaisetsu.gui.main_window import MainWindow
        from kaisetsu.update import ReleaseInfo

        tmp = Path(sys.argv[1])

        class Stalled:
            headers = {"Content-Length": "1000000"}
            sent = False
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return None
            def read(self, n):
                if not self.sent:
                    self.sent = True
                    return b"MZ" + bytes(100)
                threading.Event().wait(7.0)  # 中止が効かないまま、窓を閉じたあとまで戻らない
                return b""

        core._open = lambda url, timeout, **kw: Stalled()
        ud.download_dir = lambda: tmp
        ud.install_kind = lambda: "installer"
        ud.STOP_WAIT_MSEC = 300
        info = ReleaseInfo(version="99.0.0", tag="v99.0.0", url="https://example.invalid/v99",
                           installer_url="https://example.invalid/setup.exe")
        app = create_app([])
        w = MainWindow()
        w.updater.settings = QSettings(str(tmp / "u.ini"), QSettings.Format.IniFormat)
        w.show()
        dlg = w.updater.show_dialog(info)
        dlg.start_download()

        def close_all():
            dlg.close()
            w.close()
            app.quit()

        QTimer.singleShot(500, close_all)
        app.exec()
        ud.wait_for_detached()
        del dlg, w
        gc.collect()
        print("clean exit")
        """
    )
    env = dict(os.environ)
    env.update(
        QT_QPA_PLATFORM="offscreen",
        KAISETSU_NO_UPDATE_CHECK="1",
        KAISETSU_SETTINGS_FILE=str(tmp_path / "s.ini"),
        KAISETSU_LOG_DIR=str(tmp_path / "log"),
        PYTHONUTF8="1",
    )
    r = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "clean exit" in r.stdout
