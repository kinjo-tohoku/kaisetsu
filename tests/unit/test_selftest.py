"""配布物の起動確認で使う自己診断(kaisetsu.selftest)。"""

from __future__ import annotations

from pathlib import Path

import pytest

from kaisetsu.selftest import child_process_check, quick_check, sample_dir


def test_sample_dir_found_in_repository(data_dir: Path) -> None:
    d = sample_dir()
    assert d is not None and d.resolve() == data_dir.resolve()


def test_sample_dir_env_override(tmp_path: Path, monkeypatch) -> None:
    # 環境変数が指す場所に FAP.XRA があればそちらを優先する
    (tmp_path / "fap").mkdir()
    (tmp_path / "fap" / "FAP.XRA").write_text("", encoding="utf-8")
    monkeypatch.setenv("KAISETSU_SAMPLE_DIR", str(tmp_path))
    assert sample_dir() == tmp_path
    # 無いところを指していたらリポジトリのものに戻る
    monkeypatch.setenv("KAISETSU_SAMPLE_DIR", str(tmp_path / "nowhere"))
    d = sample_dir()
    assert d is not None and (d / "fap" / "fluorapatite_COD9001232.cif").is_file()


def test_quick_check_computes_pattern() -> None:
    report = quick_check()
    assert report.startswith("numpy ")
    assert "FAP pattern: Rwp" in report


@pytest.mark.slow
def test_child_process_check_starts_a_worker() -> None:
    """じっくり自動探索が使う子プロセスを起こせる(配布物の起動確認が同じものを通す)。"""
    assert child_process_check().startswith("child process: ok")
    report = quick_check(children=True)
    assert "child process: ok" in report and "FAP pattern: Rwp" in report


def test_launchers_call_freeze_support_first() -> None:
    """配布物の起動スクリプトは、子プロセスとして起動されたときにアプリ本体を立ち上げない。"""
    root = Path(__file__).resolve().parents[2] / "packaging"
    for name in ("launch.py", "launch_cli.py"):
        text = (root / name).read_text(encoding="utf-8")
        guard = text.index('if __name__ == "__main__":')
        tail = text[guard:]
        assert "multiprocessing.freeze_support()" in tail, name
        assert tail.index("multiprocessing.freeze_support()") < tail.index("sys.exit(main())"), name
