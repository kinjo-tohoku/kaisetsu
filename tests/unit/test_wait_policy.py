"""パッケージを読み込むと、並列計算のスレッドの待ち方(OMP_WAIT_POLICY)の既定が決まること。"""

from __future__ import annotations

import os
import subprocess
import sys

CODE = "import os, kaisetsu; print(os.environ.get('OMP_WAIT_POLICY'))"


def _policy_after_import(preset: str | None) -> str:
    env = dict(os.environ)
    env.pop("OMP_WAIT_POLICY", None)
    if preset is not None:
        env["OMP_WAIT_POLICY"] = preset
    done = subprocess.run(
        [sys.executable, "-c", CODE], env=env, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def test_idle_threads_sleep_by_default() -> None:
    assert _policy_after_import(None) == "PASSIVE"


def test_a_wait_policy_chosen_by_the_user_is_kept() -> None:
    assert _policy_after_import("ACTIVE") == "ACTIVE"
