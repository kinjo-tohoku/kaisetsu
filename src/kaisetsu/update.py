"""新しい版の確認(GitHub Releases)。GUI から使うが Qt には依存しない。

- `check_for_update()` が GitHub の Releases API で最新版を調べ、今の版より新しければ
  `ReleaseInfo` を返す。API のレート制限(認証なしは 1 時間 60 回 / IP)に引っかかったときは、
  `releases/latest` のリダイレクト先からタグだけを読む(変更点の本文は空になる)。
- 送る情報は無い(GitHub にアクセスするだけ)。プロキシは環境変数 HTTPS_PROXY を urllib が読む。
- `download_file()` はインストーラをファイルに落とす(進捗と中止のコールバック付き)。Releases API の
  asset にある `digest`(sha256)と照合し、一致しなければ `DownloadIntegrityError` にしてファイルを
  消す。digest が無いときは大きさだけ、それも無ければ確認できない旨をログに出す(ハッシュ未確認)。
  `download_installer()` は `ReleaseInfo` からその照合情報を渡す入口。
- `install_kind()` で「インストーラで入れた」「zip 版」「Python 環境」を見分け、GUI が案内を変える。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from http.client import HTTPResponse
from pathlib import Path
from typing import Literal, cast

from kaisetsu import __version__
from kaisetsu.i18n import tr

log = logging.getLogger(__name__)

REPO = "kinjo-tohoku/kaisetsu"
RELEASES_API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES_PAGE = f"https://github.com/{REPO}/releases/latest"
INSTALLER_NAME = "kaisetsu-windows-setup.exe"
ZIP_NAME = "kaisetsu-windows.zip"
INSTALLER_URL = f"{RELEASES_PAGE}/download/{INSTALLER_NAME}"
ZIP_URL = f"{RELEASES_PAGE}/download/{ZIP_NAME}"
USER_AGENT = f"kaisetsu/{__version__}"
#: ダウンロードの接続・読み取りの待ち時間 [秒]。サーバーが応答を止めると、読み取りはこの時間まで
#: 戻らず、その間は中止も効かない(GUI は閉じるときにこの時間を見込んでスレッドの終わりを待つ)
DOWNLOAD_TIMEOUT = 30.0

InstallKind = Literal["installer", "portable", "python"]


@dataclass(frozen=True)
class ReleaseInfo:
    """GitHub の最新 Release の要約。"""

    version: str
    """"0.1.3" のような版(先頭の v を除いたもの)"""
    tag: str
    """タグ("v0.1.3")"""
    url: str
    """Release ページの URL"""
    notes: str = ""
    """変更点(Markdown)。リダイレクトから版だけ分かったときは空"""
    published: str = ""
    """公開日時(ISO 8601)"""
    installer_url: str = INSTALLER_URL
    installer_size: int = 0
    """インストーラの大きさ(バイト)。API から分からなければ 0"""
    installer_sha256: str = ""
    """インストーラの SHA-256(16 進、小文字)。Releases API の asset の digest から。無ければ空"""
    zip_url: str = ZIP_URL


_VERSION_RE = re.compile(r"^\s*v?(\d+(?:\.\d+)*)(.*?)\s*$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def parse_version(text: str) -> tuple[tuple[int, ...], int, str]:
    """版の文字列を比較できる組にする。

    "v0.1.3" → ((0, 1, 3), 1, "")。"0.2.0rc1" のような接尾辞付きは同じ数字の正式版より小さい
    (2 番目の要素が 0)。読めない文字列は ((0,), 1, text)。
    """
    m = _VERSION_RE.match(text)
    if not m:
        return ((0,), 1, text)
    nums = tuple(int(x) for x in m.group(1).split("."))
    suffix = m.group(2).strip(" .-_")
    return (nums, 0 if suffix else 1, suffix)


def _padded(nums: tuple[int, ...], n: int) -> tuple[int, ...]:
    return nums + (0,) * (n - len(nums))


def _suffix_key(suffix: str) -> tuple[str, int, str]:
    """接尾辞を比べられる形に: "rc10" → ("rc", 10, "")。文字列のまま比べると "rc10" < "rc9" になる
    (レビュー 2026-12-12 IO-12)。"""
    letters = suffix.rstrip("0123456789")
    digits = suffix[len(letters) :]
    if digits:
        return (letters.lower(), int(digits), "")
    return (suffix.lower(), 0, suffix)


def is_newer(candidate: str, current: str) -> bool:
    """candidate が current より新しい版か("0.1.10" > "0.1.9"、"0.2.0rc1" < "0.2.0")。"""
    a_nums, a_final, a_suffix = parse_version(candidate)
    b_nums, b_final, b_suffix = parse_version(current)
    n = max(len(a_nums), len(b_nums))
    return (_padded(a_nums, n), a_final, _suffix_key(a_suffix)) > (
        _padded(b_nums, n),
        b_final,
        _suffix_key(b_suffix),
    )


def parse_digest(value: object) -> str:
    """Releases API の asset の digest("sha256:<16 進 64 桁>")から 16 進を取り出す。

    形式が違う・無いときは空文字(sha256 以外のアルゴリズムは使わない)。
    """
    text = str(value or "").strip().lower()
    algo, _, hexdigest = text.partition(":")
    if algo == "sha256" and _SHA256_RE.match(hexdigest):
        return hexdigest
    return ""


def parse_release(data: dict[str, object]) -> ReleaseInfo:
    """Releases API の JSON(1 件分)を `ReleaseInfo` にする。"""
    tag = str(data.get("tag_name") or "")
    version = tag[1:] if tag.startswith("v") else tag
    installer_url = INSTALLER_URL
    installer_size = 0
    installer_sha256 = ""
    zip_url = ZIP_URL
    assets = data.get("assets")
    if isinstance(assets, list):
        for a in assets:
            if not isinstance(a, dict):
                continue
            name = str(a.get("name") or "")
            if name == INSTALLER_NAME:
                installer_url = str(a.get("browser_download_url") or INSTALLER_URL)
                installer_size = int(a.get("size") or 0)
                installer_sha256 = parse_digest(a.get("digest"))
            elif name == ZIP_NAME:
                zip_url = str(a.get("browser_download_url") or ZIP_URL)
    return ReleaseInfo(
        version=version,
        tag=tag,
        url=str(data.get("html_url") or RELEASES_PAGE),
        notes=str(data.get("body") or ""),
        published=str(data.get("published_at") or ""),
        installer_url=installer_url,
        installer_size=installer_size,
        installer_sha256=installer_sha256,
        zip_url=zip_url,
    )


def _open(url: str, timeout: float, *, accept: str | None = None) -> HTTPResponse:
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    req = urllib.request.Request(url, headers=headers)
    return cast(HTTPResponse, urllib.request.urlopen(req, timeout=timeout))


def fetch_latest(timeout: float = 10.0) -> ReleaseInfo:
    """GitHub の最新 Release を取る。API が使えなければリダイレクト先のタグだけを読む。"""
    try:
        with _open(RELEASES_API, timeout, accept="application/vnd.github+json") as r:
            data = json.load(r)
        if isinstance(data, dict) and data.get("tag_name"):
            return parse_release(data)
    except (urllib.error.HTTPError, json.JSONDecodeError, ValueError):
        pass  # レート制限(403)など。下でタグだけ読む
    with _open(RELEASES_PAGE, timeout) as r:
        final = str(r.geturl())
    m = re.search(r"/releases/tag/([^/?#]+)", final)
    if not m:
        raise RuntimeError(tr("最新版のタグが分かりませんでした: {url}", url=final))
    tag = m.group(1)
    return ReleaseInfo(
        version=tag[1:] if tag.startswith("v") else tag,
        tag=tag,
        url=final,
    )


def check_for_update(
    current: str = __version__,
    timeout: float = 10.0,
    fetch: Callable[[], ReleaseInfo] | None = None,
) -> ReleaseInfo | None:
    """今の版より新しい Release があればその情報、無ければ None。

    ネットワークの失敗は例外のまま返す(呼び出し側が「確認できませんでした」と出す)。
    """
    info = fetch() if fetch is not None else fetch_latest(timeout)
    return info if is_newer(info.version, current) else None


class DownloadCancelled(Exception):
    """利用者がダウンロードを中止した。"""


class DownloadIntegrityError(OSError):
    """ダウンロードしたファイルが Release の記載(SHA-256 か大きさ)と合わない。ファイルは消した。"""


def verify_download(
    size: int,
    actual_sha256: str,
    *,
    expected_size: int = 0,
    sha256: str = "",
    name: str = "ファイル",
) -> str:
    """ダウンロード結果を Release の記載と突き合わせ、確認した内容を文字列で返す(ログ用)。

    - sha256(16 進)があれば SHA-256 を照合する。不一致なら `DownloadIntegrityError`。
    - 無ければ expected_size と大きさを比べる(従来どおり)。ログには「ハッシュ未確認」と出す。
    - どちらも無いとき(API のレート制限でタグだけ読めたときなど)は、確認できない旨を出す。
      大きさ 0 を「確認済み」と扱わない。
    """
    if sha256:
        if actual_sha256.lower() != sha256.lower():
            raise DownloadIntegrityError(
                tr(
                    "ダウンロードした {name} の SHA-256 が Release の記載と一致しません"
                    "(途中で壊れたか、改ざんの可能性があります)。ファイルは削除しました。\n"
                    "  Release の記載: {expected}\n  ダウンロード結果: {actual}",
                    name=name,
                    expected=sha256,
                    actual=actual_sha256,
                )
            )
        if expected_size and size != expected_size:
            raise DownloadIntegrityError(
                tr(
                    "ダウンロードした {name} の大きさが Release の記載と違います"
                    "({size} / {expected} バイト)。ファイルは削除しました。",
                    name=name,
                    size=size,
                    expected=expected_size,
                )
            )
        message = f"{name} の SHA-256 を Release の記載と照合しました({size} バイト)"
        log.info(message)
        return message
    if expected_size:
        if size != expected_size:
            raise DownloadIntegrityError(
                tr(
                    "ダウンロードした {name} の大きさが Release の記載と違います"
                    "({size} / {expected} バイト)。ファイルは削除しました。",
                    name=name,
                    size=size,
                    expected=expected_size,
                )
            )
        message = (
            f"ハッシュ未確認: Release に digest が無いので、{name} は大きさ({size} バイト)だけ"
            "確認しました"
        )
        log.warning(message)
        return message
    message = (
        f"ハッシュ未確認: Release の digest と大きさが分からないので、{name}({size} バイト)の"
        "完全性を確認できませんでした"
    )
    log.warning(message)
    return message


def download_file(
    url: str,
    dest: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    timeout: float = DOWNLOAD_TIMEOUT,
    chunk: int = 1 << 16,
    expected_size: int = 0,
    sha256: str = "",
) -> Path:
    """URL をファイルに落とす。progress(受信バイト, 総バイト(不明なら 0))、cancel() が真なら中止。

    cancel() を見るのは読み取りの合間だけ。サーバーが応答を止めていると、読み取りが timeout で
    戻るまで中止は効かない。
    途中のファイルは `dest` に ".part" を付けた名前に書き、終わってから改名する。
    `sha256`(16 進)があれば受信しながら SHA-256 を計算して照合し、無ければ `expected_size` と
    大きさを比べる(`verify_download`)。一致しなければ `DownloadIntegrityError` で、ファイルは
    残さない。
    """
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    head = b""
    try:
        with _open(url, timeout) as r, part.open("wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                if cancel is not None and cancel():
                    raise DownloadCancelled()
                buf = r.read(chunk)
                if not buf:
                    break
                if len(head) < 2:
                    head = (head + buf)[:2]
                f.write(buf)
                digest.update(buf)
                done += len(buf)
                if progress is not None:
                    progress(done, total)
        if total and done != total:
            raise OSError(
                tr(
                    "ダウンロードが途中で切れました({done} / {total} バイト)",
                    done=done,
                    total=total,
                )
            )
        # digest も大きさも分からないとき、0 バイトや HTML のエラーページまで受け付けていた
        # (レビュー 2026-12-12 IO-12)。そのときは空でないことと、実行ファイルなら先頭が "MZ" を見る
        unverifiable = not sha256 and not expected_size
        if unverifiable and done == 0:
            raise DownloadIntegrityError(tr("ダウンロードした {name} が空です", name=dest.name))
        if unverifiable and dest.suffix.lower() == ".exe" and head != b"MZ":
            raise DownloadIntegrityError(
                tr(
                    "ダウンロードした {name} が実行ファイルではありません"
                    "(サーバーのエラーページなど)。ファイルは削除しました",
                    name=dest.name,
                )
            )
        verify_download(
            done, digest.hexdigest(), expected_size=expected_size, sha256=sha256, name=dest.name
        )
        if dest.exists():
            dest.unlink()
        part.rename(dest)
    except BaseException:
        # 最後の置き換え(前のファイルが使用中など)に失敗しても .part を残さない
        part.unlink(missing_ok=True)
        raise
    return dest


def download_installer(
    info: ReleaseInfo,
    dest: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    timeout: float = DOWNLOAD_TIMEOUT,
) -> Path:
    """Release のインストーラを落とし、その Release の digest(無ければ大きさ)と照合する。"""
    return download_file(
        info.installer_url,
        dest,
        progress=progress,
        cancel=cancel,
        timeout=timeout,
        expected_size=info.installer_size,
        sha256=info.installer_sha256,
    )


def install_kind() -> InstallKind:
    """どう入っているか: "installer"(Inno Setup)、"portable"(zip 版)、"python"(uv / pip)。"""
    if not getattr(sys, "frozen", False):
        return "python"
    exe_dir = Path(sys.executable).resolve().parent
    if (exe_dir / "unins000.exe").exists():
        return "installer"
    return "portable"


def launch_installer(path: Path) -> None:
    """ダウンロードしたインストーラを別プロセスで起動する(呼び出し側がアプリを終了する)。

    照合(SHA-256 か大きさ)は `download_file` / `download_installer` で済ませておくこと。
    """
    if os.name != "nt":
        raise OSError(tr("インストーラは Windows 用です"))
    if not path.is_file():
        raise FileNotFoundError(tr("インストーラがありません: {path}", path=path))
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )
    subprocess.Popen([str(path)], close_fds=True, creationflags=flags)


__all__ = [
    "DOWNLOAD_TIMEOUT",
    "INSTALLER_URL",
    "RELEASES_PAGE",
    "ZIP_URL",
    "DownloadCancelled",
    "DownloadIntegrityError",
    "InstallKind",
    "ReleaseInfo",
    "check_for_update",
    "download_file",
    "download_installer",
    "fetch_latest",
    "install_kind",
    "is_newer",
    "launch_installer",
    "parse_digest",
    "parse_release",
    "parse_version",
    "verify_download",
]
