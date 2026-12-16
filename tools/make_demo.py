"""README に載せるデモの動画(GIF)を作る。

「はじめての精密化」ウィザードを付属のサンプル(フッ素アパタイト、data/public/fap)で実際に走らせ、
画面を 1 コマずつ撮ってつなぐ。窓は画面に出さない。精密化は本物で、図・ログ・χ² の推移は
アプリが描いたもの。下の帯(いまの段階と Rwp)だけをこのスクリプトが足す。

使い方:
    uv run python tools/make_demo.py                  # docs/images/demo_ja.gif
    uv run python tools/make_demo.py --lang en        # docs/images/demo_en.gif
    uv run python tools/make_demo.py --lang zh --mp4  # ffmpeg があれば dist/demo/ に .mp4 も

画面の見た目が変わったら撮り直す。Windows で実行する(フォントと窓の見た目が Windows のものになる)。
"""

from __future__ import annotations

import argparse
import faulthandler
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QRect, QSize, Qt, Slot
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QApplication, QSplitter, QWidget

REPO = Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO / "data" / "public" / "fap"
DATA_FILE = "FAP.XRA"
CIF_FILE = "fluorapatite_COD9001232.cif"
#: 配布物が「ドキュメント\\kaisetsu」に作るフォルダと同じ名前(ウィザードの欄に出る)
SAMPLE_FOLDER = "サンプルデータ"

WINDOW = (1040, 680)  # アプリの窓の大きさ [px]
BAR = 60  # 下に足す帯の高さ [px]
LEFT_COLUMN = 250  # 構造と χ² の推移の欄の幅 [px]
LOG_HEIGHT = 150  # ログの欄の高さ [px]
DIALOG_MARGIN = 20  # 重ねるダイアログのまわりに残すメインの窓の幅 [px]
VIEW_RANGE = (20.0, 56.0)  # 図に出す 2θ の範囲 [deg](ピークが 1 本ずつ見える拡大)
BIG_STEP = 0.004  # Rwp がこれより大きく動いたコマは長めに見せる
BAR_BACKGROUND = "#14213d"
BAR_TEXT = "#ffffff"
BAR_RUNNING = "#fca311"
BAR_DONE = "#9be564"

#: ウィザードの後に走る Le Bail の段階名(`RefineWorker` が step_started に送る識別子)
COMPANION_STEP = "Le Bail 並走"
#: 手順のあとに走らせる付随処理(`MainWindow.run_recipe` の companion)
Companion = Callable[[Callable[[str], None]], str]

CAPTIONS: dict[str, dict[str, str]] = {
    "ja": {
        "start": "はじめての精密化: 選ぶのは 3 つだけ",
        "data": "① 測定データを選ぶ",
        "cif": "② 結晶構造(CIF)を選ぶ",
        "inst": "③ 装置を選ぶ",
        "go": "④「完了」を押す。あとは自動",
        "before": "読み込んだ直後。まだ合っていない",
        "run": "自動で解析中: {stage}",
        "check": "構造を使わない合わせ込みと比べて、答え合わせ",
        "done": "できあがり(かかった時間 {sec:.0f} 秒)",
    },
    "en": {
        "start": "Your first refinement: just three choices",
        "data": "1. Pick your measured pattern",
        "cif": "2. Pick the crystal structure (CIF)",
        "inst": "3. Pick the instrument",
        "go": "4. Press Finish. The rest is automatic",
        "before": "Just loaded. Not fitted yet",
        "run": "Refining automatically: {stage}",
        "check": "Cross-checking against a structure-free fit",
        "done": "Done (took {sec:.0f} s)",
    },
    "zh": {
        "start": "第一次精修：只需选择三项",
        "data": "① 选择测量数据",
        "cif": "② 选择晶体结构（CIF）",
        "inst": "③ 选择仪器",
        "go": "④ 点击“完成”，其余自动进行",
        "before": "刚读入数据，尚未拟合",
        "run": "自动精修中：{stage}",
        "check": "与不使用结构的拟合对比，检查结果",
        "done": "完成（用时 {sec:.0f} 秒）",
    },
}


@dataclass
class Frame:
    image: QImage
    ms: int


def compose(shot: QImage, left: str, right: str, font: QFont, color: str) -> QImage:
    """アプリの画面の下に帯(左に説明、右に Rwp)を足す。"""
    w, h = shot.width(), shot.height()
    canvas = QImage(w, h + BAR, QImage.Format.Format_RGB32)
    canvas.fill(QColor(BAR_BACKGROUND))
    p = QPainter(canvas)
    p.drawImage(0, 0, shot)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    f = QFont(font)
    f.setBold(True)
    f.setPixelSize(22)
    p.setFont(f)
    p.setPen(QColor(BAR_TEXT))
    flags = Qt.AlignmentFlag.AlignVCenter
    p.drawText(QRect(22, h, w - 44, BAR), flags | Qt.AlignmentFlag.AlignLeft, left)
    f.setPixelSize(28)
    p.setFont(f)
    p.setPen(QColor(color))
    p.drawText(QRect(22, h, w - 44, BAR), flags | Qt.AlignmentFlag.AlignRight, right)
    p.end()
    return canvas


def with_dialog(base: QImage, dialog: QImage, title: str, font: QFont) -> QImage:
    """暗くしたメインの窓の上に、ダイアログの画面を重ねる。

    画面に出さずに撮ったウィザードは、上の帯(本来はタイトルバーと一続き)が空になる。
    帯をタイトルバーの高さに詰めて、窓の名前を書く。メインの窓より大きいときは縮めて収める。
    """
    band = 0
    edge = dialog.pixelColor(12, 0)
    while band < dialog.height() - 1 and dialog.pixelColor(12, band) == edge:
        band += 1
    bar = min(34, band)
    body = dialog.copy(0, band - bar, dialog.width(), dialog.height() - (band - bar))
    p = QPainter(body)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setFont(font)
    p.setPen(QColor("#202020"))
    p.drawText(QRect(14, 0, body.width() - 28, bar), Qt.AlignmentFlag.AlignVCenter, title)
    p.end()
    room = QSize(base.width() - 2 * DIALOG_MARGIN, base.height() - 2 * DIALOG_MARGIN)
    if body.width() > room.width() or body.height() > room.height():
        body = body.scaled(
            room, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
    out = base.copy()
    p = QPainter(out)
    p.fillRect(out.rect(), QColor(0, 0, 0, 95))
    x = (out.width() - body.width()) // 2
    y = (out.height() - body.height()) // 2
    for i in range(1, 9):  # 影
        p.fillRect(
            x - i, y - i + 4, body.width() + 2 * i, body.height() + 2 * i, QColor(0, 0, 0, 9)
        )
    p.fillRect(x - 1, y - 1, body.width() + 2, body.height() + 2, QColor("#8a8a8a"))
    p.drawImage(x, y, body)
    p.end()
    return out


class Recorder(QObject):
    """精密化のシグナルを受けて、そのたびに画面を撮る。

    メインスレッドの QObject のスロットで受ける(ただの関数をつなぐと、ワーカーのスレッドで
    呼ばれて画面に触ってしまう)。メインの窓のスロットが先につながっているので、撮るときには
    図とログは更新済み。
    """

    def __init__(self, win: QWidget, lang: str) -> None:
        super().__init__(win)
        self.win = win
        self.text = CAPTIONS[lang]
        self.frames: list[Frame] = []
        self.left = self.text["start"]
        self.right = ""
        self.color = BAR_RUNNING
        self.stage = ""
        self.started = 0.0
        self.elapsed = 0.0
        self.final_rwp: float | None = None
        self.ok = False
        self._last_rwp: float | None = None
        self._y = np.zeros(0)
        self._w = np.zeros(0)
        self._mask = np.zeros(0, dtype=bool)

    # ------------------------------------------------------------------
    def shot(self) -> QImage:
        image = self.win.grab().toImage()
        image.setDevicePixelRatio(1.0)
        return image

    def add(self, ms: int, image: QImage | None = None) -> None:
        font = QApplication.font()
        base = image if image is not None else self.shot()
        self.frames.append(Frame(compose(base, self.left, self.right, font, self.color), ms))

    def before(self, win: object) -> None:
        """精密化を始める直前(読み込んだだけの状態)を 1 コマ撮る。

        観測値と重みは Rwp の表示用に写しておく(始まったあとはワーカーのものに触らない)。
        """
        from kaisetsu.gui.main_window import MainWindow

        assert isinstance(win, MainWindow)
        h = win.project.histograms[0]
        assert h.data.weight is not None
        self._y, self._w, self._mask = h.data.y.copy(), h.data.weight.copy(), h.mask().copy()
        self.left = self.text["before"]
        if h.result is not None:
            self.show_rwp(self.rwp(h.result.y_calc))
        self.add(1800)
        self.left = self.text["run"].format(stage="")

    def watch(self, win: object) -> None:
        """走り始めた精密化につなぐ。"""
        from kaisetsu.gui.main_window import MainWindow

        assert isinstance(win, MainWindow)
        worker = win._worker
        assert worker is not None
        worker.step_started.connect(self.on_step)
        worker.iteration.connect(self.on_iteration)
        worker.progress.connect(self.on_progress)
        worker.finished.connect(self.on_finished)
        self.started = time.perf_counter()

    def rwp(self, y_calc: np.ndarray) -> float | None:
        """重み付き R 因子 Rwp = sqrt(Σw(yo − yc)² / Σw yo²)(フィットに使う点だけ)。"""
        if y_calc.shape != self._y.shape:
            return None
        m = self._mask
        num = float(np.sum(self._w[m] * (self._y[m] - y_calc[m]) ** 2))
        den = float(np.sum(self._w[m] * self._y[m] ** 2))
        return float(np.sqrt(num / den)) if den > 0 else None

    def show_rwp(self, value: float | None) -> bool:
        """帯の Rwp を更新する。前のコマから大きく動いたら True。"""
        if value is None:
            return False
        big = self._last_rwp is None or abs(value - self._last_rwp) > BIG_STEP
        self._last_rwp = value
        self.right = f"Rwp {100 * value:.1f}%"
        return big

    # ------------------------------------------------------------------
    @Slot(str)
    def on_step(self, name: str) -> None:
        from kaisetsu.i18n import tr

        self.stage = name
        if name == COMPANION_STEP:
            self.left = self.text["check"]
        else:
            self.left = self.text["run"].format(stage=tr(name))

    @Slot(int, float, object)
    def on_iteration(self, _iteration: int, _chi2: float, curves: object) -> None:
        big = False
        if isinstance(curves, dict) and curves.get("hist"):
            big = self.show_rwp(self.rwp(np.asarray(curves["hist"][0][1])))
        self.add(260 if big else 70)

    @Slot(str)
    def on_progress(self, _text: str) -> None:
        if self.stage == COMPANION_STEP:
            self.add(180)  # 図は動かない。ログの行が増えるところを見せる

    @Slot(bool, str)
    def on_finished(self, ok: bool, _message: str) -> None:
        from kaisetsu.gui.main_window import MainWindow

        self.elapsed = time.perf_counter() - self.started
        self.ok = ok
        assert isinstance(self.win, MainWindow)
        if ok:
            self.final_rwp = float(self.win.project.rfactors()["total"].rwp)
            self.show_rwp(self.final_rwp)
            self.left = self.text["done"].format(sec=self.elapsed)
            self.color = BAR_DONE
        QApplication.processEvents()
        self.add(4000)
        QApplication.quit()


def arrange(win: QWidget) -> None:
    """図を大きく見せる配置にする(どれも利用者が画面でできる操作)。

    パラメータ表を「表示」メニューで隠し、プロジェクトの欄を境目のドラッグでたたみ、
    構造と χ² の推移を左に並べる。
    """
    from kaisetsu.gui.main_window import MainWindow

    assert isinstance(win, MainWindow)
    win.param_dock.hide()
    win.structure_dock.show()
    win.history_dock.show()
    QApplication.processEvents()
    win.resizeDocks([win.structure_dock], [LEFT_COLUMN], Qt.Orientation.Horizontal)
    win.resizeDocks([win.structure_dock, win.history_dock], [360, 240], Qt.Orientation.Vertical)
    outer = win.centralWidget()
    assert isinstance(outer, QSplitter)
    outer.setSizes([0, WINDOW[0]])
    inner = win.plot_stack.parentWidget()
    assert isinstance(inner, QSplitter)
    inner.setSizes([WINDOW[1] - LOG_HEIGHT, LOG_HEIGHT])
    QApplication.processEvents()


def record(lang: str) -> tuple[list[Frame], Recorder]:
    """ウィザードを通して精密化を走らせ、コマの列を返す。"""
    from kaisetsu.i18n import set_language

    set_language(lang)
    from kaisetsu.gui.app import create_app
    from kaisetsu.gui.main_window import MainWindow
    from kaisetsu.gui.wizard import StartWizard
    from kaisetsu.refine.recipe import Recipe

    app = create_app([])
    font = app.font()
    # 色のにじみ(ClearType)は GIF の色数を食うので、白黒のアンチエイリアスにする
    font.setStyleStrategy(QFont.StyleStrategy.NoSubpixelAntialias)
    app.setFont(font)

    win = MainWindow()
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    win.resize(*WINDOW)
    win.show()
    arrange(win)
    rec = Recorder(win, lang)
    text = rec.text
    rec.add(1200)
    empty = rec.shot()

    wiz = StartWizard(win)
    wiz.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    wiz.show()
    app.processEvents()

    def page(caption: str, ms: int) -> None:
        app.processEvents()
        shot = wiz.grab().toImage()
        shot.setDevicePixelRatio(1.0)
        rec.left = text[caption]
        rec.add(ms, with_dialog(empty, shot, wiz.windowTitle(), app.font()))

    def choose(file_page: object, name: str) -> None:
        # 「ファイルを選ぶ…」で選んだときと同じ順(中身を調べてから欄に入れる)
        from kaisetsu.gui.wizard import _FilePage

        assert isinstance(file_page, _FilePage)
        path = str(Path(SAMPLE_FOLDER) / "fap" / name)
        described = file_page.describe(path)
        file_page.edit.setText(path)
        file_page.info.setText(described)
        file_page.completeChanged.emit()

    choose(wiz.page_data, DATA_FILE)
    page("data", 1200)
    wiz.next()
    choose(wiz.page_phase, CIF_FILE)
    page("cif", 1200)
    wiz.next()
    page("inst", 1200)
    wiz.next()
    page("go", 1800)

    # ウィザードは読み込みのあと win.run_recipe() で精密化を始める。その直前に、図を拡大して
    # 「読み込んだだけ」の状態を撮る
    start = win.run_recipe

    def run_recipe(recipe: Recipe, companion: Companion | None = None) -> None:
        win.plot.plot.setXRange(*VIEW_RANGE, padding=0)
        app.processEvents()
        rec.before(win)
        start(recipe, companion=companion)

    win.run_recipe = run_recipe  # type: ignore[method-assign]
    wiz.accept()
    if not win.is_running():
        raise RuntimeError("精密化が始まりませんでした(データか CIF の読み込みに失敗)")
    rec.watch(win)
    app.exec()
    win._set_dirty(False)  # 閉じるときの「保存しますか」を出さない
    win.close()
    app.processEvents()
    return rec.frames, rec


def to_pil(image: QImage) -> Image.Image:
    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    size = (rgb.width(), rgb.height())
    return Image.frombuffer(
        "RGB", size, bytes(rgb.constBits()), "raw", "RGB", rgb.bytesPerLine(), 1
    )


def save_gif(frames: list[Frame], path: Path) -> None:
    """全コマを同じ 255 色にそろえて GIF にする(コマごとに色が揺れず、差分も小さくなる)。"""
    images = [to_pil(f.image) for f in frames]
    picks = [*images[:: max(1, len(images) // 8)], images[-1]]
    sheet = Image.new("RGB", (images[0].width, images[0].height * len(picks)))
    for i, im in enumerate(picks):
        sheet.paste(im, (0, i * im.height))
    palette = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantized = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=[f.ms for f in frames],
        loop=0,
        disposal=1,
    )


def save_mp4(frames: list[Frame], path: Path) -> bool:
    """ffmpeg があれば .mp4(H.264)も作る。無ければ False。"""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        lines: list[str] = []
        for i, f in enumerate(frames):
            name = f"f{i:04d}.png"
            f.image.save(str(Path(tmp) / name))
            lines += [f"file '{name}'", f"duration {f.ms / 1000:.3f}"]
        lines.append(f"file 'f{len(frames) - 1:04d}.png'")  # 最後のコマの長さを効かせる
        (Path(tmp) / "list.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", "list.txt",
            "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18",
            "-movflags", "+faststart", str(path.resolve()),
        ]  # fmt: skip
        subprocess.run(cmd, cwd=tmp, check=True)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="README のデモの動画(GIF)を作る")
    parser.add_argument("--lang", choices=sorted(CAPTIONS), default="ja", help="表示の言語")
    parser.add_argument("--out", type=Path, help="出力先(既定: docs/images/demo_<言語>.gif)")
    parser.add_argument("--mp4", action="store_true", help="dist/demo/ に .mp4 も作る(ffmpeg)")
    parser.add_argument("--frames", type=Path, help="確認用に全コマを PNG でこのフォルダに書く")
    parser.add_argument("--timeout", type=int, default=600, help="この秒数で終わらなければ止める")
    args = parser.parse_args(argv)
    out = (args.out or REPO / "docs" / "images" / f"demo_{args.lang}.gif").resolve()
    frames_dir = args.frames.resolve() if args.frames else None
    faulthandler.dump_traceback_later(args.timeout, exit=True)

    # 利用者の設定・ログ・前回のフォルダに触らない。ファイルの欄に手元のパスが出ないように、
    # サンプルを一時フォルダに写してそこから相対パスで選ぶ
    work = Path(tempfile.mkdtemp(prefix="kaisetsu-demo-"))
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "0"  # 画面の拡大率によらず等倍で撮る
    os.environ["KAISETSU_SETTINGS_FILE"] = str(work / "settings.ini")
    os.environ["KAISETSU_LOG_DIR"] = str(work / "log")
    os.environ["KAISETSU_NO_UPDATE_CHECK"] = "1"
    shutil.copytree(SAMPLE_DIR, work / SAMPLE_FOLDER / "fap")
    here = Path.cwd()
    os.chdir(work)
    try:
        frames, rec = record(args.lang)
    finally:
        os.chdir(here)
        shutil.rmtree(work, ignore_errors=True)
    faulthandler.cancel_dump_traceback_later()
    if not rec.ok or rec.final_rwp is None:
        print("精密化が完了しませんでした", file=sys.stderr)
        return 1

    save_gif(frames, out)
    seconds = sum(f.ms for f in frames) / 1000
    size = out.stat().st_size / 1e6
    print(f"{out}: {len(frames)} コマ、{seconds:.1f} 秒、{size:.2f} MB")
    print(f"Rwp = {100 * rec.final_rwp:.3f}%、実際にかかった時間 {rec.elapsed:.1f} 秒")
    if frames_dir is not None:
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames):
            f.image.save(str(frames_dir / f"f{i:04d}.png"))
    if args.mp4:
        mp4 = REPO / "dist" / "demo" / (out.stem + ".mp4")
        if save_mp4(frames, mp4):
            print(f"{mp4}: {mp4.stat().st_size / 1e6:.2f} MB")
        else:
            print("ffmpeg が見つからないので .mp4 は作りませんでした", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
