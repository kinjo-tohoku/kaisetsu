"""公開データでの確認(2026-12-21)で見つかった、読み込み・残差の点検・保存まわりの直し。

記録は docs/validation/open_data_checks.md。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.api import Project
from kaisetsu.cli import main
from kaisetsu.io.project import clone_project, load_project, save_project
from kaisetsu.io.readers.pdcif import read_pdcif
from kaisetsu.refine.residual import UNINDEXED_CALC_FRACTION, find_residual_features
from kaisetsu.refine.undo import UndoState
from tests.unit.test_cli import _project_file
from tests.unit.test_residual_features import _gauss
from tests.unit.test_residual_features import _project as _residual_project

POINTS = """loop_
_pd_meas_2theta_scan
_pd_meas_intensity_total
10.0 100
10.1 110
10.2 120
"""


# ---------------------------------------------------------------- pdCIF の波長
def test_pdcif_wavelength_written_in_a_loop(tmp_path: Path) -> None:
    """波長が loop に書かれた pdCIF(Kα1 と Kα2 を 1 行ずつ)も読む。

    以前は pair だけを見ていて波長なしになり、Mo で測ったデータ(COD 2242861)が Cu として
    解析されて、格子定数が 13〜31% 動いたまま「格子定数: 決まりました」と報告していた。
    """
    text = (
        "data_test\nloop_\n_diffrn_radiation_type\n_diffrn_radiation_wavelength\n"
        "K\\a~1~ 0.709237\nK\\a~2~ 0.713647\n" + POINTS
    )
    p = tmp_path / "mo.cif"
    p.write_text(text, encoding="utf-8")
    meta = read_pdcif(p).metadata
    assert meta["wavelength"] == pytest.approx(0.709237)
    assert meta["wavelength2"] == pytest.approx(0.713647)
    assert "ratio2" not in meta  # 重みが書かれていなければ、比は装置の既定に任せる
    assert "monochromatic" not in meta  # Kα2 もあるので単色ではない


def test_pdcif_wavelength_loop_with_weights(tmp_path: Path) -> None:
    """重み(`_diffrn_radiation_wavelength_wt`)があれば、重い方を主の波長にして比も読む。"""
    text = (
        "data_test\nloop_\n_diffrn_radiation_wavelength\n_diffrn_radiation_wavelength_wt\n"
        "_diffrn_radiation_type\n_diffrn_radiation_wavelength_id\n"
        "1.544300 0.500 K\\a~2~ 2\n1.540500 1.000 K\\a~1~ 1\n" + POINTS
    )
    p = tmp_path / "cu.cif"
    p.write_text(text, encoding="utf-8")
    meta = read_pdcif(p).metadata
    assert meta["wavelength"] == pytest.approx(1.5405)
    assert meta["wavelength2"] == pytest.approx(1.5443)
    assert meta["ratio2"] == pytest.approx(0.5)


def test_pdcif_wavelength_pair_still_wins(tmp_path: Path) -> None:
    p = tmp_path / "pair.cif"
    p.write_text("data_test\n_diffrn_radiation_wavelength 1.5406\n" + POINTS, encoding="utf-8")
    meta = read_pdcif(p).metadata
    assert meta["wavelength"] == pytest.approx(1.5406) and "wavelength2" not in meta


# ---------------------------------------------------------------- 残差の点検
def test_reflection_far_stronger_than_calculated_is_a_misfit_not_an_unknown_peak() -> None:
    """反射の位置で観測が計算の何倍も強くても、「説明できないピーク」とは呼ばない。

    以前は計算が残差の半分以上あることを要求していて、選択配向で 3 倍以上強くなった反射
    (石膏の (020) など)に「相の反射で説明できないピーク。第二相なら CIF を追加」と案内していた。
    """
    where: list[float] = []

    def extra(x: np.ndarray, sim: Project) -> np.ndarray:
        result = sim.calculate(0)
        pk = result.peaks[0]
        k = int(np.argsort(pk.intensity_total)[-3])  # 3 番目に強い反射
        center = float(pk.two_theta[k])
        where.append(center)
        net = 3000.0 * result.y_bragg / result.y_bragg.max()
        height = float(net[int(np.argmin(np.abs(x - center)))])
        return _gauss(x, center, float(pk.fwhm[k]), 4.0 * height)

    proj = _residual_project(extra)
    feats = find_residual_features(proj, 0)
    hit = [p for p in feats.peaks if abs(p.position - where[0]) < 0.15]
    assert hit and not any(p.unindexed for p in hit), feats.peaks
    assert all(UNINDEXED_CALC_FRACTION < p.calc_fraction < 0.5 for p in hit)
    assert any("観測が計算より強い" in n for n in feats.notes())
    assert not any("説明できないピーク" in n for n in feats.notes())


# ---------------------------------------------------------------- 点検の記録の持ち運び
def test_undetermined_survives_save_and_load(tmp_path: Path) -> None:
    """点検が固定したパラメータの記録は、保存して読み直しても残る(報告が変わらない)。

    以前は保存されず、読み直すと「決まらなかったので固定しました」が「動かしていません」に
    変わり、先頭の結論も楽観的な方に変わっていた。
    """
    proj = load_project(_project_file(tmp_path))
    proj.undetermined = {"PbSO4:O1:x": 0.21, "no:such:name": 1.0}
    again = load_project(save_project(proj, tmp_path / "again.kaisetsu.json"))
    assert again.undetermined == {"PbSO4:O1:x": pytest.approx(0.21)}
    assert clone_project(proj).undetermined == {"PbSO4:O1:x": pytest.approx(0.21)}


def test_undo_state_restores_the_check_record_and_uncertainties(tmp_path: Path) -> None:
    """「精密化前に戻す」「やり直す」で、点検の記録と標準不確かさ、直近の精密化の記録も戻る。"""
    proj = load_project(_project_file(tmp_path))
    fit = proj.refine(max_cycles=3)
    scale = proj.params["h0:PbSO4:scale"]
    esd = scale.esd
    assert esd is not None and proj.last_fit is fit
    proj.undetermined = {"PbSO4:O1:x": 0.21}
    state = UndoState.capture(proj)
    proj.undetermined = {}
    proj.restore({"h0:PbSO4:scale": scale.value * 1.1})  # 値を戻すと esd と記録は消える
    assert scale.esd is None and proj.last_fit is None
    state.restore(proj)
    assert proj.undetermined == {"PbSO4:O1:x": 0.21}
    assert scale.esd == pytest.approx(esd) and proj.last_fit is fit


# ---------------------------------------------------------------- コマンドライン
def test_cli_prints_the_reach_report_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """-v でも「どこまで決まったか」は 1 回だけ出る(ログの行と結果の両方に出ていた)。"""
    pf = _project_file(tmp_path)
    code = main(
        ["refine", str(pf), "--cycles", "3", "--no-coordinates", "--no-adp", "--no-kalpha2-trial",
         "--no-humps", "--no-cell-scan", "-v", "--out", str(tmp_path / "v.kaisetsu.json")]
    )  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert out.count("どこまで決まったか") == 1
    assert "構造のパラメータは動かしていません" in out
