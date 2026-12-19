"""pdCIF(粉末データ入りの CIF)の読み込み: COD 2240592 の Ba(ClO4)2。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kaisetsu.io.readers import read_powder_data
from kaisetsu.io.readers.pdcif import read_pdcif


def test_read_pdcif_cod2240592(data_dir: Path) -> None:
    path = data_dir / "baclo4" / "BaClO4_COD2240592.cif"
    d = read_powder_data(path)
    assert d.metadata["format"] == "pdCIF"
    assert d.metadata["intensity_tag"] == "_pd_meas_counts_total"
    # 4423 点のうち重み 0(除外)の 1 点を落とす
    assert len(d.x) == 4422 and d.metadata["n_dropped"] == 1
    assert abs(d.x[0] - 14.9918) < 1e-4
    assert np.allclose(np.diff(d.x), 0.026, atol=1e-6)
    assert d.y.max() > 20000
    assert d.weight is not None and np.all(d.weight > 0)
    # 重みは 1/y(ポアソン)に近い
    assert np.allclose(d.weight * d.y, 1.0, rtol=0.2)
    assert abs(float(d.metadata["wavelength"]) - 1.54059) < 1e-5  # type: ignore[arg-type]


def test_structure_only_cif_is_rejected_as_data(data_dir: Path) -> None:
    with pytest.raises(ValueError, match="粉末データの loop"):
        read_pdcif(data_dir / "lab6" / "LaB6_COD1000055.cif")


def test_pdcif_with_scan_column_and_missing_points(tmp_path: Path) -> None:
    text = """data_test
_diffrn_radiation_wavelength 1.5406
loop_
_pd_meas_2theta_scan
_pd_meas_intensity_total
10.0 100
10.1 .
10.2 120(3)
10.3 130
"""
    p = tmp_path / "t.cif"
    p.write_text(text, encoding="utf-8")
    d = read_pdcif(p)
    assert list(d.x) == [10.0, 10.2, 10.3]
    assert list(d.y) == [100.0, 120.0, 130.0]
    # 重みの列が無ければ Poisson(1/y)
    assert d.weight is not None and np.allclose(d.weight, 1.0 / d.y)
    assert d.metadata["n_dropped"] == 1


def test_fullprof_profile_cif(tmp_path: Path) -> None:
    """FullProf のプロファイルの CIF の崩れ: 名前に付いた ?、loop_ の前の値の無い項目。"""
    text = """data_test
_diffrn_source                 ?
_diffrn_measurement_device_type?
_diffrn_radiation_wavelength 1.5406
_pd_proc_2theta_corrected

loop_
_pd_proc_point_id
_pd_proc_2theta_corrected
_pd_proc_intensity_total
_pd_calc_intensity_total
     1     10.0000    4327(70)   4341.0
     2     10.1000    4324(70)   4325.9
     3     10.2000    4119(67)   4295.7
"""
    p = tmp_path / "fp_prof.cif"
    p.write_text(text, encoding="utf-8")
    d = read_pdcif(p)
    assert np.allclose(d.x, [10.0, 10.1, 10.2])
    assert np.allclose(d.y, [4327.0, 4324.0, 4119.0])
    # 強度の括弧の中の標準不確かさを使う(規格化した強度では √y と違う。以前は無視して Poisson)
    assert d.metadata["weight_source"] == "standard uncertainty"
    assert np.allclose(d.sigma, [70.0, 70.0, 67.0])


def test_standard_uncertainties_in_parentheses(tmp_path: Path) -> None:
    """小数の値の不確かさ('0.486(12)' → 0.012)。一部の点にしか無いときは使わない(Poisson)。"""
    head = "data_t\nloop_\n_pd_meas_2theta_scan\n_pd_meas_intensity_total\n"
    p = tmp_path / "su.cif"
    p.write_text(head + "10.0 0.486(12)\n10.1 1.50(3)\n10.2 20.0(15)\n", encoding="utf-8")
    d = read_pdcif(p)
    assert np.allclose(d.sigma, [0.012, 0.03, 1.5])
    p.write_text(head + "10.0 100(5)\n10.1 110\n10.2 120(6)\n", encoding="utf-8")
    d = read_pdcif(p)
    assert d.metadata["weight_source"] == "Poisson"
    assert np.allclose(d.sigma, np.sqrt([100.0, 110.0, 120.0]))
