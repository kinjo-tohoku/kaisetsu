"""パラメータの「値 ± esd」の書き方(結果の要約に出る)。"""

from __future__ import annotations

from kaisetsu.refine.parameters import Parameter, value_text


def test_value_keeps_the_digits_its_esd_supports() -> None:
    """値は esd の有効数字 2 桁目の位まで出す。

    以前は値を有効数字 6 桁に丸めていたので、格子定数 9.372296(34) が「9.3723 ± 3.43e-05」と
    出た。a が 10 Å を超えると、丸めの誤差(5e-5)が esd(2e-5)を超える。
    """
    assert value_text(9.372296, 3.43e-05) == "9.372296 ± 0.000034"
    assert value_text(23.456789, 2.1e-05) == "23.456789 ± 0.000021"
    assert value_text(-0.00766739, 0.000152) == "-0.00767 ± 0.00015"
    assert value_text(1832.4, 9.8) == "1832.4 ± 9.8"
    assert value_text(12345.6, 123.0) == "12346 ± 123"
    assert value_text(0.0, 0.012) == "0.000 ± 0.012"


def test_value_without_usable_esd_is_unchanged() -> None:
    assert value_text(120.0, None) == "120"
    assert value_text(9.372296, None) == "9.3723"
    assert value_text(0.5, 0.0) == "0.5 ± 0"
    # 小数で書くと長くなる値は指数のまま
    assert value_text(1.234e-05, 2e-07) == "1.234e-05 ± 2e-07"
    assert value_text(0.0032, 4.1e-11) == "0.0032 ± 4.1e-11"


def test_parameter_repr_uses_it() -> None:
    p = Parameter("LaB6:cell:a", 4.156790, vary=True)
    p.esd = 1.7e-05
    assert repr(p) == "*LaB6:cell:a = 4.156790 ± 0.000017"
