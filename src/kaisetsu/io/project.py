"""プロジェクトファイル(JSON)の保存と読み込み。

スキーマ(schema_version 2。1 との違いは pdf_datasets の追加):
    {
      "schema_version": 1, "name": ..., "program": "kaisetsu", "version": ...,
      "phases": [{name, le_bail, structure: {...}, f2_tables: {hist_index: {"h k l": F2}}}],
      "histograms": [{name, data: {x, y, weight, name, metadata}, instrument, sample, background,
                      contributions: {phase: {...}}, x_min, x_max, excluded, weight_factor,
                      kalpha2_mode, d_min, d_min_margin_deg}],
      "pdf_datasets": [{name, data: {r, g, dg, name, metadata}, radiation, qmax, qmin, qdamp,
                        qbroad, scale, r_min, r_max, weight_factor, dr_fine,
                        phases: {phase: {scale, delta1, delta2, sratio, rcut, spdiameter,
                                         stepcut}}}],
      "params": {name: {value, vary, min, max, step, esd, tie}},
      "scale_vary_before": {name: bool},
      "last_fit": null | {names, values, esd, correlation, chi2, n_data, n_params,
                          n_evaluations, success, status, message, elapsed, insensitive,
                          degenerate},
      "log": [...]
    }
scale_vary_before(Le Bail / Pawley で固定する前のスケールのチェック)、last_fit(直近の
精密化の記録)、undetermined(標準手順の点検が固定したパラメータ。名前 → そのときの標準不確かさ)は
後から足した省略可能な項目で、schema_version は上げていない(無いファイルはそれ無しで開き、
この項目を知らない版は読み飛ばす)。
データ配列も JSON に含める(数万点なら数百 KB)。`save_project(..., external_arrays=True)` なら
配列を同名の .npz に分けて保存し、JSON には {"$npz": キー} を置く(大きなデータ向け)。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from collections.abc import Callable
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

from kaisetsu import __version__
from kaisetsu.crystal.atoms import AtomSite
from kaisetsu.crystal.lattice import Lattice
from kaisetsu.crystal.modulation import Modulation
from kaisetsu.crystal.spacegroup import SpaceGroup
from kaisetsu.crystal.structure import Structure
from kaisetsu.i18n import tr
from kaisetsu.pattern.calculator import PhaseContribution
from kaisetsu.pattern.histogram import PowderData
from kaisetsu.pattern.instrument import CWInstrument, GeometryKind, SampleGeometry
from kaisetsu.pattern.tof import TOFInstrument
from kaisetsu.pdf.data import PDFData
from kaisetsu.profile.background import (
    BackgroundModel,
    ChebyshevBackground,
    GaussianHump,
    InterpolatedBackground,
)
from kaisetsu.refine.lsq import FitResult
from kaisetsu.refine.project import HistogramEntry, Project
from kaisetsu.scattering.radiation import Radiation, RadiationType

SCHEMA_VERSION = 2

#: 特殊位置の並進付き拘束(x, x+1/2, 0 など)の座標が、この版より前では評価のたびにずれていた
#: (外部レビュー 2026-10-17 #1)。それより前に保存したプロジェクトは CIF から読み直してもらう
COORDINATE_FIX_VERSION = "0.1.13"
#: 球面調和関数の集合組織の基底の作り方を変えた版(これより前の係数は意味が違う。PF-1)
TEXTURE_BASIS_FIX_VERSION = "0.1.18"

log = logging.getLogger(__name__)


def _f(v: float) -> float | None:
    return None if v is None or not math.isfinite(v) else float(v)


def structure_to_dict(st: Structure) -> dict[str, Any]:
    return {
        "name": st.name,
        "lattice": [float(v) for v in st.lattice.parameters],
        "spacegroup": {
            "symbol": st.spacegroup.symbol,
            "number": st.spacegroup.number,
            "symops": [op.triplet for op in st.spacegroup.operations],
            # 磁気空間群の時間反転(磁気でなければ全部 +1 なので書かない)と名前
            **(
                {
                    "time_reversal": [int(op.time_reversal) for op in st.spacegroup.operations],
                    "magnetic_name": st.spacegroup.magnetic_name,
                }
                if st.spacegroup.has_time_reversal or st.spacegroup.magnetic_name
                else {}
            ),
        },
        # 変調構造: 変調ベクトルと、対称操作("symops" と同じ並び)ごとの x4 の並進
        **(
            {
                "modulation": {
                    "q": [float(v) for v in st.modulation.q],
                    "tau": [float(v) for v in st.modulation.taus(st.spacegroup)],
                    "max_order": int(st.modulation.max_order),
                    "time_reversal_shift": bool(st.modulation.time_reversal_shift),
                }
            }
            if st.modulation is not None
            else {}
        ),
        "sites": [
            {
                "label": s.label,
                "species": s.species,
                "position": [float(v) for v in s.position],
                "occupancy": float(s.occupancy),
                "u_iso": float(s.u_iso),
                "u_aniso": None if s.u_aniso is None else [float(v) for v in s.u_aniso],
                **(
                    {
                        "moment": [float(v) for v in s.moment],
                        "magnetic_form": s.magnetic_form,
                        "lande_g": float(s.lande_g),
                    }
                    if s.moment is not None
                    else {}
                ),
                # 変調の Fourier 係数(高調波ごとに x, y, z)
                **{
                    key: [[float(v) for v in row] for row in value]
                    for key, value in (
                        ("displacement_cos", s.displacement_cos),
                        ("displacement_sin", s.displacement_sin),
                        ("moment_cos", s.moment_cos),
                        ("moment_sin", s.moment_sin),
                    )
                    if value is not None
                },
            }
            for s in st.sites
        ],
    }


def structure_from_dict(d: dict[str, Any]) -> Structure:
    lat = Lattice.from_parameters(d["lattice"])
    sgd = d["spacegroup"]
    if sgd.get("time_reversal"):
        sg = SpaceGroup.from_magnetic_symops(
            [
                f"{t},{int(theta):+d}"
                for t, theta in zip(sgd["symops"], sgd["time_reversal"], strict=True)
            ],
            name=str(sgd.get("magnetic_name") or ""),
        )
    else:
        sg = (
            SpaceGroup.from_symops(sgd["symops"])
            if sgd.get("symops")
            else SpaceGroup.from_symbol(sgd["symbol"])
        )
    sites: list[AtomSite] = []
    for s in d["sites"]:
        occ = float(s.get("occupancy", 1.0))
        # 精密化で 0〜1 の外に出た占有率(3 種以上の混合サイトの従属側は上下限で守れない)も
        # 保存されている。`AtomSite` の入力の検査に掛けると、保存できたプロジェクトを開き直せ
        # なかった。検査を通る値で作ってから保存された値を書き戻す(範囲外は `diagnostics()` が
        # 知らせる。レビュー 2026-12-16 CR-1)
        site = AtomSite(
            s["label"],
            s["species"],
            np.asarray(s["position"], dtype=float),
            min(max(occ, 0.0), 1.0) if math.isfinite(occ) else occ,
            s.get("u_iso", 0.0),
            None if s.get("u_aniso") is None else np.asarray(s["u_aniso"], dtype=float),
        )
        site.occupancy = occ
        if s.get("moment") is not None:
            site.moment = np.asarray(s["moment"], dtype=float).reshape(3)
            site.magnetic_form = s.get("magnetic_form") or None
            site.lande_g = float(s.get("lande_g", 2.0))
        for key in ("displacement_cos", "displacement_sin", "moment_cos", "moment_sin"):
            if s.get(key) is not None:
                setattr(site, key, np.asarray(s[key], dtype=float).reshape(-1, 3))
        sites.append(site)
    modulation = None
    md = d.get("modulation")
    if md:
        # x4 の並進は保存したときの操作の並びで書いてある。作り直した群の並びに合わせ直す
        saved = dict(zip(sgd.get("symops", []), md.get("tau", []), strict=False))
        tau = [float(saved.get(op.triplet, 0.0)) for op in sg.operations]
        modulation = Modulation(
            np.asarray(md["q"], dtype=float),
            np.asarray(tau),
            int(md.get("max_order", 1)),
            bool(md.get("time_reversal_shift", False)),
        )
    return Structure(lat, sg, sites, name=d.get("name", ""), modulation=modulation)


def _instrument_to_dict(inst: CWInstrument | TOFInstrument) -> dict[str, Any]:
    if isinstance(inst, TOFInstrument):
        d = asdict(inst)
        d["kind"] = "tof"
        return d
    d = asdict(inst)
    d["radiation"] = {
        "kind": inst.radiation.kind.value,
        "wavelength": inst.radiation.wavelength,
        "wavelength2": inst.radiation.wavelength2,
        "ratio2": inst.radiation.ratio2,
        "wavelength3": inst.radiation.wavelength3,
        "ratio3": inst.radiation.ratio3,
    }
    return d


def _instrument_from_dict(d: dict[str, Any]) -> CWInstrument | TOFInstrument:
    if d.get("kind") == "tof":
        # 無くなったフィールド(v0.1.1 までの zr_scale0, zr_scale1 など)は読み飛ばす
        known = {f.name for f in fields(TOFInstrument)}
        kw = {k: v for k, v in d.items() if k in known}
        return TOFInstrument(**kw)
    r = d["radiation"]
    rad = Radiation(
        RadiationType(r["kind"]),
        r["wavelength"],
        r.get("wavelength2"),
        r.get("ratio2", 0.0),
        r.get("wavelength3"),
        r.get("ratio3", 0.0),
    )
    kw = {k: v for k, v in d.items() if k != "radiation"}
    return CWInstrument(radiation=rad, **kw)


def _sample_to_dict(s: SampleGeometry) -> dict[str, Any]:
    d = asdict(s)
    d["kind"] = s.kind.value
    return d


def _sample_from_dict(d: dict[str, Any]) -> SampleGeometry:
    kw = dict(d)
    kw["kind"] = GeometryKind(kw.get("kind", "bragg-brentano"))
    if "mu_eff_inv_mm" in kw:  # 旧形式(有効線吸収係数)→ 侵入深さ 1/μ_eff [mm]
        mu = float(kw.pop("mu_eff_inv_mm"))
        kw["transparency_mm"] = 1.0 / mu if mu > 0 else 0.0
    smp = SampleGeometry(**kw)
    if smp.roughness_a == 0.0 and smp.roughness_b == 0.0:  # 旧形式の「補正なし」
        smp.roughness_a = smp.roughness_b = 1.0
    return smp


def _background_to_dict(bk: BackgroundModel) -> dict[str, Any]:
    d: dict[str, Any] = {
        "kind": getattr(bk, "kind", "chebyshev"),
        "coefficients": bk.coefficients.tolist(),
        "x_min": bk.x_min,
        "x_max": bk.x_max,
    }
    if isinstance(bk, InterpolatedBackground):
        d["points_x"] = bk.points_x.tolist()
    return d


def _background_from_dict(d: dict[str, Any]) -> BackgroundModel:
    coeffs = np.asarray(d["coefficients"], dtype=float)
    if d.get("kind") == "points":
        return InterpolatedBackground(
            np.asarray(d["points_x"], dtype=float), coeffs, d["x_min"], d["x_max"]
        )
    return ChebyshevBackground(coeffs, d["x_min"], d["x_max"])


def _contribution_to_dict(pc: PhaseContribution) -> dict[str, Any]:
    return {
        "scale": pc.scale,
        "march_dollase_r": pc.march_dollase_r,
        "march_dollase_axis": list(pc.march_dollase_axis),
        "size_um": pc.size_um,
        "strain_e6": pc.strain_e6,
        "size_lorentz_fraction": pc.size_lorentz_fraction,
        "strain_lorentz_fraction": pc.strain_lorentz_fraction,
        "stephens": None if pc.stephens is None else [float(v) for v in pc.stephens],
        "size_axis": list(pc.size_axis),
        "size_axial_um": pc.size_axial_um,
        "sh_order": int(pc.sh_order),
        "extinction": float(pc.extinction),
        "sh_coefficients": (
            None if pc.sh_coefficients is None else [float(v) for v in pc.sh_coefficients]
        ),
        # Le Bail / Pawley の表に無い反射(格子が動いて新しく現れた)に使う |F|²。保存しないと
        # 読み込み後は既定の 1.0 に戻っていた(レビュー 2026-10-18 その他)
        "f2_default": float(pc.f2_default),
    }


def project_to_dict(proj: Project, *, held_weights: bool = False) -> dict[str, Any]:
    """プロジェクトを保存形式の辞書にする。

    held_weights が真なら、計算値から作って固定してある重み(`HistogramEntry.frozen_weight`)も
    入れる。`project_from_dict` はそれを受け取ると、精密化しても重みを作り直さないプロジェクトを
    返す(`Project.hold_model_weights`)。同じデータを解き直して残差を比べる処理が、複製や別の
    プロセスへ渡すときに使う。ファイルへの保存には使わない。
    """
    phases = []
    for ph in proj.phases.values():
        ph.sync()
        phases.append(
            {
                "name": ph.name,
                "le_bail": ph.le_bail,
                "f2_update": ph.f2_update,
                "pawley": ph.pawley,
                "brindley_radius_um": ph.brindley_radius_um,
                "structure": structure_to_dict(ph.structure),
                "f2_tables": {
                    str(i): {" ".join(str(v) for v in k): val for k, val in tbl.items()}
                    for i, tbl in ph.f2_tables.items()
                },
            }
        )
    hists = []
    for h in proj.histograms:
        assert h.data.weight is not None
        hists.append(
            {
                "name": h.name,
                "data": {
                    "name": h.data.name,
                    "x": h.data.x.tolist(),
                    "y": h.data.y.tolist(),
                    "weight": h.data.weight.tolist(),
                    "metadata": {
                        k: v
                        for k, v in h.data.metadata.items()
                        if isinstance(v, str | int | float | bool)
                    },
                },
                "instrument": _instrument_to_dict(h.instrument),
                "sample": _sample_to_dict(h.sample),
                "background": _background_to_dict(h.background),
                "humps": [
                    {"center": hm.center, "fwhm": hm.fwhm, "height": hm.height} for hm in h.humps
                ],
                "contributions": {
                    n: _contribution_to_dict(pc) for n, pc in h.contributions.items()
                },
                "x_min": h.x_min,
                "x_max": h.x_max,
                "excluded": [list(e) for e in h.excluded],
                "weight_factor": h.weight_factor,
                # 重みを計算値から作るか(カウントの少ないデータで標準の手順が入れる)。保存しないと、
                # 開き直したときに R 因子が観測の重みの値に変わる
                "model_weights": h.model_weights,
                **(
                    {"frozen_weight": h.frozen_weight.tolist()}
                    if held_weights and h.model_weights and h.frozen_weight is not None
                    else {}
                ),
                "kalpha2_mode": h.kalpha2_mode,
                # 異常分散 f′ + if″ と散乱因子の上書き(以前は保存されず、複製でも落ちた。
                # レビュー 2026-12-12 RA-11)
                "anomalous": _complex_map_to_json(h.anomalous),
                "scattering_override": _complex_map_to_json(h.scattering_override),
                # 中性子の同位体の選択(元素 → "11B" など)
                "isotopes": dict(h.isotopes),
                "fcj_method": h.fcj_method,
                "d_min": h.d_min,
                "d_min_margin_deg": h.d_min_margin_deg,
            }
        )
    pdfs = []
    for g in proj.pdf_datasets:
        pdfs.append(
            {
                "name": g.name,
                "data": {
                    "name": g.data.name,
                    "r": g.data.r.tolist(),
                    "g": g.data.g.tolist(),
                    "dg": None if g.data.dg is None else g.data.dg.tolist(),
                    "metadata": {
                        k: v
                        for k, v in g.data.metadata.items()
                        if isinstance(v, str | int | float | bool)
                    },
                },
                "radiation": g.radiation,
                "qmax": g.qmax,
                "qmin": g.qmin,
                "qdamp": g.qdamp,
                "qbroad": g.qbroad,
                "lorch": g.lorch,
                "scale": g.scale,
                "r_min": g.r_min,
                "r_max": g.r_max,
                "weight_factor": g.weight_factor,
                "dr_fine": g.dr_fine,
                "phases": {
                    n: {
                        "scale": pp.scale,
                        "delta1": pp.delta1,
                        "delta2": pp.delta2,
                        "sratio": pp.sratio,
                        "rcut": pp.rcut,
                        "spdiameter": pp.spdiameter,
                        "stepcut": pp.stepcut,
                    }
                    for n, pp in g.phases.items()
                },
            }
        )
    params = {}
    for p in proj.params:
        params[p.name] = {
            "value": p.value,
            "vary": p.vary,
            "min": _f(p.min),
            "max": _f(p.max),
            # レシピや利用者が狭めた上下限(Parameter.limit)。読み込み後にモデルを作り直しても残る
            "min_limit": p.min_limit,
            "max_limit": p.max_limit,
            "step": p.step,
            "esd": p.esd,
            "initial": p.initial,
            "tie": None
            if p.tie is None
            else {
                "masters": list(p.tie.masters),
                "coeffs": list(p.tie.coeffs),
                "offset": p.tie.offset,
                # 標準の手順が付けた拘束の印(`Tie.auto`)。印のあるものだけ書く
                **({"auto": True} if p.tie.auto else {}),
            },
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "program": "kaisetsu",
        "version": __version__,
        "name": proj.name,
        "phases": phases,
        "histograms": hists,
        "pdf_datasets": pdfs,
        "params": params,
        # Le Bail / Pawley で固定したスケールの、固定する前の「精密化」のチェック。保存しないと、
        # 開き直してから構造に戻したときにチェックが消えたままになった(保存しなければ戻るのに。
        # レビュー 2026-12-16 RA-6)
        "scale_vary_before": {
            name: bool(v) for name, v in proj._scale_vary_before.items() if name in proj.params
        },
        "last_fit": _fit_to_dict(proj.last_fit),
        # 標準手順の点検が「このデータでは決まらない」として固定したパラメータ。保存しないと、
        # 開き直したときに報告の結論が「決まりました」の側に変わった
        "undetermined": {
            name: _f(float(v)) for name, v in proj.undetermined.items() if name in proj.params
        },
        "penalize_negative_widths": bool(proj.penalize_negative_widths),
        "restraints": [r.to_dict() for r in proj.restraints],
        "restraint_weight": _f(float(proj.restraint_weight)),
        "log": list(proj.log),
    }


def _fit_to_dict(fit: FitResult | None) -> dict[str, Any] | None:
    """直近の精密化の記録(`Project.last_fit`)。反復ごとの χ² の履歴は保存しない。

    保存しないと、開き直したプロジェクトでは `Project.diagnostics()` の「収束していません」
    「ゼロ点と試料変位が区別できていません」「データに感度がありません」「組み合わせでしか
    決まりません」が消え、値と esd だけが残って収束した結果に見えた(レビュー 2026-12-16 GA-8)。
    共分散は相関行列と esd から戻せるので保存しない。
    """
    if fit is None:
        return None
    return {
        "names": list(fit.names),
        "values": [_f(float(v)) for v in fit.values],
        "esd": [_f(float(v)) for v in fit.esd],
        "correlation": [[_f(float(v)) for v in row] for row in np.asarray(fit.correlation)],
        "chi2": _f(fit.chi2),
        "n_data": int(fit.n_data),
        "n_params": int(fit.n_params),
        "n_evaluations": int(fit.n_evaluations),
        "success": bool(fit.success),
        "status": int(fit.status),
        "message": str(fit.message),
        "elapsed": _f(fit.elapsed),
        "insensitive": list(fit.insensitive),
        "degenerate": [list(group) for group in fit.degenerate],
    }


def _fit_from_dict(d: object, proj: Project) -> FitResult | None:
    """保存された直近の精密化の記録を戻す。

    記録の無いファイル(この項目を保存しない版のもの、精密化していないプロジェクト)、形が
    合わない記録、今のパラメータに無い名前を含む記録は None(記録なしで開く)。
    """
    if not isinstance(d, dict):
        return None
    try:
        names = [str(n) for n in d["names"]]
        n = len(names)
        esd = np.asarray(d["esd"], dtype=np.float64)
        corr = np.asarray(d["correlation"], dtype=np.float64)
        values = np.asarray(d.get("values", [proj.params[nm].value for nm in names]), dtype=float)
        if (
            any(nm not in proj.params for nm in names)
            or esd.shape != (n,)
            or values.shape != (n,)
            or corr.shape != (n, n)
        ):
            return None
        chi2 = d.get("chi2")
        return FitResult(
            names=names,
            values=values,
            esd=esd,
            covariance=corr * np.outer(esd, esd),
            correlation=corr,
            chi2=float("nan") if chi2 is None else float(chi2),
            n_data=int(d.get("n_data", 0)),
            n_params=int(d.get("n_params", n)),
            n_evaluations=int(d.get("n_evaluations", 0)),
            success=bool(d.get("success", True)),
            message=str(d.get("message", "")),
            elapsed=float(d.get("elapsed") or 0.0),
            insensitive=[str(v) for v in d.get("insensitive", [])],
            degenerate=[[str(v) for v in group] for group in d.get("degenerate", [])],
            status=int(d.get("status", -1)),
        )
    except (KeyError, TypeError, ValueError):
        return None


def project_from_dict(d: dict[str, Any]) -> Project:
    if d.get("schema_version", 1) > SCHEMA_VERSION:
        raise ValueError(
            tr(
                "このプロジェクトファイルは新しい形式(schema {schema})です。"
                "kaisetsu を更新してください",
                schema=d["schema_version"],
            )
        )
    proj = Project(d.get("name", ""))
    for phd in d["phases"]:
        entry = proj.add_phase(
            structure_from_dict(phd["structure"]),
            name=phd["name"],
            le_bail=phd.get("le_bail", False),
        )
        entry.f2_update = bool(phd.get("f2_update", True))
        entry.pawley = bool(phd.get("pawley", False))
        entry.brindley_radius_um = float(phd.get("brindley_radius_um", 0.0))
        for i, tbl in phd.get("f2_tables", {}).items():
            entry.f2_tables[int(i)] = {
                tuple(int(v) for v in k.split()): float(val)  # type: ignore[misc]
                for k, val in tbl.items()
            }
    for hd in d["histograms"]:
        dd = hd["data"]
        data = PowderData(
            np.asarray(dd["x"], dtype=float),
            np.asarray(dd["y"], dtype=float),
            np.asarray(dd["weight"], dtype=float),
            name=dd.get("name", ""),
            metadata=dict(dd.get("metadata", {})),
        )
        bk = hd["background"]
        h: HistogramEntry = proj.add_histogram(
            data,
            _instrument_from_dict(hd["instrument"]),
            _sample_from_dict(hd["sample"]),
            _background_from_dict(bk),
            name=hd["name"],
            phases=list(hd["contributions"]),
            x_min=hd["x_min"],
            x_max=hd["x_max"],
            excluded=[(float(a), float(b)) for a, b in hd.get("excluded", [])],
            kalpha2_mode=hd.get("kalpha2_mode", "exact"),
            weight_factor=hd.get("weight_factor", 1.0),
            check_units=False,  # 保存されている組み合わせのまま開く
        )
        h.model_weights = bool(hd.get("model_weights", False))
        held = hd.get("frozen_weight")
        if h.model_weights and held is not None and len(held) == len(data.x):
            h.frozen_weight = np.asarray(held, dtype=np.float64)
            proj.hold_model_weights = True
        h.d_min = hd.get("d_min")
        h.d_min_margin_deg = hd.get("d_min_margin_deg", 2.0)
        for hm in hd.get("humps", []):
            h.humps.append(
                GaussianHump(float(hm["center"]), float(hm["fwhm"]), float(hm["height"]))
            )
        h.fcj_method = hd.get("fcj_method", "accurate")
        h.anomalous = _complex_map_from_json(hd.get("anomalous"))
        h.scattering_override = _complex_map_from_json(hd.get("scattering_override"))
        h.isotopes = _isotopes_from_json(hd.get("isotopes"))
        for n, cd in hd["contributions"].items():
            pc = h.contributions[n]
            pc.scale = cd["scale"]
            pc.march_dollase_r = cd["march_dollase_r"]
            pc.march_dollase_axis = tuple(int(v) for v in cd["march_dollase_axis"])  # type: ignore[assignment]
            pc.size_um = cd.get("size_um")
            pc.strain_e6 = cd.get("strain_e6", 0.0)
            pc.size_lorentz_fraction = cd.get("size_lorentz_fraction", 1.0)
            pc.strain_lorentz_fraction = cd.get("strain_lorentz_fraction", 1.0)
            if cd.get("stephens") is not None:
                pc.stephens = np.asarray(cd["stephens"], dtype=float)
            if cd.get("size_axis") is not None:
                pc.size_axis = tuple(int(v) for v in cd["size_axis"])  # type: ignore[assignment]
            pc.size_axial_um = cd.get("size_axial_um")
            pc.sh_order = int(cd.get("sh_order", 0))
            pc.extinction = float(cd.get("extinction", 0.0))
            if cd.get("sh_coefficients") is not None:
                pc.sh_coefficients = np.asarray(cd["sh_coefficients"], dtype=float)
            pc.f2_default = float(cd.get("f2_default", 1.0))
    for gd in d.get("pdf_datasets", []):
        dd = gd["data"]
        pdata = PDFData(
            np.asarray(dd["r"], dtype=float),
            np.asarray(dd["g"], dtype=float),
            None if dd.get("dg") is None else np.asarray(dd["dg"], dtype=float),
            name=dd.get("name", ""),
            metadata=dict(dd.get("metadata", {})),
        )
        g = proj.add_pdf(
            pdata,
            gd.get("radiation", "xray"),
            qmax=gd.get("qmax", 0.0),
            qmin=gd.get("qmin", 0.0),
            qdamp=gd.get("qdamp", 0.0),
            qbroad=gd.get("qbroad", 0.0),
            lorch=gd.get("lorch"),
            name=gd.get("name"),
            phases=list(gd.get("phases", {})),
            r_min=gd.get("r_min"),
            r_max=gd.get("r_max"),
            weight_factor=gd.get("weight_factor", 1.0),
        )
        g.scale = gd.get("scale", 1.0)
        g.dr_fine = gd.get("dr_fine", 0.01)
        for n, pd in gd.get("phases", {}).items():
            pp = g.phases[n]
            for key in ("scale", "delta1", "delta2", "sratio", "rcut", "spdiameter", "stepcut"):
                if key in pd:
                    setattr(pp, key, float(pd[key]))
    proj.build_parameters()
    for name, pd in _migrate_param_names(dict(d.get("params", {}))).items():
        if name not in proj.params:
            continue
        p = proj.params[name]
        default_min, default_max = p.min, p.max
        if pd.get("value") is not None:
            p.value = float(pd["value"])
        if "min" in pd:
            p.min = -math.inf if pd["min"] is None else float(pd["min"])
        if "max" in pd:
            p.max = math.inf if pd["max"] is None else float(pd["max"])
        # limit を保存しない古い版のファイルでは、既定より狭い上下限を limit とみなす(そうしないと
        # 範囲の変更や背景の設定でモデルを作り直したときに既定へ戻った。レビュー 2026-12-12 RA-7)
        if pd.get("min_limit") is not None:
            p.min_limit = float(pd["min_limit"])
        elif "min_limit" not in pd and p.min > default_min + 1e-12:
            p.min_limit = p.min
        if pd.get("max_limit") is not None:
            p.max_limit = float(pd["max_limit"])
        elif "max_limit" not in pd and p.max < default_max - 1e-12:
            p.max_limit = p.max
        p.step = float(pd.get("step", p.step))
        p.esd = pd.get("esd")
        init = pd.get("initial")
        p.initial = float(init) if init is not None else p.value
        if p.tie is None and not p.locked:
            p.vary = bool(pd.get("vary", False))
        t = pd.get("tie")
        if t and p.tie is None and all(m in proj.params for m in t["masters"]):
            proj.params.tie(
                name,
                t["masters"],
                t["coeffs"],
                t.get("offset", 0.0),
                auto=bool(t.get("auto", False)),
            )
    proj.params.evaluate_ties()
    proj.params.apply_all()
    before = d.get("scale_vary_before")
    if isinstance(before, dict):
        proj._scale_vary_before = {
            str(name): bool(v) for name, v in before.items() if name in proj.params
        }
    proj.last_fit = _fit_from_dict(d.get("last_fit"), proj)
    kept = d.get("undetermined")
    if isinstance(kept, dict):
        proj.undetermined = {
            str(name): float(v) for name, v in kept.items() if name in proj.params and v is not None
        }
    proj.log = list(d.get("log", []))
    proj.penalize_negative_widths = bool(d.get("penalize_negative_widths", False))
    from kaisetsu.refine.restraints import Restraint

    proj.restraints = [Restraint.from_dict(r) for r in d.get("restraints", [])]
    proj.restraint_weight = float(d.get("restraint_weight", 1.0))
    return proj


def _migrate_param_names(params: dict[str, Any]) -> dict[str, Any]:
    """旧バージョンのパラメータ名を今の名前に直す(h*:inst:s_l, h_l → sh_l)。

    値と上下限は装置の辞書(s_l, h_l)と現在の既定から決まるので、vary だけを引き継ぐ。
    """
    out: dict[str, Any] = {}
    for name, pd in params.items():
        if name.endswith((":inst:s_l", ":inst:h_l")):
            new = name.rsplit(":", 1)[0] + ":sh_l"
            if new in params:
                continue
            cur = out.setdefault(new, {"value": None, "vary": False})
            cur["vary"] = bool(cur.get("vary")) or bool(pd.get("vary", False))
            continue
        out[name] = pd
    return out


_ARRAY_KEYS = ("x", "y", "weight", "r", "g", "dg")


def _complex_map_to_json(m: dict[str, complex] | None) -> dict[str, list[float]] | None:
    if m is None:
        return None
    return {str(k): [float(complex(v).real), float(complex(v).imag)] for k, v in m.items()}


def _isotopes_from_json(d: object) -> dict[str, str]:
    """保存された同位体の選択。表に無いラベル(手で書き換えた、将来の版の表にしか無い)は捨てる。"""
    from kaisetsu.scattering.neutron import isotope_element
    from kaisetsu.scattering.tables.isotopes import SEARS1992_ISOTOPES

    if not isinstance(d, dict):
        return {}
    out: dict[str, str] = {}
    for el, iso in d.items():
        label = "2H" if str(iso) == "D" else str(iso)  # API で {"H": "D"} と書いたもの
        if label in SEARS1992_ISOTOPES and isotope_element(label) == str(el):
            out[str(el)] = label
    return out


def _complex_map_from_json(d: object) -> dict[str, complex] | None:
    if not isinstance(d, dict):
        return None
    out: dict[str, complex] = {}
    for k, v in d.items():
        if isinstance(v, list | tuple) and len(v) == 2:
            out[str(k)] = complex(float(v[0]), float(v[1]))
        elif isinstance(v, int | float):
            out[str(k)] = complex(float(v), 0.0)
    return out


def _arrays_file_name(p: Path, arrays: dict[str, Any]) -> str:
    """外部配列の .npz の名前。中身のハッシュを付けた世代ごとの名前にする(C-20)。"""
    h = hashlib.sha1()
    for k in sorted(arrays):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    return f"{_npz_path(p).stem}.{h.hexdigest()[:12]}.npz"


def _arrays_path(p: Path, d: dict[str, Any]) -> Path:
    """JSON が参照する .npz。世代の名前(arrays_file)が無い古い形式は同名の .npz。"""
    name = d.get("arrays_file")
    if isinstance(name, str) and name:
        return p.with_name(Path(name).name)
    return _npz_path(p)


def _previous_arrays_file(p: Path) -> Path | None:
    """上書き前の JSON が参照していた世代の .npz(無ければ None。古い形式の同名 .npz は消さない)。"""
    if not p.exists():
        return None
    try:
        with p.open(encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        return None
    name = old.get("arrays_file") if isinstance(old, dict) else None
    # このプロジェクトの世代の名前(<プロジェクト名>.<16 進 12 桁>.npz)のときだけ。保存のあとで
    # 消すファイルなので、JSON に書かれた名前をそのまま信じない(壊れた・細工されたファイルで
    # "arrays_file": "thesis.docx" なら同じフォルダの別のファイルを、自分の名前なら保存した
    # ばかりのプロジェクトを消していた)。名前を変えて複製したプロジェクトの元の .npz も消さない
    if isinstance(name, str) and _is_generation_name(p, name):
        return p.with_name(name)
    return None


def _is_generation_name(p: Path, name: str) -> bool:
    """name が p のプロジェクトの世代の .npz の名前か(`_arrays_file_name` の形)。"""
    pattern = re.escape(_npz_path(p).stem) + r"\.[0-9a-f]{12}\.npz"
    return re.fullmatch(pattern, name) is not None


def _npz_path(p: Path) -> Path:
    name = p.name
    for suf in (".kaisetsu.json", ".json"):
        if name.endswith(suf):
            return p.with_name(name[: -len(suf)] + ".npz")
    return p.with_suffix(".npz")


def _externalize(d: dict[str, Any]) -> dict[str, Any]:
    """ヒストグラムと PDF の配列を取り出し、JSON 側に参照キーを置く。"""
    arrays: dict[str, Any] = {}
    for prefix, items in (("h", d.get("histograms", [])), ("g", d.get("pdf_datasets", []))):
        for i, item in enumerate(items):
            data = item["data"]
            for key in _ARRAY_KEYS:
                if key in data and isinstance(data[key], list):
                    name = f"{prefix}{i}_{key}"
                    arrays[name] = np.asarray(data[key], dtype=float)
                    data[key] = {"$npz": name}
    return arrays


def _internalize(d: dict[str, Any], npz: Path | None) -> None:
    loaded: Any = None
    for items in (d.get("histograms", []), d.get("pdf_datasets", [])):
        for item in items:
            data = item["data"]
            for key in _ARRAY_KEYS:
                v = data.get(key)
                if isinstance(v, dict) and "$npz" in v:
                    if loaded is None:
                        if npz is None or not npz.exists():
                            raise FileNotFoundError(
                                tr("プロジェクトの配列ファイル {path} が見つかりません", path=npz)
                            )
                        loaded = np.load(npz)
                    data[key] = loaded[v["$npz"]].tolist()


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    """同じフォルダの一時ファイルに書いてから置き換える。

    直接上書きすると、書き込みの途中で失敗した(ディスクがいっぱい、OneDrive のロック)ときに
    元のプロジェクトファイルが切り詰められたまま壊れる(レビュー 2026-10-17 GUI #2)。
    一時ファイルの名前は拡張子を保つ(np.savez_compressed は .npz で終わらない名前に .npz を足す)。
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp{path.suffix}")
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_project(proj: Project, path: str | Path, *, external_arrays: bool = False) -> Path:
    """プロジェクトを JSON に保存する(書き込みは一時ファイル経由で、失敗しても元を壊さない)。"""
    p = Path(path)
    d = project_to_dict(proj)
    previous = _previous_arrays_file(p)
    if external_arrays:
        # 配列は世代ごとの名前の .npz に書き、最後に JSON を置き換えて参照を切り替える。以前は
        # 同じ名前の .npz を先に置き換えたので、JSON の置き換えに失敗すると古い JSON が新しい
        # データを参照し、黙って食い違った(レビュー 2026-12-12 C-20)
        arrays = _externalize(d)
        d["arrays_file"] = _arrays_file_name(p, arrays)
        _write_atomic(p.with_name(d["arrays_file"]), lambda t: np.savez_compressed(t, **arrays))
    text = json.dumps(d, ensure_ascii=False, indent=1)

    def _write_json(t: Path) -> None:
        t.write_text(text, encoding="utf-8")

    _write_atomic(p, _write_json)
    if previous is not None and previous.name != d.get("arrays_file"):
        previous.unlink(missing_ok=True)  # もう参照されない前の世代
    return p


def compatibility_notes(d: dict[str, Any], proj: Project) -> list[str]:
    """古い版で保存したプロジェクトについて、利用者に知らせるべきこと(無ければ空)。

    v0.1.13 より前の版は、特殊位置の並進付き拘束(例: I4/mcm 8h の (x, x+1/2, 0))を評価する
    たびに座標をずらしていたので、そういうサイトを持つ相は保存された座標が壊れている可能性がある。
    読み込んだ座標はそれ自体が特殊位置として受け入れられるので、ここで警告しないと気付けない。
    """
    from kaisetsu.update import is_newer

    saved = str(d.get("version", "") or "")
    notes: list[str] = []
    if saved and is_newer(TEXTURE_BASIS_FIX_VERSION, saved):
        textured = sorted(
            {
                f"{h.name}:{name}"
                for h in proj.histograms
                for name, pc in h.contributions.items()
                if pc.sh_order > 0
                and pc.sh_coefficients is not None
                and np.any(np.asarray(pc.sh_coefficients) != 0.0)
            }
        )
        if textured:
            notes.append(
                tr(
                    "このプロジェクトは kaisetsu {saved} で保存されています。"
                    "球面調和関数の集合組織({names})は、v{version} で基底の決め方を変えた"
                    "(以前は PC によって基底が入れ替わることがあった)ので、"
                    "保存された係数は今の基底では別の形を表します。"
                    "係数を 0 に戻して精密化し直してください",
                    saved=saved,
                    names=", ".join(textured),
                    version=TEXTURE_BASIS_FIX_VERSION,
                )
            )
    if not saved or not is_newer(COORDINATE_FIX_VERSION, saved):
        return notes
    sites: list[str] = []
    for p in proj.params:
        if p.tie is None or abs(p.tie.offset) < 1e-9:
            continue
        parts = p.name.split(":")
        if len(parts) == 3 and parts[2] in ("x", "y", "z"):
            site = f"{parts[0]}:{parts[1]}"
            if site not in sites:
                sites.append(site)
    if not sites:
        return notes
    return [
        *notes,
        tr(
            "このプロジェクトは kaisetsu {saved} で保存されています。その版では、特殊位置の並進付き"
            "拘束を持つサイト({sites})の座標が精密化のたびにずれていました"
            "(v{version} で修正)。該当する相は CIF から読み直してください"
            "(パラメータ表の座標が CIF と違っていれば壊れています)",
            saved=saved,
            sites=", ".join(sites),
            version=COORDINATE_FIX_VERSION,
        ),
    ]


def load_project_with_notes(path: str | Path) -> tuple[Project, list[str]]:
    """プロジェクトを読み込み、古い版についての注意(あれば)も返す。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(tr("プロジェクトファイルが見つかりません: {path}", path=p))
    with p.open(encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict) or "histograms" not in d:
        # JSON の配列や別のソフトの JSON を開いた(以前は AttributeError。レビュー 2026-12-12 RA-10)
        raise ValueError(tr("{name}: kaisetsu のプロジェクトファイルではありません", name=p.name))
    _internalize(d, _arrays_path(p, d))
    proj = project_from_dict(d)
    notes = compatibility_notes(d, proj)
    for note in notes:
        log.warning("%s: %s", p.name, note)
        proj.log.append(tr("注意: {note}", note=note))
    return proj, notes


def load_project(path: str | Path) -> Project:
    """プロジェクトを読み込む。古い版についての注意はログ(logging と Project.log)に残す。"""
    return load_project_with_notes(path)[0]


def clone_project(proj: Project, *, held_weights: bool = False) -> Project:
    """保存形式を経由した独立なコピー(元のモデルやデータと何も共有しない)。

    `copy.deepcopy` はパラメータの setter(クロージャ)を関数ごと共有するので、コピー側の値を
    書くと元のモデルが書き換わる。保存 → 読み込みと同じ経路なら完全に独立になる。
    直近の精密化の記録(`last_fit`)は保存される分(反復の履歴以外)を引き継ぐ。
    held_weights は `project_to_dict` と同じ(計算値から作った重みを固定したまま渡す)。
    """
    return project_from_dict(project_to_dict(proj, held_weights=held_weights))


# ----------------------------------------------------------------------
# 装置テンプレート(標準試料で校正した装置と試料形状を使い回す)
# ----------------------------------------------------------------------
INSTRUMENT_TEMPLATE_SUFFIX = ".kaisetsu-inst.json"
#: ファイルダイアログのフィルタ。表示するときは tr(INSTRUMENT_TEMPLATE_FILTER) で今の言語にする
#: (訳は locales の core_other。括弧と拡張子は Qt が読むので半角のまま)
INSTRUMENT_TEMPLATE_FILTER = "装置テンプレート (*.kaisetsu-inst.json *.json);;すべて (*)"


def instrument_template_to_dict(
    inst: CWInstrument | TOFInstrument, sample: SampleGeometry | None = None
) -> dict[str, Any]:
    return {
        "schema": "kaisetsu-instrument-template",
        "schema_version": 1,
        "kaisetsu_version": __version__,
        "instrument": _instrument_to_dict(inst),
        "sample": _sample_to_dict(sample if sample is not None else SampleGeometry()),
    }


def save_instrument_template(
    path: str | Path, inst: CWInstrument | TOFInstrument, sample: SampleGeometry | None = None
) -> Path:
    """装置(波長・幅・非対称・ゼロ点)と試料形状(幾何・半径・位置ずれ)をテンプレートに保存する。

    放射光マイクロ XRD では標準試料(CeO2、LaB6)で校正した値をここに保存し、
    「Le Bail で自動解析」や装置ダイアログから読み込んで使い回す。
    """
    p = Path(path)
    p.write_text(
        json.dumps(instrument_template_to_dict(inst, sample), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    return p


def load_instrument_template(
    path: str | Path,
) -> tuple[CWInstrument | TOFInstrument, SampleGeometry]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(tr("装置テンプレートが見つかりません: {path}", path=p))
    with p.open(encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict) or "instrument" not in d:
        raise ValueError(
            tr("{name} は装置テンプレートではありません(instrument がありません)", name=p.name)
        )
    inst = _instrument_from_dict(d["instrument"])
    sample = _sample_from_dict(d.get("sample") or {})
    return inst, sample
