from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.optimize import least_squares


AREA_CM2 = 0.1962


@dataclass
class Spectrum:
    label: str
    time_h: float
    z: np.ndarray


@dataclass
class AdaptiveQCProfile:
    baseline_n: int
    metrics: dict[str, dict[str, float]]


def parse_eis_csv_text(text: str, time_interval_h: float = 3.0) -> tuple[np.ndarray, list[Spectrum]]:
    """Parse the local impedance analyzer CSV format.

    Row 0 is frequency. Each following 4-row block is:
    |Z|, Re(Z), |Im(Z)|, phase. The fitting model uses Re - j|Im|.
    """
    rows: list[list[float]] = []
    for row in csv.reader(io.StringIO(text)):
        vals = []
        for item in row:
            item = item.strip()
            if item:
                vals.append(float(item))
        if vals:
            rows.append(vals)

    if len(rows) < 5:
        raise ValueError("CSV needs one frequency row and at least one 4-row EIS block.")

    n_freq = len(rows[0])
    rows = [r for r in rows if len(r) >= n_freq]
    freq = np.array(rows[0][:n_freq], dtype=float)
    if np.any(freq <= 0):
        raise ValueError("Frequencies must be positive.")

    n_tp = (len(rows) - 1) // 4
    spectra: list[Spectrum] = []
    for i in range(n_tp):
        base = 1 + i * 4
        zre = np.array(rows[base + 1][:n_freq], dtype=float)
        zim = -np.array(rows[base + 2][:n_freq], dtype=float)
        spectra.append(Spectrum(label=f"t={i * time_interval_h:g}h", time_h=i * time_interval_h, z=zre + 1j * zim))

    return freq, spectra


def read_eis_csv(path: str | Path, time_interval_h: float = 3.0) -> tuple[np.ndarray, list[Spectrum]]:
    return parse_eis_csv_text(Path(path).read_text(errors="ignore"), time_interval_h=time_interval_h)


def z_cpe(omega: np.ndarray, a: float, n: float) -> np.ndarray:
    return 1.0 / (a * (1j * omega) ** n)


def z_cell_layer(omega: np.ndarray, cler: float, clec: float) -> np.ndarray:
    return cler / (1.0 + 1j * omega * clec * cler)


def z_model(omega: np.ndarray, params: Iterable[float]) -> np.ndarray:
    a, n, rbulk, cler, clec = params
    return z_cpe(omega, a, n) + rbulk + z_cell_layer(omega, cler, clec)


def z_background_model(omega: np.ndarray, params: Iterable[float]) -> np.ndarray:
    a, n, rbulk = params
    return z_cpe(omega, a, n) + rbulk


def _residuals(params: np.ndarray, omega: np.ndarray, z_exp: np.ndarray) -> np.ndarray:
    z_fit = z_model(omega, params)
    weight = 1.0 / (np.abs(z_exp) + 1e-9)
    diff = (z_fit - z_exp) * weight
    return np.concatenate([diff.real, diff.imag])


def _background_residuals(params: np.ndarray, omega: np.ndarray, z_exp: np.ndarray) -> np.ndarray:
    z_fit = z_background_model(omega, params)
    weight = 1.0 / (np.abs(z_exp) + 1e-9)
    diff = (z_fit - z_exp) * weight
    return np.concatenate([diff.real, diff.imag])


def _initial_guess(freq: np.ndarray, z_exp: np.ndarray) -> np.ndarray:
    mag = np.abs(z_exp)
    rbulk0 = float(np.median(mag[-8:]))
    mid = mag[(freq > 100) & (freq < 5000)]
    plateau = float(np.max(mid)) if len(mid) else float(np.max(mag))
    cler0 = max(plateau - rbulk0, 20.0)
    clec0 = 1.0 / (2.0 * math.pi * 500.0 * cler0)
    return np.array([1e-6, 0.78, rbulk0, cler0, clec0], dtype=float)


def _aic_from_weighted_sse(sse: float, n_obs: int, k_params: int) -> float:
    sse = max(float(sse), 1e-300)
    return float(n_obs * math.log(sse / max(n_obs, 1)) + 2 * k_params)


def fit_background_spectrum(freq: np.ndarray, z_exp: np.ndarray, seed: int = 17, n_starts: int = 7) -> dict:
    omega = 2.0 * math.pi * freq
    lb = np.array([1e-10, 0.35, 20.0], dtype=float)
    ub = np.array([1e-2, 1.00, 800.0], dtype=float)
    p0_full = _initial_guess(freq, z_exp)
    p0 = np.clip(p0_full[:3], lb, ub)

    rng = np.random.default_rng(seed)
    starts = [p0]
    for _ in range(max(0, n_starts - 1)):
        factor = np.exp(rng.normal(0.0, 0.55, size=len(p0)))
        starts.append(np.clip(p0 * factor, lb, ub))

    best = None
    for start in starts:
        try:
            res = least_squares(
                _background_residuals,
                start,
                args=(omega, z_exp),
                bounds=(lb, ub),
                loss="soft_l1",
                max_nfev=5000,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res

    if best is None:
        raise RuntimeError("Background-model optimization failed for all starts.")

    params = best.x
    z_fit = z_background_model(omega, params)
    residual = _background_residuals(params, omega, z_exp)
    sse = float(np.sum(residual ** 2))
    return {
        "success": bool(best.success),
        "params": {
            "A_CPE": float(params[0]),
            "n_CPE": float(params[1]),
            "Rbulk_Ohm": float(params[2]),
        },
        "sse": sse,
        "aic": _aic_from_weighted_sse(sse, 2 * len(freq), 3),
        "z_fit_re": z_fit.real.tolist(),
        "z_fit_im": z_fit.imag.tolist(),
    }


def fit_spectrum(
    freq: np.ndarray,
    z_exp: np.ndarray,
    n_bootstrap: int = 80,
    seed: int = 7,
    n_starts: int = 7,
) -> dict:
    omega = 2.0 * math.pi * freq
    lb = np.array([1e-10, 0.35, 20.0, 0.5, 1e-9], dtype=float)
    ub = np.array([1e-2, 1.00, 800.0, 5000.0, 3e-5], dtype=float)
    p0 = np.clip(_initial_guess(freq, z_exp), lb, ub)

    rng = np.random.default_rng(seed)
    starts = [p0]
    for _ in range(max(0, n_starts - 1)):
        factor = np.exp(rng.normal(0.0, 0.55, size=len(p0)))
        starts.append(np.clip(p0 * factor, lb, ub))

    best = None
    for start in starts:
        try:
            res = least_squares(
                _residuals,
                start,
                args=(omega, z_exp),
                bounds=(lb, ub),
                loss="soft_l1",
                max_nfev=6000,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
        except Exception:
            continue
        if best is None or res.cost < best.cost:
            best = res

    if best is None:
        raise RuntimeError("Optimization failed for all starts.")

    params = best.x
    z_fit = z_model(omega, params)
    raw_res = z_exp - z_fit
    dof = max(1, 2 * len(freq) - len(params))
    weighted_sse = float(np.sum(_residuals(params, omega, z_exp) ** 2))
    chi2_red = float(weighted_sse / dof)

    boot = []
    if n_bootstrap > 0:
        for _ in range(n_bootstrap):
            idx = rng.integers(0, len(raw_res), size=len(raw_res))
            z_boot = z_fit + raw_res[idx]
            try:
                b = least_squares(
                    _residuals,
                    params,
                    args=(omega, z_boot),
                    bounds=(lb, ub),
                    loss="soft_l1",
                    max_nfev=2500,
                    ftol=1e-8,
                    xtol=1e-8,
                    gtol=1e-8,
                )
                if b.success:
                    boot.append(b.x)
            except Exception:
                pass

    boot_arr = np.array(boot, dtype=float) if boot else np.empty((0, len(params)))
    ci_low = np.full(len(params), np.nan)
    ci_high = np.full(len(params), np.nan)
    std = np.full(len(params), np.nan)
    if len(boot_arr) >= 8:
        ci_low = np.percentile(boot_arr, 2.5, axis=0)
        ci_high = np.percentile(boot_arr, 97.5, axis=0)
        std = np.std(boot_arr, axis=0, ddof=1)

    a, n, rbulk, cler, clec = params
    derived = {
        "TEER_Ohm_cm2": float(cler * AREA_CM2),
        "Ccl_uF_cm2": float(clec / AREA_CM2 * 1e6),
        "fchar_Hz": float(1.0 / (2.0 * math.pi * cler * clec)),
    }
    if len(boot_arr) >= 8:
        teer = boot_arr[:, 3] * AREA_CM2
        ccl = boot_arr[:, 4] / AREA_CM2 * 1e6
        derived.update(
            {
                "TEER_CI_low": float(np.percentile(teer, 2.5)),
                "TEER_CI_high": float(np.percentile(teer, 97.5)),
                "Ccl_CI_low": float(np.percentile(ccl, 2.5)),
                "Ccl_CI_high": float(np.percentile(ccl, 97.5)),
            }
        )

    return {
        "success": bool(best.success),
        "params": {
            "A_CPE": float(a),
            "n_CPE": float(n),
            "Rbulk_Ohm": float(rbulk),
            "CLER_Ohm": float(cler),
            "CLEC_F": float(clec),
        },
        "param_std": {
            "A_CPE": float(std[0]),
            "n_CPE": float(std[1]),
            "Rbulk_Ohm": float(std[2]),
            "CLER_Ohm": float(std[3]),
            "CLEC_F": float(std[4]),
        },
        "param_ci_low": {
            "A_CPE": float(ci_low[0]),
            "n_CPE": float(ci_low[1]),
            "Rbulk_Ohm": float(ci_low[2]),
            "CLER_Ohm": float(ci_low[3]),
            "CLEC_F": float(ci_low[4]),
        },
        "param_ci_high": {
            "A_CPE": float(ci_high[0]),
            "n_CPE": float(ci_high[1]),
            "Rbulk_Ohm": float(ci_high[2]),
            "CLER_Ohm": float(ci_high[3]),
            "CLEC_F": float(ci_high[4]),
        },
        "derived": derived,
        "chi2_red": chi2_red,
        "weighted_sse": weighted_sse,
        "aic": _aic_from_weighted_sse(weighted_sse, 2 * len(freq), len(params)),
        "z_fit_re": z_fit.real.tolist(),
        "z_fit_im": z_fit.imag.tolist(),
        "bootstrap_n": int(len(boot_arr)),
    }


def select_impedance_model(freq: np.ndarray, z_exp: np.ndarray, cell_fit: dict, seed: int = 17) -> dict:
    """Compare the current cell-layer circuit against a no-cell/background circuit."""
    candidates = {
        "cell_layer": {
            "aic": float(cell_fit["aic"]),
            "sse": float(cell_fit["weighted_sse"]),
            "k": 5,
        }
    }
    try:
        bg_fit = fit_background_spectrum(freq, z_exp, seed=seed)
        candidates["background"] = {
            "aic": float(bg_fit["aic"]),
            "sse": float(bg_fit["sse"]),
            "k": 3,
            "params": bg_fit["params"],
        }
    except Exception as exc:
        candidates["background"] = {"aic": float("inf"), "sse": float("inf"), "k": 3, "error": str(exc)}

    finite = {name: c for name, c in candidates.items() if np.isfinite(c["aic"])}
    if not finite:
        return {"best_model": "unknown", "confidence": 0.0, "delta_aic": float("nan"), "candidates": candidates}

    ordered = sorted(finite.items(), key=lambda item: item[1]["aic"])
    best_name, best = ordered[0]
    second_aic = ordered[1][1]["aic"] if len(ordered) > 1 else best["aic"]
    delta = float(second_aic - best["aic"])
    weights = {name: math.exp(-0.5 * (c["aic"] - best["aic"])) for name, c in finite.items()}
    denom = sum(weights.values()) or 1.0
    confidence = float(weights[best_name] / denom)
    if delta < 4.0:
        label = "ambiguous"
    else:
        label = best_name
    return {
        "best_model": label,
        "raw_best_model": best_name,
        "confidence": confidence,
        "delta_aic": delta,
        "candidates": candidates,
    }


def _flag(severity: str, code: str, message: str) -> dict:
    return {"severity": severity, "code": code, "message": message}


def _robust_stats(values: Iterable[float], floor_abs: float = 1e-9, floor_rel: float = 0.10) -> dict[str, float]:
    arr = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if len(arr) == 0:
        return {"median": float("nan"), "scale": float("nan"), "low": float("nan"), "high": float("nan")}
    med = float(np.nanmedian(arr))
    mad = float(np.nanmedian(np.abs(arr - med))) * 1.4826
    if not np.isfinite(mad) or mad <= 0:
        q25, q75 = np.nanpercentile(arr, [25, 75])
        mad = float((q75 - q25) / 1.349) if q75 > q25 else 0.0
    scale = max(mad, abs(med) * floor_rel, floor_abs)
    return {
        "median": med,
        "scale": float(scale),
        "low": float(med - 3.0 * scale),
        "high": float(med + 3.0 * scale),
    }


def _ci_relative_width(fit: dict) -> float:
    d = fit["derived"]
    lo = d.get("TEER_CI_low")
    hi = d.get("TEER_CI_high")
    teer = d["TEER_Ohm_cm2"]
    if lo is None or hi is None or not np.isfinite(lo) or not np.isfinite(hi):
        return float("nan")
    return float((hi - lo) / max(abs(teer), 1e-9))


def build_adaptive_qc_profile(rows: list[dict], baseline_n: int = 3) -> AdaptiveQCProfile | None:
    """Learn experiment-specific guardrails from early baseline spectra.

    The profile is deliberately simple and inspectable: each metric uses median
    and MAD-style robust spread from the first baseline_n fitted time points.
    """
    if len(rows) < 2 or baseline_n <= 0:
        return None
    baseline = rows[: min(baseline_n, len(rows))]
    metrics = {
        "Rbulk_Ohm": _robust_stats([r["params"]["Rbulk_Ohm"] for r in baseline], floor_abs=2.0, floor_rel=0.08),
        "chi2_red": _robust_stats([r["chi2_red"] for r in baseline], floor_abs=0.002, floor_rel=0.25),
        "Ccl_uF_cm2": _robust_stats([r["derived"]["Ccl_uF_cm2"] for r in baseline], floor_abs=0.02, floor_rel=0.20),
        "n_CPE": _robust_stats([r["params"]["n_CPE"] for r in baseline], floor_abs=0.02, floor_rel=0.03),
        "TEER_ci_rel_width": _robust_stats([_ci_relative_width(r) for r in baseline], floor_abs=0.25, floor_rel=0.25),
    }
    metrics["Rbulk_Ohm"]["low"] = max(0.0, metrics["Rbulk_Ohm"]["low"])
    metrics["chi2_red"]["low"] = 0.0
    metrics["Ccl_uF_cm2"]["low"] = max(0.0, metrics["Ccl_uF_cm2"]["low"])
    metrics["TEER_ci_rel_width"]["low"] = 0.0
    return AdaptiveQCProfile(baseline_n=len(baseline), metrics=metrics)


def adaptive_qc_for_fit(fit: dict, profile: AdaptiveQCProfile | None) -> list[dict]:
    if profile is None:
        return []
    flags = []
    p = fit["params"]
    d = fit["derived"]
    m = profile.metrics

    rbulk = p["Rbulk_Ohm"]
    rb = m["Rbulk_Ohm"]
    if np.isfinite(rb["low"]) and (rbulk < rb["low"] or rbulk > rb["high"]):
        flags.append(_flag("warn", "ADAPTIVE_RBULK", f"R_bulk is outside this run's baseline-calibrated range ({rb['low']:.1f}-{rb['high']:.1f} Ohm)."))

    chi = fit["chi2_red"]
    ch = m["chi2_red"]
    if np.isfinite(ch["high"]) and chi > max(ch["high"], 0.01):
        flags.append(_flag("warn", "ADAPTIVE_POOR_FIT", f"Residual is high relative to this run's baseline ({ch['median']:.4g} +/- adaptive spread)."))

    ccl = d["Ccl_uF_cm2"]
    cc = m["Ccl_uF_cm2"]
    if np.isfinite(cc["low"]) and (ccl < cc["low"] or ccl > cc["high"]):
        flags.append(_flag("warn", "ADAPTIVE_CCL", f"Cell-layer capacitance is outside this run's baseline-calibrated range ({cc['low']:.3g}-{cc['high']:.3g} uF/cm2)."))

    n_cpe = p["n_CPE"]
    nn = m["n_CPE"]
    if np.isfinite(nn["low"]) and n_cpe < nn["low"]:
        flags.append(_flag("warn", "ADAPTIVE_ELECTRODE", f"CPE exponent is lower than the baseline-calibrated electrode range ({nn['low']:.3f}-{nn['high']:.3f})."))

    ciw = _ci_relative_width(fit)
    cw = m["TEER_ci_rel_width"]
    if np.isfinite(ciw) and np.isfinite(cw["high"]) and ciw > max(cw["high"], 1.0):
        flags.append(_flag("warn", "ADAPTIVE_WIDE_CI", "TEER uncertainty is unusually wide relative to the baseline period."))

    return flags


def attach_temporal_qc(rows: list[dict], profile: AdaptiveQCProfile | None = None) -> None:
    if len(rows) < 2:
        return
    teer = np.array([r["derived"]["TEER_Ohm_cm2"] for r in rows], dtype=float)
    rbulk = np.array([r["params"]["Rbulk_Ohm"] for r in rows], dtype=float)
    ccl = np.array([r["derived"]["Ccl_uF_cm2"] for r in rows], dtype=float)
    chi = np.array([r["chi2_red"] for r in rows], dtype=float)

    rb_scale = profile.metrics["Rbulk_Ohm"]["scale"] if profile else max(float(np.nanmedian(rbulk)) * 0.10, 2.0)
    ccl_scale = profile.metrics["Ccl_uF_cm2"]["scale"] if profile else max(float(np.nanmedian(ccl)) * 0.20, 0.02)
    chi_high = profile.metrics["chi2_red"]["high"] if profile else 0.02

    for i in range(1, len(rows)):
        prev = max(abs(teer[i - 1]), 1e-9)
        rel_change = float((teer[i] - teer[i - 1]) / prev)
        rbulk_jump = abs(rbulk[i] - rbulk[i - 1]) > 3.0 * rb_scale
        ccl_jump = abs(ccl[i] - ccl[i - 1]) > 3.0 * ccl_scale
        fit_worse = chi[i] > max(chi_high, 0.02)
        temporal_flags = rows[i].setdefault("temporal_qc_flags", [])

        if abs(rel_change) > 0.50 and (rbulk_jump or ccl_jump or fit_worse):
            temporal_flags.append(_flag("warn", "POSSIBLE_ARTIFACT_JUMP", "Large TEER step coincides with R_bulk, capacitance, or fit-quality instability."))
        elif rel_change < -0.25 and not (rbulk_jump or ccl_jump or fit_worse):
            temporal_flags.append(_flag("pass", "BIOLOGICALLY_PLAUSIBLE_DROP", "TEER decreased while fit quality and supporting parameters remained stable."))


def recommendation_for_flags(flags: list[dict]) -> str:
    codes = {f["code"] for f in flags}
    if "BACKGROUND_MODEL" in codes:
        return "This spectrum is best treated as background/no-cell; avoid assigning biological barrier TEER to it."
    if "MODEL_MISMATCH" in codes:
        return "Do not interpret this as a reliable cell-layer TEER point until the sample state, seeding, and background controls are checked."
    if "MODEL_AMBIGUOUS" in codes:
        return "Compare nearby time points and controls before assigning this spectrum to a cell-layer or background condition."
    if "BAD_FIT" in codes or "POOR_FIT" in codes or "ADAPTIVE_POOR_FIT" in codes:
        return "Inspect raw Bode/Nyquist spectra and repeat the measurement if the mismatch is systematic."
    if "POSSIBLE_ARTIFACT_JUMP" in codes:
        return "Treat this time point as a possible artifact; check bubbles, electrode contact, temperature, and medium/channel changes."
    if "RBULK_RANGE" in codes or "ADAPTIVE_RBULK" in codes or "RBULK_DRIFT" in codes:
        return "Check medium conductivity, channel filling, temperature, and possible clogging or leakage."
    if "ELECTRODE_CPE" in codes or "ADAPTIVE_ELECTRODE" in codes:
        return "Check electrode condition and contact; clean or replace the electrode if the pattern persists."
    if "CCL_RANGE" in codes or "ADAPTIVE_CCL" in codes:
        return "Confirm whether this spectrum is no-cell/background, immature barrier, or a model-mismatch case."
    if "WIDE_CI" in codes or "ADAPTIVE_WIDE_CI" in codes or "NO_CI" in codes:
        return "Report this TEER value with caution; increase bootstrap samples or repeat nearby time points."
    if "BIOLOGICALLY_PLAUSIBLE_DROP" in codes:
        return "This drop is internally consistent; compare against replicates and treatment timing before biological interpretation."
    return "No immediate troubleshooting action suggested."


def quality_score(row: dict, series_teer: np.ndarray | None = None) -> int:
    codes = {f["code"] for f in row.get("qc_flags", [])}
    score = 100
    penalties = {
        "POOR_FIT": 20,
        "BAD_FIT": 25,
        "RBULK_RANGE": 15,
        "ELECTRODE_CPE": 15,
        "CCL_RANGE": 15,
        "WIDE_CI": 10,
        "NO_CI": 10,
        "ADAPTIVE_RBULK": 10,
        "ADAPTIVE_POOR_FIT": 15,
        "ADAPTIVE_CCL": 10,
        "ADAPTIVE_ELECTRODE": 10,
        "ADAPTIVE_WIDE_CI": 10,
        "POSSIBLE_ARTIFACT_JUMP": 15,
        "MODEL_MISMATCH": 25,
        "MODEL_AMBIGUOUS": 10,
        "MODEL_SELECTION_FAILED": 10,
        "CELL_MODEL_IN_BACKGROUND": 15,
    }
    for code, penalty in penalties.items():
        if code in codes:
            score -= penalty
    if series_teer is not None and len(series_teer) > 1:
        teer = row["derived"]["TEER_Ohm_cm2"]
        if teer < 0.15 * float(np.nanmax(series_teer)):
            score -= 5
    return max(0, min(100, int(round(score))))


def qc_for_fit(fit: dict) -> list[dict]:
    flags = []
    p = fit["params"]
    d = fit["derived"]

    if fit["chi2_red"] > 0.02:
        flags.append(_flag("warn", "POOR_FIT", "High normalized residual; inspect Bode/Nyquist residuals."))
    if fit["chi2_red"] > 0.08:
        flags.append(_flag("fail", "BAD_FIT", "Fit residual is too high for reliable parameter reporting."))
    if p["Rbulk_Ohm"] < 30 or p["Rbulk_Ohm"] > 600:
        flags.append(_flag("warn", "RBULK_RANGE", "Bulk/channel resistance is outside the expected microfluidic range."))
    if p["n_CPE"] < 0.45:
        flags.append(_flag("warn", "ELECTRODE_CPE", "CPE exponent is low, consistent with electrode fouling or unstable interface."))
    if d["Ccl_uF_cm2"] < 0.05 or d["Ccl_uF_cm2"] > 200:
        flags.append(_flag("warn", "CCL_RANGE", "Cell-layer capacitance is outside a broad biological plausibility range."))

    lo = d.get("TEER_CI_low")
    hi = d.get("TEER_CI_high")
    teer = d["TEER_Ohm_cm2"]
    if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
        rel_width = (hi - lo) / max(abs(teer), 1e-9)
        if rel_width > 1.5:
            flags.append(_flag("warn", "WIDE_CI", "TEER confidence interval is wide relative to the estimate."))
    else:
        flags.append(_flag("warn", "NO_CI", "Bootstrap did not produce enough valid samples for a confidence interval."))

    if not flags:
        flags.append(_flag("pass", "OK", "Fit and derived barrier parameters passed demo QC checks."))
    return flags


def model_qc_flags(model_selection: dict, expected_mode: str = "barrier") -> list[dict]:
    best = model_selection.get("best_model", "unknown")
    raw_best = model_selection.get("raw_best_model", best)
    confidence = model_selection.get("confidence", 0.0)
    delta = model_selection.get("delta_aic", float("nan"))

    if best == "unknown":
        return [_flag("warn", "MODEL_SELECTION_FAILED", "Automatic model comparison could not be completed.")]
    if best == "ambiguous":
        return [_flag("warn", "MODEL_AMBIGUOUS", "Cell-layer and background circuits have similar support; interpret fitted TEER cautiously.")]

    if raw_best == "background":
        if expected_mode == "background":
            return [_flag("pass", "BACKGROUND_MODEL", f"Background/no-cell circuit is preferred by AIC (delta={delta:.1f}, confidence={confidence:.2f}).")]
        return [_flag("warn", "MODEL_MISMATCH", f"This spectrum is better explained by a background/no-cell circuit than by a cell-layer circuit (delta={delta:.1f}).")]

    if raw_best == "cell_layer":
        if expected_mode == "background":
            return [_flag("warn", "CELL_MODEL_IN_BACKGROUND", f"Cell-layer circuit is preferred even though background/no-cell mode was selected (delta={delta:.1f}).")]
        return [_flag("pass", "CELL_LAYER_MODEL", f"Cell-layer circuit is preferred by AIC (delta={delta:.1f}, confidence={confidence:.2f}).")]

    return []


def summarize_time_series(rows: list[dict], expected_mode: str = "barrier") -> list[dict]:
    flags = []
    if len(rows) < 2:
        return [_flag("warn", "SHORT_SERIES", "Only one time point is available; time-series QC is limited.")]

    teer = np.array([r["derived"]["TEER_Ohm_cm2"] for r in rows], dtype=float)
    rbulk = np.array([r["params"]["Rbulk_Ohm"] for r in rows], dtype=float)
    chi = np.array([r["chi2_red"] for r in rows], dtype=float)

    rbulk_rel_range = (float(np.nanmax(rbulk)) - float(np.nanmin(rbulk))) / max(float(np.nanmedian(rbulk)), 1e-9)
    if rbulk_rel_range > 0.35:
        flags.append(_flag("warn", "RBULK_DRIFT", f"R_bulk varies by {rbulk_rel_range * 100:.0f}% across the run; background/channel state may be unstable."))

    if expected_mode == "barrier":
        if float(np.nanmax(teer)) < 10:
            flags.append(_flag("warn", "LOW_BARRIER", "TEER remains low; this looks like background/ABM-only or weak barrier formation."))
        elif teer[-1] < teer[0] * 1.5 and np.nanmax(teer) < teer[0] * 2.0:
            flags.append(_flag("warn", "NO_MATURATION", "TEER does not show a clear maturation trend."))

    drops = np.diff(teer)
    if len(drops):
        worst_i = int(np.argmin(drops))
        if drops[worst_i] < -0.25 * max(teer[worst_i], 1e-9):
            flags.append(_flag("warn", "DRUG_RESPONSE_CANDIDATE", f"Large TEER drop after time point {worst_i}; possible perturbation or barrier disruption."))

    bad_fraction = float(np.mean(chi > 0.02))
    if bad_fraction > 0.25:
        flags.append(_flag("warn", "MANY_POOR_FITS", f"{bad_fraction * 100:.0f}% of analyzed spectra have elevated residuals."))

    if not flags:
        flags.append(_flag("pass", "SERIES_OK", "Time-series stability checks passed for this demo workflow."))
    return flags


def analyze_dataset(
    text: str,
    time_interval_h: float = 3.0,
    max_timepoints: int = 16,
    bootstrap_n: int = 60,
    expected_mode: str = "barrier",
    background_text: str | None = None,
    adaptive_qc: bool = True,
    baseline_timepoints: int = 3,
) -> dict:
    freq, spectra = parse_eis_csv_text(text, time_interval_h=time_interval_h)
    background_teer = 0.0
    background_rbulk = None

    if background_text:
        bg_freq, bg_spectra = parse_eis_csv_text(background_text, time_interval_h=time_interval_h)
        if len(bg_freq) == len(freq):
            bg_fit = fit_spectrum(bg_freq, bg_spectra[0].z, n_bootstrap=max(0, min(20, bootstrap_n // 3)))
            background_teer = bg_fit["derived"]["TEER_Ohm_cm2"]
            background_rbulk = bg_fit["params"]["Rbulk_Ohm"]

    if max_timepoints > 0 and len(spectra) > max_timepoints:
        selected = spectra[:max_timepoints]
    else:
        selected = spectra

    rows = []
    for i, spec in enumerate(selected):
        fit = fit_spectrum(freq, spec.z, n_bootstrap=bootstrap_n, seed=11 + i)
        fit["model_selection"] = select_impedance_model(freq, spec.z, fit, seed=101 + i)
        fit["label"] = spec.label
        fit["time_h"] = spec.time_h
        fit["derived"]["TEER_bg_corrected"] = fit["derived"]["TEER_Ohm_cm2"] - background_teer
        fit["fixed_qc_flags"] = qc_for_fit(fit)
        fit["model_qc_flags"] = model_qc_flags(fit["model_selection"], expected_mode=expected_mode)
        fit["adaptive_qc_flags"] = []
        fit["temporal_qc_flags"] = []
        fit["qc_flags"] = fit["fixed_qc_flags"] + fit["model_qc_flags"]
        rows.append(fit)

    adaptive_profile = build_adaptive_qc_profile(rows, baseline_n=baseline_timepoints) if adaptive_qc else None
    for fit in rows:
        fit["adaptive_qc_flags"] = adaptive_qc_for_fit(fit, adaptive_profile)
    attach_temporal_qc(rows, adaptive_profile)

    series_teer = np.array([r["derived"]["TEER_Ohm_cm2"] for r in rows], dtype=float)
    for fit in rows:
        flags = fit["fixed_qc_flags"] + fit["model_qc_flags"] + fit["adaptive_qc_flags"] + fit["temporal_qc_flags"]
        non_pass = [f for f in flags if f["severity"] != "pass"]
        if non_pass:
            flags = [f for f in flags if f["code"] != "OK"]
        fit["qc_flags"] = flags
        fit["quality_score"] = quality_score(fit, series_teer)
        fit["recommendation"] = recommendation_for_flags(flags)

    return {
        "freq": freq.tolist(),
        "spectra": [
            {
                "label": s.label,
                "time_h": s.time_h,
                "z_re": s.z.real.tolist(),
                "z_im": s.z.imag.tolist(),
                "mag": np.abs(s.z).tolist(),
            }
            for s in selected
        ],
        "rows": rows,
        "series_flags": summarize_time_series(rows, expected_mode=expected_mode),
        "metadata": {
            "n_total_timepoints": len(spectra),
            "n_analyzed_timepoints": len(selected),
            "time_interval_h": time_interval_h,
            "bootstrap_n_requested": bootstrap_n,
            "background_teer_subtracted": background_teer,
            "background_rbulk": background_rbulk,
            "adaptive_qc": adaptive_qc,
            "adaptive_baseline_timepoints": adaptive_profile.baseline_n if adaptive_profile else 0,
            "adaptive_profile": adaptive_profile.metrics if adaptive_profile else None,
        },
    }


def result_rows_for_csv(result: dict) -> list[list[str]]:
    rows = [[
        "label",
        "time_h",
        "Rbulk_Ohm",
        "CLER_Ohm",
        "CLEC_uF",
        "n_CPE",
        "A_CPE",
        "TEER_Ohm_cm2",
        "TEER_bg_corrected",
        "TEER_CI_low",
        "TEER_CI_high",
        "Ccl_uF_cm2",
        "chi2_red",
        "selected_model",
        "model_delta_aic",
        "quality_score",
        "qc_codes",
        "recommendation",
    ]]
    for r in result["rows"]:
        p = r["params"]
        d = r["derived"]
        rows.append([
            r["label"],
            f'{r["time_h"]:.6g}',
            f'{p["Rbulk_Ohm"]:.6g}',
            f'{p["CLER_Ohm"]:.6g}',
            f'{p["CLEC_F"] * 1e6:.6g}',
            f'{p["n_CPE"]:.6g}',
            f'{p["A_CPE"]:.6g}',
            f'{d["TEER_Ohm_cm2"]:.6g}',
            f'{d["TEER_bg_corrected"]:.6g}',
            f'{d.get("TEER_CI_low", float("nan")):.6g}',
            f'{d.get("TEER_CI_high", float("nan")):.6g}',
            f'{d["Ccl_uF_cm2"]:.6g}',
            f'{r["chi2_red"]:.6g}',
            r.get("model_selection", {}).get("best_model", ""),
            f'{r.get("model_selection", {}).get("delta_aic", float("nan")):.6g}',
            f'{r.get("quality_score", float("nan")):.6g}',
            "|".join(flag["code"] for flag in r["qc_flags"]),
            r.get("recommendation", ""),
        ])
    return rows
