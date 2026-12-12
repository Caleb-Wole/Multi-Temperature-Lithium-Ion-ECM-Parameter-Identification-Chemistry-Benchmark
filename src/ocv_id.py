from __future__ import annotations

import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from src.data_loader import load_test_file


def parse_folder_temp(folder_name: str) -> float | None:
    """Parse folder names like 'n20degC' -> -20.0, '0degC' -> 0.0, '25degC' -> 25.0."""
    m = re.match(r"^(n?)(\d+(?:\.\d+)?)degC$", folder_name, flags=re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(2))
    return -val if m.group(1).lower() == "n" else val


def find_c20_file(folder: Path) -> Path | None:
    """Prefer .mat if a C20 file exists in both formats; otherwise fall back to .csv."""
    mat_hits = sorted(folder.glob("*C20*.mat"))
    if mat_hits:
        return mat_hits[0]
    csv_hits = sorted(folder.glob("*C20*.csv"))
    return csv_hits[0] if csv_hits else None


def _largest_ah_segment(
    t: np.ndarray,
    i: np.ndarray,
    mask: np.ndarray,
    min_ah: float = 0.2,
) -> tuple[int, int] | None:
    """Return (start, end) slice of the contiguous True run with the largest |Ah|."""
    padded = np.concatenate(([False], mask, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])

    best_slice = None
    best_ah = min_ah
    for s, e in zip(starts, ends):
        if e - s < 5:
            continue
        ah = float(cumulative_trapezoid(np.abs(i[s:e]), t[s:e], initial=0.0)[-1] / 3600.0)
        if ah > best_ah:
            best_ah = ah
            best_slice = (int(s), int(e))
    return best_slice


def parse_c20_legs(df: pd.DataFrame, i_thresh: float = 0.005) -> dict:
    """Extract raw discharge/charge legs, Ah spans, and post-rest equilibrium voltages."""
    clean = df.groupby("time_s", as_index=False).mean(numeric_only=True).sort_values("time_s")
    t = clean["time_s"].to_numpy(dtype=np.float64)
    i = clean["current_a"].to_numpy(dtype=np.float64)
    v = clean["voltage_v"].to_numpy(dtype=np.float64)
    temp_mean = float(np.nanmean(clean["temp_c"].to_numpy(dtype=np.float64)))

    dis_seg = _largest_ah_segment(t, i, i > i_thresh)
    chg_seg = _largest_ah_segment(t, i, i < -i_thresh)
    if dis_seg is None or chg_seg is None:
        raise ValueError("Expected both C/20 discharge and charge legs.")

    ds, de = dis_seg
    cs, ce = chg_seg

    # Discharge branch: normalized progress s_dis in [0 (low SOC) -> 1 (high SOC)]
    ah_dis = cumulative_trapezoid(i[ds:de], t[ds:de], initial=0.0) / 3600.0
    Q_dis = float(ah_dis[-1])
    s_dis = (1.0 - ah_dis / Q_dis)[::-1]
    v_dis = v[ds:de][::-1]

    # Charge branch: normalized progress s_chg in [0 (low SOC) -> 1 (high SOC)]
    ah_chg = cumulative_trapezoid(-i[cs:ce], t[cs:ce], initial=0.0) / 3600.0
    Q_chg = float(ah_chg[-1])
    s_chg = ah_chg / Q_chg
    v_chg = v[cs:ce]

    # Post-discharge and post-charge rested equilibrium voltages
    idx = np.arange(len(t))
    rest_low_idx = idx[(idx >= de) & (idx < cs) & (np.abs(i) <= i_thresh)]
    rest_high_idx = idx[(idx >= ce) & (np.abs(i) <= i_thresh)]

    v_rest_low = float(v[rest_low_idx[-1]]) if len(rest_low_idx) else float(v[de - 1])
    v_rest_high = float(v[rest_high_idx[-1]]) if len(rest_high_idx) else float(v[ce - 1])

    return {
        "temp_meas_c": temp_mean,
        "Q_dis_ah": Q_dis,
        "Q_chg_ah": Q_chg,
        "Q_avg_ah": 0.5 * (Q_dis + Q_chg),
        "v_rest_low": v_rest_low,
        "v_rest_high": v_rest_high,
        "s_dis": s_dis,
        "v_dis": v_dis,
        "s_chg": s_chg,
        "v_chg": v_chg,
    }


def evaluate_anchored_ocv(
    leg: dict,
    z_grid: np.ndarray,
    z_low: float,
    z_high: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map a temperature's C/20 branches onto its true visited [z_low, z_high] interval."""
    z_dis = z_low + leg["s_dis"] * (z_high - z_low)
    z_chg = z_low + leg["s_chg"] * (z_high - z_low)

    v_dis_grid = np.interp(z_grid, z_dis, leg["v_dis"], left=np.nan, right=np.nan)
    v_chg_grid = np.interp(z_grid, z_chg, leg["v_chg"], left=np.nan, right=np.nan)

    ocv = 0.5 * (v_dis_grid + v_chg_grid)
    half_spread = 0.5 * (v_chg_grid - v_dis_grid)
    return ocv, half_spread


def fit_plett_entropic_ocv_masked(
    temps_c: np.ndarray,
    ocv_matrix: np.ndarray,
    ref_idx: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit OCV(z, T) = OCV0(z) + T * OCVrel(z) using only non-NaN temperatures at each z."""
    n_soc = ocv_matrix.shape[1]
    ocv0 = np.full(n_soc, np.nan)
    ocv_rel = np.full(n_soc, np.nan)

    for k in range(n_soc):
        valid = ~np.isnan(ocv_matrix[:, k])
        if np.sum(valid) >= 2:
            A = np.column_stack([np.ones(np.sum(valid)), temps_c[valid]])
            coeffs, _, _, _ = np.linalg.lstsq(A, ocv_matrix[valid, k], rcond=None)
            ocv0[k], ocv_rel[k] = coeffs[0], coeffs[1]

    # Fill extreme boundary points (only reached at 25°C) by holding nearest OCVrel slope
    valid_rel = ~np.isnan(ocv_rel)
    idx = np.arange(n_soc)
    ocv_rel = np.interp(idx, idx[valid_rel], ocv_rel[valid_rel])
    missing_ocv0 = np.isnan(ocv0)
    ocv0[missing_ocv0] = ocv_matrix[ref_idx, missing_ocv0] - temps_c[ref_idx] * ocv_rel[missing_ocv0]

    pred = ocv0[None, :] + temps_c[:, None] * ocv_rel[None, :]
    err = pred - ocv_matrix
    fit_rmse_mv = float(np.sqrt(np.nanmean(err**2)) * 1e3)
    return ocv0, ocv_rel, fit_rmse_mv


def build_ocv_dataset(
    raw_root=Path("data/raw/lghg2"),
    out_model: Path = Path("results/models/lghg2_ocv.npz"),
    out_fig: Path = Path("results/figures/lghg2_ocv_curves.png"),
    ref_temp_nom: float = 25.0,
    n_soc: int = 201,
) -> None:
    z_grid = np.linspace(0.0, 1.0, n_soc)
    folders = []
    for p in raw_root.iterdir():
        if p.is_dir():
            t_nom = parse_folder_temp(p.name)
            if t_nom is not None:
                folders.append((t_nom, p))
    folders.sort(key=lambda x: x[0])

    parsed = []
    for t_nom, folder in folders:
        c20_path = find_c20_file(folder)
        if c20_path is None:
            continue
        df = load_test_file(c20_path)
        leg = parse_c20_legs(df)
        parsed.append((t_nom, folder.name, c20_path.name, leg))

    # 1) Build the 25°C master reference OCV on [0, 1]
    ref_idx = next(i for i, item in enumerate(parsed) if item[0] == ref_temp_nom)
    ref_leg = parsed[ref_idx][3]
    ocv_ref, _ = evaluate_anchored_ocv(ref_leg, z_grid, 0.0, 1.0)
    ocv_ref_mono = np.maximum.accumulate(ocv_ref)
    q_ref_ah = ref_leg["Q_avg_ah"]

    # 2) Anchor every temperature onto the 25°C stoichiometric SOC scale
    temps_list, ocv_list, spread_list, z_bounds = [], [], [], []
    temps_nom_list, q_full_list = [], []

    print(
        f"{'Folder':<9} {'T_meas':>7} {'V_low':>6} {'V_high':>6} "
        f"{'z_low':>6} {'z_high':>6} {'Q_avg':>6} {'Q_full':>6} {'Spread@50%':>11}"
    )
    print("-" * 80)

    for idx_i, (t_nom, fname, _, leg) in enumerate(parsed):
        if idx_i == ref_idx:
            z_low, z_high = 0.0, 1.0
        else:
            z_low = float(np.interp(leg["v_rest_low"], ocv_ref_mono, z_grid))
            z_high = float(np.interp(leg["v_rest_high"], ocv_ref_mono, z_grid))

        ocv_t, spread_t = evaluate_anchored_ocv(leg, z_grid, z_low, z_high)
        q_full_est = leg["Q_avg_ah"] / max(z_high - z_low, 1e-6)
        sp50 = float(spread_t[n_soc // 2] * 1e3)

        print(
            f"{fname:<9} {leg['temp_meas_c']:>7.2f} {leg['v_rest_low']:>6.3f} {leg['v_rest_high']:>6.3f} "
            f"{z_low*100:>5.1f}% {z_high*100:>5.1f}% {leg['Q_avg_ah']:>6.3f} {q_full_est:>6.3f} {sp50:>8.2f} mV"
        )

        temps_list.append(leg["temp_meas_c"])
        temps_nom_list.append(t_nom)
        q_full_list.append(q_full_est)
        ocv_list.append(ocv_t)
        spread_list.append(spread_t)
        z_bounds.append([z_low, z_high])

    temps_arr = np.asarray(temps_list, dtype=np.float64)
    ocv_mat = np.vstack(ocv_list)
    spread_mat = np.vstack(spread_list)
    z_bounds_arr = np.asarray(z_bounds, dtype=np.float64)

    ocv0, ocv_rel, entropic_rmse_mv = fit_plett_entropic_ocv_masked(temps_arr, ocv_mat, ref_idx)
    print("-" * 80)
    print(f"Reference capacity Q_ref (25°C avg): {q_ref_ah:.3f} Ah | Assumed eta: 1.000")
    print(f"Anchored linear entropic fit OCV(z,T) = OCV0(z) + T*OCVrel(z) RMSE: {entropic_rmse_mv:.2f} mV")

    out_model.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_model,
        z_grid=z_grid,
        temps_c=temps_arr,
        ocv_table=ocv_mat,
        half_spread_v=spread_mat,
        z_bounds=z_bounds_arr,
        q_ref_ah=np.float64(q_ref_ah),
        eta_ref=np.float64(1.0),
        ocv0=ocv0,
        ocv_rel=ocv_rel,
        temps_nom_c=np.asarray(temps_nom_list, dtype=np.float64),
        q_full_ah=np.asarray(q_full_list, dtype=np.float64),
    )
    print(f"Saved anchored OCV model artifact to: {out_model}")

    # Diagnostic figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for t_c, ocv_curve in zip(temps_arr, ocv_mat):
        axes[0].plot(z_grid * 100, ocv_curve, label=f"{t_c:.1f} °C")
    axes[0].set_title("LG HG2 (NMC) — Anchored OCV(z, T)")
    axes[0].set_xlabel("Stoichiometric SOC [%] (25°C Ref)")
    axes[0].set_ylabel("Open-Circuit Voltage [V]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    for t_c, sp_curve in zip(temps_arr, spread_mat):
        axes[1].plot(z_grid * 100, sp_curve * 1e3, label=f"{t_c:.1f} °C")
    axes[1].set_title("Half Charge–Discharge Spread: 0.5·(V_chg − V_dis)")
    axes[1].set_xlabel("Stoichiometric SOC [%] (25°C Ref)")
    axes[1].set_ylabel("Half-Spread [mV]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    print(f"Saved diagnostic plot to: {out_fig}")


if __name__ == "__main__":
    build_ocv_dataset()