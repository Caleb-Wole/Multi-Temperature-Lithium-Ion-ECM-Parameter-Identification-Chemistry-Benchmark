from __future__ import annotations

import re
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from src.data_loader import load_calce_arbin
from src.ocv_id import (
    _largest_ah_segment,
    evaluate_anchored_ocv,
    fit_plett_entropic_ocv_masked,
)


def parse_calce_temp(folder_name: str, prefix: str) -> float | None:
    """Parse 'OCV25-20120905' -> 25.0 or 'DST-US06-FUDS-40' -> 40.0."""
    m = re.match(rf"^{re.escape(prefix)}(-?\d+)", folder_name, flags=re.IGNORECASE)
    return float(m.group(1)) if m else None


def find_cell_xlsx(folder: Path, cell_id: str = "A1-007") -> Path | None:
    hits = sorted(
        p
        for p in folder.glob(f"*{cell_id}*.xlsx")
        if not p.name.startswith("~$")
    )
    return hits[0] if hits else None


def parse_calce_ocv_legs(
    df: pd.DataFrame,
    i_min: float = 0.01,
    i_max: float = 0.15,
    i_rest: float = 0.005,
) -> dict:
    """Extract the low-current (~0.05 A) discharge & charge legs, ignoring 1C pre-charge."""
    clean = df.groupby("time_s", as_index=False).mean(numeric_only=True).sort_values("time_s")
    t = clean["time_s"].to_numpy(dtype=np.float64)
    i = clean["current_a"].to_numpy(dtype=np.float64)
    v = clean["voltage_v"].to_numpy(dtype=np.float64)
    temp_vals = clean["temp_c"].to_numpy(dtype=np.float64)
    temp_mean = float(np.nanmean(temp_vals)) if np.isfinite(temp_vals).any() else np.nan

    dis_seg = _largest_ah_segment(t, i, (i > i_min) & (i < i_max), min_ah=0.2)
    chg_seg = _largest_ah_segment(t, i, (i < -i_min) & (i > -i_max), min_ah=0.2)
    if dis_seg is None or chg_seg is None:
        raise ValueError("Could not locate both low-current discharge and charge legs.")

    ds, de = dis_seg
    cs, ce = chg_seg

    ah_dis = cumulative_trapezoid(i[ds:de], t[ds:de], initial=0.0) / 3600.0
    Q_dis = float(ah_dis[-1])
    s_dis = (1.0 - ah_dis / Q_dis)[::-1]
    v_dis = v[ds:de][::-1]

    ah_chg = cumulative_trapezoid(-i[cs:ce], t[cs:ce], initial=0.0) / 3600.0
    Q_chg = float(ah_chg[-1])
    s_chg = ah_chg / Q_chg
    v_chg = v[cs:ce]

    idx = np.arange(len(t))
    rest_low_idx = idx[(idx >= de) & (idx < cs) & (np.abs(i) <= i_rest)]
    rest_high_idx = idx[(idx >= ce) & (np.abs(i) <= i_rest)]

    v_rest_low = float(v[rest_low_idx[-1]]) if len(rest_low_idx) else float(v[de - 1])
    v_rest_high = float(v[rest_high_idx[-1]]) if len(rest_high_idx) else float(v[ce - 1])

    return {
        "temp_meas_c": temp_mean,
        "Q_dis_ah": Q_dis,
        "Q_chg_ah": Q_chg,
        "Q_avg_ah": 0.5 * (Q_dis + Q_chg),
        "eta_raw": Q_dis / Q_chg,
        "v_rest_low": v_rest_low,
        "v_rest_high": v_rest_high,
        "s_dis": s_dis,
        "v_dis": v_dis,
        "s_chg": s_chg,
        "v_chg": v_chg,
    }


def build_a123_ocv(
    calce_root: Path = Path("data/raw/calce_a123"),
    cell_id: str = "A1-007",
    out_model: Path = Path("results/models/a123_ocv.npz"),
    out_fig: Path = Path("results/figures/a123_ocv_curves.png"),
    ref_temp_nom: float = 25.0,
    n_soc: int = 201,
) -> None:
    z_grid = np.linspace(0.0, 1.0, n_soc)
    folders = sorted(
        [
            (parse_calce_temp(p.name, "OCV"), p)
            for p in calce_root.iterdir()
            if p.is_dir() and parse_calce_temp(p.name, "OCV") is not None
        ],
        key=lambda x: x[0],
    )

    parsed = []
    for t_nom, folder in folders:
        fpath = find_cell_xlsx(folder, cell_id)
        if fpath is None:
            continue
        df = load_calce_arbin(fpath)
        leg = parse_calce_ocv_legs(df)
        if np.isnan(leg["temp_meas_c"]):
            leg["temp_meas_c"] = t_nom
        parsed.append((t_nom, folder.name, fpath.name, leg))

    ref_idx = next(i for i, item in enumerate(parsed) if item[0] == ref_temp_nom)
    ocv_ref, _ = evaluate_anchored_ocv(parsed[ref_idx][3], z_grid, 0.0, 1.0)
    ocv_ref_mono = np.maximum.accumulate(ocv_ref)

    temps_nom_list, temps_list, ocv_list, spread_list, q_full_list, z_bounds = [], [], [], [], [], []

    print(f"=== CALCE A123 (LFP, Cell {cell_id}) — Anchored OCV Summary ===")
    print(
        f"{'T_nom':<6} {'T_meas':>7} {'V_low':>6} {'V_high':>6} {'z_low':>6} {'z_high':>6} "
        f"{'Q_dis':>6} {'Q_chg':>6} {'eta':>6} {'Q_full':>6} {'Spread@50%':>11}"
    )
    print("-" * 92)

    for idx_i, (t_nom, _, _, leg) in enumerate(parsed):
        if idx_i == ref_idx:
            z_low, z_high = 0.0, 1.0
        else:
            z_low = float(np.interp(leg["v_rest_low"], ocv_ref_mono, z_grid))
            z_high = float(np.interp(leg["v_rest_high"], ocv_ref_mono, z_grid))

        ocv_t, spread_t = evaluate_anchored_ocv(leg, z_grid, z_low, z_high)
        q_full_est = leg["Q_avg_ah"] / max(z_high - z_low, 1e-6)
        sp50 = float(spread_t[n_soc // 2] * 1e3)

        print(
            f"{t_nom:>5.0f}C {leg['temp_meas_c']:>7.2f} {leg['v_rest_low']:>6.3f} {leg['v_rest_high']:>6.3f} "
            f"{z_low*100:>5.1f}% {z_high*100:>5.1f}% {leg['Q_dis_ah']:>6.3f} {leg['Q_chg_ah']:>6.3f} "
            f"{leg['eta_raw']:>6.4f} {q_full_est:>6.3f} {sp50:>8.2f} mV"
        )

        temps_nom_list.append(t_nom)
        temps_list.append(leg["temp_meas_c"])
        ocv_list.append(ocv_t)
        spread_list.append(spread_t)
        q_full_list.append(q_full_est)
        z_bounds.append([z_low, z_high])

    temps_arr = np.asarray(temps_list, dtype=np.float64)
    ocv_mat = np.vstack(ocv_list)
    spread_mat = np.vstack(spread_list)

    ocv0, ocv_rel, entropic_rmse_mv = fit_plett_entropic_ocv_masked(temps_arr, ocv_mat, ref_idx)
    print("-" * 92)
    print(f"Linear entropic fit OCV(z,T) = OCV0(z) + T*OCVrel(z) RMSE: {entropic_rmse_mv:.2f} mV")

    out_model.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_model,
        z_grid=z_grid,
        temps_nom_c=np.asarray(temps_nom_list, dtype=np.float64),
        temps_c=temps_arr,
        ocv_table=ocv_mat,
        half_spread_v=spread_mat,
        z_bounds=np.asarray(z_bounds, dtype=np.float64),
        q_full_ah=np.asarray(q_full_list, dtype=np.float64),
        eta_ref=np.float64(1.0),
        ocv0=ocv0,
        ocv_rel=ocv_rel,
    )
    print(f"Saved A123 OCV artifact to: {out_model}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for t_c, ocv_curve in zip(temps_arr, ocv_mat):
        axes[0].plot(z_grid * 100, ocv_curve, label=f"{t_c:.1f} °C")
    axes[0].set_title(f"CALCE A123 (LFP, {cell_id}) — Anchored OCV(z, T)")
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
    print(f"Saved A123 OCV diagnostic plot to: {out_fig}")


def inspect_calce_dynamic_steps(
    calce_root: Path = Path("data/raw/calce_a123"),
    cell_id: str = "A1-007",
) -> None:
    """Summarize Step_Index profiles inside each DST-US06-FUDS workbook."""
    folders = sorted(
        [
            (parse_calce_temp(p.name, "DST-US06-FUDS-"), p)
            for p in calce_root.iterdir()
            if p.is_dir() and parse_calce_temp(p.name, "DST-US06-FUDS-") is not None
        ],
        key=lambda x: x[0],
    )

    print(f"\n=== Dynamic Workbook Step Map ({cell_id}) ===")
    for t_nom, folder in folders:
        fpath = find_cell_xlsx(folder, cell_id)
        if fpath is None:
            continue
        df = load_calce_arbin(fpath)
        print(f"\n[{folder.name}] {fpath.name} ({len(df):,} rows, T_mean={df['temp_c'].mean():.2f} °C)")
        print(f"  {'Step':>4} {'Rows':>7} {'t_start[h]':>10} {'t_end[h]':>9} {'I_min[A]':>9} {'I_max[A]':>9} {'V_min':>6} {'V_max':>6}")
        for step_id, g in df.groupby("step_index"):
            print(
                f"  {int(step_id):>4d} {len(g):>7d} {g['time_s'].iloc[0]/3600:>10.2f} "
                f"{g['time_s'].iloc[-1]/3600:>9.2f} {g['current_a'].min():>+9.3f} "
                f"{g['current_a'].max():>+9.3f} {g['voltage_v'].min():>6.3f} {g['voltage_v'].max():>6.3f}"
            )


if __name__ == "__main__":
    build_a123_ocv()
    inspect_calce_dynamic_steps()