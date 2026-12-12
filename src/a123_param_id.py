from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.a123_ocv_id import find_cell_xlsx, parse_calce_temp
from src.data_loader import load_calce_arbin, resample_uniform
from src.ecm_model import ESCParams, OCVModel, compute_soc, simulate_esc
from src.param_id import MODEL_SPECS, fit_single_model, score_cycle


# Verified Arbin Step_Index mapping across 0°C, 25°C, and 40°C workbooks
CALCE_CYCLE_STEPS: dict[str, dict] = {
    "DST": {"active": (8, 9), "pre_rest": 7, "post_rest": 11},
    "US06": {"active": (16, 17), "pre_rest": 15, "post_rest": 19},
    "FUDS": {"active": (24, 25), "pre_rest": 23, "post_rest": 27},
}


def extract_calce_cycle(
    df: pd.DataFrame,
    cycle_name: str,
    dt: float = 1.0,
) -> dict:
    """Slice one dynamic cycle from a combined CALCE workbook and resample to uniform dt."""
    spec = CALCE_CYCLE_STEPS[cycle_name]
    seg = df[df["step_index"].isin(spec["active"])].copy()
    if seg.empty:
        raise ValueError(f"No rows found for {cycle_name} (steps {spec['active']})")

    seg["time_s"] = seg["time_s"] - seg["time_s"].iloc[0]
    uni = resample_uniform(seg, dt=dt)

    pre = df[df["step_index"] == spec["pre_rest"]]
    post = df[df["step_index"] == spec["post_rest"]]
    v_start = float(pre["voltage_v"].iloc[-1]) if not pre.empty else float(uni["voltage_v"].iloc[0])
    v_end = float(post["voltage_v"].iloc[-1]) if not post.empty else float(uni["voltage_v"].iloc[-1])

    return {
        "time_s": uni["time_s"].to_numpy(),
        "current_a": uni["current_a"].to_numpy(),
        "voltage_v": uni["voltage_v"].to_numpy(),
        "temp_c": uni["temp_c"].to_numpy(),
        "v_start": v_start,
        "v_end": v_end,
    }


def estimate_calce_q_dyn(
    cyc: dict,
    dt: float,
    z_grid: np.ndarray,
    ocv_curve: np.ndarray,
    q_fallback_ah: float,
) -> tuple[float, float, float]:
    """Compute endpoint-anchored capacity Q_dyn = dAh / (z0 - z_end) from pre/post rest voltages."""
    ocv_mono = np.maximum.accumulate(ocv_curve)
    z0 = float(np.interp(cyc["v_start"], ocv_mono, z_grid))
    z_end = float(np.interp(cyc["v_end"], ocv_mono, z_grid))
    d_ah = float(np.trapezoid(cyc["current_a"], dx=dt) / 3600.0)
    dz = z0 - z_end
    if dz < 0.2 or d_ah <= 0.2:
        return q_fallback_ah, z0, z_end
    return float(d_ah / dz), z0, z_end


def plot_lfp_hysteresis_comparison(
    cyc: dict,
    dt: float,
    params_2rc: ESCParams,
    params_esc2: ESCParams,
    ocv_model: OCVModel,
    ocv_curve: np.ndarray,
    z0: float,
    out_path: Path,
) -> None:
    """Side-by-side 2-RC vs. ESC-2 terminal voltage and residual diagnostic on unseen FUDS."""
    t_min = cyc["time_s"] / 60.0
    i, v = cyc["current_a"], cyc["voltage_v"]

    v_2rc, z = simulate_esc(i, dt, params_2rc, ocv_model.z_grid, ocv_curve, z0=z0)
    v_esc2, _ = simulate_esc(i, dt, params_esc2, ocv_model.z_grid, ocv_curve, z0=z0)

    err_2rc = (v - v_2rc) * 1e3
    err_esc2 = (v - v_esc2) * 1e3
    rmse_2rc = float(np.sqrt(np.mean(err_2rc**2)))
    rmse_esc2 = float(np.sqrt(np.mean(err_esc2**2)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)

    axes[0].plot(t_min, v, label="Measured", lw=1.0, color="k")
    axes[0].plot(t_min, v_2rc, "--", lw=0.9, label=f"2-RC ({rmse_2rc:.1f} mV)")
    axes[0].plot(t_min, v_esc2, "-", lw=0.9, alpha=0.85, label=f"ESC-2 ({rmse_esc2:.1f} mV)")
    axes[0].set_title("CALCE A123 (LFP) 25°C Unseen FUDS — Terminal Voltage")
    axes[0].set_xlabel("Time [min]")
    axes[0].set_ylabel("Voltage [V]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(z * 100, err_2rc, lw=0.8, alpha=0.85, label=f"2-RC (RMSE={rmse_2rc:.1f} mV)")
    axes[1].plot(z * 100, err_esc2, lw=0.8, alpha=0.9, label=f"ESC-2 (RMSE={rmse_esc2:.1f} mV)")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_title("Voltage Residual (V_meas − V_hat) vs. SOC")
    axes[1].set_xlabel("SOC [%]")
    axes[1].set_ylabel("Error [mV]")
    axes[1].set_ylim(-150, 150)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved LFP hysteresis comparison plot to: {out_path}")


def run_a123_identification(
    calce_root: Path = Path("data/raw/calce_a123"),
    cell_id: str = "A1-007",
    ocv_npz: Path = Path("results/models/a123_ocv.npz"),
    out_json: Path = Path("results/models/a123_esc_params.json"),
    train_cycle: str = "DST",
    val_cycles: tuple[str, ...] = ("US06", "FUDS"),
    dt: float = 1.0,
) -> None:
    ocv_model = OCVModel(ocv_npz)

    folders = sorted(
        [
            (parse_calce_temp(p.name, "DST-US06-FUDS-"), p)
            for p in calce_root.iterdir()
            if p.is_dir() and parse_calce_temp(p.name, "DST-US06-FUDS-") is not None
        ],
        key=lambda x: x[0],
    )

    all_results: dict[str, dict] = {}

    header = (
        f"{'Temp':<8} {'Model':<6} {'R0[mOhm]':>9} {'R1[mOhm]':>9} {'R2[mOhm]':>9} "
        f"{'M[mV]':>7} {'M0[mV]':>7} {'Train(' + train_cycle + ')':>12}"
    )
    for vc in val_cycles:
        header += f" {'Val(' + vc + ')':>10}"
    print(header)
    print("-" * len(header))

    for t_nom, folder in folders:
        fpath = find_cell_xlsx(folder, cell_id)
        if fpath is None:
            continue

        temp_key = f"{int(t_nom)}degC"
        df_all = load_calce_arbin(fpath)
        ocv_curve, q_ocv_ah, t_meas = ocv_model.get_local_curve(t_nom)
        hyst_cap_v = ocv_model.get_hysteresis_cap(t_nom)

        cyc_tr = extract_calce_cycle(df_all, train_cycle, dt=dt)
        q_dyn_ah, z0_tr, z_end_tr = estimate_calce_q_dyn(
            cyc_tr, dt, ocv_model.z_grid, ocv_curve, q_fallback_ah=q_ocv_ah
        )
        i_tr, v_tr = cyc_tr["current_a"], cyc_tr["voltage_v"]
        t_dyn_mean = float(np.nanmean(cyc_tr["temp_c"])) if np.isfinite(cyc_tr["temp_c"]).any() else t_meas

        print(
            f"[{temp_key}] Q_ocv={q_ocv_ah:.3f} Ah -> Q_dyn({train_cycle})={q_dyn_ah:.3f} Ah "
            f"(z: {z0_tr*100:.1f}%->{z_end_tr*100:.1f}%, hyst_cap={hyst_cap_v*1e3:.1f} mV, T_dyn={t_dyn_mean:.1f}C)"
        )

        z_tr = compute_soc(i_tr, dt, q_dyn_ah, z0=z0_tr, eta=ocv_model.eta_ref)
        ocv_tr = np.interp(z_tr, ocv_model.z_grid, ocv_curve)

        ocv_mono = np.maximum.accumulate(ocv_curve)
        val_data: dict[str, tuple[dict, float]] = {}
        for vc in val_cycles:
            cyc_v = extract_calce_cycle(df_all, vc, dt=dt)
            z0_v = float(np.interp(cyc_v["v_start"], ocv_mono, ocv_model.z_grid))
            val_data[vc] = (cyc_v, z0_v)

        all_results[temp_key] = {}
        fitted_params: dict[str, ESCParams] = {}

        for model_name, n_rc, use_hyst in MODEL_SPECS:
            params, train_rmse = fit_single_model(
                model_name=model_name,
                n_rc=n_rc,
                use_hysteresis=use_hyst,
                i=i_tr,
                v=v_tr,
                ocv=ocv_tr,
                dt=dt,
                temp_nom_c=t_nom,
                temp_meas_c=t_dyn_mean,
                q_ah=q_dyn_ah,
                hyst_cap_v=hyst_cap_v,
                eta=ocv_model.eta_ref,
            )
            fitted_params[model_name] = params

            val_metrics: dict[str, dict[str, float]] = {}
            for vc, (cyc_v, z0_v) in val_data.items():
                v_hat, _ = simulate_esc(
                    cyc_v["current_a"], dt, params, ocv_model.z_grid, ocv_curve, z0=z0_v
                )
                val_metrics[vc] = score_cycle(cyc_v["voltage_v"], v_hat)

            all_results[temp_key][model_name] = {
                "params": params.to_dict(),
                "train_cycle": train_cycle,
                "train_rmse_mv": train_rmse,
                "val_metrics": val_metrics,
            }

            r1_mo = params.R_rc[0] * 1e3 if len(params.R_rc) >= 1 else 0.0
            r2_mo = params.R_rc[1] * 1e3 if len(params.R_rc) >= 2 else 0.0
            row = (
                f"{temp_key:<8} {model_name:<6} {params.R0*1e3:>9.2f} "
                f"{r1_mo:>9.2f} {r2_mo:>9.2f} {params.M*1e3:>7.2f} {params.M0*1e3:>7.2f} "
                f"{train_rmse:>9.2f} mV"
            )
            for vc in val_cycles:
                row += f" {val_metrics[vc]['rmse_mv']:>7.2f} mV"
            print(row)
        print("-" * len(header))

        if int(t_nom) == 25 and "FUDS" in val_data:
            cyc_fuds, z0_fuds = val_data["FUDS"]
            plot_lfp_hysteresis_comparison(
                cyc=cyc_fuds,
                dt=dt,
                params_2rc=fitted_params["2-RC"],
                params_esc2=fitted_params["ESC-2"],
                ocv_model=ocv_model,
                ocv_curve=ocv_curve,
                z0=z0_fuds,
                out_path=Path("results/figures/diag_a123_25degC_FUDS_hysteresis.png"),
            )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved A123 identified parameters and benchmark metrics to: {out_json}")


if __name__ == "__main__":
    run_a123_identification()

