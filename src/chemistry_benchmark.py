from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.ecm_model import OCVModel


SHARED_TEMPS = ("0degC", "25degC", "40degC")
SHARED_TEMP_VALS = (0.0, 25.0, 40.0)
MODELS = ("0-RC", "1-RC", "2-RC", "ESC-1", "ESC-2")


def load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def compute_ocv_stats(ocv_model: OCVModel, temp_nom_c: float) -> dict[str, float]:
    """Compute mid-SOC (20%–80%) OCV slope [mV / %SOC] and C/20 half-spread [mV]."""
    z_pct = ocv_model.z_grid * 100.0
    ocv_curve, q_ah, t_meas = ocv_model.get_local_curve(temp_nom_c)
    dodz_mv_per_pct = np.gradient(ocv_curve * 1e3, z_pct)

    mid = (ocv_model.z_grid >= 0.20) & (ocv_model.z_grid <= 0.80)
    spread_mv = ocv_model.get_hysteresis_cap(temp_nom_c) * 1e3
    return {
        "t_meas_c": t_meas,
        "q_ah": q_ah,
        "slope_med_mv_pct": float(np.median(np.abs(dodz_mv_per_pct[mid]))),
        "slope_min_mv_pct": float(np.min(np.abs(dodz_mv_per_pct[mid]))),
        "spread_mv": spread_mv,
        "ocv_curve": ocv_curve,
        "dodz_mv_per_pct": dodz_mv_per_pct,
    }


def print_head_to_head_table(
    nmc_ocv: OCVModel,
    lfp_ocv: OCVModel,
    nmc_params: dict,
    lfp_params: dict,
) -> None:
    print("=== NMC (LG HG2) vs. LFP (CALCE A123) — Chemistry & Model Benchmark (0°C, 25°C, 40°C) ===")
    print(
        f"{'Chem':<5} {'Temp':<6} {'|dOCV/dz|':>10} {'Spread':>8} {'R_pol*Q':>10} "
        f"{'1-RC':>8} {'ESC-1':>8} {'2-RC':>8} {'ESC-2':>8} {'Hyst Gain(1RC/2RC)':>20}"
    )
    print(
        f"{'':<5} {'':<6} {'[mV/%SOC]':>10} {'[mV]':>8} {'[mOhm·Ah]':>10} "
        f"{'(unseen)':>8} {'(unseen)':>8} {'(unseen)':>8} {'(unseen)':>8} {'(on urban cycle)':>20}"
    )
    print("-" * 101)

    for label, ocv_m, pdata, urban_cyc in [
        ("NMC", nmc_ocv, nmc_params, "UDDS"),
        ("LFP", lfp_ocv, lfp_params, "FUDS"),
    ]:
        for tk, t_nom in zip(SHARED_TEMPS, SHARED_TEMP_VALS):
            st = compute_ocv_stats(ocv_m, t_nom)
            p2 = pdata[tk]["2-RC"]["params"]
            r_pol_q = (sum(p2["R_rc"]) * 1e3) * p2["q_ah"]

            e_1rc = pdata[tk]["1-RC"]["val_metrics"][urban_cyc]["rmse_mv"]
            e_esc1 = pdata[tk]["ESC-1"]["val_metrics"][urban_cyc]["rmse_mv"]
            e_2rc = pdata[tk]["2-RC"]["val_metrics"][urban_cyc]["rmse_mv"]
            e_esc2 = pdata[tk]["ESC-2"]["val_metrics"][urban_cyc]["rmse_mv"]

            g1 = (e_esc1 - e_1rc) / e_1rc * 100.0
            g2 = (e_esc2 - e_2rc) / e_2rc * 100.0

            print(
                f"{label:<5} {tk:<6} {st['slope_med_mv_pct']:>10.2f} {st['spread_mv']:>8.1f} "
                f"{r_pol_q:>10.1f} {e_1rc:>7.1f}  {e_esc1:>7.1f}  {e_2rc:>7.1f}  {e_esc2:>7.1f}  "
                f"{g1:>+7.1f}% / {g2:>+6.1f}%"
            )
        print("-" * 101)


def plot_ocv_and_observability(
    nmc_ocv: OCVModel,
    lfp_ocv: OCVModel,
    out_path: Path,
) -> None:
    z_pct = nmc_ocv.z_grid * 100.0
    nmc_25 = compute_ocv_stats(nmc_ocv, 25.0)
    lfp_25 = compute_ocv_stats(lfp_ocv, 25.0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)

    # Panel 1: OCV(z) at 25°C
    axes[0].plot(z_pct, nmc_25["ocv_curve"], lw=2.0, label="NMC — LG HG2 (25°C)")
    axes[0].plot(z_pct, lfp_25["ocv_curve"], lw=2.0, label="LFP — CALCE A123 (25°C)")
    axes[0].set_title("Equilibrium OCV(z) at 25°C")
    axes[0].set_xlabel("State of Charge [%]")
    axes[0].set_ylabel("Open-Circuit Voltage [V]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Panel 2: OCV slope |dOCV/dz| (SOC observability metric)
    axes[1].semilogy(z_pct, np.maximum(np.abs(nmc_25["dodz_mv_per_pct"]), 0.05), lw=2.0, label="NMC (LG HG2)")
    axes[1].semilogy(z_pct, np.maximum(np.abs(lfp_25["dodz_mv_per_pct"]), 0.05), lw=2.0, label="LFP (A123)")
    axes[1].axhline(1.0, color="k", ls=":", lw=1.0, label="1 mV / %SOC threshold")
    axes[1].set_title("OCV Slope |dOCV/dz| (SOC Observability)")
    axes[1].set_xlabel("State of Charge [%]")
    axes[1].set_ylabel("|dOCV/dz|  [mV per 1% SOC] (log)")
    axes[1].set_ylim(0.1, 100)
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend()

    # Panel 3: C/20 Half-Spread (Hysteresis + low-rate polarization) at 0°C and 25°C
    for temp_nom, ls in [(25.0, "-"), (0.0, "--")]:
        idx_n = nmc_ocv._temp_index(temp_nom)
        idx_l = lfp_ocv._temp_index(temp_nom)
        axes[2].plot(
            z_pct, nmc_ocv.half_spread_v[idx_n] * 1e3, ls=ls, color="tab:blue", lw=1.6,
            label=f"NMC ({temp_nom:.0f}°C)",
        )
        axes[2].plot(
            z_pct, lfp_ocv.half_spread_v[idx_l] * 1e3, ls=ls, color="tab:orange", lw=1.6,
            label=f"LFP ({temp_nom:.0f}°C)",
        )
    axes[2].set_title("C/20 Half-Spread: 0.5·(V_chg − V_dis)")
    axes[2].set_xlabel("State of Charge [%]")
    axes[2].set_ylabel("Half-Spread [mV]")
    axes[2].set_ylim(0, 140)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved OCV & observability figure: {out_path}")


def plot_chemistry_model_comparison(
    nmc_params: dict,
    lfp_params: dict,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), constrained_layout=True)
    x = np.arange(len(MODELS))
    bar_colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]

    rows = [
        ("NMC (LG HG2) — Unseen UDDS", nmc_params, "UDDS"),
        ("LFP (CALCE A123) — Unseen FUDS", lfp_params, "FUDS"),
    ]

    for r_idx, (row_label, pdata, cyc) in enumerate(rows):
        for c_idx, tk in enumerate(SHARED_TEMPS):
            ax = axes[r_idx, c_idx]
            rmses = [pdata[tk][m]["val_metrics"][cyc]["rmse_mv"] for m in MODELS]
            bars = ax.bar(x, rmses, color=bar_colors, width=0.62, edgecolor="black", linewidth=0.5)
            for b, val in zip(bars, rmses):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    val + max(rmses) * 0.02,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
            ax.set_xticks(x)
            ax.set_xticklabels(MODELS)
            ax.set_ylim(0, max(rmses) * 1.18)
            ax.set_title(f"{row_label} @ {tk}")
            if c_idx == 0:
                ax.set_ylabel("Terminal Voltage RMSE [mV]")
            ax.grid(True, axis="y", alpha=0.3)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved NMC vs. LFP model comparison figure: {out_path}")


def main() -> None:
    nmc_ocv = OCVModel("results/models/lghg2_ocv.npz")
    lfp_ocv = OCVModel("results/models/a123_ocv.npz")
    nmc_params = load_json("results/models/lghg2_esc_params.json")
    lfp_params = load_json("results/models/a123_esc_params.json")

    print_head_to_head_table(nmc_ocv, lfp_ocv, nmc_params, lfp_params)
    plot_ocv_and_observability(
        nmc_ocv, lfp_ocv, Path("results/figures/chemistry_ocv_and_slope.png")
    )
    plot_chemistry_model_comparison(
        nmc_params, lfp_params, Path("results/figures/chemistry_model_comparison.png")
    )


if __name__ == "__main__":
    main()