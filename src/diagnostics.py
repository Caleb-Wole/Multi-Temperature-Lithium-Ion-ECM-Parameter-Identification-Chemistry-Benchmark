from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_test_file, resample_uniform
from src.ecm_model import ESCParams, OCVModel, estimate_initial_soc, simulate_esc
from src.ocv_id import parse_folder_temp
from src.param_id import find_cycle_file


def inspect_drive_cycles(
    raw_root=Path("data/raw/lghg2"),
    ocv_npz: Path = Path("results/models/lghg2_ocv.npz"),
    cycles: tuple[str, ...] = ("LA92", "US06", "HWFET"),
) -> None:
    ocv_model = OCVModel(ocv_npz)
    folders = sorted(
        [(parse_folder_temp(p.name), p) for p in raw_root.iterdir() if p.is_dir() and parse_folder_temp(p.name) is not None],
        key=lambda x: x[0],
    )

    print(
        f"{'Temp':<8} {'Cycle':<6} {'Matched File':<44} {'Dur[h]':>6} "
        f"{'V_min':>6} {'V_max':>6} {'dAh':>6} {'Q_ocv':>6} {'dT[C]':>6} {'I_max':>6}"
    )
    print("-" * 116)

    for t_nom, folder in folders:
        _, q_ah, _ = ocv_model.get_local_curve(t_nom)
        for cyc in cycles:
            matches = sorted(folder.glob(f"*{cyc}*.mat")) or sorted(folder.glob(f"*{cyc}*.csv"))
            if not matches:
                print(f"{folder.name:<8} {cyc:<6} {'(not found)':<44}")
                continue
            for mpath in matches:
                df = load_test_file(mpath)
                t = df["time_s"].to_numpy()
                i = df["current_a"].to_numpy()
                v = df["voltage_v"].to_numpy()
                temp = df["temp_c"].to_numpy()
                dur_h = t[-1] / 3600.0
                dah = float(np.trapezoid(i, t) / 3600.0)
                dt_c = float(np.nanmax(temp) - np.nanmin(temp))
                print(
                    f"{folder.name:<8} {cyc:<6} {mpath.name:<44} {dur_h:>6.2f} "
                    f"{v.min():>6.3f} {v.max():>6.3f} {dah:>6.3f} {q_ah:>6.3f} "
                    f"{dt_c:>6.1f} {np.max(np.abs(i)):>6.2f}"
                )
        print("-" * 116)


def inspect_time_constants(params_json: Path = Path("results/models/lghg2_esc_params.json")) -> None:
    with params_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print("\nFitted Nonlinear Time Constants (2-RC vs ESC-2):")
    print(f"{'Temp':<8} {'Model':<6} {'tau1[s]':>9} {'tau2[s]':>10} {'gamma':>9} {'M[mV]':>8} {'M0[mV]':>8}")
    print("-" * 64)
    for temp_key, models in data.items():
        for mname in ("2-RC", "ESC-2"):
            p = models[mname]["params"]
            t1 = p["tau_rc"][0] if len(p["tau_rc"]) >= 1 else np.nan
            t2 = p["tau_rc"][1] if len(p["tau_rc"]) >= 2 else np.nan
            gam = p["gamma"] if p["gamma"] is not None else np.nan
            print(
                f"{temp_key:<8} {mname:<6} {t1:>9.2f} {t2:>10.2f} "
                f"{gam:>9.2f} {p['M']*1e3:>8.2f} {p['M0']*1e3:>8.2f}"
            )


def plot_residual_diagnostics(
    temp_folder: str = "25degC",
    cycle_name: str = "LA92",
    model_name: str = "2-RC",
    raw_root=Path("data/raw/lghg2"),
    ocv_npz: Path = Path("results/models/lghg2_ocv.npz"),
    params_json: Path = Path("results/models/lghg2_esc_params.json"),
    out_dir: Path = Path("results/figures"),
    dt: float = 1.0,
) -> None:
    ocv_model = OCVModel(ocv_npz)
    with params_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    p_dict = data[temp_folder][model_name]["params"]
    params = ESCParams(**p_dict)
    t_nom = parse_folder_temp(temp_folder)
    ocv_curve, _, _ = ocv_model.get_local_curve(t_nom)

    cpath = find_cycle_file(raw_root / temp_folder, cycle_name)
    df = resample_uniform(load_test_file(cpath), dt=dt)
    t_min = df["time_s"].to_numpy() / 60.0
    i = df["current_a"].to_numpy()
    v = df["voltage_v"].to_numpy()
    temp = df["temp_c"].to_numpy()

    z0 = estimate_initial_soc(v, i, ocv_model.z_grid, ocv_curve)
    v_hat, z = simulate_esc(i, dt, params, ocv_model.z_grid, ocv_curve, z0=z0)
    err_mv = (v - v_hat) * 1e3

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)

    axes[0, 0].plot(t_min, v, label="Measured", lw=1.0)
    axes[0, 0].plot(t_min, v_hat, "--", label=f"{model_name} Pred", lw=1.0)
    axes[0, 0].set_title(f"{temp_folder} {cycle_name} — Terminal Voltage (RMSE={np.sqrt(np.mean(err_mv**2)):.1f} mV)")
    axes[0, 0].set_xlabel("Time [min]")
    axes[0, 0].set_ylabel("Voltage [V]")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(z * 100, err_mv, lw=0.7)
    axes[0, 1].axhline(0, color="k", lw=0.8)
    axes[0, 1].set_title("Voltage Residual (V_meas − V_hat) vs. SOC")
    axes[0, 1].set_xlabel("SOC [%]")
    axes[0, 1].set_ylabel("Error [mV]")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].scatter(i, err_mv, s=2, alpha=0.35)
    axes[1, 0].axhline(0, color="k", lw=0.8)
    axes[1, 0].set_title("Voltage Residual vs. Current")
    axes[1, 0].set_xlabel("Current [A] (discharge > 0)")
    axes[1, 0].set_ylabel("Error [mV]")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(t_min, temp, color="tab:red", lw=1.0)
    axes[1, 1].set_title("Measured Cell Surface Temperature")
    axes[1, 1].set_xlabel("Time [min]")
    axes[1, 1].set_ylabel("Temperature [°C]")
    axes[1, 1].grid(True, alpha=0.3)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"diag_{temp_folder}_{cycle_name}_{model_name}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved diagnostic figure: {out_path}")


if __name__ == "__main__":
    inspect_drive_cycles()
    inspect_time_constants()
    plot_residual_diagnostics("25degC", "LA92", "2-RC")
    plot_residual_diagnostics("0degC", "US06", "2-RC")