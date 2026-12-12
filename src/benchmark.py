from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_test_file, resample_uniform
from src.ecm_model import ESCParams, OCVModel, compute_soc, estimate_initial_soc, simulate_esc
from src.ocv_id import parse_folder_temp
from src.param_id import find_cycle_file, score_cycle


class Arrhenius2RCLUT:
    """Log-Arrhenius (1/T_K) interpolator for 2-RC parameters across temperatures."""

    def __init__(self, params_json: dict, model_name: str = "2-RC") -> None:
        rows = []
        for temp_key, models in params_json.items():
            if model_name not in models:
                continue
            p = models[model_name]["params"]
            t_k = p["temp_meas_c"] + 273.15
            rows.append(
                (
                    1.0 / t_k,
                    p["temp_meas_c"],
                    p["R0"],
                    p["R_rc"][0],
                    p["R_rc"][1],
                    p["tau_rc"][0],
                    p["tau_rc"][1],
                )
            )
        # Sort by ascending 1/T_K (warmest -> coldest) for np.interp
        rows.sort(key=lambda r: r[0])
        arr = np.asarray(rows, dtype=np.float64)
        self.inv_t_k = arr[:, 0]
        self.temps_c = arr[:, 1]
        self.log_r0 = np.log(np.maximum(arr[:, 2], 1e-9))
        self.log_r1 = np.log(np.maximum(arr[:, 3], 1e-9))
        self.log_r2 = np.log(np.maximum(arr[:, 4], 1e-9))
        self.log_tau1 = np.log(np.maximum(arr[:, 5], 1e-6))
        self.log_tau2 = np.log(np.maximum(arr[:, 6], 1e-6))

    def eval_at(self, temp_c: np.ndarray) -> tuple[np.ndarray, ...]:
        inv_t = 1.0 / (temp_c + 273.15)
        r0 = np.exp(np.interp(inv_t, self.inv_t_k, self.log_r0))
        r1 = np.exp(np.interp(inv_t, self.inv_t_k, self.log_r1))
        r2 = np.exp(np.interp(inv_t, self.inv_t_k, self.log_r2))
        tau1 = np.exp(np.interp(inv_t, self.inv_t_k, self.log_tau1))
        tau2 = np.exp(np.interp(inv_t, self.inv_t_k, self.log_tau2))
        return r0, r1, r2, tau1, tau2


def simulate_2rc_temp_aware(
    i: np.ndarray,
    temp_c: np.ndarray,
    dt: float,
    q_ah: float,
    eta: float,
    lut: Arrhenius2RCLUT,
    z_grid: np.ndarray,
    ocv_curve: np.ndarray,
    z0: float,
) -> np.ndarray:
    """Discrete 2-RC simulation with parameters updated at every step from live T(t)."""
    z = compute_soc(i, dt, q_ah, z0=z0, eta=eta)
    ocv = np.interp(z, z_grid, ocv_curve)
    r0, r1, r2, tau1, tau2 = lut.eval_at(temp_c)

    a1 = np.exp(-dt / tau1)
    a2 = np.exp(-dt / tau2)
    b1 = (1.0 - a1) * i
    b2 = (1.0 - a2) * i

    ir1_k, ir2_k = 0.0, 0.0
    ir1_out, ir2_out = [0.0], [0.0]
    for a1k, b1k, a2k, b2k in zip(
        a1[:-1].tolist(), b1[:-1].tolist(), a2[:-1].tolist(), b2[:-1].tolist()
    ):
        ir1_k = a1k * ir1_k + b1k
        ir2_k = a2k * ir2_k + b2k
        ir1_out.append(ir1_k)
        ir2_out.append(ir2_k)

    ir1 = np.asarray(ir1_out, dtype=np.float64)
    ir2 = np.asarray(ir2_out, dtype=np.float64)
    return ocv - r0 * i - r1 * ir1 - r2 * ir2


def print_summary_table(data: dict, val_cycles: tuple[str, ...] = ("US06", "HWFET", "UDDS")) -> None:
    header = (
        f"{'Temp':<8} {'Model':<6} {'R0[mOhm]':>9} {'R1[mOhm]':>9} {'R2[mOhm]':>9} "
        f"{'M[mV]':>7} {'Train(LA92)':>12}"
    )
    for vc in val_cycles:
        header += f" {'Val(' + vc + ')':>10}"
    print(header)
    print("-" * len(header))

    for temp_key, models in data.items():
        for model_name, entry in models.items():
            p = entry["params"]
            r1 = p["R_rc"][0] * 1e3 if len(p["R_rc"]) >= 1 else 0.0
            r2 = p["R_rc"][1] * 1e3 if len(p["R_rc"]) >= 2 else 0.0
            row = (
                f"{temp_key:<8} {model_name:<6} {p['R0']*1e3:>9.2f} "
                f"{r1:>9.2f} {r2:>9.2f} {p['M']*1e3:>7.2f} {entry['train_rmse_mv']:>9.2f} mV"
            )
            for vc in val_cycles:
                vm = entry["val_metrics"].get(vc)
                row += f" {vm['rmse_mv']:>7.2f} mV" if vm else f" {'--':>10}"
            print(row)
        print("-" * len(header))


def run_self_heating_ablation(
    data: dict,
    ocv_model: OCVModel,
    raw_root: Path = Path("data/raw/lghg2"),
    cycle_name: str = "US06",
    dt: float = 1.0,
) -> None:
    lut = Arrhenius2RCLUT(data, model_name="2-RC")
    print(f"\nSelf-Heating Ablation on Unseen {cycle_name} (2-RC Isothermal vs. Live T(t) LUT):")
    print(f"{'Temp':<8} {'T_start':>8} {'T_peak':>8} {'Iso RMSE':>11} {'T(t) RMSE':>11} {'Delta':>10}")
    print("-" * 62)

    for temp_key, models in data.items():
        t_nom = parse_folder_temp(temp_key)
        cpath = find_cycle_file(raw_root / temp_key, cycle_name)
        if t_nom is None or cpath is None:
            continue

        ocv_curve, _, _ = ocv_model.get_local_curve(t_nom)
        params = ESCParams(**models["2-RC"]["params"])
        df = resample_uniform(load_test_file(cpath), dt=dt)
        i = df["current_a"].to_numpy()
        v = df["voltage_v"].to_numpy()
        temp_c = df["temp_c"].to_numpy()
        z0 = estimate_initial_soc(v, i, ocv_model.z_grid, ocv_curve)

        v_iso, _ = simulate_esc(i, dt, params, ocv_model.z_grid, ocv_curve, z0=z0)
        v_t = simulate_2rc_temp_aware(
            i, temp_c, dt, params.q_ah, params.eta, lut, ocv_model.z_grid, ocv_curve, z0=z0
        )

        rmse_iso = score_cycle(v, v_iso)["rmse_mv"]
        rmse_t = score_cycle(v, v_t)["rmse_mv"]
        delta = rmse_t - rmse_iso
        print(
            f"{temp_key:<8} {temp_c[0]:>7.1f}C {np.nanmax(temp_c):>7.1f}C "
            f"{rmse_iso:>8.2f} mV {rmse_t:>8.2f} mV {delta:>+7.2f} mV"
        )


def plot_benchmark_figures(
    data: dict,
    out_dir: Path = Path("results/figures"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_keys = list(data.keys())
    temps_meas = [data[tk]["2-RC"]["params"]["temp_meas_c"] for tk in temp_keys]
    model_names = ["0-RC", "1-RC", "2-RC", "ESC-1", "ESC-2"]

    # 1) Model complexity ladder across temperatures (Train LA92 + Val US06 + Val UDDS)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    panels = [("LA92 (Train)", None), ("US06 (Unseen)", "US06"), ("UDDS (Unseen)", "UDDS")]

    for ax, (title, vc) in zip(axes, panels):
        for mname in model_names:
            vals = []
            xs = []
            for tk, tm in zip(temp_keys, temps_meas):
                entry = data[tk][mname]
                if vc is None:
                    xs.append(tm)
                    vals.append(entry["train_rmse_mv"])
                elif vc in entry["val_metrics"]:
                    xs.append(tm)
                    vals.append(entry["val_metrics"][vc]["rmse_mv"])
            ax.plot(xs, vals, marker="o", lw=1.6, label=mname)
        ax.set_title(f"LG HG2 (NMC) — {title}")
        ax.set_xlabel("Measured Temperature [°C]")
        ax.set_ylabel("Terminal Voltage RMSE [mV]")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.savefig(out_dir / "lghg2_model_ladder.png", dpi=180)
    plt.close(fig)

    # 2) Arrhenius resistance scaling (2-RC)
    t_k = np.asarray(temps_meas) + 273.15
    inv_t = 1000.0 / t_k
    r0_mo = np.array([data[tk]["2-RC"]["params"]["R0"] * 1e3 for tk in temp_keys])
    r1_mo = np.array([data[tk]["2-RC"]["params"]["R_rc"][0] * 1e3 for tk in temp_keys])
    r2_mo = np.array([data[tk]["2-RC"]["params"]["R_rc"][1] * 1e3 for tk in temp_keys])
    rtot_mo = r0_mo + r1_mo + r2_mo

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)

    axes[0].semilogy(temps_meas, r0_mo, "o-", label="R0 (Ohmic)")
    axes[0].semilogy(temps_meas, r1_mo, "s-", label="R1 (Fast RC)")
    axes[0].semilogy(temps_meas, r2_mo, "^-", label="R2 (Slow RC)")
    axes[0].semilogy(temps_meas, rtot_mo, "k--", lw=1.8, label="R_total = R0+R1+R2")
    axes[0].set_title("2-RC Resistances vs. Temperature")
    axes[0].set_xlabel("Measured Temperature [°C]")
    axes[0].set_ylabel("Resistance [mΩ] (log scale)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    # Arrhenius plot: ln(R) vs 1000/T [K^-1] with linear fit -> activation energy Ea [kJ/mol]
    R_gas = 8.314462618e-3  # kJ / (mol * K)
    slope_0, intercept_0 = np.polyfit(inv_t, np.log(r0_mo), 1)
    ea_r0 = slope_0 * 1000.0 * R_gas
    slope_t, intercept_t = np.polyfit(inv_t, np.log(rtot_mo), 1)
    ea_rtot = slope_t * 1000.0 * R_gas

    axes[1].plot(inv_t, np.log(r0_mo), "o", label=f"ln(R0)  (Ea = {ea_r0:.1f} kJ/mol)")
    axes[1].plot(inv_t, slope_0 * inv_t + intercept_0, "-", alpha=0.7)
    axes[1].plot(inv_t, np.log(rtot_mo), "s", label=f"ln(R_tot) (Ea = {ea_rtot:.1f} kJ/mol)")
    axes[1].plot(inv_t, slope_t * inv_t + intercept_t, "--", alpha=0.7)
    axes[1].set_title("Arrhenius Scaling: ln(R) vs. 1000 / T")
    axes[1].set_xlabel("1000 / T  [K⁻¹]")
    axes[1].set_ylabel("ln(R [mΩ])")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.savefig(out_dir / "lghg2_arrhenius_params.png", dpi=180)
    plt.close(fig)
    print(f"\nSaved benchmark figures to: {out_dir}")


def main() -> None:
    params_path = Path("results/models/lghg2_esc_params.json")
    ocv_model = OCVModel("results/models/lghg2_ocv.npz")
    with params_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print_summary_table(data)
    run_self_heating_ablation(data, ocv_model)
    plot_benchmark_figures(data)


if __name__ == "__main__":
    main()