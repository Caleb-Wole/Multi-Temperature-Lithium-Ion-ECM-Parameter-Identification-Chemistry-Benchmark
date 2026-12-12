from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution, lsq_linear, minimize

from src.data_loader import load_test_file, resample_uniform
from src.ecm_model import (
    ESCParams,
    OCVModel,
    compute_soc,
    estimate_dynamic_capacity,
    estimate_initial_soc,
    simulate_esc,
    simulate_hysteresis,
    simulate_rc_current,
)
from src.ocv_id import parse_folder_temp


MODEL_SPECS: list[tuple[str, int, bool]] = [
    ("0-RC", 0, False),
    ("1-RC", 1, False),
    ("2-RC", 2, False),
    ("ESC-1", 1, True),
    ("ESC-2", 2, True),
]


def find_cycle_file(
    folder: Path,
    cycle_name: str,
    min_ah: float = 0.5,
    min_peak_a: float = 1.0,
) -> Path | None:
    """Return the first non-empty drive-cycle file matching cycle_name."""
    candidates = sorted(folder.glob(f"*{cycle_name}*.mat")) + sorted(
        folder.glob(f"*{cycle_name}*.csv")
    )
    for path in candidates:
        df = load_test_file(path)
        t = df["time_s"].to_numpy()
        i = df["current_a"].to_numpy()
        d_ah = abs(float(np.trapezoid(i, t) / 3600.0))
        if d_ah >= min_ah and float(np.max(np.abs(i))) >= min_peak_a:
            return path
    return None


def build_design_matrix(
    i: np.ndarray,
    dt: float,
    q_ah: float,
    eta: float,
    taus: tuple[float, ...],
    gamma: float | None,
    h0: float = 1.0,
    s0: float = 1.0,
) -> np.ndarray:
    cols = [-i]
    for tau in taus:
        cols.append(-simulate_rc_current(i, dt, tau))
    if gamma is not None:
        h, s = simulate_hysteresis(i, dt, q_ah, eta, gamma, h0=h0, s0=s0)
        cols.extend([h, s])
    return np.column_stack(cols)


def solve_bounded_ls(
    Phi: np.ndarray,
    y: np.ndarray,
    y_norm_sq: float,
    lb: np.ndarray,
    ub: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Exact bounded least squares via thin-QR reduction + BVLS (~50x faster than full matrix)."""
    Q, R = np.linalg.qr(Phi, mode="reduced")
    c = Q.T @ y
    res = lsq_linear(R, c, bounds=(lb, ub), method="bvls")
    orth_sq = max(0.0, y_norm_sq - float(np.dot(c, c)))
    rmse = float(np.sqrt((orth_sq + 2.0 * res.cost) / len(y)))
    return res.x, rmse


def fit_single_model(
    model_name: str,
    n_rc: int,
    use_hysteresis: bool,
    i: np.ndarray,
    v: np.ndarray,
    ocv: np.ndarray,
    dt: float,
    temp_nom_c: float,
    temp_meas_c: float,
    q_ah: float,
    hyst_cap_v: float,
    eta: float = 1.0,
    h0: float = 1.0,
    s0: float = 1.0,
) -> tuple[ESCParams, float]:
    """Identify ESC parameters via Variable Projection (DE + Nelder-Mead + QR-BVLS)."""
    y = v - ocv
    y_norm_sq = float(np.dot(y, y))

    # Linear parameter bounds: [R0, R1..Rn, M, M0]
    n_lin = 1 + n_rc + (2 if use_hysteresis else 0)
    lb = np.zeros(n_lin, dtype=np.float64)
    ub = np.full(n_lin, np.inf, dtype=np.float64)
    if use_hysteresis:
        ub[1 + n_rc] = hyst_cap_v            # M <= C/20 mid-SOC half-spread
        ub[2 + n_rc] = 0.5 * hyst_cap_v      # M0 <= 0.5 * half-spread

    if n_rc == 0 and not use_hysteresis:
        Phi = build_design_matrix(i, dt, q_ah, eta, taus=(), gamma=None)
        theta, rmse_v = solve_bounded_ls(Phi, y, y_norm_sq, lb, ub)
        params = ESCParams(
            model_name=model_name,
            temp_nom_c=temp_nom_c,
            temp_meas_c=temp_meas_c,
            q_ah=q_ah,
            eta=eta,
            R0=float(theta[0]),
            R_rc=[],
            tau_rc=[],
            C_rc=[],
        )
        return params, rmse_v * 1e3

    bounds: list[tuple[float, float]] = []
    if n_rc >= 1:
        bounds.append((np.log10(1.0), np.log10(30.0)))       # fast RC time constant [s]
    if n_rc >= 2:
        bounds.append((np.log10(30.0), np.log10(300.0)))     # slow diffusion constant [s]
    if use_hysteresis:
        bounds.append((np.log10(1.0), np.log10(300.0)))      # hysteresis decay gamma [-]

    def unpack(x: np.ndarray) -> tuple[tuple[float, ...], float | None]:
        taus = tuple(float(10.0 ** val) for val in x[:n_rc])
        gamma = float(10.0 ** x[n_rc]) if use_hysteresis else None
        return taus, gamma

    def objective(x: np.ndarray) -> float:
        taus, gamma = unpack(x)
        Phi = build_design_matrix(i, dt, q_ah, eta, taus, gamma, h0=h0, s0=s0)
        _, rmse_v = solve_bounded_ls(Phi, y, y_norm_sq, lb, ub)
        return rmse_v

    res_de = differential_evolution(
        objective,
        bounds=bounds,
        seed=42,
        popsize=10,
        maxiter=45,
        tol=1e-4,
        polish=False,
    )
    res_opt = minimize(
        objective,
        res_de.x,
        method="Nelder-Mead",
        bounds=bounds,
        options={"xatol": 1e-4, "fatol": 1e-6},
    )

    taus, gamma = unpack(res_opt.x)
    Phi = build_design_matrix(i, dt, q_ah, eta, taus, gamma, h0=h0, s0=s0)
    theta, rmse_v = solve_bounded_ls(Phi, y, y_norm_sq, lb, ub)

    r_rc = [float(r) for r in theta[1 : 1 + n_rc]]
    c_rc = [float(t / r) if r > 1e-9 else float("inf") for t, r in zip(taus, r_rc)]
    m_val = float(theta[1 + n_rc]) if use_hysteresis else 0.0
    m0_val = float(theta[2 + n_rc]) if use_hysteresis else 0.0

    params = ESCParams(
        model_name=model_name,
        temp_nom_c=temp_nom_c,
        temp_meas_c=temp_meas_c,
        q_ah=q_ah,
        eta=eta,
        R0=float(theta[0]),
        R_rc=r_rc,
        tau_rc=list(taus),
        C_rc=c_rc,
        gamma=gamma,
        M=m_val,
        M0=m0_val,
    )
    return params, rmse_v * 1e3


def score_cycle(v_true: np.ndarray, v_hat: np.ndarray) -> dict[str, float]:
    err_mv = (v_true - v_hat) * 1e3
    return {
        "rmse_mv": float(np.sqrt(np.mean(err_mv**2))),
        "mae_mv": float(np.mean(np.abs(err_mv))),
        "p99_mv": float(np.percentile(np.abs(err_mv), 99)),
        "max_mv": float(np.max(np.abs(err_mv))),
    }


def run_lghg2_identification(
    raw_root=Path("data/raw/lghg2"),
    ocv_npz: Path = Path("results/models/lghg2_ocv.npz"),
    out_json: Path = Path("results/models/lghg2_esc_params.json"),
    train_cycle: str = "LA92",
    val_cycles: tuple[str, ...] = ("US06", "HWFET", "UDDS"),
    dt: float = 1.0,
) -> None:
    ocv_model = OCVModel(ocv_npz)

    folders = sorted(
        [
            (parse_folder_temp(p.name), p)
            for p in raw_root.iterdir()
            if p.is_dir() and parse_folder_temp(p.name) is not None
        ],
        key=lambda x: x[0],
    )

    all_results: dict[str, dict] = {}

    header = (
        f"{'Temp':<8} {'Model':<6} {'R0[mOhm]':>9} {'R1[mOhm]':>9} {'R2[mOhm]':>9} "
        f"{'M[mV]':>7} {'Train(' + train_cycle + ')':>12}"
    )
    for vc in val_cycles:
        header += f" {'Val(' + vc + ')':>10}"
    print(header)
    print("-" * len(header))

    for t_nom, folder in folders:
        train_path = find_cycle_file(folder, train_cycle)
        if train_path is None:
            print(f"{folder.name:<8} (skipped: no valid {train_cycle} file)")
            continue

        ocv_curve, q_ocv_ah, t_meas = ocv_model.get_local_curve(t_nom)
        hyst_cap_v = ocv_model.get_hysteresis_cap(t_nom)

        df_tr = resample_uniform(load_test_file(train_path), dt=dt)
        i_tr = df_tr["current_a"].to_numpy()
        v_tr = df_tr["voltage_v"].to_numpy()

        q_dyn_ah, z0_tr, z_end_tr = estimate_dynamic_capacity(
            v_tr, i_tr, dt, ocv_model.z_grid, ocv_curve, q_fallback_ah=q_ocv_ah
        )
        print(
            f"[{folder.name}] Q_ocv={q_ocv_ah:.3f} Ah -> Q_dyn({train_cycle})={q_dyn_ah:.3f} Ah "
            f"(z: {z0_tr*100:.1f}%->{z_end_tr*100:.1f}%, hyst_cap={hyst_cap_v*1e3:.1f} mV)"
        )

        z_tr = compute_soc(i_tr, dt, q_dyn_ah, z0=z0_tr, eta=ocv_model.eta_ref)
        ocv_tr = np.interp(z_tr, ocv_model.z_grid, ocv_curve)

        val_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for vc in val_cycles:
            vpath = find_cycle_file(folder, vc)
            if vpath is not None:
                df_v = resample_uniform(load_test_file(vpath), dt=dt)
                iv = df_v["current_a"].to_numpy()
                vv = df_v["voltage_v"].to_numpy()
                z0_v = estimate_initial_soc(vv, iv, ocv_model.z_grid, ocv_curve)
                val_data[vc] = (iv, vv, z0_v)

        all_results[folder.name] = {}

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
                temp_meas_c=t_meas,
                q_ah=q_dyn_ah,
                hyst_cap_v=hyst_cap_v,
                eta=ocv_model.eta_ref,
            )

            val_metrics: dict[str, dict[str, float]] = {}
            for vc, (iv, vv, z0_v) in val_data.items():
                v_hat, _ = simulate_esc(iv, dt, params, ocv_model.z_grid, ocv_curve, z0=z0_v)
                val_metrics[vc] = score_cycle(vv, v_hat)

            all_results[folder.name][model_name] = {
                "params": params.to_dict(),
                "train_cycle": train_cycle,
                "train_rmse_mv": train_rmse,
                "val_metrics": val_metrics,
            }

            r1_mo = params.R_rc[0] * 1e3 if len(params.R_rc) >= 1 else 0.0
            r2_mo = params.R_rc[1] * 1e3 if len(params.R_rc) >= 2 else 0.0
            row = (
                f"{folder.name:<8} {model_name:<6} {params.R0*1e3:>9.2f} "
                f"{r1_mo:>9.2f} {r2_mo:>9.2f} {params.M*1e3:>7.2f} {train_rmse:>9.2f} mV"
            )
            for vc in val_cycles:
                if vc in val_metrics:
                    row += f" {val_metrics[vc]['rmse_mv']:>7.2f} mV"
                else:
                    row += f" {'--':>10}"
            print(row)
        print("-" * len(header))

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved identified parameters and benchmark metrics to: {out_json}")


if __name__ == "__main__":
    run_lghg2_identification()