from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
from scipy.signal import lfilter


@dataclass
class ESCParams:
    model_name: str
    temp_nom_c: float
    temp_meas_c: float
    q_ah: float
    eta: float
    R0: float
    R_rc: list[float]
    tau_rc: list[float]
    C_rc: list[float]
    gamma: float | None = None
    M: float = 0.0
    M0: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class OCVModel:
    """Loads lghg2_ocv.npz and supplies C0-continuous OCV(z) and local Q(T)."""

    def __init__(self, npz_path: str | Path) -> None:
        data = np.load(npz_path)
        self.z_grid = data["z_grid"]
        self.temps_c = data["temps_c"]
        self.temps_nom_c = data["temps_nom_c"]
        self.ocv_table = data["ocv_table"]
        self.q_full_ah = data["q_full_ah"]
        self.eta_ref = float(data["eta_ref"])
        self.ocv0 = data["ocv0"]
        self.ocv_rel = data["ocv_rel"]
        self.half_spread_v = data["half_spread_v"]

    def _temp_index(self, temp_nom_c: float) -> int:
        return int(np.argmin(np.abs(self.temps_nom_c - temp_nom_c)))

    def get_local_curve(self, temp_nom_c: float) -> tuple[np.ndarray, float, float]:
        """Return (ocv_curve[z_grid], q_full_ah, temp_meas_c) with NaN edges filled smoothly."""
        idx = self._temp_index(temp_nom_c)
        t_meas = float(self.temps_c[idx])
        q_ah = float(self.q_full_ah[idx])
        curve = self.ocv_table[idx].copy()

        valid = ~np.isnan(curve)
        first_v = int(np.flatnonzero(valid)[0])
        last_v = int(np.flatnonzero(valid)[-1])
        entropic = self.ocv0 + t_meas * self.ocv_rel

        if first_v > 0:
            curve[:first_v] = entropic[:first_v] + (curve[first_v] - entropic[first_v])
        if last_v < len(curve) - 1:
            curve[last_v + 1 :] = entropic[last_v + 1 :] + (curve[last_v] - entropic[last_v])

        return curve, q_ah, t_meas

    def get_hysteresis_cap(self, temp_nom_c: float) -> float:
        """Median C/20 half-spread across 30%–70% SOC as a physical upper bound for M [V]."""
        idx = self._temp_index(temp_nom_c)
        mid = (self.z_grid >= 0.30) & (self.z_grid <= 0.70)
        return float(np.nanmedian(self.half_spread_v[idx, mid]))


def estimate_initial_soc(
    v: np.ndarray,
    i: np.ndarray,
    z_grid: np.ndarray,
    ocv_curve: np.ndarray,
    i_rest_thresh: float = 0.05,
) -> float:
    """Invert OCV(z) if the test begins at rest; otherwise default to z0 = 1.0."""
    if abs(i[0]) <= i_rest_thresh:
        ocv_mono = np.maximum.accumulate(ocv_curve)
        return float(np.interp(v[0], ocv_mono, z_grid))
    return 1.0

def estimate_dynamic_capacity(
    v: np.ndarray,
    i: np.ndarray,
    dt: float,
    z_grid: np.ndarray,
    ocv_curve: np.ndarray,
    q_fallback_ah: float,
    i_rest_thresh: float = 0.05,
) -> tuple[float, float, float]:
    """Plett's endpoint-anchored capacity Q_dyn = dAh / (z0 - z_end) from rested endpoints."""
    ocv_mono = np.maximum.accumulate(ocv_curve)
    z0 = float(np.interp(v[0], ocv_mono, z_grid)) if abs(i[0]) <= i_rest_thresh else 1.0
    if abs(i[-1]) > i_rest_thresh:
        return q_fallback_ah, z0, np.nan

    z_end = float(np.interp(v[-1], ocv_mono, z_grid))
    d_ah = float(np.trapezoid(i, dx=dt) / 3600.0)
    dz = z0 - z_end
    if dz < 0.2 or d_ah <= 0.2:
        return q_fallback_ah, z0, z_end
    return float(d_ah / dz), z0, z_end


def compute_soc(
    i: np.ndarray,
    dt: float,
    q_ah: float,
    z0: float = 1.0,
    eta: float = 1.0,
) -> np.ndarray:
    """Causal discrete-time Coulomb counting: z[k+1] = z[k] - (eta*dt/Q)*i[k]."""
    eta_vec = np.where(i < 0.0, eta, 1.0)
    dz = -(eta_vec * i * dt) / (q_ah * 3600.0)
    z = np.empty_like(i, dtype=np.float64)
    z[0] = z0
    z[1:] = z0 + np.cumsum(dz[:-1])
    return np.clip(z, 0.0, 1.0)


def simulate_rc_current(i: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """First-order discrete RC branch current: i_R[k+1] = a*i_R[k] + (1-a)*i[k]."""
    alpha = float(np.exp(-dt / tau))
    return lfilter([0.0, 1.0 - alpha], [1.0, -alpha], i)


def simulate_hysteresis(
    i: np.ndarray,
    dt: float,
    q_ah: float,
    eta: float,
    gamma: float,
    h0: float = 1.0,
    s0: float = 1.0,
    eps: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dynamic hysteresis h[k] and instantaneous hysteresis s[k].
    Sign convention: i > 0 discharge (h, s -> -1); i < 0 charge (h, s -> +1).
    """
    n = len(i)
    q_as = q_ah * 3600.0
    eta_vec = np.where(i < 0.0, eta, 1.0)
    a_h = np.exp(-np.abs(eta_vec * i * gamma * dt / q_as))
    sgn_i = np.sign(i)
    b_h = -(1.0 - a_h) * sgn_i

    # Native Python float loop avoids NumPy scalar-indexing overhead
    hk = float(h0)
    h_out = [hk]
    for ak, bk in zip(a_h[:-1].tolist(), b_h[:-1].tolist()):
        hk = ak * hk + bk
        h_out.append(hk)
    h = np.asarray(h_out, dtype=np.float64)

    # Vectorized forward-fill for instantaneous hysteresis s[k]
    active = np.abs(i) > eps
    idx = np.where(active, np.arange(n), -1)
    last_idx = np.maximum.accumulate(idx)
    s = np.where(last_idx >= 0, -sgn_i[np.maximum(last_idx, 0)], s0)
    return h, s


def simulate_esc(
    i: np.ndarray,
    dt: float,
    params: ESCParams,
    z_grid: np.ndarray,
    ocv_curve: np.ndarray,
    z0: float = 1.0,
    h0: float = 1.0,
    s0: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-simulate terminal voltage v_hat[k] and SOC z[k] for any ESCParams."""
    z = compute_soc(i, dt, params.q_ah, z0=z0, eta=params.eta)
    ocv = np.interp(z, z_grid, ocv_curve)
    v_hat = ocv - params.R0 * i

    for r_j, tau_j in zip(params.R_rc, params.tau_rc):
        v_hat = v_hat - r_j * simulate_rc_current(i, dt, tau_j)

    if params.gamma is not None:
        h, s = simulate_hysteresis(
            i, dt, params.q_ah, params.eta, params.gamma, h0=h0, s0=s0
        )
        v_hat = v_hat + params.M * h + params.M0 * s

    return v_hat, z