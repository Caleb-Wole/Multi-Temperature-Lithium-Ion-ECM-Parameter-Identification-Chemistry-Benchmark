from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat


def _parse_time_series(series: pd.Series) -> np.ndarray:
    """Convert numeric seconds or Digatron 'HH:MM:SS.fff' strings to float seconds."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        t = numeric.to_numpy(dtype=np.float64)
        return t - t[0]

    # Parse strings like '0:01:23.450' or '12:34:56'
    td = pd.to_timedelta(series.astype(str).str.strip(), errors="coerce")
    if td.isna().any():
        # Fallback: parse actual wall-clock timestamps if Prog Time isn't timedelta
        dt_vals = pd.to_datetime(series, errors="raise")
        t = (dt_vals - dt_vals.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float64)
        return t
    t = td.dt.total_seconds().to_numpy(dtype=np.float64)
    return t - t[0]


def _pick_key(mapping: dict, candidates: tuple[str, ...]) -> str | None:
    lower_map = {k.lower(): k for k in mapping.keys()}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def load_kollmeyer_mat(path: str | Path, flip_current_sign: bool = True) -> pd.DataFrame:
    """Load a Kollmeyer LG HG2 .mat file (expects 'meas' struct)."""
    mat = loadmat(path, simplify_cells=True)
    meas = mat["meas"] if "meas" in mat else mat

    t_key = _pick_key(meas, ("Time", "time_s", "t"))
    v_key = _pick_key(meas, ("Voltage", "V", "voltage_v"))
    i_key = _pick_key(meas, ("Current", "I", "current_a"))
    temp_key = _pick_key(meas, ("Battery_Temp_degC", "Temperature", "Temp", "T"))
    ah_key = _pick_key(meas, ("Ah", "Capacity"))

    if not all([t_key, v_key, i_key]):
        raise KeyError(f"Missing core channels in {path}. Found keys: {list(meas.keys())}")

    t = np.asarray(meas[t_key], dtype=np.float64).ravel()
    v = np.asarray(meas[v_key], dtype=np.float64).ravel()
    i = np.asarray(meas[i_key], dtype=np.float64).ravel()
    if flip_current_sign:
        i = -i  # Plett ESC convention: discharge > 0, charge < 0

    temp = (
        np.asarray(meas[temp_key], dtype=np.float64).ravel()
        if temp_key
        else np.full_like(t, np.nan)
    )
    ah = (
        np.asarray(meas[ah_key], dtype=np.float64).ravel()
        if ah_key
        else np.full_like(t, np.nan)
    )

    df = pd.DataFrame(
        {
            "time_s": t - t[0],
            "current_a": i,
            "voltage_v": v,
            "temp_c": temp,
            "ah_raw": ah,
        }
    )
    return df.dropna(subset=["time_s", "current_a", "voltage_v"]).reset_index(drop=True)


def load_digatron_csv(path: str | Path, flip_current_sign: bool = True) -> pd.DataFrame:
    """Load a raw Digatron .csv export, auto-detecting the header and units row."""
    path = Path(path)
    header_idx = None
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if "Voltage" in line and "Current" in line:
                header_idx = idx
                break

    if header_idx is None:
        raise ValueError(f"Could not locate Voltage/Current header row in {path}")

    raw = pd.read_csv(path, skiprows=header_idx, low_memory=False)
    raw.columns = [c.strip() for c in raw.columns]

    # Drop the Digatron units row (e.g., 'V', 'A', 'degC') right below the header
    v_col = _pick_key(raw.to_dict("series"), ("Voltage", "Volt"))
    i_col = _pick_key(raw.to_dict("series"), ("Current", "Curr"))
    first_v = pd.to_numeric(raw[v_col].iloc[0], errors="coerce")
    if pd.isna(first_v):
        raw = raw.iloc[1:].reset_index(drop=True)

    t_col = _pick_key(raw.to_dict("series"), ("Prog Time", "Time", "Time Stamp"))
    temp_col = _pick_key(raw.to_dict("series"), ("Temperature", "Battery_Temp_degC", "Temp"))
    ah_col = _pick_key(raw.to_dict("series"), ("Capacity", "Ah"))

    t = _parse_time_series(raw[t_col])
    v = pd.to_numeric(raw[v_col], errors="coerce").to_numpy(dtype=np.float64)
    i = pd.to_numeric(raw[i_col], errors="coerce").to_numpy(dtype=np.float64)
    if flip_current_sign:
        i = -i

    temp = (
        pd.to_numeric(raw[temp_col], errors="coerce").to_numpy(dtype=np.float64)
        if temp_col
        else np.full_like(t, np.nan)
    )
    ah = (
        pd.to_numeric(raw[ah_col], errors="coerce").to_numpy(dtype=np.float64)
        if ah_col
        else np.full_like(t, np.nan)
    )

    df = pd.DataFrame(
        {
            "time_s": t,
            "current_a": i,
            "voltage_v": v,
            "temp_c": temp,
            "ah_raw": ah,
        }
    )
    return df.dropna(subset=["time_s", "current_a", "voltage_v"]).reset_index(drop=True)


def load_test_file(path: str | Path, flip_current_sign: bool = True) -> pd.DataFrame:
    """Unified entry point for both .mat and .csv files."""
    path = Path(path)
    if path.suffix.lower() == ".mat":
        return load_kollmeyer_mat(path, flip_current_sign=flip_current_sign)
    if path.suffix.lower() == ".csv":
        return load_digatron_csv(path, flip_current_sign=flip_current_sign)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return load_calce_arbin(path, flip_current_sign=flip_current_sign)
    raise ValueError(f"Unsupported file format: {path.suffix}")


def resample_uniform(df: pd.DataFrame, dt: float = 1.0) -> pd.DataFrame:
    """Deduplicate timestamps and linearly interpolate onto a uniform grid (for dynamic ID)."""
    clean = df.groupby("time_s", as_index=False).mean(numeric_only=True).sort_values("time_s")
    t_old = clean["time_s"].to_numpy()
    t_new = np.arange(t_old[0], t_old[-1], dt)

    out = {"time_s": t_new}
    for col in ("current_a", "voltage_v", "temp_c", "ah_raw"):
        if col in clean.columns:
            out[col] = np.interp(t_new, t_old, clean[col].to_numpy())
    return pd.DataFrame(out)


def load_calce_arbin(path: str | Path, flip_current_sign: bool = True) -> pd.DataFrame:
    """Load a CALCE A123 Arbin .xlsx workbook (concatenating all Channel_* sheets)."""
    path = Path(path)
    with pd.ExcelFile(path, engine="openpyxl") as xl:
        sheets = [s for s in xl.sheet_names if s.lower().startswith("channel")]
        if not sheets:
            sheets = [xl.sheet_names[-1]]
        frames = [pd.read_excel(xl, sheet_name=sh) for sh in sheets]

    raw = pd.concat(frames, ignore_index=True)
    raw.columns = [str(c).strip() for c in raw.columns]

    t_col = _pick_key(raw.to_dict("series"), ("Test_Time(s)", "Test_Time", "Time"))
    v_col = _pick_key(raw.to_dict("series"), ("Voltage(V)", "Voltage"))
    i_col = _pick_key(raw.to_dict("series"), ("Current(A)", "Current"))
    step_col = _pick_key(raw.to_dict("series"), ("Step_Index", "Step"))
    temp_col = next((c for c in raw.columns if "temp" in c.lower()), None)
    dis_ah_col = _pick_key(raw.to_dict("series"), ("Discharge_Capacity(Ah)",))
    chg_ah_col = _pick_key(raw.to_dict("series"), ("Charge_Capacity(Ah)",))

    if not all([t_col, v_col, i_col]):
        raise KeyError(f"Missing core Arbin columns in {path}. Found: {list(raw.columns)}")

    t = pd.to_numeric(raw[t_col], errors="coerce").to_numpy(dtype=np.float64)
    v = pd.to_numeric(raw[v_col], errors="coerce").to_numpy(dtype=np.float64)
    i = pd.to_numeric(raw[i_col], errors="coerce").to_numpy(dtype=np.float64)
    if flip_current_sign:
        i = -i  # Plett ESC convention: discharge > 0, charge < 0

    temp = (
        pd.to_numeric(raw[temp_col], errors="coerce").to_numpy(dtype=np.float64)
        if temp_col
        else np.full_like(t, np.nan)
    )
    if dis_ah_col and chg_ah_col:
        ah = (
            pd.to_numeric(raw[chg_ah_col], errors="coerce").to_numpy(dtype=np.float64)
            - pd.to_numeric(raw[dis_ah_col], errors="coerce").to_numpy(dtype=np.float64)
        )
    else:
        ah = np.full_like(t, np.nan)

    step = (
        pd.to_numeric(raw[step_col], errors="coerce").fillna(-1).astype(int).to_numpy()
        if step_col
        else np.full(len(t), -1, dtype=int)
    )

    df = pd.DataFrame(
        {
            "time_s": t,
            "current_a": i,
            "voltage_v": v,
            "temp_c": temp,
            "ah_raw": ah,
            "step_index": step,
        }
    )
    df = df.dropna(subset=["time_s", "current_a", "voltage_v"]).sort_values("time_s").reset_index(drop=True)
    df["time_s"] = df["time_s"] - df["time_s"].iloc[0]
    return df
