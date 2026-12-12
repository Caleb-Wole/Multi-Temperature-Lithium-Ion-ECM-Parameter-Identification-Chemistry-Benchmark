from pathlib import Path
import pandas as pd

calce_root = Path("data/raw/calce_a123")

print("=== Folder Inventory ===")
for folder in sorted(p for p in calce_root.iterdir() if p.is_dir()):
    files = sorted(f for f in folder.iterdir() if f.is_file())
    print(f"\n[{folder.name}] ({len(files)} files)")
    for f in files:
        print(f"  {f.name:<55} {f.stat().st_size / 1024:>8.1f} KB")

# Peek inside one OCV file and one dynamic file at 25°C
sample_folders = [calce_root / "OCV25-20120905", calce_root / "DST-US06-FUDS-25"]
for folder in sample_folders:
    excel_files = sorted(
        f for f in folder.iterdir() if f.suffix.lower() in (".xlsx", ".xls", ".csv")
    )
    if not excel_files:
        continue
    fpath = excel_files[0]
    print(f"\n=== Inspecting {folder.name}/{fpath.name} ===")
    if fpath.suffix.lower() == ".csv":
        df = pd.read_csv(fpath, nrows=5)
        print("CSV Columns:", list(df.columns))
        continue

    try:
        xl = pd.ExcelFile(fpath)
    except ImportError as e:
        print(f"Need extra Excel engine for {fpath.suffix}: {e}")
        continue

    print("Sheets:", xl.sheet_names)
    data_sheets = [s for s in xl.sheet_names if "channel" in s.lower()] or [xl.sheet_names[-1]]
    for sh in data_sheets:
        df = xl.parse(sh)
        print(f"  Sheet '{sh}': {len(df):,} rows | Columns: {list(df.columns)}")
        if "Step_Index" in df.columns:
            # Summarize each contiguous step block
            grp = (df["Step_Index"] != df["Step_Index"].shift()).cumsum()
            print("  Step sequence (first 15 blocks):")
            for _, g in list(df.groupby(grp))[:15]:
                t_col = next((c for c in df.columns if "test_time" in c.lower()), df.columns[0])
                i_col = next((c for c in df.columns if "current" in c.lower()), None)
                v_col = next((c for c in df.columns if "voltage" in c.lower()), None)
                dur_h = (g[t_col].iloc[-1] - g[t_col].iloc[0]) / 3600.0
                i_str = f"[{g[i_col].min():+.3f}, {g[i_col].max():+.3f}] A" if i_col else "--"
                v_str = f"{g[v_col].iloc[0]:.3f}->{g[v_col].iloc[-1]:.3f} V" if v_col else "--"
                print(
                    f"    Step {int(g['Step_Index'].iloc[0]):2d} | n={len(g):6d} | "
                    f"dur={dur_h:6.2f} h | I:{i_str} | V:{v_str}"
                )