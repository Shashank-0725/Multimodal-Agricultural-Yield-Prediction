# src/build_cache.py

import os, glob, h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

# -------- CONFIG --------
ROOT = "data/raw/CropNet"
CACHE_DIR = "data/processed"
os.makedirs(CACHE_DIR, exist_ok=True)

STATE = "IA"   # CHANGE: IA / IL / OH / IN / SC
STATE_FIPS = {
    "IA":"19","IL":"17","IN":"18","SC":"45","OH":"39","MN":"27","WI":"55"
}

YEARS = [2017,2018,2019,2020,2021,2022]
CROP = "Corn"
PREFIX = STATE_FIPS[STATE]

def compute_vari(rgb):
    r = rgb[...,0].astype(np.float32)
    g = rgb[...,1].astype(np.float32)
    b = rgb[...,2].astype(np.float32)
    return (g - r) / (g + r - b + 1e-6)

print(f"Loading weather for {STATE}")
weather_rows = []

for y in YEARS:
    year_dir = f"{ROOT}/WRF-HRRR Computed Dataset/data/{y}"
    if not os.path.isdir(year_dir):
        continue

    for sub in os.listdir(year_dir):
        sub_dir = os.path.join(year_dir, sub)
        if not os.path.isdir(sub_dir):
            continue

        if STATE not in sub:
            continue

        for f in glob.glob(sub_dir + "/*.csv"):
            try:
                df = pd.read_csv(f)
                df["year"] = y
                weather_rows.append(df)
            except:
                pass

weather = pd.concat(weather_rows, ignore_index=True)

fips_col = [c for c in weather.columns if "fips" in c.lower()][0]
weather[fips_col] = weather[fips_col].astype(int).astype(str).str.zfill(5)

if "month" in weather.columns:
    weather = weather[weather["month"].between(5,9)]

num_cols = [
    c for c in weather.select_dtypes(np.number).columns
    if c not in ["year","month"]
]

weather_agg = (
    weather.groupby([fips_col,"year"])[num_cols]
    .mean()
    .reset_index()
)

print("Loading yield")
yield_map = {}

for y in YEARS:
    f = f"{ROOT}/USDA Crop Dataset/data/{CROP}/{y}/USDA_{CROP}_County_{y}.csv"
    if not os.path.exists(f):
        continue

    df = pd.read_csv(f)
    cols = df.columns.str.lower()

    if "fips" in cols:
        fcol = df.columns[cols=="fips"][0]
        df["fips5"] = df[fcol].astype(int).astype(str).str.zfill(5)
    else:
        s = df.columns[cols=="state_ansi"][0]
        c = df.columns[cols=="county_ansi"][0]
        df["fips5"] = (
            df[s].astype(int).astype(str).str.zfill(2) +
            df[c].astype(int).astype(str).str.zfill(3)
        )

    ycol = [c for c in df.columns if "yield" in c.lower() or "value" in c.lower()][0]

    for _, r in df.iterrows():
        if r["fips5"].startswith(PREFIX):
            yield_map[(r["fips5"], y)] = float(r[ycol])

print("Computing VARI")
vari_map = {}

for y in YEARS:
    sdir = f"{ROOT}/Sentinel-2 Imagery/data/AG/{y}/{STATE}"
    if not os.path.isdir(sdir):
        continue

    for h5f in tqdm(glob.glob(sdir+"/*.h5"), desc=f"{STATE}-{y}", leave=False):
        with h5py.File(h5f,"r") as h5:
            for fips in h5.keys():
                if not fips.startswith(PREFIX):
                    continue

                vals = []
                for d in h5[fips].keys():
                    arr = h5[fips][d]["data"][:].astype(np.float32) / 255.0
                    vals.append(np.nanmean(compute_vari(arr)))

                if len(vals) >= 3:
                    vari_map[(fips, y)] = float(np.nanmean(vals))

rows = []

for _, r in weather_agg.iterrows():
    key = (r[fips_col], int(r["year"]))
    if key not in yield_map or key not in vari_map:
        continue

    row = {
        "fips": r[fips_col],
        "state": PREFIX,
        "year": int(r["year"]),
        "yield": yield_map[key],
        "VARI": vari_map[key],
    }
    for c in num_cols:
        row[c] = r[c]

    rows.append(row)

df_state = pd.DataFrame(rows)

out_path = f"{CACHE_DIR}/base_{STATE}.parquet"
df_state.to_parquet(out_path)

print(f"Cached {STATE} → {out_path}")
print("Final shape:", df_state.shape)