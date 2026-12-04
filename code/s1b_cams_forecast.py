"""
S1b - archived CAMS day-ahead forecasts on the target's station box.

Main series: forecasts started at 12 UTC and valid 24 hours later, at 12 UTC on
the target day, the same hour as the reanalysis field and close to the MODIS
overpasses. They were issued the day before the target day, so they are true
day-ahead forecasts.

Sensitivity series: forecasts started at 00 UTC and valid 24 hours later, at
00 UTC (night) on the target day. Used only for a threshold-free check (AUC),
because they were downloaded for the test years only.

Both are cut to the station box used for the target (33-37.5 N, 41-46 E) and
averaged over it.

Source: CAMS global atmospheric composition forecasts, Atmosphere Data Store,
doi:10.24381/04a0b097. Files from
datasets/6_cams_forecast/download_cams_day_ahead_forecast.py.

Writes results/s1b_cams_forecast.csv and results/s1b_report.txt.
Other stages read the series through load_forecast().
"""

import glob
import os

import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.environ.get(
    "ICIEAHS_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
DATA_ROOT = os.environ.get("ICIEAHS_DATA", ROOT)
FC_DIR = os.path.join(DATA_ROOT, "datasets", "6_cams_forecast")
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "s1b_cams_forecast.csv")

# identical to TARGET_LAT / TARGET_LON in s1_build_daily.py
TARGET_LAT = (33.0, 37.5)
TARGET_LON = (41.0, 46.0)

SERIES = {
    # column prefix: file pattern
    "cams_fc": "cams_fc_12z_24_*.nc",
    "cams_fc00": "cams_fc_24_*.nc",
}

LINES = []


def say(text=""):
    print(text)
    LINES.append(str(text))


def read_month(path):
    with xr.open_dataset(path) as ds:
        lat, lon = ds["latitude"].values, ds["longitude"].values
        lon = np.where(lon > 180, lon - 360, lon)
        ilat = np.where((lat >= TARGET_LAT[0]) & (lat <= TARGET_LAT[1]))[0]
        ilon = np.where((lon >= TARGET_LON[0]) & (lon <= TARGET_LON[1]))[0]
        box = ds.isel(latitude=ilat, longitude=ilon)
        valid = pd.DatetimeIndex(np.asarray(box["valid_time"].values).ravel())
        out = pd.DataFrame(index=valid.normalize())
        for var in ("aod550", "duaod550"):
            field = box[var].isel(forecast_period=0)
            out[var] = field.mean(dim=["latitude", "longitude"]).values
        cells = (len(ilat), len(ilon))
        hours = sorted(set(valid.hour))
    return out, cells, hours


def build():
    frames = []
    for prefix, pattern in SERIES.items():
        files = sorted(glob.glob(os.path.join(FC_DIR, pattern)))
        say(f"{prefix}: {len(files)} monthly files")
        if not files:
            continue
        parts, cells, hours = [], None, set()
        for path in files:
            part, cells, h = read_month(path)
            parts.append(part)
            hours.update(h)
        df = pd.concat(parts).sort_index()
        df = df[~df.index.duplicated(keep="first")]
        df.columns = [f"{prefix}_{c}" for c in df.columns]
        say(f"  grid cells in box: {cells[0]} lat x {cells[1]} lon; valid hour(s) UTC: {sorted(hours)}")
        say(f"  valid dates {df.index.min().date()} to {df.index.max().date()}, {len(df)} days")
        for year, n in df.groupby(df.index.year).size().items():
            say(f"    {year}: {n} days")
        frames.append(df)
    return pd.concat(frames, axis=1) if frames else pd.DataFrame()


def load_forecast():
    """Daily forecast series indexed by valid date (empty frame if absent)."""
    if not os.path.exists(OUT):
        return pd.DataFrame(columns=["cams_fc_aod550", "cams_fc_duaod550"])
    return pd.read_csv(OUT, parse_dates=["date"]).set_index("date")


def main():
    say("=" * 70)
    say("S1b CAMS DAY-AHEAD FORECASTS")
    say("=" * 70)
    say()
    os.makedirs(RESULTS, exist_ok=True)
    df = build()
    df.to_csv(OUT, index_label="date", float_format="%.6f")
    say()
    say(f"wrote {OUT}")
    with open(os.path.join(RESULTS, "s1b_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
