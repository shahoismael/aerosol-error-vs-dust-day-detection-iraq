"""
S17 - is the CAMS forecast's large RMSE a bias, or a lack of skill?

RMSE penalises a constant offset, while the event thresholds of S5 absorb it.
This stage splits the test error of each forecast into bias and the remainder,
reports the correlation with MODIS, and recalibrates both CAMS products with a
straight line fitted on the validation years only (2018-2020), then scores the
recalibrated series on the same test days as Table 2.

Writes results/s17_bias_decomposition.csv and results/s17_report.txt.
"""

import os

import numpy as np
import pandas as pd

from s16_forecast_ranking_tests import build_frame
from s8_paired_tests import RESULTS, VAL, TEST

LINES = []


def say(text=""):
    print(text)
    LINES.append(str(text))


COLS = {"cams_reanalysis": "cams_aod550_mean", "cams_forecast": "cams_forecast",
        "gradient_boosting": "meteo_only__gradient_boosting",
        "random_forest": "meteo_only__random_forest", "ridge": "meteo_only__ridge",
        "climatology": "climatology", "persistence": "persistence"}
TABLE2 = ["aod550", "cams_aod550_mean", "persistence", "climatology", "cams_forecast",
          "meteo_only__ridge", "meteo_only__random_forest", "meteo_only__gradient_boosting",
          "plus_reanalysis__ridge", "plus_reanalysis__random_forest",
          "plus_reanalysis__gradient_boosting"]


def scores(y, f):
    e = f - y
    sse, sst = np.sum(e ** 2), np.sum((y - y.mean()) ** 2)
    return {"RMSE": np.sqrt(np.mean(e ** 2)), "bias": e.mean(), "unbiased_RMSE": e.std(),
            "r": np.corrcoef(f, y)[0, 1], "r2": np.corrcoef(f, y)[0, 1] ** 2, "R2": 1 - sse / sst}


def main():
    frame = build_frame()
    test = frame[frame.index.year.isin(TEST)][TABLE2].dropna()
    val = frame[frame.index.year.isin(VAL)][["aod550", "cams_aod550_mean", "cams_forecast"]].dropna()
    y = test["aod550"].to_numpy()
    say("=" * 70)
    say("S17 BIAS DECOMPOSITION AND VALIDATION RECALIBRATION")
    say("=" * 70)
    say(f"test days {len(test)} (Table 2), validation days {len(val)}")
    say(f"  {'forecast':20} {'RMSE':>7} {'bias':>8} {'ub-RMSE':>8} {'r':>6} {'r^2':>6} {'R2':>7} {'recal RMSE':>11}")
    rows = []
    for k, c in COLS.items():
        s = scores(y, test[c].to_numpy())
        if c in ("cams_aod550_mean", "cams_forecast"):
            slope, icpt = np.polyfit(val[c].to_numpy(), val["aod550"].to_numpy(), 1)
            s["recal_RMSE"] = scores(y, icpt + slope * test[c].to_numpy())["RMSE"]
            s["recal_slope"], s["recal_intercept"] = slope, icpt
            v = scores(val["aod550"].to_numpy(), val[c].to_numpy())
            s["val_RMSE"], s["val_r"] = v["RMSE"], v["r"]
        rec = s.get("recal_RMSE", np.nan)
        say(f"  {k:20} {s['RMSE']:7.4f} {s['bias']:+8.4f} {s['unbiased_RMSE']:8.4f} {s['r']:6.3f} "
            f"{s['r2']:6.3f} {s['R2']:7.3f} {rec:11.4f}")
        rows.append({"forecast": k, **{kk: round(float(vv), 4) for kk, vv in s.items()}})
    say()
    for r in rows:
        if "val_RMSE" in r:
            say(f"  {r['forecast']:20} validation RMSE {r['val_RMSE']:.4f}, r {r['val_r']:.3f}; "
                f"recalibration {r['recal_intercept']:+.3f} + {r['recal_slope']:.2f} x")
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "s17_bias_decomposition.csv"), index=False)
    with open(os.path.join(RESULTS, "s17_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {os.path.join(RESULTS, 's17_bias_decomposition.csv')}")


if __name__ == "__main__":
    main()
