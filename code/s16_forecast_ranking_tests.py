"""
S16 - paired tests among the genuine forecasts, on both scores.

S8 tests the models against the CAMS products on event skill. This stage adds
the comparisons that the ranking claim rests on:
  1. event skill (HSS): CAMS day-ahead forecast vs persistence and climatology,
     thresholds read from S5 (same validation-fixed thresholds as Table 3);
  2. continuous error (RMSE): CAMS day-ahead forecast vs persistence,
     climatology, the three meteorology-only models and the CAMS reanalysis,
     on the common test days of Table 2.
Both use the same 7-day moving-block bootstrap as S8, with Holm adjustment
inside each family. Own random seed, so no earlier result changes.

Writes results/s16_ranking_tests.csv and results/s16_report.txt.
"""

import os

import numpy as np
import pandas as pd

from s8_paired_tests import hss, paired_test, ROOT, RESULTS, TRAIN, TEST, SEED
from s1b_cams_forecast import load_forecast

LINES = []


def say(text=""):
    print(text)
    LINES.append(str(text))


def rmse(obs, pred):
    return float(np.sqrt(np.mean((pred - obs) ** 2)))


def holm(rows):
    rows = sorted(rows, key=lambda r: r["p"])
    running = 0.0
    for rank, r in enumerate(rows):
        running = max(running, min(1.0, (len(rows) - rank) * r["p"]))
        r["p_holm"] = round(running, 4)
    return rows


def build_frame():
    daily = pd.read_csv(os.path.join(RESULTS, "s1_daily.csv"), parse_dates=["date"]).set_index("date")
    dust = pd.read_csv(os.path.join(RESULTS, "s2_dust_daily.csv"), parse_dates=["date"]).set_index("date")
    preds = pd.read_csv(os.path.join(RESULTS, "s4_predictions.csv"), parse_dates=["date"]).set_index("date")
    frame = daily[["aod550", "cams_aod550_mean"]].copy()
    frame["persistence"] = daily["aod550"].shift(1)
    clim_src = daily[daily.index.year.isin(TRAIN)]
    clim = clim_src.groupby(clim_src.index.dayofyear)["aod550"].mean()
    clim = clim.reindex(range(1, 367)).interpolate().bfill().ffill()
    frame["climatology"] = frame.index.dayofyear.map(clim)
    for col in preds.columns:
        if col != "truth":
            frame[col] = preds[col]
    fc = load_forecast().reindex(frame.index)
    frame["cams_forecast"] = fc["cams_fc_aod550"]
    frame["event"] = dust["blowing_day"]
    return frame


def main():
    frame = build_frame()
    test_all = frame[frame.index.year.isin(TEST)]
    rows = []

    say("=" * 70)
    say("S16 PAIRED RANKING TESTS AMONG GENUINE FORECASTS")
    say("=" * 70)

    # ---- 1. event skill, thresholds from S5 -------------------------------
    s5 = pd.read_csv(os.path.join(RESULTS, "s5_event_scores.csv")).set_index("forecast")
    ev_cols = {"cams_forecast": "cams_forecast", "persistence": "persistence",
               "climatology": "climatology"}
    # same common days as Table 3: every forecast defined and a label present
    table3_cols = ["aod550", "cams_aod550_mean", "persistence", "climatology", "cams_forecast",
                   "meteo_only__ridge", "meteo_only__random_forest", "meteo_only__gradient_boosting",
                   "plus_reanalysis__ridge", "plus_reanalysis__random_forest",
                   "plus_reanalysis__gradient_boosting"]
    ev = test_all[table3_cols + ["event"]].dropna()
    obs = ev["event"].to_numpy().astype(int)
    binary = {k: (ev[c].to_numpy() >= float(s5.loc[k, "threshold"])).astype(int)
              for k, c in ev_cols.items()}
    say(f"event tests: {len(ev)} common test days, {obs.sum()} dust days")
    for k, b in binary.items():
        say(f"  {k:16} HSS {hss(obs, b):.3f}")
    rng = np.random.default_rng(SEED + 16)
    part = []
    for other in ("persistence", "climatology"):
        d, lo, hi, p = paired_test(obs, binary["cams_forecast"], binary[other], hss, rng)
        part.append({"family": "event", "comparison": f"cams_forecast_vs_{other}", "metric": "HSS",
                     "difference": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                     "p": round(p, 4)})
    say("CAMS forecast minus reference, HSS (positive = forecast better), Holm over 2 tests")
    for r in holm(part):
        say(f"  {r['comparison']:34} {r['difference']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]"
            f"  p = {r['p']:.4f}  Holm p = {r['p_holm']:.4f}")
    rows += part
    say()

    # ---- 2. continuous error on the Table 2 days ---------------------------
    ct = test_all[table3_cols].dropna()
    y = ct["aod550"].to_numpy()
    say(f"RMSE tests: {len(ct)} common test days (Table 2)")
    others = {"persistence": "persistence", "climatology": "climatology",
              "ridge": "meteo_only__ridge", "random_forest": "meteo_only__random_forest",
              "gradient_boosting": "meteo_only__gradient_boosting", "cams_reanalysis": "cams_aod550_mean"}
    f = ct["cams_forecast"].to_numpy()
    say(f"  cams_forecast      RMSE {rmse(y, f):.4f}")
    for k, c in others.items():
        say(f"  {k:18} RMSE {rmse(y, ct[c].to_numpy()):.4f}")
    rng = np.random.default_rng(SEED + 17)
    part = []
    for k, c in others.items():
        d, lo, hi, p = paired_test(y, f, ct[c].to_numpy(), rmse, rng)
        part.append({"family": "continuous", "comparison": f"cams_forecast_vs_{k}", "metric": "RMSE",
                     "difference": round(d, 4), "ci_lo": round(lo, 4), "ci_hi": round(hi, 4),
                     "p": round(p, 4)})
    say("CAMS forecast minus reference, RMSE (positive = forecast worse), Holm over 6 tests")
    for r in holm(part):
        say(f"  {r['comparison']:34} {r['difference']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]"
            f"  p = {r['p']:.4f}  Holm p = {r['p_holm']:.4f}")
    rows += part

    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "s16_ranking_tests.csv"), index=False)
    with open(os.path.join(RESULTS, "s16_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"wrote {os.path.join(RESULTS, 's16_ranking_tests.csv')}")


if __name__ == "__main__":
    main()
