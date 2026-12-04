"""
S5 - event-based evaluation.

The question the continuous scores cannot answer: does a forecast that wins on
RMSE actually call the days when observers on the ground report blowing dust?

Ground truth: ISD blowing-dust day, codes 07, 08, 09 and 30 to 35, at least a
quarter of the stations reporting present weather that day.

Every forecast is converted to a dust-day call by thresholding predicted AOD.
The threshold is chosen on the validation years by maximising the Heidke skill
score, then applied unchanged to the test years. Choosing it on test would be
the same protocol error this paper is about.

Writes results/s5_event_scores.csv, results/s5_roc.csv, results/s5_report.txt.
"""

import os

import numpy as np
import pandas as pd

# Project root. Override with the ICIEAHS_ROOT environment variable, otherwise
# the parent of this file's directory is used.
ROOT = os.environ.get(
    "ICIEAHS_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)

# Raw data live under datasets/ in the repository root. Override with the
# ICIEAHS_DATA environment variable to keep them elsewhere.
DATA_ROOT = os.environ.get("ICIEAHS_DATA", ROOT)
RESULTS = os.path.join(ROOT, "results")

TRAIN = range(2003, 2018)
VAL = range(2018, 2021)
TEST = range(2021, 2025)

SEED = 20260809
N_BOOT = 5000
BLOCK = 7  # days, same moving-block length as S8

LINES = []


def say(text=""):
    print(text)
    LINES.append(str(text))


def contingency(obs, pred):
    hits = int(np.sum((pred == 1) & (obs == 1)))
    false_alarms = int(np.sum((pred == 1) & (obs == 0)))
    misses = int(np.sum((pred == 0) & (obs == 1)))
    correct_neg = int(np.sum((pred == 0) & (obs == 0)))
    return hits, false_alarms, misses, correct_neg


def skill(obs, pred):
    h, f, m, c = contingency(obs, pred)
    n = h + f + m + c
    pod = h / (h + m) if (h + m) else np.nan
    far = f / (h + f) if (h + f) else np.nan
    csi = h / (h + f + m) if (h + f + m) else np.nan
    pofd = f / (f + c) if (f + c) else np.nan
    bias = (h + f) / (h + m) if (h + m) else np.nan
    acc = (h + c) / n if n else np.nan

    expected = ((h + m) * (h + f) + (c + m) * (c + f)) / n if n else np.nan
    hss = (h + c - expected) / (n - expected) if n and (n - expected) else np.nan

    denom = (h + m) * (f + c)
    pss = (h * c - f * m) / denom if denom else np.nan

    return {
        "hits": h, "false_alarms": f, "misses": m, "correct_negatives": c,
        "n": n, "base_rate": (h + m) / n if n else np.nan,
        "POD": pod, "FAR": far, "CSI": csi, "POFD": pofd,
        "frequency_bias": bias, "accuracy": acc, "HSS": hss, "PSS": pss,
    }


def sweep(obs, score, grid):
    out = []
    for t in grid:
        pred = (score >= t).astype(int)
        s = skill(obs, pred)
        s["threshold"] = float(t)
        out.append(s)
    return pd.DataFrame(out)


def block_indices(n, rng, block=BLOCK):
    """Moving-block resample of n consecutive days (blocks of BLOCK days)."""
    starts = rng.integers(0, max(n - block, 1), int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]


def bootstrap_hss(obs, pred, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(obs)
    vals = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = block_indices(n, rng)
        vals[i] = skill(obs[idx], pred[idx])["HSS"]
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def auc_from_roc(pofd, pod):
    order = np.argsort(pofd)
    x, y = np.asarray(pofd)[order], np.asarray(pod)[order]
    x = np.concatenate([[0.0], x, [1.0]])
    y = np.concatenate([[0.0], y, [1.0]])
    integrate = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2 renamed trapz
    return float(integrate(y, x))


def main():
    daily = pd.read_csv(
        os.path.join(RESULTS, "s1_daily.csv"), parse_dates=["date"]
    ).set_index("date")
    dust = pd.read_csv(
        os.path.join(RESULTS, "s2_dust_daily.csv"), parse_dates=["date"]
    ).set_index("date")
    preds = pd.read_csv(
        os.path.join(RESULTS, "s4_predictions.csv"), parse_dates=["date"]
    ).set_index("date")

    say("=" * 70)
    say("S5 EVENT EVALUATION")
    say("=" * 70)
    say()

    frame = daily[["aod550", "cams_aod550_mean", "cams_duaod550_mean"]].copy()
    frame["persistence"] = daily["aod550"].shift(1)

    clim_src = daily[daily.index.year.isin(TRAIN)]
    clim = clim_src.groupby(clim_src.index.dayofyear)["aod550"].mean()
    clim = clim.reindex(range(1, 367)).interpolate().bfill().ffill()
    frame["climatology"] = frame.index.dayofyear.map(clim)

    for col in preds.columns:
        if col != "truth":
            frame[col] = preds[col]

    from s1b_cams_forecast import load_forecast
    fc = load_forecast().reindex(frame.index)
    if "cams_fc_aod550" not in fc.columns:
        raise SystemExit("run s1b_cams_forecast.py first")
    frame["cams_forecast"] = fc["cams_fc_aod550"]
    frame["cams_forecast_dust"] = fc["cams_fc_duaod550"]
    val_cover = frame.loc[frame.index.year.isin(VAL), "cams_forecast"].notna().mean()
    if val_cover < 0.9:
        raise SystemExit(f"CAMS forecast covers only {val_cover:.0%} of the validation "
                         "years; download 2018-2020 (12 UTC) first")
    frame["obs_event"] = dust["blowing_day"]
    frame["obs_index"] = dust["blowing_index"]

    forecasts = [
        ("observed_aod", "aod550"),
        ("climatology", "climatology"),
        ("persistence", "persistence"),
        ("cams", "cams_aod550_mean"),
        ("cams_dust", "cams_duaod550_mean"),
        ("cams_forecast", "cams_forecast"),
        ("cams_forecast_dust", "cams_forecast_dust"),
    ] + [(c, c) for c in preds.columns if c != "truth"]

    # Every forecast is scored on an identical set of days. Otherwise a forecast
    # with more missing days is compared against a different sample and the
    # skill table is not internally comparable. This is the same common set the
    # paired tests in S8 use, so the two tables agree by construction.
    fc_cols = [c for _, c in forecasts if c in frame.columns]
    common = frame[fc_cols + ["obs_event"]].dropna()

    val = common[common.index.year.isin(VAL)]
    test = common[common.index.year.isin(TEST)]

    say(f"forecasts scored: {len(fc_cols)}")
    say(f"common validation days (all forecasts defined, label present): {len(val)}")
    say(f"common test days:       {len(test)}")
    say(f"test base rate: {test['obs_event'].mean():.1%}")
    say()

    rows, roc_rows = [], []

    for label, col in forecasts:
        if col not in frame.columns:
            continue

        v = val[[col, "obs_event"]].dropna()
        t = test[[col, "obs_event"]].dropna()
        if len(v) < 50 or len(t) < 50:
            say(f"skipping {label}: too few labelled days "
                f"(val {len(v)}, test {len(t)})")
            continue

        lo, hi = np.nanpercentile(v[col], [1, 99])
        grid = np.linspace(lo, hi, 200)

        v_sweep = sweep(v["obs_event"].to_numpy().astype(int), v[col].to_numpy(), grid)
        best = v_sweep.loc[v_sweep["HSS"].idxmax()]
        threshold = best["threshold"]
        # stability: the span of thresholds whose validation HSS is within
        # 0.01 of the maximum. A wide span means the chosen threshold is
        # poorly determined and can jump when one validation day changes.
        near = v_sweep.loc[v_sweep["HSS"] >= best["HSS"] - 0.01, "threshold"]
        thr_lo, thr_hi = float(near.min()), float(near.max())

        # second rule, not tuned on the score: frequency matching. The
        # threshold makes the forecast event frequency on validation equal
        # the observed validation base rate (frequency bias 1).
        base_v = float(v["obs_event"].mean())
        thr_freq = float(np.quantile(v[col].to_numpy(), 1.0 - base_v))

        obs_t = t["obs_event"].to_numpy().astype(int)
        score_t = t[col].to_numpy()
        pred_t = (score_t >= threshold).astype(int)

        s = skill(obs_t, pred_t)
        hss_lo, hss_hi = bootstrap_hss(obs_t, pred_t)
        s_freq = skill(obs_t, (score_t >= thr_freq).astype(int))

        t_sweep = sweep(obs_t, score_t, np.linspace(*np.nanpercentile(score_t, [1, 99]), 200))
        auc = auc_from_roc(t_sweep["POFD"].to_numpy(), t_sweep["POD"].to_numpy())

        rows.append(
            {
                "forecast": label,
                "threshold": round(float(threshold), 4),
                "val_HSS": round(float(best["HSS"]), 4),
                **{k: (round(v_, 4) if isinstance(v_, float) else v_) for k, v_ in s.items()},
                "HSS_lo": round(hss_lo, 4),
                "HSS_hi": round(hss_hi, 4),
                "AUC": round(auc, 4),
                "thr_near_lo": round(thr_lo, 4),
                "thr_near_hi": round(thr_hi, 4),
                "threshold_freq": round(thr_freq, 4),
                "HSS_freq": round(float(s_freq["HSS"]), 4),
                "CSI_freq": round(float(s_freq["CSI"]), 4),
                "POD_freq": round(float(s_freq["POD"]), 4),
                "FAR_freq": round(float(s_freq["FAR"]), 4),
                "bias_freq": round(float(s_freq["frequency_bias"]), 4),
            }
        )

        t_sweep["forecast"] = label
        roc_rows.append(t_sweep[["forecast", "threshold", "POD", "POFD", "FAR", "CSI", "HSS"]])

    scores = pd.DataFrame(rows).sort_values("HSS", ascending=False)
    scores.to_csv(os.path.join(RESULTS, "s5_event_scores.csv"), index=False)
    pd.concat(roc_rows).to_csv(os.path.join(RESULTS, "s5_roc.csv"), index=False,
                               float_format="%.5f")

    say("=" * 70)
    say("TEST PERIOD, dust-day detection, threshold fixed on validation")
    say("=" * 70)
    say(f"  {'forecast':26} {'thr':>6} {'POD':>6} {'FAR':>6} {'CSI':>6} "
        f"{'HSS':>6} {'95% CI':>16} {'AUC':>6}")
    for _, r in scores.iterrows():
        say(f"  {r['forecast']:26} {r['threshold']:6.3f} {r['POD']:6.3f} "
            f"{r['FAR']:6.3f} {r['CSI']:6.3f} {r['HSS']:6.3f} "
            f"[{r['HSS_lo']:.3f}, {r['HSS_hi']:.3f}] {r['AUC']:6.3f}")
    say()

    say("threshold stability and the frequency-matched rule (bias 1 on validation)")
    say(f"  {'forecast':34} {'thr':>6} {'near-max span':>16} {'thr_f':>6} "
        f"{'HSS_f':>6} {'CSI_f':>6} {'bias_f':>6}")
    for _, r in scores.sort_values("HSS_freq", ascending=False).iterrows():
        say(f"  {r['forecast']:34} {r['threshold']:6.3f} "
            f"[{r['thr_near_lo']:.3f}, {r['thr_near_hi']:.3f}] {r['threshold_freq']:6.3f} "
            f"{r['HSS_freq']:6.3f} {r['CSI_freq']:6.3f} {r['bias_freq']:6.2f}")
    say()

    say("hits, false alarms, misses, correct negatives")
    for _, r in scores.iterrows():
        say(f"  {r['forecast']:26} H {r['hits']:4}  F {r['false_alarms']:4}  "
            f"M {r['misses']:4}  C {r['correct_negatives']:4}")
    say()

    ranked_rmse = pd.read_csv(os.path.join(RESULTS, "s4_scores.csv"))
    ranked_rmse = ranked_rmse[ranked_rmse.split == "test"]
    say("cross-check: RMSE rank against event-skill rank")
    say(f"  {'forecast':26} {'RMSE':>8} {'HSS':>8}")
    lookup = dict(zip(scores["forecast"], scores["HSS"]))
    for _, r in ranked_rmse.sort_values("rmse").iterrows():
        key = f"{r['feature_set']}__{r['model']}"
        if key in lookup:
            say(f"  {key:26} {r['rmse']:8.4f} {lookup[key]:8.3f}")
    base = pd.read_csv(os.path.join(RESULTS, "s3_baselines.csv"))
    for _, r in base[base.split == "test"].sort_values("rmse").iterrows():
        if r["baseline"] in lookup:
            say(f"  {r['baseline']:26} {r['rmse']:8.4f} {lookup[r['baseline']]:8.3f}")

    # sensitivity: the same forecast valid at 00 UTC (night). Downloaded for the
    # test years only, so no validation threshold exists; AUC needs none.
    if "cams_fc00_aod550" in fc.columns:
        say()
        say("sensitivity: CAMS forecast valid at 00 UTC instead of 12 UTC, test AUC")
        for label, col in [("total", "cams_fc00_aod550"), ("dust", "cams_fc00_duaod550")]:
            s = fc[col].reindex(test.index)
            ok = s.notna()
            o = test.loc[ok, "obs_event"].to_numpy().astype(int)
            v = s[ok].to_numpy()
            sw = sweep(o, v, np.linspace(*np.nanpercentile(v, [1, 99]), 200))
            ref = "cams_forecast" if label == "total" else "cams_forecast_dust"
            ref_auc = scores.set_index("forecast")["AUC"].get(ref, np.nan)
            say(f"  {label:6} 00 UTC AUC {auc_from_roc(sw['POFD'].to_numpy(), sw['POD'].to_numpy()):.3f}"
                f"   12 UTC AUC {ref_auc:.3f}   days {int(ok.sum())}")

    with open(os.path.join(RESULTS, "s5_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")

    say()
    say(f"wrote {os.path.join(RESULTS, 's5_event_scores.csv')}")
    say(f"wrote {os.path.join(RESULTS, 's5_roc.csv')}")


if __name__ == "__main__":
    main()
