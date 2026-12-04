"""
S8 - paired significance tests on event-detection skill.

Comparing overlapping confidence intervals is a weak and biased test. Because
every forecast is scored on the same days, the paired difference in skill can be
bootstrapped directly, which removes the shared day-to-day variability and is
far more powerful.

Days are resampled in blocks to respect autocorrelation: dust episodes persist
for several days, so an independent daily bootstrap would understate the
uncertainty.

Writes results/s8_paired.csv and results/s8_report.txt.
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
BLOCK = 7  # days, roughly the synoptic timescale of a dust episode

LINES = []


def say(text=""):
    print(text)
    LINES.append(str(text))


def hss(obs, pred):
    h = np.sum((pred == 1) & (obs == 1))
    f = np.sum((pred == 1) & (obs == 0))
    m = np.sum((pred == 0) & (obs == 1))
    c = np.sum((pred == 0) & (obs == 0))
    n = h + f + m + c
    if n == 0:
        return np.nan
    expected = ((h + m) * (h + f) + (c + m) * (c + f)) / n
    return (h + c - expected) / (n - expected) if (n - expected) else np.nan


def csi(obs, pred):
    h = np.sum((pred == 1) & (obs == 1))
    f = np.sum((pred == 1) & (obs == 0))
    m = np.sum((pred == 0) & (obs == 1))
    return h / (h + f + m) if (h + f + m) else np.nan


def block_indices(n, rng, block=BLOCK):
    starts = rng.integers(0, max(n - block, 1), int(np.ceil(n / block)))
    idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])
    return idx[:n]


def paired_test(obs, pred_a, pred_b, statistic, rng):
    """Bootstrap the paired difference statistic(a) - statistic(b)."""
    n = len(obs)
    observed = statistic(obs, pred_a) - statistic(obs, pred_b)
    diffs = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = block_indices(n, rng)
        diffs[i] = statistic(obs[idx], pred_a[idx]) - statistic(obs[idx], pred_b[idx])
    lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
    # two-sided p from the bootstrap distribution
    p = 2 * min(
        float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))
    )
    return observed, float(lo), float(hi), min(p, 1.0)


def best_threshold(obs, score):
    grid = np.linspace(*np.nanpercentile(score, [1, 99]), 200)
    best_t, best_v = grid[0], -np.inf
    for t in grid:
        v = hss(obs, (score >= t).astype(int))
        if v is not None and not np.isnan(v) and v > best_v:
            best_v, best_t = v, t
    return float(best_t)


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
    say("S8 PAIRED SIGNIFICANCE TESTS")
    say("=" * 70)
    say(f"bootstrap replicates {N_BOOT}, moving block length {BLOCK} days")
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
    frame["cams_forecast"] = fc["cams_fc_aod550"]
    frame["cams_forecast_dust"] = fc["cams_fc_duaod550"]
    frame["event"] = dust["blowing_day"]

    candidates = [
        ("gradient_boosting", "meteo_only__gradient_boosting"),
        ("random_forest", "meteo_only__random_forest"),
        ("gb_plus_reanalysis", "plus_reanalysis__gradient_boosting"),
        ("climatology", "climatology"),
        ("cams", "cams_aod550_mean"),
        ("cams_dust", "cams_duaod550_mean"),
        ("persistence", "persistence"),
        ("observed_aod", "aod550"),
        ("ridge", "meteo_only__ridge"),  # appended last so earlier draws are unchanged
        ("cams_forecast", "cams_forecast"),
        ("cams_forecast_dust", "cams_forecast_dust"),
    ]

    # Thresholds are read from S5, so both stages use the same validation days
    # and the same thresholds, and the two tables agree by construction.
    s5 = pd.read_csv(os.path.join(RESULTS, "s5_event_scores.csv")).set_index("forecast")
    s5_name = {
        "gradient_boosting": "meteo_only__gradient_boosting",
        "random_forest": "meteo_only__random_forest",
        "ridge": "meteo_only__ridge",
        "gb_plus_reanalysis": "plus_reanalysis__gradient_boosting",
    }
    thresholds, thresholds_freq = {}, {}
    for label, col in candidates:
        key = s5_name.get(label, label)
        if key in s5.index:
            thresholds[label] = float(s5.loc[key, "threshold"])
            thresholds_freq[label] = float(s5.loc[key, "threshold_freq"])

    keep = [c for label, c in candidates if label in thresholds]
    test = frame[frame.index.year.isin(TEST)][keep + ["event"]].dropna()
    obs = test["event"].to_numpy().astype(int)
    say(f"test days scored on all forecasts simultaneously: {len(test)}")
    say(f"base rate: {obs.mean():.1%}")
    say()

    binary = {}
    for label, col in candidates:
        if label in thresholds:
            binary[label] = (test[col].to_numpy() >= thresholds[label]).astype(int)

    say("point estimates on the common test set")
    say(f"  {'forecast':20} {'HSS':>7} {'CSI':>7}")
    point = {}
    for label, pred in binary.items():
        point[label] = (hss(obs, pred), csi(obs, pred))
        say(f"  {label:20} {point[label][0]:7.3f} {point[label][1]:7.3f}")
    say()

    rng = np.random.default_rng(SEED)
    rows = []

    reference = "cams"
    say(f"paired differences against {reference}, positive means better than CAMS")
    say(f"  {'forecast':20} {'dHSS':>7} {'95% CI':>18} {'p':>8}")
    for label in binary:
        if label == reference:
            continue
        for name, stat in [("HSS", hss), ("CSI", csi)]:
            d, lo, hi, p = paired_test(
                obs, binary[label], binary[reference], stat, rng
            )
            if name == "HSS":
                flag = "*" if lo > 0 or hi < 0 else " "
                say(f"  {label:20} {d:+7.3f} [{lo:+.3f}, {hi:+.3f}] "
                    f"{p:8.4f} {flag}")
            rows.append({"comparison": f"{label}_vs_{reference}",
                         "metric": name,
                         "difference": round(d, 4), "ci_lo": round(lo, 4),
                         "ci_hi": round(hi, 4), "p": round(p, 4)})
    say()

    say("the key ordering claim: does a lower-RMSE forecast detect fewer events")
    pairs = [
        ("random_forest", "climatology"),
        ("random_forest", "gb_plus_reanalysis"),
    ]
    for a, b in pairs:
        if a not in binary or b not in binary:
            continue
        for name, stat in [("HSS", hss), ("CSI", csi)]:
            d, lo, hi, p = paired_test(obs, binary[a], binary[b], stat, rng)
            flag = "significant" if (lo > 0 or hi < 0) else "not significant"
            say(f"  {a:20} vs {b:14} {name}  {d:+.3f} "
                f"[{lo:+.3f}, {hi:+.3f}]  p = {p:.4f}  {flag}")
            rows.append({"comparison": f"{a}_vs_{b}", "metric": name,
                         "difference": round(d, 4), "ci_lo": round(lo, 4),
                         "ci_hi": round(hi, 4), "p": round(p, 4)})
    say()

    say("absolute skill: is any forecast better than chance")
    for label, pred in binary.items():
        d, lo, hi, p = paired_test(obs, pred, np.zeros_like(pred), hss, rng)
        say(f"  {label:20} HSS {point[label][0]:+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}]  p = {p:.4f}")
        rows.append({"comparison": f"{label}_vs_none", "metric": "HSS",
                     "difference": round(d, 4), "ci_lo": round(lo, 4),
                     "ci_hi": round(hi, 4), "p": round(p, 4)})

    # secondary family: each meteorology-only model against the CAMS dust
    # field. A separate random stream keeps every earlier draw unchanged.
    rng_dust = np.random.default_rng(SEED + 1)
    say("secondary family: meteorology-only models vs the CAMS dust field")
    for label in ["ridge", "random_forest", "gradient_boosting"]:
        if label not in binary or "cams_dust" not in binary:
            continue
        for name, stat in [("HSS", hss), ("CSI", csi)]:
            d, lo, hi, p = paired_test(obs, binary[label], binary["cams_dust"], stat, rng_dust)
            say(f"  {label:20} vs cams_dust {name}  {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  p = {p:.4f}")
            rows.append({"comparison": f"{label}_vs_cams_dust", "metric": name,
                         "difference": round(d, 4), "ci_lo": round(lo, 4),
                         "ci_hi": round(hi, 4), "p": round(p, 4)})
    say()

    # The real day-ahead forecast, issued the day before. Separate random
    # streams keep the draws above unchanged.
    for ref, offset in (("cams_forecast", 2), ("cams_forecast_dust", 3)):
        rng_fc = np.random.default_rng(SEED + offset)
        say(f"meteorology-only models and CAMS reanalysis vs {ref} (day-ahead, issued the day before)")
        for label in ["ridge", "random_forest", "gradient_boosting", "cams"]:
            if label not in binary or ref not in binary:
                continue
            for name, stat in [("HSS", hss), ("CSI", csi)]:
                d, lo, hi, p = paired_test(obs, binary[label], binary[ref], stat, rng_fc)
                say(f"  {label:20} vs {ref} {name}  {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  p = {p:.4f}")
                rows.append({"comparison": f"{label}_vs_{ref}", "metric": name,
                             "difference": round(d, 4), "ci_lo": round(lo, 4),
                             "ci_hi": round(hi, 4), "p": round(p, 4)})
        say()

    # primary family: each meteorology-only model against CAMS,
    # Holm adjustment across the three models, separately for each metric
    family = ["ridge", "random_forest", "gradient_boosting"]
    say()
    say("primary family: meteorology-only models vs CAMS, Holm-adjusted (3 tests per metric)")
    say("primary score: HSS. CSI is reported as a secondary score.")
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for metric in ("HSS", "CSI"):
        sel = out[(out["metric"] == metric)
                  & out["comparison"].isin([f"{m}_vs_cams" for m in family])].sort_values("p")
        running = 0.0
        for rank, (i, r) in enumerate(sel.iterrows()):
            running = max(running, min(1.0, (len(sel) - rank) * r["p"]))
            out.loc[i, "p_holm"] = round(running, 4)
        for i, r in out.loc[sel.index].iterrows():
            say(f"  {r['comparison']:30} {metric}  {r['difference']:+.3f} "
                f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]  p = {r['p']:.4f}  Holm p = {r['p_holm']:.4f}")
    for metric in ("HSS", "CSI"):
        sel = out[(out["metric"] == metric)
                  & out["comparison"].isin([f"{m}_vs_cams_dust" for m in family])].sort_values("p")
        running = 0.0
        for rank, (i, r) in enumerate(sel.iterrows()):
            running = max(running, min(1.0, (len(sel) - rank) * r["p"]))
            out.loc[i, "p_holm"] = round(running, 4)
        for i, r in out.loc[sel.index].iterrows():
            say(f"  {r['comparison']:30} {metric}  Holm p = {r['p_holm']:.4f}")
    say()
    say("primary family against the real forecast: models vs CAMS day-ahead forecast, "
        "Holm-adjusted (3 tests per metric)")
    for ref in ("cams_forecast", "cams_forecast_dust"):
        for metric in ("HSS", "CSI"):
            sel = out[(out["metric"] == metric)
                      & out["comparison"].isin([f"{m}_vs_{ref}" for m in family])].sort_values("p")
            running = 0.0
            for rank, (i, r) in enumerate(sel.iterrows()):
                running = max(running, min(1.0, (len(sel) - rank) * r["p"]))
                out.loc[i, "p_holm"] = round(running, 4)
            for i, r in out.loc[sel.index].iterrows():
                say(f"  {r['comparison']:36} {metric}  {r['difference']:+.3f} "
                    f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]  p = {r['p']:.4f}  Holm p = {r['p_holm']:.4f}")

    # Sensitivity: the same primary comparisons under the frequency-matched
    # threshold rule (not tuned on the score). Own random streams.
    binary_f = {label: (test[col].to_numpy() >= thresholds_freq[label]).astype(int)
                for label, col in candidates if label in thresholds_freq}
    say()
    say("sensitivity: frequency-matched thresholds (bias 1 on validation), HSS, Holm-adjusted")
    extra = []
    for ref, offset in (("cams_forecast", 4), ("cams", 5)):
        rng_f = np.random.default_rng(SEED + offset)
        part = []
        for label in family:
            d, lo, hi, p = paired_test(obs, binary_f[label], binary_f[ref], hss, rng_f)
            part.append({"comparison": f"{label}_vs_{ref}_freqmatched", "metric": "HSS",
                         "difference": round(d, 4), "ci_lo": round(lo, 4),
                         "ci_hi": round(hi, 4), "p": round(p, 4)})
        part = sorted(part, key=lambda r: r["p"])
        running = 0.0
        for rank, r in enumerate(part):
            running = max(running, min(1.0, (len(part) - rank) * r["p"]))
            r["p_holm"] = round(running, 4)
            say(f"  {r['comparison']:44} {r['difference']:+.3f} "
                f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]  p = {r['p']:.4f}  Holm p = {r['p_holm']:.4f}")
        extra += part
    say("  point HSS, frequency-matched: " + ", ".join(
        f"{k} {hss(obs, v):.3f}" for k, v in binary_f.items()))
    out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)

    out.to_csv(os.path.join(RESULTS, "s8_paired.csv"), index=False)

    with open(os.path.join(RESULTS, "s8_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")

    say()
    say(f"wrote {os.path.join(RESULTS, 's8_paired.csv')}")


if __name__ == "__main__":
    main()
