"""
S4 - models.

Task: predict area-mean MODIS AOD 550 nm 24 hours ahead.

Predictors: meteorological fields for the target day and the satellite target
lagged one to five days. Perfect-prognosis design: the target-day meteorology comes
from reanalysis, standing in for what a numerical forecast would supply in
operations. Reported skill is therefore an upper bound on operational skill.

Two feature sets are run.

    meteo_only  the headline. Meteorology, lagged target, calendar terms.
    plus_reanalysis  adds the atmospheric composition reanalysis, for diagnosis only.

The reanalysis assimilates the same satellite aerosol retrieval used here as the
target (Inness et al., 2019). Using it as a predictor is therefore partly circular:
the feature contains the answer. It is reported to quantify how much apparent skill
an assimilated predictor buys, and it is not the result.

Models are deliberately plain. They are the instrument, not the contribution.

Tuning is time-blocked. Hyperparameters are chosen by forward-chaining
cross-validation over calendar years inside the training period: for each fold
year 2013-2017 the model is fitted on all earlier training years and scored on
that year, with the last 7 days before the fold year left out so that one dust
episode cannot sit on both sides of the boundary. The setting with the lowest
mean fold RMSE is refitted on all of 2003-2017. Validation (2018-2020) and test
(2021-2024) years are never seen during tuning. Gradient boosting runs without
its internal early stopping, which used a random, not time-blocked, hold-out.

Writes results/s4_scores.csv, results/s4_predictions.csv, results/s4_tuning.csv,
results/s4_report.txt. Tuning results are saved as they finish; an interrupted
run resumes from the saved settings when started again.
"""

import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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

# time-blocked tuning
CV_YEARS = range(2013, 2018)
GAP = 7  # days left out between the fit years and each fold year
GRIDS = {
    "ridge": [{"alpha": float(a)} for a in np.logspace(-3, 3, 13)],
    "random_forest": [
        {"min_samples_leaf": leaf, "max_features": feat}
        for leaf in (1, 3, 5, 10) for feat in ("sqrt", 0.33)
    ],
    "gradient_boosting": [
        {"learning_rate": lr, "max_leaf_nodes": nodes, "max_iter": it}
        for lr in (0.03, 0.1) for nodes in (15, 31) for it in (200, 600)
    ],
}

# omi_uvai is excluded: the OMI row anomaly corrupts OMAERUVd from about
# 2013 onward, so it must not enter a model whose test period is 2021-2024.
DROP = {"aod550", "aod550_terra", "aod550_aqua", "year", "month", "omi_uvai"}

LINES = []


def say(text=""):
    print(text)
    LINES.append(str(text))


def metrics(y, f):
    err = f - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": len(y),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan,
    }


def block_indices(n, rng, block=BLOCK):
    """Moving-block resample of n consecutive days (blocks of BLOCK days)."""
    starts = rng.integers(0, max(n - block, 1), int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]


def bootstrap_rmse(y, f, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = block_indices(n, rng)
        out[i] = np.sqrt(np.mean((f[idx] - y[idx]) ** 2))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def make_model(name, p):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=p["alpha"]))
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"],
            n_jobs=-1,
            random_state=SEED,
        )
    return HistGradientBoostingRegressor(
        max_iter=p["max_iter"],
        learning_rate=p["learning_rate"],
        max_leaf_nodes=p["max_leaf_nodes"],
        early_stopping=False,
        random_state=SEED,
    )


def blocked_folds(index):
    """Forward chaining by calendar year, with a GAP-day buffer."""
    for year in CV_YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        fit = np.where(index < start - pd.Timedelta(days=GAP))[0]
        score = np.where(index.year == year)[0]
        if len(fit) and len(score):
            yield year, fit, score


def key_of(p):
    return ";".join(f"{k}={p[k]}" for k in sorted(p))


def tune(set_name, name, x, y, index, done):
    """Return the best setting; rows already in `done` are reused."""
    tuning_path = os.path.join(RESULTS, "s4_tuning.csv")
    for p in GRIDS[name]:
        k = (set_name, name, key_of(p))
        if k in done:
            continue
        errs = []
        for year, fit, score in blocked_folds(index):
            m = make_model(name, p).fit(x[fit], y[fit])
            errs.append(float(np.sqrt(np.mean((m.predict(x[score]) - y[score]) ** 2))))
        done[k] = {"feature_set": set_name, "model": name, "setting": key_of(p),
                   "cv_rmse": float(np.mean(errs)), "cv_rmse_sd": float(np.std(errs)),
                   "folds": len(errs)}
        pd.DataFrame(list(done.values())).to_csv(tuning_path, index=False,
                                                 float_format="%.6f")
    scored = [(done[(set_name, name, key_of(p))]["cv_rmse"], i)
              for i, p in enumerate(GRIDS[name])]
    best_rmse, best_i = min(scored)
    return GRIDS[name][best_i], best_rmse


def build_models(set_name="meteo_only"):
    """Models at the tuned settings saved by this script (s4_tuning.csv)."""
    done = load_done()
    out = {}
    for name, grid in GRIDS.items():
        scored = [(done[(set_name, name, key_of(p))]["cv_rmse"], i)
                  for i, p in enumerate(grid) if (set_name, name, key_of(p)) in done]
        if len(scored) != len(grid):
            raise SystemExit("run s4_models.py first: tuning results incomplete")
        out[name] = make_model(name, grid[min(scored)[1]])
    return out


def load_done():
    path = os.path.join(RESULTS, "s4_tuning.csv")
    if not os.path.exists(path):
        return {}
    old = pd.read_csv(path)
    return {(r.feature_set, r.model, r.setting): r._asdict() for r in old.itertuples(index=False)}


def main():
    df = pd.read_csv(
        os.path.join(RESULTS, "s1_daily.csv"), parse_dates=["date"]
    ).set_index("date")

    say("=" * 70)
    say("S4 MODELS")
    say("=" * 70)
    say()

    features_all = [c for c in df.columns if c not in DROP]
    cams_cols = [c for c in features_all if c.startswith("cams_")]
    say(f"candidate predictors: {len(features_all)}  of which CAMS: {len(cams_cols)}")

    # Rows usable for supervised learning: target present, all five lags present.
    lag_cols = [f"aod550_lag{i}" for i in range(1, 6)]
    usable = df.dropna(subset=["aod550"] + lag_cols)
    say(f"rows with target and lags: {len(usable)}")
    say()

    feature_sets = {
        "meteo_only": [c for c in features_all if c not in cams_cols],
        "plus_reanalysis": features_all,
    }

    rows = []
    predictions = pd.DataFrame(index=usable.index)
    predictions["truth"] = usable["aod550"]

    for set_name, cols in feature_sets.items():
        data = usable.dropna(subset=cols) if set_name == "plus_reanalysis" else usable
        sub = data[cols + ["aod550"]].copy()

        # ERA5 has no gaps; OMI does. Fill forward at most one day, then drop.
        sub[cols] = sub[cols].ffill(limit=1)
        sub = sub.dropna()

        tr = sub[sub.index.year.isin(TRAIN)]
        va = sub[sub.index.year.isin(VAL)]
        te = sub[sub.index.year.isin(TEST)]

        say(f"--- feature set: {set_name}  ({len(cols)} predictors) ---")
        say(f"  train {len(tr)}  val {len(va)}  test {len(te)}")

        x_tr, y_tr = tr[cols].to_numpy(), tr["aod550"].to_numpy()
        x_va, y_va = va[cols].to_numpy(), va["aod550"].to_numpy()
        x_te, y_te = te[cols].to_numpy(), te["aod550"].to_numpy()

        done = load_done()
        for model_name in GRIDS:
            best, cv_rmse = tune(set_name, model_name, x_tr, y_tr, tr.index, done)
            say(f"  {model_name:19} tuned {key_of(best)}  "
                f"blocked-CV RMSE {cv_rmse:.4f}")
            model = make_model(model_name, best)
            t0 = time.time()
            model.fit(x_tr, y_tr)
            elapsed = time.time() - t0

            for split_name, x, y, idx in [
                ("train", x_tr, y_tr, tr.index),
                ("val", x_va, y_va, va.index),
                ("test", x_te, y_te, te.index),
            ]:
                pred = model.predict(x)
                m = metrics(y, pred)
                lo, hi = (bootstrap_rmse(y, pred) if split_name == "test" else (np.nan, np.nan))
                rows.append(
                    {
                        "feature_set": set_name,
                        "model": model_name,
                        "split": split_name,
                        **m,
                        "rmse_lo": lo,
                        "rmse_hi": hi,
                        "fit_seconds": round(elapsed, 1),
                        "setting": key_of(best),
                    }
                )
                if split_name in ("val", "test"):
                    predictions.loc[idx, f"{set_name}__{model_name}"] = pred

            test_row = rows[-1]
            say(f"  {model_name:19} test RMSE {test_row['rmse']:.4f} "
                f"[{test_row['rmse_lo']:.4f}, {test_row['rmse_hi']:.4f}]  "
                f"R2 {test_row['r2']:.3f}  fit {elapsed:.1f}s")
        say()

    scores = pd.DataFrame(rows)
    scores.to_csv(os.path.join(RESULTS, "s4_scores.csv"), index=False,
                  float_format="%.5f")

    # attach baselines for the same test rows
    base = pd.read_csv(os.path.join(RESULTS, "s3_baselines.csv"))
    ref = base[(base.split == "test") & (base.baseline == "persistence")]["rmse"].iat[0]
    cams_ref = base[(base.split == "test") & (base.baseline == "cams")]["rmse"].iat[0]

    say("=" * 70)
    say("TEST PERIOD, skill against persistence and against CAMS")
    say("=" * 70)
    say(f"  persistence RMSE {ref:.4f}      CAMS RMSE {cams_ref:.4f}")
    say()
    say(f"  {'feature set':10} {'model':19} {'RMSE':>8} {'vs persist':>11} {'vs CAMS':>9}")
    test = scores[scores.split == "test"].sort_values("rmse")
    for _, r in test.iterrows():
        say(f"  {r['feature_set']:10} {r['model']:19} {r['rmse']:8.4f} "
            f"{1 - r['rmse']/ref:+11.1%} {1 - r['rmse']/cams_ref:+9.1%}")
    say()

    predictions.to_csv(os.path.join(RESULTS, "s4_predictions.csv"),
                       index_label="date", float_format="%.5f")

    with open(os.path.join(RESULTS, "s4_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")

    say(f"wrote {os.path.join(RESULTS, 's4_scores.csv')}")
    say(f"wrote {os.path.join(RESULTS, 's4_predictions.csv')}")


if __name__ == "__main__":
    main()
