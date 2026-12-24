"""Train the delay model, evaluate on a held-out time period, run SHAP feature selection, fit final model."""
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import calibration as C
import features as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW, REPORT = ROOT / "raw", ROOT / "report"
REPORT.mkdir(exist_ok=True)
WX_COLS = [c for c in F.FEATURES if c[:2] in ("o_", "d_")]
PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=255, min_data_in_leaf=500,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)

import os
SMOKE = os.environ.get("SMOKE")
raw = pd.read_parquet(RAW / "flights.parquet")
# Validate on the last 2 months of data (rolling window, so derive instead of hardcoding)
SPLIT = raw["date"].max().to_period("M").to_timestamp() - pd.DateOffset(months=1)
if SMOKE:
    raw = raw.sample(300_000, random_state=0); RAW = ROOT / "raw" / "smoke"; RAW.mkdir(exist_ok=True); REPORT = RAW
    PARAMS["learning_rate"] = 0.3
df = F.base_features(raw)
WX_SRC = os.environ.get("WX_SRC", "weather")  # "weather_fc" = train on forecasts (serving parity)
df = F.add_weather(df, F.load_weather(WX_SRC))
df.to_parquet(RAW / "features_base.parquet", index=False)
print("rows", len(df), "weather coverage", round(df["o_temperature_2m"].notna().mean(), 3))


def blank_weather(X, frac=0.15, seed=1):
    # Forecasts are unavailable >16 days out, so teach the model a no-weather path
    m = np.random.default_rng(seed).random(len(X)) < frac
    X.loc[m, [c for c in WX_COLS if c in X]] = np.nan
    return X


tr, va = df[df["date"] < SPLIT].copy(), df[df["date"] >= SPLIT].copy()
prior = tr["delayed"].mean()
tr = F.oof_te(tr, prior)
va = F.apply_te(va, F.te_stats(tr, prior), prior)


def fit(feats, rounds=3000):
    dtr = lgb.Dataset(blank_weather(tr[feats].copy()), tr["delayed"])
    dva = lgb.Dataset(va[feats], va["delayed"], reference=dtr)
    return lgb.train(PARAMS, dtr, rounds, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)])


def metrics(y, p):
    return dict(auc=round(roc_auc_score(y, p), 4), logloss=round(log_loss(y, p), 4),
                brier=round(brier_score_loss(y, p), 4))


y = va["delayed"].values
results = {
    "baseline_overall_rate": metrics(y, np.full(len(y), prior)),
    "baseline_carrier_rate": metrics(y, va["carrier_rate"]),
    "baseline_flight_rate": metrics(y, va["flight_rate"]),
}
model = fit(F.FEATURES)
results["all_features"] = metrics(y, model.predict(va[F.FEATURES]))
print(results)

# ---- SHAP ----
sample = va.sample(min(50_000, len(va)), random_state=0)
sv = shap.TreeExplainer(model).shap_values(sample[F.FEATURES])
sv = sv[1] if isinstance(sv, list) else sv
imp = pd.Series(np.abs(sv).mean(0), index=F.FEATURES).sort_values(ascending=False)
imp.to_csv(REPORT / "shap_importance.csv", header=["mean_abs_shap"])
shap.summary_plot(sv, sample[F.FEATURES], max_display=20, show=False)
plt.tight_layout(); plt.savefig(REPORT / "shap_beeswarm.png", dpi=130); plt.close()
shap.summary_plot(sv, sample[F.FEATURES], plot_type="bar", max_display=25, show=False)
plt.tight_layout(); plt.savefig(REPORT / "shap_bar.png", dpi=130); plt.close()

# Feature selection: drop features contributing <2% of the top feature's mean |SHAP|
selected = [f for f in F.FEATURES if imp[f] >= 0.02 * imp.iloc[0]]
dropped = [f for f in F.FEATURES if f not in selected]
model_sel = fit(selected)
results["selected_features"] = metrics(y, model_sel.predict(va[selected]))
if results["selected_features"]["logloss"] > results["all_features"]["logloss"] + 0.0005:
    selected, dropped, model_sel = F.FEATURES, [], model
print("dropped", dropped, results)

# Holdout predictions, with and without weather (no weather = dates >16 days out)
p_va = model_sel.predict(va[selected])
va_nowx = va[selected].copy(); va_nowx[[c for c in WX_COLS if c in selected]] = np.nan
p_nowx = model_sel.predict(va_nowx)
results["selected_no_weather"] = metrics(y, p_nowx)

# Monotone recalibration. `model_sel` never saw the validation months, so its predictions there are
# an honest holdout for the map; the deployed model is `final` (fit on every month), which follows
# the same recipe closely enough for the map to transfer. See pipeline/calibration.py.
cal_map = C.fit(y, p_va)
results["selected_calibrated_in_sample"] = metrics(y, C.apply(cal_map, p_va))
results["selected_no_weather_calibrated_in_sample"] = metrics(y, C.apply(cal_map, p_nowx))
# Honest transfer check: fit a map on one validation month and score the other(s)
months = va["date"].dt.strftime("%Y-%m").to_numpy()
if np.unique(months).size > 1:
    p_oof = np.empty(len(y))
    for m in np.unique(months):
        hold = months == m
        p_oof[hold] = C.apply(C.fit(y[~hold], p_va[~hold]), p_va[hold])
    results["selected_calibrated_holdout"] = metrics(y, p_oof)

# Calibration table
bins = pd.cut(p_va, np.linspace(0, 1, 11))
calib = pd.DataFrame({"p": p_va, "y": y}).groupby(bins, observed=True).agg(pred=("p", "mean"), actual=("y", "mean"), n=("y", "size"))
results["calibration"] = calib.round(4).reset_index(drop=True).to_dict("records")
# Overall bias per validation month: mean predicted vs actual delay rate
bias = pd.DataFrame({"p": p_va, "y": y, "m": va["date"].dt.strftime("%Y-%m").values}).groupby("m").agg(
    mean_pred=("p", "mean"), actual_rate=("y", "mean"), n=("y", "size"))
results["bias_by_month"] = bias.round(4).reset_index().to_dict("records")

# ---- Final model on all 24 months ----
best_iter = model_sel.best_iteration
prior_all = df["delayed"].mean()
df = F.oof_te(df, prior_all)
dall = lgb.Dataset(blank_weather(df[selected].copy()), df["delayed"])
final = lgb.train(PARAMS, dall, int(best_iter * 1.1))
final.save_model(str(RAW / "model.txt"))

sv_imp = imp.reindex(selected).sort_values(ascending=False)
summary = dict(results=results, features=selected, dropped=dropped, best_iter=best_iter, prior=prior_all,
               calibration_map=cal_map,
               shap_importance=sv_imp.round(5).to_dict(),
               train_period=[str(df["date"].min().date()), str(df["date"].max().date())],
               n_flights=len(df), validation_period=[str(SPLIT.date()), str(va["date"].max().date())])
(REPORT / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(results, indent=2, default=float))
