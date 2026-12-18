import argparse
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import xgboost
import torch
import torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error as rmse
from xgboost import XGBRegressor
from utils import (STATIC_MODEL_COLS, add_aspect_components, all_monthly_columns, class_names, class_to_id,
                   classification_metrics, confusion, interpolate_months, load_config, mcnemar, month_col,
                   nodata_to_nan, paired_bootstrap_f1_diff, save_table, savefig, set_seed, spectral_vars)
from _03_Models import LSTMRegressor
from _04_Train import (DEVICE, fit_model, flat, flat_feature_names, make_arrays, predict_bundle, run_cv, train_final, variant)

cfg = load_config()
D = cfg["data"]
RAW, PROC = cfg["paths"]["raw"], cfg["paths"]["processed"]
TABLES, MODELS = cfg["paths"]["tables"], cfg["paths"]["models"]
CLS = class_names(cfg)
N_CLASSES = len(CLS)
PALETTE = ["#a6611a", "#dfc27d", "#80cdc1", "#018571", "#2c7bb6", "#7b3294", "#f4a582"]
MONTH_NAMES = ["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"]


def load_dataset(year=None):
    p = PROC / f"dataset_{year or D['label_year']}.csv"
    return pd.read_csv(p)


def part_ablation():
    print("Ablation Study: Transformer")
    df = load_dataset()
    res = []
    for name, overrides in cfg["ablation"].items():
        print(f"\n--- {name}: {overrides or 'full model'}")
        res.append(run_cv("transformer", df, cfg, overrides=overrides, tag=name, verbose=False))
        print(f"  macro-F1 = {res[-1]['metrics'].macro_f1.mean():.3f}")
    m, oof = pd.concat([r["metrics"] for r in res]), pd.concat([r["oof"] for r in res])
    save_table(m, cfg, "ablation_results")
    save_table(oof, cfg, "oof_ablation")

    full_per_seed = m[m.model == "full"].groupby("seed").macro_f1.mean()
    s0 = oof[oof.seed == oof.seed.min()]            
    ref = s0[s0.model == "full"].sort_values("point_id")
    rows = []
    for name in cfg["ablation"]:
        g = m[m.model == name]
        per_seed = g.groupby("seed").macro_f1.mean() - full_per_seed
        o = s0[s0.model == name].sort_values("point_id")
        row = {"variant": name, "change": str(cfg["ablation"][name] or "—"), "macro_f1_mean": g.macro_f1.mean(), "macro_f1_sd": g.macro_f1.std(ddof=1), "delta_vs_full": per_seed.mean()}
        if name != "full":
            _, lo, hi = paired_bootstrap_f1_diff(o.y_true.values, o.y_pred.values, ref.y_pred.values, N_CLASSES, cfg["stats"]["bootstrap_iterations"])
            row.update(delta_95ci_low=lo, delta_95ci_high=hi, mcnemar_p=mcnemar(o.y_true.values, o.y_pred.values, ref.y_pred.values)["p_value"])
        rows.append(row)
    table = pd.DataFrame(rows)
    save_table(table.round(4), cfg, "ablation_table")
    print("\n" + table.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    t = table.iloc[::-1]
    ax.barh(t.variant, t.macro_f1_mean, xerr=t.macro_f1_sd.fillna(0), color=["#2b8cbe" if v == "full" else "#bdbdbd" for v in t.variant])
    ax.set_xlabel("Macro-F1 (mean ± SD, spatial CV)")
    ax.set_xlim(max(0, np.nanmin(t.macro_f1_mean) - 0.1), 1); ax.set_title("Ablation study (Transformer)")
    savefig(fig, cfg, "fig_ablation")


def lomo(df):
    print("\n Robustness: leave-one-mine-out")
    res = [run_cv(m, df, cfg, fold_col="mine_group", verbose=False) for m in ["xgboost", "transformer"]]
    met = pd.concat([r["metrics"] for r in res]).rename(columns={"fold": "held_out_mine"})
    save_table(met, cfg, "lomo_results")
    table = met.groupby(["held_out_mine", "model"]).macro_f1.mean().unstack()
    table.loc["MEAN"] = table.mean()
    save_table(table.round(3).reset_index(), cfg, "lomo_table")
    print(table.round(3).to_string())
    fig, ax = plt.subplots(figsize=(7, 4))
    table.drop("MEAN").plot.bar(ax=ax)
    ax.set_ylabel("Macro-F1 on the held-out mine"); ax.set_title("Leave-one-mine-out"); ax.set_ylim(0, 1)
    plt.xticks(rotation=30)
    savefig(fig, cfg, "fig_lomo")


def temporal(df25, df18):
    print(f"\n Robustness: Train on {D['label_year']}, Test on {D['test_year']}")
    y18 = df18["class"].map(class_to_id(cfg)).values
    rows = []
    for name in ["rule", "random_forest", "xgboost", "lstm", "transformer"]:
        seeds = [0] if name == "rule" else cfg["deep"]["seeds"]
        for seed in seeds:
            bundle = train_final(name, df25, cfg, seed=seed)
            pred, _, _ = predict_bundle(bundle, df18, cfg)
            rows.append({"model": name, "seed": seed, **classification_metrics(y18, pred, N_CLASSES, only_present=True)})
            if seed == seeds[0] and name != "rule":
                joblib.dump(bundle, MODELS / f"final_{name}.joblib")
    t = pd.DataFrame(rows)
    save_table(t, cfg, "temporal_test_2018")
    summ = t.groupby("model")[["macro_f1", "accuracy"]].agg(["mean", "std"]).round(3)
    p = TABLES / "cv_results.csv"
    if p.exists():      
        summ[("cv_2025", "macro_f1")] = pd.read_csv(p).groupby("model").macro_f1.mean().round(3)
    print(summ.to_string())


def corrupt(test_df, k, rng):
    t = test_df.copy()
    if k == 0:
        return t
    for i in range(len(t)):
        cols = [month_col(v, m) for m in rng.choice(D["months"], k, replace=False) for v in spectral_vars(cfg)]
        t.iloc[i, t.columns.get_indexer(cols)] = np.nan
    return interpolate_months(t, cfg, variables=spectral_vars(cfg))


def missing_months(df):
    print("\n Robustness: Missing/Cloudy months in the test data")
    rng = np.random.default_rng(0)
    rows = []
    for name in ["xgboost", "transformer"]:
        for fold in sorted(df.fold.unique()):
            tr, te = df[df.fold != fold], df[df.fold == fold]
            bundle = fit_model(name, tr, cfg, variant(cfg), seed=0)
            y = te["class"].map(class_to_id(cfg)).values
            for k in cfg["robustness"]["missing_months"]:
                pred, _, _ = predict_bundle(bundle, corrupt(te, k, rng), cfg)
                rows.append({"model": name, "fold": fold, "months_missing": k, **classification_metrics(y, pred, N_CLASSES)})
    r = pd.DataFrame(rows)
    save_table(r, cfg, "missing_months")
    print(r.groupby(["model", "months_missing"]).macro_f1.agg(["mean", "std"]).round(3).to_string())
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, g in r.groupby("model"):
        mm = g.groupby("months_missing").macro_f1
        ax.errorbar(mm.mean().index, mm.mean(), yerr=mm.std(), marker="o", capsize=3, label=name)
    ax.set_xlabel(f"Number of months missing (of {len(D['months'])})"); ax.set_ylabel("Macro-F1")
    ax.set_title("Robustness to missing (cloudy) months"); ax.legend()
    savefig(fig, cfg, "fig_missing_months")


def part_robustness():
    print("Robustness and Generalisation")
    df25, df18 = load_dataset(), load_dataset(D["test_year"])
    lomo(df25)
    temporal(df25, df18)
    missing_months(df25)


def error_analysis(df):
    print("\n Error Analysis")
    p = TABLES / "oof_predictions.csv"
    oof = pd.read_csv(p)
    oof = oof[(oof.model == "transformer") & (oof.seed == oof.seed.min())]
    o = oof.merge(df[["point_id", "lon", "lat", "mine_group", "confidence"]], on="point_id")
    cm = confusion(o.y_true, o.y_pred, N_CLASSES)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm / cm.sum(1, keepdims=True).clip(min=1), annot=cm, fmt="d", cmap="Blues", xticklabels=CLS, yticklabels=CLS, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Transformer: counts (colour = row share)")
    savefig(fig, cfg, "fig_confusion_normalised")

    tp = np.diag(cm)                      
    save_table(pd.DataFrame({"class": CLS, "true_positive": tp, "false_positive": cm.sum(axis=0) - tp, "false_negative": cm.sum(axis=1) - tp}), cfg, "fp_fn_per_class")
    pairs = [(CLS[i], CLS[j], cm[i, j]) for i in range(N_CLASSES) for j in range(N_CLASSES) if i != j and cm[i, j] > 0]
    pairs = pd.DataFrame(pairs, columns=["true", "predicted", "count"]).sort_values("count", ascending=False)
    save_table(pairs, cfg, "confused_pairs")
    print("most confused pairs:\n" + pairs.head(5).to_string(index=False))

    wrong = o[o.y_true != o.y_pred].copy()
    wrong["true_class"] = [CLS[i] for i in wrong.y_true]
    wrong["predicted_class"] = [CLS[i] for i in wrong.y_pred]
    wrong = wrong.sort_values("p_max", ascending=False)  
    save_table(wrong[["point_id", "lon", "lat", "mine_group", "true_class", "predicted_class", "p_max", "confidence"]], cfg, "errors_for_review")
    print(f"{len(wrong)} wrong points listed in errors_for_review.csv.")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(o.lon, o.lat, s=4, c="lightgrey", label="correct")
    ax.scatter(wrong.lon, wrong.lat, s=10, c="red", label="wrong")
    ax.legend(); ax.set_title("Where does the model make mistakes?")
    savefig(fig, cfg, "fig_error_map")


def shap_classifier(df):
    print("\n SHAP Explainability for Most Useful Inputs (XGBoost)")
    v = variant(cfg)
    bundle = train_final("xgboost", df, cfg, seed=0)
    xs, xt, _ = make_arrays(df, cfg, v)
    X = pd.DataFrame(flat(xs, xt), columns=flat_feature_names(cfg, v))
    sample = X.sample(min(500, len(X)), random_state=0)
    sv = bundle["model"].get_booster().predict(xgboost.DMatrix(sample.values), pred_contribs=True)
    sv = sv[..., :-1]
    if sv.ndim == 3:
        sv = np.transpose(sv, (0, 2, 1))
    imp = pd.Series(np.abs(sv).mean(axis=(0, 2)), index=sample.columns).sort_values(ascending=False)
    save_table(imp.rename_axis("feature").reset_index(name="mean_abs_shap"), cfg, "shap_importance_classifier")

    variables = v["spectral"] + D["weather"]     
    grid = pd.DataFrame([[imp.get(month_col(var, m), 0) for m in v["months"]] for var in variables], index=variables, columns=MONTH_NAMES[:len(v["months"])])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.heatmap(grid, cmap="viridis", annot=True, fmt=".2f", annot_kws={"size": 7}, ax=ax)
    ax.set_title("Mean |SHAP| per variable and month (XGBoost classifier)")
    savefig(fig, cfg, "fig_shap_month_variable")
    fig, ax = plt.subplots(figsize=(6, 5))
    imp.head(20)[::-1].plot.barh(ax=ax)
    ax.set_xlabel("mean |SHAP|"); ax.set_title("Top 20 features")
    savefig(fig, cfg, "fig_shap_classifier_bar")
    print("top features:", ", ".join(imp.head(8).index))


def recovery_features():
    p = PROC / "points_recovery.csv"
    pts = pd.read_csv(p)
    pts = pts[(pts.area_type == "mine") & ~pts["class"].isin(D["exclude_from_recovery"])]
    years = D["years"]
    pts = pts.assign(mean_precip=pts[[f"precip_{y}" for y in years]].mean(axis=1), mean_temp=pts[[f"temp_{y}" for y in years]].mean(axis=1), ndvi_start=pts[[f"NDVI_{y}" for y in years[:2]]].mean(axis=1))
    return pts


def shap_drivers():
    print("\n SHAP Explainability for Recovery Speed Factors (Sen's Slope)")
    feats = STATIC_MODEL_COLS + ["mean_precip", "mean_temp", "ndvi_start"]
    pts = recovery_features().dropna(subset=["sen_slope"]).dropna(subset=feats)
    X, y = pts[feats], pts["sen_slope"]
    xgb = lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)

    rows = []                                     
    for k in sorted(pts.fold.unique()):
        tr, te = pts.fold != k, pts.fold == k
        for name, model in [("linear_regression", LinearRegression()), ("xgboost", xgb())]:
            pr = model.fit(X[tr], y[tr]).predict(X[te])
            rows.append({"model": name, "fold": k, "r2": r2_score(y[te], pr), "rmse": rmse(y[te], pr)})
    cvr = pd.DataFrame(rows)
    save_table(cvr, cfg, "drivers_cv")
    print(cvr.groupby("model")[["r2", "rmse"]].agg(["mean", "std"]).round(4).to_string())

    c = xgb().fit(X, y).get_booster().predict(xgboost.DMatrix(X), pred_contribs=True)
    sv = shap.Explanation(values=c[:, :-1], base_values=c[:, -1], data=X.values, feature_names=feats)
    imp = pd.Series(np.abs(sv.values).mean(0), index=feats).sort_values(ascending=False)
    save_table(imp.rename_axis("feature").reset_index(name="mean_abs_shap"), cfg, "shap_importance_drivers")
    plt.figure(); shap.plots.beeswarm(sv, show=False); plt.title("SHAP summary: drivers of recovery speed")
    savefig(plt.gcf(), cfg, "fig_shap_drivers_beeswarm")
    plt.figure(); shap.plots.bar(sv, show=False)
    savefig(plt.gcf(), cfg, "fig_shap_drivers_bar")
    plt.figure(); shap.plots.scatter(sv[:, imp.index[0]], show=False)
    savefig(plt.gcf(), cfg, f"fig_shap_dependence_{imp.index[0]}")
    print("ranking:", ", ".join(imp.index))


def part_explain():
    print("Error Analysis & Explainability")
    df = load_dataset()
    error_analysis(df)
    shap_classifier(df)
    shap_drivers()


def load_map_model():
    name = cfg["maps"]["model"]
    p = MODELS / f"final_{name}.joblib"
    if p.exists():
        return joblib.load(p)
    return train_final(name, load_dataset(), cfg, seed=0)


def clean_grid(g):
    g = nodata_to_nan(g, cfg)
    g = g[~g[all_monthly_columns(cfg, spectral_vars(cfg))].isna().all(axis=1)].copy()
    g = interpolate_months(g, cfg)
    w = all_monthly_columns(cfg, D["weather"])
    g[w] = g.groupby("mine_group")[w].transform(lambda s: s.fillna(s.median()))
    g = add_aspect_components(g.dropna(subset=D["static"]))
    g["grid_id"] = g.lon.round(5).astype(str) + "_" + g.lat.round(5).astype(str)
    return g


def part_maps():
    print("Maps Transition")
    ha_per_point = (D["grid_scale_m"] ** 2) / 10_000
    bundle = load_map_model()
    preds = []
    for y in D["years"]:
        p = RAW / f"grid_features_{y}.csv"
        g = clean_grid(pd.read_csv(p))
        pred, conf, _ = predict_bundle(bundle, g, cfg)
        preds.append(pd.DataFrame({"grid_id": g.grid_id, "lon": g.lon, "lat": g.lat, "mine_group": g.mine_group, "year": y, "class": [CLS[i] for i in pred], "confidence": conf}))
    pr = pd.concat(preds, ignore_index=True)
    pr.to_csv(PROC / "grid_predictions.csv", index=False)

    area = pr.groupby(["year", "class"]).size().unstack(fill_value=0).reindex(columns=CLS, fill_value=0) * ha_per_point
    save_table(area.reset_index(), cfg, "class_area_by_year")
    print("\nArea per class (ha):\n" + area.round(0).to_string())

    first, last = D["years"][0], D["years"][-1]
    a = pr[pr.year == first].set_index("grid_id")["class"]
    b = pr[pr.year == last].set_index("grid_id")["class"]
    common = a.index.intersection(b.index)
    tm = pd.crosstab(a[common], b[common]).reindex(index=CLS, columns=CLS, fill_value=0) * ha_per_point
    tm.index.name, tm.columns.name = f"{first}", f"{last}"
    save_table(tm.reset_index(), cfg, "transition_matrix_ha")
    tp = tm.div(tm.sum(axis=1).replace(0, np.nan), axis=0).mul(100).round(1)
    save_table(tp.reset_index(), cfg, "transition_matrix_percent")
    print(f"\nTransitions {first} -> {last} (% of each {first} class):\n" + tp.to_string())
    veg = [c for c in ["sparse_veg", "grass_shrub", "forest"] if c in tp.columns]
    if "bare" in tp.index:
        print(f"\n  -> {tp.loc['bare', veg].sum():.1f}% of land that was bare in {first} is vegetated in {last}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.stackplot(area.index, area.T.values, labels=CLS, colors=PALETTE)
    ax.set_ylabel("Area (ha)"); ax.set_title("Mapped land cover on mine land per year")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    savefig(fig, cfg, "fig_class_area_by_year")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, y in zip(axes, [first, last]):
        for c, col in zip(CLS, PALETTE):
            t = pr[(pr.year == y) & (pr["class"] == c)]
            ax.scatter(t.lon, t.lat, s=2, c=col, label=c)
        ax.set_title(str(y)); ax.set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude"); axes[1].legend(markerscale=5, fontsize=8, loc="upper right")
    savefig(fig, cfg, "fig_maps_first_last_year")


def build_forecast_samples(pts, h):
    rows = []
    for t in D["years"][h:]:
        lags = {f"{v.lower()}_lag{k}": pts[f"{v}_{t - k}"].values
                for k in range(h, 0, -1) for v in ("NDVI", "precip", "temp")}      
        rows.append(pd.DataFrame({"point_id": pts.point_id, "target_year": t, "y": pts[f"NDVI_{t}"], **lags, **{c: pts[c].values for c in STATIC_MODEL_COLS}}))
    return pd.concat(rows, ignore_index=True).dropna()


def reg_metrics(y, p, persist_rmse):
    r = rmse(y, p)
    return {"rmse": r, "mae": mean_absolute_error(y, p), "r2": r2_score(y, p), "RMSE skill score (vs. persistence)": 1 - r / persist_rmse}

def lstm_forecast(tr, te, seed, h):
    set_seed(seed)
    def arr(d):
        seq = np.stack([d[[f"ndvi_lag{k}", f"precip_lag{k}", f"temp_lag{k}"]].values for k in range(h, 0, -1)], axis=1)
        return seq.astype(np.float32), d[STATIC_MODEL_COLS].values.astype(np.float32)
    xs, xt = arr(tr)
    mu_s, sd_s, mu_t, sd_t = xs.mean((0, 1)), xs.std((0, 1)) + 1e-6, xt.mean(0), xt.std(0) + 1e-6 
    norm = lambda a, b: (torch.tensor((a - mu_s) / sd_s), torch.tensor((b - mu_t) / sd_t))
    Xs, Xt = norm(xs, xt)
    Ts, Tt = norm(*arr(te))
    y = torch.tensor(tr.y.values, dtype=torch.float32)
    model = LSTMRegressor(3, len(STATIC_MODEL_COLS)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(60):
        model.train()
        perm = torch.randperm(len(y))
        for i in range(0, len(y), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(Xs[idx].to(DEVICE), Xt[idx].to(DEVICE)), y[idx].to(DEVICE))
            loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return model(Ts.to(DEVICE), Tt.to(DEVICE)).cpu().numpy()


def part_forecast():
    print("Vegetation (NDVI) Forecast")
    F = cfg["forecast"]
    h = F["history_years"]
    s = build_forecast_samples(recovery_features(), h)
    tr, te = s[s.target_year <= F["last_train_target_year"]], s[s.target_year > F["last_train_target_year"]]

    preds = {"persistence": te["ndvi_lag1"].values}
    lag_cols = [f"ndvi_lag{k}" for k in range(h, 0, -1)]
    coef = np.polyfit(np.arange(h), te[lag_cols].values.T, 1)     
    preds["linear_trend"] = np.clip(coef[0] * h + coef[1], -1, 1)
    feats = [c for c in s.columns if c not in ("point_id", "target_year", "y")]
    xgb_p, lstm_p = [], []
    for seed in cfg["deep"]["seeds"]:
        xgb = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=seed)
        xgb_p.append(xgb.fit(tr[feats], tr.y).predict(te[feats]))
        lstm_p.append(lstm_forecast(tr, te, seed, h))
    preds["xgboost"], preds["lstm"] = np.mean(xgb_p, axis=0), np.mean(lstm_p, axis=0)

    pers_rmse = rmse(te.y, preds["persistence"])
    res = pd.DataFrame([{"model": k, **reg_metrics(te.y, v, pers_rmse)} for k, v in preds.items()])
    sd = lambda ps: np.std([rmse(te.y, q) for q in ps], ddof=1) if len(ps) > 1 else np.nan   
    res["rmse_sd_over_seeds"] = res.model.map({"xgboost": sd(xgb_p), "lstm": sd(lstm_p)})
    save_table(res.round(4), cfg, "forecast_results")
    print("\n" + res.round(4).to_string(index=False))
    in_year = lambda y: (te.target_year == y).values
    by_year = pd.DataFrame([{"target_year": y, "model": k, "rmse": rmse(te.y[in_year(y)], v[in_year(y)])}
                            for y in sorted(te.target_year.unique()) for k, v in preds.items()])
    save_table(by_year.round(4), cfg, "forecast_by_year")

    fig, axes = plt.subplots(1, len(preds), figsize=(4 * len(preds), 4), sharex=True, sharey=True)
    for ax, (k, v) in zip(axes, preds.items()):
        ax.scatter(te.y, v, s=3, alpha=0.4)
        lim = [min(te.y.min(), v.min()), max(te.y.max(), v.max())]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_title(f"{k}\nRMSE={rmse(te.y, v):.3f}"); ax.set_xlabel("observed NDVI")
    axes[0].set_ylabel("predicted NDVI")
    savefig(fig, cfg, "fig_forecast_scatter")


PARTS = {"ablation": part_ablation, "robustness": part_robustness, "explain": part_explain, "maps": part_maps, "forecast": part_forecast}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=list(PARTS))
    a = ap.parse_args()
    t0 = time.time()
    for name, fn in PARTS.items():
        if a.part in (None, name):
            fn()
    print(f"\n Competed Evaluation in {(time.time() - t0) / 60:.1f} min.")
