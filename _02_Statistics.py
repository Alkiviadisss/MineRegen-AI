import argparse
from itertools import combinations
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymannkendall as mk
import seaborn as sns
from scipy import stats 
from statsmodels.stats.multitest import multipletests
from utils import (STATIC_MODEL_COLS, all_monthly_columns, class_names, load_config, month_col, nodata_to_nan, require, save_table, savefig)

cfg = load_config()
D, ST = cfg["data"], cfg["stats"]
PROC, RAW = cfg["paths"]["processed"], cfg["paths"]["raw"]
CLS = class_names(cfg)
PALETTE = dict(zip(CLS, ["#a6611a", "#dfc27d", "#80cdc1", "#018571", "#2c7bb6", "#7b3294", "#f4a582"]))
YEARS = D["years"]
LAST = YEARS[-1]
rng = np.random.default_rng(cfg["project"]["random_seed"])


def months_mean(df, var, months):
    return df[[month_col(var, m) for m in months]].mean(axis=1)


def load_dataset() -> pd.DataFrame:
    p = PROC / f"dataset_{D['label_year']}.csv"
    return pd.read_csv(p)


def part_eda():
    print("Exploratory Data Analysis")
    df = load_dataset()
    feats = all_monthly_columns(cfg) + STATIC_MODEL_COLS
    summary = {"Labelled points (after cleaning)": len(df), "Mine points": int((df.area_type == "mine").sum()),
        "Reference (never-mined) points": int((df.area_type == "reference").sum()), "Mine groups": df.mine_group.nunique(),
        "Spatial blocks": df.block_id.nunique(), "Classes": len(CLS), "Time steps (months)": len(D["months"]), "Monthly variables": len(D["bands"]) + len(D["indices"]) + len(D["weather"]),
        "Static variables": len(STATIC_MODEL_COLS), "Total input features (flattened)": len(feats), "Target variable": f"land-cover class in {D['label_year']}"}
    
    save_table(pd.DataFrame(list(summary.items()), columns=["item", "value"]), cfg, "dataset_summary")
    cleaning = pd.read_csv(PROC / "cleaning_log.csv")

    dist = df["class"].value_counts().reindex(CLS, fill_value=0).rename_axis("class").reset_index(name="n")
    dist["percent"] = 100 * dist["n"] / dist["n"].sum()
    save_table(dist, cfg, "class_distribution")

    imbalance = dist["n"].max() / max(dist["n"].min(), 1)
    print(f"\nImbalance ratio (largest/smallest class) = {imbalance:.1f}")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(dist["class"], dist["n"], color=[PALETTE[c] for c in dist["class"]])
    for i, (n, pc) in enumerate(zip(dist["n"], dist["percent"])):
        ax.text(i, n, f"{n}\n({pc:.0f}%)", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Number of points"); ax.set_title(f"Class distribution ({D['label_year']} labels)")
    ax.set_ylim(0, dist["n"].max() * 1.25); plt.xticks(rotation=30)
    savefig(fig, cfg, "fig_class_distribution")
    save_table(pd.crosstab(df["mine_group"], df["class"]).reindex(columns=CLS, fill_value=0).reset_index(), cfg, "points_per_mine")

    miss = pd.read_csv(PROC / "missing_summary.csv")
    piv = miss[miss.variable.isin(["NDVI", "precip"])].pivot(index="variable", columns="month", values="pct_missing")
    fig, ax = plt.subplots(figsize=(7, 2.2))
    sns.heatmap(piv, annot=True, fmt=".1f", cmap="Reds", cbar_kws={"label": "% missing"}, ax=ax)
    ax.set_title("Missing values per month before gap filling (Sentinel-2 = clouds)")
    savefig(fig, cfg, "fig_missing_heatmap")

    ndvi = [month_col("NDVI", m) for m in D["months"]]
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in CLS:
        sub = df.loc[df["class"] == c, ndvi]
        mu, sd = sub.mean().values, sub.std().values
        ax.plot(D["months"], mu, marker="o", label=c, color=PALETTE[c])
        ax.fill_between(D["months"], mu - sd, mu + sd, alpha=0.15, color=PALETTE[c])
    ax.set_xticks(D["months"]); ax.set_xticklabels(["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"])
    ax.set_ylabel("NDVI (mean ± 1 SD)"); ax.set_title("Seasonal NDVI profile per class")
    ax.legend(ncol=2, fontsize=8)
    savefig(fig, cfg, "fig_ndvi_seasonal_curves")

    df["NDVI_summer"] = months_mean(df, "NDVI", D["summer_months"])
    df["BSI_summer"] = months_mean(df, "BSI", D["summer_months"])
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, col in zip(axes, ["NDVI_summer", "BSI_summer", "elevation"]):
        sns.boxplot(data=df, x="class", y=col, order=CLS, hue="class", palette=PALETTE, legend=False, ax=ax)
        ax.tick_params(axis="x", rotation=45); ax.set_xlabel("")
    savefig(fig, cfg, "fig_feature_boxplots")

    fig, ax = plt.subplots(figsize=(6, 6))
    for c in CLS:
        ax.scatter(df.lon[df["class"] == c], df.lat[df["class"] == c], s=6, color=PALETTE[c], label=c)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.set_aspect(1 / np.cos(np.deg2rad(df.lat.mean())))
    ax.set_title("Labelled points"); ax.legend(markerscale=3, fontsize=8)
    savefig(fig, cfg, "fig_points_map")

    sm = D["summer_months"][1]
    cols = [month_col(v, sm) for v in D["bands"] + D["indices"]] + ["elevation", "slope"]
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(df[cols].corr(method="spearman"), cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 6}, ax=ax)
    ax.set_title(f"Spearman correlation (month {sm})")
    savefig(fig, cfg, "fig_correlation")


def describe(series: pd.Series) -> dict:
    s = series.dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    return {"n": len(s), "mean": s.mean(), "median": s.median(), "sd": s.std(ddof=1), "variance": s.var(ddof=1),
            "min": s.min(), "q1": q1, "q3": q3, "max": s.max(), "iqr": q3 - q1}


def bootstrap_ci(x, func=np.mean, n=ST["bootstrap_iterations"]):
    x = np.asarray(x)[~np.isnan(x)]      
    if len(x) < 2:
        return np.nan, np.nan
    boots = [func(rng.choice(x, len(x), replace=True)) for _ in range(n)]
    return np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def rank_biserial(u, n1, n2):
    return 2 * u / (n1 * n2) - 1


def mann_kendall(row):
    y = np.array(row, dtype=float)
    y = y[~np.isnan(y)]
    if len(y) < ST["min_years_for_trend"]:
        return np.nan, np.nan, np.nan
    t = mk.original_test(y)
    return t.Tau, t.p, t.slope        


def part_stats():
    print("Running Statistical & Recovery Analysis...")
    df = load_dataset()
    for v in ["NDVI", "NDMI", "BSI"]:
        df[f"{v}_summer"] = months_mean(df, v, D["summer_months"])
    df["precip_season"] = df[[month_col("precip", m) for m in D["months"]]].sum(axis=1)
    df["temp_season"] = months_mean(df, "temp", D["months"])
    desc = pd.DataFrame([{"variable": var, "class": c, **describe(df.loc[df["class"] == c, var])}
                         for var in ["NDVI_summer", "NDMI_summer", "BSI_summer", "elevation", "slope", "precip_season", "temp_season"]
                         for c in CLS])
    save_table(desc.round(4), cfg, "descriptive_stats_by_class")

    mode = df.groupby("mine_group")["class"].agg(lambda s: s.mode().iat[0]).rename("most_common_class")
    save_table(mode.reset_index(), cfg, "mode_class_by_mine")

    ts = nodata_to_nan(pd.read_csv(RAW / "ndvi_summer.csv"), cfg)
    keep = ["point_id", "lon", "lat", "class", "area_type", "mine_group", "block_id", "fold", "elevation", "slope", "northness", "eastness"]
    pts = df[keep].merge(ts, on="point_id", how="inner")
    ndvi_cols = [f"NDVI_{y}" for y in YEARS]
    pts[["mk_tau", "mk_p", "sen_slope"]] = [mann_kendall(r) for r in pts[ndvi_cols].itertuples(index=False)]
    valid = pts["mk_p"].notna()
    pts["mk_p_bh"] = np.nan
    pts.loc[valid, "mk_p_bh"] = multipletests(pts.loc[valid, "mk_p"], method="fdr_bh")[1]
    signif = pts.mk_p_bh < ST["alpha"]
    pts["trend"] = np.select([signif & (pts.sen_slope > 0), signif & (pts.sen_slope < 0)], ["significant greening", "significant browning"], "no significant trend")
    in_recovery = (pts.area_type == "mine") & ~pts["class"].isin(D["exclude_from_recovery"])  # no water, solar
    mine = pts[in_recovery].copy()
    tr_mine = pd.crosstab(mine.mine_group, mine.trend, normalize="index").mul(100).round(1)
    tr_mine["median_sen_slope"] = mine.groupby("mine_group").sen_slope.median().round(4)
    save_table(tr_mine.reset_index(), cfg, "trend_summary_by_mine")

    tr_cls = pd.crosstab(mine["class"], mine.trend, normalize="index").mul(100).round(1)
    save_table(tr_cls.reset_index(), cfg, "trend_summary_by_class")

    print("\n% of mine points per trend (water & solar excluded):")
    print(mine.trend.value_counts(normalize=True).mul(100).round(1).to_string())

    fig, ax = plt.subplots(figsize=(6.5, 6))
    sc = ax.scatter(mine.lon, mine.lat, c=mine.sen_slope, cmap="RdYlGn", vmin=-0.05, vmax=0.05, s=8)
    flat = mine[mine.trend == "no significant trend"]
    ax.scatter(flat.lon, flat.lat, s=1, c="k", alpha=0.4)
    plt.colorbar(sc, label="Sen's slope (NDVI / year)")
    ax.set_title(f"Summer NDVI trend {YEARS[0]}-{LAST} (black dots = not significant)")
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    savefig(fig, cfg, "fig_trend_map")

    ref = pts[pts.area_type == "reference"]
    ref_for_pt = ref.groupby("mine_group")[ndvi_cols].median().reindex(pts.mine_group).fillna(ref[ndvi_cols].median())
    ri_cols = [f"RI_{y}" for y in YEARS]
    pts[ri_cols] = pts[ndvi_cols].values / ref_for_pt.values
    th = ST["recovery_thresholds"]
    pts["recovery_class"] = np.select([pts[f"RI_{LAST}"] >= th["recovered"], pts[f"RI_{LAST}"] >= th["partial"]], ["recovered", "partially recovered"], "limited recovery")
    mine = pts[in_recovery].copy()         

    rec = pd.crosstab(mine.mine_group, mine.recovery_class, normalize="index").mul(100).round(1)
    cis = mine.groupby("mine_group")[f"RI_{LAST}"].apply(lambda s: bootstrap_ci(s.values))
    rec["mean_RI"] = mine.groupby("mine_group")[f"RI_{LAST}"].mean().round(3)
    rec["RI_95CI_low"] = [round(lo, 3) for lo, _ in cis]
    rec["RI_95CI_high"] = [round(hi, 3) for _, hi in cis]
    save_table(rec.reset_index(), cfg, "recovery_summary_by_mine")
    print(f"\nRecovery classes in {LAST} (% points):")
    print(mine.recovery_class.value_counts(normalize=True).mul(100).round(1).to_string())

    ri_year = mine.groupby("mine_group")[ri_cols].mean().T
    ri_year.index = YEARS
    save_table(ri_year.round(3).reset_index(names="year"), cfg, "recovery_index_by_year")

    fig, ax = plt.subplots(figsize=(7, 4))
    for m in ri_year.columns:
        ax.plot(YEARS, ri_year[m], marker="o", label=m)
    ax.axhline(th["recovered"], ls="--", c="g", lw=1); ax.axhline(th["partial"], ls="--", c="orange", lw=1)
    ax.set_ylabel("Mean Recovery Index"); ax.set_title("Recovery Index over time (1 = like reference vegetation)")
    ax.legend(fontsize=8)
    savefig(fig, cfg, "fig_recovery_index_timeseries")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    colors = {"recovered": "#1a9641", "partially recovered": "#fdae61", "limited recovery": "#d7191c"}
    for k, c in colors.items():
        ax.scatter(mine.lon[mine.recovery_class == k], mine.lat[mine.recovery_class == k], s=8, c=c, label=k)
    ax.legend(); ax.set_title(f"Recovery class in {LAST}"); ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    savefig(fig, cfg, "fig_recovery_map")

    tests = []
    veg = mine[mine["class"].isin(["grass_shrub", "forest"])][f"NDVI_{LAST}"].dropna()
    refv = ref[f"NDVI_{LAST}"].dropna()
    question, sizes = f"NDVI {LAST}: vegetated mine land vs reference", {"n1": len(veg), "n2": len(refv)}
    u, pval = stats.mannwhitneyu(veg, refv, alternative="two-sided")
    lo, hi = bootstrap_ci(veg.values, np.median)
    tests.append({"test": "Mann-Whitney U", "question": question, **sizes, "statistic": u, "p_value": pval,
                  "effect_size": rank_biserial(u, len(veg), len(refv)), "effect_size_name": "rank-biserial r",
                  "note": f"median mine={veg.median():.3f} (95% CI {lo:.3f}-{hi:.3f}), median ref={refv.median():.3f}"})

    t, pt = stats.ttest_ind(veg, refv, equal_var=False)
    d = (veg.mean() - refv.mean()) / np.sqrt((veg.var(ddof=1) + refv.var(ddof=1)) / 2)
    tests.append({"test": "Welch t-test", "question": question, **sizes, "statistic": t, "p_value": pt,
                  "effect_size": d, "effect_size_name": "Cohen's d",
                  "note": "compare with Mann-Whitney; prefer it if data are skewed"})

    slopes = {m: g.sen_slope.dropna() for m, g in mine.groupby("mine_group")}
    h, pk = stats.kruskal(*slopes.values())
    n, k = sum(len(s) for s in slopes.values()), len(slopes)
    tests.append({"test": "Kruskal-Wallis", "question": "Sen's slope differs between mines?", "n1": n,
                  "statistic": h, "p_value": pk, "effect_size": (h - k + 1) / (n - k),
                  "effect_size_name": "epsilon squared"})
    
    pairs = list(combinations(sorted(slopes), 2))
    pairwise = [stats.mannwhitneyu(slopes[a], slopes[b]) for a, b in pairs]

    holm = multipletests([p for _, p in pairwise], method="holm")[1]
    for (a, b), (uu, _), ph in zip(pairs, pairwise, holm):
        tests.append({"test": "Mann-Whitney U (pairwise, Holm)", "question": f"Sen's slope {a} vs {b}",
                      "statistic": uu, "p_value": ph, "effect_size": rank_biserial(uu, len(slopes[a]), len(slopes[b])),
                      "effect_size_name": "rank-biserial r", "note": "p already Holm-adjusted"})

    rho, pr = stats.spearmanr(mine.slope, mine.sen_slope, nan_policy="omit")
    tests.append({"test": "Spearman correlation", "question": "terrain slope vs Sen's slope", "n1": len(mine),
                  "statistic": rho, "p_value": pr, "effect_size": rho, "effect_size_name": "rho",
                  "note": "correlation is not causation; see SHAP analysis in _05_Evaluate.py"})
    tst = pd.DataFrame(tests)
    save_table(tst, cfg, "statistical_tests")

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([veg, refv], tick_labels=["vegetated mine land", "reference"])
    ax.set_ylabel(f"Summer NDVI {LAST}"); ax.set_title(f"Mann-Whitney U p = {pval:.2g}")
    savefig(fig, cfg, "fig_ndvi_mine_vs_reference")

    pts.to_csv(PROC / "points_recovery.csv", index=False)
    print("\n Completed. Results saved to processed folder \n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["eda", "stats"])
    a = ap.parse_args()
    if a.part in (None, "eda"):
        part_eda()
    if a.part in (None, "stats"):
        part_stats()
