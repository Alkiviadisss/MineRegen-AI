import argparse
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedGroupKFold
from utils import (add_aspect_components, all_monthly_columns, class_names, interpolate_months,
                   load_config, lonlat_to_xy, month_col, nodata_to_nan, save_table, spectral_vars)

cfg = load_config()
D, S = cfg["data"], cfg["data"]["sampling"]
RAW, PROC = cfg["paths"]["raw"], cfg["paths"]["processed"]
SEED = cfg["project"]["random_seed"]
VARS = D["bands"] + D["indices"]        
NODATA = D["nodata"]
UTM = "EPSG:32634"                        
ERA5 = "ECMWF/ERA5_LAND/MONTHLY_AGGR"


def init_ee():
    import ee
    ee.Authenticate()
    ee.Initialize(project=cfg["project"]["gee_project"])
    with open(cfg["paths"]["study_area"], encoding="utf-8") as f:
        polygons = json.load(f)["features"]
    fc = ee.FeatureCollection([
        ee.Feature(ee.Geometry(p["geometry"]), {k: p["properties"][k] for k in ("name", "area_type", "mine_group")})
        for p in polygons])
    return ee, polygons, fc.geometry().bounds()


def s2_clear(ee, region, start, end):
    def mask(img):
        clear = img.select("cs").gte(D["cloud_score_threshold"])
        out = img.updateMask(clear).select(D["bands"]).divide(10000)   
        return ee.Image(out.copyProperties(img, ["system:time_start"]))
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(start, end)
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    return s2.linkCollection(cs, ["cs"]).map(mask)


def add_indices(ee, img):
    ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    ndmi = img.normalizedDifference(["B8", "B11"]).rename("NDMI")
    bsi = img.expression("((S + R) - (N + B)) / ((S + R) + (N + B))", {"S": img.select("B11"), "R": img.select("B4"), "N": img.select("B8"), "B": img.select("B2")}).rename("BSI")
    return img.addBands([ndvi, ndmi, bsi])


def or_empty(ee, col, img, names):
    empty = ee.Image.constant([0] * len(names)).rename(names).updateMask(ee.Image(0))
    return ee.Image(ee.Algorithms.If(col.size().gt(0), img, empty))


def monthly_s2(ee, region, year, month):
    start = ee.Date.fromYMD(year, month, 1)
    col = s2_clear(ee, region, start, start.advance(1, "month"))
    img = add_indices(ee, col.median()).select(VARS)
    return or_empty(ee, col, img, VARS).rename([month_col(v, month) for v in VARS])


def monthly_weather(ee, year, month):
    start = ee.Date.fromYMD(year, month, 1)
    col = ee.ImageCollection(ERA5).filterDate(start, start.advance(1, "month"))
    img = ee.Image(col.first())
    precip = img.select("total_precipitation_sum").multiply(1000)   
    temp = img.select("temperature_2m").subtract(273.15)             
    names = [month_col("precip", month), month_col("temp", month)]
    return or_empty(ee, col, precip.addBands(temp).rename(names), names)


def terrain(ee):
    dem_col = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM")
    dem = dem_col.mosaic().setDefaultProjection(dem_col.first().projection()).rename("elevation")
    return dem.addBands(ee.Terrain.slope(dem).rename("slope")).addBands(ee.Terrain.aspect(dem).rename("aspect"))


def feature_stack(ee, region, year):
    imgs = ([monthly_s2(ee, region, year, m) for m in D["months"]] + [monthly_weather(ee, year, m) for m in D["months"]] + [terrain(ee)])
    return ee.Image.cat(imgs).unmask(NODATA).toFloat()


def feature_names():
    return ([month_col(v, m) for m in D["months"] for v in VARS] + [month_col(w, m) for m in D["months"] for w in D["weather"]] + D["static"])


def sample_points(ee, stack, df):
    points = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]), {"point_id": r.point_id}) for r in df.itertuples()])
    return stack.sampleRegions(collection=points, properties=["point_id"], scale=10, tileScale=4, geometries=False)


def tag(fc, props):
    return fc.map(lambda f: f.set({**props, "lon": f.geometry().coordinates().get(0), "lat": f.geometry().coordinates().get(1)}))


def export_table(ee, fc, name, selectors):
    task = ee.batch.Export.table.toDrive(collection=fc, description=name, folder=cfg["project"]["drive_folder"], fileNamePrefix=name, fileFormat="CSV", selectors=selectors)
    task.start()


def step_points():
    ee, polygons, _ = init_ee()
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("wc_hint")
    parts = []
    for i, ft in enumerate(polygons):
        p = ft["properties"]
        n = S["points_per_class_per_mine_polygon"] if p["area_type"] == "mine" else S["points_per_class_per_reference_polygon"]
        pts = wc.stratifiedSample(numPoints=n, classBand="wc_hint", region=ee.Geometry(ft["geometry"]), scale=10, seed=SEED + i, geometries=True)
        parts.append(tag(pts, {"polygon": p["name"], "area_type": p["area_type"], "mine_group": p["mine_group"]}))
    export_table(ee, ee.FeatureCollection(parts).flatten(), "points_raw", ["lon", "lat", "polygon", "area_type", "mine_group", "wc_hint"])


def step_label_sheet():
    raw = pd.read_csv(RAW / "points_raw.csv").sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    raw.insert(0, "point_id", [f"P{i:05d}" for i in range(1, len(raw) + 1)])
    raw["class"] = ""       
    raw["confidence"] = ""     
    raw["notes"] = ""
    out = RAW / f"labels_{D['label_year']}_TEMPLATE.csv"
    raw.to_csv(out, index=False)


def step_features(year):
    ee, _, region = init_ee()
    stack = feature_stack(ee, region, year)
    samples = sample_points(ee, stack, pd.read_csv(RAW / f"labels_{year}.csv"))
    export_table(ee, samples, f"features_{year}", ["point_id"] + feature_names())


def step_summer():
    ee, _, region = init_ee()
    sm = D["summer_months"]
    imgs = []
    for y in D["years"]:
        s2 = s2_clear(ee, region, ee.Date.fromYMD(y, sm[0], 1), ee.Date.fromYMD(y, sm[-1], 1).advance(1, "month"))
        era = ee.ImageCollection(ERA5).filterDate(ee.Date.fromYMD(y, 3, 1), ee.Date.fromYMD(y, 9, 1))
        imgs += [s2.map(lambda i: i.normalizedDifference(["B8", "B4"])).median().rename(f"NDVI_{y}"),
                 era.select("total_precipitation_sum").sum().multiply(1000).rename(f"precip_{y}"), 
                 era.select("temperature_2m").mean().subtract(273.15).rename(f"temp_{y}")]         
    names = [f"{v}_{y}" for y in D["years"] for v in ("NDVI", "precip", "temp")]
    stack = ee.Image.cat(imgs).unmask(NODATA).toFloat()
    samples = sample_points(ee, stack, pd.read_csv(RAW / f"labels_{D['label_year']}.csv"))
    export_table(ee, samples, "ndvi_summer", ["point_id"] + names)


def step_grid(years):
    ee, polygons, region = init_ee()
    mines = [ft for ft in polygons if ft["properties"]["area_type"] == "mine"]
    for y in years:
        stack = feature_stack(ee, region, y)
        parts = []
        for ft in mines:
            pts = stack.sample(region=ee.Geometry(ft["geometry"]), scale=D["grid_scale_m"], projection=ee.Projection(UTM), geometries=True, tileScale=4)
            parts.append(tag(pts, {"mine_group": ft["properties"]["mine_group"]}))
        export_table(ee, ee.FeatureCollection(parts).flatten(), f"grid_features_{y}", ["lon", "lat", "mine_group"] + feature_names())


def load_year(year: int) -> pd.DataFrame:
    lab_p, feat_p = RAW / f"labels_{year}.csv", RAW / f"features_{year}.csv"
    labels = pd.read_csv(lab_p)
    df = labels.merge(pd.read_csv(feat_p), on="point_id", how="inner", validate="one_to_one")
    if len(df) < len(labels):
        print(f"  WARNING: {len(labels) - len(df)} labelled points had no features")
    return df


def check_labels(df: pd.DataFrame, log: list, year: int) -> pd.DataFrame:
    df["class"] = df["class"].astype(str).str.strip()
    bad = ~df["class"].isin(class_names(cfg))
    log.append({"year": year, "rule": "unknown or empty class", "removed": int(bad.sum())})
    return df[~bad].copy()


def remove_near_duplicates(df: pd.DataFrame, log: list, year: int) -> pd.DataFrame:
    x, y = lonlat_to_xy(df["lon"], df["lat"])
    pairs = cKDTree(np.c_[x, y]).query_pairs(r=S["min_distance_m"])
    drop = {max(i, j) for i, j in pairs}          
    log.append({"year": year, "rule": f"closer than {S['min_distance_m']} m to another point", "removed": len(drop)})
    return df.drop(df.index[list(drop)])


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"variable": v, "month": m, "pct_missing": 100 * df[month_col(v, m)].isna().mean()}
                         for v in spectral_vars(cfg) + D["weather"] for m in D["months"]])


def fill_missing(df: pd.DataFrame, log: list, year: int) -> pd.DataFrame:
    all_missing = df[all_monthly_columns(cfg, spectral_vars(cfg))].isna().all(axis=1)  
    log.append({"year": year, "rule": "no cloud-free month at all", "removed": int(all_missing.sum())})
    df = interpolate_months(df[~all_missing].copy(), cfg)
    wcols = all_monthly_columns(cfg, D["weather"])
    df[wcols] = df.groupby("mine_group")[wcols].transform(lambda s: s.fillna(s.median()))
    df[wcols] = df[wcols].fillna(df[wcols].median())
    static_missing = df[D["static"]].isna().any(axis=1)
    log.append({"year": year, "rule": "missing terrain value", "removed": int(static_missing.sum())})
    return df[~static_missing].copy()


def add_blocks_and_folds(df: pd.DataFrame) -> pd.DataFrame:
    x, y = lonlat_to_xy(df["lon"], df["lat"])
    b = S["block_size_m"]
    df["block_id"] = [f"{int(i)}_{int(j)}" for i, j in zip(np.floor(x / b), np.floor(y / b))]
    sgkf = StratifiedGroupKFold(n_splits=S["n_folds"], shuffle=True, random_state=SEED)
    fold = np.full(len(df), -1)
    for k, (_, test_idx) in enumerate(sgkf.split(df, df["class"], groups=df["block_id"])):
        fold[test_idx] = k
    df["fold"] = fold
    return df


def label_agreement(df: pd.DataFrame) -> None:
    p = RAW / "labels_check.csv"
    if not p.exists():
        print("WARNING: no labels_check.csv file found")
        return
    m = df[["point_id", "class"]].merge(pd.read_csv(p).rename(columns={"class": "class_test"}), on="point_id")
    kappa = cohen_kappa_score(m["class"], m["class_test"])
    agree = (m["class"] == m["class_test"]).mean()
    save_table(pd.DataFrame([{"n_points": len(m), "percent_agreement": 100 * agree, "cohens_kappa": kappa}]), cfg, "label_agreement")
    print(f"  label agreement: {100*agree:.1f}%  kappa = {kappa:.3f}")


def build(year: int, with_folds: bool, log: list) -> pd.DataFrame:
    print(f"\n {year} dataset builded")
    df = load_year(year)
    n0 = len(df)
    df = nodata_to_nan(df, cfg)
    df = check_labels(df, log, year)
    if with_folds:
        low = df["confidence"].astype(float) < S["min_confidence"]
        df[low].to_csv(PROC / f"low_confidence_{year}.csv", index=False)
        log.append({"year": year, "rule": f"confidence < {S['min_confidence']}", "removed": int(low.sum())})
        df = df[~low].copy()
        missing_summary(df).to_csv(PROC / "missing_summary.csv", index=False)
    df = remove_near_duplicates(df, log, year)
    df = fill_missing(df, log, year)
    df = add_aspect_components(df)
    if with_folds:
        df = add_blocks_and_folds(df)
    return df.reset_index(drop=True)


def step_build():
    print("Building the Clean Dataset...")
    log = []
    d25 = build(D["label_year"], with_folds=True, log=log)
    d18 = build(D["test_year"], with_folds=False, log=log)
    overlap = d18["point_id"].isin(d25["point_id"]).mean()
    print(f"\n  {100*overlap:.0f}% of 2018 points are also 2025 points (same place, different year)")

    counts = d25["class"].value_counts().reindex(class_names(cfg), fill_value=0)
    print("\n  points per class (2025):\n" + counts.to_string())
    fold_table = pd.crosstab(d25["fold"], d25["class"]).reindex(columns=class_names(cfg), fill_value=0)
    print("\n  class counts per fold (every fold should contain every class):\n" + fold_table.to_string())

    d25.to_csv(PROC / f"dataset_{D['label_year']}.csv", index=False)
    d18.to_csv(PROC / f"dataset_{D['test_year']}.csv", index=False)
    pd.DataFrame(log).to_csv(PROC / "cleaning_log.csv", index=False)
    save_table(fold_table.reset_index(), cfg, "fold_class_counts")
    label_agreement(d25)
    print("\n Dataset Building Completed \n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", default="build", choices=["points", "label-sheet", "features", "summer", "grid", "build"])
    ap.add_argument("--year", type=int)
    a = ap.parse_args()
    steps = {"points": step_points, "label-sheet": step_label_sheet, "features": lambda: step_features(a.year or D["label_year"]), "summer": step_summer, "grid": lambda: step_grid([a.year] if a.year else D["years"]), "build": step_build}
    steps[a.step]()