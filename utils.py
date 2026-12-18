from __future__ import annotations
import os
import random
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, precision_recall_fscore_support, confusion_matrix)

ROOT = Path(__file__).resolve().parent

def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, rel in cfg["paths"].items():
        p = ROOT / rel
        if not p.suffix:                 
            p.mkdir(parents=True, exist_ok=True)
        cfg["paths"][key] = p
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def month_col(var: str, month: int) -> str:
    return f"{var}_m{month:02d}"


def spectral_vars(cfg: dict) -> list[str]: 
    return cfg["data"]["bands"] + cfg["data"]["indices"]


def all_monthly_columns(cfg: dict, variables=None, months=None) -> list[str]:
    variables = variables or spectral_vars(cfg) + cfg["data"]["weather"]
    months = months or cfg["data"]["months"]
    return [month_col(v, m) for v in variables for m in months]


STATIC_MODEL_COLS = ["elevation", "slope", "northness", "eastness"]

def class_names(cfg: dict) -> list[str]:
    return cfg["data"]["classes"]


def class_to_id(cfg: dict) -> dict:
    return {c: i for i, c in enumerate(class_names(cfg))}


def nodata_to_nan(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    num = df.select_dtypes(include=[np.number]).columns
    df[num] = df[num].mask(df[num] <= cfg["data"]["nodata"] + 1e-6)
    return df


def interpolate_months(df: pd.DataFrame, cfg: dict, variables=None, months=None) -> pd.DataFrame:
    # KNN Imputer Alternative (NaN Clouds Fill)
    df = df.copy()
    variables = variables or spectral_vars(cfg) + cfg["data"]["weather"]
    months = months or cfg["data"]["months"]
    for v in variables:
        cols = [month_col(v, m) for m in months]
        block = df[cols].T  
        block = block.interpolate(method="linear", limit_direction="both")
        df[cols] = block.T.values
    return df


def add_aspect_components(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rad = np.deg2rad(df["aspect"].astype(float))
    df["northness"] = np.cos(rad)
    df["eastness"] = np.sin(rad)
    return df


def lonlat_to_xy(lon, lat):
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    lat0 = np.deg2rad(np.nanmean(lat))
    r = 6_371_000.0
    x = r * np.deg2rad(lon) * np.cos(lat0)
    y = r * np.deg2rad(lat)
    return x, y


def classification_metrics(y_true, y_pred, n_classes: int, only_present: bool = False) -> dict:
    labels = sorted(set(np.asarray(y_true).tolist())) if only_present else list(range(n_classes))
    return {"accuracy": accuracy_score(y_true, y_pred), "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), "kappa": cohen_kappa_score(y_true, y_pred, labels=labels)}


def per_class_report(y_true, y_pred, names: list[str]) -> pd.DataFrame:
    labels = list(range(len(names)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"class": names, "precision": p, "recall": r, "f1": f, "support": s})


def confusion(y_true, y_pred, n_classes: int, normalize=None):
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes)), normalize=normalize)


def mean_sd(series: pd.Series, digits: int = 3) -> str:
    return f"{series.mean():.{digits}f} ± {series.std(ddof=1) if len(series) > 1 else 0:.{digits}f}"


def savefig(fig, cfg: dict, name: str) -> Path:
    path = cfg["paths"]["figures"] / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def save_table(df: pd.DataFrame, cfg: dict, name: str, index: bool = False) -> Path:
    path = cfg["paths"]["tables"] / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


def require(path: Path, hint: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"Missing {path}. {hint}")


def mcnemar(y, pred_a, pred_b) -> dict:
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))    
    c = int(np.sum(~a_ok & b_ok))     
    n = b + c
    if n == 0:
        return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": 1.0}
    if n < 25:                         
        p = stats.binomtest(min(b, c), n, 0.5).pvalue
    else:                              
        chi2 = (abs(b - c) - 1) ** 2 / n
        p = 1 - stats.chi2.cdf(chi2, 1)
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}


def paired_bootstrap_f1_diff(y, pred_a, pred_b, n_classes, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    labels = list(range(n_classes))
    f = lambda yy, pp: f1_score(yy, pp, labels=labels, average="macro", zero_division=0)
    diff = f(y, pred_a) - f(y, pred_b)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        boots.append(f(y[i], pred_a[i]) - f(y[i], pred_b[i]))
    return diff, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
warnings.filterwarnings("ignore", category=FutureWarning)