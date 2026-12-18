from __future__ import annotations
import copy
import io
import psutil
import sys
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
import yaml
from xgboost import XGBClassifier
from utils import (STATIC_MODEL_COLS, class_names, class_to_id, classification_metrics, confusion,
                   load_config, mean_sd, month_col, per_class_report, require, save_table, savefig, set_seed)
from _03_Models import LSTMClassifier, TransformerClassifier, count_parameters

DEEP = {"lstm", "transformer"}
TREES = {"random_forest", "xgboost"}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def variant(cfg: dict, overrides: dict | None = None) -> dict:
    v = {"spectral": cfg["data"]["bands"] + cfg["data"]["indices"], "months": cfg["data"]["months"], "use_weather": True, "use_static": True, "use_pos_enc": True, "blocks": cfg["deep"]["transformer"]["blocks"]}
    v.update(overrides or {})
    return v


def seq_vars(cfg, v):
    return v["spectral"] + (cfg["data"]["weather"] if v["use_weather"] else [])


def make_arrays(df: pd.DataFrame, cfg: dict, v: dict):
    vars_ = seq_vars(cfg, v) 
    x_seq = np.stack([df[[month_col(var, m) for var in vars_]].values for m in v["months"]], axis=1)
    x_static = df[STATIC_MODEL_COLS].values if v["use_static"] else np.zeros((len(df), 0))
    y = df["class"].map(class_to_id(cfg)).values if "class" in df else -np.ones(len(df), dtype=int)
    return x_seq.astype(np.float32), x_static.astype(np.float32), y


def flat(x_seq, x_static):
    return np.concatenate([x_seq.reshape(len(x_seq), -1), x_static], axis=1)


def flat_feature_names(cfg, v):
    names = [month_col(var, m) for m in v["months"] for var in seq_vars(cfg, v)]
    return names + (STATIC_MODEL_COLS if v["use_static"] else [])


class Standardizer:
    def fit(self, x_seq, x_static):
        self.ms, self.ss = x_seq.mean(axis=(0, 1)), x_seq.std(axis=(0, 1)) + 1e-6  
        self.mt, self.st = x_static.mean(axis=0), x_static.std(axis=0) + 1e-6      
        return self
    
    def transform(self, x_seq, x_static):
        return ((x_seq - self.ms) / self.ss).astype(np.float32), ((x_static - self.mt) / self.st).astype(np.float32)


def build_deep(name, n_features, n_static, n_classes, seq_len, cfg, v):
    if name == "transformer":
        t = cfg["deep"]["transformer"]
        return TransformerClassifier(n_features, n_static, n_classes, seq_len, d_model=t["d_model"], heads=t["heads"], blocks=v["blocks"], mlp_dim=t["mlp_dim"], dropout=t["dropout"], use_pos_enc=v["use_pos_enc"])
    return LSTMClassifier(n_features, n_static, n_classes, **cfg["deep"]["lstm"])      


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    counts[counts == 0] = 1.0
    return len(y) / (n_classes * counts)    


def _peak_memory_mb():
    if DEVICE.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    return psutil.Process().memory_info().peak_wset / 1024 ** 2

def train_deep(name, tr, va, cfg, v, seed, n_classes):
    set_seed(seed)
    d = cfg["deep"]
    model = build_deep(name, tr[0].shape[2], tr[1].shape[1], n_classes, tr[0].shape[1], cfg, v).to(DEVICE)
    w = torch.tensor(class_weights(tr[2], n_classes), dtype=torch.float32, device=DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=d["learning_rate"], weight_decay=d["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=d["max_epochs"])
    xs, xt, y = (torch.tensor(a) for a in tr)
    gen = torch.Generator().manual_seed(seed)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_f1, bad, hist = None, -1.0, 0, []
    t0 = time.time()

    for epoch in range(d["max_epochs"]):
        model.train()
        perm = torch.randperm(len(y), generator=gen)
        tot = 0.0

        for i in range(0, len(y), d["batch_size"]):
            idx = perm[i:i + d["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(model(xs[idx].to(DEVICE), xt[idx].to(DEVICE)), y[idx].to(DEVICE))
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sched.step()

        pred, _, vloss = predict_deep(model, va[0], va[1], yv=va[2], loss_fn=loss_fn)
        f1 = classification_metrics(va[2], pred, n_classes)["macro_f1"]
        hist.append({"epoch": epoch + 1, "train_loss": tot / len(y), "val_loss": vloss, "val_macro_f1": f1})

        if f1 > best_f1:
            best_f1, best, bad = f1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= d["patience"]:
                break

    train_time = time.time() - t0
    model.load_state_dict(best)                    
    info = {"train_time_s": train_time, "epochs_run": len(hist), "best_val_macro_f1": best_f1, "peak_memory_mb": _peak_memory_mb()}
    return model, pd.DataFrame(hist), info


@torch.no_grad()
def predict_deep(model, x_seq, x_static, batch=2048, yv=None, loss_fn=None):
    model.eval()
    probs, loss_sum = [], 0.0
    for i in range(0, len(x_seq), batch):
        logits = model(torch.tensor(x_seq[i:i + batch], device=DEVICE), torch.tensor(x_static[i:i + batch], device=DEVICE))
        if loss_fn is not None:
            loss_sum += loss_fn(logits, torch.tensor(yv[i:i + batch], device=DEVICE)).item() * len(logits)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    p = np.concatenate(probs)
    return p.argmax(1), p, (loss_sum / len(x_seq) if loss_fn is not None else None)


def build_tree(name, cfg, seed, n_classes):
    b = cfg["baselines"][name]
    if name == "random_forest":
        return RandomForestClassifier(**b, class_weight="balanced", n_jobs=-1, random_state=seed)
    return XGBClassifier(**b, objective="multi:softprob", num_class=n_classes, tree_method="hist", random_state=seed, n_jobs=-1)


def rule_predict(df, cfg):
    th = cfg["baselines"]["rule_ndvi_thresholds"]
    c2i = class_to_id(cfg)
    ndvi = df[[month_col("NDVI", m) for m in cfg["data"]["summer_months"]]].mean(axis=1).values
    out = np.full(len(df), c2i["forest"])
    for c in ["grass_shrub", "sparse_veg", "bare", "water"]:  
        out[ndvi < th[c]] = c2i[c]                             
    return out


def model_size_mb(obj) -> float:
    buf = io.BytesIO()
    if isinstance(obj, nn.Module):
        torch.save(obj.state_dict(), buf)
    else:
        joblib.dump(obj, buf)
    return buf.tell() / 2**20


def inner_split(train_df: pd.DataFrame, cfg: dict, seed: int):
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg["deep"]["val_fraction"], random_state=seed)
    return next(gss.split(train_df, groups=train_df["block_id"]))   


def fit_model(name, train_df, cfg, v, seed):
    n_classes = len(cfg["data"]["classes"])
    bundle = {"name": name, "variant": v, "seed": seed}
    if name == "rule":
        bundle.update(info={"train_time_s": 0.0, "parameters": 0, "model_size_mb": 0.0, "epochs_run": 0, "peak_memory_mb": np.nan})
        return bundle
    xs, xt, y = make_arrays(train_df, cfg, v)
    if name in TREES:
        present = np.unique(y)
        y_enc = np.searchsorted(present, y)
        model = build_tree(name, cfg, seed, len(present))
        weights = class_weights(y_enc, len(present))[y_enc] if name == "xgboost" else None
        t0 = time.time()
        model.fit(flat(xs, xt), y_enc, sample_weight=weights)
        n_nodes = (sum(e.tree_.node_count for e in model.estimators_) if name == "random_forest"
                   else int(model.get_booster().trees_to_dataframe().shape[0]))
        bundle.update(model=model, present=present, info={"train_time_s": time.time() - t0, "parameters": n_nodes, "model_size_mb": model_size_mb(model), "epochs_run": 0, "peak_memory_mb": _peak_memory_mb()})
        return bundle
    
    tr_idx, va_idx = inner_split(train_df, cfg, seed)
    scaler = Standardizer().fit(xs[tr_idx], xt[tr_idx])
    tr = (*scaler.transform(xs[tr_idx], xt[tr_idx]), y[tr_idx])
    va = (*scaler.transform(xs[va_idx], xt[va_idx]), y[va_idx])
    model, hist, info = train_deep(name, tr, va, cfg, v, seed, n_classes)
    info.update(parameters=count_parameters(model), model_size_mb=model_size_mb(model))
    bundle.update(model=model, scaler=scaler, history=hist, info=info)
    return bundle


def predict_bundle(bundle, df, cfg):
    t0 = time.time()
    name, v = bundle["name"], bundle["variant"]
    if name == "rule":
        pred, conf = rule_predict(df, cfg), np.full(len(df), np.nan)
    else:
        xs, xt, _ = make_arrays(df, cfg, v)
        if name in TREES:
            proba = np.zeros((len(xs), len(cfg["data"]["classes"])))
            proba[:, bundle["present"]] = bundle["model"].predict_proba(flat(xs, xt))
        else:
            _, proba, _ = predict_deep(bundle["model"], *bundle["scaler"].transform(xs, xt))
        pred, conf = proba.argmax(1), proba.max(1)
    ms_per_1000 = 1000 * (time.time() - t0) / max(len(df), 1) * 1000
    return pred, conf, ms_per_1000


def suggest_params(trial, name, cfg):
    params = {}
    for key, s in cfg["tuning"]["space"][name].items():
        if s["type"] == "int":
            params[key] = trial.suggest_int(key, s["low"], s["high"], step=s.get("step", 1))
        elif s["type"] == "float":
            params[key] = trial.suggest_float(key, s["low"], s["high"], log=s.get("log", False))
        else:
            params[key] = trial.suggest_categorical(key, s["choices"])
    return params


def apply_params(cfg, name, params):
    cfg = copy.deepcopy(cfg)
    for key, value in params.items():
        if name in TREES:
            cfg["baselines"][name][key] = value
        elif key in ("learning_rate", "weight_decay"):    
            cfg["deep"][key] = value
        else:                                           
            cfg["deep"][name][key] = value
    return cfg


def tune(name, train_df, cfg, verbose=True):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t = cfg["tuning"]
    n_classes = len(cfg["data"]["classes"])
    inner = list(GroupKFold(n_splits=t["inner_folds"]).split(train_df, groups=train_df["block_id"]))

    def objective(trial):
        c = apply_params(cfg, name, suggest_params(trial, name, cfg))
        scores = []
        for tr_idx, va_idx in inner:
            tr, va = train_df.iloc[tr_idx], train_df.iloc[va_idx]
            bundle = fit_model(name, tr, c, variant(c), seed=t["seed"])
            pred, _, _ = predict_bundle(bundle, va, c)
            y = va["class"].map(class_to_id(c)).values
            scores.append(classification_metrics(y, pred, n_classes)["macro_f1"])
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=t["seed"]))
    study.optimize(objective, n_trials=t["n_trials"])
    if verbose:
        print(f"Tuned {name}: inner macro-F1 = {study.best_value:.3f}  {study.best_params}")
    return study.best_params, study.trials_dataframe()


def load_best_params(cfg, name):
    p = cfg["paths"]["best_params"]
    if not p.exists():
        return {}
    return (yaml.safe_load(p.read_text()) or {}).get(name, {})


def run_cv(name, df, cfg, overrides=None, seeds=None, fold_col="fold", tag=None, verbose=True, tuned=False):
    v = variant(cfg, overrides)
    n_classes = len(cfg["data"]["classes"])
    seeds = [0] if name == "rule" else (seeds if seeds is not None else cfg["deep"]["seeds"])
    tag = tag or name
    metrics, oof, eff, hists, params_rows, trials = [], [], [], [], [], []
    fold_cfg = {}                                      
    for seed in seeds:
        for k in sorted(df[fold_col].unique()):
            train_df, test_df = df[df[fold_col] != k], df[df[fold_col] == k]
            c = cfg
            if tuned and name != "rule":
                if k not in fold_cfg:
                    best, tr_df = tune(name, train_df, cfg, verbose)
                    fold_cfg[k] = apply_params(cfg, name, best)
                    params_rows.append({"model": tag, "fold": k, **best})
                    trials.append(tr_df.assign(model=tag, fold=k))
                c = fold_cfg[k]
                v = variant(c, overrides)
            bundle = fit_model(name, train_df, c, v, seed)
            pred, conf, ms = predict_bundle(bundle, test_df, c)
            y = test_df["class"].map(class_to_id(cfg)).values
            m = classification_metrics(y, pred, n_classes)
            metrics.append({"model": tag, "seed": seed, "fold": k, "n_test": len(y), **m})
            oof.append(pd.DataFrame({"model": tag, "seed": seed, "fold": k, "point_id": test_df["point_id"].values, "y_true": y, "y_pred": pred, "p_max": conf}))
            eff.append({"model": tag, "seed": seed, "fold": k, "inference_ms_per_1000": ms, **bundle["info"]})
            if "history" in bundle:
                hists.append(bundle["history"].assign(model=tag, seed=seed, fold=k))
            if verbose:
                print(f"  {tag:<28} seed {seed} {fold_col} {k}: macro-F1 = {m['macro_f1']:.3f}  "
                      f"acc = {m['accuracy']:.3f}")
    out = {"metrics": pd.DataFrame(metrics), "oof": pd.concat(oof, ignore_index=True), "efficiency": pd.DataFrame(eff)}
    out["history"] = pd.concat(hists, ignore_index=True) if hists else pd.DataFrame()
    out["params"] = pd.DataFrame(params_rows)
    out["trials"] = pd.concat(trials, ignore_index=True) if trials else pd.DataFrame()
    return out


def train_final(name, df, cfg, overrides=None, seed=0):
    if cfg.get("tuning", {}).get("use_for_final_models") and name != "rule":
        best = load_best_params(cfg, name)
        if best:
            cfg = apply_params(cfg, name, best)
    return fit_model(name, df, cfg, variant(cfg, overrides), seed)


MODEL_ORDER = ["rule", "random_forest", "xgboost", "lstm", "transformer"]

def plot_confusion(oof, name, cfg):
    cm = confusion(oof.y_true, oof.y_pred, len(class_names(cfg)), normalize="true")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names(cfg),
                yticklabels=class_names(cfg), vmin=0, vmax=1, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True (your label)")
    ax.set_title(f"{name}: confusion matrix (row-normalised, spatial CV)")
    savefig(fig, cfg, f"fig_confusion_{name}")


def hyperparameter_table(cfg):
    d, t, l = cfg["deep"], cfg["deep"]["transformer"], cfg["deep"]["lstm"]
    rows = [("Loss", "Cross-entropy with inverse-frequency class weights"), ("Optimizer", "AdamW"),
            ("Learning rate", d["learning_rate"]), ("LR schedule", "Cosine annealing"),
            ("Weight decay", d["weight_decay"]), ("Batch size", d["batch_size"]),
            ("Max epochs", d["max_epochs"]), ("Early stopping", f"val macro-F1, patience {d['patience']}"),
            ("Validation split", f"{d['val_fraction']:.0%} of training blocks"), ("Seeds", d["seeds"]),
            ("Transformer d_model / heads / blocks / MLP", f"{t['d_model']} / {t['heads']} / {t['blocks']} / {t['mlp_dim']}"),
            ("Transformer dropout", t["dropout"]),
            ("LSTM hidden / layers / dropout", f"{l['hidden']} / {l['layers']} / {l['dropout']}"),
            ("Random Forest", str(cfg["baselines"]["random_forest"])), ("XGBoost", str(cfg["baselines"]["xgboost"])),
            ("Input", f"{len(cfg['data']['months'])} months x 11 variables + 4 terrain"),
            ("Normalisation", "z-score per variable, fitted on training data only"),
            ("Hardware", f"{DEVICE.type.upper()} — " + (torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"))]
    return pd.DataFrame(rows, columns=["setting", "value"])


def learning_curve(hist, cfg):
    h = hist[(hist.seed == hist.seed.min()) & (hist.fold == hist.fold.min())]
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, g in h.groupby("model"):
        ax.plot(g.epoch, g.train_loss, label=f"{name} train loss")
        ax.plot(g.epoch, g.val_loss, "--", label=f"{name} val loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(fontsize=8)
    ax.set_title("Learning curves (seed 0, fold 0). Val loss rising while train loss falls = overfitting")
    savefig(fig, cfg, "fig_learning_curve")


def attention_plot(df, cfg):
    bundle = train_final("transformer", df, cfg, seed=0)
    xs, xt, _ = make_arrays(df, cfg, variant(cfg))
    xs, xt = bundle["scaler"].transform(xs, xt)
    model = bundle["model"]
    predict_deep(model, xs, xt)                      
    att = model.blocks[-1].last_attention              
    cls_to_months = att[:, 0, 1:].mean(0).cpu().numpy()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"][:len(cls_to_months)], cls_to_months)
    ax.set_ylabel("mean attention from [CLS]"); ax.set_title("Last-block attention over months")
    savefig(fig, cfg, "fig_attention_months")


def summary_table(metrics):
    return metrics.groupby("model").agg(macro_f1=("macro_f1", mean_sd), accuracy=("accuracy", mean_sd), kappa=("kappa", mean_sd)).reindex(MODEL_ORDER)


def save_results(res, cfg, suffix="", extra=None):
    extra = extra or {}
    t = {key: pd.concat([r[key] for r in res if len(r[key])]) for key in ["metrics", "oof", "efficiency", *extra.values()]}
    save_table(t["metrics"], cfg, "cv_results" + suffix)
    save_table(t["oof"], cfg, "oof_predictions" + suffix)
    save_table(t["efficiency"], cfg, "efficiency" + suffix)
    for table, key in extra.items():
        save_table(t[key], cfg, table)
    t["s0"] = t["oof"][t["oof"].seed == t["oof"].seed.min()]
    pcs = [per_class_report(g.y_true, g.y_pred, class_names(cfg)).assign(model=n) for n, g in t["s0"].groupby("model")]
    save_table(pd.concat(pcs), cfg, "per_class_f1" + suffix)
    return t


def tune_main(df, cfg):
    print(f"TUNING: {cfg['tuning']['n_trials']} trials x {cfg['tuning']['inner_folds']} inner folds per outer fold...")
    res = []
    for name in MODEL_ORDER:
        print(f"\n--- {name}")
        res.append(run_cv(name, df, cfg, tuned=True))
    t = save_results(res, cfg, "_tuned", extra={"tuning_best_params": "params", "tuning_trials": "trials"})

    best_all = {name: tune(name, df, cfg)[0] for name in MODEL_ORDER if name != "rule"}
    p = cfg["paths"]["best_params"]
    p.write_text(yaml.safe_dump(best_all, sort_keys=False))
    print(f"saved {p.name}. Hyperparameter Tuning Completed ")


def main():
    cfg = load_config()
    print("Model Training & Cross-Validation")
    p = cfg["paths"]["processed"] / f"dataset_{cfg['data']['label_year']}.csv"
    df = pd.read_csv(p)
    if "--tune" in sys.argv:
        tune_main(df, cfg)
        return
    save_table(hyperparameter_table(cfg), cfg, "hyperparameters")

    res = [run_cv(name, df, cfg) for name in MODEL_ORDER]
    t = save_results(res, cfg, extra={"training_history": "history"})

    metrics, eff, s0 = t["metrics"], t["efficiency"], t["s0"]
    print("\nAll models (mean ± SD over folds x seeds):\n" + summary_table(metrics).to_string())
    print("\nparameters (deep models):", eff[eff.model.isin(DEEP)].groupby("model").parameters.first().to_dict())
    best = metrics[metrics.model.isin(TREES | {"rule"})].groupby("model").macro_f1.mean().idxmax()  
    plot_confusion(s0[s0.model == best], best, cfg)
    plot_confusion(s0[s0.model == "transformer"], "transformer", cfg)
    learning_curve(t["history"], cfg)
    attention_plot(df, cfg)
    print("\n Training & CV completed.")


if __name__ == "__main__":
    main()