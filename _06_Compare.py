import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from utils import ( class_names, load_config, mcnemar, mean_sd, paired_bootstrap_f1_diff, per_class_report, require, save_table, savefig)

cfg = load_config()
T = cfg["paths"]["tables"]
MAIN = "transformer"
ORDER = ["rule", "random_forest", "xgboost", "lstm", "transformer"]
N_CLASSES = len(cfg["data"]["classes"])


def load(name):
    p = T / name
    return pd.read_csv(p)


def comparison_tests(m, oof):
    s0 = oof[oof.seed == oof.seed.min()]               
    ref = s0[s0.model == MAIN].sort_values("point_id")

    rows = []
    for other in [o for o in ORDER if o != MAIN]:
        o = s0[s0.model == other].sort_values("point_id")
        assert (o.point_id.values == ref.point_id.values).all(), "models must be evaluated on the same points"
        mc = mcnemar(ref.y_true.values, ref.y_pred.values, o.y_pred.values)

        diff, lo, hi = paired_bootstrap_f1_diff(ref.y_true.values, ref.y_pred.values, o.y_pred.values, N_CLASSES, cfg["stats"]["bootstrap_iterations"])
        
        a = m[(m.model == MAIN) & (m.seed == m.seed.min())].sort_values("fold").macro_f1.values
        b = m[(m.model == other) & (m.seed == m[m.model == other].seed.min())].sort_values("fold").macro_f1.values
        
        w_p = stats.wilcoxon(a, b).pvalue if len(a) == len(b) and np.any(a != b) else np.nan
        rows.append({"comparison": f"{MAIN} vs {other}", "macro_f1_difference": diff, "diff_95ci_low": lo, "diff_95ci_high": hi, "mcnemar_p": mc["p_value"], "main_right_other_wrong": mc["a_right_b_wrong"], "main_wrong_other_right": mc["a_wrong_b_right"], "wilcoxon_p_5folds": w_p})
    tests = pd.DataFrame(rows)
    tests["mcnemar_p_holm"] = multipletests(tests.mcnemar_p, method="holm")[1]
    return tests


def save_and_print_tests(tests, name, title):
    save_table(tests.round(4), cfg, name)
    cols = ["comparison", "macro_f1_difference", "diff_95ci_low", "diff_95ci_high", "mcnemar_p_holm"]
    print(f"\n{title}\n" + tests[cols].round(4).to_string(index=False))


def tuned_comparison(m):
    p1, p2 = T / "cv_results_tuned.csv", T / "oof_predictions_tuned.csv"
    if not (p1.exists() and p2.exists()):
        print("\nNo tuned results found. Skipping tuned vs untuned comparison.")
        return
    mt, oof_t = pd.read_csv(p1), pd.read_csv(p2)
    before, after = m.groupby("model").macro_f1, mt.groupby("model").macro_f1
    t = pd.DataFrame({"macro_f1_untuned": before.agg(mean_sd), "macro_f1_tuned": after.agg(mean_sd), "change": (after.mean() - before.mean()).round(3)}).reindex(ORDER)
    save_table(t.reset_index(), cfg, "tuned_vs_untuned")
    print("\nUntuned vs tuned:\n" + t.to_string())
    save_and_print_tests(comparison_tests(mt, oof_t), "model_comparison_tests_tuned", "Transformer vs others, AFTER tuning:")


def main():
    print("Comparison Tables and Figures: Transformer vs others")
    m, oof, eff = load("cv_results.csv"), load("oof_predictions.csv"), load("efficiency.csv")
    main_t = m.groupby("model").agg(macro_f1=("macro_f1", mean_sd), accuracy=("accuracy", mean_sd), kappa=("kappa", mean_sd), runs=("macro_f1", "size")).reindex(ORDER)
    save_table(main_t.reset_index(), cfg, "main_results_table")
    print("\nMain results:\n" + main_t.to_string())
    save_and_print_tests(comparison_tests(m, oof), "model_comparison_tests", "Transformer vs others (positive = Transformer better):")
    s0 = oof[oof.seed == oof.seed.min()]
    pc = pd.concat([per_class_report(g.y_true, g.y_pred, class_names(cfg)).set_index("class")["f1"].rename(name)
                    for name, g in s0.groupby("model")], axis=1)
    pc = pc[[o for o in ORDER if o in pc.columns]].round(3)
    save_table(pc.reset_index(), cfg, "per_class_f1_all_models")
    print("\nPer-class F1:\n" + pc.to_string())

    e = eff.groupby("model").agg(parameters_or_tree_nodes=("parameters", "first"), train_time_s=("train_time_s", "mean"), inference_ms_per_1000=("inference_ms_per_1000", "mean"), peak_memory_mb=("peak_memory_mb", "max"), model_size_mb=("model_size_mb", "mean"), epochs=("epochs_run", "mean")).reindex(ORDER)
    save_table(e.round(3).reset_index(), cfg, "efficiency_table")
    print("\nEfficiency (per training run):\n" + e.round(3).to_string())

    f1 = m.groupby("model").macro_f1
    f1_mean = f1.mean().reindex(ORDER)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(ORDER, f1_mean, yerr=f1.std().reindex(ORDER), capsize=4, color=["#bdbdbd"] * 3 + ["#9ecae1", "#2b8cbe"])
    ax.set_ylabel("Macro-F1 (mean ± SD)"); ax.set_title("Model comparison (spatial CV)"); ax.set_ylim(0, 1)
    savefig(fig, cfg, "fig_model_comparison")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(e.train_time_s, f1_mean)
    for name in ORDER:
        ax.annotate(name, (e.train_time_s[name], f1_mean[name]), fontsize=8)
    ax.set_xscale("symlog"); ax.set_xlabel("training time per run (s)"); ax.set_ylabel("macro-F1")
    ax.set_title("Accuracy vs cost")
    savefig(fig, cfg, "fig_efficiency")
    tuned_comparison(m)
    print("\n Project Completed Successfully! \n")


if __name__ == "__main__":
    main()