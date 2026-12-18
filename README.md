# MineRegen-AI

**Ten years of land-cover change and vegetation recovery on the post-lignite mines of Western Macedonia, Greece, mapped from Sentinel-2 time series with machine learning and deep learning.**

MineRegen-AI maps what the open-cast lignite mines of the Ptolemaida–Amyntaio basin have turned into between 2017 and 2026. It also measures how far vegetation on each mine has recovered compared with nearby land that was never mined. The pipeline uses only free data (Sentinel-2, ERA5-Land, Copernicus DEM) through Google Earth Engine (Gorelick et al., 2017) and runs on a normal CPU.

Five classifiers are compared under spatially blocked cross-validation: an NDVI rule, Random Forest, XGBoost, an LSTM and a Transformer.

> First Author: Alkiviadis Agrogiannhs, Co-Author: Prof Konstantinos Panytsidis. Department of Management Science and Technology, University of Western Macedonia.

---

## Key results

| | |
|---|---|
| Best classifier (macro-F1, spatial CV, tuned, mean of 15 runs) | **XGBoost 0.640**, Random Forest 0.638, Transformer 0.627, LSTM 0.603, NDVI rule 0.396 |
| Transformer vs. tree models | Not significantly different from Random Forest or XGBoost (McNemar, Holm p = 0.60) |
| Transfer to an unseen mine (macro-F1) | **Transformer 0.542** vs. XGBoost 0.491 (better on 4 of 5 mines) |
| Bare ground on the mines, 2017 → 2026 | **7,750 → 4,608 ha (−41%)** |
| Solar parks, 2026 | **774 ha** (Amyntaio 565 ha, South Field 209 ha) |
| Recovery index 2026 (1 = like never-mined land) | South Field 0.76 · Amyntaio 0.67 · Main Field 0.64 · Kardia 0.53 · **Mavropigi 0.43 (declining)** |
| Drivers of recovery speed | Terrain and climate explain almost nothing (cross-validated R² ≈ 0.09) |
| One-year NDVI forecast | No model beats persistence (RMSE 0.115) |
| Label reliability | Blind re-labelling agreement 61.5% (κ = 0.50); LLM-drafted labels 51%, human-checked 92% |

**Main takeaway:** the models reach roughly the accuracy the labels allow. Improving the labels will help more than a more complex model.

---

## Study area

| Mine | Mapped area (ha) |
|---|---|
| Amyntaio | 3,315 |
| South Field | 3,190 |
| Kardia | 2,127 |
| Main Field | 1,180 |
| Mavropigi | 1,010 |
| **Total** | **10,822** |

The Ptolemaida–Amyntaio basin holds the main lignite mines of the Public Power Corporation, now in the closure and rehabilitation phase (Pavloudakis et al., 2020; Spanidis et al., 2020; Servou et al., 2023).

The mine outlines come from OpenStreetMap (relation 14013055, split by field, and way 274096421; Haklay & Weber, 2008), corrected by hand on Esri World Imagery. Each mine also has two reference polygons on never-mined land, one forest and one grassland, 0.3–7.0 km away. Comparing recovering land with nearby reference ecosystems follows the international restoration standards (Gann et al., 2019). All polygons are in `data/study_area.geojson`.

<p align="center">
  <img src="outputs/figures/fig_points_map.png" width="50%">
</p>
<p align="center"><em>Labelled points by class: Amyntaio at the top left, the Ptolemaida mines at the bottom right.</em></p>

## Data

| Source | Variables | Use | Reference |
|---|---|---|---|
| Sentinel-2 L2A (`COPERNICUS/S2_SR_HARMONIZED`) | B2, B3, B4, B8, B11, B12, NDVI, NDMI, BSI; monthly medians, April–October | Classification and recovery | Drusch et al. (2012); Main-Knorn et al. (2017) |
| Cloud Score+ (`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`) | Clear-sky score ≥ 0.60 | Cloud masking | Pasquarella et al. (2023) |
| ERA5-Land monthly (`ECMWF/ERA5_LAND/MONTHLY_AGGR`) | Precipitation, 2 m temperature | Weather inputs | Muñoz-Sabater et al. (2021); Muñoz Sabater (2019) |
| Copernicus GLO-30 DEM | Elevation, slope, aspect → northness and eastness | Terrain inputs | European Space Agency (n.d.) |
| ESA WorldCover v200 | Land-cover class | Stratified sampling only, not used as labels | Zanaga et al. (2022) |

Each sample has 7 months × 11 variables plus 4 terrain values, which makes **81 features**.

### Spectral indices

| Index | Formula (Sentinel-2 bands) | Reference |
|---|---|---|
| NDVI | (B8 − B4) / (B8 + B4) | Rouse et al. (1974); Tucker (1979) |
| NDMI | (B8 − B11) / (B8 + B11) | Gao (1996); Wilson & Sader (2002) |
| BSI | ((B11 + B4) − (B8 + B2)) / ((B11 + B4) + (B8 + B2)) | Rikimaru et al. (2002) |

Aspect is converted to northness = cos(aspect) and eastness = sin(aspect). Months with no clear observation are filled by linear interpolation across months (Kandasamy et al., 2013).

### Labels

| Class | Mine | Reference | Total |
|---|---|---|---|
| Bare | 573 | 1 | 574 |
| Grass/shrub | 221 | 212 | 433 |
| Sparse vegetation | 325 | 38 | 363 |
| Forest | 120 | 218 | 338 |
| Water | 100 | 25 | 125 |
| Solar | 61 | 0 | 61 |
| **Total** | **1,400** | **494** | **1,894** |

- 2,203 points were sampled. 309 were removed because they lay within 30 m of another point (k-d tree search; Bentley, 1975).
- Of the 1,894 points kept, 1,393 labels were drafted by a large language model from imagery (`notes = "AI draft"`). The other 500 were labelled and checked by hand (`notes = "human checked"`).
- The 2018 test set has 270 points, 90% of them at the same locations as the 2025 points, labelled with the same LLM-assisted process.

<p align="center">
  <img src="outputs/figures/fig_class_distribution.png" width="55%">
</p>
<p align="center"><em>Class distribution of the 2025 labels.</em></p>

### Exploratory data analysis

Forest and water separate clearly from the other classes. Bare ground, sparse vegetation and solar have almost the same NDVI curve, and solar is mainly separated by its high bare soil index (BSI, mean 0.23). After compositing, no labelled 2025 point had a missing month.

<p align="center">
  <img src="outputs/figures/fig_ndvi_seasonal_curves.png" width="48%">
  <img src="outputs/figures/fig_feature_boxplots.png" width="48%">
</p>
<p align="center"><em>Left: mean NDVI per class, April–October (± 1 SD). Right: summer NDVI, summer BSI and elevation per class.</em></p>

<p align="center">
  <img src="outputs/figures/fig_correlation.png" width="48%">
  <img src="outputs/figures/fig_missing_heatmap.png" width="48%">
</p>
<p align="center"><em>Left: Spearman correlation of the July bands, indices and terrain. Right: share of missing values per month before gap filling.</em></p>

---

## Pipeline

```
config.yaml            all settings (years, months, classes, model and tuning settings)
utils.py               shared helpers (metrics, McNemar, bootstrap, I/O)
_01_Data.py            Earth Engine exports and the clean dataset
_02_Statistics.py      EDA, NDVI trends, recovery index, statistical tests
_03_Models.py          Transformer, LSTM classifier, LSTM regressor (PyTorch)
_04_Train.py           spatial cross-validation and nested tuning (Optuna)
_05_Evaluate.py        ablation, robustness, error analysis, SHAP, maps, forecasting
_06_Compare.py         final comparison tables, significance tests, efficiency
run_all.sh             steps 2–6 in order, then writes outputs/tables/environment.txt
data/raw/              Earth Engine exports and label sheets
data/processed/        cleaned datasets, grid predictions, recovery table
outputs/figures/       all figures (PNG)
outputs/tables/        all result tables (CSV)
outputs/models/        final models (.joblib) and best_params.yaml
```

### Setup

```bash
pip install -r requirements.txt
```

The exact versions used are listed in `outputs/tables/environment.txt` (Python 3.10, scikit-learn 1.7.2, XGBoost 3.2.0, PyTorch 2.14.1, Optuna 5.1.0, SHAP 0.49.1). A Google Earth Engine project is needed for step 1. Set it in `config.yaml` under `project.gee_project`.

### Run

```bash
# 1. Earth Engine exports (they land in Google Drive; download them into data/raw/)
python _01_Data.py --step points                 # stratified sample points
python _01_Data.py --step label-sheet            # empty label template -> label it -> labels_2025.csv
python _01_Data.py --step features --year 2025
python _01_Data.py --step features --year 2018
python _01_Data.py --step summer                 # June–August NDVI per year, 2017–2026
python _01_Data.py --step grid                   # 100 m grid features per year

# 2–6. Everything after the exports
bash run_all.sh

# or step by step:
python _01_Data.py --step build                  # clean dataset, spatial blocks and folds
python _02_Statistics.py                         # statistics and recovery analysis
python _04_Train.py                              # default settings
python _04_Train.py --tune                       # nested tuning, writes outputs/models/best_params.yaml
python _05_Evaluate.py                           # or --part ablation|robustness|explain|maps|forecast
python _06_Compare.py                            # final comparison and significance tests
```

### Models

| Model | Details | Reference |
|---|---|---|
| NDVI rule | Thresholds on June–August mean NDVI (water < 0.0, bare < 0.15, sparse < 0.30, grass/shrub < 0.50, else forest) | This project |
| Random Forest | 500 trees, balanced class weights | Breiman (2001); Belgiu & Drăguţ (2016) |
| XGBoost | 400 trees, depth 6, inverse-frequency sample weights | Chen & Guestrin (2016) |
| LSTM | 2 layers, 64 hidden units, terrain joined before the head | Hochreiter & Schmidhuber (1997); Gers et al. (2000); Rußwurm & Körner (2017) |
| Transformer | Pre-LN encoder, 3 blocks, d_model 64, 4 heads, learned [CLS] token and positional embeddings, GELU | Vaswani et al. (2017); Xiong et al. (2020); Devlin et al. (2019); Dosovitskiy et al. (2021); Rußwurm & Körner (2020) |

Deep models are trained with class-weighted cross-entropy (weights n / (k · n_c); King & Zeng, 2001), AdamW (Loshchilov & Hutter, 2019), a cosine learning-rate schedule (Loshchilov & Hutter, 2017), dropout (Srivastava et al., 2014) and early stopping on validation macro-F1 with patience 10 (Prechelt, 1998). Inputs are z-scored per variable on the training data only.

### Validation design

- **Spatial blocks:** points are grouped into 2 × 2 km blocks (71 blocks) and split into 5 folds with `StratifiedGroupKFold`. A block is never in training and testing at the same time (Roberts et al., 2017; Ploton et al., 2020; Valavi et al., 2019).
- **Seeds:** 3 random seeds per model (15 runs per model).
- **Nested tuning:** 25 Optuna TPE trials per outer fold, scored on 3 inner group folds (Akiba et al., 2019; Bergstra et al., 2011; Varma & Simon, 2006).
- **Metrics:** macro-F1 (main metric; Sokolova & Lapalme, 2009), overall accuracy and Cohen's κ (Cohen, 1960). κ is reported for comparison with earlier work; its limits as a map-accuracy measure are known (Pontius & Millones, 2011; Foody, 2020).
- **Significance:** McNemar's test on the same test points (McNemar, 1947; Dietterich, 1998; Foody, 2004), exact binomial when fewer than 25 points disagree and continuity-corrected otherwise (Edwards, 1948), and a paired bootstrap (1,000 resamples; Efron, 1979) of the macro-F1 difference. P-values are Holm-corrected (Holm, 1979). These tests use the out-of-fold predictions of seed 0.

---

## Results

### 1. Classification

| Model | Macro-F1 (default) | Macro-F1 (tuned) | Accuracy | Cohen's κ |
|---|---|---|---|---|
| NDVI rule | 0.396 | 0.396 | 0.496 | 0.351 |
| Random Forest | 0.621 | 0.638 | 0.639 | 0.532 |
| **XGBoost** | 0.634 | **0.640** | **0.644** | **0.539** |
| LSTM | 0.607 | 0.603 | 0.617 | 0.511 |
| Transformer | 0.617 | 0.627 | 0.636 | 0.532 |

Tuned scores are the mean of 15 runs. Source: `cv_results.csv`, `cv_results_tuned.csv`, `tuned_vs_untuned.csv`.

**Transformer vs. the other models (tuned, seed 0):**

| Comparison | Δ macro-F1 | 95% CI | McNemar p (Holm) |
|---|---|---|---|
| vs. NDVI rule | +0.221 | 0.194 to 0.247 | < 0.001 |
| vs. LSTM | +0.063 | 0.043 to 0.084 | 0.003 |
| vs. Random Forest | +0.006 | −0.013 to 0.026 | 0.60 |
| vs. XGBoost | +0.006 | −0.014 to 0.024 | 0.60 |

Δ, its bootstrap CI and the McNemar test are computed on the pooled out-of-fold predictions of seed 0 only. They can therefore differ from the 15-run means above, where the Transformer is 0.011–0.013 below the tree models. Both views agree that the Transformer and the tree models are not distinguishable. Source: `model_comparison_tests_tuned.csv`.

**F1 per class (tuned):**

| Class | Rule | Random Forest | XGBoost | LSTM | Transformer |
|---|---|---|---|---|---|
| Bare | 0.56 | **0.74** | 0.74 | 0.66 | 0.73 |
| Sparse vegetation | 0.34 | 0.41 | **0.43** | 0.40 | 0.40 |
| Grass/shrub | 0.47 | 0.55 | **0.57** | 0.54 | 0.54 |
| Forest | 0.63 | 0.70 | 0.71 | 0.72 | **0.72** |
| Water | 0.57 | **0.82** | 0.81 | 0.77 | 0.81 |
| Solar | 0.00 | 0.62 | 0.60 | 0.41 | **0.69** |

Most errors fall between neighbouring classes on the vegetation gradient: grass/shrub predicted as sparse vegetation (137 points), bare as sparse vegetation (117) and grass/shrub as forest (83). Source: `confused_pairs.csv`.

<p align="center">
  <img src="outputs/figures/fig_model_comparison.png" width="55%">
</p>
<p align="center"><em>Macro-F1 per model (mean ± SD, spatial CV, default settings).</em></p>

<p align="center">
  <img src="outputs/figures/fig_confusion_transformer.png" width="48%">
  <img src="outputs/figures/fig_confusion_xgboost.png" width="48%">
</p>
<p align="center"><em>Row-normalised confusion matrices of the Transformer (left) and XGBoost (right), spatial CV, default settings, seed 0.</em></p>

<p align="center">
  <img src="outputs/figures/fig_confusion_normalised.png" width="48%">
  <img src="outputs/figures/fig_error_map.png" width="48%">
</p>
<p align="center"><em>Left: Transformer confusion matrix as counts (colour = share of each true class). Right: where the misclassified points are.</em></p>

<p align="center">
  <img src="outputs/figures/fig_learning_curve.png" width="60%">
</p>
<p align="center"><em>Training and validation loss of the LSTM and the Transformer (seed 0, fold 0).</em></p>

### 2. Model size and cost

| Model | Parameters / nodes (default) | Parameters / nodes (tuned, mean over folds) | Training (s) | Inference (ms per 1,000 points) | Saved final model |
|---|---|---|---|---|---|
| Random Forest | 296,980 | 139,401 | 2.0 | 414 | 16.2 MB |
| XGBoost | 83,790 | 74,892 | 7.0 | 35 | 1.4 MB |
| LSTM | 57,798 | 34,259 | 2.6 | 19 | 0.11 MB |
| Transformer | 106,694 | 30,067 | 7.2 | 27 | 0.66 MB |

For the tree models, the count is the number of tree nodes, not trainable parameters. During per-fold tuning, the Transformer configuration selected in every fold had d_model = 32, which is why the tuned average is about 30,000 parameters. The final Transformer (`best_params.yaml`: d_model 64, 3 blocks) has 106,694 parameters. Everything was trained on a CPU only.

<p align="center">
  <img src="outputs/figures/fig_efficiency.png" width="50%">
</p>
<p align="center"><em>Macro-F1 against training time per run (default settings).</em></p>

### 3. Transformer ablation

| Variant | Macro-F1 | Δ | p (McNemar) |
|---|---|---|---|
| Full model | 0.617 | – | – |
| No positional encoding | 0.617 | 0.000 | 0.88 |
| No weather | 0.620 | +0.002 | 0.72 |
| No terrain | 0.607 | −0.011 | **0.037** |
| NDVI only | 0.514 | −0.103 | **0.001** |
| June–August only | 0.621 | +0.004 | 0.55 |
| One block instead of three | 0.633 | +0.016 | 0.11 |

Only two changes hurt the model: replacing the spectral inputs with NDVI alone, and removing terrain. Elevation is the strongest SHAP feature (TreeSHAP; Lundberg & Lee, 2017; Lundberg et al., 2020), partly because pit floors lie lower than the reference land. ERA5-Land weather contributes almost nothing. The ablation p-values are not corrected for multiple comparisons. Source: `ablation_table.csv`, `shap_importance_classifier.csv`.

<p align="center">
  <img src="outputs/figures/fig_ablation.png" width="55%">
</p>
<p align="center"><em>Transformer ablation: macro-F1 of each variant (mean ± SD).</em></p>

<p align="center">
  <img src="outputs/figures/fig_shap_classifier_bar.png" width="48%">
  <img src="outputs/figures/fig_shap_month_variable.png" width="48%">
</p>
<p align="center"><em>XGBoost SHAP importance. Left: the top 20 features. Right: mean |SHAP| per variable and month.</em></p>

The Transformer's last-block attention is highest in April, May and October. This shows where the model looks, not what it needs (Jain & Wallace, 2019): the June–August-only variant scored just as well.

<p align="center">
  <img src="outputs/figures/fig_attention_months.png" width="55%">
</p>
<p align="center"><em>Mean attention from the class token to each month (last encoder block, final Transformer).</em></p>

### 4. Generalisation

| Held-out mine | XGBoost | Transformer |
|---|---|---|
| Amyntaio | 0.520 | **0.644** |
| Kardia | 0.479 | **0.501** |
| Main Field | **0.468** | 0.461 |
| Mavropigi | 0.544 | **0.556** |
| South Field | 0.442 | **0.547** |
| **Mean** | 0.491 | **0.542** |

- **Train on 2025, test on 2018 (macro-F1):** Random Forest 0.552, XGBoost 0.519, Transformer 0.503, LSTM 0.484, rule 0.390.
- **Missing months:** with 3 of the 7 months removed and interpolated, the Transformer goes from 0.642 to 0.638 and XGBoost from 0.637 to 0.624.

Source: `lomo_table.csv`, `temporal_test_2018.csv`, `missing_months.csv`.

<p align="center">
  <img src="outputs/figures/fig_lomo.png" width="48%">
  <img src="outputs/figures/fig_missing_months.png" width="48%">
</p>
<p align="center"><em>Left: macro-F1 on a mine left out of training. Right: macro-F1 when 0–3 of the 7 months are removed from the test data and interpolated.</em></p>

### 5. Land-cover change, 2017–2026

| Class | 2017 (ha) | 2026 (ha) | Change |
|---|---|---|---|
| Bare | 7,750 | 4,608 | −41% |
| Sparse vegetation | 2,812 | 3,219 | +14% |
| Grass/shrub | 138 | 1,567 | ×11 |
| Forest | 64 | 412 | ×6 |
| Water | 58 | 242 | ×4 |
| Solar | 0 | 774 | new |

Of the land that was bare in 2017, by 2026 52% was still bare, 28% had become sparse vegetation, 10% grass/shrub, 4.4% solar and 2.7% water. Amyntaio changed most: its bare area fell from 1,789 to 229 ha. Single years are noisy, so trust the trend more than any one year. Areas are pixel counts on the 100 m grid, not bias-corrected estimates (Olofsson et al., 2014). Source: `class_area_by_year.csv`, `transition_matrix_percent.csv`.

<p align="center">
  <img src="outputs/figures/fig_maps_first_last_year.png" width="85%">
</p>
<p align="center"><em>Mapped land cover in 2017 and 2026 (Transformer, 100 m grid).</em></p>

<p align="center">
  <img src="outputs/figures/fig_class_area_by_year.png" width="70%">
</p>
<p align="center"><em>Mapped area of each class per year, 2017–2026.</em></p>

### 6. Vegetation recovery

Recovery index for point *i* in year *t*:

```
RI(i, t) = NDVI(i, t) / median NDVI of the same mine's reference points in year t
```

NDVI here is the June–August median. RI ≥ 0.8 counts as recovered, 0.5 ≤ RI < 0.8 as partially recovered and RI < 0.5 as limited recovery. Water and solar points are excluded, leaving 1,239 points. The index is this project's own definition. It follows the practice of judging restoration against nearby reference ecosystems (Gann et al., 2019) and NDVI-based reclamation monitoring on mine land (Karan et al., 2016; Yang et al., 2018).

| Mine | RI 2017 | RI 2026 (95% CI) | Recovered | Limited | Significant greening |
|---|---|---|---|---|---|
| South Field | 0.62 | **0.76** (0.71–0.82) | **39%** | 43% | 14.8% |
| Amyntaio | 0.52 | 0.67 (0.61–0.73) | 32% | 45% | 13.5% |
| Main Field | 0.49 | 0.64 (0.57–0.71) | 35% | 52% | **15.7%** |
| Kardia | 0.40 | 0.53 (0.48–0.58) | 20% | 57% | 11.3% |
| Mavropigi | 0.49 | 0.43 (0.39–0.48) | 16% | 65% | 10.7% |

RI values are means per mine; the 95% CI is a percentile bootstrap of the 2026 mean (1,000 resamples; Efron, 1979).

- **Trends:** Mann–Kendall test (Mann, 1945; Kendall, 1975) and Sen's slope (Theil, 1950; Sen, 1968), computed with pyMannKendall (Hussain & Mahmud, 2019) on points with at least 6 valid years, with a 5% false discovery rate (Benjamini & Hochberg, 1995). 85.6% of points show no significant trend, 13.4% significant greening and 1.0% significant browning.
- **Differences between mines:** significant but small (Kruskal–Wallis p < 0.001, η²_H = 0.017; Kruskal & Wallis, 1952; Tomczak & Tomczak, 2014). Pairwise Mann–Whitney tests are Holm-corrected.
- **Recovered vs. never-mined land:** the median 2026 NDVI was 0.523 for vegetated mine land and 0.537 for reference land (Mann–Whitney p = 0.92; Mann & Whitney, 1947; effect size as rank-biserial r; Kerby, 2014). A Welch t-test (Welch, 1947) with Cohen's d (Cohen, 1988), computed from the unweighted mean of the two group variances, is reported alongside. A non-significant difference does not prove the two are equivalent; that needs an equivalence test (see Next steps).

Source: `recovery_summary_by_mine.csv`, `recovery_index_by_year.csv`, `trend_summary_by_mine.csv`, `statistical_tests.csv`.

<p align="center">
  <img src="outputs/figures/fig_recovery_index_timeseries.png" width="48%">
  <img src="outputs/figures/fig_recovery_map.png" width="48%">
</p>
<p align="center"><em>Left: mean recovery index per mine (dashed lines at 0.5 and 0.8). Right: recovery class of each point in 2026.</em></p>

<p align="center">
  <img src="outputs/figures/fig_trend_map.png" width="48%">
  <img src="outputs/figures/fig_ndvi_mine_vs_reference.png" width="48%">
</p>
<p align="center"><em>Left: Sen's slope of summer NDVI, 2017–2026 (black dots = not significant). Right: 2026 summer NDVI of vegetated mine land vs. reference land.</em></p>

### 7. Drivers of recovery and NDVI forecasting

**Drivers.** Sen's slope was predicted from elevation, slope, aspect, mean precipitation, mean temperature and starting NDVI. The cross-validated R² (same spatial folds) was 0.09 with linear regression and 0.06 with XGBoost. Starting NDVI was the most useful variable. Recovery speed appears to depend on management history (closure dates, recontouring, planting, solar construction), which is not in the data. Source: `drivers_cv.csv`, `shap_importance_drivers.csv`.

<p align="center">
  <img src="outputs/figures/fig_shap_drivers_bar.png" width="48%">
  <img src="outputs/figures/fig_shap_drivers_beeswarm.png" width="48%">
</p>
<p align="center"><em>SHAP for the recovery-speed model (XGBoost predicting Sen's slope). Left: mean |SHAP|. Right: beeswarm.</em></p>

<p align="center">
  <img src="outputs/figures/fig_shap_dependence_ndvi_start.png" width="55%">
</p>
<p align="center"><em>SHAP dependence on starting NDVI (2017–2018 mean), the most important driver.</em></p>

**One-year forecast** of June–August NDVI from the previous 4 years. Training used target years 2021–2023 and testing used 2024–2026.

| Model | RMSE | MAE | R² | RMSE skill score |
|---|---|---|---|---|
| **Persistence** (same as last year) | **0.115** | **0.073** | **0.766** | 0 |
| LSTM | 0.116 | 0.077 | 0.763 | −0.5% |
| XGBoost | 0.119 | 0.080 | 0.750 | −3.3% |
| Linear trend | 0.137 | 0.090 | 0.668 | −19.1% |

RMSE skill score = 1 − RMSE_model / RMSE_persistence, computed from unrounded RMSEs. It is the RMSE form of a skill score against a reference forecast (Murphy, 1988, defines the MSE form, 1 − MSE_model / MSE_reference). The LSTM's gap to persistence is smaller than its spread between seeds (0.0036). The largest errors are points whose NDVI changed abruptly. Source: `forecast_results.csv`, `forecast_by_year.csv`.

<p align="center">
  <img src="outputs/figures/fig_forecast_scatter.png" width="95%">
</p>
<p align="center"><em>Observed vs. predicted NDVI for the four forecasting approaches (test years 2024–2026).</em></p>

### 8. Label quality

| Group | Agreement in the blind re-check | Transformer correct (out of fold) |
|---|---|---|
| LLM-drafted labels | 51% (34 of 67) | 59% (1,393 points) |
| Human-checked labels | **92% (22 of 24)** | **71% (500 points)** |
| Confidence 3 / confidence 2 | – | 72% / 59% |
| Reference / mine points | – | 76% / 58% |
| **All re-checked points** | **61.5% (κ = 0.50)** | – |

The models agree with the labels (κ 0.51–0.54) about as well as the labels agree with themselves (κ = 0.50). Label noise of this kind caps the accuracy any classifier can reach and also lowers cross-validated scores (Frénay & Verleysen, 2014; Pelletier et al., 2017). LLM annotation has been shown to work for text (Gilardi et al., 2023); this project gives evidence that LLM-drafted labels from imagery are much less reliable than human-checked ones. Re-checking the LLM-drafted labels is the most direct way to improve accuracy. Source: `label_agreement.csv`, `data/raw/labels_check.csv`.

---

## Limitations

- Most labels were drafted by an LLM and checked by one person. The 2018 labels had no human check.
- Maps for all years come from a model trained on 2025 data. Mean map confidence fell from 0.64 in 2017 to 0.60 in 2026.
- The Earth Engine catalog notes that its Sentinel-2 Level-2A coverage for 2017–2018 is not yet global, and the collection starts on 28 March 2017. The share of missing months is reported here for the 2025 labels only, not yet for the 2017–2018 grids or the 2018 test set.
- Areas are pixel counts, not bias-corrected with an accuracy-assessment sample.
- External dumps outside the mine outlines are not mapped.
- Solar (61 points) and water (125) are small classes, and some folds contain only three solar points.
- Elevation partly encodes location within the basin.
- Significance tests between models use seed 0 only.
- Sentinel-1 radar is not used yet.

## Next steps

- Re-verify the 1,393 LLM-drafted labels (and the 2018 labels).
- Report missing-month shares for the 2017 and 2018 exports.
- Add Sentinel-1 (Torres et al., 2012) and, if possible, operator (PPC) records of closure and reclamation dates.
- Estimate areas from a proper accuracy-assessment sample (Olofsson et al., 2014).
- Test leave-one-mine-out without elevation, or with relative elevation.
- Add an equivalence test (TOST; Schuirmann, 1987; Lakens, 2017) for recovered vs. never-mined vegetation.

## Citation

A research article is in preparation. Until then, please cite this repository:

```
Agrogiannhs, A., Panytsidis, K. (2026). MineRegen-AI: land-cover change and vegetation recovery
on the post-lignite mines of Western Macedonia from Sentinel-2 time series. University of Western Macedonia.
```

## License and data attribution

The code license is still to be chosen by the authors (MIT is a common choice; add a `LICENSE` file). The data sources keep their own terms:

- **Sentinel-2:** contains modified Copernicus Sentinel data, used under the Copernicus Sentinel Data Terms and Conditions.
- **Cloud Score+ and ESA WorldCover:** CC BY 4.0.
- **ERA5-Land:** Copernicus Climate Change Service (C3S) Climate Data Store.
- **Copernicus DEM:** © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
- **OpenStreetMap:** © OpenStreetMap contributors, Open Database License (ODbL).
- **Esri World Imagery** (used for digitising only): Sources: Esri, Maxar, Earthstar Geographics, and the GIS User Community.

---

## References

Each reference was checked against the publisher, a DOI page or an index in December 2026. A few long author lists are shortened with "et al."

### Data and platform

- Drusch, M., Del Bello, U., Carlier, S., Colin, O., Fernandez, V., Gascon, F., Hoersch, B., Isola, C., Laberinti, P., Martimort, P., Meygret, A., Spoto, F., Sy, O., Marchese, F., & Bargellini, P. (2012). Sentinel-2: ESA's optical high-resolution mission for GMES operational services. *Remote Sensing of Environment, 120*, 25–36. https://doi.org/10.1016/j.rse.2011.11.026
- Esri. (n.d.). *World Imagery* [Basemap]. Sources: Esri, Maxar, Earthstar Geographics, and the GIS User Community. https://goto.arcgis.com/maps/World_Imagery
- European Space Agency. (n.d.). *Copernicus DEM – Global Digital Elevation Model, GLO-30* [Data set]. https://doi.org/10.5270/ESA-c5d3d65
- European Union/ESA/Copernicus. (n.d.). *Harmonized Sentinel-2 MSI: MultiSpectral Instrument, Level-2A* (COPERNICUS/S2_SR_HARMONIZED) [Data set]. Google Earth Engine Data Catalog. https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment, 202*, 18–27. https://doi.org/10.1016/j.rse.2017.06.031
- Haklay, M., & Weber, P. (2008). OpenStreetMap: User-generated street maps. *IEEE Pervasive Computing, 7*(4), 12–18. https://doi.org/10.1109/MPRV.2008.80
- Main-Knorn, M., Pflug, B., Louis, J., Debaecker, V., Gascon, F., & Müller-Wilms, U. (2017). Sen2Cor for Sentinel-2. In *Proceedings of SPIE 10427, Image and Signal Processing for Remote Sensing XXIII*. https://doi.org/10.1117/12.2278218
- Muñoz Sabater, J. (2019). *ERA5-Land monthly averaged data from 1981 to present* [Data set]. Copernicus Climate Change Service (C3S) Climate Data Store. https://doi.org/10.24381/cds.68d2bb30
- Muñoz-Sabater, J., Dutra, E., Agustí-Panareda, A., Albergel, C., Arduini, G., Balsamo, G., Boussetta, S., Choulga, M., Harrigan, S., Hersbach, H., Martens, B., Miralles, D. G., Piles, M., Rodríguez-Fernández, N. J., Zsoter, E., Buontempo, C., & Thépaut, J.-N. (2021). ERA5-Land: A state-of-the-art global reanalysis dataset for land applications. *Earth System Science Data, 13*(9), 4349–4383. https://doi.org/10.5194/essd-13-4349-2021
- OpenStreetMap contributors. (2026). *OpenStreetMap relation 14013055 and way 274096421* [Data set]. https://www.openstreetmap.org
- Pasquarella, V. J., Brown, C. F., Czerwinski, W., & Rucklidge, W. J. (2023). Comprehensive quality assessment of optical satellite imagery using weakly supervised video learning. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops* (pp. 2125–2135).
- Torres, R., Snoeij, P., Geudtner, D., Bibby, D., Davidson, M., et al. (2012). GMES Sentinel-1 mission. *Remote Sensing of Environment, 120*, 9–24.
- Zanaga, D., Van De Kerchove, R., Daems, D., De Keersmaecker, W., Brockmann, C., Kirches, G., Wevers, J., Cartus, O., Santoro, M., Fritz, S., Lesiv, M., Herold, M., Tsendbazar, N.-E., Xu, P., Ramoino, F., & Arino, O. (2022). *ESA WorldCover 10 m 2021 v200* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.7254221

### Spectral indices and preprocessing

- Bentley, J. L. (1975). Multidimensional binary search trees used for associative searching. *Communications of the ACM, 18*(9), 509–517. https://doi.org/10.1145/361002.361007
- Gao, B.-C. (1996). NDWI—A normalized difference water index for remote sensing of vegetation liquid water from space. *Remote Sensing of Environment, 58*(3), 257–266. https://doi.org/10.1016/S0034-4257(96)00067-3
- Kandasamy, S., Baret, F., Verger, A., Neveux, P., & Weiss, M. (2013). A comparison of methods for smoothing and gap filling time series of remote sensing observations – application to MODIS LAI products. *Biogeosciences, 10*(6), 4055–4071. https://doi.org/10.5194/bg-10-4055-2013
- Rikimaru, A., Roy, P. S., & Miyatake, S. (2002). Tropical forest cover density mapping. *Tropical Ecology, 43*(1), 39–47.
- Rouse, J. W., Jr., Haas, R. H., Schell, J. A., & Deering, D. W. (1974). Monitoring vegetation systems in the Great Plains with ERTS. In *Third Earth Resources Technology Satellite-1 Symposium* (NASA SP-351, Vol. 1, Sect. A, pp. 309–317). NASA Goddard Space Flight Center.
- Tucker, C. J. (1979). Red and photographic infrared linear combinations for monitoring vegetation. *Remote Sensing of Environment, 8*(2), 127–150. https://doi.org/10.1016/0034-4257(79)90013-0
- Wilson, E. H., & Sader, S. A. (2002). Detection of forest harvest type using multiple dates of Landsat TM imagery. *Remote Sensing of Environment, 80*(3), 385–396. https://doi.org/10.1016/S0034-4257(01)00318-2

### Validation and accuracy

- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement, 20*(1), 37–46. https://doi.org/10.1177/001316446002000104
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation, 10*(7), 1895–1923. https://doi.org/10.1162/089976698300017197
- Foody, G. M. (2004). Thematic map comparison: Evaluating the statistical significance of differences in classification accuracy. *Photogrammetric Engineering & Remote Sensing, 70*(5), 627–633. https://doi.org/10.14358/PERS.70.5.627
- Foody, G. M. (2020). Explaining the unsuitability of the kappa coefficient in the assessment and comparison of the accuracy of thematic maps obtained by image classification. *Remote Sensing of Environment, 239*, 111630. https://doi.org/10.1016/j.rse.2019.111630
- Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E., & Wulder, M. A. (2014). Good practices for estimating area and assessing accuracy of land change. *Remote Sensing of Environment, 148*, 42–57. https://doi.org/10.1016/j.rse.2014.02.015
- Ploton, P., Mortier, F., Réjou-Méchain, M., Barbier, N., Picard, N., Rossi, V., Dormann, C., Cornu, G., Viennois, G., Bayol, N., Lyapustin, A., Gourlet-Fleury, S., & Pélissier, R. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. *Nature Communications, 11*, 4540. https://doi.org/10.1038/s41467-020-18321-y
- Pontius, R. G., Jr., & Millones, M. (2011). Death to Kappa: Birth of quantity disagreement and allocation disagreement for accuracy assessment. *International Journal of Remote Sensing, 32*(15), 4407–4429. https://doi.org/10.1080/01431161.2011.552923
- Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. https://doi.org/10.1111/ecog.02881
- Sokolova, M., & Lapalme, G. (2009). A systematic analysis of performance measures for classification tasks. *Information Processing & Management, 45*(4), 427–437. https://doi.org/10.1016/j.ipm.2009.03.002
- Valavi, R., Elith, J., Lahoz-Monfort, J. J., & Guillera-Arroita, G. (2019). blockCV: An R package for generating spatially or environmentally separated folds for k-fold cross-validation of species distribution models. *Methods in Ecology and Evolution, 10*, 225–232. https://doi.org/10.1111/2041-210X.13107
- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics, 7*, 91. https://doi.org/10.1186/1471-2105-7-91

### Models and training

- Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer normalization* (arXiv:1607.06450). arXiv. https://doi.org/10.48550/arXiv.1607.06450
- Belgiu, M., & Drăguţ, L. (2016). Random forest in remote sensing: A review of applications and future directions. *ISPRS Journal of Photogrammetry and Remote Sensing, 114*, 24–31. https://doi.org/10.1016/j.isprsjprs.2016.01.011
- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of NAACL-HLT 2019* (pp. 4171–4186). https://doi.org/10.18653/v1/N19-1423
- Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations (ICLR)*.
- Garnot, V. S. F., Landrieu, L., Giordano, S., & Chehata, N. (2020). Satellite image time series classification with pixel-set encoders and temporal self-attention. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 12325–12334). https://doi.org/10.1109/CVPR42600.2020.01234
- Gers, F. A., Schmidhuber, J., & Cummins, F. (2000). Learning to forget: Continual prediction with LSTM. *Neural Computation, 12*(10), 2451–2471. https://doi.org/10.1162/089976600300015015
- Hendrycks, D., & Gimpel, K. (2016). *Gaussian error linear units (GELUs)* (arXiv:1606.08415). arXiv. https://doi.org/10.48550/arXiv.1606.08415
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
- King, G., & Zeng, L. (2001). Logistic regression in rare events data. *Political Analysis, 9*(2), 137–163. https://doi.org/10.1093/oxfordjournals.pan.a004868
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *International Conference on Learning Representations (ICLR)*. https://doi.org/10.48550/arXiv.1412.6980
- Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. In *International Conference on Learning Representations (ICLR)*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. In *International Conference on Learning Representations (ICLR)*.
- Prechelt, L. (1998). Early stopping — but when? In G. B. Orr & K.-R. Müller (Eds.), *Neural networks: Tricks of the trade* (Lecture Notes in Computer Science, Vol. 1524, pp. 55–69). Springer. https://doi.org/10.1007/3-540-49430-8_3
- Rußwurm, M., & Körner, M. (2017). Temporal vegetation modelling using long short-term memory networks for crop identification from medium-resolution multi-spectral satellite images. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops* (pp. 11–19). https://doi.org/10.1109/CVPRW.2017.193
- Rußwurm, M., & Körner, M. (2020). Self-attention for raw optical satellite time series classification. *ISPRS Journal of Photogrammetry and Remote Sensing, 169*, 421–435. https://doi.org/10.1016/j.isprsjprs.2020.06.006
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*(56), 1929–1958.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems 30* (pp. 5998–6008).
- Xiong, R., Yang, Y., He, D., Zheng, K., Zheng, S., Xing, C., Zhang, H., Lan, Y., Wang, L., & Liu, T. (2020). On layer normalization in the Transformer architecture. In *Proceedings of the 37th International Conference on Machine Learning* (PMLR 119, pp. 10524–10533).

### Tuning and explainability

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). https://doi.org/10.1145/3292500.3330701
- Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for hyper-parameter optimization. In *Advances in Neural Information Processing Systems 24* (pp. 2546–2554).
- Jain, S., & Wallace, B. C. (2019). Attention is not explanation. In *Proceedings of NAACL-HLT 2019* (pp. 3543–3556). https://doi.org/10.18653/v1/N19-1357
- Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30* (pp. 4765–4774).

### Statistics

- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological), 57*(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- Cohen, J. (1988). *Statistical power analysis for the behavioral sciences* (2nd ed.). Lawrence Erlbaum Associates.
- Edwards, A. L. (1948). Note on the "correction for continuity" in testing the significance of the difference between correlated proportions. *Psychometrika, 13*(3), 185–187. https://doi.org/10.1007/BF02289261
- Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics, 7*(1), 1–26. https://doi.org/10.1214/aos/1176344552
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.
- Hussain, M. M., & Mahmud, I. (2019). pyMannKendall: A python package for non parametric Mann Kendall family of trend tests. *Journal of Open Source Software, 4*(39), 1556. https://doi.org/10.21105/joss.01556
- Kendall, M. G. (1975). *Rank correlation methods*. Griffin.
- Kerby, D. S. (2014). The simple difference formula: An approach to teaching nonparametric correlation. *Comprehensive Psychology, 3*, Article 1. https://doi.org/10.2466/11.IT.3.1
- Kruskal, W. H., & Wallis, W. A. (1952). Use of ranks in one-criterion variance analysis. *Journal of the American Statistical Association, 47*(260), 583–621. https://doi.org/10.2307/2280779
- Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science, 8*(4), 355–362. https://doi.org/10.1177/1948550617697177
- Mann, H. B. (1945). Nonparametric tests against trend. *Econometrica, 13*(3), 245–259. https://doi.org/10.2307/1907187
- Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *The Annals of Mathematical Statistics, 18*(1), 50–60. https://doi.org/10.1214/aoms/1177730491
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157. https://doi.org/10.1007/BF02295996
- Murphy, A. H. (1988). Skill scores based on the mean square error and their relationships to the correlation coefficient. *Monthly Weather Review, 116*(12), 2417–2424.
- Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics, 15*(6), 657–680. https://doi.org/10.1007/BF01068419
- Sen, P. K. (1968). Estimates of the regression coefficient based on Kendall's tau. *Journal of the American Statistical Association, 63*(324), 1379–1389. https://doi.org/10.2307/2285891
- Spearman, C. (1904). The proof and measurement of association between two things. *The American Journal of Psychology, 15*(1), 72–101. https://doi.org/10.2307/1412159
- Theil, H. (1950). A rank-invariant method of linear and polynomial regression analysis, I, II, III. *Proceedings of the Koninklijke Nederlandse Akademie van Wetenschappen, 53*, 386–392, 521–525, 1397–1412.
- Tomczak, M., & Tomczak, E. (2014). The need to report effect size estimates revisited. An overview of some recommended measures of effect size. *Trends in Sport Sciences, 21*(1), 19–25.
- Welch, B. L. (1947). The generalization of "Student's" problem when several different population variances are involved. *Biometrika, 34*(1–2), 28–35. https://doi.org/10.1093/biomet/34.1-2.28
- Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin, 1*(6), 80–83.

### Study area, recovery and labels

- Frénay, B., & Verleysen, M. (2014). Classification in the presence of label noise: A survey. *IEEE Transactions on Neural Networks and Learning Systems, 25*(5), 845–869. https://doi.org/10.1109/TNNLS.2013.2292894
- Gann, G. D., McDonald, T., Walder, B., Aronson, J., Nelson, C. R., Jonson, J., Hallett, J. G., Eisenberg, C., Guariguata, M. R., Liu, J., Hua, F., Echeverría, C., Gonzales, E., Shaw, N., Decleer, K., & Dixon, K. W. (2019). International principles and standards for the practice of ecological restoration. Second edition. *Restoration Ecology, 27*(S1), S1–S46. https://doi.org/10.1111/rec.13035
- Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. *Proceedings of the National Academy of Sciences, 120*(30), e2305016120. https://doi.org/10.1073/pnas.2305016120
- Karan, S. K., Samadder, S. R., & Maiti, S. K. (2016). Assessment of the capability of remote sensing and GIS techniques for monitoring reclamation success in coal mine degraded lands. *Journal of Environmental Management, 182*, 272–283. https://doi.org/10.1016/j.jenvman.2016.07.070
- Kotaridis, I., & Lazaridou, M. (2018). Environmental change detection study in the wider area of lignite mines. *Civil Engineering and Architecture, 6*(2), 108–114.
- Pavloudakis, F., Roumpos, C., Karlopoulos, E., & Koukouzas, N. (2020). Sustainable rehabilitation of surface coal mining areas: The case of Greek lignite mines. *Energies, 13*(15), 3995. https://doi.org/10.3390/en13153995
- Pelletier, C., Valero, S., Inglada, J., Champion, N., Marais Sicre, C., & Dedieu, G. (2017). Effect of training class label noise on classification performances for land cover mapping with satellite image time series. *Remote Sensing, 9*(2), 173. https://doi.org/10.3390/rs9020173
- Servou, A., Paraskevis, N., Roumpos, C., & Pavloudakis, F. (2023). A geospatial analysis model for the selection of post-mining land uses in surface lignite mines: Application in the Ptolemais mines, Greece. *Sustainability, 15*(19), 14388. https://doi.org/10.3390/su151914388
- Spanidis, P.-M., Roumpos, C., & Pavloudakis, F. (2020). A multi-criteria approach for the evaluation of low risk restoration projects in continuous surface lignite mines. *Energies, 13*(9), 2179. https://doi.org/10.3390/en13092179
- Yang, Y., Erskine, P. D., Lechner, A. M., Mulligan, D., Zhang, S., & Wang, Z. (2018). Detecting the dynamics of vegetation disturbance and recovery in surface mining area via Landsat imagery and LandTrendr algorithm. *Journal of Cleaner Production, 178*, 353–362. https://doi.org/10.1016/j.jclepro.2018.01.050

### Software

- Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., et al. (2020). Array programming with NumPy. *Nature, 585*(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55
- McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a
- Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32* (pp. 8024–8035).
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.
- Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 92–96). https://doi.org/10.25080/Majora-92bf1922-011
- Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*(3), 261–272. https://doi.org/10.1038/s41592-019-0686-2
- Waskom, M. L. (2021). seaborn: Statistical data visualization. *Journal of Open Source Software, 6*(60), 3021. https://doi.org/10.21105/joss.03021
