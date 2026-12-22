# London Knife Crime Analytics and Predictive Hotspot Detection System

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)](https://london-knife-crime-analytics-and-predictive-hotspot-detection.streamlit.app/)

An integrated Python analytics and predictive modelling project for exploring recorded knife-crime patterns across London, forecasting monthly borough-level offence counts, ranking potential hotspots and demonstrating text classification through an interactive Streamlit dashboard.

The project covers **32 boroughs**, **48 months (August 2022–July 2026)** and **57,917 recorded offences** within the non-overlapping modelling scope. It supports public-safety analysis and resource-planning research, rather than individual safety assessments or operational policing decisions.

## Live Demo

Explore historical crime trends, borough-level count forecasts, clustering, model evaluation and synthetic text classification through the interactive Streamlit dashboard.

**Live Application:** [Launch London Knife Crime Analytics Dashboard](https://london-knife-crime-analytics-and-predictive-hotspot-detection.streamlit.app/)

Access the dashboard without installing dependencies or running the project locally.

## Quick Navigation

[Live Demo](#live-demo) · [Project Overview](#project-overview) · [Technologies Used](#technologies-used) · [Installation & Local Execution](#installation--local-execution) · [Dataset Information](#dataset-information) · [Data Cleaning & Preprocessing](#data-cleaning--preprocessing) · [Exploratory Data Analysis](#exploratory-data-analysis) · [Machine Learning Implementation](#machine-learning-implementation) · [Deep Learning Implementation](#deep-learning-implementation) · [Natural Language Processing](#natural-language-processing) · [Visualizations](#visualizations) · [Streamlit Dashboard](#streamlit-dashboard) · [Model Evaluation & Performance Comparison](#model-evaluation--performance-comparison) · [Key Insights & Findings](#key-insights--findings) · [Repository Structure](#repository-structure) · [Notebook Guide](#notebook-guide) · [Model Training & Integration](#model-training--integration) · [Deployment](#deployment) · [Limitations & Future Improvements](#limitations--future-improvements) · [Author](#author)

## Project Overview

Aggregated crime records contain useful temporal and geographical patterns, but overlapping reporting categories make direct totals misleading. This project combines exploratory analysis with a consistent borough-level modelling panel to investigate historical patterns and estimate future counts.

Objectives include identifying temporal trends and high-count areas, comparing predictive models against a historical baseline, grouping boroughs by crime-count profiles and presenting results through an accessible dashboard.

| Task | Approach / Algorithms | Output |
|---|---|---|
| Historical analysis | Pandas aggregation and descriptive statistics | Trends, distributions and area comparisons |
| Count prediction | Linear Regression, Decision Tree, Random Forest | Monthly borough counts |
| Forecasting | Recursive Random Forest | Three-month forecasts and ranked boroughs |
| Count classification | Logistic Regression, Random Forest | Lower, Medium and Higher count bands |
| Clustering | StandardScaler, K-Means | Three borough profiles |
| Sequence modelling | LSTM | Historical sequence-based count estimates |
| Text classification | NLTK, TF-IDF, Logistic Regression | Synthetic description categories |
| Integration | Streamlit, Joblib, CSV exports | Interactive analysis and predictions |

**Workflow:** Raw records → cleaning → exploratory analysis → borough-month panel → historical features → chronological training and testing → evaluation → saved artifacts → dashboard.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming and analysis | Python, Pandas, NumPy |
| Visualization | Matplotlib, Streamlit charts |
| Machine learning | scikit-learn |
| Deep learning | TensorFlow / Keras |
| Natural language processing | NLTK, scikit-learn TF-IDF |
| Serialization | Joblib, CSV |
| Development and interface | Jupyter Notebook, IPython, Streamlit |

## Installation & Local Execution

Python 3.12 is recommended. Open the cloned or extracted repository root and run:

```bash
python -m venv .venv
```

Activate the environment (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux), then:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). Keep the packaged `Datasets`, `Models` and `Results` directories intact. The dashboard reads existing results and loads the fitted NLP pipeline on demand. Full training is optional for viewing packaged results; see [Model Training & Integration](#model-training--integration) for regeneration. The dependency set and live deployment have not been independently verified end to end.

## Dataset Information

The supplied Metropolitan Police monthly crime dashboard knife-crime CSV contains aggregated records, not individual incident narratives. An exact original download URL is not established in the packaged files.

| Dataset | Rows | Columns | Format | Purpose |
|---|---:|---:|---|---|
| [Raw dataset](Datasets/Raw_Dataset.csv) | 60,197 | 11 | CSV | Mandatory training input |
| [Cleaned dataset](Datasets/Cleaned_Dataset.csv) | 60,100 | 11 | CSV | Cleaned records and dashboard history |
| [Synthetic descriptions](Results/synthetic_crime_descriptions.csv) | 12,212 | 5 | CSV | Text classification demonstration |

Original columns: `Month_Year`, `Area Type`, `Borough_SNT`, `Area Name`, `Area Code`, `Crime Type`, `Crime Subtype`, `Measure`, `Financial Year`, `Count`, `Refresh Date`.

The regression target is `Count`; classification targets are derived count bands. NLP uses `Description` and `Category`. The modelling panel contains 1,536 borough-month observations before lag filtering.

## Data Cleaning & Preprocessing

- Remove 97 exact duplicate rows; replace missing geographical fields and N/K values with `Unknown`.
- Normalize unknown geography labels and invalid area codes; convert month fields to dates.
- Filter modelling data to `Offences`, `Borough` and overall `Knife Crime`; exclude unknown and non-comparable geographical entries.
- Validate monthly coverage and count values before generating features.
- Construct calendar month, year, financial-year start, lags of 1, 2, 3, 6 and 12 months, and shifted rolling means of 3 and 6 months.
- One-hot encode boroughs and remove rows without sufficient history. Reserve February–July 2026 for testing (192 observations). Historical features use prior counts only; classification thresholds and scalers are fitted on training data.

## Exploratory Data Analysis

The notebook investigates monthly trends, financial-year totals, highest-count boroughs and Safer Neighbourhood Teams, subtype distributions, injury-related counts, calendar-month patterns, variability, contribution of leading areas and area-month hotspots.

The original exploratory aggregations can combine overlapping categories and geographical levels. They describe reporting-record sums, not unique incidents. For overall counts, the filtered borough panel is the appropriate scope. Within that scope, Westminster recorded 3,331 offences, Lambeth 3,205 and Newham 3,168 across the observed period. May 2024 had the highest monthly total (1,506).

## Machine Learning Implementation

### Regression and forecasting

Linear Regression, Decision Tree and Random Forest use calendar, historical lag and rolling features with borough indicators. A previous-month baseline provides a reference. Evaluation uses rolling one-month-ahead predictions with observed prior months available. Linear Regression has the lowest held-out MAE; the existing forecasting pipeline nevertheless uses Random Forest refitted on all observed history, recursively feeding predictions into subsequent months. This is not a validated three-month-ahead evaluation.

### Classification

Logistic Regression (with scaling) and Random Forest classify counts into Lower, Medium and Higher bands defined by training-set tertiles. The forecast export includes both a classifier-derived band and a regression-derived band. Neither is a population-adjusted risk score.

### Clustering

K-Means (three clusters, 10 initializations) groups boroughs using standardized historical mean, standard deviation and recent three-month mean. Cluster labels are ordered by mean count. The profiles use the training period, not the held-out observations.

## Deep Learning Implementation

The notebook implements a shared LSTM count predictor using six consecutive historical monthly counts per borough. A StandardScaler is fitted on training history only.

| Component | Configuration |
|---|---|
| Input | Six time steps, one feature |
| Recurrent layer | LSTM, 16 units |
| Output | Dense, one unit |
| Optimizer / loss | Adam / MSE |
| Training | 30 epochs, batch size 32, no shuffle |
| Prediction | Inverse scaling and nonnegative clipping |

The implementation plots training loss; no separate validation curve or early stopping is configured. LSTM training was not completed in the packaged execution, so no trained LSTM artifact or verified LSTM metrics are included.

## Natural Language Processing

The synthetic dataset uses four wording templates per observed positive borough-month category record, with duplicate descriptions removed. The categories are `Knife Crime` (injury unspecified in the wording) and `Knife Crime with Injury`. These are not mutually exclusive real-world offence definitions.

Text is lowercased, tokenized using NLTK RegexpTokenizer, stemmed with PorterStemmer and represented using unigram/bigram TF-IDF. Logistic Regression is fitted on three template families and evaluated on the fourth. The dashboard accepts illustrative descriptions, rejects empty or unrecognized vocabulary and displays predicted categories and probabilities. Template-based performance is not evidence of generalization to real police reports.

## Visualizations

The following charts are existing repository exports. Historical charts with mixed reporting scopes must be interpreted as aggregate record sums.

### Historical trends and borough totals

The filtered panel peaks in May 2024; Westminster leads the historical borough totals.

| Historical trends and borough totals — A | Historical trends and borough totals — B |
|---|---|
| ![Chart A](Visualizations/Sprint_2/113_01_Monthly_recorded_knife_crime_across_32_boroughs.png) | ![Chart B](Visualizations/Sprint_2/113_02_Historical_top_10_boroughs.png) |

### Reporting categories and seasonality

Subtype and calendar-month charts summarize the original reporting records; categories can overlap.

| Reporting categories and seasonality — A | Reporting categories and seasonality — B |
|---|---|
| ![Chart A](Visualizations/Sprint_1/005_05_Distribution_of_Knife_Crime_by_Crime_Subtype.png) | ![Chart B](Visualizations/Sprint_1/005_07_Knife_Crime_Offences_by_Month.png) |

### Regression performance

Linear Regression has the lowest test MAE; monthly predictions are compared against observed totals.

| Regression performance — A | Regression performance — B |
|---|---|
| ![Chart A](Visualizations/Sprint_2/217_01_Test_MAE_lower_is_better.png) | ![Chart B](Visualizations/Sprint_2/217_02_Actual_vs_predicted_monthly_totals.png) |

### Classification performance

Confusion matrices show errors between relative count bands for both classifiers.

| Classification performance — A | Classification performance — B |
|---|---|
| ![Chart A](Visualizations/Sprint_2/244_01_Logistic_Regression.png) | ![Chart B](Visualizations/Sprint_2/244_02_Random_Forest.png) |

### Forecasts and ranked hotspots

Forecast totals remain near 1,201 per month; Lambeth ranks first in each forecast month.

| Forecasts and ranked hotspots — A | Forecasts and ranked hotspots — B |
|---|---|
| ![Chart A](Visualizations/Sprint_2/289_01_Recursive_three_month_forecast.png) | ![Chart B](Visualizations/Sprint_2/289_02_Next_month_predicted_hotspots.png) |

### Area variability and text vocabulary

Historical variability differs by area; synthetic wording contains category-specific vocabulary.

| Area variability and text vocabulary — A | Area variability and text vocabulary — B |
|---|---|
| ![Chart A](Visualizations/Sprint_1/005_08_Top_10_Areas_with_Greatest_Variation_in_Monthly_Knife_Crime_Offences.png) | ![Chart B](Visualizations/Sprint_2/262_01_Words_across_distinct_crime_category_labels.png) |

[Historical charts](Visualizations/Sprint_1) · [Predictive analysis charts](Visualizations/Sprint_2)

## Streamlit Dashboard

The dashboard provides historical filters, precomputed forecasts, count-band analysis, clustering and interactive synthetic text classification. It does not retrain models on startup. Screenshot links below are reserved for manually captured dashboard images.

<details>
<summary><strong>Home</strong> — Overview, recorded offences, borough count and monthly trend.</summary>

![Home](Visualizations/streamlit_screenshots/home.png)

</details>

<details>
<summary><strong>Historical Crime Analysis</strong> — Borough multiselect, historical totals and trend charts.</summary>

![Historical Crime Analysis](Visualizations/streamlit_screenshots/historical_crime_analysis.png)

</details>

<details>
<summary><strong>Monthly Crime Prediction</strong> — Select a borough or all boroughs and compare historical counts with forecasts.</summary>

![Monthly Crime Prediction](Visualizations/streamlit_screenshots/monthly_crime_prediction.png)

</details>

<details>
<summary><strong>Borough-wise Hotspot Detection</strong> — Select a forecast month and view ranked borough counts.</summary>

![Borough-wise Hotspot Detection](Visualizations/streamlit_screenshots/borough_wise_hotspot_detection.png)

</details>

<details>
<summary><strong>Area Risk Classification</strong> — Filter forecast count bands and inspect classifier results.</summary>

![Area Risk Classification](Visualizations/streamlit_screenshots/area_risk_classification.png)

</details>

<details>
<summary><strong>Crime Pattern Clustering</strong> — Explore mean and variability by cluster and inspect borough profiles.</summary>

![Crime Pattern Clustering](Visualizations/streamlit_screenshots/crime_pattern_clustering.png)

</details>

<details>
<summary><strong>NLP</strong> — Explore synthetic examples and classify illustrative descriptions with probabilities.</summary>

![NLP](Visualizations/streamlit_screenshots/nlp.png)

</details>

<details>
<summary><strong>Model Performance Comparison</strong> — Compare regression MAE and select a model for actual-versus-predicted trends.</summary>

![Model Performance Comparison](Visualizations/streamlit_screenshots/model_performance_comparison.png)

</details>

## Model Evaluation & Performance Comparison

The following results come from the packaged CSV exports, generated without LSTM. They are not training-set scores.

### Regression

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Linear Regression | 6.740 | 80.814 | 8.990 | 0.7501 |
| Random Forest | 7.166 | 88.951 | 9.431 | 0.7249 |
| Decision Tree | 8.227 | 121.646 | 11.029 | 0.6238 |
| Last month baseline | 8.406 | 117.177 | 10.825 | 0.6377 |

[Regression metrics](Results/model_metrics.csv) · [Test predictions](Results/test_predictions.csv)

### Classification

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 72.40% | 0.7239 |
| Random Forest | 71.35% | 0.7142 |

[Classification metrics](Results/classification_metrics.csv). Logistic Regression leads both exported metrics. Additional per-class reports are calculated in the notebook; no separate exported cross-validation score is available.

### Clustering and NLP

| Task | Metric | Result |
|---|---|---:|
| K-Means | Silhouette (recomputed from exported profiles) | 0.5081 |
| Synthetic NLP | Accuracy | 100% |
| Synthetic NLP | Macro F1 | 1.0000 |
| LSTM | Held-out metrics | Not available |

[Cluster profiles](Results/borough_clusters.csv) · [NLP metrics](Results/nlp_metrics.csv). Clustering identifies 12 lower-count, 15 medium-count and 5 higher-count boroughs. Perfect synthetic NLP performance reflects the restricted wording task and must not be interpreted as real-world accuracy.

## Key Insights & Findings

- Linear Regression reduces MAE by approximately 19.8% relative to the previous-month baseline.
- Logistic Regression slightly outperforms Random Forest on count-band classification.
- The three-month forecast estimates 1,201.41, 1,201.37 and 1,200.60 offences for August, September and October 2026 respectively, relative to the dataset endpoint. Lambeth leads all three forecast rankings.
- The near-flat forecast is a model estimate, not an observed future trend. Forecast rankings can support exploratory prioritization but cannot establish individual safety or causation.

[Forecast results](Results/future_predictions.csv) · [Ranked hotspots](Results/predicted_hotspots.csv)

## Repository Structure

```text
Repository root/
├── Datasets/
│   ├── Cleaned_Dataset.csv
│   └── Raw_Dataset.csv
├── Notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Feature_Engineering.ipynb
│   ├── 03_Machine_Learning.ipynb
│   ├── 04_Clustering.ipynb
│   ├── 05_Regression.ipynb
│   ├── 06_Deep_Learning.ipynb
│   ├── 08_NLP.ipynb
│   └── 09_Integration.ipynb
├── Python/
│   ├── 01_data_loading.py
│   ├── 02_data_cleaning.py
│   ├── 03_exploratory_data_analysis.py
│   ├── 04_data_visualization.py
│   ├── 05_feature_engineering.py
│   ├── 06_machine_learning.py
│   ├── 07_clustering.py
│   ├── 08_regression.py
│   ├── 09_deep_learning.py
│   └── 11_nlp.py
├── Models/
│   ├── classification_logistic_regression.joblib
│   ├── classification_random_forest.joblib
│   ├── cluster_scaler.joblib
│   ├── feature_metadata.joblib
│   ├── forecast.joblib
│   ├── kmeans.joblib
│   ├── nlp_model.joblib
│   ├── regression_decision_tree.joblib
│   ├── regression_linear_regression.joblib
│   └── regression_random_forest.joblib
├── Results/
│   ├── borough_clusters.csv
│   ├── classification_metrics.csv
│   ├── future_predictions.csv
│   ├── model_metrics.csv
│   ├── nlp_metrics.csv
│   ├── predicted_hotspots.csv
│   ├── synthetic_crime_descriptions.csv
│   └── test_predictions.csv
├── Visualizations/
│   ├── Historical chart directory
│   ├── Predictive chart directory
│   └── streamlit_screenshots/ (planned)
├── .gitignore
├── London_Knife_Crime_Complete.ipynb
├── README.md
├── app.py
├── features.py
├── notebook_support.py
├── requirements.txt
├── train.py
└── train_packaged_subset.py
```

Datasets contain source and cleaned records; Notebooks and Python contain analysis modules; Models stores fitted artifacts; Results contains exports; Visualizations contains [historical](Visualizations/Sprint_1) and [predictive](Visualizations/Sprint_2) charts. Root files provide training, feature helpers and dashboard entry points.

## Notebook Guide

| Notebook | Description |
|---|---|
| [01_EDA.ipynb](Notebooks/01_EDA.ipynb) | Data loading, cleaning and exploratory analysis |
| [02_Feature_Engineering.ipynb](Notebooks/02_Feature_Engineering.ipynb) | Borough panel and historical features |
| [03_Machine_Learning.ipynb](Notebooks/03_Machine_Learning.ipynb) | Predictive model implementation |
| [04_Clustering.ipynb](Notebooks/04_Clustering.ipynb) | Borough profile clustering |
| [05_Regression.ipynb](Notebooks/05_Regression.ipynb) | Regression and forecasting analysis |
| [06_Deep_Learning.ipynb](Notebooks/06_Deep_Learning.ipynb) | LSTM sequence modelling |
| [08_NLP.ipynb](Notebooks/08_NLP.ipynb) | Synthetic text classification |
| [09_Integration.ipynb](Notebooks/09_Integration.ipynb) | Exports and application integration |
| [Complete notebook](London_Knife_Crime_Complete.ipynb) | Canonical end-to-end implementation |

Module notebooks execute prerequisites from the canonical notebook using the supporting utilities. Keep the repository structure intact; use the complete notebook or training script for full execution. Independent execution of every module has not been verified.

## Model Training & Integration

From the repository root, with the original raw CSV present:

```bash
python train.py
```

This invokes the canonical notebook cells without launching Streamlit. To reproduce the packaged non-LSTM results instead:

```bash
python train_packaged_subset.py
```

The complete notebook can also be opened in Jupyter and executed in order. Keep optional dashboard launch disabled during training. Existing Joblib files include regression and classification estimators, forecast model, K-Means, cluster scaler, feature metadata and the fitted NLP pipeline. The dashboard reads CSV outputs and uses the NLP pipeline directly; it does not perform live regression retraining. Saved artifacts were generated with scikit-learn 1.8.0. Full LSTM training and serialization should be verified locally before claiming complete deep-learning coverage.

## Deployment

The application is hosted on Streamlit Community Cloud with GitHub integration.

**Live Application:** [Launch London Knife Crime Analytics Dashboard](https://london-knife-crime-analytics-and-predictive-hotspot-detection.streamlit.app/)

### Deployment Instructions

1. Test the dashboard locally before deploying.
2. Push the repository contents to GitHub, including datasets, saved models and results.
3. Ensure `app.py`, `features.py` and `requirements.txt` are in the repository root.
4. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
5. Select the GitHub repository and branch.
6. Set the main file path to `app.py`.
7. Select Python 3.12 in Advanced settings, as recommended by the project.
8. Click Deploy and check the deployment logs, dependency compatibility and dashboard functionality.

No application secrets are required by the current code.

### Deployment Details

| Parameter | Details |
|---|---|
| Hosting Platform | Streamlit Community Cloud |
| Application Framework | Streamlit |
| Version Control | GitHub |
| Python Version | 3.12 (Recommended) |
| Entry Point | `app.py` |
| Live Application | [Launch London Knife Crime Analytics Dashboard](https://london-knife-crime-analytics-and-predictive-hotspot-detection.streamlit.app/) |

## Limitations & Future Improvements

- Only 48 monthly observations per borough are available; longer histories and external covariates could improve forecasts.
- Counts are not population-normalized and reporting categories overlap outside the filtered panel.
- Rolling one-month testing does not establish recursive three-month accuracy; multi-horizon backtesting and uncertainty intervals are future improvements.
- Borough rankings are not street-level hotspots or official safety ratings.
- Synthetic text needs independent, representative real-world validation.
- LSTM evaluation, full dependency installation and live dashboard execution remain unverified in the packaged build.

## Author

**Mohammed Abdur Rahman**
