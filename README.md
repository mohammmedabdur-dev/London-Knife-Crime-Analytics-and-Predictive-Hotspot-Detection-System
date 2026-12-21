# London Knife Crime Analytics and Predictive Hotspot Detection System

Mohammed Abdur Rahman — Sprint 1 and Sprint 2

## Overview
Analyze historical Metropolitan Police knife-crime counts and forecast monthly borough counts, rank predicted hotspots, cluster borough profiles and demonstrate NLP classification using synthetic descriptions. Sprint 1 preserves the original EDA, cleaning and ten questions. Sprint 2 uses non-overlapping overall borough offence counts, calendar and lag features, chronological testing, regression, LSTM, K-Means, classification and NLP. The original mixed-scope EDA sums are not unique incident counts.

## Data
The supplied raw CSV is included as `Datasets/Raw_Dataset.csv` and is mandatory for training. `Datasets/Cleaned_Dataset.csv` was regenerated from it. Coverage: August 2022–July 2026; modelling scope: 32 boroughs. Synthetic NLP descriptions are generated from observed category rows and are not police narratives. No computer vision module is included.

## Setup and training
Use Python 3.12 in a virtual environment. From the project root:

```bash
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

`train.py` runs the full canonical notebook pipeline without launching Streamlit. The included `train_packaged_subset.py` reproduces the packaged results without LSTM; it requires the raw CSV too. Do not use subset training to report LSTM performance. The full notebook includes installation and optional local launch cells. Module notebooks run their prerequisites from the canonical notebook; keep the project structure intact. Python scripts extract the corresponding notebook code and execute prerequisites. Run them from the root. `features.py` exposes the feature functions; the canonical notebook remains the training source of truth.

## Deployment
Upload the project contents to a GitHub repository, keeping Models, Results and Datasets. In Streamlit Community Cloud choose the repository, branch and `app.py`, and Python 3.12. The dashboard reads saved results and the fitted NLP model; it does not retrain on startup. The packaged dashboard can use the subset results without LSTM. For full comparison, run full training locally and commit the updated artifacts. No secrets are needed.

## Structure
- Datasets: raw and cleaned CSV
- Notebooks: eight module notebooks; root complete notebook
- Python: extracted module scripts
- Models: fitted regression, classification, clustering, NLP and preprocessing objects
- Results: freshly generated CSVs
- Visualizations: Sprint 1 and Sprint 2 charts
- Root: app, training scripts, feature helpers, notebook support and requirements

## Actual packaged evaluation
Fresh execution from the raw dataset, excluding LSTM because TensorFlow was unavailable in the packaging environment. Regression results (MAE, MSE, RMSE, R²):

```text
         Unnamed: 0      MAE        MSE      RMSE       R2
  Linear Regression 6.740067  80.814290  8.989677 0.750109
      Random Forest 7.165860  88.950953  9.431381 0.724949
      Decision Tree 8.227227 121.646410 11.029343 0.623850
Last month baseline 8.406250 117.177083 10.824836 0.637670
```

Classification:
```text
              Model  Accuracy  Macro_F1
Logistic Regression  0.723958  0.723900
      Random Forest  0.713542  0.714199
```

Synthetic NLP:
```text
 Accuracy  Macro_F1
      1.0       1.0
```

## Limitations and validation
Forecasts are relative to the dataset endpoint, not today. Count bands are not population-adjusted safety ratings. Test regression is rolling one-month-ahead, not a three-month recursive evaluation. Synthetic NLP performance is not real-world accuracy. No uncertainty intervals. TensorFlow and Streamlit were unavailable in the packaging environment; full LSTM training and live dashboard execution remain untested. The subset training pipeline was executed successfully. The full notebook and individual modules were syntax/format checked, not individually executed. Install dependencies and run full training locally before claiming complete model coverage. Requirements were not installed/tested as a complete set. The saved models were generated with scikit-learn 1.8.0.
