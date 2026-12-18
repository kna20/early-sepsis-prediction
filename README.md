# Will It Travel? Early Sepsis Prediction Across Hospitals

**Course:** EECE 490/690 – Introduction to Machine Learning  
**University:** American University of Beirut  
**Team:** Kareem Ajami & Bahiya Jawhar

## Project Overview

This project investigates whether machine learning models trained to predict sepsis in one hospital can generalize to patients in another hospital.

We compare four models (logistic regression, random forest, XGBoost and an LSTM) and several feature sets (clinical features, missingness indicators, temporal features, ICULOS) to see which choices hold up when a model trained on Hospital A is tested on Hospital B.

## Dataset

We use the [PhysioNet/Computing in Cardiology Challenge 2019 dataset](https://physionet.org/content/challenge-2019/1.0.0/), containing hourly ICU measurements from 40,336 patients across two publicly available hospitals.

The dataset includes 40 original features:
- 8 vital signs
- 26 laboratory measurements
- 6 demographic and administrative variables

Sepsis labels are designed to support prediction approximately six hours before onset.

## Methodology

Hospital A is divided into 80% development patients and 20% held-out test patients.

We use five-fold patient-level cross-validation on the development set for model comparisons and for choosing each model's decision threshold. The final models are retrained on all development patients and tested once on the held-out Hospital A patients and on Hospital B, which serves as an external test set.

Our preprocessing includes causal forward filling, training-based median imputation, standardization, and optional missingness indicators.

## Results

Test results with the same 96 inputs (all features + measurement flags + hours since last measurement):

| Model | AUROC Hospital A (20%) | AUROC Hospital B | Drop |
|---|---|---|---|
| Logistic regression | 0.796 | 0.746 | 0.050 |
| Random forest | 0.807 | 0.764 | 0.043 |
| XGBoost | 0.825 | 0.752 | 0.073 |
| LSTM | 0.792 | 0.769 | 0.023 |

- XGBoost performs best on Hospital A, but loses the most on Hospital B.
- The LSTM, which reads each patient's stay as a sequence, transfers best.
- Missingness features (flags and hours since last measurement) help on both hospitals.
- ICULOS carries much of the performance on its own, and demographic/administrative features transfer poorly.

Full results for each feature set are in `10_RF_feature_sets_test_results.csv`, `11_XGB_feature_sets_test_results.csv` and `12_LSTM_Test_Results.csv`.

## Evaluation Metrics

We evaluate models using AUROC, AUPRC, precision, recall, F1-score, false positive rate, and the PhysioNet clinical utility score.

## Repository Structure

**Shared code**
- `sepsis.py` — Shared data-loading, preprocessing, and evaluation functions

**Data analysis and logistic regression**
- `01_data_analysis.ipynb` — Class balance, missingness, feature distributions and differences between hospitals
- `02_holdout_70_15_15.ipynb` — Initial holdout experiments
- `03_baseline_cv.ipynb` — Logistic regression baselines with 5-fold CV
- `04_missingness.ipynb` — Missingness experiments
- `05_feature_groups.ipynb` — Clinical feature groups
- `06_iculos_check.ipynb` — ICULOS investigation
- `07_temporal_features.ipynb` — Temporal feature engineering (3-hour rolling features)
- `08_logistic_regression_testing.ipynb` — Logistic regression tested on held-out Hospital A and Hospital B

**Tree models and LSTM**
- `09_random_forest.ipynb` — Random forest
- `10_random_forest_feature_sets.ipynb` — Random forest on 9 feature sets
- `11_xgboost_feature_sets.ipynb` — XGBoost on the same 9 feature sets
- `12_lstm.ipynb` — LSTM (1 layer, 64 hidden units)

**Interpretation**
- `13_interpreting_trees.ipynb` — Why the random forest and XGBoost predict what they predict, and what changes between hospitals
- `14_lstm_hidden_states.ipynb` — The LSTM's hidden states in Hospital A and Hospital B
- `15_visualize_random_forest.ipynb` — Pictures of the final random forest
- `16_random_forest_explainability.ipynb` — Random forest explainability

**Other**
- `10_`, `11_` and `12_` results CSVs — Test results saved by notebooks 10, 11 and 12
- `archive/` — Earlier exploratory and superseded work
- `requirements.txt` — Python dependencies

## Tools

Python, Pandas, NumPy, Scikit-learn, XGBoost, PyTorch, SHAP, Matplotlib, and Jupyter/Google Colab.

## Dataset Access

The dataset is available publicly through PhysioNet. Raw patient files are not included in this repository.
