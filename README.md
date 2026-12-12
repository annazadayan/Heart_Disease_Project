# Heart Disease (UCI): EDA, Data Cleaning and Feature Engineering

**Author:** Anna Zadayan

This project explores the **UCI Heart Disease** dataset, cleans it and creates new features, so that the data is ready for a machine learning model that predicts heart disease.

All code, plots and step-by-step explanations are in the notebook **[`heart_disease_project.ipynb`](heart_disease_project.ipynb)**.

## Dataset

- **Source:** [Kaggle – Heart Disease Data](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data) (originally from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease))
- **Size:** 920 patients, 16 columns, collected in 1988 in 4 medical centres: Cleveland, Hungary, Switzerland and VA Long Beach
- **Features:** 6 numeric (age, blood pressure, cholesterol, max heart rate, ST depression, number of vessels) and 8 categorical (sex, centre, chest pain type, ECG, fasting sugar, exercise angina, ST slope, thallium test)
- **Target:** `target = 1` if `num > 0` (heart disease), otherwise `0`

## Project steps

1. **Exploratory Data Analysis:** feature types, target balance, missing values (explicit and hidden), distributions, outliers, relationships with the target, correlations and differences between centres
2. **Data cleaning:** fixed data types and a typo, replaced impossible zeros, removed duplicates and nearly empty rows, dropped `ca`, filled gaps (centre median, mode or an "unknown" category), kept a missing-value flag
3. **Feature engineering:** 8 new features, a check of how informative they are, and one-hot encoding
4. **Conclusions**

## Key findings

**Data quality**
- The target is fairly balanced: **55%** of patients have heart disease.
- Missing values are a major issue and **depend on the medical centre**: `ca` 66%, `thal` 53%, `slope` 34%. Cleveland is almost complete; Switzerland has no cholesterol values at all.
- **172 cholesterol values are recorded as 0** (hidden missing values). They even reverse the sign of the cholesterol–disease correlation (−0.23 with zeros vs +0.12 without them).

![Missing values](images/missing_values.png)

**What is related to heart disease**
- The strongest signs are **asymptomatic chest pain** (79% disease rate), **exercise-induced angina** (84%), an **abnormal thallium test** (76–80%), a **flat/downsloping ST slope** (77–78%), a **low maximum heart rate** and **ST depression**.
- **Men** (63% vs 26% for women) and patients **over 55** (≈70%) are at higher risk.
- **Cholesterol and resting blood pressure are weak predictors** in this dataset.
- Disease rates differ greatly between centres (36% in Hungary vs 93.5% in Switzerland), which reflects how patients were selected.

![Disease rate by category](images/disease_rate_by_category.png)

**Cleaning result:** 920 → **864 rows**, **0 missing values**, correct data types.

**Feature engineering**

| New feature | Description |
|---|---|
| `age_group` | <45, 45–54, 55–64, 65+ |
| `max_hr_pct` | Max heart rate as % of the age-predicted maximum (220 − age) |
| `chol_level` | Desirable / borderline / high / unknown |
| `bp_level` | Normal / elevated / stage 1 / stage 2 |
| `has_st_depression` | 1 if `oldpeak > 0` |
| `is_asymptomatic` | 1 if chest pain type is asymptomatic |
| `risk_factor_count` | Age ≥ 55 + male + BP ≥ 140 + high cholesterol + high fasting sugar (0–5) |
| `exercise_abnormal_count` | Exercise angina + ST depression + max HR < 85% of predicted (0–3) |
| `chol_missing` | 1 if cholesterol was not measured (created during cleaning) |

- `exercise_abnormal_count` raises the disease rate from **21%** (0 signs) to **88%** (3 signs) and is stronger than any of its parts.
- `risk_factor_count` grows steadily from **10%** (0 factors) to **85%** (5 factors).
- `is_asymptomatic` keeps almost all the information of the 4-category chest pain feature in a single column.

![New features](images/new_features.png)

**Limitations**
- `dataset`, `chol_missing` and the "unknown" categories partly reflect *which hospital* a patient came from, so a model should be tested with and without them.
- Median imputation creates a spike in `chol`; imputation and scaling should be fitted on the training set only when a model is trained.

## Repository structure

```
├── heart_disease_project.ipynb       # main notebook: EDA, cleaning, feature engineering, conclusions
├── data/
│   ├── heart_disease_uci.csv         # original data
│   ├── heart_disease_clean.csv       # cleaned data + new features (readable)
│   └── heart_disease_model_ready.csv # cleaned data after one-hot encoding (all numeric)
├── images/                           # key figures used in this README
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook heart_disease_project.ipynb
```

Then choose **Kernel → Restart & Run All**. The notebook reads `data/heart_disease_uci.csv` and writes the two cleaned CSV files to `data/`.
