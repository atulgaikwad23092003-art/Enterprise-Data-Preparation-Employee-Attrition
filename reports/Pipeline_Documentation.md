# Pipeline Documentation

## Purpose
This pipeline prepares the HR attrition dataset for downstream analysis. It performs duplicate removal, missing-value handling, IQR-based outlier detection/capping, derived-feature creation, categorical encoding, numerical scaling, and dataset export.

## Input
`data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv`

## Outputs
- `data/processed/employee_attrition_clean.csv` — 1470 rows × 34 columns; human-readable cleaned data.
- `data/processed/employee_attrition_model_ready.csv` — 1470 rows × 55 columns; transformed predictors and retained target.

## Pipeline sequence
1. Read CSV with pandas.
2. Report initial shape, missing values, and duplicate count.
3. Drop exact duplicate rows.
4. Remove `EmployeeNumber` and constant columns (`EmployeeCount`, `Over18`, `StandardHours`) when present.
5. Detect outliers in numerical predictors using the 1.5 × IQR rule and cap values to the computed bounds.
6. Impute numeric missing values with median and categorical missing values with mode.
7. Create three derived HR features documented in the Feature Engineering Report.
8. Fit a `ColumnTransformer`: median imputation + standard scaling for numeric predictors; most-frequent imputation + one-hot encoding for categorical predictors.
9. Keep `Attrition` separate from predictor transformations and append it to the model-ready output.
10. Export both datasets to `data/processed/`.

## Run instructions
From the project root, install dependencies and execute:

```bash
python -m pip install -r requirements.txt
python src/preprocessing_pipeline.py
```

## Implementation note
The delivered script uses `OneHotEncoder(sparse_output=False)`, supported by recent scikit-learn versions. The fitted preprocessing object is created during execution; this assignment output focuses on the exported datasets and documented pipeline.
