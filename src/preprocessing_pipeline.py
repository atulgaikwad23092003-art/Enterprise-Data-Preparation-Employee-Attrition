from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Attrition"
DROP_COLUMNS = ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]

def prepare_dataset(input_csv: str, output_dir: str = "data/processed"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_csv)
    rows_before, cols_before = df.shape
    missing_before = df.isna().sum().to_dict()
    duplicates_before = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Remove identifier and constant columns when present.
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns], errors="ignore")
    if TARGET not in df.columns:
        raise ValueError(f"Required target column {TARGET!r} was not found.")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    # IQR outlier detection and capping for numeric predictors only.
    outlier_summary = {}
    for col in [c for c in numeric_cols if c != TARGET]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            outlier_summary[col] = 0
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_summary[col] = int(((df[col] < lower) | (df[col] > upper)).sum())
        df[col] = df[col].clip(lower=lower, upper=upper)

    for col in numeric_cols:
        if col != TARGET and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    for col in categorical_cols:
        if df[col].isna().any():
            mode = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")

    if {"YearsAtCompany", "TotalWorkingYears"}.issubset(df.columns):
        df["YearsBeforeJoiningCompany"] = (
            df["TotalWorkingYears"] - df["YearsAtCompany"]
        ).clip(lower=0)
    if {"YearsAtCompany", "YearsInCurrentRole"}.issubset(df.columns):
        df["YearsInCurrentRoleRatio"] = np.where(
            df["YearsAtCompany"] > 0,
            df["YearsInCurrentRole"] / df["YearsAtCompany"],
            0.0,
        )
    if {"MonthlyIncome", "JobLevel"}.issubset(df.columns):
        df["IncomePerJobLevel"] = np.where(
            df["JobLevel"] > 0, df["MonthlyIncome"] / df["JobLevel"], df["MonthlyIncome"]
        )

    clean_path = output_dir / "employee_attrition_clean.csv"
    df.to_csv(clean_path, index=False)

    X = df.drop(columns=[TARGET])
    y = df[TARGET].copy()
    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ], verbose_feature_names_out=False)
    values = preprocessor.fit_transform(X)
    ready = pd.DataFrame(values, columns=preprocessor.get_feature_names_out())
    ready[TARGET] = y.reset_index(drop=True)
    ready_path = output_dir / "employee_attrition_model_ready.csv"
    ready.to_csv(ready_path, index=False)

    return {
        "input_shape": [rows_before, cols_before],
        "missing_values_before": missing_before,
        "duplicate_rows_removed": duplicates_before,
        "outliers_detected_by_column": outlier_summary,
        "clean_dataset": str(clean_path),
        "model_ready_dataset": str(ready_path),
        "model_ready_shape": list(ready.shape),
    }

if __name__ == "__main__":
    result = prepare_dataset("data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv")
    print(result)
