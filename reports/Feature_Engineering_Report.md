# Feature Engineering Report

## Derived features
| Feature | Definition | Purpose |
|---|---|---|
| `YearsBeforeJoiningCompany` | `max(TotalWorkingYears - YearsAtCompany, 0)` | Estimates working years before the current company. |
| `YearsInCurrentRoleRatio` | `YearsInCurrentRole / YearsAtCompany`; zero when company tenure is zero | Indicates the share of company tenure spent in the current role. |
| `IncomePerJobLevel` | `MonthlyIncome / JobLevel`; uses monthly income when job level is zero | Provides an income measure relative to job level. |

## Categorical encoding
Categorical predictor columns are encoded using one-hot encoding. Unknown categories are ignored during transformation so that later unseen category values do not cause an encoder error.

## Numerical scaling
Numerical predictor columns are standardized using `StandardScaler`, which transforms them to approximately zero mean and unit variance based on the data used to fit the pipeline.

## Target handling
`Attrition` is retained as the target column and is not scaled or one-hot encoded as a predictor. Identifier and constant columns are excluded from the analytical dataset where present.

## Output files
- `data/processed/employee_attrition_clean.csv` — cleaned dataset with readable categorical columns and derived features.
- `data/processed/employee_attrition_model_ready.csv` — one-hot encoded and scaled predictor columns with the original target retained.
