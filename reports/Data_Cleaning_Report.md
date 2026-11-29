# Data Cleaning Report

## Dataset overview
- Input file: `data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv`
- Input shape: 1470 rows × 35 columns
- Exact duplicate rows found: 0
- Rows after duplicate removal: 1470
- Missing values in the original dataset: 0
- Missing values in the cleaned dataset: 0

## Cleaning actions
1. Loaded the HR dataset using pandas.
2. Checked missing values and duplicate rows.
3. Removed exact duplicate rows, if present.
4. Removed identifier/constant columns from the clean analytical dataset where present: EmployeeNumber, EmployeeCount, Over18, StandardHours.
5. Detected numeric outliers using the 1.5 × IQR rule and capped predictor values at the IQR bounds.
6. Imputed remaining numerical missing values with the median and categorical missing values with the mode.
7. Saved the cleaned dataset to `data/processed/employee_attrition_clean.csv`.

## Outlier detection summary
The table below counts observations outside the 1.5 × IQR range before capping.

| Feature | Outlier count |
|---|---:|
| Age | 0 |
| DailyRate | 0 |
| DistanceFromHome | 0 |
| Education | 0 |
| EnvironmentSatisfaction | 0 |
| HourlyRate | 0 |
| JobInvolvement | 0 |
| JobLevel | 0 |
| JobSatisfaction | 0 |
| MonthlyIncome | 114 |
| MonthlyRate | 0 |
| NumCompaniesWorked | 52 |
| PercentSalaryHike | 0 |
| PerformanceRating | 0 |
| RelationshipSatisfaction | 0 |
| StockOptionLevel | 85 |
| TotalWorkingYears | 63 |
| TrainingTimesLastYear | 238 |
| WorkLifeBalance | 0 |
| YearsAtCompany | 104 |
| YearsInCurrentRole | 21 |
| YearsSinceLastPromotion | 107 |
| YearsWithCurrManager | 14 |

## Notes
Outlier capping is a preprocessing choice, not proof that the values were errors. Real HR values can be unusual and should be reviewed before operational use. The target variable was not outlier-capped.
