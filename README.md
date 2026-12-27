# House Price Prediction

End-to-end machine learning regression pipeline predicting house prices from property features (`545` properties × `13` columns, zero missing values) using `scikit-learn` `ColumnTransformer` + `Pipeline` to prevent data leakage.

## Model Comparison (80/20 Split + 5-Fold Cross-Validation)

| Model | CV R² (Mean ± Std) | Holdout Test R² | Test MAE | Test RMSE | Test MAPE |
|---|---:|---:|---:|---:|---:|
| **Gradient Boosting** | 0.578 ± 0.021 | **0.672** | **944,813** | **1,286,952** | **20.43%** |
| Linear Regression | 0.647 ± 0.037 | 0.653 | 970,043 | 1,324,507 | 21.04% |
| Ridge Regression | **0.648 ± 0.036** | 0.645 | 979,664 | 1,338,647 | 21.36% |
| Random Forest | 0.590 ± 0.039 | 0.617 | 1,011,688 | 1,390,956 | 21.68% |

> **Analytical Note:** Although `Gradient Boosting` achieved the highest single-split holdout Test R² (**0.672**), **`Ridge Regression` (0.648)** and **`Linear Regression` (0.647)** achieved stronger and more consistent 5-fold cross-validation R² on the training set—typical for small tabular datasets (`n = 545`). Both metrics are reported for transparency.

## Top Predictive Features (`Gradient Boosting`)

`area`, `bathrooms`, `airconditioning_yes`, `parking`, `bedrooms`, `stories`, `basement_yes`, `furnishingstatus_unfurnished`, `prefarea_yes`, `hotwaterheating_yes`.

## Files

- `train_model.py` — EDA, leakage-free CV + holdout benchmarking, artifact export, and sample prediction.
- `Housing.csv` — Property dataset (545 rows).
- `best_model.joblib` — Serialized best holdout `scikit-learn` pipeline.
- `model_comparison.csv`, `feature_importance.csv`, `test_predictions.csv` — Exported evaluation tables.
- Charts: `eda_price_relationships.png`, `model_comparison.png`, `actual_vs_predicted_and_features.png`.

## Usage

```bash
pip install -r requirements.txt
python train_model.py
```

![EDA Price Relationships](eda_price_relationships.png)
![Model Comparison](model_comparison.png)
![Actual vs Predicted and Features](actual_vs_predicted_and_features.png)
