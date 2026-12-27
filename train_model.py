from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Housing.csv"


def main() -> None:
    df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
    print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} cols | Nulls: {int(df.isna().sum().sum())} | Dups: {int(df.duplicated().sum())}")

    X = df.drop(columns=["price"])
    y = df["price"]

    num_features = ["area", "bedrooms", "bathrooms", "stories", "parking"]
    cat_features = [c for c in X.columns if c not in num_features]

    # Chart 1: EDA - Price distribution & Area vs Price
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(y / 1e6, bins=25, color="#4e79a7", edgecolor="white")
    axes[0].axvline(y.median() / 1e6, color="#e15759", linestyle="--", linewidth=1.8, label=f"Median: {y.median()/1e6:.2f}M")
    axes[0].set_title("House Price Distribution")
    axes[0].set_xlabel("Price (Millions)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    sc = axes[1].scatter(df["area"], y / 1e6, c=df["bathrooms"], cmap="viridis", alpha=0.7, s=28)
    axes[1].set_title("Area vs House Price (Colored by Bathrooms)")
    axes[1].set_xlabel("Area (sq ft)")
    axes[1].set_ylabel("Price (Millions)")
    axes[1].grid(linestyle="--", alpha=0.5)
    fig.colorbar(sc, ax=axes[1], label="Bathrooms")
    fig.tight_layout()
    fig.savefig(BASE_DIR / "eda_price_relationships.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_features),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
    }

    rows = []
    fitted: dict[str, Pipeline] = {}
    for name, est in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", est)])
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        mae = float(mean_absolute_error(y_test, preds))
        r2 = float(r2_score(y_test, preds))
        mape = float(mean_absolute_percentage_error(y_test, preds) * 100)
        rows.append(
            {
                "Model": name,
                "CV_R2_Mean": cv_r2.mean(),
                "CV_R2_Std": cv_r2.std(),
                "Test_R2": r2,
                "Test_MAE": mae,
                "Test_RMSE": rmse,
                "Test_MAPE_Pct": mape,
            }
        )
        fitted[name] = pipe

    comp = pd.DataFrame(rows).sort_values("Test_R2", ascending=False).reset_index(drop=True)
    comp.to_csv(BASE_DIR / "model_comparison.csv", index=False, encoding="utf-8")

    best_name = comp.iloc[0]["Model"]
    best_pipe = fitted[best_name]
    joblib.dump(best_pipe, BASE_DIR / "best_model.joblib")

    print("\nModel Comparison (sorted by Test R2):")
    print(comp.to_string(index=False))
    print(f"\nSaved best model: {best_name} -> best_model.joblib")

    # Export test predictions
    best_preds = best_pipe.predict(X_test)
    pred_df = pd.DataFrame(
        {
            "Actual_Price": y_test.values,
            "Predicted_Price": np.round(best_preds, 2),
            "Residual": np.round(y_test.values - best_preds, 2),
        }
    )
    pred_df.to_csv(BASE_DIR / "test_predictions.csv", index=False, encoding="utf-8")

    # Feature importance / coefficients
    feature_names = num_features + list(
        best_pipe.named_steps["preprocess"].named_transformers_["cat"].get_feature_names_out(cat_features)
    )
    model_obj = best_pipe.named_steps["model"]
    if hasattr(model_obj, "coef_"):
        importances = model_obj.coef_
        imp_label = "Standardized Coefficient"
    else:
        importances = model_obj.feature_importances_
        imp_label = "Feature Importance"

    imp_df = pd.DataFrame({"Feature": feature_names, imp_label: importances})
    imp_df["Abs_Value"] = imp_df[imp_label].abs()
    imp_df = imp_df.sort_values("Abs_Value", ascending=False).drop(columns=["Abs_Value"]).reset_index(drop=True)
    imp_df.to_csv(BASE_DIR / "feature_importance.csv", index=False, encoding="utf-8")

    # Chart 2: Model Comparison (R2 & RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    b1 = axes[0].bar(comp["Model"], comp["Test_R2"], color="#2ca02c", alpha=0.88)
    axes[0].set_title("Model Comparison: Holdout Test R²")
    axes[0].set_ylabel("R² Score")
    axes[0].set_ylim(0, 1.0)
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for bar, cv_m in zip(b1, comp["CV_R2_Mean"]):
        v = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}\n(CV {cv_m:.2f})", ha="center", va="bottom", fontsize=8)

    b2 = axes[1].bar(comp["Model"], comp["Test_RMSE"] / 1e6, color="#e15759", alpha=0.88)
    axes[1].set_title("Model Comparison: Holdout Test RMSE")
    axes[1].set_ylabel("RMSE (Millions)")
    axes[1].set_ylim(0, comp["Test_RMSE"].max() / 1e6 * 1.2)
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for bar in b2:
        v = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}M", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(BASE_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Actual vs Predicted + Feature Impact
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].scatter(y_test / 1e6, best_preds / 1e6, alpha=0.72, color="#4e79a7", s=34)
    lims = [min(y_test.min(), best_preds.min()) / 1e6, max(y_test.max(), best_preds.max()) / 1e6]
    axes[0].plot(lims, lims, "r--", linewidth=1.6, label="Perfect Prediction")
    axes[0].set_title(f"Actual vs Predicted Prices ({best_name})")
    axes[0].set_xlabel("Actual Price (Millions)")
    axes[0].set_ylabel("Predicted Price (Millions)")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.5)

    top_imp = imp_df.head(10).iloc[::-1]
    colors = ["#2ca02c" if v >= 0 else "#d62728" for v in top_imp[imp_label]]
    axes[1].barh(top_imp["Feature"], top_imp[imp_label], color=colors, alpha=0.88)
    axes[1].set_title(f"Top 10 Features ({best_name})")
    axes[1].set_xlabel(imp_label)
    axes[1].grid(axis="x", linestyle="--", alpha=0.5)

    fig.tight_layout()
    fig.savefig(BASE_DIR / "actual_vs_predicted_and_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Sample prediction check
    sample = pd.DataFrame(
        [
            {
                "area": 6000,
                "bedrooms": 3,
                "bathrooms": 2,
                "stories": 2,
                "mainroad": "yes",
                "guestroom": "no",
                "basement": "yes",
                "hotwaterheating": "no",
                "airconditioning": "yes",
                "parking": 2,
                "prefarea": "yes",
                "furnishingstatus": "furnished",
            }
        ]
    )
    sample_pred = best_pipe.predict(sample)[0]
    print(f"Sample prediction (6000 sqft, 3 bed, 2 bath, AC, furnished): {sample_pred:,.0f}")


if __name__ == "__main__":
    main()
