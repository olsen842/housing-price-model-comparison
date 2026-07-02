import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from joblib import dump

if __name__ == "__main__":
    # === Data ===
    data = fetch_california_housing()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # === Models ===
    models = {
        "XGB": (XGBRegressor(), {"model__n_estimators": [50, 100]}),
        "RF": (RandomForestRegressor(), {"model__n_estimators": [50, 100]}),
        "LR": (LinearRegression(), {})
    }

    results = []
    best_r2_so_far = -np.inf
    best_model = None

    # === Loop over models ===
    for name, (model, params) in models.items():
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", model)
        ])

        if params:
            grid = GridSearchCV(pipe, param_grid=params, cv=5, n_jobs=-1)
            grid.fit(X_train, y_train)
            candidate_model = grid.best_estimator_
        else:
            pipe.fit(X_train, y_train)
            candidate_model = pipe

        y_pred = candidate_model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"\n{name} performance:")
        print(f"R²: {r2:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")

        results.append([name, r2, rmse, mae])

        if r2 > best_r2_so_far:
            best_r2_so_far = r2
            best_model = candidate_model

    df_results = pd.DataFrame(results, columns=["Model", "R2", "RMSE", "MAE"])
    df_results.to_csv('results.csv', index=False)

    dump(best_model, "model.pkl")

    explainer = shap.Explainer(best_model.named_steps["model"], X_test)
    shap_values = explainer(X_test)

    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig("shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.plots.bar(shap_values, show=False)
    plt.savefig("shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close()

    shap.plots.waterfall(shap_values[0], show=False)
    plt.savefig("shap_waterfall.png", dpi=300, bbox_inches="tight")
    plt.close()
