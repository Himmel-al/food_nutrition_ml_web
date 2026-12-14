"""Reusable modelling pipeline for the Indonesian food nutrition project.

The evaluation split and algorithms follow the supplied Progress Project II notebook.
The production Random Forest and K-Means are then refit on the complete dataset.
"""
from __future__ import annotations

from io import BytesIO
from math import ceil
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    davies_bouldin_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

REQUIRED_COLUMNS = ["name", "calories", "proteins", "fat", "carbohydrate"]
FEATURES = ["proteins", "fat", "carbohydrate"]
TARGET = "calories"
RANDOM_STATE = 42


def read_dataset(source: bytes | str) -> pd.DataFrame:
    """Read a CSV from bytes or a filesystem path."""
    if isinstance(source, bytes):
        return pd.read_csv(BytesIO(source))
    return pd.read_csv(source)


def prepare_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and minimally clean the dataset using the project notebook rules."""
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError("Kolom wajib tidak ditemukan: " + ", ".join(missing))

    df = raw.copy()
    df["name"] = df["name"].astype(str)
    for col in ["calories", *FEATURES]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED_COLUMNS)
    df = df.drop_duplicates(subset=["name"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset tidak memiliki baris valid setelah pemeriksaan.")
    if (df[["calories", *FEATURES]] < 0).any().any():
        raise ValueError("Terdapat nilai gizi negatif. Periksa kembali berkas CSV.")

    df["total_macro"] = df[FEATURES].sum(axis=1)
    df["is_invalid_macro"] = (df["total_macro"] > 100).astype(int)
    return df


def _metric_row(name: str, y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "Model": name,
        "Test_MAE (kkal)": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "Test_RMSE (kkal)": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "Test_R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _cluster_name(cluster_id: int, means: pd.DataFrame) -> str:
    row = means.loc[cluster_id]
    macro_columns = {
        "proteins": "Rata2_Protein",
        "fat": "Rata2_Lemak",
        "carbohydrate": "Rata2_Karbohidrat",
    }
    macro_means = means[[macro_columns[x] for x in FEATURES]]
    lowest_cluster = int(macro_means.sum(axis=1).idxmin())
    if cluster_id == lowest_cluster:
        return "Makronutrien relatif rendah"
    max_column = row[[macro_columns[x] for x in FEATURES]].idxmax()
    max_feature = {v: k for k, v in macro_columns.items()}[max_column]
    return {
        "proteins": "Sumber protein tinggi",
        "fat": "Tinggi lemak dan padat energi",
        "carbohydrate": "Sumber karbohidrat tinggi",
    }[max_feature]


def train_project(raw: pd.DataFrame) -> dict[str, Any]:
    """Train evaluation models, production predictors, residual flags and K-Means."""
    df = prepare_dataset(raw)
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE
        ),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    evaluation_rows: list[dict[str, Any]] = []
    fitted_holdout: dict[str, Any] = {}
    cv_rows: list[dict[str, Any]] = []

    dummy = DummyRegressor(strategy="mean")
    dummy_cv = cross_validate(dummy, X_train, y_train, cv=cv, scoring=scoring)
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    cv_rows.append({
        "Model": "Baseline (Dummy Mean)",
        "CV_MAE": round(float(-dummy_cv["test_mae"].mean()), 2),
        "CV_RMSE": round(float(-dummy_cv["test_rmse"].mean()), 2),
        "CV_R2": round(float(dummy_cv["test_r2"].mean()), 4),
    })
    evaluation_rows.append(_metric_row("Baseline (Dummy Mean)", y_test, dummy_pred))

    for name, model in models.items():
        cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        cv_rows.append({
            "Model": name,
            "CV_MAE": round(float(-cv_res["test_mae"].mean()), 2),
            "CV_RMSE": round(float(-cv_res["test_rmse"].mean()), 2),
            "CV_R2": round(float(cv_res["test_r2"].mean()), 4),
        })
        model.fit(X_train, y_train)
        fitted_holdout[name] = model
        evaluation_rows.append(_metric_row(name, y_test, model.predict(X_test)))

    atwater_train_pred = 4 * X_train["proteins"] + 9 * X_train["fat"] + 4 * X_train["carbohydrate"]
    atwater_test_pred = 4 * X_test["proteins"] + 9 * X_test["fat"] + 4 * X_test["carbohydrate"]
    atwater_train_metrics = {
        "Train_MAE": round(float(mean_absolute_error(y_train, atwater_train_pred)), 2),
        "Train_RMSE": round(float(root_mean_squared_error(y_train, atwater_train_pred)), 2),
        "Train_R2": round(float(r2_score(y_train, atwater_train_pred)), 4),
    }
    evaluation_rows.append(_metric_row("Baseline (Rumus Atwater)", y_test, atwater_test_pred))

    # Linear regression fitted on the 80% training portion for the residual review.
    lr_holdout = fitted_holdout["Linear Regression"]
    residuals = df[["name", TARGET, *FEATURES, "is_invalid_macro"]].copy()
    residuals["predicted_calories"] = lr_holdout.predict(df[FEATURES]).round(2)
    residuals["residual"] = (residuals[TARGET] - residuals["predicted_calories"]).round(2)
    residuals["abs_residual"] = residuals["residual"].abs()
    top_n = max(1, int(ceil(0.01 * len(residuals))))
    flagged = residuals.nlargest(top_n, "abs_residual").reset_index(drop=True)

    # A production prediction model is refit on all rows after holdout evaluation.
    production_models = {
        "Linear Regression": LinearRegression().fit(X, y),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=RANDOM_STATE).fit(X, y),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100, random_state=RANDOM_STATE
        ).fit(X, y),
    }

    # K-Means is fitted on standardized macronutrients, as in Progress Project II.
    cluster_scaler = StandardScaler()
    X_cluster_scaled = cluster_scaler.fit_transform(df[FEATURES])
    cluster_eval_rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_cluster_scaled)
        cluster_eval_rows.append({
            "Jumlah Klaster (k)": k,
            "Inertia (WCSS)": round(float(km.inertia_), 2),
            "Silhouette Score": round(float(silhouette_score(X_cluster_scaled, labels)), 4),
            "Davies-Bouldin Index": round(float(davies_bouldin_score(X_cluster_scaled, labels)), 4),
        })

    kmeans = KMeans(n_clusters=4, random_state=RANDOM_STATE, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_cluster_scaled)
    profile = df.groupby("cluster").agg(
        Jumlah_Pangan=("name", "count"),
        Rata2_Kalori=("calories", "mean"),
        Rata2_Protein=("proteins", "mean"),
        Rata2_Lemak=("fat", "mean"),
        Rata2_Karbohidrat=("carbohydrate", "mean"),
    ).round(2)
    cluster_labels = {int(cid): _cluster_name(int(cid), profile) for cid in profile.index}
    df["cluster_label"] = df["cluster"].map(cluster_labels)

    rf_importance = pd.DataFrame({
        "Fitur": FEATURES,
        "Feature Importance": production_models["Random Forest Regressor"].feature_importances_,
    }).sort_values("Feature Importance", ascending=False)
    lr = production_models["Linear Regression"]
    coefficients = pd.DataFrame({
        "Fitur": FEATURES,
        "Koefisien": lr.coef_,
        "Faktor Atwater": [4.0, 9.0, 4.0],
    })

    # Controlled comparison after excluding rows whose macro sum exceeds 100 g.
    valid_df = df[df["is_invalid_macro"] == 0].copy()
    clean_rows = []
    if len(valid_df) >= 10:
        Xv = valid_df[FEATURES]
        yv = valid_df[TARGET]
        Xv_train, Xv_test, yv_train, yv_test = train_test_split(
            Xv, yv, test_size=0.20, random_state=RANDOM_STATE
        )
        for name, model in [
            ("Linear Regression (Tanpa >100g)", LinearRegression()),
            ("Decision Tree (Tanpa >100g)", DecisionTreeRegressor(random_state=RANDOM_STATE)),
            ("Random Forest (Tanpa >100g)", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)),
        ]:
            model.fit(Xv_train, yv_train)
            clean_rows.append(_metric_row(name, yv_test, model.predict(Xv_test)))

    return {
        "data": df,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "evaluation": pd.DataFrame(evaluation_rows),
        "cv": pd.DataFrame(cv_rows),
        "atwater_train_metrics": atwater_train_metrics,
        "production_models": production_models,
        "holdout_models": fitted_holdout,
        "cluster_scaler": cluster_scaler,
        "kmeans": kmeans,
        "cluster_profiles": profile,
        "cluster_labels": cluster_labels,
        "cluster_evaluation": pd.DataFrame(cluster_eval_rows),
        "feature_importance": rf_importance,
        "coefficients": coefficients,
        "flagged": flagged,
        "clean_comparison": pd.DataFrame(clean_rows),
        "invalid_count": int(df["is_invalid_macro"].sum()),
        "residual_count": len(flagged),
    }


def predict_food(
    result: dict[str, Any], proteins: float, fat: float, carbohydrate: float
) -> dict[str, Any]:
    values = pd.DataFrame([{
        "proteins": proteins,
        "fat": fat,
        "carbohydrate": carbohydrate,
    }])
    rf = result["production_models"]["Random Forest Regressor"]
    calories_rf = float(rf.predict(values)[0])
    calories_atwater = float(4 * proteins + 9 * fat + 4 * carbohydrate)
    x_scaled = result["cluster_scaler"].transform(values[FEATURES])
    cluster_id = int(result["kmeans"].predict(x_scaled)[0])
    return {
        "random_forest": calories_rf,
        "atwater": calories_atwater,
        "cluster_id": cluster_id,
        "cluster_label": result["cluster_labels"][cluster_id],
        "total_macro": float(proteins + fat + carbohydrate),
    }
